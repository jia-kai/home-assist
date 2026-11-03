# Hoast memory policy and OOM diagnostics

## Process policy

The supported assistant entrypoint, `python -m hoast`, disables Linux transparent
huge pages (THP) before importing numerical/inference libraries. A checked
`prctl(PR_SET_THP_DISABLE, 1)` call and readback must succeed; otherwise startup
fails with a logged exception. The policy applies to this process and descendants,
including across exec, without privileges or changes to the host or other
containers. It does not split existing huge pages. Direct library imports and
other module entrypoints do not apply this policy automatically.

Expected startup record:

```text
memory.thp status=disabled scope=process inherited=true readback=1
```

Verify the actual main process on the Docker host:

```sh
pid=$(docker inspect hoast --format '{{.State.Pid}}')
grep '^THP_enabled:' /proc/"$pid"/status
```

The value must be `0`. Disabling THP is a targeted memory-policy experiment, not
a demonstrated cure for native leaks or an assurance that the 5.5 GiB limit is
sufficient. Compare end-to-end latency and memory over long sparse-command runs.

## CPU synthesis primitive-cache policy

Repeated speech with changing tensor shapes can populate large native caches,
even when the application retains only its latest waveform. Identical text does
not imply identical shapes: Melo's stochastic durations change flow/decoder
frame lengths unless the per-request seed is fixed.

Hoast applies two independent controls:

- Every CPU TTS stage compiles with `CPU_RUNTIME_CACHE_CAPACITY` from
  `TTSConfig.cpu_runtime_cache_capacity`, default **32**. This bounds retained
  runtime/snippets-cache records separately per typed category, stage and stream;
  it is not a byte or utterance limit. Zero disables this retention, not live
  buffers or weights. Set it before loading language resources; recreate the
  engine to resize already compiled stages. The accepted integer range is
  0–2147483647, but accepting a large value does not qualify it as memory-safe.
  GPU stages omit the property. This internal OpenVINO control was qualified with
  **2026.3.1**; unsupported versions fail without retrying with native defaults.
  A model-free test compiles a tiny real CPU graph to check compatibility.
- The early process policy sets **both** `ONEDNN_PRIMITIVE_CACHE_CAPACITY=0` and
  `DNNL_PRIMITIVE_CACHE_CAPACITY=0`. This disables oneDNN's independent global
  primitive cache. ONEDNN takes precedence, so both spellings deliberately
  override inherited values. Compose supplies the same environment from process
  startup. CPU-budget setup also requests the policy for direct engine callers.

The oneDNN capacity initializes once. Environment updates cannot clear an already
initialized cache. Embedding applications must call
`hoast.process_policy.configure_cpu_primitive_cache()` **before any OpenVINO CPU
model use**; use a fresh interpreter if the runtime was already initialized.
The policy is process-wide, affects other oneDNN CPU consumers and is inherited
by children. A fork-only child can inherit initialized native state. The
`memory.cpu_primitive_cache status=configured` log confirms requested environment,
not native capacity readback. This policy does not unload models, force GC/heap
trimming, change synthesis RNG, or guarantee a whole-process memory bound.

### Reproduction and causal comparisons, 2026-11-03

Offline CPU experiments used prepared local Melo assets, synthetic English weather
speech, two inference threads, one stream, speed 0.85, disabled THP, a fresh
process per arm, a 4 GiB cgroup cap with zero swap, and a 3 GiB host-MemAvailable
watchdog. Runs were sequential alongside the live service, not an isolated
latency qualification. The initial weather-cache reproduction was separate and
used a 4.5 GiB cap; it aborted on host pressure after about 11 minutes.

The table records cgroup anonymous MiB after the first and 24th synthesis. All
varying-seed arms used identical text and the same seed sequence (42 through 65),
producing the same 13 distinct frame lengths. Cache controls were applied before
model compilation; no automatic release, forced GC or allocator trimming ran
between calls. "Default" in this table means native OpenVINO/oneDNN defaults
(5000/1024), not the smaller Hoast limits described in the tuning section.

| Text / duration seed | CPU runtime cache | oneDNN cache | First MiB | Final MiB |
| -------------------- | ----------------- | ------------ | --------- | --------- |
| Fixed / fixed        | Default           | Default      | 1063      | 1065      |
| Fixed / varying      | Default           | Default      | 1064      | 1927      |
| Fixed / varying      | Disabled          | Default      | 1061      | 1659      |
| Fixed / varying      | Default           | Disabled     | 1063      | 1927      |
| Fixed / varying      | Disabled          | Disabled     | 1120      | 1192      |

In the default varying-shape arm, glibc live allocated bytes rose from **473 to
1299 MiB**; stage-boundary deltas attributed about **798 MiB to the decoder** and
20 MiB to flow after the first call. The decoder's 12 novel frame lengths
accounted for **798.07 MiB** of that growth (median 67.10 MiB each); 11 revisits
to existing lengths accounted for only **0.089 MiB combined**. This ties retention
to new shapes rather than synthesis count alone. Traced Python storage stayed
below 1 MiB (tracing began after the first call). GC changed essentially nothing;
`release_memory()` released about 111 MiB and subsequent `malloc_trim` about
28 MiB, leaving the bulk resident. These are retained native allocations, not
merely Python waveform history or free glibc pages.

With both caches disabled, glibc live bytes rose only **521 to 531 MiB**. The
remaining first-to-last anonymous increase is consistent with allocator/free-page
and buffer high-water effects, rather than the default's per-novel-shape slope;
individual residual allocations were not stack-profiled.
Disabling only oneDNN leaves the CPU runtime caches holding primitives, while
disabling only CPU runtime caches leaves the global oneDNN cache holding them.
After model teardown plus trim, default oneDNN retained about 788 MiB anonymous;
with oneDNN disabled this was about 165 MiB. The ownership and independent cache
layers explain why compiled-model intermediate release alone is insufficient.

Matching native sources establish the mechanism:

- [CPU defaults, 5000 runtime/snippets records](https://github.com/openvinotoolkit/openvino/blob/759c5a6ab8c/src/plugins/intel_cpu/src/config.h#L70-L80).
  Capacity is per typed runtime-cache entry category per execution stream, not
  bytes or a single count of utterances; it is not literally unbounded.
- [CPU property implementation](https://github.com/openvinotoolkit/openvino/blob/759c5a6ab8c/src/plugins/intel_cpu/src/config.cpp#L273-L288)
  and [shape-specific convolution primitives](https://github.com/openvinotoolkit/openvino/blob/759c5a6ab8c/src/plugins/intel_cpu/src/nodes/executors/dnnl/dnnl_convolution_primitive.cpp).
- [Matching oneDNN global cache, default 1024 primitives](https://github.com/openvinotoolkit/oneDNN/blob/f82d833de6f13fac4bb1926d521ca8fec4f4ae01/src/common/primitive_cache.cpp#L71-L81).

Thus this reproducible growth is **pathological native shape-cache retention**,
not evidence of unreachable Python objects accumulating. A sufficiently large
finite cache can still exhaust the container long before reaching its limit.
This isolates the synthesis growth; it does not prove every production OOM has
only this cause.

Disabling CPU runtime/snippets caching changes reuse/code-generation paths.
Waveforms are not bit-identical: four paired seeded outputs had identical
lengths and geometry, maximum absolute sample difference below **8.75e-5**, and
relative RMS error below **5.18e-5** (about 86 dB or better signal-to-error ratio).
Disabling only oneDNN preserved all 24 baseline waveform hashes. Warm median call
times were 4.81 seconds for default caches and 6.30 seconds for both disabled;
host activity differed, including a live-service container-limit OOM and automatic
restart during the default arm, so these are observations, not a controlled
estimate of the latency penalty. That service failure was a `CONSTRAINT_MEMCG`
event, not a host OOM; its journals are retained alongside the probe records.
Cache avoidance trades potential latency for bounded
primitive retention; full application/STT/LLM latency is not qualified here.

A separate **64-call alternating English/Chinese run** exercised the changed
engine directly, with varied text/seeds and no external cache overrides. It
completed successfully in about eight minutes, with 59 distinct utterance frame
tuples. Loading the second language adds native weights and about 140 MB of
traced Python frontend data, so its baseline is not comparable to English-only.
After the first eight calls, post-call anonymous memory ranged **2458–2667 MiB**;
the final value was **2604 MiB**, and the last 16 calls stayed within
2604–2667 MiB. This supports removal of the large novel-shape accumulation, not
perfectly constant RSS or a multi-day stability guarantee. It used the same
4 GiB cap/watchdog, with no between-call GC, native release or heap trim. Cleanup
was measured separately after the final call. Records are in
`fixed-code-varied-bilingual-64/`.

Durable local evidence: `.local/diagnostics/weather-oom-20261103/`, including
`tts_retention_probe.py`, source snapshots, raw native source evidence, complete
stdout/stderr and completion records for `fixed-24`, `varying-seed-24`,
`cache-off-varying-seed-24`, `onednn-off-varying-seed-24`, and
`both-off-varying-seed-24`. `summarize_tts_retention.py` reproduces the memory and
stage summaries. Saved `.npy` files contain synthetic speech only. The probe's
`--mode random` varies deterministic per-call seeds, not text; `--mode varied`
varies both. The first 24-call arms used the preserved pre-policy TTS/runtime
sources; the current engine intentionally overrides inherited cache settings.
Changing environment after initialization is not a valid counterfactual rerun.

### Bounded-cache tuning, 2026-11-03

A separate qualification compared small nonzero bounds with zero/zero. Each
fresh process used the same local EN/ZH assets, speed 0.85, fixed per-case seeds,
two inference threads/cores, disabled THP, 4 GiB hard memory cap, zero swap,
3 GiB host-MemAvailable watchdog and a 15-minute worker deadline. CPU quota was
**200%**, unlike the earlier 100%-quota root-cause runs; their absolute latency
numbers must not be compared directly. The live service was not restarted.

Each revision-2 screen made 40 calls: four bilingual model/frontend warmups,
eight immediate-repeat calls (second repeats scored), eight four-case hot-cycle
calls, twelve varying-text/seed calls, and eight returns to the original hot
cases. Timings cover synthesis only, excluding metric reads, hashing and saved
waveform writes. No forced GC, native release, trimming or allocation tracing
ran between calls. The experiment recorded actual per-stage compile dictionaries
and early oneDNN environment; setting only a core default would not override a
per-compile setting. Revision-1 data is a pilot and excluded from selection.

| CPU entries | Global entries | Hot median s | Novel median s | Max post-call anon MiB | Peak cgroup MiB |
| ----------- | -------------- | ------------ | -------------- | ---------------------- | --------------- |
| 0           | 0              | 2.808        | 2.545          | 2401                   | 2421            |
| 32          | 0              | 2.561        | 2.334          | 2291                   | 2310            |
| 64          | 0              | 2.565        | 2.323          | 2307                   | 2326            |
| 128         | 0              | 2.569        | 2.340          | 2451                   | 2470            |
| 64          | 64             | 2.559        | 2.353          | 2298                   | 2317            |

Larger CPU bounds had no meaningful speed advantage in this workload. Global64
had no demonstrated benefit over global0; two isolated latency spikes account
for much of its higher total time, so the data does not establish that enabling
the global cache itself caused a slowdown. Global caching also affects other
CPU consumers, which this TTS-only benchmark does not qualify.

Three fresh-process zero-versus-32 pairs used order **AB, BA, AB**. Summing the
same 32 scored calls per run (second immediate repeats plus hot, novel and return
phases) gave:

| Pair | Zero total s | CPU32 total s | Reduction | Anonymous peak change MiB |
| ---- | ------------ | ------------- | --------- | ------------------------- |
| 1    | 84.95        | 78.71         | 7.35%     | -110                      |
| 2    | 89.39        | 79.33         | 11.26%    | -85                       |
| 3    | 88.27        | 82.62         | 6.40%     | -123                      |

Hot-cycle median reductions were 8.80%, 10.01% and 7.36%; novel-case reductions
were 8.31%, 11.31% and 8.05%. These are only three independent runs on an active
host, not tightly estimated population performance. The predeclared 10% speed
preference was **not met consistently**. The smaller bound is promising because
of repeatable modest speed gains and lower observed footprint, not because that
speed target was achieved or because it is a global optimum. Anonymous-memory
savings include free-page/high-water differences; they are not all lower live
allocations (the first pair's final live glibc used+mmap difference was about
38.5 MiB).

All complete screening arms had identical 40-call geometry/sample counts/rates.
All positive-CPU arms had identical hashes to one another, but differed from
zero. Eight saved baseline-paired waveforms were finite, with worst absolute
sample error below 2.92e-4 and relative RMS error below 1.42e-4 (about 77 dB
minimum signal-to-error ratio). This is numerical evidence on these fixtures,
not a listening test or universal waveform-equivalence guarantee.

**Selected policy: CPU32/global0.** It is the smallest tested positive CPU bound,
with no meaningful measured benefit from the larger bounds. The choice accepts
the explicitly missed 10% speed preference because all three paired runs showed
modest gains and lower observed memory. It is not a claim of global optimality.
The library exposes the CPU count through `TTSConfig`; the process-wide oneDNN
policy remains zero.

The longer `eviction-cpu32-dnn0` worker completed **156 calls**, including 64
varied bilingual inputs repeated twice, then a return to the original hot cases.
There were 27 distinct EN decoder lengths and 22 ZH decoder lengths—not 64 unique
decoder lengths. All 64 repeated inputs had identical geometry, sample counts
and audio hashes. It peaked at **2473 MiB cgroup charge**, with **2455 MiB maximum
post-call anonymous memory** and **2436 MiB final anonymous memory**; no limit,
OOM, watchdog or deadline event occurred.

Memory was not uniformly flat while caches/buffers populated: corresponding
last-32 cases between the two cycles had median increases of 36.60 MiB anonymous
and 34.71 MiB glibc live used+mmap. However, **within the second cycle's final 32
calls**, anonymous memory decreased 12.32 MiB and glibc live bytes increased only
5.40 MiB. Corresponding final cases 060–063 differed by just **0.014–0.047 MiB**
live bytes between cycles. This supports initial population/high-water growth
followed by late stabilization, not a lifetime byte-bound proof. Returning to
hot cases also incurs a modest transition: one case added about 7.1 MiB live
between return cycles; the others added at most 0.203 MiB.

Four saved post-return waveforms were finite, matched zero-cache output lengths,
and were bit-identical to the corresponding short CPU32 run. Against zero,
maximum absolute difference was below 4.70e-5 and relative RMS below 3.25e-5.
The qualification covers this local CPU model/weather-like workload, not all
possible utterance sizes, GPU behavior, whole-service peaks or multi-day use.

A final fresh-process **26-call actual-default check** completed successfully
with both oneDNN variables initially unset and no experimental policy/property
substitution. All eight EN/ZH CPU compiles requested 32 through the library
configuration, and the library startup policy established global0. Focused
speech/startup/weather/application/memory tests passed **168 cases**, including
scalar type/range/default checks and an isolated real CPU compile. Pyright,
Ruff lint/format and diff checks passed. Independent source/design/evidence
reviews found no blocking issue. Activating the policy in a deployed service
requires a fresh process. Verify startup's `memory.cpu_primitive_cache` record
and `tts2.load ... cpu_runtime_cache_capacity=32` for each CPU language model.

Evidence directory: `.local/diagnostics/tts-cache-bounds-20261103/`. It contains
patchable `cache_bounds_probe.py`, its revision-2 snapshot, `summarize_bounds.py`,
raw stdout/stderr, exact commands/completions, per-run provenance/limits/source
hashes, numerical fixtures and independent review. Model warmup is excluded from
the scored latency table, but included in the kernel's lifetime cgroup peak.

## Observations and cadence

Voice memory observations are disabled by default. Pass `--memory-diagnostics`
to `python -m hoast` to enable the following startup, periodic, and stage records.
The default Compose command does not pass this option. This setting is separate
from `--memory-reclaim`, which opts into GC and allocator trimming.

- `memory.usage`: cheap RSS, thread, Python-block and cgroup counters at voice
  stage boundaries and every 60 seconds. Cgroup records include limit events,
  anonymous/file/shared memory, native huge-page allocation/collapse counters,
  kernel overhead and reclaim activity. Missing optional counters remain `None`.
- `memory.details`: startup and every 60 seconds, with process `smaps_rollup`
  accounting and cgroup memory pressure. These reads use a dedicated diagnostic
  thread rather than the event loop or inference worker.
- `memory.mapping`: bounded largest-anonymous-mapping breakdown at startup and
  every 15 minutes, collected by the same diagnostic thread. Mapping scans are
  intentionally not performed at every inference boundary. Output identifies
  address ranges and backing labels, not allocation contents or call stacks.

Periodic `voice.idle` observations are not proof the process is idle: correlate
with stage/activity records. There is no forced GC/heap trim, allocation tracing,
audio recording, or unbounded in-process sample history. Slow observations can
perturb execution and include timing; memory counter reads are not atomic.

Interpretation:

- Anonymous THP is a **subset** of anonymous memory; do not add them.
- Shared memory overlaps file accounting; do not sum those as disjoint data.
- RSS and cgroup charge differ because of shared/file accounting and other
  processes. Neither alone is a count of live application allocations.
- `memory.events:max` counts limit/reclaim encounters, not OOM kills.
- Lifetime peak at the limit does not measure individual call peaks.
- Constant Python-block counts do not exclude growing native allocations.
- Missing post-stage records can result from SIGKILL; a killed process cannot
  log its own final OOM counter or traceback. This in-process monitor cannot
  survive the kill or reliably capture transient sub-second peaks.

## Preserve the next failure

The user service attaches Compose output to the journal, preserving observations
across container recreation. Docker logs alone cover only the current container.
Journal retention is finite. Export evidence promptly, including the preceding
idle period, and keep exports private: existing application logs may include
spoken requests and local device information.

```sh
mkdir -p .local/diagnostics/oom-next
journalctl --user -u hoast.service --since '2 days ago' --no-pager > .local/diagnostics/oom-next/service.log
journalctl _TRANSPORT=kernel --since '2 days ago' --no-pager > .local/diagnostics/oom-next/kernel.log
```

For a suspected delayed huge-page effect, compare anonymous bytes, huge-page
bytes and collapse-counter **deltas over the same interval**, then inspect which
mappings changed. For growth confined to inference, compare the stage boundaries
with existing capture durations, synthesis metrics and generation records.
A bounded mapping report does not identify allocator ownership by itself; a
subsequent controlled run may require complete `smaps` exports or native profiling.
