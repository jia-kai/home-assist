"""Offline checks for direct AirPlay records, discovery leases, and installation."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from zeroconf.asyncio import AsyncServiceInfo

from music import airplay_direct as direct
from music import install_airplay_direct as installer
from music.airplay_cache import CachedTarget

ADDRESS = IPv4Address("192.0.2.50")
NEW_ADDRESS = IPv4Address("192.0.2.51")
OTHER_ADDRESS = IPv4Address("192.0.2.52")
TARGET = CachedTarget("ap020000000001", ADDRESS)
LOGGER = logging.getLogger(__name__)
AIRPLAY, RAOP, COMPANION, MRP = direct.QUERY_TYPES
AIRPLAY_RECORD: direct.Service = (
    AIRPLAY,
    "Test Kitchen",
    ADDRESS,
    7000,
    {"deviceid": "02:00:00:00:00:01", "model": "AudioAccessory6,1"},
)
RAOP_RECORD: direct.Service = (
    RAOP,
    "020000000001@Test Kitchen (4973)",
    ADDRESS,
    7000,
    {"et": "0,4"},
)
CONTROL_RECORD: direct.Service = (
    COMPANION,
    "Test Kitchen",
    ADDRESS,
    49153,
    {"rpfl": "0x200"},
)


def native_service(
    addresses: list[str],
    *,
    service: direct.Service = AIRPLAY_RECORD,
    server: str | None = "Kitchen.local.",
    port: int = 7000,
) -> AsyncServiceInfo:
    """Build a native resolved playback advertisement around the supplied addresses.

    Args:
        addresses:
            Addresses advertised by the SRV target in this announcement.

        service:
            Service type, instance name and TXT properties to use.

        server:
            SRV target, or None to simulate a missing SRV record.

        port:
            SRV port, with zero representing an unusable announcement.
    """
    kind, instance, _, _, properties = service
    return AsyncServiceInfo(
        f"{kind}.",
        f"{instance}.{kind}.",
        parsed_addresses=addresses,
        properties=dict(properties),
        server=server,
        port=port,
    )


@dataclass(frozen=True, slots=True)
class Response:
    """Offline DNS-SD response accepted by the query interface."""

    services: tuple[direct.Service, ...]
    """Service tuples returned by the simulated query."""


def test_resolve_real_records_without_using_instance_name_for_correlation() -> None:
    """Use verified IP, TXT, ports and MAC despite differing advertised names."""
    wrong_host = (MRP, "Unrelated", IPv4Address("192.0.2.51"), 49154, {})
    placeholder = (MRP, "Test Kitchen", None, 0, {})
    invalid_name = (MRP, "x" * 64, ADDRESS, 49154, {})
    result = direct.resolve_records(
        [
            RAOP_RECORD,
            wrong_host,
            placeholder,
            CONTROL_RECORD,
            invalid_name,
            AIRPLAY_RECORD,
        ],
        ADDRESS,
    )
    assert result is not None
    assert result.player_id == "ap020000000001"
    assert result.display_name == "Test Kitchen"
    assert set(result.related) == {f"{kind}." for kind in (AIRPLAY, RAOP, COMPANION)}
    assert result.primary is result.related[f"{AIRPLAY}."]
    assert result.primary.server == str(ADDRESS)
    assert result.primary.parsed_addresses() == [str(ADDRESS)]
    assert result.primary.decoded_properties == AIRPLAY_RECORD[-1]
    assert result.related[f"{RAOP}."].name == f"{RAOP_RECORD[1]}.{RAOP}."
    assert result.related[f"{COMPANION}."].port == CONTROL_RECORD[3]


def test_partial_or_ambiguous_records() -> None:
    """Allow one legitimate playback service, never conflate distinct devices."""
    assert direct.resolve_records([CONTROL_RECORD], ADDRESS) is None
    assert (
        direct.resolve_records(
            [(AIRPLAY, "Missing identity", ADDRESS, 7000, {})], ADDRESS
        )
        is None
    )
    unrelated_raop = (RAOP, "020000000002@Other Kitchen", ADDRESS, 7000, {})
    assert direct.resolve_records([AIRPLAY_RECORD, unrelated_raop], ADDRESS) is None
    result = direct.resolve_records([RAOP_RECORD], ADDRESS)
    assert result is not None and result.display_name == "Test Kitchen (4973)"


def test_lease_survives_transient_misses_and_does_not_shadow_other_players() -> None:
    """Remove a target only after consecutive failures; allow unrelated removals."""
    records = direct.resolve_records([AIRPLAY_RECORD, CONTROL_RECORD], ADDRESS)
    assert records is not None
    query = AsyncMock()
    publish, remove = AsyncMock(), AsyncMock()

    async def exercise() -> None:
        """Check grace, refresh, expiry, and rediscovery using deterministic probes."""
        worker = direct.DirectDiscovery(TARGET, LOGGER, query, save=Mock())
        player_id = records.player_id
        await worker._reconcile(TARGET, records, publish, remove)
        assert worker.owns_service(player_id, f"{COMPANION}.")
        assert not worker.owns_service(player_id, f"{MRP}.")
        await worker.native_remove(RAOP_RECORD[1], player_id, remove)
        await worker.native_remove("Other", "apother", remove)
        remove.assert_awaited_once_with("apother")
        remove.reset_mock()
        for _ in range(direct.MAX_MISSES - 1):
            await worker._reconcile(TARGET, None, publish, remove)
        remove.assert_not_awaited()
        await worker._reconcile(TARGET, records, publish, remove)
        assert publish.await_count == 2
        for _ in range(direct.MAX_MISSES - 1):
            await worker._reconcile(TARGET, None, publish, remove)
        remove.assert_not_awaited()
        await worker._reconcile(TARGET, None, publish, remove)
        remove.assert_awaited_once_with(player_id)
        assert not worker.owns(player_id)
        await worker._reconcile(TARGET, records, publish, remove)
        assert worker.owns(player_id)
        assert publish.await_count == 3

    asyncio.run(exercise())


def test_expiring_lease_hands_back_to_latest_multicast_service() -> None:
    """Keep the player in place if native discovery still has a live record."""
    records = direct.resolve_records([AIRPLAY_RECORD, RAOP_RECORD], ADDRESS)
    assert records is not None
    query, publish, remove = AsyncMock(), AsyncMock(), AsyncMock()
    native_record: direct.Service = (
        AIRPLAY,
        "Native Kitchen",
        ADDRESS,
        7000,
        AIRPLAY_RECORD[-1],
    )
    native = native_service([str(ADDRESS)], service=native_record)
    native_updated = native_service([str(ADDRESS)], service=native_record, port=7001)

    async def exercise() -> None:
        """Track multicast before and during direct ownership, then apply its latest data."""
        worker = direct.DirectDiscovery(TARGET, LOGGER, query, save=Mock())
        player_id = records.player_id
        assert not await worker.remember_native(player_id, native)
        await worker._reconcile(TARGET, records, publish, remove)
        assert await worker.remember_native(player_id, native_updated)
        await worker.native_remove(f"{RAOP_RECORD[1]}.{RAOP}.", player_id, remove)
        for _ in range(direct.MAX_MISSES):
            await worker._reconcile(TARGET, None, publish, remove)
        assert publish.await_count == 2
        expected = direct.DirectRecords(
            player_id,
            "Native Kitchen",
            native_updated,
            {f"{AIRPLAY}.": native_updated},
            False,
        )
        publish.assert_awaited_with(expected)
        remove.assert_not_awaited()
        assert not worker.owns(player_id)
        # An AirPlay goodbye may contain no explicit player ID.
        await worker.native_remove(native.name, None, remove)
        remove.assert_awaited_once_with(player_id)

    asyncio.run(exercise())


def test_worker_cancelled_during_probe() -> None:
    """Cancel the in-flight unicast request without publishing or unregistering."""
    publish, remove = AsyncMock(), AsyncMock()

    async def exercise() -> None:
        """Observe the query contract and cancellation at the sleeping query."""
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def query(
            loop: asyncio.AbstractEventLoop,
            target: str,
            types: list[str],
            port: int,
            timeout: int,
        ) -> direct.UnicastResponse:
            """Model an outstanding DNS-SD request.

            Args:
                loop:
                    Event loop that owns the query.

                target:
                    Configured unicast endpoint.

                types:
                    Service types requested in the query.

                port:
                    Destination DNS-SD port.

                timeout:
                    Deadline supplied to pyatv in seconds.
            """
            assert loop is asyncio.get_running_loop()
            assert (target, types, port, timeout) == (
                str(ADDRESS),
                list(direct.QUERY_TYPES),
                5353,
                4,
            )
            started.set()
            try:
                return await asyncio.Future[direct.UnicastResponse]()
            finally:
                cancelled.set()

        worker = direct.DirectDiscovery(TARGET, LOGGER, query, save=Mock())
        task = asyncio.create_task(worker.run(publish, remove))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        publish.assert_not_awaited()
        remove.assert_not_awaited()

    asyncio.run(exercise())


def test_address_moves_only_on_complete_unambiguous_target_advertisement() -> None:
    """Ignore other identities and incomplete or ambiguous records; allow RAOP-only."""

    async def exercise() -> None:
        """Process announcements at the target or a competing endpoint."""
        save = Mock()
        worker = direct.DirectDiscovery(TARGET, LOGGER, AsyncMock(), save=save)
        new = str(NEW_ADDRESS)
        other: direct.Service = (RAOP, "020000000002@Other", ADDRESS, 7000, {})
        missing_id: direct.Service = (AIRPLAY, "Missing identity", ADDRESS, 7000, {})
        for player_id, info in (
            ("ap020000000002", native_service([new], service=other)),
            (TARGET.player_id, native_service([new], service=other)),
            (TARGET.player_id, native_service([new], service=missing_id)),
            (TARGET.player_id, native_service([new], server=None)),
            (TARGET.player_id, native_service([new], port=0)),
            (
                TARGET.player_id,
                native_service(["::1", "224.0.0.1", "0.0.0.0", "255.255.255.255"]),
            ),
            (TARGET.player_id, native_service([new, str(OTHER_ADDRESS)])),
            (TARGET.player_id, native_service([new, str(ADDRESS)])),
        ):
            assert not await worker.remember_native(player_id, info)
            save.assert_not_called()

        # Without a usable AirPlay address, a single usable RAOP IPv4 is sufficient.
        ambiguous_airplay = native_service([new, str(OTHER_ADDRESS)])
        await worker.remember_native(TARGET.player_id, ambiguous_airplay)
        raop = native_service([new, "::1", "224.0.0.1"], service=RAOP_RECORD)
        assert not await worker.remember_native(TARGET.player_id, raop)
        save.assert_called_once_with(CachedTarget(TARGET.player_id, NEW_ADDRESS))
        await worker.remember_native(TARGET.player_id, raop)
        save.assert_called_once()

    asyncio.run(exercise())


def test_save_failure_keeps_current_address_and_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed cache write must not roll the in-memory receiver back.

    Args:
        caplog:
            Capture the expected recoverable persistence warning.
    """

    async def exercise() -> None:
        """Retry persistence on a confirming announcement but not after success."""
        save = Mock(side_effect=[PermissionError("read-only cache"), None])
        logger = logging.getLogger("test-airplay-cache-write")
        worker = direct.DirectDiscovery(TARGET, logger, AsyncMock(), save=save)
        updated = CachedTarget(TARGET.player_id, NEW_ADDRESS)
        logger.addHandler(caplog.handler)
        try:
            await worker.remember_native(
                TARGET.player_id, native_service([str(NEW_ADDRESS)])
            )
        finally:
            logger.removeHandler(caplog.handler)
        assert worker._target == updated
        assert "read-only cache" in caplog.text
        await worker.remember_native(
            TARGET.player_id, native_service([str(NEW_ADDRESS), str(ADDRESS)])
        )
        assert save.call_count == 2
        save.assert_called_with(updated)
        await worker.remember_native(
            TARGET.player_id, native_service([str(NEW_ADDRESS)])
        )
        assert save.call_count == 2

    asyncio.run(exercise())


def test_late_raop_cannot_revert_or_receive_handoff_after_airplay_move() -> None:
    """A live AirPlay move wins over stale RAOP; never hand back to its superseded IP."""
    original = direct.resolve_records([AIRPLAY_RECORD], ADDRESS)
    assert original is not None
    publish, remove = AsyncMock(), AsyncMock()
    save = Mock()

    async def exercise() -> None:
        """Expire a direct lease after AirPlay has moved and disappeared again."""
        worker = direct.DirectDiscovery(TARGET, LOGGER, AsyncMock(), save=save)
        await worker._reconcile(TARGET, original, publish, remove)
        airplay = native_service([str(NEW_ADDRESS)])
        raop = native_service([str(ADDRESS)], service=RAOP_RECORD)
        assert await worker.remember_native(TARGET.player_id, airplay)
        updated = worker._target
        assert await worker.remember_native(TARGET.player_id, raop)
        assert worker._target is updated
        save.assert_called_once_with(CachedTarget(TARGET.player_id, NEW_ADDRESS))
        await worker.native_remove(airplay.name, None, remove)
        for _ in range(direct.MAX_MISSES):
            await worker._reconcile(updated, None, publish, remove)
        publish.assert_awaited_once_with(original)
        remove.assert_awaited_once_with(TARGET.player_id)

    asyncio.run(exercise())


def test_airplay_goodbye_reconsiders_deferred_raop_move() -> None:
    """Follow a known new RAOP IPv4 when the preferred AirPlay record is removed."""
    save, remove = Mock(), AsyncMock()

    async def exercise() -> None:
        """Observe a RAOP announcement followed only by an AirPlay goodbye."""
        worker = direct.DirectDiscovery(TARGET, LOGGER, AsyncMock(), save=save)
        airplay = native_service([str(ADDRESS)])
        raop = native_service([str(NEW_ADDRESS)], service=RAOP_RECORD)
        assert not await worker.remember_native(TARGET.player_id, airplay)
        assert not await worker.remember_native(TARGET.player_id, raop)
        save.assert_not_called()
        await worker.native_remove(airplay.name, None, remove)
        updated = CachedTarget(TARGET.player_id, NEW_ADDRESS)
        save.assert_called_once_with(updated)
        assert worker._target == updated
        remove.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("stale_services", [(AIRPLAY_RECORD,), ()])
@pytest.mark.parametrize("move_back", [False, True])
def test_worker_discards_in_flight_results_after_move(
    stale_services: tuple[direct.Service, ...],
    move_back: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discard both successes and misses from the superseded probe.

    Args:
        stale_services:
            Valid old-address data or an empty failed response.

        move_back:
            Whether the receiver moves back to the original address before the probe returns.

        monkeypatch:
            Shorten the probe interval and let one counted miss expire the lease.
    """
    monkeypatch.setattr(direct, "REFRESH_INTERVAL", 0)
    monkeypatch.setattr(direct, "MAX_MISSES", 1)
    original = direct.resolve_records([AIRPLAY_RECORD], ADDRESS)
    assert original is not None

    async def exercise() -> None:
        """Pause two queries independently to observe publication around the move."""
        started = [asyncio.Event(), asyncio.Event()]
        responses = [asyncio.Future[Response](), asyncio.Future[Response]()]
        hosts: list[str] = []
        publish, remove = AsyncMock(), AsyncMock()
        refreshed = asyncio.Event()

        async def query(
            loop: asyncio.AbstractEventLoop,
            host: str,
            types: list[str],
            port: int,
            timeout: int,
        ) -> direct.UnicastResponse:
            """Return the separately controlled response for each of the first two queries.

            Args:
                loop:
                    Event loop that owns the request.

                host:
                    Probe address to record for assertions.

                types:
                    Service types requested over DNS-SD.

                port:
                    UDP destination port.

                timeout:
                    Query timeout in seconds.
            """
            index = len(hosts)
            hosts.append(host)
            if index < len(started):
                started[index].set()
                return await responses[index]
            return await asyncio.Future[Response]()

        async def on_publish(records: direct.DirectRecords) -> None:
            """Notify the test when the first fresh result has been published.

            Args:
                records:
                    Verified discovery data applied to the mock provider.
            """
            await publish(records)
            refreshed.set()

        worker = direct.DirectDiscovery(TARGET, LOGGER, query, save=Mock())
        await worker._reconcile(TARGET, original, publish, remove)
        publish.reset_mock()
        task = asyncio.create_task(worker.run(on_publish, remove))
        try:
            await asyncio.wait_for(started[0].wait(), 1)
            await worker.remember_native(
                TARGET.player_id, native_service([str(NEW_ADDRESS)])
            )
            expected_address = ADDRESS if move_back else NEW_ADDRESS
            if move_back:
                await worker.remember_native(
                    TARGET.player_id, native_service([str(ADDRESS)])
                )
            responses[0].set_result(Response(stale_services))
            await asyncio.wait_for(started[1].wait(), 1)
            assert hosts == [str(ADDRESS), str(expected_address)]
            publish.assert_not_awaited()
            remove.assert_not_awaited()

            refreshed_record: direct.Service = (
                AIRPLAY,
                "Refreshed Kitchen",
                expected_address,
                7001,
                AIRPLAY_RECORD[-1],
            )
            responses[1].set_result(Response((refreshed_record,)))
            await asyncio.wait_for(refreshed.wait(), 1)
            publish.assert_awaited_once()
            assert publish.await_args is not None
            applied = publish.await_args.args[0]
            assert applied.player_id == TARGET.player_id
            assert applied.display_name == refreshed_record[1]
            assert applied.primary.parsed_addresses() == [str(expected_address)]
            assert applied.primary.port == refreshed_record[3]
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(exercise())


def test_native_movement_waits_for_in_flight_application() -> None:
    """Serialize target movement with provider application, not unrelated announcements."""
    original = direct.resolve_records([AIRPLAY_RECORD], ADDRESS)
    assert original is not None
    save = Mock()

    async def exercise() -> None:
        """Hold provider registration open while a native announcement arrives."""
        entered, resume, movement_started = (asyncio.Event() for _ in range(3))
        worker = direct.DirectDiscovery(TARGET, LOGGER, AsyncMock(), save=save)
        moved = native_service([str(NEW_ADDRESS)])

        async def publish(records: direct.DirectRecords) -> None:
            """Wait until the test lets provider registration finish.

            Args:
                records:
                    Original direct records being applied to the provider.
            """
            assert records is original
            entered.set()
            await resume.wait()
            assert worker._target is TARGET

        async def move() -> bool:
            """Signal arrival of native movement and return its ownership result."""
            movement_started.set()
            return await worker.remember_native(TARGET.player_id, moved)

        reconcile = asyncio.create_task(
            worker._reconcile(TARGET, original, publish, AsyncMock())
        )
        await asyncio.wait_for(entered.wait(), 1)
        movement = asyncio.create_task(move())
        await asyncio.wait_for(movement_started.wait(), 1)
        assert not movement.done()
        save.assert_not_called()
        assert not await asyncio.wait_for(
            worker.remember_native("ap020000000002", moved), 1
        )
        resume.set()
        await reconcile
        assert await movement
        save.assert_called_once_with(CachedTarget(TARGET.player_id, NEW_ADDRESS))

    asyncio.run(exercise())


def test_unicast_never_acquires_or_switches_to_another_identity() -> None:
    """If a DHCP address is reused, treat its new receiver as a probe miss."""
    correct = direct.resolve_records([AIRPLAY_RECORD], ADDRESS)
    other: direct.Service = (RAOP, "020000000002@Other", ADDRESS, 7000, {})
    mismatch = direct.resolve_records([other], ADDRESS)
    assert correct is not None and mismatch is not None
    save, publish, remove = Mock(), AsyncMock(), AsyncMock()

    async def exercise() -> None:
        """Reject the mismatch both without a lease and after lease acquisition."""
        worker = direct.DirectDiscovery(TARGET, LOGGER, AsyncMock(), save=save)
        await worker._reconcile(TARGET, mismatch, publish, remove)
        assert not worker.owns(mismatch.player_id)
        publish.assert_not_awaited()
        await worker._reconcile(TARGET, correct, publish, remove)
        for _ in range(direct.MAX_MISSES):
            await worker._reconcile(TARGET, mismatch, publish, remove)
        publish.assert_awaited_once_with(correct)
        remove.assert_awaited_once_with(TARGET.player_id)
        assert not worker.owns(mismatch.player_id)
        assert not worker.owns(TARGET.player_id)
        save.assert_not_called()

    asyncio.run(exercise())


def test_installer_rejects_wrong_digest_without_writing(tmp_path: Path) -> None:
    """A mismatched provider must not be modified or install a helper.

    Args:
        tmp_path:
            Isolated installation directory.
    """
    path = tmp_path / "provider.py"
    path.write_text("unreviewed upstream source\n", encoding="utf-8")
    with pytest.raises(
        RuntimeError, match="Unsupported Music Assistant AirPlay provider.py revision"
    ):
        installer.install(path, tmp_path)
    assert path.read_text(encoding="utf-8") == "unreviewed upstream source\n"
    assert not (tmp_path / "airplay_direct.py").exists()


def test_installer_checks_unique_hunks_and_installs_completed_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apply a reviewed fixture diff and reject ambiguous hunks.

    Args:
        tmp_path:
            Isolated build context and target directory.

        monkeypatch:
            Fixture overriding the digest with the reviewed fixture hash.
    """
    source = b"value = 1\nthird = 3\n"
    patch = "--- provider.py\n+++ provider.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n@@ -2 +2 @@\n-third = 3\n+fourth = 4\n"
    with pytest.raises(RuntimeError, match="must match exactly once"):
        installer.apply_patch(source.decode() + "value = 1\n", patch)
    monkeypatch.setattr(
        installer, "EXPECTED_SHA256", hashlib.sha256(source).hexdigest()
    )
    bundle, target = tmp_path / "bundle", tmp_path / "installed"
    bundle.mkdir()
    target.mkdir()
    provider = target / "provider.py"
    provider.write_bytes(source)
    (bundle / "airplay_direct.patch").write_text(patch, encoding="utf-8")
    helper = bundle / "airplay_direct.py"
    helper.write_text("helper = True\n", encoding="utf-8")
    cache = bundle / "airplay_cache.py"
    cache.write_text("cache = True\n", encoding="utf-8")
    installer.install(provider, bundle)
    assert provider.read_text(encoding="utf-8") == "value = 2\nfourth = 4\n"
    assert (target / helper.name).read_bytes() == helper.read_bytes()
    assert (target / cache.name).read_bytes() == cache.read_bytes()
