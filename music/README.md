# Custom Music Assistant image

The image layers the AirPlay AEC bridge, optional direct AirPlay discovery, and
a Spotify daylist cache patch onto Music Assistant. The Dockerfile pins the
upstream image by digest. The patch installers verify the exact upstream source
SHA-256 and fail the build if the source has changed. To upgrade, review the new
upstream code and cache semantics, update the base image version and digest,
update the source guards, adapt patches as needed, and rerun their tests and
the image build. Do not simply update a hash without reviewing the changes.

## Receiver cache

Music Assistant listens for native AirPlay mDNS announcements on the host
network. For one HomePod with unreliable multicast discovery, place its Music
Assistant player ID and last known IPv4 address in `homepod-mdns.json` in the
Music Assistant data directory (`/data` in Docker). For example:

```json
{"player_id": "ap001122334455", "address": "192.168.1.50"}
```

Music Assistant reads this file on startup and queries that address directly on
UDP 5353. It verifies the player ID in the response. A valid multicast
announcement with a new IPv4 address for the same player updates the file for
future probes and restarts. Music Assistant never advertises cached receiver
records. Without a cache file, it uses native multicast discovery alone.

## Spotify daylist

The Spotify patch sets `allow_bypass=True` only for raw responses whose endpoint
is exactly `playlists/37i9dQZF1EP6YuccBxUcC1/items`. In an MA refresh context
where `BYPASS_CACHE` is true, cached pages are missed, fetched again, and
written back to the usual cache keys. Outside that context, they retain normal
cache behavior. All other endpoints retain `allow_bypass=False`. The provider
fetches playlist pagination metadata on page zero and reuses an in-memory
snapshot for later pages; this patch does not change that behavior or bypass
other caching layers.

## Build and verify

Build without starting or restarting a service:

```sh
docker build -t home-assist/music-assistant-aec:reviewed music
.venv/bin/pytest -q tests/test_aec_reference_patch.py tests/test_spotify_daylist_patch.py tests/test_airplay_cache.py tests/test_airplay_direct.py
```

Building does not deploy the image. Review and explicitly deploy separately.
