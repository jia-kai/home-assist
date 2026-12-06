"""Provider-local discovery for one AirPlay receiver via DNS-SD unicast."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from ipaddress import IPv4Address
from typing import Protocol

from zeroconf import BadTypeInNameException, IPVersion
from zeroconf.asyncio import AsyncServiceInfo

from .airplay_cache import CachedTarget, parse_address

QUERY_TYPES = (
    "_airplay._tcp.local",
    "_raop._tcp.local",
    "_companion-link._tcp.local",
    "_mediaremotetv._tcp.local",
)
QUERY_TIMEOUT = 4  # seconds
REFRESH_INTERVAL = 30  # seconds between completed probes
MAX_MISSES = 3
AIRPLAY_TYPE = f"{QUERY_TYPES[0]}."
RAOP_TYPE = f"{QUERY_TYPES[1]}."

# The public pyatv DNS-SD API returns a NamedTuple with this layout.
type Service = tuple[str, str, IPv4Address | None, int, Mapping[str, str]]


class UnicastResponse(Protocol):
    """The subset of pyatv's unicast response used by the resolver."""

    @property
    def services(self) -> Sequence[Service]:
        """Return the service tuples parsed from the datagrams."""
        ...


type Query = Callable[
    [asyncio.AbstractEventLoop, str, list[str], int, int], Awaitable[UnicastResponse]
]


@dataclass(frozen=True, slots=True)
class DirectRecords:
    """Resolved records for a single AirPlay identity."""

    player_id: str
    """Music Assistant's ap-prefixed, lowercase device identifier."""

    display_name: str
    """Name from AirPlay if present, otherwise the RAOP instance name without its ID."""

    primary: AsyncServiceInfo
    """Playback record used for the receiver address and identity."""

    related: dict[str, AsyncServiceInfo]
    """Resolved playback and optional control records, keyed by fully qualified type."""

    is_unicast: bool = True
    """Whether records are direct rather than a multicast handoff snapshot."""


def _playback_identity(
    kind: str, instance: str, properties: Mapping[str, str | None]
) -> tuple[str, str] | None:
    """Extract the stable player ID and display name from a playback advertisement.

    Args:
        kind:
            Fully qualified AirPlay or RAOP service type.

        instance:
            Instance name without the service type suffix.

        properties:
            Decoded DNS-SD TXT properties (AirPlay uses the device ID).
    """
    if kind == AIRPLAY_TYPE:
        raw_id = properties.get("deviceid") or ""
        if re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", raw_id):
            raw_id = raw_id.replace(":", "")
        name = instance
    else:
        raw_id, _, name = instance.partition("@")
    if name.strip() and re.fullmatch(r"[0-9a-fA-F]{12}", raw_id):
        return f"ap{raw_id.lower()}", name
    return None


def resolve_records(
    services: Iterable[Service], address: IPv4Address
) -> DirectRecords | None:
    """Correlate complete playback records by MAC, not their instance names.

    Args:
        services:
            Services from this host's unicast response; unrelated records and
            incomplete PTRs do not count. Control records must be unambiguous.

        address:
            The queried IPv4 address, which each accepted record must advertise.
    """
    playback: dict[str, dict[str, tuple[AsyncServiceInfo, str]]] = {}
    control: dict[str, list[AsyncServiceInfo]] = {}
    for service in services:
        kind, instance, service_address, port, properties = service
        kind = kind.lower().rstrip(".")
        if (
            kind not in QUERY_TYPES
            or not instance.strip()
            or service_address != address
            or not 0 < port <= 65535
        ):
            continue
        try:
            info = AsyncServiceInfo(
                f"{kind}.",
                f"{instance}.{kind}.",
                port=port,
                properties=dict(properties),
                # pyatv supplies the address, not the SRV target name.
                server=str(address),
                parsed_addresses=[str(address)],
            )
        except BadTypeInNameException, ValueError:
            # A bad instance name or TXT record cannot invalidate its siblings.
            continue
        if info.type not in (AIRPLAY_TYPE, RAOP_TYPE):
            control.setdefault(kind, []).append(info)
        elif identity := _playback_identity(info.type, instance, properties):
            player_id, name = identity
            playback.setdefault(player_id, {})[kind] = (info, name)

    # One queried IP represents one receiver. Do not merge or guess between
    # distinct playback identities on the same address.
    if len(playback) != 1:
        return None
    player_id, endpoints = next(iter(playback.items()))
    primary_type = AIRPLAY_TYPE if QUERY_TYPES[0] in endpoints else RAOP_TYPE
    _, display_name = endpoints[primary_type[:-1]]
    related = {f"{kind}.": endpoint[0] for kind, endpoint in endpoints.items()}
    related.update(
        {f"{kind}.": values[0] for kind, values in control.items() if len(values) == 1}
    )
    return DirectRecords(
        player_id,
        display_name,
        related[primary_type],
        related,
    )


def _native_addresses(info: AsyncServiceInfo) -> set[IPv4Address]:
    """Collect distinct native IPv4 addresses suitable for unicast probes.

    Args:
        info:
            Resolved multicast playback record.
    """
    addresses: set[IPv4Address] = set()
    for value in info.parsed_addresses(IPVersion.V4Only):
        try:
            addresses.add(parse_address(value))
        except ValueError:
            continue
    return addresses


class DirectDiscovery:
    """Probe one receiver, holding off multicast removals during its direct lease."""

    _target: CachedTarget
    """Stable identity and latest confirmed address; replaced on every move."""

    _previous_address: IPv4Address | None
    """Immediately superseded address, excluded from a deferred RAOP move."""

    _save_pending: bool
    """Whether the in-memory target still needs to be persisted."""

    _save: Callable[[CachedTarget], None]
    """Persist a target after its address is confirmed by multicast."""

    _logger: logging.Logger
    """Logger for probe and lease activity."""

    _lock: asyncio.Lock
    """Serializes provider changes against native multicast removals."""

    _leased: bool
    """Whether the target is directly verified, with grace for intermittent failures."""

    _misses: int
    """Consecutive probes without a valid playback identity."""

    _query: Query
    """The provider's pyatv unicast query implementation."""

    _native: dict[str, AsyncServiceInfo]
    """Native playback records for the target, keyed by service instance."""

    _services: set[str]
    """Service types verified by the latest successful unicast probe."""

    def __init__(
        self,
        target: CachedTarget,
        logger: logging.Logger,
        query: Query,
        *,
        save: Callable[[CachedTarget], None],
    ) -> None:
        """Initialize the receiver's discovery state without starting network work.

        Args:
            target:
                Cached stable identity and last known unicast IPv4 address.

            logger:
                The AirPlay provider logger.

            query:
                The DNS-SD query callable taking a loop, host, types, port and timeout.

            save:
                Synchronously persist a changed target; expected write failures raise OSError.
        """
        self._target = target
        self._previous_address = None
        self._save_pending = False
        self._save = save
        self._logger = logger
        self._lock = asyncio.Lock()
        self._leased = False
        self._misses = 0
        self._query = query
        self._native = {}
        self._services = set()

    def owns(self, player_id: str) -> bool:
        """Return whether the receiver is covered by a current direct lease.

        Args:
            player_id:
                Music Assistant player identity to check.
        """
        return self._leased and self._target.player_id == player_id

    def owns_service(self, player_id: str, service_type: str) -> bool:
        """Return whether a particular service should prefer direct records.

        Args:
            player_id:
                Player whose discovery information would be updated.

            service_type:
                Fully qualified DNS-SD service type.
        """
        return self.owns(player_id) and service_type in self._services

    async def remember_native(self, player_id: str, info: AsyncServiceInfo) -> bool:
        """Remember native playback and follow an unambiguous address for the target.

        Return whether the native update should defer to a current direct lease.

        Args:
            player_id:
                Player identity from the native provider callback.

            info:
                Resolved multicast playback record.
        """
        if player_id != self._target.player_id or info.type not in (
            AIRPLAY_TYPE,
            RAOP_TYPE,
        ):
            return self.owns(player_id)
        async with self._lock:
            self._remember_target_native(info)
            return self.owns(player_id)

    def _remember_target_native(self, info: AsyncServiceInfo) -> None:
        """Track a target announcement and perform any movement under the discovery lock.

        Args:
            info:
                Native AirPlay or RAOP record reported for the target identity.
        """
        player_id = self._target.player_id
        suffix = f".{info.type}"
        identity = _playback_identity(
            info.type, info.get_name(), info.decoded_properties
        )
        if (
            not info.name.lower().endswith(suffix)
            or not (info.server and info.server.strip())
            or not info.port
            or not 0 < info.port <= 65535
            or identity is None
            or identity[0] != player_id
            or not info.parsed_addresses()
        ):
            self._native.pop(info.name.lower(), None)
            return
        self._native[info.name.lower()] = info

        addresses = _native_addresses(info)
        if self._target.address not in addresses:
            if len(addresses) != 1:
                return
            if info.type == RAOP_TYPE and self._has_native_airplay_address():
                return
            self._move(next(iter(addresses)))
        self._persist_target()

    def _move(self, address: IPv4Address) -> None:
        """Replace the current probe target under the lock without releasing its lease.

        Args:
            address:
                Address confirmed by native playback and different from the current IP.
        """
        self._logger.info(
            "AirPlay receiver %s moved from %s to %s",
            self._target.player_id,
            self._target.address,
            address,
        )
        self._previous_address = self._target.address
        self._target = CachedTarget(self._target.player_id, address)
        self._save_pending = True
        self._misses = 0

    def _persist_target(self) -> None:
        """Save a pending move, leaving it pending if the write fails."""
        if self._save_pending:
            try:
                self._save(self._target)
            except OSError as err:
                self._logger.warning(
                    "Could not save AirPlay receiver %s at %s: %s",
                    self._target.player_id,
                    self._target.address,
                    err,
                )
            else:
                self._save_pending = False

    def _has_native_airplay_address(self) -> bool:
        """Check if AirPlay already confirms one usable address or the current IP."""
        for info in self._native.values():
            if info.type == AIRPLAY_TYPE:
                addresses = _native_addresses(info)
                if len(addresses) == 1 or self._target.address in addresses:
                    return True
        return False

    async def native_remove(
        self, name: str, player_id: str | None, remove: Callable[[str], Awaitable[None]]
    ) -> None:
        """Allow an ordinary multicast removal unless unicast verifies this player.

        Args:
            name:
                Full multicast service name supplied by the removal event.

            player_id:
                Identity from the event, if available without a cached record.

            remove:
                Upstream teardown for an unavailable player.
        """
        async with self._lock:
            tracked = self._native.pop(name.lower(), None)
            if tracked is not None:
                player_id = self._target.player_id
                if (
                    tracked.type == AIRPLAY_TYPE
                    and not self._has_native_airplay_address()
                ):
                    self._reconsider_raop()
            if player_id is None:
                return
            if self.owns(player_id):
                self._logger.debug(
                    "Ignoring multicast removal of directly discovered %s", player_id
                )
            elif not (tracked and self._native_at_target()):
                await remove(player_id)

    def _reconsider_raop(self) -> None:
        """Follow a single deferred RAOP address after preferred AirPlay disappears."""
        addresses: set[IPv4Address] = set()
        for info in self._native.values():
            if info.type == RAOP_TYPE:
                addresses.update(_native_addresses(info))
        if len(addresses) == 1:
            address = next(iter(addresses))
            if address not in (self._target.address, self._previous_address):
                self._move(address)
                self._persist_target()

    async def run(
        self,
        publish: Callable[[DirectRecords], Awaitable[None]],
        remove: Callable[[str], Awaitable[None]],
    ) -> None:
        """Probe immediately, refresh periodically, and run until cancelled by unload.

        Args:
            publish:
                Apply verified records through the provider's existing player setup.

            remove:
                Apply upstream teardown after the direct lease expires.
        """
        while True:
            target = self._target
            records = await self._probe(target.address)
            try:
                await self._reconcile(target, records, publish, remove)
            except Exception:
                # Provider/controller operations should not strand a direct lease.
                self._logger.exception(
                    "Could not apply direct AirPlay discovery for %s", target.address
                )
            await asyncio.sleep(REFRESH_INTERVAL)

    async def _probe(self, address: IPv4Address) -> DirectRecords | None:
        """Query one host and return its complete, correlated records.

        Args:
            address:
                Snapshot of the target address when this probe started.
        """
        try:
            response = await self._query(
                asyncio.get_running_loop(),
                str(address),
                list(QUERY_TYPES),
                5353,
                QUERY_TIMEOUT,
            )
            return resolve_records(response.services, address)
        except (OSError, TimeoutError, ValueError) as err:
            self._logger.debug("Direct AirPlay probe for %s failed: %s", address, err)
            return None

    async def _reconcile(
        self,
        target: CachedTarget,
        records: DirectRecords | None,
        publish: Callable[[DirectRecords], Awaitable[None]],
        remove: Callable[[str], Awaitable[None]],
    ) -> None:
        """Refresh or expire the lease without applying obsolete probe results.

        Args:
            target:
                Target object captured at probe start, also distinguishing moves back to the same IP.

            records:
                Verified playback identity and services, or None for a failed probe.

            publish:
                Apply service records to the corresponding player.

            remove:
                Mark a previously verified player unavailable.
        """
        async with self._lock:
            if target is not self._target:
                return
            if records is None or records.player_id != target.player_id:
                if self._leased:
                    self._misses += 1
                    if self._misses >= MAX_MISSES:
                        await self._release(publish, remove)
                        self._leased = False
                        self._services.clear()
                return
            self._misses = 0
            if not self._leased:
                self._logger.info("Found direct AirPlay receiver at %s", target.address)
                self._leased = True
            self._services = set(records.related)
            await publish(records)

    async def _release(
        self,
        publish: Callable[[DirectRecords], Awaitable[None]],
        remove: Callable[[str], Awaitable[None]],
    ) -> None:
        """Hand the player to live multicast discovery, or remove it if unavailable.

        Args:
            publish:
                Apply current native records in place without unregistering the player.

            remove:
                Apply native teardown when neither discovery path sees the player.
        """
        player_id = self._target.player_id
        # Sibling services may still hold addresses from before a move.
        related = self._native_at_target()
        if not related:
            self._logger.info(
                "Direct AirPlay receiver %s is no longer responding",
                self._target.address,
            )
            await remove(player_id)
            return
        primary = related.get(AIRPLAY_TYPE) or related[RAOP_TYPE]
        instance = primary.name[: -len(primary.type) - 1]
        display_name = (
            instance.partition("@")[2] if primary.type == RAOP_TYPE else instance
        )
        self._logger.debug(
            "Releasing direct AirPlay lease for %s to multicast", player_id
        )
        await publish(
            DirectRecords(player_id, display_name, primary, related, is_unicast=False)
        )

    def _native_at_target(self) -> dict[str, AsyncServiceInfo]:
        """Return live native playback records that advertise the current IPv4."""
        address = str(self._target.address)
        return {
            info.type: info
            for info in self._native.values()
            if address in info.parsed_addresses(IPVersion.V4Only)
        }
