"""Store only the identity and probe address for one AirPlay receiver.

To seed a fresh installation, put a JSON object in the cache file, e.g.
``{"player_id": "ap725256ece82b", "address": "192.0.2.50"}``. The ID is
``ap`` followed by twelve lowercase hexadecimal digits.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True, slots=True)
class CachedTarget:
    """Receiver identity and IPv4 address to use for direct probes."""

    player_id: str
    """Music Assistant ID: ap followed by twelve lowercase hexadecimal digits."""

    address: IPv4Address
    """Last known IPv4 address of the receiver."""


def parse_address(value: object) -> IPv4Address:
    """Return a probe address; raise ValueError for non-unicast IPv4 values.

    Args:
        value:
            IPv4 literal string or a parsed IPv4Address.
    """
    if isinstance(value, (str, IPv4Address)):
        try:
            address = IPv4Address(value)
        except ValueError as error:
            raise ValueError("expected a unicast IPv4 address") from error
        if not (
            address.is_unspecified or address.is_multicast or int(address) == 0xFFFFFFFF
        ):
            return address
    raise ValueError("expected a unicast IPv4 address")


def _player_id(value: object) -> str:
    """Validate a player ID without changing its canonical representation.

    Args:
        value:
            Candidate Music Assistant player ID.
    """
    if not isinstance(value, str) or not re.fullmatch(r"ap[0-9a-f]{12}", value):
        raise ValueError("player_id must be 'ap' followed by 12 lowercase hex digits")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode an object without silently preferring one of its duplicate keys.

    Args:
        pairs:
            Ordered JSON object members before conversion to a dictionary.
    """
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def load_target(path: Path) -> CachedTarget | None:
    """Read a target without writing or performing network activity.

    Args:
        path:
            Cache file containing the identity/address object.

    Returns:
        The target, or None if the file does not exist.

    Raises:
        ValueError: The file contents are malformed or do not identify one target.
        OSError: The file exists but could not be read.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError as error:
        raise ValueError(
            f"Invalid AirPlay target cache {path}: expected UTF-8"
        ) from error
    try:
        data: object = json.loads(text, object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or data.keys() != {"player_id", "address"}:
            raise ValueError("expected an object with only 'player_id' and 'address'")
        return CachedTarget(
            _player_id(data["player_id"]), parse_address(data["address"])
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid AirPlay target cache {path}: {error}") from error


def save_target(path: Path, target: CachedTarget) -> None:
    """Atomically replace the cache with the identity and latest probe address.

    Args:
        path:
            Destination file in an existing writable directory.

        target:
            Receiver identity and current IPv4 address to persist.

    Raises:
        ValueError: The identity or address is invalid.
        OSError: The replacement could not be written; the previous file is intact.
    """
    data = {
        "player_id": _player_id(target.player_id),
        "address": str(parse_address(target.address)),
    }
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(data, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
