"""Offline validation and atomic-update checks for the AirPlay target cache."""

from __future__ import annotations

import json
from ipaddress import IPv4Address
from pathlib import Path

import pytest

from music.airplay_cache import CachedTarget, load_target, parse_address, save_target

PLAYER_ID = "ap725256ece82b"
TARGET = CachedTarget(PLAYER_ID, IPv4Address("192.0.2.50"))
UPDATED = CachedTarget(PLAYER_ID, IPv4Address("192.0.2.51"))


def test_missing_then_manually_seeded_cache(tmp_path: Path) -> None:
    """An absent cache returns None, and reading a manual seed leaves it untouched.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.
    """
    path = tmp_path / "homepod-mdns.json"
    assert load_target(path) is None
    assert not path.exists()
    seed = '{"player_id":"ap725256ece82b","address":"192.0.2.50"}'
    path.write_text(seed, encoding="utf-8")
    assert load_target(path) == TARGET
    assert path.read_text(encoding="utf-8") == seed


@pytest.mark.parametrize(
    "raw",
    [
        "null",
        "[]",
        '[{"player_id":"ap725256ece82b","address":"192.0.2.50"}]',
        '{"player_id":"ap725256ece82b"}',
        '{"player_id":"ap725256ece82b","ip":"192.0.2.50"}',
        '{"player_id":"ap725256ece82b","address":"192.0.2.50","extra":0}',
    ],
)
def test_load_rejects_noncanonical_schema(tmp_path: Path, raw: str) -> None:
    """Only a JSON object containing exactly player_id and address is supported.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.

        raw:
            JSON with an invalid top-level type or field set.
    """
    path = tmp_path / "homepod-mdns.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="object with only 'player_id' and 'address'"):
        load_target(path)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        (b"{", "Expecting property name"),
        (b"\xff", "expected UTF-8"),
        (
            (
                b'{"player_id":"ap725256ece82b","player_id":"ap020000000001",'
                b'"address":"192.0.2.50"}'
            ),
            "duplicate JSON field 'player_id'",
        ),
        (
            (
                b'{"player_id":"ap725256ece82b","address":"192.0.2.50",'
                b'"address":"192.0.2.51"}'
            ),
            "duplicate JSON field 'address'",
        ),
    ],
)
def test_load_rejects_malformed_or_conflicting_json(
    tmp_path: Path, raw: bytes, error: str
) -> None:
    """Invalid encoding, bad syntax, and ambiguous duplicate keys are errors.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.

        raw:
            Invalid or conflicting cache contents.

        error:
            Expected diagnostic text.
    """
    path = tmp_path / "homepod-mdns.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=error):
        load_target(path)


@pytest.mark.parametrize(
    "identity",
    [
        None,
        725256,
        "",
        "72:52:56:EC:E8:2B",
        "ap725256ECE82B",
        "ap123",
        "apg25256ece82b",
    ],
)
def test_load_rejects_invalid_player_id(tmp_path: Path, identity: object) -> None:
    """Reject IDs not in Music Assistant's canonical AirPlay format.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.

        identity:
            Noncanonical or invalid player ID value.
    """
    path = tmp_path / "homepod-mdns.json"
    path.write_text(
        json.dumps({"player_id": identity, "address": str(TARGET.address)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="12 lowercase hex digits"):
        load_target(path)


@pytest.mark.parametrize(
    "address",
    [
        None,
        3232235826,
        "kitchen.local",
        "::1",
        "0.0.0.0",
        "224.0.0.1",
        "255.255.255.255",
    ],
)
def test_load_rejects_invalid_probe_address(tmp_path: Path, address: object) -> None:
    """Only a unicast IPv4 literal string may be stored in the cache.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.

        address:
            Malformed, non-IPv4, or non-unicast address value.
    """
    path = tmp_path / "homepod-mdns.json"
    path.write_text(
        json.dumps({"player_id": PLAYER_ID, "address": address}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unicast IPv4"):
        load_target(path)


def test_parse_address_for_native_discovery() -> None:
    """Native discovery can pass either its literal or the parsed address."""
    assert parse_address("192.0.2.50") == TARGET.address
    assert parse_address(TARGET.address) == TARGET.address


def test_save_creates_and_updates_cache(tmp_path: Path) -> None:
    """Creation and replacement persist only the identity and probe address.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.
    """
    path = tmp_path / "homepod-mdns.json"
    save_target(path, TARGET)
    assert load_target(path) == TARGET
    save_target(path, UPDATED)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "player_id": PLAYER_ID,
        "address": "192.0.2.51",
    }
    assert load_target(path) == UPDATED
    assert list(tmp_path.iterdir()) == [path]


def test_save_rejects_invalid_target_without_overwriting(tmp_path: Path) -> None:
    """An invalid identity or address leaves the existing cache intact.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.
    """
    path = tmp_path / "homepod-mdns.json"
    save_target(path, TARGET)
    targets = (
        CachedTarget("ap123", TARGET.address),
        CachedTarget(PLAYER_ID, IPv4Address("224.0.0.1")),
    )
    for target in targets:
        with pytest.raises(ValueError):
            save_target(path, target)
        assert load_target(path) == TARGET
    assert list(tmp_path.iterdir()) == [path]


def test_failed_atomic_replace_keeps_previous_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At replace time the previous cache is intact and the temp file is complete.

    Args:
        tmp_path:
            Pytest's isolated temporary directory.

        monkeypatch:
            Patches the final rename to simulate a filesystem error.
    """
    path = tmp_path / "homepod-mdns.json"
    save_target(path, TARGET)

    def fail_replace(temporary: Path, destination: Path) -> Path:
        """Inspect both files and fail before committing the replacement.

        Args:
            temporary:
                Path of the fully written replacement file.

            destination:
                Path of the current cache.
        """
        assert destination == path
        assert temporary.parent == path.parent and temporary != path
        assert load_target(destination) == TARGET
        assert load_target(temporary) == UPDATED
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        save_target(path, UPDATED)
    assert load_target(path) == TARGET
    assert list(tmp_path.iterdir()) == [path]
