"""Offline MA 2.10.3 fixtures and command traces; no live playback requests."""

import json
import logging
from copy import deepcopy
from email.message import Message
from http.client import IncompleteRead
from io import BytesIO
from typing import Any, Literal
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
from pydantic import JsonValue, ValidationError

from hoast import music
from hoast.agent import render_music
from hoast.config import MusicConfig
from hoast.music import (
    MusicArguments,
    MusicAssistantError,
    MusicClient,
    PlayMusicArguments,
    VolumeMusicArguments,
)


def player(
    player_id: str = "speaker",
    state: str = "playing",
    source: str | None = "spotify",
    **overrides: JsonValue,
) -> dict[str, JsonValue]:
    """Build a minimal native-pause-capable player response.

    Args:
        player_id:
            Device or group identifier.

        state:
            Observed native playback state.

        source:
            Retained source identifier, including nullable idle sources.

        **overrides:
            Specific wire fields for malformed-state and routing fixtures.

    """
    return {
        "player_id": player_id,
        "name": player_id.title(),
        "type": "player",
        "available": True,
        "enabled": True,
        "playback_state": state,
        "active_source": source,
        "supported_features": ["pause"],
        "source_list": [{"id": source or "spotify", "can_play_pause": True}],
        **overrides,
    }


def track(
    name: str = "Song",
    artist: str = "Artist",
    uri: str = "spotify://track/1",
    **overrides: JsonValue,
) -> dict[str, JsonValue]:
    """Build a search track with an available provider mapping.

    Args:
        name:
            Search title.

        artist:
            Recording artist name.

        uri:
            Stable media identifier.

        **overrides:
            Extra wire fields or availability overrides.

    """
    return {
        "name": name,
        "uri": uri,
        "media_type": "track",
        "artists": [{"name": artist}],
        "provider_mappings": [{"available": True}],
        **overrides,
    }


def queue(
    queue_id: str = "group-queue", **overrides: JsonValue
) -> dict[str, JsonValue]:
    """Build a minimal queue whose identity is deliberately unlike a player ID.

    Args:
        queue_id:
            Actual queue identifier.

        **overrides:
            State and availability fields.

    """
    return {"queue_id": queue_id, "available": True, "state": "idle", **overrides}


class FixtureClient(MusicClient):
    """Scripted RPC replies with exact command/argument and exhaustion assertions."""

    replies: list[tuple[str, JsonValue]]
    """Expected commands and their response values, consumed in order."""

    requests: list[tuple[str, dict[str, JsonValue]]]
    """Complete ordered RPC trace, including mutation arguments."""

    def __init__(
        self,
        replies: list[tuple[str, JsonValue]],
        player_id: str = "speaker",
    ) -> None:
        """Initialize an offline client using the production configuration surface.

        Args:
            replies:
                Ordered expected command/response pairs.

            player_id:
                Configured player or blank for unique-player selection.

        """
        super().__init__(MusicConfig(player_id=player_id), "offline-token")
        self.replies = deepcopy(replies)
        self.requests = []

    def _request(self, command: str, **args: JsonValue) -> JsonValue:
        """Record every RPC and reject unexpected commands, especially mutations.

        Args:
            command:
                Actual MA RPC name.

            **args:
                Actual RPC arguments.

        """
        self.requests.append((command, args))
        assert self.replies, f"Unexpected RPC: {command}"
        expected, response = self.replies.pop(0)
        assert command == expected
        return response


def test_airplay_2_ptp_requirement_reads_persisted_player_mode() -> None:
    """Accept only the explicit AirPlay 2 PTP player configuration."""
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("config/players/get_value", "ap2_ptp"),
        ]
    )

    client.require_airplay_2_ptp()

    assert client.requests == [
        (
            "players/all",
            {
                "return_unavailable": True,
                "return_disabled": True,
                "return_protocol_players": False,
            },
        ),
        (
            "config/players/get_value",
            {"player_id": "speaker", "key": "streaming_mode"},
        ),
    ]


@pytest.mark.parametrize("mode", ["auto", "ap2_ntp", None])
def test_airplay_2_ptp_requirement_rejects_other_modes(mode: JsonValue) -> None:
    """Fail startup rather than accepting a non-PTP AirPlay route.

    Args:
        mode:
            Persisted Music Assistant streaming mode returned by its API.

    """
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("config/players/get_value", mode),
        ]
    )

    with pytest.raises(MusicAssistantError, match="AirPlay 2 PTP"):
        client.require_airplay_2_ptp()


def result_object(value: JsonValue) -> dict[str, JsonValue]:
    """Narrow a compact result for readable assertions.

    Args:
        value:
            Public client result.

    """
    assert isinstance(value, dict)
    return value


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"action": "up"},
        {"action": "set"},
        *(
            {"action": "set", "level": value}
            for value in [-1, 101, True, 5.0, "5", None]
        ),
        {"action": "louder", "level": -1},
        {"action": "quieter", "level": 5.0},
        {"action": "quieter", "extra": 1},
    ],
)
def test_volume_invalid_arguments(payload: dict[str, Any]) -> None:
    """Reject contradictory requests, coercion, and extra keys before any RPC.

    Args:
        payload:
            Invalid tool argument object.

    """
    with pytest.raises(ValidationError):
        VolumeMusicArguments.model_validate(payload)
    client = FixtureClient([])
    with pytest.raises(ValidationError):
        client.tools()[3].arguments.model_validate(payload)
    assert client.requests == []


@pytest.mark.parametrize(
    "action,current,amount,target",
    [
        ("louder", 0, None, 5),
        ("louder", 98, None, 100),
        ("louder", 100, None, 100),
        ("quieter", 0, None, 0),
        ("quieter", 1, None, 0),
        ("quieter", 3, None, 0),
        ("quieter", 50, None, 45),
        ("louder", 40, 20, 60),
        ("quieter", 40, 20, 20),
        ("louder", 40, 100, 100),
        ("quieter", 40, 100, 0),
        ("quieter", 40, 0, 40),
        ("set", None, 0, 0),
        ("set", None, 1, 1),
        ("set", 20, 100, 100),
        ("set", 100, 100, 100),
    ],
)
def test_volume_exact_trace(
    action: Literal["louder", "quieter", "set"],
    current: int | None,
    amount: int | None,
    target: int,
) -> None:
    """Bound percentage-point changes, preserve defaults, and permit an absolute zero.

    Args:
        action:
            Validated volume operation.

        current:
            Initial logical percentage or missing reading.

        amount:
            Explicit percentage value, or None for the five-point relative default.

        target:
            Expected bounded target percentage.

    """
    before = player(
        state="idle",
        source=None,
        volume_level=current,
        supported_features=["volume_set"],
    )
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [before]),
        ("players/get", before),
        ("players/get", before),
    ]
    expected: list[tuple[str, dict[str, JsonValue]]] = [
        (
            "players/all",
            {
                "return_unavailable": True,
                "return_disabled": True,
                "return_protocol_players": False,
            },
        ),
        ("players/get", {"player_id": "speaker"}),
        ("players/get", {"player_id": "speaker"}),
    ]
    if target != current:
        replies.extend(
            [
                ("players/cmd/volume_set", None),
                ("players/get", {**before, "volume_level": target}),
            ]
        )
        expected.extend(
            [
                (
                    "players/cmd/volume_set",
                    {"player_id": "speaker", "volume_level": target},
                ),
                ("players/get", {"player_id": "speaker"}),
            ]
        )
    client = FixtureClient(replies)
    result = result_object(client.volume_music(action, amount))
    assert result["status"] == (
        "volume_unchanged" if target == current else "volume_set"
    )
    assert result["level"] == target
    assert result["confirmation"] == "observed"
    assert client.requests == expected
    assert not client.replies


@pytest.mark.parametrize("group_type", ["group", "player"])
@pytest.mark.parametrize("phase", ["stable", "lag", "before", "after"])
def test_volume_group_routing(group_type: str, phase: str) -> None:
    """Use group readings and RPCs for groups and sync leaders, guarding membership.

    Args:
        group_type:
            Dedicated group or native sync leader wire type.

        phase:
            Stable state, lagging readback, or membership drift phase.

    """
    member = player(synced_to="leader", volume_level=90)
    leader = player(
        "leader",
        type=group_type,
        group_members=["speaker", "leader"],
        group_volume=30,
        volume_level=90,
        supported_features=["volume_set"],
    )
    drift = {**leader, "group_members": ["leader"]}
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [member, leader]),
        ("players/get", member),
        ("players/get", leader),
        ("players/get", member),
        ("players/get", drift if phase == "before" else leader),
    ]
    if phase != "before":
        observed = (
            drift
            if phase == "after"
            else {**leader, "group_volume": 30 if phase == "lag" else 35}
        )
        replies.extend(
            [
                ("players/cmd/group_volume", None),
                ("players/get", member),
                ("players/get", observed),
            ]
        )
    client = FixtureClient(replies)
    result = result_object(client.volume_music("louder"))
    assert result["level"] == 35
    assert result["player_id"] == "leader"
    assert result["status"] == (
        "cannot_volume" if phase in {"before", "after"} else "volume_set"
    )
    if phase != "before":
        assert result["confirmation"] == (
            "observed" if phase == "stable" else "requested"
        )
    assert [request for request in client.requests if "/cmd/" in request[0]] == (
        []
        if phase == "before"
        else [("players/cmd/group_volume", {"player_id": "leader", "volume_level": 35})]
    )
    assert not client.replies


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"volume_level": None},
        {"type": "group", "volume_level": 90},
        {"group_members": ["speaker"], "volume_level": 90},
        {"volume_level": 20, "supported_features": []},
    ],
)
def test_volume_refusal_logs(
    overrides: dict[str, JsonValue], caplog: pytest.LogCaptureFixture
) -> None:
    """Refuse unknown readings and missing controls with actionable logged reasons.

    Args:
        overrides:
            Missing data or capability response fields.

        caplog:
            Captured public tool diagnostics.

    """
    before = player(**{"supported_features": ["volume_set"], **overrides})
    client = FixtureClient([("players/all", [before]), ("players/get", before)])
    with caplog.at_level(logging.DEBUG, logger="hoast.music"):
        result = result_object(client.volume_music("quieter"))
    assert result["status"] == "cannot_volume"
    assert result["reason"]
    assert "volume_music" in caplog.text and '"action": "quieter"' in caplog.text
    assert any(
        record.levelno == logging.WARNING and "reason=" in record.message
        for record in caplog.records
    )
    assert "result=" in caplog.text
    assert not client.replies


def test_volume_snapshot_and_selection() -> None:
    """Refuse concurrent volume edits and ambiguous player selection without writes."""
    before = player(volume_level=20, supported_features=["volume_set"])
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/get", {**before, "volume_level": 21}),
        ]
    )
    assert result_object(client.volume_music("set", 50))["status"] == "cannot_volume"
    assert not client.replies
    client = FixtureClient([("players/all", [before, player("other")])], player_id="")
    assert result_object(client.volume_music("louder"))["status"] == "player_required"
    assert not client.replies


@pytest.mark.parametrize("phase", ["before", "after"])
def test_volume_effective_target_drift(phase: str) -> None:
    """Refuse redirected effective targets before dispatch and qualify post-write drift.

    Args:
        phase:
            Snapshot at which a new effective group appears.

    """
    before = player(volume_level=20, supported_features=["volume_set"])
    member = {**before, "active_group": "group"}
    group = player(
        "group", type="group", group_volume=25, supported_features=["volume_set"]
    )
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [before]),
        ("players/get", before),
    ]
    if phase == "after":
        replies.extend([("players/get", before), ("players/cmd/volume_set", None)])
    replies.extend([("players/get", member), ("players/get", group)])
    client = FixtureClient(replies)
    result = result_object(client.volume_music("louder"))
    assert result["status"] == "cannot_volume"
    assert result["level"] == 25
    assert result.get("confirmation") == ("requested" if phase == "after" else None)
    assert not client.replies


def test_volume_compact_group_status() -> None:
    """Expose the effective group reading in status and each listed target's reading."""
    member = player(active_group="group", volume_level=90)
    group = player("group", type="group", group_volume=30, volume_level=90)
    client = FixtureClient([("players/all", [member, group])])
    listing = client.players()
    assert isinstance(listing, list)
    assert result_object(listing[0])["volume_level"] == 90
    assert result_object(listing[1])["volume_level"] == 30
    client = FixtureClient(
        [
            ("players/all", [member, group]),
            ("players/get", member),
            ("players/get", group),
            ("player_queues/get_active_queue", None),
        ]
    )
    assert result_object(client.status())["volume_level"] == 30
    assert not client.replies


def test_volume_direct_validation_logs(caplog: pytest.LogCaptureFixture) -> None:
    """Direct calls reject coerced levels before RPC and log the validation traceback.

    Args:
        caplog:
            Captured diagnostic records.

    """
    client = FixtureClient([])
    with (
        caplog.at_level(logging.DEBUG, logger="hoast.music"),
        pytest.raises(ValidationError),
    ):
        client.volume_music("set", True)
    assert not client.requests
    assert "volume_music status=error" in caplog.text
    assert "ValidationError" in caplog.text


def test_tools_strict_and_blank_queries() -> None:
    """Expose optional play fields while rejecting unknown keys and coerced types."""
    client = FixtureClient([])
    tools = client.tools()
    assert [tool.name for tool in tools] == [
        "pause_music",
        "resume_music",
        "play_music",
        "volume_music",
        "music_next",
        "what_is_playing",
    ]
    for tool in tools:
        assert tool.schema()["function"]["parameters"]["additionalProperties"] is False
    assert tools[0].arguments is MusicArguments
    assert tools[2].arguments is PlayMusicArguments
    assert tools[3].arguments is VolumeMusicArguments
    for args in (
        {"title": 3},
        {"artist": None},
        {"title": "Song", "player_id": "other"},
    ):
        with pytest.raises(ValidationError):
            PlayMusicArguments.model_validate(args)
    with pytest.raises(ValidationError):
        MusicArguments.model_validate({"title": "Song"})
    invalid_title: Any = 3
    with pytest.raises(ValidationError):
        client.play_music(title=invalid_title)
    assert PlayMusicArguments() == PlayMusicArguments(title="", artist="")
    assert PlayMusicArguments(title=" \t", artist="\n").title == " \t"
    assert "resumes existing playback" in tools[2].description
    assert not client.requests


@pytest.mark.parametrize(
    "state,expected",
    [
        ("paused", "resumed"),
        ("playing", "already_playing"),
        ("idle", "resumed"),
    ],
)
@pytest.mark.parametrize("via_tool", [False, True])
@pytest.mark.parametrize("blank", ["", " \t\n"])
def test_blank_play_only_resumes_existing_stream(
    state: str,
    expected: str,
    via_tool: bool,
    blank: str,
) -> None:
    """Default and whitespace play delegate paused and idle playback to MA's Play command.

    Args:
        state:
            Retained native playback state before the request.

        expected:
            Observed resume or already-playing outcome.

        via_tool:
            Whether to invoke the registered tool instead of the direct CLI method.

        blank:
            Empty or whitespace-only query fields.

    """
    before = player(state=state)
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [before]),
        ("players/get", before),
    ]
    if state != "playing":
        replies.extend(
            [
                ("players/cmd/play", None),
                ("players/get", player()),
            ]
        )
    client = FixtureClient(replies)
    if via_tool:
        tool = client.tools()[2]
        args = {} if not blank else {"title": blank, "artist": blank}
        result = tool.handler(tool.arguments.model_validate(args))
    else:
        result = client.play_music(blank, blank) if blank else client.play_music()
    assert result_object(result)["status"] == expected
    assert {command for command, _ in client.requests} <= {
        "players/all",
        "players/get",
        "players/cmd/play",
    }
    assert not client.replies


@pytest.mark.parametrize("via_blank_play", [False, True])
@pytest.mark.parametrize("after_state", ["idle", "playing"])
def test_idle_external_source_resumes_native_session(
    via_blank_play: bool, after_state: str
) -> None:
    """Delegate an idle external source to MA without client-side queue/source selection.

    Args:
        via_blank_play:
            Whether the request uses blank play's existing-session delegation.

        after_state:
            Immediate server observation, which may lag behind the accepted command.

    """
    source = "spotify_connect://audio_source/speaker"
    before = player(state="idle", source=source)
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", player(state=after_state, source=source)),
        ]
    )
    result = result_object(
        client.play_music() if via_blank_play else client.resume_music()
    )
    assert result["status"] == "resumed"
    assert result["source"] == source
    assert result["confirmation"] == (
        "observed" if after_state == "playing" else "requested"
    )
    assert client.requests[2] == ("players/cmd/play", {"player_id": "speaker"})
    assert not client.replies


def test_idle_ma_queue_is_resumed_by_server() -> None:
    """An inactive retained MA queue is sent the same player Play command as the UI."""
    before = player(
        state="idle", source="speaker", supported_features=[], source_list=[]
    )
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", player(source="speaker")),
        ]
    )
    result = result_object(client.resume_music())
    assert result["status"] == "resumed"
    assert result["confirmation"] == "observed"
    assert client.requests[2] == ("players/cmd/play", {"player_id": "speaker"})
    assert not client.replies


@pytest.mark.parametrize("source", [None, "", "spotify_connect://audio_source/speaker"])
def test_idle_resume_delegates_missing_source_metadata(source: str | None) -> None:
    """MA can restore source/queue state even when the player's source metadata is absent.

    Args:
        source:
            Missing source or retained external source without advertised capabilities.

    """
    before = player(state="idle", source=source, source_list=[])
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", player(source="speaker")),
        ]
    )
    result = result_object(client.resume_music())
    assert result["status"] == "resumed" and result["confirmation"] == "observed"
    assert result["source"] == "speaker"
    assert not client.replies


@pytest.mark.parametrize("blank_play", [False, True])
def test_resume_after_daylist_snapshot_never_guesses_identity(blank_play: bool) -> None:
    """A restarted client resumes a track snapshot without inferring its origin.

    Args:
        blank_play:
            Whether the generic request uses blank play rather than resume.

    """
    media: dict[str, JsonValue] = {"uri": "spotify://track/shared"}
    before = player(state="paused", source="speaker", current_media=media)
    after = player(state="playing", source="speaker", current_media=media)
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", after),
        ]
    )
    result = client.play_music() if blank_play else client.resume_music()
    assert result_object(result)["status"] == "resumed"
    assert [command for command, _ in client.requests] == [
        "players/all", "players/get", "players/cmd/play", "players/get"
    ]
    assert not client.replies


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("source", ["spotify", "speaker"])
def test_player_controls_delegate_stream_handling(resume: bool, source: str) -> None:
    """Both external and MA sources use only one native control and read-only RPCs.

    Args:
        resume:
            Whether the requested operation is native unpause.

        source:
            External source or MA-owned source identifier.

    """
    before = player(state="paused" if resume else "playing", source=source)
    after = player(state="playing" if resume else "paused", source=source)
    command = "players/cmd/play" if resume else "players/cmd/pause"
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            (command, None),
            ("players/get", after),
        ]
    )
    result = result_object(client.resume_music() if resume else client.pause_music())
    assert result["status"] == ("resumed" if resume else "paused")
    assert result["confirmation"] == "observed"
    assert result["source"] == source
    assert client.requests[2] == (command, {"player_id": "speaker"})
    assert {name for name, _ in client.requests} == {
        "players/all",
        "players/get",
        command,
    }
    assert not client.replies


@pytest.mark.parametrize(
    "resume,state,expected",
    [
        (True, "playing", "already_playing"),
        (False, "paused", "already_paused"),
        (False, "idle", "already_stopped"),
    ],
)
def test_native_noops(resume: bool, state: str, expected: str) -> None:
    """Already-satisfied play/pause requests do not toggle playback in the wrong direction.

    Args:
        resume:
            Requested operation.

        state:
            Current player state.

        expected:
            Compact no-op or unsupported status.

    """
    before = player(state=state)
    client = FixtureClient([("players/all", [before]), ("players/get", before)])
    result = result_object(client.resume_music() if resume else client.pause_music())
    assert result["status"] == expected
    assert not client.replies


@pytest.mark.parametrize(
    "override",
    [
        {"active_source": None},
        {"active_source": ""},
        {"supported_features": []},
        {"source_list": []},
        {"source_list": [{"id": "spotify", "can_play_pause": False}]},
        {"source_list": [{"id": "different", "can_play_pause": True}]},
    ],
)
@pytest.mark.parametrize("resume", [False, True])
def test_capability_handling_is_delegated_to_ma(
    override: dict[str, JsonValue], resume: bool
) -> None:
    """Source/protocol capability metadata does not block MA's supported player routing.

    Args:
        override:
            Missing source or unsupported player/source capability.

        resume:
            Whether to try native resume instead of pause.

    """
    before = {**player(state="paused" if resume else "playing"), **override}
    command = "players/cmd/play" if resume else "players/cmd/pause"
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            (command, None),
            ("players/get", player(state="playing" if resume else "paused")),
        ]
    )
    result = result_object(client.resume_music() if resume else client.pause_music())
    assert result["status"] == ("resumed" if resume else "paused")
    assert result["confirmation"] == "observed"
    assert not client.replies


def test_source_restoration_is_a_valid_play_outcome() -> None:
    """MA may restore a queue/source and output protocol while starting playback."""
    before = player(state="idle", source=None)
    changed = player(
        state="playing", source="speaker", active_output_protocol="airplay"
    )
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", changed),
        ]
    )
    result = result_object(client.resume_music())
    assert result["status"] == "resumed" and result["confirmation"] == "observed"
    assert not client.replies


def test_idle_readback_is_requested_not_failure() -> None:
    """An acknowledged Play with delayed state change remains requested, without retry."""
    before = player(state="paused")
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", player(state="idle")),
        ]
    )
    result = result_object(client.resume_music())
    assert result["status"] == "resumed" and result["confirmation"] == "requested"
    assert not client.replies


def test_acknowledgement_does_not_claim_observed_pause() -> None:
    """A null command response followed by unchanged state is only a request acknowledgement."""
    before = player()
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/pause", None),
            ("players/get", before),
        ]
    )
    result = result_object(client.pause_music())
    assert result["status"] == "paused"
    assert result["confirmation"] == "requested"
    assert result["observed_state"] == "playing"


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_player_disappears_after_control_dispatch(
    resume: bool, grouped: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Acknowledged controls stay requested if the selected player or leader vanishes.

    Args:
        resume:
            Whether to request resume rather than pause.

        grouped:
            Whether the missing player is the selected player's sync leader.

        caplog:
            Records used to distinguish a readback warning from a command error.

    """
    state = "paused" if resume else "playing"
    command = "players/cmd/play" if resume else "players/cmd/pause"
    tool_name = "resume_music" if resume else "pause_music"
    status = "resumed" if resume else "paused"
    missing_id = "leader" if grouped else "speaker"
    selected = player(state=state, synced_to="leader" if grouped else None)
    before: list[tuple[str, JsonValue]] = [("players/get", selected)]
    readback: list[tuple[str, JsonValue]] = []
    if grouped:
        before.append(("players/get", player("leader", state=state)))
        readback.append(("players/get", selected))
    readback.append(("players/get", None))
    client = FixtureClient(
        [("players/all", [selected]), *before, (command, None), *readback]
    )
    caplog.set_level(logging.INFO, logger="hoast.music")

    result = result_object(client.resume_music() if resume else client.pause_music())

    assert result == {
        "player_id": missing_id,
        "status": status,
        "confirmation": "requested",
    }
    assert render_music(result) == (
        "Resume requested." if resume else "Pause requested."
    )
    assert [request for request in client.requests if request[0] == command] == [
        (command, {"player_id": "speaker"})
    ]
    assert not client.replies
    assert f"{tool_name} status={status} confirmation=requested" in caplog.text
    assert any(
        record.levelno == logging.WARNING
        and f"{tool_name} confirmation=requested reason=player_not_found_after_dispatch"
        in record.getMessage()
        and repr(missing_id) in record.getMessage()
        for record in caplog.records
    )
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


def test_missing_player_before_control_dispatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A player missing during preflight prevents dispatch with a non-schema error.

    Args:
        caplog:
            Records used to verify that the failed preflight is logged accurately.

    """
    client = FixtureClient([("players/all", [player()]), ("players/get", None)])

    with pytest.raises(MusicAssistantError, match="player not found"):
        client.pause_music()

    assert not client.replies
    assert "pause_music status=error" in caplog.text
    assert "player not found" in caplog.text
    assert "Malformed" not in caplog.text


@pytest.mark.parametrize("payload", [False, [], {}, player(available="yes")])
def test_malformed_player_after_control_dispatch(
    payload: JsonValue, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-null invalid readbacks are validation failures, not missing players.

    Args:
        payload:
            Invalid JSON value supplied as the post-dispatch player response.

        caplog:
            Records used to verify that the schema failure is still logged.

    """
    before = player(state="paused")
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", payload),
        ]
    )

    with pytest.raises(MusicAssistantError, match="Malformed Music Assistant state"):
        client.resume_music()

    assert not client.replies
    assert "resume_music status=error" in caplog.text
    assert "Malformed Music Assistant state" in caplog.text


def test_pause_fallback_to_stop_is_reported_truthfully() -> None:
    """MA's pause command may stop an output without pause support."""
    before = player(
        state="playing", active_output_protocol="airplay-output", supported_features=[]
    )
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/pause", None),
            ("players/get", player(state="idle")),
        ]
    )
    result = result_object(client.pause_music())
    assert result["status"] == "stopped" and result["confirmation"] == "observed"
    assert render_music(result) == "Music stopped."
    assert not client.replies


def test_group_leader_native_control() -> None:
    """Observe the effective group but pass the selected player ID to MA for routing."""
    child = player(synced_to="leader")
    leader = player("leader", active_group="group")
    group = player("group", type="group")
    snapshot: list[tuple[str, JsonValue]] = [
        ("players/get", child),
        ("players/get", leader),
        ("players/get", group),
    ]
    client = FixtureClient(
        [
            ("players/all", [child]),
            *snapshot,
            ("players/cmd/pause", None),
            *snapshot,
        ]
    )
    assert result_object(client.pause_music())["player_id"] == "group"
    assert ("players/cmd/pause", {"player_id": "speaker"}) in client.requests
    assert not client.replies


def test_group_cycle_and_unavailable_leader() -> None:
    """Reject inconsistent group routing and inaccessible effective players."""
    child = player(synced_to="leader")
    for leader in (
        player("leader", synced_to="speaker"),
        player("leader", available=False),
    ):
        client = FixtureClient(
            [("players/all", [child]), ("players/get", child), ("players/get", leader)]
        )
        with pytest.raises(MusicAssistantError):
            client.pause_music()
        assert not client.replies


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (
            {"queue_item_id": "one", "uri": "same"},
            {"queue_item_id": "two", "uri": "same"},
            "observed",
        ),
        ({"uri": "track:one"}, {"uri": "track:two"}, "observed"),
        ({"uri": "track:one"}, {"uri": "track:one"}, "requested"),
        ({}, {"uri": "track:two"}, "requested"),
    ],
)
def test_music_next_observes_identity(
    old: dict[str, JsonValue], new: dict[str, JsonValue], expected: str
) -> None:
    """Next sends one player command and confirms only comparable changed media identity.

    Args:
        old:
            Current media identity before the command.

        new:
            Current media identity in the immediate readback.

        expected:
            Whether advancement is observed or only requested.

    """
    before = player(current_media={**old, "title": "Before", "artist": "Artist"})
    after = player(current_media={**new, "title": "Next Song", "artist": "Artist"})
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/next", None),
            ("players/get", after),
        ]
    )
    result = result_object(client.music_next())
    assert result["status"] == "skipped" and result["confirmation"] == expected
    assert render_music(result) == (
        "Now playing Next Song by Artist."
        if expected == "observed"
        else "Next song requested."
    )
    assert client.requests[2] == ("players/cmd/next", {"player_id": "speaker"})
    assert not client.replies


def test_music_next_uses_selected_member_for_server_routing() -> None:
    """The player-level Next endpoint receives the selected member, not a queue ID."""
    child = player(synced_to="leader")
    leader = player("leader", current_media={"uri": "track:one"})
    after = player("leader", current_media={"uri": "track:two"})
    client = FixtureClient(
        [
            ("players/all", [child]),
            ("players/get", child),
            ("players/get", leader),
            ("players/cmd/next", None),
            ("players/get", child),
            ("players/get", after),
        ]
    )
    assert result_object(client.music_next())["confirmation"] == "observed"
    assert client.requests[3] == ("players/cmd/next", {"player_id": "speaker"})
    assert not client.replies


@pytest.mark.parametrize(
    "state,metadata,expected",
    [
        (
            "playing",
            {"title": "Actual Song", "artist": "Actual Artist"},
            "Now playing Actual Song by Actual Artist.",
        ),
        (
            "playing",
            {
                "title": "Connect Song",
                "artist": "Connect Artist",
                "source_id": "speaker",
                "uri": "spotify",
            },
            "Now playing Connect Song by Connect Artist.",
        ),
        (
            "playing",
            {"title": "Actual Song"},
            "Music is playing, but track details are unavailable.",
        ),
        ("paused", {"title": "Cached Song", "artist": "Artist"}, "Music is paused."),
        (
            "idle",
            {"title": "Cached Song", "artist": "Artist"},
            "Nothing is playing right now.",
        ),
    ],
)
def test_what_is_playing_is_read_only(
    state: str, metadata: dict[str, JsonValue], expected: str
) -> None:
    """The query renders observed playback, without presenting cached paused/idle media as playing.

    Args:
        state:
            Current effective playback state.

        metadata:
            Current or cached media labels supplied by MA.

        expected:
            Brief spoken query result.

    """
    current = player(state=state, current_media=metadata)
    client = FixtureClient([("players/all", [current]), ("players/get", current)])
    tool = next(tool for tool in client.tools() if tool.name == "what_is_playing")
    result = tool.handler(MusicArguments())
    assert render_music(result) == expected
    assert not client.replies
    assert [command for command, _ in client.requests] == ["players/all", "players/get"]
    with pytest.raises(ValidationError):
        tool.arguments.model_validate({"_player": {"fake": True}})


@pytest.mark.parametrize("new_request", [False, True])
def test_start_implicitly_uses_query_result(new_request: bool) -> None:
    """Play/resume invoke the shared query and its returned text metadata is authoritative.

    Args:
        new_request:
            Whether to start a new explicit mix instead of restoring existing playback.

    """
    before = player(state="paused")
    after = player(
        source="group-queue" if new_request else "spotify",
        current_media={
            "title": "Snapshot title",
            "artist": "Artist",
            "uri": "spotify://track/1",
            "queue_item_id": "selected-item",
            "source_id": "group-queue" if new_request else "spotify",
        },
    )
    replies: list[tuple[str, JsonValue]] = [("players/all", [before])]
    if new_request:
        replies.extend(
            [
                ("music/search", {"tracks": [track()]}),
                ("players/get", before),
                ("player_queues/get_active_queue", queue()),
                ("player_queues/play_media", None),
                ("player_queues/repeat", None),
                ("player_queues/play_media", None),
                (
                    "player_queues/get",
                    queue(
                        state="playing",
                        active=True,
                        is_dynamic=True,
                        current_item={
                            "queue_item_id": "selected-item",
                            "media_item": track(),
                        },
                        sources=[
                            {"uri": "radio_playlist://playlist/spotify://track/1"}
                        ],
                    ),
                ),
            ]
        )
    else:
        replies.extend([("players/get", before), ("players/cmd/play", None)])
    replies.append(("players/get", after))
    client = FixtureClient(replies)
    query_result: JsonValue = {
        "status": "playing",
        "now_playing": {"title": "Query result title", "artist": "Query artist"},
    }
    with patch.object(client, "what_is_playing", return_value=query_result) as query:
        result = (
            client.play_music("Song", "Artist")
            if new_request
            else client.resume_music()
        )
    query.assert_called_once()
    assert query.call_args.kwargs["_player"].current_media.title == "Snapshot title"
    assert render_music(result) == "Now playing Query result title by Query artist."
    assert not client.replies


@pytest.mark.parametrize(
    "command,error",
    [
        ("play", "QueueEmpty"),
        ("pause", "Source cannot pause"),
        ("next", "Source cannot next"),
    ],
)
def test_player_command_failures_never_retry_or_change_route(
    command: str, error: str
) -> None:
    """MA failures propagate without client-side queue or source fallbacks.

    Args:
        command:
            Player endpoint operation to reject.

        error:
            Representative server-side queue/capability refusal.

    """
    before = player(state="idle" if command == "play" else "playing")
    client = MusicClient(MusicConfig(player_id="speaker"), "offline-token")
    action = {
        "play": client.resume_music,
        "pause": client.pause_music,
        "next": client.music_next,
    }[command]
    with (
        patch.object(
            client,
            "_request",
            side_effect=[[before], before, MusicAssistantError(error)],
        ) as request,
        pytest.raises(MusicAssistantError, match=error),
    ):
        action()
    assert [call.args[0] for call in request.call_args_list] == [
        "players/all",
        "players/get",
        f"players/cmd/{command}",
    ]


def test_blank_play_queue_empty_does_not_assume_no_restorable_source() -> None:
    """An empty-queue error alone cannot authorize replacement with a daylist."""
    before = player(state="idle", source=None, source_list=[])
    client = MusicClient(MusicConfig(player_id="speaker"), "offline-token")
    with (
        patch.object(
            client,
            "_request",
            side_effect=[[before], before, MusicAssistantError("QueueEmpty")],
        ) as request,
        pytest.raises(MusicAssistantError, match="QueueEmpty"),
    ):
        client.play_music()
    assert [call.args[0] for call in request.call_args_list] == [
        "players/all",
        "players/get",
        "players/cmd/play",
    ]


def test_player_selection_never_chooses_arbitrarily() -> None:
    """An empty configuration requires exactly one enabled available nonprotocol device."""
    for choices in ([], [player(), player("second")]):
        client = FixtureClient(
            [("players/all", list[JsonValue](choices))], player_id=""
        )
        assert result_object(client.pause_music())["status"] == "player_required"
        assert not client.replies
    selected = player(state="paused")
    client = FixtureClient(
        [
            (
                "players/all",
                [
                    selected,
                    player("offline", available=False),
                    player("disabled", enabled=False),
                    player("protocol", type="protocol"),
                ],
            ),
            ("players/get", selected),
        ],
        player_id="",
    )
    assert result_object(client.pause_music())["status"] == "already_paused"
    client = FixtureClient([("players/all", [player("other")])])
    with pytest.raises(MusicAssistantError, match="Configured music player"):
        client.resume_music()


def test_read_only_players_and_nullable_status_queue() -> None:
    """CLI reads compact state and accepts the null active queue of an external source."""
    current = player()
    client = FixtureClient(
        [("players/all", [current, player("protocol", type="protocol")])]
    )
    results = client.players()
    assert isinstance(results, list) and len(results) == 1
    assert "source_list" not in result_object(results[0])
    client = FixtureClient(
        [
            ("players/all", [current]),
            ("players/get", current),
            ("player_queues/get_active_queue", None),
        ]
    )
    result = result_object(client.status())
    assert result["queue"] is None
    assert result["source"] == "spotify"
    assert not client.replies


@pytest.mark.parametrize(
    "results",
    [
        [],
        [track(available=False)],
        [track(is_playable=False)],
        [track(provider_mappings=[{"available": False}])],
    ],
)
def test_empty_or_unavailable_searches_never_start_music(
    results: list[JsonValue],
) -> None:
    """Search both orientations without replacing playback when neither is playable.

    Args:
        results:
            Empty results or tracks that fail one availability condition.

    """
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("music/search", {"tracks": results}),
            ("music/search", {"tracks": results}),
        ]
    )
    assert result_object(client.play_music("Song", "Artist"))["status"] == "not_found"
    assert client.requests[1:] == [
        (
            "music/search",
            {"search_query": query, "media_types": ["track"], "limit": 25},
        )
        for query in ("Artist - Song", "Song - Artist")
    ]
    assert not client.replies


@pytest.mark.parametrize("first_available", [True, False])
@pytest.mark.parametrize("artist", ["", " \t"])
def test_title_only_ranks_similarity_before_provider_order(
    first_available: bool, artist: str
) -> None:
    """Prefer a closer Chinese title while retaining provider order among covers.

    Args:
        first_available:
            Whether the top-ranked exact-title match can be played.

        artist:
            Omitted artist or whitespace-only equivalent; neither filters artists.

    """
    client = FixtureClient(
        [
            ("players/all", [player()]),
            (
                "music/search",
                {
                    "tracks": [
                        track(name="黑色猫衣", uri="spotify://track/different-title"),
                        track(
                            name="黑色毛衣",
                            artist="Jay Chou",
                            available=first_available,
                        ),
                        track(
                            name="黑色毛衣", artist="Choiyl", uri="spotify://track/2"
                        ),
                    ],
                },
            ),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", player()),
        ]
    )
    result = result_object(client.play_music("黑色毛衣", artist))
    assert result["status"] == "started"
    seed = result_object(result["seed"])
    assert seed["artists"] == (["Jay Chou"] if first_available else ["Choiyl"])
    assert seed["title"] == "黑色毛衣"
    assert client.requests[4] == (
        "player_queues/play_media",
        {
            "queue_id": "group-queue",
            "media": "spotify://track/1"
            if first_available
            else "spotify://track/2",
            "option": "replace",
            "shuffle": False,
        },
    )
    assert not client.replies


def test_versions_use_first_available_ranked_match() -> None:
    """Six versions of the same title and full artist set need no impossible clarification."""
    versions: list[JsonValue] = [
        track(
            name="Never Gonna Give You Up",
            artist="Rick Astley",
            uri=f"spotify://track/{index}",
            version=version,
            available=index != 0,
        )
        for index, version in enumerate(
            ["Remastered", "Live", "", "Single", "Mix", "Radio"]
        )
    ]
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("music/search", {"tracks": versions}),
            ("music/search", {"tracks": []}),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", player()),
        ]
    )
    result = result_object(client.play_music("Never Gonna Give You Up", "Rick Astley"))
    assert result["status"] == "started"
    assert result_object(result["seed"])["version"] == "Live"
    assert (
        client.requests[5][1]["media"] == "spotify://track/1"
    )
    assert not client.replies


def test_collaborator_sets_remain_candidates_without_ambiguity_refusal() -> None:
    """Play the highest-ranked recording even when another adds a collaborator."""
    client = FixtureClient(
        [
            ("players/all", [player()]),
            (
                "music/search",
                {
                    "tracks": [
                        track(version="Live"),
                        track(
                            uri="spotify://track/duet",
                            artists=[
                                {"name": "Artist"},
                                {"name": "Collaborator"},
                            ],
                        ),
                    ]
                },
            ),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", player()),
        ]
    )
    result = result_object(client.play_music("Song", "Artist"))
    assert result["status"] == "started"
    assert result_object(result["seed"])["version"] == "Live"
    assert (
        client.requests[4][1]["media"] == "spotify://track/1"
    )
    assert not client.replies


@pytest.mark.parametrize(
    "name,artist", [("Different song", "Artist"), ("零", "甲")]
)
def test_approximate_or_zero_similarity_fallback_starts_music(
    name: str, artist: str
) -> None:
    """A playable fallback starts the selected song even when neither label overlaps.

    Args:
        name:
            Approximate title or a title with zero normalized similarity.

        artist:
            Exact artist or an artist with zero normalized similarity.

    """
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("music/search", {"tracks": [track(name=name, artist=artist)]}),
            ("music/search", {"tracks": []}),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", player()),
        ]
    )
    result = result_object(client.play_music("Song", "Artist"))
    assert result["status"] == "started"
    assert result_object(result["seed"])["title"] == name
    assert result_object(result["seed"])["artists"] == [artist]
    assert (
        client.requests[5][1]["media"] == "spotify://track/1"
    )
    assert not client.replies


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("observed", [False, True])
def test_explicit_dynamic_mix_and_provider_duplicates(
    external: bool, observed: bool
) -> None:
    """Exact normalized duplicates use first available ranking and the actual active queue.

    Args:
        external:
            Whether active queue is null and the player's own existing queue is needed.

        observed:
            Whether the post-command state confirms dynamic playback.

    """
    selected = player()
    active = queue("speaker" if external else "group-queue", repeat_mode="one")
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [selected]),
        (
            "music/search",
            {
                "tracks": [
                    track(available=False),
                    track(),
                    track(name="ＳＯＮＧ", artist=" artist ", uri="other://track/2"),
                ]
            },
        ),
        ("music/search", {"tracks": []}),
        ("players/get", selected),
        ("player_queues/get_active_queue", None if external else active),
    ]
    if external:
        replies.append(("player_queues/get", active))
    replies.extend(
        [
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            (
                "player_queues/get",
                {
                    **active,
                    "active": observed,
                    "is_dynamic": observed,
                    "state": "playing" if observed else "idle",
                    "sources": [{"uri": "radio_playlist://playlist/spotify://track/1"}],
                    "current_item": {
                        "queue_item_id": "selected-item",
                        "media_item": track(),
                    },
                },
            ),
            (
                "players/get",
                player(
                    state="playing" if observed else "idle",
                    source=str(active["queue_id"]),
                    current_media={
                        "title": "Song",
                        "artist": "Artist",
                        "uri": "spotify://track/1",
                        "queue_item_id": "selected-item",
                        "source_id": active["queue_id"],
                    },
                ),
            ),
        ]
    )
    client = FixtureClient(replies)
    result = result_object(client.play_music(" song ", " ARTIST "))
    assert result["status"] == "started"
    assert result["confirmation"] == ("observed" if observed else "requested")
    assert result["mode"] == "track"
    assert result["seed_first"] is True
    assert result["recommendations"] == ("observed" if observed else "requested")
    assert [
        request for request in client.requests
        if request[0] in {"player_queues/play_media", "player_queues/repeat"}
    ] == [
        (
            "player_queues/play_media",
            {
                "queue_id": active["queue_id"],
                "media": "spotify://track/1",
                "option": "replace",
                "shuffle": False,
            },
        ),
        (
            "player_queues/repeat",
            {"queue_id": active["queue_id"], "repeat_mode": "off"},
        ),
        (
            "player_queues/play_media",
            {
                "queue_id": active["queue_id"],
                "media": "radio_playlist://playlist/spotify://track/1",
                "option": "add",
            },
        ),
    ]
    assert not any(
        "autoplay" in command or "resume" in command for command, _ in client.requests
    )
    assert not client.replies


@pytest.mark.parametrize(
    "mismatch",
    [
        "none", "same_item", "null_media_source", "no_recommendations",
        "wrong_recommendation_seed", "queue_unavailable", "queue_inactive",
        "queue_idle", "queue_uri", "missing_queue_item", "missing_queue_id",
        "player_uri", "missing_player_uri", "player_item_id", "missing_player_id",
        "player_source", "media_source", "effective_player", "player_paused",
        "empty_queue_id", "empty_player_id", "missing_player_media",
    ],
)
def test_song_confirmation_requires_matching_queue_and_player_identity(
    mismatch: str,
) -> None:
    """Announce only the selected song with complete matching playback provenance.

    Args:
        mismatch:
            Identity or route field to invalidate, or a valid observation variant.

    """
    selected = player()
    current_item: dict[str, JsonValue] = {
        "queue_item_id": "selected-item", "media_item": track(),
    }
    current_media: dict[str, JsonValue] = {
        "title": "Actual Track", "artist": "First Artist",
        "uri": "spotify://track/1", "queue_item_id": "selected-item",
        "source_id": "group-queue",
    }
    observed = queue(
        state="playing", active=True, is_dynamic=True,
        sources=[{"uri": "radio_playlist://playlist/spotify://track/1"}],
        current_item=current_item,
    )
    after = player(source="group-queue", current_media=current_media)
    if mismatch == "null_media_source":
        current_media["source_id"] = None
    elif mismatch == "no_recommendations":
        observed["is_dynamic"] = False
        observed["sources"] = []
    elif mismatch == "wrong_recommendation_seed":
        observed["sources"] = [{"uri": "radio_playlist://playlist/spotify://track/other"}]
    elif mismatch == "queue_unavailable":
        observed["available"] = False
    elif mismatch == "queue_inactive":
        observed["active"] = False
    elif mismatch == "queue_idle":
        observed["state"] = "idle"
    elif mismatch == "queue_uri":
        current_item["media_item"] = track(uri="spotify://track/unrelated")
    elif mismatch == "missing_queue_item":
        observed["current_item"] = None
    elif mismatch == "missing_queue_id":
        current_item.pop("queue_item_id")
    elif mismatch == "empty_queue_id":
        current_item["queue_item_id"] = ""
    elif mismatch == "player_uri":
        current_media["uri"] = "spotify://track/unrelated"
    elif mismatch == "missing_player_uri":
        current_media.pop("uri")
    elif mismatch == "player_item_id":
        current_media["queue_item_id"] = "other-item"
    elif mismatch == "missing_player_id":
        current_media.pop("queue_item_id")
    elif mismatch == "empty_player_id":
        current_media["queue_item_id"] = ""
    elif mismatch == "missing_player_media":
        after["current_media"] = None
    elif mismatch == "player_source":
        after["active_source"] = "other-source"
    elif mismatch == "media_source":
        current_media["source_id"] = "other-source"
    elif mismatch == "effective_player":
        after["player_id"] = "other-player"
    elif mismatch == "player_paused":
        after["playback_state"] = "paused"
    client = FixtureClient(
        [
            ("players/all", [selected]),
            ("music/search", {"tracks": [track()]}),
            ("players/get", selected),
            ("player_queues/get_active_queue", observed if mismatch == "same_item" else queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", observed),
            ("players/get", after),
        ]
    )
    result = result_object(client.play_music("Song", "Artist"))
    if mismatch in {
        "none", "same_item", "null_media_source", "no_recommendations",
        "wrong_recommendation_seed",
    }:
        assert result["confirmation"] == "observed"
        assert result_object(result["playback"])["now_playing"] == {
            "title": "Actual Track",
            "artist": "First Artist",
        }
        assert render_music(result) == "Now playing Actual Track by First Artist."
    else:
        assert result["confirmation"] == "requested"
        assert "playback" not in result
        assert not render_music(result).startswith("Now playing")
    assert result["recommendations"] == (
        "requested" if mismatch in {
            "queue_unavailable", "no_recommendations", "wrong_recommendation_seed",
            "effective_player",
        } else "observed"
    )
    assert not client.replies


@pytest.mark.parametrize("failed_step", ["repeat", "add"])
@pytest.mark.parametrize("failed_readback", [False, True])
def test_song_recommendation_failure_keeps_started_track_without_retry(
    failed_step: str, failed_readback: bool, caplog: pytest.LogCaptureFixture,
) -> None:
    """Follow-on setup failures preserve song confirmation and never replay or roll back.

    Args:
        failed_step:
            Recommendation operation that raises after the song starts.

        failed_readback:
            Whether the later queue observation also fails after setup is unavailable.

        caplog:
            Captured diagnostic logs, including the preserved exception traceback.

    """
    after = player(
        source="group-queue",
        current_media={
            "title": "Song", "artist": "Artist", "uri": "spotify://track/1",
            "queue_item_id": "selected-item", "source_id": "group-queue",
        },
    )
    observed = queue(
        state="playing", active=True, is_dynamic=True,
        sources=[{"uri": "radio_playlist://playlist/spotify://track/1"}],
        current_item={"queue_item_id": "selected-item", "media_item": track()},
    )
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [player()]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", player()),
        ("player_queues/get_active_queue", queue(repeat_mode="one")),
        ("player_queues/play_media", None),
        ("player_queues/repeat", None),
    ]
    if failed_step == "add":
        replies.append(("player_queues/play_media", None))
    replies.append(("player_queues/get", observed))
    if not failed_readback:
        replies.append(("players/get", after))
    client = FixtureClient(replies)
    request = client._request

    def fail_follow_on(command: str, **args: JsonValue) -> JsonValue:
        """Consume the scripted RPC and fail only the chosen recommendation step.

        Args:
            command:
                Scripted Music Assistant operation.

            **args:
                Exact operation arguments recorded by the fixture client.

        """
        response = request(command, **args)
        if command == "player_queues/get" and failed_readback:
            raise MusicAssistantError("queue readback unavailable")
        if (
            command == "player_queues/repeat" or args.get("option") == "add"
        ) and (failed_step == "repeat") == (command == "player_queues/repeat"):
            raise MusicAssistantError(f"{failed_step} unavailable")
        return response

    with patch.object(client, "_request", side_effect=fail_follow_on):
        result = result_object(client.play_music("Song", "Artist"))
    assert result["status"] == "started"
    assert result["confirmation"] == ("requested" if failed_readback else "observed")
    assert result["seed_first"] is True
    assert result["recommendations"] == "unavailable"
    if failed_readback:
        assert "playback" not in result
    else:
        assert result_object(result["playback"])["status"] == "playing"
    mutations = [request for request in client.requests if request[0] in {
        "player_queues/play_media", "player_queues/repeat",
    }]
    assert mutations == [
        ("player_queues/play_media", {
            "queue_id": "group-queue", "media": "spotify://track/1",
            "option": "replace", "shuffle": False,
        }),
        ("player_queues/repeat", {"queue_id": "group-queue", "repeat_mode": "off"}),
    ] + ([
        ("player_queues/play_media", {
            "queue_id": "group-queue",
            "media": "radio_playlist://playlist/spotify://track/1", "option": "add",
        }),
    ] if failed_step == "add" else [])
    assert all("autoplay" not in command for command, _ in client.requests)
    assert "Traceback (most recent call last):" in caplog.text
    assert f"{failed_step} unavailable" in caplog.text
    assert not client.replies


@pytest.mark.parametrize("failed_read", ["delayed", "queue", "player"])
def test_song_postread_uncertainty_never_claims_playing_or_retries(
    failed_read: str, caplog: pytest.LogCaptureFixture,
) -> None:
    """Delayed or failed observations acknowledge dispatch without inventing playback.

    Args:
        failed_read:
            Delayed state or the post-dispatch RPC that fails.

        caplog:
            Captured diagnostic logs for readback failures.

    """
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [player()]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", player()),
        ("player_queues/get_active_queue", queue()),
        ("player_queues/play_media", None),
        ("player_queues/repeat", None),
        ("player_queues/play_media", None),
        ("player_queues/get", queue()),
    ]
    if failed_read != "queue":
        replies.append(("players/get", player(state="paused")))
    client = FixtureClient(replies)
    request = client._request

    def fail_readback(command: str, **args: JsonValue) -> JsonValue:
        """Consume the exact scripted trace and raise only after dispatch.

        Args:
            command:
                Scripted Music Assistant operation.

            **args:
                Exact operation arguments recorded by the fixture client.

        """
        response = request(command, **args)
        if command == "player_queues/get" and failed_read == "queue":
            raise MusicAssistantError("queue readback unavailable")
        if command == "players/get" and failed_read == "player" and len(client.requests) > 4:
            raise MusicAssistantError("player readback unavailable")
        return response

    with patch.object(client, "_request", side_effect=fail_readback):
        result = result_object(client.play_music("Song", "Artist"))
    assert result["status"] == "started"
    assert result["mode"] == "track"
    assert result["seed_first"] is True
    assert result["confirmation"] == "requested"
    assert result["recommendations"] == "requested"
    assert "playback" not in result
    assert not render_music(result).startswith("Now playing")
    assert len([request for request in client.requests if request[1].get("option") == "replace"]) == 1
    assert len([request for request in client.requests if request[1].get("option") == "add"]) == 1
    if failed_read != "delayed":
        assert "Traceback (most recent call last):" in caplog.text
    assert not client.replies


@pytest.mark.parametrize("state", ["playing", "paused", "idle"])
@pytest.mark.parametrize("grouped", [False, True])
def test_song_stops_owned_active_queue_before_replace(
    state: str, grouped: bool,
) -> None:
    """Stop the retained owned queue once before song dispatch in every player state.

    Args:
        state:
            Retained-source state, including paused and idle producers.

        grouped:
            Whether the configured member resolves to a distinct group owner.

    """
    owner_id = "group" if grouped else "speaker"
    owner = player(player_id=owner_id, state=state, source=owner_id)
    selected = player(active_group=owner_id) if grouped else owner
    active = queue(owner_id, active=True, state=state)
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [selected]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", selected),
    ]
    if grouped:
        replies.append(("players/get", owner))
    replies.extend([
        ("player_queues/get_active_queue", active),
        ("players/get", selected),
    ])
    if grouped:
        replies.append(("players/get", owner))
    replies.extend([
        ("player_queues/stop", None),
        ("player_queues/play_media", None),
        ("player_queues/repeat", None),
        ("player_queues/play_media", None),
        ("player_queues/get", active),
        ("players/get", selected),
    ])
    if grouped:
        replies.append(("players/get", owner))
    client = FixtureClient(replies)

    result = result_object(client.play_music("Song", "Artist"))

    assert result["status"] == "started"
    assert result["player_id"] == owner_id
    assert result["queue_id"] == owner_id
    assert [request for request in client.requests if request[0] in {
        "player_queues/stop", "player_queues/play_media", "player_queues/repeat",
    }] == [
        ("player_queues/stop", {"queue_id": owner_id}),
        ("player_queues/play_media", {
            "queue_id": owner_id, "media": "spotify://track/1",
            "option": "replace", "shuffle": False,
        }),
        ("player_queues/repeat", {"queue_id": owner_id, "repeat_mode": "off"}),
        ("player_queues/play_media", {
            "queue_id": owner_id,
            "media": "radio_playlist://playlist/spotify://track/1", "option": "add",
        }),
    ]
    assert all(command != "players/cmd/stop" for command, _ in client.requests)
    assert not client.replies


@pytest.mark.parametrize("state", ["playing", "paused", "idle"])
@pytest.mark.parametrize("ownership", ["source_none", "inactive", "foreign_source"])
def test_song_skips_stop_without_active_owned_source(
    state: str, ownership: str,
) -> None:
    """Unproven source ownership adds neither a stop nor a pre-stop player read.

    Args:
        state:
            Player state, which cannot establish queue source ownership.

        ownership:
            Missing source, inactive queue, or another source retained by the player.

    """
    source = None if ownership == "source_none" else (
        "external" if ownership == "foreign_source" else "speaker"
    )
    current = player(state=state, source=source)
    active = queue("speaker", active=ownership != "inactive", state=state)
    client = FixtureClient([
        ("players/all", [current]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", current),
        ("player_queues/get_active_queue", active),
        ("player_queues/play_media", None),
        ("player_queues/repeat", None),
        ("player_queues/play_media", None),
        ("player_queues/get", active),
        ("players/get", current),
    ])

    result = result_object(client.play_music("Song", "Artist"))

    assert result["status"] == "started"
    assert [command for command, _ in client.requests] == [
        "players/all", "music/search", "players/get", "player_queues/get_active_queue",
        "player_queues/play_media", "player_queues/repeat", "player_queues/play_media",
        "player_queues/get", "players/get",
    ]
    assert client.requests[4][1] == {
        "queue_id": "speaker", "media": "spotify://track/1",
        "option": "replace", "shuffle": False,
    }
    assert not client.replies


@pytest.mark.parametrize("changed_route", ["source", "owner"])
def test_song_route_drift_prevents_stop_and_dispatch(changed_route: str) -> None:
    """Reject a changed effective owner or source before any playback mutation.

    Args:
        changed_route:
            Whether the group owner or its retained source changes before stop.

    """
    member = player(active_group="group")
    owner = player(player_id="group", source="group")
    refreshed_member = player(
        active_group="other-group" if changed_route == "owner" else "group",
    )
    refreshed_owner = player(
        player_id="other-group" if changed_route == "owner" else "group",
        source="group" if changed_route == "owner" else "external",
    )
    client = FixtureClient([
        ("players/all", [member]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", member),
        ("players/get", owner),
        ("player_queues/get_active_queue", queue("group", active=True)),
        ("players/get", refreshed_member),
        ("players/get", refreshed_owner),
    ])

    with pytest.raises(MusicAssistantError):
        client.play_music("Song", "Artist")

    assert [command for command, _ in client.requests] == [
        "players/all", "music/search", "players/get", "players/get",
        "player_queues/get_active_queue", "players/get", "players/get",
    ]
    assert not client.replies


def test_song_stop_failure_prevents_dispatch_and_follow_on() -> None:
    """A failed owned-queue stop propagates without play, recommendations, or retry."""
    current = player(source="speaker")
    client = FixtureClient([
        ("players/all", [current]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", current),
        ("player_queues/get_active_queue", queue("speaker", active=True)),
        ("players/get", current),
        ("player_queues/stop", None),
    ])
    request = client._request

    def fail_stop(command: str, **args: JsonValue) -> JsonValue:
        """Record the scripted stop before raising its transport failure.

        Args:
            command:
                Expected Music Assistant RPC name.

            **args:
                Exact request arguments retained by the fixture client.

        """
        response = request(command, **args)
        if command == "player_queues/stop":
            raise MusicAssistantError("queue stop unavailable")
        return response

    with (
        patch.object(client, "_request", side_effect=fail_stop),
        pytest.raises(MusicAssistantError, match="queue stop unavailable"),
    ):
        client.play_music("Song", "Artist")

    assert client.requests[-1] == ("player_queues/stop", {"queue_id": "speaker"})
    assert [command for command, _ in client.requests if command.startswith(
        "player_queues/",
    )] == ["player_queues/get_active_queue", "player_queues/stop"]
    assert not client.replies


@pytest.mark.parametrize("owned", [False, True])
def test_song_initial_dispatch_failure_propagates_without_follow_on(owned: bool) -> None:
    """A rejected song request never triggers recommendations, retries, or rollback.

    Args:
        owned:
            Whether an owned active queue must first be stopped successfully.

    """
    current = player(source="group-queue" if owned else "spotify")
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [current]),
        ("music/search", {"tracks": [track()]}),
        ("players/get", current),
        ("player_queues/get_active_queue", queue(active=owned)),
    ]
    if owned:
        replies.extend([
            ("players/get", current),
            ("player_queues/stop", None),
        ])
    replies.append(("player_queues/play_media", None))
    client = FixtureClient(replies)
    request = client._request

    def fail_start(command: str, **args: JsonValue) -> JsonValue:
        """Reject the initial mutation after recording its exact arguments.

        Args:
            command:
                Scripted Music Assistant operation.

            **args:
                Exact operation arguments recorded by the fixture client.

        """
        response = request(command, **args)
        if command == "player_queues/play_media":
            raise MusicAssistantError("initial playback unavailable")
        return response

    with (
        patch.object(client, "_request", side_effect=fail_start),
        pytest.raises(MusicAssistantError, match="initial playback unavailable"),
    ):
        client.play_music("Song", "Artist")
    assert client.requests[-1] == (
        "player_queues/play_media",
        {"queue_id": "group-queue", "media": "spotify://track/1", "option": "replace", "shuffle": False},
    )
    assert [command for command, _ in client.requests if command in {
        "player_queues/stop", "player_queues/play_media", "player_queues/repeat",
    }] == (["player_queues/stop"] if owned else []) + ["player_queues/play_media"]
    assert not client.replies


@pytest.mark.parametrize(
    "state,source,title",
    [
        ("playing", "spotify", "After"),
        ("paused", "spotify", "After"),
        ("playing", "other", "After"),
        ("playing", "spotify", ""),
    ],
)
def test_resume_metadata_is_observed_after_dispatch(
    state: str, source: str, title: str
) -> None:
    """Metadata refreshes permit native control but stale/missing labels cannot announce.

    Args:
        state:
            Native player state after the play command.

        source:
            Source identity attached to the observed media labels.

        title:
            Observed media title; blank data must not be invented.

    """
    before = player(
        state="paused", current_media={"title": "Before", "artist": "Artist"}
    )
    after = player(
        state=state,
        current_media={"title": title, "artist": "Artist", "source_id": source},
    )
    client = FixtureClient(
        [
            ("players/all", [before]),
            ("players/get", before),
            ("players/cmd/play", None),
            ("players/get", after),
        ]
    )
    result = result_object(client.resume_music())
    assert result["status"] == "resumed"
    if state == "playing" and source == "spotify" and title:
        assert render_music(result) == "Now playing After by Artist."
    else:
        assert "now_playing" not in result
    assert not client.replies


@pytest.mark.parametrize("state", ["playing", "paused", "idle"])
def test_prompt_context_uses_effective_observation(state: str) -> None:
    """Music context resolves the group but exposes only its binary playback state.

    Args:
        state:
            Native effective-group state mapped to on or off without media metadata.

    """
    member = player(active_group="group")
    group = player(
        player_id="group",
        state=state,
        type="group",
        current_media={"title": "Current", "artist": "Artist"},
        group_volume=35,
    )
    client = FixtureClient(
        [("players/all", [member]), ("players/get", member), ("players/get", group)]
    )
    assert client.prompt_context() == {
        "status": "observed",
        "state": "on" if state == "playing" else "off",
    }
    assert not client.replies


@pytest.mark.parametrize("title", ["", " \t"])
def test_artist_only_fuzzy_dynamic_mix(title: str) -> None:
    """Artist-only typo requests use the closest artist URI as their mix seed.

    Args:
        title:
            Absent or whitespace-only song title that retains artist-radio semantics.

    """
    current = player(source="group-queue")
    client = FixtureClient(
        [
            ("players/all", [current]),
            (
                "music/search",
                {
                    "artists": [
                        {
                            "name": "Different",
                            "uri": "spotify://artist/other",
                            "available": True,
                        },
                        {
                            "name": "Artist",
                            "uri": "spotify://artist/1",
                            "available": True,
                        },
                    ]
                },
            ),
            ("players/get", current),
            ("player_queues/get_active_queue", queue(active=True)),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", current),
        ]
    )
    result = result_object(client.play_music(title=title, artist="Artst"))
    assert result["status"] == "started"
    assert result["mode"] == "endless_mix"
    assert result["seed_first"] is False
    assert result_object(result["seed"])["artists"] == ["Artist"]
    assert client.requests[1] == (
        "music/search",
        {"search_query": "Artst", "media_types": ["artist"], "limit": 25},
    )
    assert (
        client.requests[4][1]["media"] == "radio_playlist://playlist/spotify://artist/1"
    )
    assert [request for request in client.requests if request[0].startswith("player_queues/")
            and request[0] not in {"player_queues/get", "player_queues/get_active_queue"}] == [
        (
            "player_queues/play_media",
            {
                "queue_id": "group-queue",
                "media": "radio_playlist://playlist/spotify://artist/1",
                "option": "replace",
            },
        ),
    ]
    assert not client.replies


def test_prior_dynamic_mix_does_not_confirm_new_seed() -> None:
    """An earlier playing dynamic mix is insufficient confirmation of a new request."""
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("music/search", {"tracks": [track()]}),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            (
                "player_queues/get",
                queue(
                    state="playing",
                    is_dynamic=True,
                    sources=[
                        {"uri": "radio_playlist://playlist/spotify://track/earlier"},
                    ],
                ),
            ),
            ("players/get", player()),
        ]
    )
    result = result_object(client.play_music("Song"))
    assert result["confirmation"] == "requested"
    assert result["recommendations"] == "requested"
    assert "playback" not in result
    assert not client.replies


def test_track_mapping_resolves_metadata_before_fuzzy_ranking() -> None:
    """Resolve approximate title mappings and rank their complete artist metadata."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        {"name": "Snog", "uri": "spotify://track/1"},
                    ]
                },
            ),
            ("music/item_by_uri", track(name="Song", artist="Other")),
            ("music/search", {"tracks": []}),
        ]
    )
    candidates, _ = client._candidates("Song", "Artist")
    assert len(candidates) == 1
    assert candidates[0]["title"] == "Song"
    assert candidates[0]["artists"] == ["Other"]
    assert client.requests[1] == ("music/item_by_uri", {"uri": "spotify://track/1"})
    assert not client.replies


def test_typo_candidates_rank_all_available_results() -> None:
    """Rank approximate labels using the best artist while retaining weak fallbacks."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        track("Unrelated", "Nobody", "spotify://track/weak"),
                        track(
                            "Ｓｏｎｇ！",
                            uri="spotify://track/close",
                            artists=[{"name": "Guest"}, {"name": "ARTIST"}],
                        ),
                        track("Sung", "Artst", "spotify://track/approximate"),
                        track("Song", "Artist", available=False),
                    ]
                },
            ),
            ("music/search", {"tracks": []}),
        ]
    )
    candidates, _ = client._candidates("Snog", "Artst")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/close",
        "spotify://track/approximate",
        "spotify://track/weak",
    ]
    assert not client.replies


def test_reverse_query_can_beat_a_lower_ranked_primary_perfect_fit() -> None:
    """A perfect later primary match cannot hide a score-one reverse result."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        track("Alph", "Bet", "spotify://track/approximate"),
                        track("Alpha", "Beta", "spotify://track/exact"),
                    ]
                },
            ),
            (
                "music/search",
                {"tracks": [track("Alpha", "Beta", "spotify://track/reverse")]},
            ),
        ]
    )
    candidates, _ = client._candidates("Alpha", "Beta")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/reverse",
        "spotify://track/approximate",
    ]
    assert [args["search_query"] for _, args in client.requests] == [
        "Beta - Alpha",
        "Alpha - Beta",
    ]
    assert not client.replies


@pytest.mark.parametrize("mode", ["combined", "title", "artist"])
def test_field_count_changes_similarity_and_provider_rank_weights(mode: str) -> None:
    """Single-field similarity outweighs rank more strongly than combined similarity.

    Args:
        mode:
            Combined labels, title-only labels, or artist-only labels to rank.

    """
    values: list[JsonValue] = (
        [
            {"name": "abcd", "uri": "spotify://artist/approximate", "available": True},
            {"name": "abcdef", "uri": "spotify://artist/exact", "available": True},
        ]
        if mode == "artist"
        else [
            track("abcd", "uvwx", "spotify://track/approximate"),
            track("abcdef", "uvwxyz", "spotify://track/exact"),
        ]
    )
    key = "artists" if mode == "artist" else "tracks"
    replies: list[tuple[str, JsonValue]] = [("music/search", {key: values})]
    if mode == "combined":
        replies.append(("music/search", {"tracks": []}))
    client = FixtureClient(replies)
    title = "" if mode == "artist" else "abcdef"
    artist = "uvwxyz" if mode == "combined" else "abcdef" if mode == "artist" else ""
    candidates, _ = client._candidates(title, artist)
    suffixes = (
        ("approximate", "exact") if mode == "combined" else ("exact", "approximate")
    )
    kind = "artist" if mode == "artist" else "track"
    assert [candidate["uri"] for candidate in candidates] == [
        f"spotify://{kind}/{suffix}" for suffix in suffixes
    ]
    assert not client.replies


def test_chinese_transliteration_respects_provider_rank() -> None:
    """Prefer the top-ranked traditional-title JJ Lin result to a later cover."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        track("當你", "JJ Lin", "spotify://track/jj"),
                        track("Unknown", "Nobody", "spotify://track/unrelated"),
                        track("当你", "Cover Singer", "spotify://track/cover"),
                    ]
                },
            ),
            ("music/search", {"tracks": []}),
        ]
    )
    candidates, _ = client._candidates("当你", "林俊杰")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/jj",
        "spotify://track/cover",
        "spotify://track/unrelated",
    ]
    assert [args["search_query"] for _, args in client.requests] == [
        "林俊杰 - 当你",
        "当你 - 林俊杰",
    ]
    assert not client.replies


@pytest.mark.parametrize("swapped", [False, True])
def test_playable_perfect_fit_suppresses_reverse_query(swapped: bool) -> None:
    """A normalized perfect fit in either field orientation needs one search.

    Args:
        swapped:
            Whether the request reverses the catalog title and artist labels.

    """
    client = FixtureClient([("music/search", {"tracks": [track()]})])
    title, artist = ("ＡＲＴＩＳＴ！", "song") if swapped else ("ＳＯＮＧ！", "artist")
    candidates, _ = client._candidates(title, artist)
    assert candidates[0]["uri"] == "spotify://track/1"
    assert len(client.requests) == 1
    assert not client.replies


@pytest.mark.parametrize("primary", [[], [track("Distant", "Nobody")]])
@pytest.mark.parametrize("swapped", [False, True])
def test_reverse_query_supplies_better_or_only_candidate(
    primary: list[JsonValue], swapped: bool
) -> None:
    """Merge a better reverse result even for swapped inputs or an empty primary.

    Args:
        primary:
            Empty original results or an available but weak match.

        swapped:
            Whether the user's title and artist fields are reversed.

    """
    client = FixtureClient(
        [
            ("music/search", {"tracks": primary}),
            ("music/search", {"tracks": [track(uri="spotify://track/reverse")]}),
        ]
    )
    title, artist = ("Artist", "Song") if swapped else ("Song", "Artist")
    candidates, _ = client._candidates(title, artist)
    assert candidates[0]["uri"] == "spotify://track/reverse"
    assert len(candidates) == len(primary) + 1
    assert [args["search_query"] for _, args in client.requests] == [
        f"{artist} - {title}",
        f"{title} - {artist}",
    ]
    assert not client.replies


@pytest.mark.parametrize(
    "title,artist,kind",
    [("ＳＯＮＧ！", "song", "track"), ("Song", "", "track"), ("", "Artist", "artist")],
)
def test_single_or_same_normalized_fields_do_not_reverse(
    title: str, artist: str, kind: str
) -> None:
    """Do not repeat empty searches with one field or normalized-equivalent fields.

    Args:
        title:
            Requested title, possibly omitted.

        artist:
            Requested artist, possibly omitted or normalized equal to the title.

        kind:
            Expected Music Assistant media search category.

    """
    client = FixtureClient([("music/search", {f"{kind}s": []})])
    candidates, _ = client._candidates(title, artist)
    assert not candidates
    assert client.requests == [
        (
            "music/search",
            {
                "search_query": (
                    f"{artist} - {title}" if title and artist else title or artist
                ),
                "media_types": [kind],
                "limit": 25,
            },
        )
    ]
    assert not client.replies


@pytest.mark.parametrize(
    "overrides",
    [
        {"available": False},
        {"is_playable": False},
        {"provider_mappings": [{"available": False}]},
    ],
)
def test_unavailable_perfect_fit_does_not_suppress_reverse(
    overrides: dict[str, JsonValue],
) -> None:
    """An unavailable exact primary cannot hide a playable reverse result.

    Args:
        overrides:
            A top-level or provider-level availability condition that fails.

    """
    client = FixtureClient(
        [
            ("music/search", {"tracks": [{**track(), **overrides}]}),
            ("music/search", {"tracks": [track(uri="spotify://track/playable")]}),
        ]
    )
    candidates, _ = client._candidates("Song", "Artist")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/playable"
    ]
    assert not client.replies


def test_score_ties_keep_original_query_and_provider_order() -> None:
    """Equal combined scores preserve original query order and provider positions."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        track("zz", "yy", "spotify://track/original"),
                        track("accc", "bddd", "spotify://track/later"),
                    ]
                },
            ),
            (
                "music/search",
                {"tracks": [track("xx", "ww", "spotify://track/reverse")]},
            ),
        ]
    )
    candidates, _ = client._candidates("aa", "bb")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/original",
        "spotify://track/later",
        "spotify://track/reverse",
    ]
    assert not client.replies


def test_duplicate_versions_keep_best_score_across_queries() -> None:
    """Keep a better reverse-query version and distinct complete artist sets."""
    client = FixtureClient(
        [
            (
                "music/search",
                {
                    "tracks": [
                        track("Other", "Nobody", "spotify://track/other"),
                        track("Snog", "Artst", "spotify://track/live", version="Live"),
                    ]
                },
            ),
            (
                "music/search",
                {
                    "tracks": [
                        track(
                            "ＳＮＯＧ！",
                            "ARTST",
                            "spotify://track/remaster",
                            version="Remastered",
                        ),
                        track(
                            "Snog",
                            uri="spotify://track/duet",
                            artists=[{"name": "Artst"}, {"name": "Guest"}],
                        ),
                    ]
                },
            ),
        ]
    )
    candidates, _ = client._candidates("Song", "Artist")
    assert [candidate["uri"] for candidate in candidates] == [
        "spotify://track/remaster",
        "spotify://track/duet",
        "spotify://track/other",
    ]
    assert candidates[0]["version"] == "Remastered"
    assert not client.replies


@pytest.mark.parametrize(
    "resolved",
    [
        track("Completely different", uri="spotify://track/wrong"),
        track("Completely different", artists=[]),
        track("Completely different", artists=None),
        track("Completely different", version=None),
    ],
)
def test_approximate_mapping_still_validates_identity_and_metadata(
    resolved: JsonValue,
) -> None:
    """Fuzzy matching cannot bypass mapping URI identity or required metadata checks.

    Args:
        resolved:
            Invalid complete item returned for an approximate search mapping.

    """
    client = FixtureClient(
        [
            (
                "music/search",
                {"tracks": [{"name": "Snog", "uri": "spotify://track/1"}]},
            ),
            ("music/item_by_uri", resolved),
        ]
    )
    with pytest.raises(MusicAssistantError):
        client._candidates("Song", "Artist")
    assert not client.replies


@pytest.mark.parametrize(
    "value",
    [None, {}, {"tracks": None}, {"tracks": [None]}, {"tracks": [track(artists=None)]}],
)
def test_malformed_search_fails_loudly(value: JsonValue) -> None:
    """Null objects, arrays, and required metadata do not silently become not-found.

    Args:
        value:
            Invalid external search payload.

    """
    client = FixtureClient([("players/all", [player()]), ("music/search", value)])
    with pytest.raises(MusicAssistantError):
        client.play_music("Song", "Artist")


def test_null_or_unavailable_queue_never_starts_music() -> None:
    """Explicit new play still requires a real available queue."""
    for value in (None, queue(available=False)):
        replies: list[tuple[str, JsonValue]] = [
            ("players/all", [player()]),
            ("music/search", {"tracks": [track()]}),
            ("players/get", player()),
            ("player_queues/get_active_queue", value),
        ]
        if value is None:
            replies.append(("player_queues/get", None))
        client = FixtureClient(replies)
        with pytest.raises(MusicAssistantError, match="queue"):
            client.play_music("Song")
        assert not client.replies


class Response(BytesIO):
    """Bytes-backed HTTP fixture retaining the requested read bound."""

    status: int
    """HTTP status code."""

    read_size: int | None
    """Last requested read bound in bytes."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        """Prepare an HTTP response without opening sockets.

        Args:
            body:
                Raw HTTP payload bytes.

            status:
                HTTP status returned by the fixture.

        """
        super().__init__(body)
        self.status = status
        self.read_size = None

    def read(self, size: int | None = -1) -> bytes:
        """Retain the byte bound and return fixture data.

        Args:
            size:
                Maximum response bytes requested.

        """
        self.read_size = size
        return super().read(size)


def install_transport(
    monkeypatch: pytest.MonkeyPatch,
    response: Response | Exception,
    *,
    expected_timeout: int = 30,
) -> tuple[MusicClient, list[Request]]:
    """Install an offline opener and retain production HTTP request objects.

    Args:
        monkeypatch:
            Scoped pytest attribute replacement.

        response:
            Raw HTTP response or transport exception.

        expected_timeout:
            Expected socket timeout in seconds.

    """
    client = MusicClient(MusicConfig(), "offline-token")
    requests: list[Request] = []

    def open_request(request: Request, *, timeout: int) -> Response:
        """Assert fixed timeout and return or raise the fixture.

        Args:
            request:
                Production urllib request.

            timeout:
                Network timeout in seconds.

        """
        assert timeout == expected_timeout
        requests.append(request)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(client._opener, "open", open_request)
    return client, requests


def test_http_raw_json_bearer_and_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP RPC consumes raw JSON, uses /api and bearer auth, and bounds the read.

    Args:
        monkeypatch:
            Scoped transport replacement.

    """
    response = Response(b"null")
    client, requests = install_transport(monkeypatch, response)
    assert client._request("players/cmd/pause", player_id="speaker") is None
    request = requests[0]
    assert request.full_url == "http://localhost:8095/api"
    assert request.method == "POST"
    assert request.get_header("Authorization") == "Bearer offline-token"
    assert isinstance(request.data, bytes)
    assert json.loads(request.data) == {
        "command": "players/cmd/pause",
        "args": {"player_id": "speaker"},
    }
    assert response.read_size == 4 * 1024 * 1024 + 1


def test_http_batch_play_waits_longer_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give batch playback time to resolve tracks without retrying a mutation.

    Args:
        monkeypatch:
            Scoped transport replacement.

    """
    client, requests = install_transport(
        monkeypatch, TimeoutError(), expected_timeout=60
    )
    with pytest.raises(MusicAssistantError, match="timed out after 60 seconds"):
        client._request("player_queues/play_media", media=["spotify://track/example"])
    assert len(requests) == 1


@pytest.mark.parametrize(
    "body",
    [b"", b"{", b"<html>oops</html>", b"\xff", b"NaN", b"x" * (4 * 1024 * 1024 + 1)],
)
def test_http_invalid_payload(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    """Malformed and oversized HTTP bodies fail without leaking content.

    Args:
        monkeypatch:
            Scoped transport replacement.

        body:
            Invalid or oversized raw payload.

    """
    client, requests = install_transport(monkeypatch, Response(body))
    with pytest.raises(MusicAssistantError):
        client._request("players/all")
    assert len(requests) == 1


@pytest.mark.parametrize("code", [301, 302, 307, 401, 403, 500])
def test_http_errors_are_redacted_and_not_retried(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """HTTP failure diagnostics contain status, never headers, body, URL credentials, or token.

    Args:
        monkeypatch:
            Scoped transport replacement.

        code:
            Redirect, authorization, or server error status.

    """
    error = HTTPError(
        "http://offline-token/",
        code,
        "offline-token",
        Message(),
        BytesIO(b"offline-token"),
    )
    client, requests = install_transport(monkeypatch, error)
    with pytest.raises(MusicAssistantError, match=str(code)) as caught:
        client._request("players/cmd/pause", player_id="speaker")
    assert "offline-token" not in str(caught.value)
    assert caught.value.__suppress_context__
    assert len(requests) == 1


@pytest.mark.parametrize(
    "error",
    [
        URLError("offline-token"),
        TimeoutError("offline-token"),
        IncompleteRead(b"offline-token"),
    ],
)
def test_transport_errors_do_not_leak_or_retry(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Network and truncated-response failures preserve uncertain mutation status without retries.

    Args:
        monkeypatch:
            Scoped transport replacement.

        error:
            Simulated network or HTTP framing failure.

    """
    client, requests = install_transport(monkeypatch, error)
    with pytest.raises(MusicAssistantError) as caught:
        client._request("players/cmd/play", player_id="speaker")
    assert "offline-token" not in str(caught.value)
    assert len(requests) == 1


def test_redirect_handler_refuses_every_destination() -> None:
    """Production opener installs a handler that cannot forward bearer credentials."""
    client = MusicClient(MusicConfig(), "offline-token")
    handlers = [
        handler
        for handler in vars(client._opener)["handlers"]
        if isinstance(handler, music._NoRedirect)
    ]
    assert len(handlers) == 1
    for code in (301, 302, 303, 307, 308):
        assert (
            handlers[0].redirect_request(
                Request("http://localhost:8095/api"),
                None,
                code,
                "redirect",
                {},
                "http://other/api",
            )
            is None
        )


def test_http_status_is_checked_even_if_opener_returns_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-2xx response cannot masquerade as successful raw JSON.

    Args:
        monkeypatch:
            Scoped transport replacement.

    """
    client, _ = install_transport(monkeypatch, Response(b"null", status=500))
    with pytest.raises(MusicAssistantError, match="500"):
        client._request("players/all")


@pytest.mark.parametrize(
    "payload", [None, {}, {"player_id": "speaker", "available": "yes"}]
)
def test_player_boundary_errors_are_sanitized(payload: Any) -> None:
    """Malformed player responses fail as MusicAssistantError rather than coercing state.

    Args:
        payload:
            Invalid player response.

    """
    client = FixtureClient([("players/all", [payload])])
    with pytest.raises(MusicAssistantError, match="Malformed"):
        client.players()


def test_tool_and_direct_outcomes_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Public and registered calls log names, arguments, and observed playback outcomes.

    Args:
        caplog:
            Captured module logger records, including debug candidate projections.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    client = FixtureClient(
        [
            ("players/all", [player(state="idle")]),
            ("players/get", player(state="idle")),
            ("players/cmd/play", None),
            ("players/get", player()),
        ]
    )
    tool = client.tools()[2]
    assert result_object(tool.handler(PlayMusicArguments()))["status"] == "resumed"
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        'play_music args={"title": "", "artist": ""}' in text for text in messages
    )
    assert any(
        "resume_music status=resumed confirmation=observed" in text for text in messages
    )
    assert any(
        "play_music status=resumed confirmation=observed" in text for text in messages
    )
    assert not any("Idle native resume" in text for text in messages)
    caplog.clear()
    client = FixtureClient(
        [
            ("players/all", [player(state="paused")]),
            ("players/get", player(state="paused")),
        ]
    )
    assert result_object(client.pause_music())["status"] == "already_paused"
    assert "pause_music status=already_paused confirmation=observed" in caplog.text


def test_candidates_and_results_logged_without_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ranked search details live in debug logs with any echoed bearer redacted.

    Args:
        caplog:
            Captured logger output.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    client = FixtureClient(
        [
            ("players/all", [player()]),
            ("music/search", {"tracks": [track(name="offline-token")]}),
            ("music/search", {"tracks": []}),
            ("players/get", player()),
            ("player_queues/get_active_queue", queue()),
            ("player_queues/play_media", None),
            ("player_queues/repeat", None),
            ("player_queues/play_media", None),
            ("player_queues/get", queue()),
            ("players/get", player()),
        ]
    )
    assert result_object(client.play_music("Song", "Artist"))["status"] == "started"
    assert "Music search" in caplog.text
    assert "spotify://track/1" in caplog.text
    assert "play_music result=" in caplog.text
    assert "offline-token" not in caplog.text
    assert "[redacted]" in caplog.text
    assert not client.replies


def test_rpc_logs_only_selected_response_fields(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """RPC diagnostics retain command/arguments and compact state without raw private metadata.

    Args:
        monkeypatch:
            Offline transport replacement.

        caplog:
            Captured debug logs.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    body = json.dumps(
        {
            "player_id": "offline-token",
            "playback_state": "paused",
            "credentials": "unrelated-secret",
            "provider_metadata": {"private": "hidden"},
        }
    ).encode()
    client, _ = install_transport(monkeypatch, Response(body))
    client._request("players/get", player_id="offline-token")
    assert "Music RPC players/get args=" in caplog.text
    assert '"playback_state": "paused"' in caplog.text
    assert "status=ok" in caplog.text
    for secret in ("offline-token", "unrelated-secret", "hidden", "credentials"):
        assert secret not in caplog.text


def test_failure_logs_full_redacted_traceback_and_notes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Transport failures preserve sanitized original chains and notes before reaching callers.

    Args:
        monkeypatch:
            Offline transport replacement.

        caplog:
            Captured error diagnostics.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    cause = ValueError("upstream offline-token")
    cause.add_note("original note offline-token")
    error = URLError("connection offline-token")
    error.__cause__ = cause
    error.add_note("transport note offline-token")
    client, requests = install_transport(monkeypatch, error)
    with pytest.raises(MusicAssistantError):
        client._request("players/cmd/play", player_id="speaker")
    assert len(requests) == 1
    assert "Traceback (most recent call last)" in caplog.text
    assert "URLError" in caplog.text and "ValueError" in caplog.text
    assert "original note [redacted]" in caplog.text
    assert "transport note [redacted]" in caplog.text
    assert "offline-token" not in caplog.text
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_direct_validation_failure_logs_sanitized_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Strict argument errors are logged even when direct CLI calls bypass the registry.

    Args:
        caplog:
            Captured public-operation diagnostic records.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    client = FixtureClient([])
    invalid_title: Any = ["offline-token"]
    with pytest.raises(ValidationError):
        client.play_music(title=invalid_title)
    assert "play_music status=error" in caplog.text
    assert "ValidationError" in caplog.text
    assert "offline-token" not in caplog.text
    assert not client.requests


def test_redaction_handles_serialized_token_spellings() -> None:
    """JSON and exception repr escaping cannot reveal credentials in diagnostics."""
    token = 'token\\with"escapes'
    client = MusicClient(MusicConfig(), token)
    for text in (token, json.dumps({"value": token}), repr(token)):
        result = client._redact(text)
        assert "[redacted]" in result
        assert "token" not in result


def daylist_track(uri: str = "spotify://track/1") -> dict[str, JsonValue]:
    """Build a track object with the identity and provider data needed by MA.

    Args:
        uri:
            Track URI included in the playlist response.

    """
    item_id = uri.rsplit("/", 1)[-1]
    return track(
        uri=uri,
        item_id=item_id,
        provider="spotify",
        duration=180,
        artists=[{
            "name": "Artist", "item_id": "artist", "provider": "spotify",
            "media_type": "artist",
        }],
        provider_mappings=[{
            "item_id": item_id, "provider_domain": "spotify",
            "provider_instance": "spotify-id", "available": True,
        }],
    )


def test_daylist_fetches_each_snapshot_and_plays_ordered_tracks() -> None:
    """Refresh twice and pass full track objects unchanged and in order."""
    provider: JsonValue = [{"domain": "spotify", "instance_id": "spotify-id", "available": True}]
    first: list[JsonValue] = [daylist_track("spotify://track/first"), daylist_track("spotify://track/second")]
    second: list[JsonValue] = [daylist_track("spotify://track/changed")]

    def cycle(tracks: JsonValue) -> list[tuple[str, JsonValue]]:
        """Build one complete request cycle.

        Args:
            tracks:
                Playlist response returned for this cycle.
        """
        return [("players/all", [player()]), ("providers", provider),
                ("music/playlists/playlist_tracks", tracks), ("players/get", player()),
                ("player_queues/get_active_queue", queue()), ("player_queues/play_media", None),
                ("players/get", player()), ("player_queues/get_active_queue", queue())]

    client = FixtureClient(cycle(first) + cycle(second))
    tool = client.tools()[2]
    for expected in (first, second):
        result = tool.handler(tool.arguments.model_validate({"playlist": "daylist"}))
        assert render_music(result) == "Requested your Spotify daylist."
        assert client.requests[-3] == ("player_queues/play_media", {"queue_id": "group-queue", "media": expected, "option": "replace", "shuffle": False})
    refreshes = [args for command, args in client.requests if command == "music/playlists/playlist_tracks"]
    assert refreshes == [{"item_id": "37i9dQZF1EP6YuccBxUcC1", "provider_instance_id_or_domain": "spotify-id", "force_refresh": True}] * 2
    assert not client.replies


@pytest.mark.parametrize("providers,tracks", [
    ([], None),
    ([{"domain": "spotify", "instance_id": "a", "available": True}, {"domain": "spotify", "instance_id": "b", "available": True}], None),
    ([{"domain": "spotify", "instance_id": "a", "available": True}], []),
    ([{"domain": "spotify", "instance_id": "a", "available": True}], [{"uri": ""}]),
    ([{"domain": "spotify", "instance_id": "a", "available": True}], [daylist_track(), {"uri": "spotify://track/2", "media_type": "track"}]),
])
def test_daylist_invalid_retrieval_never_dispatches(providers: JsonValue, tracks: JsonValue) -> None:
    """Reject missing or ambiguous providers and unusable snapshots before playback.

    Args:
        providers:
            Provider response to inspect.

        tracks:
            Playlist response or None if no retrieval is expected.
    """
    replies: list[tuple[str, JsonValue]] = [("players/all", [player()]), ("providers", providers)]
    if tracks is not None:
        replies.append(("music/playlists/playlist_tracks", tracks))
    client = FixtureClient(replies)
    result = client.play_music(playlist="daylist")
    assert result_object(result)["status"] == "daylist_failed"
    assert "couldn't load" in render_music(result)
    assert not client.replies
    assert all(command != "player_queues/play_media" for command, _ in client.requests)


def test_daylist_rpc_failure_is_reported_without_playback() -> None:
    """A failed playlist RPC produces a concise refusal without queue mutation."""
    client = FixtureClient([("players/all", [player()]), ("providers", [{"domain": "spotify", "instance_id": "a", "available": True}])])
    original = client._request

    def fail(command: str, **args: JsonValue) -> JsonValue:
        """Fail playlist retrieval while retaining the fixture for other commands.

        Args:
            command:
                Requested RPC.

            **args:
                RPC arguments.
        """
        if command == "music/playlists/playlist_tracks":
            raise MusicAssistantError("offline")
        return original(command, **args)

    with patch.object(client, "_request", side_effect=fail):
        assert result_object(client.play_music(playlist="daylist"))["status"] == "daylist_failed"
    assert all(command != "player_queues/play_media" for command, _ in client.requests)


def test_daylist_selector_rejects_song_constraints() -> None:
    """An explicit playlist cannot silently override a song or artist request."""
    with pytest.raises(ValidationError):
        PlayMusicArguments(playlist="daylist", title="daylist")
    assert PlayMusicArguments(title="DAY list").playlist == "daylist"
    assert PlayMusicArguments(title="daylist", artist="Artist").playlist == ""
    assert PlayMusicArguments(title="A daylist song").playlist == ""


def test_daylist_dispatch_failure_is_not_retried() -> None:
    """Report uncertainty when a queue write fails without issuing another write."""
    client = FixtureClient([
        ("players/all", [player()]),
        ("providers", [{"domain": "spotify", "instance_id": "a", "available": True}]),
        ("music/playlists/playlist_tracks", [daylist_track()]),
        ("players/get", player()),
        ("player_queues/get_active_queue", queue()),
    ])
    request = client._request

    def fail(command: str, **args: JsonValue) -> JsonValue:
        """Inject a queue write failure without replacing the read fixtures.

        Args:
            command:
                RPC to execute.

            **args:
                RPC arguments.

        """
        if command == "player_queues/play_media":
            raise MusicAssistantError("offline")
        return request(command, **args)

    with patch.object(client, "_request", side_effect=fail) as rpc:
        result = client.play_music(playlist="daylist")
    writes = [entry for entry in rpc.call_args_list if entry.args[0] == "player_queues/play_media"]
    assert writes == [call(
        "player_queues/play_media", queue_id="group-queue", media=[daylist_track()],
        option="replace", shuffle=False,
    )]
    assert not client.replies
    assert render_music(result) == "I couldn't confirm playback. Please check the music app."


def test_daylist_media_batch_logs_count_not_metadata(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The HTTP body retains full tracks while logs omit their provider metadata.

    Args:
        monkeypatch:
            Scoped offline transport replacement.

        caplog:
            Captured debug records from the real RPC wrapper.

    """
    caplog.set_level(logging.DEBUG, logger="hoast.music")
    client, requests = install_transport(
        monkeypatch, Response(b"null"), expected_timeout=60
    )
    track_object = daylist_track()
    track_object["metadata"] = {"description": "private-provider-data"}
    batch: list[JsonValue] = [track_object]
    client._request("player_queues/play_media", queue_id="speaker", media=batch)
    body = requests[0].data
    assert isinstance(body, bytes)
    assert json.loads(body)["args"]["media"] == batch
    assert '"media": {"count": 1}' in caplog.text
    assert "private-provider-data" not in caplog.text


@pytest.mark.parametrize("state,uri,expected", [
    ("playing", "spotify://track/1", "Spotify daylist is playing. Now playing Song."),
    ("paused", "spotify://track/1", "Requested your Spotify daylist."),
    ("playing", "spotify://track/other", "Requested your Spotify daylist."),
])
def test_daylist_speech_requires_matching_playing_observation(
    state: str, uri: str, expected: str
) -> None:
    """Only a playing track in the fetched snapshot supports a current-song claim.

    Args:
        state:
            Post-dispatch player state.

        uri:
            Observed track identity.

        expected:
            Grounded spoken response.
    """
    client = FixtureClient([
        ("players/all", [player()]),
        ("providers", [{"domain": "spotify", "instance_id": "a", "available": True}]),
        ("music/playlists/playlist_tracks", [daylist_track()]),
        ("players/get", player()),
        ("player_queues/get_active_queue", queue(current_item={"queue_item_id": "old"})),
        ("player_queues/play_media", None),
        ("players/get", player(state=state, source="group-queue", current_media={"title": "Song", "artist": "Artist", "uri": uri, "queue_item_id": "new"})),
        ("player_queues/get_active_queue", queue(active=True, state="playing", current_item={"queue_item_id": "new", "media_item": {"uri": uri}})),
    ])
    assert render_music(client.play_music(title="my Day List")) == expected
    assert not client.replies


@pytest.mark.parametrize("scenario", ["preexisting", "route_drift", "wrong_queue", "wrong_source", "missing_identity", "mismatched_item"])
def test_daylist_unproven_provenance_is_requested(scenario: str) -> None:
    """Do not attribute an existing track or another route to the dispatch.

    Args:
        scenario:
            Evidence gap or route mismatch in the readback.
    """
    before_id = "new" if scenario == "preexisting" else "old"
    after_player = player(
        source="other" if scenario == "wrong_source" else "group-queue",
        current_media={"title": "Song", "artist": "Artist", "uri": "spotify://track/1", "queue_item_id": "other" if scenario == "mismatched_item" else "new"},
        **({"active_group": "other-player"} if scenario == "route_drift" else {}),
    )
    replies: list[tuple[str, JsonValue]] = [
        ("players/all", [player()]),
        ("providers", [{"domain": "spotify", "instance_id": "a", "available": True}]),
        ("music/playlists/playlist_tracks", [daylist_track()]),
        ("players/get", player(current_media={"uri": "spotify://track/1", "queue_item_id": before_id})),
        ("player_queues/get_active_queue", queue(current_item={"queue_item_id": None if scenario == "missing_identity" else before_id})),
        ("player_queues/play_media", None),
        ("players/get", after_player),
    ]
    if scenario == "route_drift":
        replies.append(("players/get", player("other-player", source="group-queue", current_media={"title": "Song", "artist": "Artist", "uri": "spotify://track/1", "queue_item_id": "new"})))
    replies.append(("player_queues/get_active_queue", queue(queue_id="other-queue" if scenario == "wrong_queue" else "group-queue", active=True, state="playing", current_item={"queue_item_id": "new", "media_item": {"uri": "spotify://track/1"}})))
    client = FixtureClient(replies)
    assert render_music(client.play_music(playlist="daylist")) == "Requested your Spotify daylist."
    assert not client.replies
