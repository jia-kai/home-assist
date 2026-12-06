"""Install the reviewed Music Assistant 2.10.14 AirPlay discovery patch."""

from __future__ import annotations

import hashlib
import sysconfig
from pathlib import Path

PROVIDER_PATH = (
    Path(sysconfig.get_path("purelib"))
    / "music_assistant/providers/airplay/provider.py"
)
EXPECTED_SHA256 = "cb1b31058c7b6600bad793bb79183dd666f4c33c1814b7f8af8e9229fef13e54"


def apply_patch(source: str, patch: str) -> str:
    """Apply one provider.py unified diff, requiring unique exact hunk matches.

    Args:
        source:
            Verified upstream source.

        patch:
            Single-file diff with context lines.
    """
    header, *hunks = patch.split("\n@@ ")
    if header != "--- provider.py\n+++ provider.py" or not hunks:
        raise RuntimeError("AirPlay discovery patch must target only provider.py")
    for number, hunk in enumerate(hunks, 1):
        _, *lines = hunk.splitlines()
        if not lines or any(not line.startswith((" ", "-", "+")) for line in lines):
            raise RuntimeError(f"Invalid AirPlay discovery patch hunk {number}")
        old = "".join(f"{line[1:]}\n" for line in lines if not line.startswith("+"))
        new = "".join(f"{line[1:]}\n" for line in lines if not line.startswith("-"))
        if not old or source.count(old) != 1:
            raise RuntimeError(
                f"AirPlay discovery patch hunk {number} must match exactly once"
            )
        source = source.replace(old, new, 1)
    return source


def install(provider_path: Path, bundle: Path) -> None:
    """Verify the provider and compile its patched source and helpers before writing.

    Args:
        provider_path:
            Installed AirPlay provider.py to update.

        bundle:
            Staging directory containing the diff and helper modules.
    """
    source = provider_path.read_bytes()
    actual = hashlib.sha256(source).hexdigest()
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            "Unsupported Music Assistant AirPlay provider.py revision: "
            f"expected {EXPECTED_SHA256}, got {actual}"
        )
    patched = apply_patch(
        source.decode("utf-8"),
        (bundle / "airplay_direct.patch").read_text(encoding="utf-8"),
    )
    helpers = {
        name: (bundle / name).read_bytes()
        for name in ("airplay_cache.py", "airplay_direct.py")
    }
    compile(patched, str(provider_path), "exec")
    for name, helper in helpers.items():
        compile(helper, str(provider_path.with_name(name)), "exec")
    for name, helper in helpers.items():
        provider_path.with_name(name).write_bytes(helper)
    provider_path.write_text(patched, encoding="utf-8")


def main() -> None:
    """Install the discovery hooks into the active Python environment."""
    install(PROVIDER_PATH, Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
