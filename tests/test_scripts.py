"""Guards on the Windows scripts.

Windows PowerShell 5.1 - the version that ships with Windows Server - decodes
.ps1 files as ANSI (Windows-1252) unless they carry a UTF-8 BOM. A non-ASCII
character therefore mojibakes on the server, and some of the resulting bytes are
characters PowerShell treats as syntax. An em dash (U+2014, bytes E2 80 94)
decodes byte 0x94 to U+201D, a right curly quote, which PowerShell accepts as a
*closing double quote* - silently ending a string early and cascading parse
errors through the rest of the file.

Keeping these files pure ASCII sidesteps the whole encoding question.
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "scripts"

WINDOWS_SCRIPTS = sorted(
    p for p in SCRIPT_DIR.iterdir() if p.suffix.lower() in {".ps1", ".bat", ".cmd"}
)


def test_windows_scripts_exist() -> None:
    """A rename that breaks the documented commands should fail here."""
    names = {p.name for p in WINDOWS_SCRIPTS}
    assert {"install.ps1", "run_api.ps1", "install_service.ps1"} <= names


@pytest.mark.parametrize("script", WINDOWS_SCRIPTS, ids=lambda p: p.name)
def test_script_is_pure_ascii(script: Path) -> None:
    raw = script.read_bytes()
    offenders = [
        (index, byte) for index, byte in enumerate(raw) if byte > 0x7F
    ]
    if not offenders:
        return

    # Report the first offender with its line number, so the fix is obvious.
    index, byte = offenders[0]
    line = raw[:index].count(b"\n") + 1
    context = raw[max(0, index - 40) : index + 40].decode("utf-8", errors="replace")
    pytest.fail(
        f"{script.name} line {line} contains non-ASCII byte 0x{byte:02X} "
        f"({len(offenders)} total). PowerShell 5.1 will mis-decode it and may "
        f"break string parsing. Replace it with ASCII.\n  ...{context}..."
    )


@pytest.mark.parametrize("script", WINDOWS_SCRIPTS, ids=lambda p: p.name)
def test_script_has_no_utf8_bom(script: Path) -> None:
    """A BOM would also work, but only if every file has one.

    Pure ASCII is the simpler invariant to hold, and a stray BOM in one file
    suggests someone re-saved it in an editor with different defaults.
    """
    assert not script.read_bytes().startswith(b"\xef\xbb\xbf"), (
        f"{script.name} has a UTF-8 BOM. Keep these files plain ASCII instead."
    )
