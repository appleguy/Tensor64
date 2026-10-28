#!/usr/bin/env python3
"""Prove the historical ad-hoc runner stops before any SC64 preflight path."""
import contextlib
import io
from unittest.mock import patch

import run_console


def main():
    with patch.object(run_console, "digest_rom", side_effect=AssertionError("ROM inspection ran")):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                run_console.main(["--execute", "--capture", "/tmp/unused.capture"])
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("legacy direct physical runner unexpectedly accepted --execute")

    try:
        run_console.run_physical(None, None, 1, 0)
    except RuntimeError as exc:
        assert "disabled" in str(exc)
    else:
        raise AssertionError("run_physical unexpectedly exposed an acquisition path")
    print("PASS multiposition direct runner rejects physical execution before any guard/session import")


if __name__ == "__main__":
    main()
