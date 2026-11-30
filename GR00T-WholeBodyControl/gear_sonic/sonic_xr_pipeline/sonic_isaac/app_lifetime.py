"""Preserve primary failures when Isaac's SimulationApp.close exits Python."""

from __future__ import annotations

import sys
import traceback


class AppLifetime:
    """Register with ``ExitStack.push(AppLifetime(app))`` before other resources.

    SimulationApp.close defaults to exit_code=0 and may terminate the process.
    Print the original traceback first and pass a failing status explicitly so
    cleanup cannot make a failed scene/control run look successful.
    """

    def __init__(self, app):
        self.app = app

    def __enter__(self):
        return self.app

    def __exit__(self, exc_type, exc, tb):
        failed = exc is not None and not (isinstance(exc, SystemExit) and exc.code in (None, 0))
        if failed:
            print("[SONIC-ISAAC] Failure before SimulationApp cleanup:", file=sys.stderr, flush=True)
            traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
            sys.stderr.flush()
        try:
            self.app.close(exit_code=1 if failed else 0)
        except BaseException:
            if exc is not None:
                # In builds that raise SystemExit instead of exiting in native
                # code, the original failure must remain the primary error.
                raise exc.with_traceback(tb)
            raise
        return False
