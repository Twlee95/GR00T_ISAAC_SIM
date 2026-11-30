import contextlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

path = Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline/sonic_isaac/app_lifetime.py"
spec = importlib.util.spec_from_file_location("sonic_app_lifetime", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AppLifetimeTests(unittest.TestCase):
    def test_normal_close_status_zero(self):
        status = []
        with contextlib.ExitStack() as stack:
            stack.push(module.AppLifetime(SimpleNamespace(close=lambda **kw: status.append(kw["exit_code"]))))
        self.assertEqual(status, [0])

    def test_error_survives_close_system_exit(self):
        status = []
        def close(**kw):
            status.append(kw["exit_code"])
            raise SystemExit(0)
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            with self.assertRaisesRegex(ValueError, "original marker"):
                with contextlib.ExitStack() as stack:
                    stack.push(module.AppLifetime(SimpleNamespace(close=close)))
                    raise ValueError("original marker")
        self.assertEqual(status, [1])
        self.assertIn("ValueError: original marker", output.getvalue())

    def test_primary_exception_not_suppressed_if_close_returns(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                with module.AppLifetime(SimpleNamespace(close=lambda **kw: None)):
                    raise RuntimeError("failure")


if __name__ == "__main__":
    unittest.main()
