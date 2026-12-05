"""CLI result semantics, independent of CUDA and training data."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PilotCLITests(unittest.TestCase):
    def test_partial_complete_and_deadline_exit_codes(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "pilot_architecture.py"
        spec = importlib.util.spec_from_file_location("pilot_architecture", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job.json"
            job.write_text(json.dumps({"id": "tear"}), encoding="utf-8")
            for complete in (True, False):
                with self.subTest(complete=complete):
                    output = root / str(complete)
                    output.mkdir()
                    fake = SimpleNamespace(run=lambda **kwargs: {"status": "partial", "pilot_complete": complete})
                    with patch("sys.argv", ["pilot_architecture.py", "--job", str(job), "--output", str(output)]), \
                         patch("importlib.import_module", return_value=fake), contextlib.redirect_stdout(io.StringIO()):
                        if complete:
                            module.main()
                        else:
                            with self.assertRaises(SystemExit) as exc:
                                module.main()
                            self.assertEqual(exc.exception.code, 2)
                    receipt = json.loads((output / "pilot_invocation_receipt.json").read_text())
                    self.assertEqual(receipt["result"]["pilot_complete"], complete)


if __name__ == "__main__":
    unittest.main()
