import contextlib
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import generate_trapdoor_data


class FakeProcess:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(
            "INFO: Executing generate_training_data command\n"
            "5,000 sfens, 500 sfens/second, draw rate 0%, at now\n"
        )

    def wait(self):
        return 0

    def kill(self):
        raise AssertionError("A successful engine process should not be killed.")


class TrapDoorProgressTests(unittest.TestCase):
    def test_run_engine_streams_progress_and_eta(self):
        process = FakeProcess()
        output = io.StringIO()
        progress = {
            "split": "train",
            "offset": 0,
            "total": 10000,
            "started_at": time.monotonic() - 10,
        }

        with patch.object(generate_trapdoor_data.subprocess, "Popen", return_value=process):
            with contextlib.redirect_stdout(output):
                result = generate_trapdoor_data.run_engine(
                    Path("engine"),
                    Path("variants.ini"),
                    Path("."),
                    ["uci"],
                    None,
                    progress=progress,
                )

        self.assertIn("5,000 sfens", result)
        self.assertIn("[train] 5,000/10,000 positions", output.getvalue())
        self.assertIn("ETA 0:10", output.getvalue())
        self.assertIn("INFO: Executing generate_training_data command", output.getvalue())

    def test_validation_only_skips_train_and_uses_next_seed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            engine = Path(temp_dir) / "engine.exe"
            variants = Path(temp_dir) / "variants.ini"
            output_dir = Path(temp_dir) / "output"
            engine.touch()
            variants.touch()
            arguments = [
                "generate_trapdoor_data.py",
                "--engine", str(engine),
                "--variants-ini", str(variants),
                "--output-dir", str(output_dir),
                "--train-count", "1000000",
                "--validation-count", "100000",
                "--seed", "50",
                "--validation-only",
            ]
            with patch.object(sys, "argv", arguments):
                with patch.object(generate_trapdoor_data, "generate_dataset") as generate:
                    generate_trapdoor_data.main()

        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args.args[3:5], ("validation", 100000))
        self.assertEqual(generate.call_args.args[7], 51)


if __name__ == "__main__":
    unittest.main()
