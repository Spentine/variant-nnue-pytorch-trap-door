import contextlib
import io
import sys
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


if __name__ == "__main__":
    unittest.main()
