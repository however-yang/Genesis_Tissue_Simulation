"""Check direct Python entry behavior, stream inputs and optional feedback output."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from HYC.HYC_External_Driver.cli import main


class ExternalCommandLineTests(unittest.TestCase):
    def test_stdin_advances_one_frame_per_command(self):
        source = StringIO('{"grasper": {"pitch_deg": 10}}\n\n{}\n')
        output = StringIO()
        errors = StringIO()
        with patch("sys.stdin", source), redirect_stdout(output), redirect_stderr(errors):
            code = main(["--mode", "python", "--dt", ".01", "--stdin", "--headless"])
        self.assertEqual(code, 0)
        frames = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([frame["step"] for frame in frames], [1, 2])
        self.assertEqual(frames[1]["time_s"], .02)
        self.assertGreater(frames[1]["motion"]["grasper"]["joints"]["pitch"]["angle_deg"],
                           frames[0]["motion"]["grasper"]["joints"]["pitch"]["angle_deg"])

    def test_json_timestep_and_output_without_screenshots(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "feedback.jsonl"
            with redirect_stdout(StringIO()):
                code = main(["--mode", "python", "--input", str(Path(__file__).parent / "example_motion.json"),
                             "--output", str(output)])
            self.assertEqual(code, 0)
            frames = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(frames), 120)
            self.assertEqual(frames[-1]["time_s"], 4)
            self.assertEqual(list(Path(temporary).iterdir()), [output])
            original = output.read_bytes()
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--mode", "python", "--input", str(output), "--output", str(output)])
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
