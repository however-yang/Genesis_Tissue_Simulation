"""Check direct Python entry behavior, stream inputs and optional feedback output."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from HYC.HYC_External_Driver.cli import main
from HYC.HYC_External_Driver import ExternalMotionDriver


class ExternalCommandLineTests(unittest.TestCase):
    def test_window_receives_unconsumed_frames_and_feedback_records_only_steps(self):
        def make_driver(**kwargs):
            return ExternalMotionDriver(mode="python", dt_s=1 / 30)

        viewer = Mock()
        viewer.is_open.return_value = True
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "feedback.jsonl"

            def play(frames, *, autoplay):
                self.assertFalse(autoplay)
                self.assertEqual(create.call_args.args[0].frame.step, 0)
                self.assertEqual(output.read_text(encoding="utf-8"), "")
                self.assertEqual([frame.step for frame in frames], [1, 2])
                return True

            viewer.play.side_effect = play
            with patch("HYC.HYC_External_Driver.cli.ExternalMotionDriver", side_effect=make_driver), \
                    patch("HYC.HYC_External_Driver.cli.MotionViewer", return_value=viewer) as create, \
                    redirect_stdout(StringIO()):
                self.assertEqual(main(["--case", "external-motion", "--steps", "2",
                                       "--output", str(output)]), 0)
            self.assertEqual([json.loads(line)["step"] for line in output.read_text(encoding="utf-8").splitlines()],
                             [1, 2])
        viewer.play.assert_called_once()
        viewer.hold.assert_called_once_with(playback_state="FINISHED")
        viewer.close.assert_called_once()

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
