"""Verify configuration migration boundaries, public compatibility and local tissue defaults."""
from pathlib import Path
from dataclasses import fields
import tempfile
import unittest

from HYC.senario_control import commands, config, hyc_movecontrol_config
from HYC.senario_control.instrument_control import config as old_motion_config
from HYC.senario_control.parameters import HYC_CONFIG_PATH, MOTION_CONFIG_PATH, SCENE_CONFIG_PATH
from HYC.senario_control.parameters import cuda_input, instruments, scene, settings
from HYC.senario_control.instrument_control import Grasper, Scissors
from HYC.senario_control.instrument_driver import MotionBridge
from unittest.mock import patch


class ParameterMigrationTests(unittest.TestCase):
    def test_legacy_python_imports_refer_to_the_same_types_and_functions(self):
        for field in fields(settings.HYCSettings):
            self.assertEqual(getattr(commands.Settings(), field.name), getattr(settings.HYC_DEFAULTS, field.name))
        self.assertIs(config.ScenarioConfig, scene.ScenarioConfig)
        self.assertIs(old_motion_config.JointConfig, instruments.JointConfig)
        self.assertIs(hyc_movecontrol_config.SceneInput, cuda_input.SceneInput)
        self.assertIs(hyc_movecontrol_config.build_scene_input, cuda_input.build_scene_input)

    def test_old_scene_and_motion_paths_resolve_to_canonical_values(self):
        root = Path(__file__).parents[1]
        old_scene = config.load_config(root / "configs" / "kidney.toml")
        new_scene = scene.load_config(SCENE_CONFIG_PATH)
        self.assertEqual(old_scene, new_scene)
        resolved = scene.resolve_settings(new_scene)
        self.assertEqual(bytes(cuda_input.build_scene_input(old_scene, resolved, grid_spacing_cm=.1)),
                         bytes(cuda_input.build_scene_input(new_scene, resolved, grid_spacing_cm=.1)))
        self.assertEqual(old_motion_config.load_config(root / "instrument_control" / "configs" / "instruments.toml"),
                         instruments.load_config(MOTION_CONFIG_PATH))

    def test_user_file_named_kidney_is_not_redirected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kidney.toml"
            path.write_text('scene="wall"\n[physics]\nyoung_pa=4321\n', encoding="utf-8")
            parsed = scene.load_config(path)
            self.assertEqual(parsed.scene, "wall")
            self.assertEqual(scene.resolve_settings(parsed).young_pa, 4321)

    def test_local_render_keeps_teacher_settings_and_geometry_defaults(self):
        from HYC.HYCtissue.kidney import Kidney as LocalKidney
        from HYC.HYCtissue.native_backend import Settings as LocalSettings
        from HYC.teacher_dependencies.endoscopic_tissue.native_backend import Settings as TeacherSettings
        from HYC.senario_control.kidney import Kidney
        self.assertIs(LocalSettings, TeacherSettings)
        local, motion = LocalKidney(), Kidney()
        for field in ("half_extents", "tumor_half_extents", "tumor_offset", "blend", "bed_depth"):
            self.assertEqual(getattr(local, field), getattr(motion, field))

    def test_hyc_settings_exclude_teacher_base_and_legacy_fields(self):
        names = {field.name for field in fields(settings.HYCSettings)}
        self.assertEqual(len(names), 13)
        teacher_fields = {"dt", "substeps", "young_pa", "poisson", "density_kg_m3",
                          "blade_preload_n", "start_force_n", "cut_force_n", "scissors_jaw_stiffness"}
        self.assertFalse(names & teacher_fields)

    def test_parameter_directory_excludes_teacher_configuration_files(self):
        root = Path(settings.__file__).parent
        for name in ("legacy_adapter.py", "presets.py", "targets.py", "tissue.py"):
            self.assertFalse((root / name).exists(), name)

    def test_all_default_paths_and_bare_instruments_use_one_file(self):
        self.assertEqual(HYC_CONFIG_PATH, MOTION_CONFIG_PATH)
        self.assertEqual(HYC_CONFIG_PATH, SCENE_CONFIG_PATH)
        self.assertEqual(list(HYC_CONFIG_PATH.parent.rglob("*.toml")), [HYC_CONFIG_PATH])
        motion = instruments.load_config()
        parsed = scene.load_config()
        self.assertEqual(Grasper().config, motion.grasper)
        self.assertEqual(Scissors().config, motion.scissors)
        self.assertEqual(parsed.grasper, motion.grasper)
        self.assertEqual(parsed.scissors, motion.scissors)
        self.assertEqual(parsed.hyc, motion.hyc)

    def test_one_override_reaches_motion_tissue_and_cuda(self):
        from HYC.HYCtissue.native_backend import load_parameters
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom.toml"
            path.write_text('[joints.pitch]\nmax_speed_deg_s=15\norigin_cm=[0.7,0,0]\n'
                            '[grasper.roll]\nmax_speed_deg_s=25\n'
                            '[hyc]\ntool_mass_kg=0.03\njaw_speed_cm_s=0.8\nscissors_jaw_mass_kg=0.009\n',
                            encoding="utf-8")
            motion = instruments.load_config(path)
            tissue = load_parameters(path)
            resolved = scene.resolve_settings(tissue)
            packet = cuda_input.build_scene_input(tissue, resolved, grid_spacing_cm=.1)
            bridge = MotionBridge(Grasper(motion.grasper), Scissors(motion.scissors))
            frame = bridge.step({"grasper": {"pitch_deg": 30}, "scissors": {"pitch_deg": 30}}, dt_s=.1)
        self.assertEqual(tissue.grasper, motion.grasper)
        self.assertEqual(tissue.scissors, motion.scissors)
        self.assertEqual(tissue.hyc, motion.hyc)
        self.assertEqual(motion.grasper.roll.max_speed_deg_s, 25)
        self.assertEqual(motion.scissors.roll.max_speed_deg_s, 90)
        for index, name in enumerate(("grasper", "scissors")):
            self.assertAlmostEqual(frame[name]["joints"]["pitch"]["angle_deg"], 1.5)
            self.assertEqual(packet.instruments[index].joints[1].max_speed_deg_s, 15)
            self.assertAlmostEqual(packet.instruments[index].joints[1].origin_cm[0], .7)
            self.assertAlmostEqual(packet.instruments[index].jaw_speed_cm_s, .8)
        self.assertAlmostEqual(packet.instruments[0].mass_kg, .03)
        self.assertAlmostEqual(packet.instruments[1].jaw_mass_kg, .009)

    def test_reloading_default_file_updates_all_loaders(self):
        from HYC.senario_control.parameters import paths
        content = HYC_CONFIG_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(content.replace("tool_mass_kg = 0.02", "tool_mass_kg = 0.035")
                            .replace("max_speed_deg_s = 60.0", "max_speed_deg_s = 17.0"), encoding="utf-8")
            with patch.object(paths, "HYC_CONFIG_PATH", path):
                motion = instruments.load_config()
                tissue = scene.load_config()
                hyc = settings.load_hyc_settings()
                packet = cuda_input.build_scene_input(tissue, scene.resolve_settings(tissue), grid_spacing_cm=.1)
                self.assertEqual(Grasper().config, motion.grasper)
        self.assertEqual(motion.grasper.pitch.max_speed_deg_s, 17)
        self.assertEqual(tissue.scissors.pitch.max_speed_deg_s, 17)
        self.assertAlmostEqual(hyc.tool_mass_kg, .035)
        self.assertAlmostEqual(packet.instruments[0].mass_kg, .035)

    def test_unknown_shared_joint_is_rejected_by_both_loaders(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom.toml"
            path.write_text('[joints.pithc]\nmax_speed_deg_s=15\n', encoding="utf-8")
            for loader in (instruments.load_config, scene.load_config):
                with self.subTest(loader=loader), self.assertRaisesRegex(ValueError, "Unknown shared joints"):
                    loader(path)


if __name__ == "__main__":
    unittest.main()
