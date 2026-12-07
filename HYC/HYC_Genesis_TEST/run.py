"""Run isolated Python, real CUDA/tissue and Genesis display checks with saved logs."""
import argparse
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

from HYC.senario_control.external_io import read_json, write_json
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.parameters.scene import load_config, resolve_settings
from HYC.senario_control.parameters.paths import resolve_config_path
from HYC.test_scenarios import scenario_path


@dataclass
class StageResult:
    name: str
    command: list[str]
    return_code: int
    duration_s: float
    log: str


@dataclass
class RunReport:
    mode: str
    scene: str
    started_at: str
    python: str
    config_path: str
    config_sha256: str
    dll_path: str
    dll_sha256: str | None
    status: str = "running"
    error: str | None = None
    stages: list[StageResult] = field(default_factory=list)


def run_stage(name, arguments, output, report):
    command = [sys.executable, "-B", *arguments]
    log = output / f"{name}.log"
    print(f"START {name} -> {log}", flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], stdout=stream,
                                stderr=subprocess.STDOUT)
    report.stages.append(StageResult(name, command, result.returncode, time.monotonic() - started, str(log)))
    write_json(output / "report.json", asdict(report))
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)
    print(f"PASS  {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full", "python", "window"), default="smoke")
    parser.add_argument("--scene", choices=("wall", "wall-traction", "kidney", "flap"), default="wall")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--steps", type=int, default=3, help="User frames in the short integration check")
    parser.add_argument("--demo", action="store_true", help="Play the scene sequence in window mode")
    parser.add_argument("--output", type=Path, help="Result directory; otherwise create a fresh timestamped directory")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.mode == "full" and (args.scene != "wall" or args.config is not None or args.input is not None):
        parser.error("Full contact acceptance uses the default wall sequence; use smoke/window for other inputs")
    if args.demo and args.mode != "window":
        parser.error("--demo applies to window mode")
    root = Path(__file__).resolve().parents[1]
    now = datetime.now(timezone(timedelta(hours=8)))
    output = (Path(__file__).parent / "results" / now.strftime("%Y%m%d-%H%M%S-%f")
              if args.output is None else args.output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    config_path = HYC_CONFIG_PATH.resolve() if args.config is None else resolve_config_path(args.config)
    dll_path = root / "HYCtissue/native/bin/LiverCudaSim.dll"
    report = RunReport(args.mode, args.scene, now.isoformat(), sys.executable, str(config_path), "",
                       str(dll_path), None)
    try:
        report.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
        if dll_path.is_file():
            report.dll_sha256 = hashlib.sha256(dll_path.read_bytes()).hexdigest()
        required = ("numpy", "scipy") if args.mode == "python" else ("numpy", "scipy", "cv2", "genesis")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise ModuleNotFoundError(f"Missing project dependencies: {', '.join(missing)}")
        if args.mode != "python" and report.dll_sha256 is None:
            raise FileNotFoundError(f"Build the integrated DLL from {root / 'HYCtissue/native'} first; see HYC/README.md")
        write_json(output / "report.json", asdict(report))
        if args.mode in ("python", "smoke", "full"):
            modules = ["HYC.senario_control.HYC_TEST." + name for name in
                       ("test_motion_bridge", "test_external_io", "test_parameters", "test_cuda_scene_input")]
            run_stage("python", ["-m", "unittest", *modules, "-v"], output, report)
        if args.mode in ("smoke", "full"):
            run_stage("cuda_coupling", ["-m", "unittest", "HYC.HYCtissue.test_coupling", "-v"], output, report)
            input_path = output / "smoke_input.json" if args.input is None else args.input.resolve()
            if args.input is None:
                sequence = read_json(scenario_path("smoke"))
                config = replace(load_config(config_path), scene=args.scene)
                sequence["dt_s"] = resolve_settings(config).dt
                sequence["stages"][0]["steps"] = args.steps
                write_json(input_path, sequence)
            coupled = output / "coupled"
            arguments = ["-m", "HYC.HYC_Genesis_TEST.run_chain", "--scene", args.scene, "--input", str(input_path),
                         "--steps", str(args.steps), "--output", str(coupled)]
            if args.config is not None:
                arguments.extend(("--config", str(config_path)))
            run_stage("genesis_chain", arguments, output, report)
            run_stage("feedback", ["-m", "HYC.HYC_Genesis_TEST.verify_result", "--output", str(coupled),
                                   "--config", str(config_path), "--scene", args.scene, "--steps", str(args.steps)],
                      output, report)
        if args.mode == "full":
            run_stage("contact_cutting", ["-m", "HYC.HYCtissue.validate_contact", "--output", str(output / "contact")],
                      output, report)
        if args.mode == "window":
            arguments = ["-m", "HYC.HYCtissue.run", "--scene", args.scene, "--output", str(output / "window")]
            if args.demo:
                arguments.append("--demo")
            if args.config is not None:
                arguments.extend(("--config", str(config_path)))
            if args.input is not None:
                arguments.extend(("--input", str(args.input.resolve())))
            run_stage("window", arguments, output, report)
        report.status = "passed"
    except (OSError, ValueError, subprocess.CalledProcessError, ModuleNotFoundError) as error:
        report.status = "failed"
        report.error = str(error)
        print(f"FAIL: {error}", file=sys.stderr, flush=True)
    write_json(output / "report.json", asdict(report))
    print(f"{report.status.upper()} | mode={args.mode} | report={output / 'report.json'}", flush=True)
    return 0 if report.status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
