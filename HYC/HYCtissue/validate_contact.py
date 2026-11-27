"""Validate actual tissue resistance, cutting permission and post-cut reset on GPU."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import NativeTissue
from HYC.HYCtissue.coupling import CoupledSession
from HYC.HYCtissue.run import frame_record


def validate_contact(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for cutting in (False, True):
        with CoupledSession('wall') as session:
            baseline = session.frame.observation.nodes.copy()
            stages = session.scene.stages
            if not cutting:
                stages = tuple(replace(stage, command=replace(stage.command, scissors_cutting=False)) for stage in stages)
            max_left = max_right = max_fractures = max_grip = max_error = 0
            resisting = 0
            limit = 300 if not cutting else None
            mode = 'cutting-on' if cutting else 'cutting-off'
            previous_stage = None
            with (output/f'{mode}.jsonl').open('w', encoding='utf-8') as log:
                for frame in session.run_stages(stages, step_limit=limit, include_surface=False):
                    if frame.stage != previous_stage:
                        print(f'{mode}: [{frame.step:04d}] {frame.stage}', flush=True)
                        previous_stage = frame.stage
                    loads = frame.observation.scissors.loads
                    max_left = max(max_left, loads.left_n)
                    max_right = max(max_right, loads.right_n)
                    max_fractures = max(max_fractures, loads.fractures)
                    max_grip = max(max_grip, frame.observation.grip_points)
                    error = frame.controls[1].actual_gap_cm-frame.controls[1].commanded_gap_cm
                    if loads.left_n+loads.right_n > .02 and error > .001:
                        resisting += 1
                        max_error = max(max_error, error)
                    assert np.isfinite(frame.observation.nodes).all()
                    assert frame.native_substeps == session.initial_substeps+frame.step*session.settings.substeps
                    log.write(json.dumps(frame_record(frame))+'\n')
            assert max_left > .02 and max_right > .02, 'Both blades must receive actual tissue load'
            assert resisting > 0, 'Loaded tissue must oppose the commanded jaw closure'
            if not cutting:
                assert max_fractures == 0, 'Cutting permission off must prevent fracture'
            else:
                assert max_fractures > 0, 'Real cutting must update fracture state'
                assert max_grip > 0, 'The demonstrated grasp must capture actual tissue'
            surface = session.surface()
            assert len(surface.triangles) > 0 and np.isfinite(surface.vertices).all()
            movement = float(np.max(np.linalg.norm(frame.observation.nodes-baseline, axis=1)))
            results.append(dict(mode=mode, frames=frame.step, native_substeps=frame.native_substeps,
                                max_left_n=max_left, max_right_n=max_right, fractures=max_fractures,
                                max_grip_points=max_grip, loaded_resisting_frames=resisting,
                                max_loaded_gap_error_cm=max_error, max_node_displacement_cm=movement,
                                final_surface_triangles=len(surface.triangles)))
            reset = session.reset()
            assert reset.step == 0 and reset.observation.scissors.loads.fractures == 0
            assert reset.native_substeps == session.settings.substeps
            next_frame = session.step()
            assert next_frame.step == 1 and next_frame.native_substeps == 2*session.settings.substeps
        assert not NativeTissue.active_session
    (output/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    print('PASS: resistance, cutting permission, full sequence, post-cut reset and release')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results/contact-validation')
    args = parser.parse_args()
    validate_contact(args.output)


if __name__ == '__main__':
    main()
