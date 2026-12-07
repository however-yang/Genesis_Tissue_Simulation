"""Run the HYC CUDA/tissue session and show its actual Genesis render feedback."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from HYC.HYCtissue.coupling import CoupledSession
from HYC.HYCtissue.coupled_view import CoupledView
from HYC.senario_control.external_io import load_sequence


def frame_record(frame):
    return {
        'step': frame.step, 'time_s': frame.time_s, 'stage': frame.stage,
        'native_substeps': frame.native_substeps,
        'controls': [dict(name=state.name, angles_deg=state.angles_deg.tolist(),
                          targets_deg=state.targets_deg.tolist(), actual_gap_cm=state.actual_gap_cm,
                          commanded_gap_cm=state.commanded_gap_cm, drive_target_cm=state.drive_target_cm.tolist(),
                          actual_hinge_cm=state.actual_hinge_cm.tolist(), commanded=state.commanded.tolist(),
                          actual=state.actual.tolist()) for state in frame.controls],
        'grip_points': frame.observation.grip_points,
        'jaw_load_n': frame.observation.jaw_load_n,
        'scissors_loads': asdict(frame.observation.scissors.loads),
        'scissors_phase': frame.observation.scissors.phase,
        'surface_triangles': None if frame.surface is None else len(frame.surface.triangles),
    }


def input_sequence(session, path, steps):
    sequence = load_sequence(path, configs=session.input_context.configs)
    if not np.isclose(sequence['dt_s'], session.settings.dt, rtol=1e-6, atol=0):
        raise ValueError('JSON dt_s must match the tissue session dt; resample the sequence first')
    if not sequence['stages']:
        raise ValueError('Input sequence needs at least one stage')
    for stage in sequence['stages']:
        session.submit(stage['input'])
        for _ in range(stage['steps']):
            if steps is not None and session.step_count >= steps:
                return
            yield session.step(stage=stage['name'])


def draw_frame(view, frame, selected, *, demo=False, playback_state=None):
    view.update_frame(frame)
    image, _ = view.render()
    return annotate_frame(image, frame, selected, demo=demo, playback_state=playback_state)


def annotate_frame(image, frame, selected, *, demo=False, playback_state=None):
    lines = [f'HYC + tissue | {frame.stage} | step {frame.step} | {frame.time_s:.3f}s',
             f'1/2 select ({selected}) | SPACE pause | N step | R reset | ESC quit',
             'WASD base XY | [ ] base Z | J/L roll | I/K pitch | U/O yaw | Z/X jaws | C cut']
    if demo:
        lines = [lines[0], 'Sequence playback | SPACE pause/resume | ESC quit']
        if playback_state is not None:
            lines[1] = f'{playback_state} | SPACE play/pause | N single step | ESC quit'
    for state in frame.controls:
        angles = '/'.join(f'{value:.1f}' for value in state.angles_deg)
        lines.append(f'{state.name}: R/P/Y/O={angles} deg | gap={state.actual_gap_cm:.3f} cm')
    for row, text in enumerate(lines):
        cv2.putText(image, text, (12, 24+23*row), cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 235, 235), 1, cv2.LINE_AA)
    return image


def manual_input(session, key, selected):
    instrument = session.grasper if selected == 'grasper' else session.scissors
    translations = {'a': (-.05, 0, 0), 'd': (.05, 0, 0), 'w': (0, .05, 0), 's': (0, -.05, 0),
                    '[': (0, 0, -.05), ']': (0, 0, .05)}
    changes = {'j': ('roll_deg', 0, -5), 'l': ('roll_deg', 0, 5),
               'i': ('pitch_deg', 1, 5), 'k': ('pitch_deg', 1, -5),
               'u': ('yaw_deg', 2, -5), 'o': ('yaw_deg', 2, 5),
               'z': ('opening_deg', 3, -5), 'x': ('opening_deg', 3, 5)}
    if key in translations:
        pending = session.input_context.pending_snapshot[selected].get('base_position_cm', instrument.base[:3, 3])
        return {selected: {'base_position_cm': (np.array(pending)+translations[key]).tolist()}}
    if key in changes:
        name, index, delta = changes[key]
        joint = instrument.joints[index]
        pending = session.input_context.pending_snapshot[selected].get(name, joint.target_deg)
        value = float(np.clip(pending+delta, joint.config.lower_deg, joint.config.upper_deg))
        return {selected: {name: value}}
    if key == 'c':
        pending = session.input_context.pending_snapshot.get('is_cutting', session.scissors.is_cutting)
        return {'is_cutting': not pending}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=('wall', 'wall-traction', 'kidney', 'flap'),
                        help='Scene override; default wall unless --config selects another scene')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--demo', action='store_true', help='Replay the teacher scene as HYC CUDA targets')
    parser.add_argument('--input', type=Path, help='External JSON with a dt matching the tissue session')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--headless', action='store_true', help='Run without a live window')
    parser.add_argument('--snapshot', type=Path, help='Save the last Genesis rendering as a PNG')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results')
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps must be positive')
    if args.headless and not args.demo and args.input is None and args.steps is None:
        parser.error('Use --steps, --demo or --input for a bounded headless run')
    args.output.mkdir(parents=True, exist_ok=True)
    view = None
    frame = None
    try:
        scene = 'wall' if args.scene is None and args.config is None else args.scene
        with CoupledSession(scene, config=args.config) as session:
            frame = session.frame
            selected = 'grasper'
            with (args.output/'trajectory.jsonl').open('w', encoding='utf-8') as log:
                if args.demo or args.input is not None:
                    stream = (session.run_stages(step_limit=args.steps) if args.input is None
                              else input_sequence(session, args.input, args.steps))
                    if not args.headless:
                        view = CoupledView(session.settings, session.config, scene=session.scene)
                    previous_stage = None
                    for frame in stream:
                        if frame.stage != previous_stage:
                            print(f'[{frame.step:04d}] {frame.stage}; t={frame.time_s:.3f}s', flush=True)
                            previous_stage = frame.stage
                        log.write(json.dumps(frame_record(frame))+'\n')
                        if not args.headless:
                            image = draw_frame(view, frame, selected, demo=True)
                            cv2.imshow('HYC.HYCtissue', image)
                            key = cv2.waitKey(1)&255
                            if key == 27:
                                break
                            if key == ord(' '):
                                while (key := cv2.waitKey(30)&255) not in (ord(' '), 27):
                                    pass
                                if key == 27:
                                    break
                elif args.headless:
                    for _ in range(args.steps):
                        frame = session.step()
                        log.write(json.dumps(frame_record(frame))+'\n')
                else:
                    view = CoupledView(session.settings, session.config, scene=session.scene)
                    running = False
                    while True:
                        image = draw_frame(view, frame, selected)
                        cv2.imshow('HYC.HYCtissue', image)
                        raw = cv2.waitKey(20)&255
                        key = chr(raw) if raw < 128 else ''
                        if raw == 27:
                            break
                        if key in ('1', '2'):
                            selected = 'grasper' if key == '1' else 'scissors'
                        elif key == ' ':
                            running = not running
                        elif key == 'r':
                            frame = session.reset()
                            running = False
                        else:
                            payload = manual_input(session, key, selected)
                            if payload is not None:
                                session.submit(payload)
                        if running or key == 'n':
                            frame = session.step()
                            log.write(json.dumps(frame_record(frame))+'\n')
                            if args.steps is not None and frame.step >= args.steps:
                                break
                if args.snapshot is not None:
                    if view is None:
                        view = CoupledView(session.settings, session.config, scene=session.scene)
                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    image = draw_frame(view, frame, selected, demo=args.demo or args.input is not None)
                    if not cv2.imwrite(str(args.snapshot), image):
                        raise OSError(f'Could not save {args.snapshot}')
                summary = frame_record(frame)
                summary['initial_native_substeps'] = session.initial_substeps
                (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
                print(f'Completed {frame.step} HYC/tissue frames, native substeps={frame.native_substeps}')
    finally:
        if view is not None:
            view.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
