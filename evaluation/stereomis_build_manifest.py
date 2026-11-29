#!/usr/bin/env python3
"""Build the real StereoMIS pose benchmark in the frozen manifest schema.

Protocol, fixed before any model is run on it:
  * eleven sequences (P1, P2_0 .. P2_8, P3); left eye = top half of the 1280x2048 stereo frame;
  * undistorted with the sequence's own [StereoLeft] calibration, then resized to 320x256
    (INTER_AREA); intrinsics scaled by 1/4;
  * eight clips per sequence of 25 frames, clip starts uniformly spaced over the frame ranges
    published with the sequence (its test ranges if it has them, otherwise its train ranges);
    consecutive frames of a clip about 0.533 s apart (the cadence of the simulation native
    protocol): stride = round(fps x 16/30) source frames; 24 adjacent pairs per clip; nine-frame
    windows are applied later by the evaluators, as on every other benchmark;
  * ground truth from groundtruth.txt (frame index, translation in metres, quaternion x y z w),
    a camera-to-world pose per frame index; every frame of a kept clip has ground truth;
  * translation stored in millimetres.

Robustness: some videos claim more frames than can be decoded and at least one has damaged
frames. Each video is decoded once in frame order; a clip that lost frames is moved earlier inside
its range (up to two further decode passes) and is dropped only if that fails.

Output: frames/<clip>/<ii>.npz (image_k BGR uint8, T_k C2W, intrinsic) and
stereomis_pose_manifest.json, in the schema read by evaluate_pose_manifest.load_sequence.
Every NPZ is re-read through the audited loader as a self-check.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(4)

ap = argparse.ArgumentParser()
ap.add_argument('--root', type=Path, required=True, help='directory holding the StereoMIS sequences')
ap.add_argument('--validation-code', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--clips', type=int, default=8)
ap.add_argument('--frames', type=int, default=25)
ap.add_argument('--cadence', type=float, default=16 / 30, help='seconds between consecutive clip frames')
ap.add_argument('--tag', default='', help='suffix of the protocol id for a variant of the reference protocol')
ap.add_argument('--eye-height', type=int, default=1024)
ap.add_argument('--width', type=int, default=320)
ap.add_argument('--height', type=int, default=256)
a = ap.parse_args()
sys.path.insert(0, str(a.validation_code))
from evaluate_pose_manifest import load_sequence, score_pose, validate_manifest  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

a.out.mkdir(parents=True, exist_ok=False)
SCALE = a.width / 1280


def say(message):
    print(message, flush=True)


def calibration(path):
    section, values = None, {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith('['):
            section = line.strip('[]')
        elif '=' in line and section == 'StereoLeft':
            key, value = line.split('=', 1)
            values[key.strip()] = float(value)
    K = np.array([[values['fc_x'], 0, values['cc_x']], [0, values['fc_y'], values['cc_y']], [0, 0, 1]])
    dist = np.array([values.get(f'kc_{i}', 0.0) for i in range(5)])
    return K, dist


def ranges_of(folder):
    """Official frame ranges of a sequence: the test ranges if published, otherwise the train ranges."""
    for name, label in (('test_split.csv', 'test'), ('train_split.csv', 'train')):
        path = folder / name
        if path.exists():
            rows = [row for row in csv.reader(path.read_text().splitlines()) if row and row[0].strip().isdigit()]
            if rows:
                return label, [(int(row[0]), int(row[1])) for row in rows]
    return 'unknown', []


sequences = sorted(p.name for p in a.root.iterdir() if p.is_dir())
sequences = [s for s in sequences if s in ('P1', 'P3') or s.startswith('P2_')]
records, build_log = {}, {}
for sequence in sequences:
    started = time.time()
    folder = a.root / sequence
    videos = sorted(folder.glob('*.mp4'))
    if len(videos) != 1:
        raise SystemExit(f'{sequence}: expected one video, found {videos}')
    gt = np.loadtxt(folder / 'groundtruth.txt')
    gt_index = {int(row[0]): row[1:] for row in gt}
    K_full, dist = calibration(folder / 'StereoCalibration.ini')
    K = K_full * SCALE
    capture = cv2.VideoCapture(str(videos[0]))
    if not capture.isOpened():
        raise SystemExit(f'{sequence}: cannot open {videos[0]}')
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps, claimed = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if int(width) != 1280 or int(height) != 2 * a.eye_height:
        raise SystemExit(f'{sequence}: unexpected frame size {width}x{height}')
    if not 1 < fps < 240:
        raise SystemExit(f'{sequence}: implausible frame rate {fps}; fix the cadence rule before building')
    stride = max(1, int(round(fps * a.cadence)))
    split, ranges = ranges_of(folder)
    span = (a.frames - 1) * stride
    # Every clip lies inside one published frame range of its sequence (clamped to the claimed frames).
    ranges = [(s, min(e, claimed - 1)) for s, e in ranges]
    intervals = [(s, e - span) for s, e in ranges if s <= claimed - 1 and e - span >= s]
    if not intervals:
        raise SystemExit(f'{sequence}: no published frame range can hold a {a.frames}-frame clip')
    capacity = sum(b - a0 + 1 for a0, b in intervals)
    starts = []
    for k in range(a.clips):
        offset = int(round((capacity - 1) * k / max(a.clips - 1, 1)))
        for a0, b in intervals:
            if offset <= b - a0:
                starts.append(a0 + offset)
                break
            offset -= b - a0 + 1

    def bounds(start):
        for s, e in ranges:
            if s <= start <= e:
                return s, e
        raise SystemExit(f'{sequence}: clip start {start} is outside every published range')

    def place(first):
        """Frames of a clip beginning at `first`, moved forward by whole strides (up to three times) if needed."""
        _, high = bounds(first)
        for shift in range(0, 4 * stride, stride):
            frames = [first + shift + i * stride for i in range(a.frames)]
            if frames[-1] <= high and all(f in gt_index for f in frames):
                return frames, shift
        return None, None

    clips = []                                  # (clip number, grid start, frame indices, start offset from the grid)
    for k, start in enumerate(starts):
        frames, shift = place(start)
        if frames is None:
            build_log[f'{sequence}_c{k:02d}'] = 'dropped: no 25-frame window with ground truth inside its range'
        else:
            clips.append((k, start, frames, shift))

    def grab(indices):
        """Decode the video once in frame order; return the wanted frames and, if the stream ended early, its last frame."""
        wanted = set(indices)
        cap = cv2.VideoCapture(str(videos[0]))
        got, index, ended, last = {}, 0, None, None
        ok, frame = cap.read()
        while ok:
            last = index
            if index in wanted:
                left = cv2.undistort(frame[:a.eye_height], K_full, dist, None, K_full)
                got[index] = np.ascontiguousarray(cv2.resize(left, (a.width, a.height), interpolation=cv2.INTER_AREA))
            index += 1
            if index > max(wanted):
                break
            ok, frame = cap.read()
        if not ok:
            ended = last
        cap.release()
        return got, ended

    pixels, decoded_to = {}, None
    for _ in range(3):
        need = [f for _, _, frames, _ in clips for f in frames if f not in pixels]
        if not need:
            break
        got, ended = grab(need)
        pixels.update(got)
        decoded_to = max(pixels)
        lost = sorted(f for f in need if f not in pixels)
        if not lost:
            break
        last_ok = ended if ended is not None else min(lost) - 1
        kept = []
        for k, start, frames, shift in clips:
            if not any(f in lost for f in frames):
                kept.append((k, start, frames, shift))
                continue
            low, _ = bounds(start)
            back = max(low, last_ok - span)
            back -= (back - low) % stride
            new_frames, new_shift = place(back) if back < start else (None, None)
            if new_frames and not any(f in lost for f in new_frames):
                moved = start + shift - (back + new_shift)
                kept.append((k, back, new_frames, back + new_shift - start))
                build_log[f'{sequence}_c{k:02d}'] = f'moved {moved} frames earlier: undecodable frames near {lost[0]}'
                say(f'{sequence}_c{k:02d} moved {moved} frames earlier (undecodable frames near {lost[0]})')
            else:
                build_log[f'{sequence}_c{k:02d}'] = f'dropped: frames not decodable {lost[:3]}'
                say(f'{sequence}_c{k:02d} dropped: frames not decodable {lost[:3]}')
        clips = kept
    for k, start, frames, shift in list(clips):
        if any(f not in pixels for f in frames):
            clips.remove((k, start, frames, shift))
            build_log[f'{sequence}_c{k:02d}'] = 'dropped: frames not decodable'
            say(f'{sequence}_c{k:02d} dropped: frames not decodable')
    if not clips:
        raise SystemExit(f'{sequence}: no clip could be decoded')

    program = 'StereoMIS_P1' if sequence == 'P1' else 'StereoMIS_P3' if sequence == 'P3' else 'StereoMIS_P2'
    for k, start, frames, shift in clips:
        name = f'{sequence}_c{k:02d}'
        clip_dir = a.out / 'frames' / name
        clip_dir.mkdir(parents=True)
        poses = np.tile(np.eye(4), (a.frames, 1, 1))
        for i, fidx in enumerate(frames):
            tx, ty, tz, qx, qy, qz, qw = gt_index[fidx]
            poses[i, :3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            poses[i, :3, 3] = np.array([tx, ty, tz], dtype=np.float64) * 1000.0
            np.savez_compressed(clip_dir / f'{i:04d}.npz', image_k=pixels[fidx], T_k=poses[i], intrinsic=K)
        records[name] = {
            'scene_id': sequence, 'clip_id': name, 'mesh_id': program, 'anatomy_id': 'StereoMIS_ex_vivo_porcine',
            'source_anatomy_id': 'StereoMIS_ex_vivo_porcine',
            'anatomy_scope_note': 'real stereo endoscope recording of excised porcine tissue; not a simulation render',
            'camera_program_id': name, 'tissue_program_id': 'real_tissue_and_instrument_motion',
            'condition': 'real_exvivo_camera_and_tissue_motion', 'version': 'real',
            'official_split': split, 'official_frame_ranges': [list(r) for r in ranges],
            'validation_scope': 'real StereoMIS clip; 25 frames about 0.53 s apart; 24 adjacent pairs',
            'source_files': [str(clip_dir / f'{i:04d}.npz') for i in range(a.frames)],
            'frame_source_fields': [{'image': 'image_k', 'pose': 'T_k'} for _ in frames],
            'frame_ids': frames,
            'timestamps_seconds': [float(f) / fps for f in frames],
            'native_pair_count': a.frames - 1, 'native_image_count': a.frames,
            'rgb_sha256': [hashlib.sha256(np.ascontiguousarray(pixels[f][..., ::-1]).tobytes()).hexdigest() for f in frames],
            'gt_camera_trace_sha256': hashlib.sha256(np.ascontiguousarray(poses).tobytes()).hexdigest(),
            'gt_c2w': poses.tolist(), 'intrinsic': K.tolist(),
            'clip_grid_start_frame': start, 'clip_start_offset_frames': shift, 'cadence_seconds': stride / fps,
            'has_gt_depth': False,
        }
    build_log[sequence] = {'claimed_video_frames': claimed, 'last_frame_decoded': decoded_to,
                           'fps': round(fps, 3), 'stride': stride, 'ground_truth_lines': len(gt),
                           'clips': len(clips), 'split': split, 'seconds': round(time.time() - started, 1)}
    say(json.dumps({sequence: build_log[sequence]}))

manifest = {
    'protocol_id': 'stereomis_real_11x8x25_v1' + (f'_{a.tag}' if a.tag else ''),
    'purpose': 'real StereoMIS pose benchmark',
    'status': 'built',
    'declared_sequence_count': len(records),
    'valid_sequence_count': len(records),
    'failed_sequence_count': 0,
    'failures': {},
    'sequences': records,
    'build_log': build_log,
    'protocol': {
        'eye': 'left = top half of the 1280x2048 stereo frame',
        'undistortion': 'sequence [StereoLeft] k1,k2,p1,p2,k3',
        'resize': f'{a.width}x{a.height}, INTER_AREA; intrinsics scaled by {SCALE}',
        'clips_per_sequence': a.clips, 'frames_per_clip': a.frames,
        'clip_placement': 'inside the frame ranges published with each sequence (its test ranges if it has '
                          'them, otherwise its train ranges); clip starts uniformly spaced over the allowed positions',
        'cadence': f'about {a.cadence:.3f} s: stride = round(fps x {a.cadence:.4f}) source frames',
        'ground_truth': 'groundtruth.txt frame index -> camera-to-world; metres converted to millimetres',
        'drop_rule': 'a clip start is moved forward by whole strides inside its range (up to three times) '
                     'if any of its frames lacks ground truth; a clip that loses undecodable frames is moved '
                     'earlier inside its range and dropped only if that fails',
    },
    'claim_limit': 'eleven recordings from one ex-vivo porcine experiment; camera ground truth comes from the '
                   'recording system, not from an external tracker; clips of P1 and P3 come from officially '
                   'published TRAIN frame ranges',
}
for name, record in validate_manifest(manifest).items():
    images, gt, actual_k, actual = load_sequence(record)
    identity, _ = score_pose(gt, np.tile(np.eye(4), (len(gt) - 1, 1, 1)))
    build_log[name] = {'zero_motion_rpe_r': round(identity['rpe_r'], 5), 'gt_path_mm': round(identity['gt_path_mm'], 2)}
(a.out / 'stereomis_pose_manifest.json').write_text(json.dumps(manifest, indent=2))
say('MANIFEST_BUILT ' + str(len(records)))
