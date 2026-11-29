#!/usr/bin/env python3
"""Build the real SCARED pose benchmark in the frozen manifest schema, over every published keyframe.

Protocol, fixed before any model is run on it:
  * every keyframe of every SCARED dataset on the server that has at least 100 frames with a pose;
  * left image = top half (1280x1024) of the 1280x2048 frame, resized to 320x256 with PIL bilinear, which is
    the preprocessing of the six-keyframe pack evaluated so far; intrinsics KL of the keyframe scaled by 1/4;
    no undistortion (as in that pack);
  * up to four clips per keyframe, 25 frames each, stride 4 (24 adjacent pairs per clip; about 0.13 s at
    30 frames per second), clip starts uniformly spaced from frame 0 to the last possible start; the first
    clip of a keyframe is the clip that begins at frame 0;
  * ground truth from the per-frame camera-pose of frame_data.tar.gz (world-to-camera): camera-to-world is
    its inverse, the rotation is projected to SO(3), the translation is kept in millimetres;
  * each video is decoded once in frame order.

Output: frames/<clip>/<ii>.npz (image_k BGR uint8, T_k C2W, intrinsic) and scared_pose_manifest.json, in the
schema read by evaluate_pose_manifest.load_sequence. Every NPZ is re-read through the audited loader.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(4)

ap = argparse.ArgumentParser()
ap.add_argument('--root', type=Path, required=True, help='directory holding dataset_*/keyframe_*')
ap.add_argument('--validation-code', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--clips', type=int, default=4)
ap.add_argument('--frames', type=int, default=25)
ap.add_argument('--stride', type=int, default=4)
ap.add_argument('--min-frames', type=int, default=100)
ap.add_argument('--width', type=int, default=320)
ap.add_argument('--height', type=int, default=256)
a = ap.parse_args()
sys.path.insert(0, str(a.validation_code))
from evaluate_pose_manifest import load_sequence, score_pose, validate_manifest  # noqa: E402

if a.out.exists():
    raise SystemExit(f'{a.out} already exists; remove it to rebuild')
a.out.mkdir(parents=True)
SCALE_X, SCALE_Y = a.width / 1280.0, a.height / 1024.0


def say(message):
    print(message, flush=True)


def nearest_rotation(matrix):
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[2, 2] = -1.0
    return u @ sign @ vt


records, build_log, skipped = {}, {}, {}
keyframes = sorted(p for p in a.root.glob('dataset_*/keyframe_*') if p.is_dir())
span = (a.frames - 1) * a.stride
for keyframe in keyframes:
    started = time.time()
    dataset, name = keyframe.parent.name, keyframe.name
    data = keyframe / 'data'
    video, archive = data / 'rgb.mp4', data / 'frame_data.tar.gz'
    if not video.exists() or not archive.exists():
        skipped[f'{dataset}_{name}'] = 'video or frame data missing'
        continue
    with tarfile.open(archive, 'r:gz') as tf:
        members = sorted((m for m in tf.getmembers() if m.name.endswith('.json')), key=lambda m: m.name)
        poses = [json.loads(tf.extractfile(m).read()) for m in members]
    numbers = [int(re.search(r'(\d+)\.json$', m.name).group(1)) for m in members]
    if numbers != list(range(len(numbers))):
        skipped[f'{dataset}_{name}'] = f'frame files are not a contiguous sequence: {numbers[:5]}'
        continue
    if len(poses) < a.min_frames:
        skipped[f'{dataset}_{name}'] = f'{len(poses)} frames, fewer than {a.min_frames}'
        continue
    kl = np.asarray(poses[0]['camera-calibration']['KL'], dtype=np.float64)
    K = np.array([[kl[0, 0] * SCALE_X, 0.0, kl[0, 2] * SCALE_X],
                  [0.0, kl[1, 1] * SCALE_Y, kl[1, 2] * SCALE_Y], [0.0, 0.0, 1.0]])
    starts = sorted({int(round((len(poses) - 1 - span) * k / max(a.clips - 1, 1))) for k in range(a.clips)})
    clips = [(k, start, [start + i * a.stride for i in range(a.frames)]) for k, start in enumerate(starts)]
    wanted = {f for _, _, frames in clips for f in frames}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        skipped[f'{dataset}_{name}'] = 'video cannot be opened'
        continue
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if int(width) != 1280 or int(height) != 2048:
        capture.release()
        skipped[f'{dataset}_{name}'] = f'unexpected frame size {width}x{height}'
        continue
    pixels, index = {}, 0
    ok, frame = capture.read()
    while ok:
        if index in wanted:
            left = cv2.cvtColor(frame[:1024, :1280], cv2.COLOR_BGR2RGB)
            small = Image.fromarray(left).resize((a.width, a.height), Image.Resampling.BILINEAR)
            pixels[index] = np.ascontiguousarray(np.asarray(small)[:, :, ::-1])
        index += 1
        if index > max(wanted):
            break
        ok, frame = capture.read()
    decoded_to = index - 1
    capture.release()
    clips = [c for c in clips if all(f in pixels for f in c[2])]
    if not clips:
        skipped[f'{dataset}_{name}'] = f'no clip could be decoded (last frame {decoded_to})'
        continue
    for k, start, frames in clips:
        clip = f'{dataset}_{name}_c{k:02d}'
        clip_dir = a.out / 'frames' / clip
        clip_dir.mkdir(parents=True)
        c2w = np.tile(np.eye(4), (a.frames, 1, 1))
        for i, f in enumerate(frames):
            w2c = np.asarray(poses[f]['camera-pose'], dtype=np.float64)
            rotation = nearest_rotation(w2c[:3, :3])
            c2w[i, :3, :3] = rotation.T
            c2w[i, :3, 3] = -rotation.T @ w2c[:3, 3]
            np.savez_compressed(clip_dir / f'{i:04d}.npz', image_k=pixels[f], T_k=c2w[i], intrinsic=K)
        records[clip] = {
            'scene_id': f'{dataset}_{name}', 'clip_id': clip, 'mesh_id': dataset, 'anatomy_id': 'SCARED_ex_vivo_porcine',
            'source_anatomy_id': 'SCARED_ex_vivo_porcine',
            'anatomy_scope_note': 'real laparoscope recording of ex-vivo porcine abdomen; not a simulation render',
            'camera_program_id': clip, 'tissue_program_id': 'real_tissue_and_instrument_motion',
            'condition': 'real_exvivo_camera_and_tissue_motion', 'version': 'real',
            'official_split': 'not_applicable (published keyframes only)',
            'validation_scope': f'real SCARED keyframe; {a.frames} frames, stride {a.stride}; {a.frames - 1} adjacent pairs',
            'source_files': [str(clip_dir / f'{i:04d}.npz') for i in range(a.frames)],
            'frame_source_fields': [{'image': 'image_k', 'pose': 'T_k'} for _ in frames],
            'frame_ids': frames,
            'timestamps_seconds': [float(f) / fps for f in frames],
            'native_pair_count': a.frames - 1, 'native_image_count': a.frames,
            'rgb_sha256': [hashlib.sha256(np.ascontiguousarray(pixels[f][..., ::-1]).tobytes()).hexdigest() for f in frames],
            'gt_camera_trace_sha256': hashlib.sha256(np.ascontiguousarray(c2w).tobytes()).hexdigest(),
            'gt_c2w': c2w.tolist(), 'intrinsic': K.tolist(),
            'clip_grid_start_frame': start, 'clip_start_offset_frames': 0,
            'cadence_seconds': a.stride / fps, 'has_gt_depth': False,
        }
    build_log[f'{dataset}_{name}'] = {'pose_frames': len(poses), 'last_frame_decoded': decoded_to, 'fps': round(fps, 3),
                                      'clip_starts': [start for _, start, _ in clips],
                                      'clips': [f'{dataset}_{name}_c{k:02d}' for k, _, _ in clips],
                                      'seconds': round(time.time() - started, 1)}
    say(json.dumps({f'{dataset}_{name}': build_log[f'{dataset}_{name}']}))

manifest = {
    'protocol_id': 'scared_real_all_keyframes_up4x25_s4_v1',
    'purpose': 'real SCARED pose benchmark over every published keyframe',
    'status': 'built',
    'declared_sequence_count': len(records),
    'valid_sequence_count': len(records),
    'failed_sequence_count': 0,
    'failures': {},
    'sequences': records,
    'build_log': build_log,
    'skipped_keyframes': skipped,
    'protocol': {
        'eye': 'left = top half of the 1280x2048 frame',
        'undistortion': 'none (the distortion coefficients of the keyframe are not applied)',
        'resize': f'{a.width}x{a.height}, PIL bilinear; intrinsics scaled by {SCALE_X} and {SCALE_Y}',
        'clips_per_keyframe': a.clips, 'frames_per_clip': a.frames, 'stride': a.stride,
        'clip_placement': 'clip starts uniformly spaced from frame 0 to the last start that keeps the clip inside '
                          'the keyframe; the first clip begins at frame 0',
        'ground_truth': 'per-frame camera-pose (world-to-camera) inverted; rotation projected to SO(3); millimetres',
    },
    'claim_limit': 'ex-vivo porcine laparoscopy from the SCARED challenge; camera ground truth comes from the '
                   'recording system (kinematics and stereo), not from an external tracker; the published '
                   'keyframes are training data of the challenge, so pretrained models may have seen them',
}
for name, record in validate_manifest(manifest).items():
    images, gt, actual_k, actual = load_sequence(record)
    identity, _ = score_pose(gt, np.tile(np.eye(4), (len(gt) - 1, 1, 1)))
    build_log.setdefault('clips', {})[name] = {'zero_motion_rpe_r': round(identity['rpe_r'], 5),
                                               'gt_path_mm': round(identity['gt_path_mm'], 2)}
(a.out / 'scared_pose_manifest.json').write_text(json.dumps(manifest, indent=2))
say(f'MANIFEST_BUILT {len(records)} clips from {len(build_log)} keyframes; skipped {len(skipped)}: {skipped}')
