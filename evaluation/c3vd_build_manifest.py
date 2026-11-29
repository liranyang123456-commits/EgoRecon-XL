#!/usr/bin/env python3
"""Build the real C3VD phantom pose benchmark in the frozen manifest schema.

Input  (--pack): real_c3vd_benchmark/ with c3vd_manifest.json and <sequence>/rgb/*.png
                 (six sequences x 25 frames at 320x256; camera-to-world ground truth in mm).
Output (--out):  frames/<sequence>/<ii>.npz with image_k (BGR uint8), T_k (C2W 4x4), intrinsic
                 c3vd_pose_manifest.json in the schema read by evaluate_pose_manifest.load_sequence

Every NPZ is re-read through the audited loader as a self-check, and the zero-motion error of
each sequence is printed next to the pack's own mean ground-truth rotation.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--pack', type=Path, required=True)
ap.add_argument('--validation-code', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.validation_code))
from evaluate_pose_manifest import load_sequence, score_pose, so3, validate_manifest  # noqa: E402

pack = json.loads((a.pack / 'c3vd_manifest.json').read_text())
K = np.asarray(pack['intrinsics_320x256'], dtype=np.float64)
a.out.mkdir(parents=True, exist_ok=False)

# The pack stores poses with six significant digits, so its rotation blocks are orthonormal only
# to about 1e-4 and fail the audited loader's 1e-5 check. Project each block onto the nearest
# rotation with the scorer's own so3(); the size of that change is recorded per sequence.
projection_change = {}

RELATION = {
    'C3VD_c1': 'c1 source colon: the four simulation-training meshes of EgoRecon-XL derive from it; '
               'this clip is its real optical recording, not a render',
    'C3VD_c2': 'c2 source colon: held out from EgoRecon-XL training in simulation; real optical recording',
    'C3VD_mold': 'silicone cecum phantom; anatomy never used in EgoRecon-XL simulation training or testing',
}
sequences = {}
for name, info in sorted(pack['sequences'].items()):
    files = sorted((a.pack / name / 'rgb').glob('*.png'))
    gt = np.asarray(info['gt_c2w'], dtype=np.float64)
    n = len(files)
    if gt.shape != (n, 4, 4) or n < 2:
        raise ValueError(f'{name}: {n} frames but ground truth has shape {gt.shape}')
    raw_rotation = gt[:, :3, :3].copy()
    gt[:, :3, :3] = so3(raw_rotation)
    projection_change[name] = float(np.abs(gt[:, :3, :3] - raw_rotation).max())
    frames = info.get('frames')
    if not (isinstance(frames, list) and len(frames) == n and all(isinstance(x, int) for x in frames)):
        frames = [i * int(info.get('stride', 1)) for i in range(n)]
    if any(b <= a_ for a_, b in zip(frames, frames[1:])):
        raise ValueError(f'{name}: source frame ids are not increasing')
    anatomy = 'C3VD_c1' if name.startswith('c1_') else 'C3VD_c2' if name.startswith('c2_') else 'C3VD_mold'
    frame_dir = a.out / 'frames' / name
    frame_dir.mkdir(parents=True)
    source_files, rgb_sha = [], []
    for i, (png, pose) in enumerate(zip(files, gt)):
        rgb = np.asarray(Image.open(png).convert('RGB'), dtype=np.uint8)
        if rgb.shape != (256, 320, 3):
            raise ValueError(f'{name} frame {i}: unexpected shape {rgb.shape}')
        path = frame_dir / f'{i:04d}.npz'
        np.savez_compressed(path, image_k=rgb[..., ::-1], T_k=pose, intrinsic=K)
        source_files.append(str(path))
        rgb_sha.append(hashlib.sha256(rgb.tobytes()).hexdigest())
    sequences[name] = {
        'scene_id': name, 'mesh_id': anatomy, 'anatomy_id': anatomy, 'source_anatomy_id': anatomy,
        'anatomy_scope_note': 'real colonoscope recording of a static physical phantom; not a simulation render',
        'xl_training_relation': RELATION[anatomy],
        'camera_program_id': name, 'tissue_program_id': 'static_phantom', 'condition': 'real_static_phantom',
        'version': 'real',
        'validation_scope': 'real C3VD phantom optics; 25 frames at constant stride; 24 adjacent pairs; no tissue motion',
        'source_files': source_files,
        'frame_source_fields': [{'image': 'image_k', 'pose': 'T_k'} for _ in files],
        'frame_ids': frames,
        'timestamps_seconds': [f / 30.0 for f in frames],
        'native_pair_count': n - 1, 'native_image_count': n,
        'rgb_sha256': rgb_sha,
        'gt_camera_trace_sha256': hashlib.sha256(np.ascontiguousarray(gt).tobytes()).hexdigest(),
        'gt_c2w': gt.tolist(),
        'gt_rotation_so3_projection_max_entry_change': projection_change[name],
        'intrinsic': K.tolist(),
        'pack_gt_mean_rot_deg': info.get('gt_mean_rot_deg'),
        'has_gt_depth': bool(info.get('has_depth', False)),
    }

manifest = {
    'protocol_id': 'c3vd_real_phantom_6x25_v1',
    'purpose': 'real optical phantom pose benchmark',
    'status': 'built',
    'declared_sequence_count': len(sequences),
    'valid_sequence_count': len(sequences),
    'failed_sequence_count': 0,
    'failures': {},
    'sequences': sequences,
    'intrinsics_source': 'pack intrinsics_320x256: one calibration for all six sequences (fx 182.34 px at 320x256)',
    'timestamp_basis': 'source frame index divided by 30; only their order is used by the scorer',
    'images': 'pack PNG frames at 320x256, stored RGB->BGR in NPZ without resampling or undistortion',
    'gt_pose_precision': 'pack poses carry six significant digits; each rotation block is replaced by its '
                         'nearest SO(3) matrix (max entry change recorded per sequence, about 1e-4 rad); '
                         'translations are unchanged',
    'claim_limit': 'static phantom and real optics; six clips from one colonoscope; the three c1 clips share '
                   'the source colon of the simulation-training meshes',
}
records = validate_manifest(manifest)
for name, record in records.items():
    images, gt, actual_k, actual = load_sequence(record)
    identity, _ = score_pose(gt, np.tile(np.eye(4), (len(gt) - 1, 1, 1)))
    print(json.dumps({'sequence': name, 'frames': len(images), 'zero_motion_rpe_r': round(identity['rpe_r'], 6),
                      'pack_gt_mean_rot_deg': round(float(record['pack_gt_mean_rot_deg']), 6),
                      'gt_path_mm': round(identity['gt_path_mm'], 3), 'anatomy': record['mesh_id'],
                      'so3_projection_max_change': round(record['gt_rotation_so3_projection_max_entry_change'], 8)}),
          flush=True)
(a.out / 'c3vd_pose_manifest.json').write_text(json.dumps(manifest, indent=2))
print('MANIFEST_BUILT', len(records), flush=True)
