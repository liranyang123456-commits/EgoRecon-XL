#!/usr/bin/env python3
"""Pose (and optional depth) evaluation of a corrected-data EgoRecon-XL checkpoint on a frozen-schema manifest.

The inference block is copied from evaluation/evaluate_corrected_unified.py: ImageNet normalisation,
a per-pair intrinsic tensor, BF16 autocast through corrected_inference.predict_rgb, eight-pair windows
('all_nonoverlap8_plus_tail') with first-window pair ownership, and matrix_predictions validation.
Scoring uses evaluate_pose_manifest.score_pose / summarize, so RPE-r, the zero-motion baseline and the
rotation-magnitude ratio are computed exactly as on the simulation benchmarks.

Depth: the predicted depth of each owned source frame is compared with <pack>/<sequence>/depth_mm/*.npy
on finite pixels with 1 mm < ground truth < 100 mm (RMSE and absolute relative error).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def matrix_predictions(rotation, translation):
    r, t = np.asarray(rotation, np.float64), np.asarray(translation, np.float64)
    if r.ndim != 3 or r.shape[1:] != (3, 3) or t.shape != (len(r), 3):
        raise ValueError('Model pose shape mismatch')
    matrices = np.broadcast_to(np.eye(4), (len(r), 4, 4)).copy()
    matrices[:, :3, :3], matrices[:, :3, 3] = r, t
    valid = np.isfinite(matrices).all(axis=(1, 2))
    for i in np.flatnonzero(valid):
        if not np.allclose(r[i].T @ r[i], np.eye(3), atol=2e-3) or not np.isclose(np.linalg.det(r[i]), 1., atol=2e-3):
            valid[i] = False
    matrices[~valid] = np.nan
    return matrices


ap = argparse.ArgumentParser()
ap.add_argument('--manifest', type=Path, required=True)
ap.add_argument('--validation-code', type=Path, required=True)
ap.add_argument('--implementation-dir', type=Path, required=True)
ap.add_argument('--checkpoint', type=Path, required=True)
ap.add_argument('--expected-checkpoint-sha256')
ap.add_argument('--scene-frame', choices=['source_camera', 'world'], required=True)
ap.add_argument('--output', type=Path, required=True)
ap.add_argument('--pack', type=Path, help='benchmark pack with <sequence>/depth_mm for depth scoring')
ap.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
for field in ['manifest', 'validation_code', 'implementation_dir', 'checkpoint', 'output', 'pack']:
    if getattr(a, field) is not None:
        setattr(a, field, getattr(a, field).resolve())
if a.output.exists():
    raise SystemExit('Output already exists: choose a fresh directory')

sys.path.insert(0, str(a.validation_code))
from evaluate_pose_manifest import load_sequence, score_pose, sha256, summarize, validate_manifest, write_json  # noqa: E402
from native_cycle_core import plan_windows  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(a.implementation_dir))
from corrected_inference import load_corrected_checkpoint, predict_rgb  # noqa: E402
import corrected_inference  # noqa: E402
if Path(corrected_inference.__file__).resolve().parent != a.implementation_dir:
    raise RuntimeError('Incorrect model implementation import')

records = validate_manifest(json.loads(a.manifest.read_text(encoding='utf-8')))
digest = sha256(a.checkpoint)
if a.expected_checkpoint_sha256 and digest != a.expected_checkpoint_sha256:
    raise SystemExit('Checkpoint identity differs from the expected value')
model, checkpoint = load_corrected_checkpoint(a.checkpoint, a.device, a.scene_frame)
code_sha = {path.name: sha256(path) for path in a.implementation_dir.glob('*.py')}
for name, trained in checkpoint['run']['code_sha256'].items():
    if code_sha.get(name) != trained:
        raise ValueError('Inference code differs from checkpoint training source: ' + name)
run = checkpoint['run']
provenance = {'status': 'running', 'method': 'egorecon_xl_corrected', 'manifest': str(a.manifest),
              'manifest_sha256': sha256(a.manifest), 'checkpoint': str(a.checkpoint), 'checkpoint_sha256': digest,
              'scene_frame': a.scene_frame, 'coordinate_contract': checkpoint['coordinate_contract'],
              'optimizer_updates': checkpoint['optimizer_updates'], 'global_microstep': checkpoint['global_microstep'],
              'samples_seen': checkpoint['samples_seen'], 'training_run': run, 'code_sha256': code_sha,
              'context_frames': 9, 'window_policy': 'all_nonoverlap8_plus_tail; first-window ownership',
              'precision': a.precision, 'seed': 20261121, 'gt_used_for_model_input': False,
              'score_direction': 'T_k_to_next = inv(C2W_next) @ C2W_k; no GT-selected inversion',
              'evaluator_sha256': sha256(__file__), 'torch': torch.__version__}
del checkpoint, run
torch.set_num_threads(4)
torch.manual_seed(20261121)
np.random.seed(20261121)
a.output.mkdir(parents=True)
write_json(a.output / 'provenance.json', provenance)
plans = {sid: plan_windows(len(rec['frame_ids']) - 1, 8, 'all_nonoverlap8_plus_tail') for sid, rec in records.items()}
rows, verified, depth_rows = {}, {}, {}
start = time.time()
for sid, record in records.items():
    windows, coverage = plans[sid]
    begin = time.time()
    try:
        rgb, gt, calibration, actual = load_sequence(record)
        if rgb.shape[1:] != (256, 320, 3):
            raise ValueError('RGB must be native 320x256')
        verified[sid] = actual
        count = len(gt) - 1
        relative = np.full((count, 4, 4), np.nan)
        depth = [None] * len(rgb)
        for win in windows:
            ids = win['pair_indices']
            fi = ids + [ids[-1] + 1]
            block = rgb[fi].astype(np.float32) / 255
            block = (block - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
            images = torch.from_numpy(block.transpose(0, 3, 1, 2).copy())[None].to(a.device)
            intrinsic = torch.from_numpy(np.repeat(calibration[None], len(ids), axis=0).astype(np.float32))[None].to(a.device)
            with torch.inference_mode(), torch.autocast(device_type=torch.device(a.device).type,
                                                         dtype=torch.bfloat16, enabled=a.precision == 'bf16'):
                output = predict_rgb(model, images, intrinsic)
            pred = {key: output[key][0].float().cpu().numpy() for key in ('rotation', 'translation', 'depth')}
            del output, images, intrinsic
            rel = matrix_predictions(pred['rotation'], pred['translation'])
            if len(rel) != len(ids):
                raise ValueError('Model prediction count differs from frozen pair count')
            for local, index in enumerate(ids):
                if index in win['owned_pair_indices']:
                    relative[index] = rel[local]
                    depth[index] = np.squeeze(pred['depth'][local]).astype(np.float64)
        if not np.isfinite(relative).all():
            raise ValueError('Some pairs were not covered by an owned window')
        metrics, c2w = score_pose(gt, relative)
        identity, _ = score_pose(gt, np.tile(np.eye(4), (count, 1, 1)))
        metrics.update(status='complete', seconds=time.time() - begin, identity_rpe_r=identity['rpe_r'],
                       source_sequence=sid, window_plan=windows, coverage=coverage)
        safe = hashlib.sha256(sid.encode()).hexdigest()[:20]
        np.savez_compressed(a.output / f'{safe}_poses.npz', c2w=c2w, relative=relative)
        metrics['pose_file'] = f'{safe}_poses.npz'
        if a.pack and record.get('has_gt_depth'):
            files = sorted((a.pack / sid / 'depth_mm').glob('*.npy'))
            sq = rel_err = 0.0
            pixels = used = 0
            for idx, path in enumerate(files):
                if idx >= len(depth) or depth[idx] is None:
                    break
                gt_depth = np.load(path).astype(np.float64)
                pred_depth = depth[idx]
                if gt_depth.shape != pred_depth.shape:
                    raise ValueError(f'depth shape {gt_depth.shape} differs from prediction {pred_depth.shape}')
                valid = (gt_depth > 1.0) & (gt_depth < 100.0) & np.isfinite(pred_depth)
                if valid.any():
                    diff = pred_depth[valid] - gt_depth[valid]
                    sq += float(np.sum(diff ** 2))
                    rel_err += float(np.sum(np.abs(diff) / gt_depth[valid]))
                    pixels += int(valid.sum())
                    used += 1
            depth_rows[sid] = {'status': 'complete' if pixels else 'no_valid_pixels', 'frames_scored': used,
                               'valid_pixels': pixels,
                               'rmse_mm': float(np.sqrt(sq / pixels)) if pixels else None,
                               'abs_rel': rel_err / pixels if pixels else None}
        rows[sid] = metrics
    except Exception as error:
        rows[sid] = {'status': 'failed', 'error_type': type(error).__name__, 'error': str(error),
                     'seconds': time.time() - begin}
    write_json(a.output / 'per_sequence.json', rows)
    write_json(a.output / 'summary.json', summarize(rows, records))
    print(json.dumps({'sequence': sid, 'status': rows[sid]['status'], 'rpe_r': rows[sid].get('rpe_r')}), flush=True)

failures = sum(r['status'] != 'complete' for r in rows.values())
provenance.update(status='complete_with_failures' if failures else 'complete',
                  elapsed_seconds=time.time() - start, failures=failures)
write_json(a.output / 'provenance.json', provenance)
write_json(a.output / 'verified_manifest.json', {'sequences': verified})
write_json(a.output / 'depth.json', depth_rows)
if failures:
    raise SystemExit(2)
