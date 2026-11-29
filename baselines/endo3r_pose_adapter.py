"""Fixed pose extraction from the official Endo3R demo (no reference inputs).

OpenCV solvePnPRansac returns world-to-camera. Do not apply the Y/Z flips
used by demo.get_transform_json, which are solely graphics export conventions.
"""
from __future__ import annotations

import hashlib
import numpy as np

SEED = 20261121
PNP_POLICY = {
    'source': 'wrld/Endo3R demo.py, online branch',
    'point_selection': 'all pixels; no confidence, GT, or intensity filtering',
    'iterationsCount': 100,
    'reprojectionError': 2.0,
    'flags': 'OpenCV default SOLVEPNP_ITERATIVE',
    'confidence': 'OpenCV default 0.99',
    'refinement': 'none beyond OpenCV solvePnPRansac',
}


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def window_seed(sequence_id, window_id):
    # The seed depends only on the frozen identity, never model errors or GT.
    key = f'{SEED}:{sequence_id}:{window_id}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little') & 0x7fffffff


def official_pnp(pointmap, intrinsic, seed=SEED):
    """Return one W2C pose, or raise; never silently discard invalid pixels."""
    import cv2
    pts = np.asarray(pointmap)
    k = np.asarray(intrinsic, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[-1] != 3 or pts.shape[0] * pts.shape[1] < 6:
        raise ValueError('Expected HxWx3 pointmap with at least six pixels')
    if not np.isfinite(pts).all():
        raise ValueError('Nonfinite pointmap; official all-pixel PnP cannot be evaluated')
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError('Invalid predicted intrinsics')
    height, width, _ = pts.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack((u, v), axis=-1).reshape(-1, 2).astype(np.float32)
    points = pts.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(int(seed))
    success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
        points, pixels, k, np.zeros(4, np.float32),
        iterationsCount=100, reprojectionError=2)
    if not success or rotation_vector is None or translation_vector is None:
        raise ValueError('Official PnPRansac failed')
    rotation, _ = cv2.Rodrigues(rotation_vector)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = translation_vector.reshape(3)
    if not np.isfinite(w2c).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError('Invalid PnP rotation/translation')
    if not np.isclose(np.linalg.det(rotation), 1., atol=1e-6):
        raise ValueError('Improper PnP rotation')
    return w2c, {'status': 'complete', 'point_count': len(points),
                 'inlier_count': 0 if inliers is None else len(inliers), 'seed': int(seed)}


def pointmaps_to_poses(pointmaps, intrinsic, seed):
    """Keep every failed frame and affected adjacent pair in the denominator."""
    count = len(pointmaps)
    if count < 2:
        raise ValueError('At least two chronological pointmaps required')
    w2c = np.full((count, 4, 4), np.nan)
    diagnostics = []
    for i, pts in enumerate(pointmaps):
        try:
            w2c[i], detail = official_pnp(pts, intrinsic, (seed + i) & 0x7fffffff)
        except Exception as error:
            detail = {'status': 'failed', 'error': f'{type(error).__name__}: {error}'}
        diagnostics.append(detail)
    relative = np.full((count - 1, 4, 4), np.nan)
    for i in range(count - 1):
        if np.isfinite(w2c[i:i + 2]).all():
            relative[i] = w2c[i + 1] @ np.linalg.inv(w2c[i])
    return w2c, relative, diagnostics


def assign_owned_pairs(destination, local_relative, window):
    """First-window ownership is frozen even if that first prediction failed."""
    if len(local_relative) != len(window['pair_indices']):
        raise ValueError('Pointmap pose count differs from the frozen frame window')
    for local, index in enumerate(window['pair_indices']):
        if index in window['owned_pair_indices']:
            destination[index] = local_relative[local]


def strict_pair_summary(gt_c2w, relative, angles, so3):
    """Diagnostic finite-subset means are explicitly separate from primary scores."""
    gt, pred = np.asarray(gt_c2w), np.asarray(relative)
    expected = len(gt) - 1
    if pred.shape != (expected, 4, 4):
        raise ValueError('Relative-pose count mismatch')
    valid = np.isfinite(pred).all(axis=(1, 2))
    truth = np.linalg.inv(gt[1:]) @ gt[:-1]
    reference_angles = angles(truth[:, :3, :3])
    indices = np.flatnonzero(valid)
    errors = np.full(expected, np.nan)
    amplitudes = np.full(expected, np.nan)
    if len(indices):
        pr = so3(pred[indices, :3, :3]); gr = so3(truth[indices, :3, :3])
        errors[indices] = angles(gr.transpose(0, 2, 1) @ pr)
        amplitudes[indices] = angles(pr)
    complete = bool(valid.all())
    def finite_list(x):
        return [float(v) if np.isfinite(v) else None for v in x]
    return {
        'frames': len(gt), 'pairs': expected, 'expected_pairs': expected,
        'successful_pairs': int(valid.sum()), 'failed_pairs': int((~valid).sum()),
        'rpe_r': float(errors.mean()) if complete else None,
        'rpe_r_valid_subset': float(errors[valid].mean()) if valid.any() else None,
        'pair_rotation_error': finite_list(errors),
        'pair_pred_rotation': finite_list(amplitudes),
        'pair_gt_rotation': reference_angles.tolist(),
        'gt_rotation_degrees': float(reference_angles.mean()),
        'identity_rpe_r': float(reference_angles.mean()),
        'pred_rotation_degrees': float(amplitudes.mean()) if complete else None,
        'rotation_ratio': float(amplitudes.mean() / reference_angles.mean())
            if complete and reference_angles.mean() > 1e-7 else None,
        'translation_error_mm': None, 'path_ratio': None, 'ate_sim3_mm': None,
        'predicted_path_mm': None, 'translation_units': 'arbitrary; metrics withheld',
        'ate_undefined_reason': 'independent_unscaled_external_windows',
    }


def nullable_matrices(matrices):
    return [x.tolist() if np.isfinite(x).all() else None for x in matrices]
