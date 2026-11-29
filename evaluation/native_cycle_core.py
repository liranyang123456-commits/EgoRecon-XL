"""NumPy-only, strict-denominator metrics for native pair-window evaluation.

No score in this module estimates a model result. Reference units are inherited
from the verified native loader: 2D flow in resized-image pixels, 3D/depth in mm.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = 'egorecon-native-full-duration-v1'
METRIC_PROTOCOL = {
    'dense_mask': 'visible; physical 2D flow and depth additionally require depth_mm > 0',
    'units': {'flow_2d': 'resized-image pixels', 'flow_3d': 'mm', 'depth': 'mm', 'rotation': 'degrees'},
    'physical_camera': 'raw camera_flow / 8 for original implementation; / 1 for fixed',
    'physical_tissue': 'observed_flow - physical_camera_flow',
    'raw_flow': 'reported separately; never pooled/ranked against physical-unit flow',
    'native_pose': 'predicted T_k_to_next compared to NPZ T_relative = inv(T_next) @ T_k',
    'sequence_aggregation': 'pool sufficient statistics of uniquely owned pairs; no duplicate tail weighting',
    'group_aggregation': 'equal-sequence macro; finite-only diagnostic also given with explicit denominator',
    'invalid_policy': 'primary value is null for any invalid eligible prediction/GT or zero eligible denominator',
    'rotation_ratio': 'mean predicted amplitude / mean GT amplitude; undefined when GT <= 1e-7 degrees',
}

def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def plan_windows(count, length=8, mode='all_nonoverlap8_plus_tail'):
    if count < 1 or length < 1:
        raise ValueError('positive pair count and window length required')
    if count < length:
        starts = [0]
    elif mode == 'all_nonoverlap8_plus_tail':
        starts = list(range(0, count - length + 1, length))
        if starts[-1] != count - length:
            starts.append(count - length)
    elif mode == 'start_mid_end':
        starts = sorted({0, (count - length) // 2, count - length})
    else:
        raise ValueError(f'unknown sampling mode: {mode}')
    owned = set()
    rows = []
    for wi, start in enumerate(starts):
        indices = list(range(start, min(count, start + length)))
        unique = [i for i in indices if i not in owned]
        rows.append({'window_id': wi, 'start_pair': start, 'pair_indices': indices, 'owned_pair_indices': unique})
        owned.update(indices)
    return rows, {'available_pairs': count, 'unique_scored_pairs': len(owned),
                  'window_pair_evaluations': sum(len(x['pair_indices']) for x in rows),
                  'coverage_fraction': len(owned) / count, 'entire_available_sequence': len(owned) == count,
                  'ownership': 'first window in ascending-start order; frozen before inference',
                  'window_count': len(rows)}

def statistic(values, mask, gt_valid=None, pred_valid=None, reduction='mean'):
    values, mask = np.asarray(values, np.float64), np.asarray(mask)
    if values.shape != mask.shape or not np.isfinite(mask).all():
        raise ValueError('metric mask shape/nonfinite error')
    if not np.isin(mask, [0, 1]).all():
        raise ValueError('binary reference masks required')
    eligible = mask.astype(bool)
    gt_valid = np.ones_like(eligible) if gt_valid is None else np.asarray(gt_valid, bool)
    pred_valid = np.isfinite(values) if pred_valid is None else np.asarray(pred_valid, bool) & np.isfinite(values)
    if gt_valid.shape != values.shape or pred_valid.shape != values.shape:
        raise ValueError('validity shape mismatch')
    valid = eligible & gt_valid & pred_valid
    row = {'reduction': reduction, 'sum': float(values[valid].sum()),
           'expected': int(eligible.sum()), 'valid': int(valid.sum()),
           'invalid_gt': int((eligible & ~gt_valid).sum()),
           'invalid_pred': int((eligible & gt_valid & ~pred_valid).sum()),
           'masked_out': int((~eligible).sum())}
    return finish_stat(row)

def finish_stat(row):
    row = dict(row)
    val = row['sum'] / row['valid'] if row['valid'] else None
    if val is not None and row['reduction'] == 'rmse':
        val = float(np.sqrt(max(0, val)))
    row['finite_subset_value'] = val
    row['value'] = val if row['valid'] == row['expected'] and row['expected'] else None
    return row

def combine_stats(rows):
    if not rows:
        raise ValueError('cannot combine empty statistics')
    reductions = {r['reduction'] for r in rows}
    if len(reductions) != 1:
        raise ValueError('incompatible metric reductions')
    return finish_stat({'reduction': rows[0]['reduction'], **{
        k: sum(r[k] for r in rows) for k in ['sum', 'expected', 'valid', 'invalid_gt', 'invalid_pred', 'masked_out']}})

def project_so3(rotation):
    r = np.asarray(rotation, np.float64)
    u, _, vt = np.linalg.svd(r)
    d = np.broadcast_to(np.eye(3), r.shape).copy()
    d[..., -1, -1] = np.linalg.det(u @ vt)
    return u @ d @ vt

def rotation_degrees(r):
    r = np.asarray(r, np.float64)
    skew = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    return np.degrees(np.arctan2(np.linalg.norm(skew, axis=-1) / 2, np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))

def pose_pair_metrics(rotation, translation, truth):
    r, t, gt = np.asarray(rotation, np.float64), np.asarray(translation, np.float64), np.asarray(truth, np.float64)
    gv, pv = bool(np.isfinite(gt).all()), bool(np.isfinite(r).all() and np.isfinite(t).all())
    gr = project_so3(gt[:3, :3]) if gv else np.eye(3)
    pr = project_so3(r) if pv else np.eye(3)
    vals = {'rpe_rotation_degrees': rotation_degrees(gr.T @ pr),
            'pred_rotation_degrees': rotation_degrees(pr), 'gt_rotation_degrees': rotation_degrees(gr),
            'translation_error_mm': np.linalg.norm(t - gt[:3, 3]) if pv and gv else 0,
            'zero_rotation_rpe_degrees': rotation_degrees(gr),
            'zero_translation_error_mm': np.linalg.norm(gt[:3, 3]) if gv else 0}
    return {k: statistic(np.asarray([v]), np.ones(1), np.asarray([gv]),
                        np.asarray([True if k.startswith(('zero_', 'gt_')) else pv])) for k, v in vals.items()}

def dense_pair_metrics(pred, truth, camera_divisor):
    if camera_divisor not in (1, 8):
        raise ValueError('only verified camera divisors 1 or 8 supported')
    visible = np.asarray(truth['visible']).squeeze(axis=0)
    depth = np.asarray(truth['depth_mm'], np.float64).squeeze(axis=0)
    if not np.isfinite(depth[visible.astype(bool)]).all():
        raise ValueError('nonfinite visible GT depth')
    dv = visible * (depth > 0)
    result = {}
    def epe(name, prediction, target, mask):
        p, g = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
        if p.shape != g.shape or p.ndim != 3:
            raise ValueError(f'{name}: expected matching C,H,W tensors')
        result[name] = statistic(np.linalg.norm(p - g, axis=0), mask,
                                 np.isfinite(g).all(axis=0), np.isfinite(p).all(axis=0))
    for key, gtkey in [('observed_flow', 'observed_flow_gt'), ('camera_flow', 'camera_flow_gt'),
                       ('tissue_flow', 'tissue_flow_gt'), ('scene_flow', 'scene_flow_world')]:
        prefix = 'raw_' if key in ('camera_flow', 'tissue_flow') else ''
        epe(prefix + key + '_epe', pred[key], truth[gtkey], visible)
    physical = np.asarray(pred['camera_flow'], np.float64) / camera_divisor
    epe('physical_camera_flow_epe', physical, truth['camera_flow_gt'], dv)
    epe('physical_tissue_flow_epe', np.asarray(pred['observed_flow']) - physical, truth['tissue_flow_gt'], dv)
    epe('zero_scene_flow_epe', np.zeros_like(truth['scene_flow_world']), truth['scene_flow_world'], visible)
    epe('zero_observed_flow_epe', np.zeros_like(truth['observed_flow_gt']), truth['observed_flow_gt'], visible)
    epe('zero_physical_camera_flow_epe', np.zeros_like(truth['camera_flow_gt']), truth['camera_flow_gt'], dv)
    epe('zero_physical_tissue_flow_epe', np.zeros_like(truth['tissue_flow_gt']), truth['tissue_flow_gt'], dv)
    for name, value in [('scene_magnitude_mm', pred['scene_flow']), ('gt_scene_magnitude_mm', truth['scene_flow_world'])]:
        value = np.asarray(value, np.float64)
        result[name] = statistic(np.linalg.norm(value, axis=0), visible, np.isfinite(truth['scene_flow_world']).all(axis=0), np.isfinite(value).all(axis=0))
    pd = np.asarray(pred['depth'], np.float64).squeeze(axis=0)
    result['depth_rmse_mm'] = statistic((pd - depth) ** 2, dv, np.isfinite(depth), np.isfinite(pd), 'rmse')
    return result

def aggregate_pairs(pair_rows):
    if not pair_rows:
        return {'metrics': {}, 'rotation_amplitude_ratio': None}
    keys = set(pair_rows[0]['metrics'])
    if any(set(r['metrics']) != keys for r in pair_rows):
        raise ValueError('inconsistent metric keys')
    metrics = {k: combine_stats([r['metrics'][k] for r in pair_rows]) for k in sorted(keys)}
    gm = metrics.get('gt_rotation_degrees', {}).get('value')
    pm = metrics.get('pred_rotation_degrees', {}).get('value')
    ratio = pm / gm if gm is not None and pm is not None and gm > 1e-7 else None
    return {'metrics': metrics, 'rotation_amplitude_ratio': ratio}

def macro_metric(values):
    good = [v for v in values if v is not None and np.isfinite(v)]
    diagnostic = float(np.mean(good)) if good else None
    return {'value': diagnostic if len(good) == len(values) and values else None,
            'finite_subset_value': diagnostic, 'sequences_expected': len(values),
            'sequences_valid': len(good), 'sequences_invalid_or_undefined': len(values) - len(good)}

def aggregate_groups(sequence_rows, all_metric_names):
    groups = {'all': sequence_rows}
    for version in ('camera_only', 'tissue_only', 'both', 'static_static'):
        groups[version] = [r for r in sequence_rows if r['metadata']['version'] == version]
    groups['moving_camera'] = [r for r in sequence_rows if r['metadata']['version'] in ('camera_only', 'both')]
    groups['fixed_camera'] = [r for r in sequence_rows if r['metadata']['version'] in ('tissue_only', 'static_static')]
    for field in ('anatomy_id', 'camera_program_id'):
        identities = sorted({str(r['metadata'][field]) for r in sequence_rows if r['metadata'].get(field) is not None})
        for identity in identities:
            groups[field + ':' + identity] = [r for r in sequence_rows if str(r['metadata'].get(field)) == identity]
    output = {}
    for name, rows in groups.items():
        moving_rows = [r for r in rows if r['metadata']['version'] in ('camera_only', 'both')]
        output[name] = {'sequences_expected': len(rows), 'sequences_complete': sum(r['status'] == 'complete' for r in rows),
                        'unique_pairs_expected': sum(r['coverage']['unique_scored_pairs'] for r in rows),
                        'unique_pairs_scored': sum(r.get('unique_pairs_scored', 0) for r in rows),
                        'metrics': {k: macro_metric([r.get('metrics', {}).get(k, {}).get('value') for r in rows]) for k in all_metric_names},
                        'rotation_amplitude_ratio_moving_only': macro_metric([r.get('rotation_amplitude_ratio') for r in moving_rows]),
                        'independence_unit': 'sequence; correlated camera/anatomy programs retained in metadata, no independent-seed claim'}
    return output
