"""Strict source-camera vector, physical-flow, and source-depth statistics.

GT extrinsics are used only here, after RGB/K inference, to express targets
and (for the explicit world-coordinate control) predictions in a common basis.
"""
import numpy as np
from native_cycle_core import statistic, combine_stats

DIRECTION_EPS_MM = 1e-6
PROTOCOL = {
    'id': 'corrected-source-camera-dense-v1',
    'scene_target': 'R_C2W_source.T @ scene_flow_world, mm; preserve O(3) including shared reflection',
    'world_control': 'R_source.T applied to both world prediction and reference only during scoring; EPE equals world-vector EPE; no GT input to network',
    'flow_scene_mask': 'target visible AND finite positive source camera-z',
    'depth_mask': 'finite positive source camera-z, independent of target visibility',
    'flow_units': 'native 320x256 pixels; camera divisor=1; tissue=observed-camera',
    'direction': 'degrees on flow/scene mask AND GT magnitude>1e-6mm; zero/nonfinite prediction invalid, never removed from eligible denominator',
    'zero_direction': 'undefined for zero vectors; zero-vector baseline only for EPE and norm error',
    'aggregation': 'pool pixel sufficient statistics per sequence, then equal sequence weights; empty GT-direction domains explicitly excluded, failures never excluded',
    'zero_baseline': 'zero physical flow/displacement and identity pose on exactly the same domains; zero depth is only a numerical reference',
}


def source_vectors(vectors_chw, source_c2w):
    vectors = np.asarray(vectors_chw, np.float64)
    transform = np.asarray(source_c2w, np.float64)
    if vectors.ndim != 3 or vectors.shape[0] != 3 or transform.shape != (4, 4):
        raise ValueError('Expected CHW XYZ vectors and 4x4 C2W')
    r = transform[:3, :3]
    if not np.isfinite(transform).all() or not np.allclose(r.T @ r, np.eye(3), atol=2e-5):
        raise ValueError('Source C2W is not finite O(3)')
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid C2W homogeneous row')
    # O(3), not independently projected to SO(3). Translation is never added.
    return np.einsum('ji,jhw->ihw', r, vectors)


def dense_metrics(pred, truth, scene_frame):
    if scene_frame not in ('source_camera', 'world'):
        raise ValueError('Unverified scene frame')
    depth = np.asarray(truth['depth_mm'], np.float64).squeeze()
    visible = np.asarray(truth['visible']).squeeze()
    if depth.ndim != 2 or visible.shape != depth.shape or not np.isin(visible, [0, 1]).all():
        raise ValueError('Invalid reference depth or binary visibility')
    if not np.isfinite(depth).all():
        raise ValueError('Nonfinite reference depth in corrected cache')
    source_valid = np.isfinite(depth) & (depth > 0)
    mask = visible.astype(bool) & source_valid
    result = {}
    def flow(name, value, reference):
        value, reference = np.asarray(value, np.float64), np.asarray(reference, np.float64)
        if value.shape != (2,) + depth.shape or reference.shape != value.shape:
            raise ValueError('Expected native 2xHxW image flow: ' + name)
        gv, pv = np.isfinite(reference).all(0), np.isfinite(value).all(0)
        result[name + '_epe_px'] = statistic(np.linalg.norm(value-reference, axis=0), mask, gv, pv)
        result['zero_' + name + '_epe_px'] = statistic(np.linalg.norm(reference, axis=0), mask, gv, np.ones_like(gv))
    camera = np.asarray(pred['camera_flow'], np.float64)
    observed = np.asarray(pred['observed_flow'], np.float64)
    flow('observed_flow', observed, truth['observed_flow_gt'])
    flow('physical_camera_flow', camera, truth['camera_flow_gt'])
    flow('physical_tissue_flow', observed-camera, truth['tissue_flow_gt'])
    reference = source_vectors(truth['scene_flow_world'], truth['T_k'])
    value = np.asarray(pred['scene_flow'], np.float64)
    if value.shape != reference.shape or value.shape != (3,) + depth.shape:
        raise ValueError('Scene flow must be native 3xHxW')
    if scene_frame == 'world':
        value = source_vectors(value, truth['T_k'])
    gv, pv = np.isfinite(reference).all(0), np.isfinite(value).all(0)
    gn, pn = np.linalg.norm(reference, axis=0), np.linalg.norm(value, axis=0)
    result['scene_vector_epe_mm'] = statistic(np.linalg.norm(value-reference, axis=0), mask, gv, pv)
    result['zero_scene_vector_epe_mm'] = statistic(gn, mask, gv, np.ones_like(gv))
    result['scene_magnitude_mae_mm'] = statistic(np.abs(pn-gn), mask, gv, pv)
    result['zero_scene_magnitude_mae_mm'] = statistic(gn, mask, gv, np.ones_like(gv))
    result['scene_magnitude_mm'] = statistic(pn, mask, gv, pv)
    result['gt_scene_magnitude_mm'] = statistic(gn, mask, gv, np.ones_like(gv))
    # Nonfinite reference vectors remain eligible so statistic reports invalid GT.
    direction_mask = mask & ((gn > DIRECTION_EPS_MM) | ~gv)
    direction_valid = pv & (pn > DIRECTION_EPS_MM)
    denom = np.maximum(pn * gn, DIRECTION_EPS_MM ** 2)
    cosine = np.clip(np.sum(value * reference, axis=0) / denom, -1, 1)
    result['scene_direction_error_degrees'] = statistic(np.degrees(np.arccos(cosine)),
        direction_mask, gv, direction_valid)
    pd = np.asarray(pred['depth'], np.float64).squeeze()
    if pd.shape != depth.shape:
        raise ValueError('Prediction/reference depth shape mismatch')
    result['depth_source_valid_rmse_mm'] = statistic((pd-depth)**2, source_valid,
        np.isfinite(depth), np.isfinite(pd), 'rmse')
    result['zero_depth_source_valid_rmse_mm'] = statistic(depth**2, source_valid,
        np.isfinite(depth), np.ones_like(source_valid), 'rmse')
    return result


def aggregate_dense_pairs(pair_rows, expected_pairs):
    if not pair_rows:
        return {'metrics': {}, 'unique_pairs_scored': 0, 'pairs_with_metrics': 0,
                'expected_pairs': expected_pairs, 'successful_pairs': 0,
                'failed_or_missing_pairs': expected_pairs}
    keys = set(pair_rows[0]['metrics'])
    if any(set(row['metrics']) != keys for row in pair_rows):
        raise ValueError('Inconsistent dense metric keys')
    if len({row['pair_index'] for row in pair_rows}) != len(pair_rows):
        raise ValueError('Duplicate scored pair ownership')
    metrics = {k: combine_stats([row['metrics'][k] for row in pair_rows]) for k in sorted(keys)}
    successful = sum(row.get('dense_prediction_valid', dense_prediction_valid(row['metrics']))
                     for row in pair_rows)
    if len(pair_rows) != expected_pairs or successful != expected_pairs:
        for value in metrics.values():
            value['partial_coverage_value'] = value['value']; value['value'] = None
    return {'metrics': metrics, 'unique_pairs_scored': successful, 'pairs_with_metrics': len(pair_rows),
            'expected_pairs': expected_pairs, 'successful_pairs': successful,
            'failed_or_missing_pairs': expected_pairs-successful}


def dense_prediction_valid(metrics):
    """Finite base outputs; a finite zero vector can have undefined direction.

Direction still keeps its own invalid-prediction denominator. It must not turn
an otherwise finite displacement/depth/flow inference into a failed dense pair.
"""
    return all(stat['invalid_gt'] == 0 and stat['invalid_pred'] == 0
               for name, stat in metrics.items() if name != 'scene_direction_error_degrees')


def dense_groups(rows, records):
    groups = {'all': list(records)}
    for field in ('condition', 'mesh_id', 'anatomy_id', 'camera_program_id'):
        for value in sorted({str(r.get(field, 'unspecified')) for r in records.values()}):
            groups[field + ':' + value] = [sid for sid, r in records.items() if str(r.get(field, 'unspecified')) == value]
    metric_names = sorted({k for row in rows.values() for k in row.get('metrics', {})})
    result = {}
    for group, ids in groups.items():
        metrics = {}
        for key in metric_names:
            values, empty = [], 0
            for sid in ids:
                row = rows.get(sid, {}); stat = row.get('metrics', {}).get(key)
                if stat is not None and stat['expected'] == 0 and row.get('status') == 'complete':
                    empty += 1
                    continue
                values.append(stat.get('value') if stat is not None and row.get('status') == 'complete' else None)
            good = [v for v in values if v is not None and np.isfinite(v)]
            diagnostic = float(np.mean(good)) if good else None
            metrics[key] = {'value': diagnostic if good and len(good) == len(values) else None,
                'finite_subset_value': diagnostic, 'sequences_expected': len(ids),
                'sequences_empty_gt_domain': empty, 'sequences_eligible_or_failed': len(values),
                'sequences_valid': len(good), 'sequences_invalid_or_failed': len(values)-len(good)}
        result[group] = {'sequences_expected': len(ids),
            'sequences_complete': sum(rows.get(sid, {}).get('status') == 'complete' for sid in ids),
            'expected_pairs': sum(len(records[sid]['frame_ids'])-1 for sid in ids),
            'scored_pairs': sum(rows.get(sid, {}).get('unique_pairs_scored', 0) for sid in ids), 'metrics': metrics}
    return result
