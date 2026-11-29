"""Gauge-invariant magnitude and physical-image metrics for corrected v3 GT.

No directional world-space scene EPE is computed: the RGB/K-only network has
no absolute camera-to-world input. Norm accuracy does not establish direction.
"""
import numpy as np
from native_cycle_core import statistic

DENSE_PROTOCOL = {
    'id': 'new-region-corrected-dense-magnitude-v1',
    'scene_directional_epe': 'withheld: learned scene vectors have no verified absolute-world gauge on the new initial camera orientations',
    'scene_primary': 'absolute difference of predicted and reference 3D displacement norms in mm, not vector endpoint error',
    'scene_gauge': 'No fitted or initial-GT-pose rotation is applied. Norm metrics are invariant to separate orthogonal changes of prediction/reference bases.',
    'rejected_auxiliary': 'R_nominal @ R_initial.T is algebraically a valid fixed basis transform but needs an unverified learned-basis assumption and initial GT extrinsics; not scored or selected after results.',
    'flow_mask': 'corrected target-z-buffer visible AND finite positive source camera-z',
    'depth_mask': 'finite positive source camera-z; independent of target visibility; source EXR float32 millimetres, no PNG saturation threshold',
    'camera_units': 'original/control physical camera = raw camera / 8; repaired physical camera = raw camera; tissue = observed - physical camera',
    'spatial_grid': 'native 320x256 equals frozen model grid, no score interpolation',
    'zero_baseline': 'zero displacement scored on identical flow/magnitude masks; zero depth provided only as numerical reference, not a reconstruction method',
    'aggregation': 'pixel sufficient statistics pooled within each sequence, then equal-sequence group means; partial cases retain missing values',
    'uncertainty': 'No pixel/window/sequence population confidence intervals; two regions from one source anatomy and one training realization.',
}

def dense_pair_metrics(pred, truth, camera_divisor):
    if camera_divisor not in (1, 8):
        raise ValueError('Only verified camera unit divisors 1 or 8 are permitted')
    depth = np.asarray(truth['depth_mm'], dtype=np.float64).squeeze(axis=0)
    visible = np.asarray(truth['visible']).squeeze(axis=0)
    if not np.isin(visible, [0, 1]).all() or not np.isfinite(depth).all():
        raise ValueError('Reference mask/depth invalid; do not silently omit nonfinite GT')
    source_valid = depth > 0
    mask = visible.astype(bool) & source_valid
    result = {}
    def epe(name, p, g):
        p, g = np.asarray(p, np.float64), np.asarray(g, np.float64)
        if p.shape != g.shape or p.shape != (2,) + depth.shape:
            raise ValueError('Expected matching 2,H,W image flows: ' + name)
        result[name] = statistic(np.linalg.norm(p-g, axis=0), mask,
                                np.isfinite(g).all(axis=0), np.isfinite(p).all(axis=0))
    camera = np.asarray(pred['camera_flow'], np.float64) / camera_divisor
    flows = {'observed_flow': np.asarray(pred['observed_flow'], np.float64),
             'physical_camera_flow': camera,
             'physical_tissue_flow': np.asarray(pred['observed_flow'], np.float64)-camera}
    targets = {'observed_flow': truth['observed_flow_gt'], 'physical_camera_flow': truth['camera_flow_gt'],
               'physical_tissue_flow': truth['tissue_flow_gt']}
    for key, value in flows.items():
        epe(key+'_epe_px', value, targets[key])
        epe('zero_'+key+'_epe_px', np.zeros_like(value), targets[key])
    p3, g3 = np.asarray(pred['scene_flow'], np.float64), np.asarray(truth['scene_flow_world'], np.float64)
    if p3.shape != g3.shape or p3.shape != (3,) + depth.shape:
        raise ValueError('Expected matching 3,H,W scene vectors')
    pn, gn = np.linalg.norm(p3, axis=0), np.linalg.norm(g3, axis=0)
    pv, gv = np.isfinite(p3).all(axis=0), np.isfinite(g3).all(axis=0)
    result['scene_magnitude_mae_mm'] = statistic(np.abs(pn-gn), mask, gv, pv)
    result['scene_magnitude_mm'] = statistic(pn, mask, gv, pv)
    result['gt_scene_magnitude_mm'] = statistic(gn, mask, gv, np.ones_like(gv))
    result['zero_scene_magnitude_mae_mm'] = statistic(gn, mask, gv, np.ones_like(gv))
    pd = np.asarray(pred['depth'], np.float64).squeeze(axis=0)
    if pd.shape != depth.shape:
        raise ValueError('Depth shape differs from native GT')
    result['depth_source_valid_rmse_mm'] = statistic((pd-depth)**2, source_valid, np.isfinite(depth), np.isfinite(pd), 'rmse')
    result['zero_depth_source_valid_rmse_mm'] = statistic(depth**2, source_valid, np.isfinite(depth), np.ones_like(source_valid), 'rmse')
    return result
