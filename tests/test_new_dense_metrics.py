"""Synthetic mathematical/unit fixtures, never experimental measurements."""
import unittest
import numpy as np
from new_dense_metrics import dense_pair_metrics
from native_cycle_core import combine_stats

def fixture():
    t = {'visible':np.ones((1,2,2)), 'depth_mm':np.full((1,2,2),10.),
         'observed_flow_gt':np.zeros((2,2,2)), 'camera_flow_gt':np.zeros((2,2,2)),
         'tissue_flow_gt':np.zeros((2,2,2)), 'scene_flow_world':np.full((3,2,2),2.)}
    p = {'observed_flow':np.zeros((2,2,2)), 'camera_flow':np.zeros((2,2,2)),
         'scene_flow':np.full((3,2,2),1.), 'depth':np.full((1,2,2),10.)}
    return p,t

class DenseTests(unittest.TestCase):
    def test_separate_basis_rotations_preserve_magnitude_not_vector_error(self):
        p,t=fixture();before=dense_pair_metrics(p,t,1)
        r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        p['scene_flow']=np.einsum('ij,jhw->ihw',r,p['scene_flow'])
        t['scene_flow_world']=np.einsum('ij,jhw->ihw',r.T,t['scene_flow_world'])
        after=dense_pair_metrics(p,t,1)
        self.assertEqual(before,after)
        self.assertFalse(any('scene_flow_epe' in k for k in after))

    def test_depth_uses_source_not_target_visibility(self):
        p,t=fixture();t['visible'][0,0,0]=0;p['depth'][0,0,0]=12
        s=dense_pair_metrics(p,t,1)
        self.assertEqual(s['depth_source_valid_rmse_mm']['value'],1)
        self.assertEqual(s['depth_source_valid_rmse_mm']['expected'],4)
        self.assertEqual(s['scene_magnitude_mae_mm']['expected'],3)

    def test_unit_correction_uses_observed_minus_camera(self):
        p,t=fixture();p['camera_flow'][:]=8;p['observed_flow'][:]=3
        t['camera_flow_gt'][:]=1;t['tissue_flow_gt'][:]=2;t['observed_flow_gt'][:]=3
        s=dense_pair_metrics(p,t,8)
        for key in ['observed_flow','physical_camera_flow','physical_tissue_flow']:
            self.assertEqual(s[key+'_epe_px']['value'],0)

    def test_invalid_prediction_remains_missing_not_zero(self):
        p,t=fixture();p['scene_flow'][0,0,0]=np.nan
        s=dense_pair_metrics(p,t,1)['scene_magnitude_mae_mm']
        self.assertIsNone(s['value']);self.assertEqual(s['invalid_pred'],1)
        self.assertEqual(s['valid'],3);self.assertEqual(s['expected'],4)

    def test_rmse_pools_squared_error_and_zero_same_mask(self):
        p,t=fixture();s1=dense_pair_metrics(p,t,1)
        p['depth'][:]=12;s2=dense_pair_metrics(p,t,1)
        pooled=combine_stats([s1['depth_source_valid_rmse_mm'],s2['depth_source_valid_rmse_mm']])
        self.assertAlmostEqual(pooled['value'],np.sqrt(2))
        self.assertEqual(s2['zero_scene_magnitude_mae_mm']['value'],s2['gt_scene_magnitude_mm']['value'])

if __name__ == '__main__':unittest.main()
