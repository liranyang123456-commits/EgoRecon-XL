import json
from pathlib import Path
import sys
import hashlib
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MANIFESTS = REPO_ROOT / 'manifests'
from native_cycle_core import digest_json, plan_windows, statistic
from coordinate_dense_metrics import dense_metrics, dense_prediction_valid, source_vectors, aggregate_dense_pairs, dense_groups
from evaluate_corrected_unified import matrix_predictions, preflight_native
from evaluate_pose_manifest import load_sequence, score_pose


def example():
    truth = {'depth_mm': np.full((2, 3), 4.), 'visible': np.ones((2, 3)), 'T_k': np.eye(4),
             'scene_flow_world': np.ones((3, 2, 3))}
    for key in ['observed_flow_gt', 'camera_flow_gt', 'tissue_flow_gt']:
        truth[key] = np.zeros((2, 2, 3))
    pred = {'scene_flow': truth['scene_flow_world'].copy(), 'depth': truth['depth_mm'][None].copy(),
            'observed_flow': np.zeros((2, 2, 3)), 'camera_flow': np.zeros((2, 2, 3))}
    return pred, truth


class CoordinateEvaluationTests(unittest.TestCase):
    def test_source_basis_invariant_including_reflection(self):
        p, g = example()
        r = Rotation.from_euler('xyz', [17, 33, -42], degrees=True).as_matrix() @ np.diag([-1., 1, 1])
        g['T_k'][:3, :3] = r
        original = source_vectors(g['scene_flow_world'], g['T_k'])
        q = Rotation.from_euler('xyz', [67, -11, 19], degrees=True).as_matrix() @ np.diag([1., -1, 1])
        changed_pose = g['T_k'].copy(); changed_pose[:3, :3] = q @ r
        changed_vectors = np.einsum('ij,jhw->ihw', q, g['scene_flow_world'])
        np.testing.assert_allclose(source_vectors(changed_vectors, changed_pose), original, atol=1e-12)
        p['scene_flow'] = original
        self.assertAlmostEqual(dense_metrics(p, g, 'source_camera')['scene_vector_epe_mm']['value'], 0.)
        p['scene_flow'] = g['scene_flow_world'].copy()
        self.assertAlmostEqual(dense_metrics(p, g, 'world')['scene_vector_epe_mm']['value'], 0.)

    def test_direction_and_vector_error_detect_reversed_equal_norm(self):
        p, g = example(); p['scene_flow'] *= -1
        result = dense_metrics(p, g, 'source_camera')
        self.assertEqual(result['scene_magnitude_mae_mm']['value'], 0.)
        self.assertAlmostEqual(result['scene_vector_epe_mm']['value'], 2*np.sqrt(3))
        self.assertAlmostEqual(result['scene_direction_error_degrees']['value'], 180.)

    def test_zero_prediction_keeps_direction_denominator(self):
        p, g = example(); p['scene_flow'] *= 0
        metrics = dense_metrics(p, g, 'source_camera')
        result = metrics['scene_direction_error_degrees']
        self.assertEqual(result['expected'], 6); self.assertEqual(result['invalid_pred'], 6)
        self.assertIsNone(result['value'])
        self.assertTrue(dense_prediction_valid(metrics))
        g['scene_flow_world'] *= 0
        empty = dense_metrics(p, g, 'source_camera')['scene_direction_error_degrees']
        self.assertEqual(empty['expected'], 0)

    def test_nonfinite_dense_output_has_own_failed_pair_denominator(self):
        p, g = example(); p['scene_flow'][0, 0, 0] = np.nan
        metrics = dense_metrics(p, g, 'source_camera')
        self.assertEqual(metrics['scene_vector_epe_mm']['invalid_pred'], 1)
        self.assertFalse(dense_prediction_valid(metrics))
        summary = aggregate_dense_pairs([{'pair_index': 0, 'metrics': metrics}], 1)
        self.assertEqual(summary['successful_pairs'], 0)
        self.assertEqual(summary['failed_or_missing_pairs'], 1)
        self.assertEqual(summary['pairs_with_metrics'], 1)
        self.assertIsNone(summary['metrics']['scene_vector_epe_mm']['value'])

    def test_depth_domain_includes_target_occluded_source(self):
        p, g = example(); g['visible'][0, 0] = 0
        p['depth'][0, 0, 0] = 7
        result = dense_metrics(p, g, 'source_camera')
        self.assertEqual(result['depth_source_valid_rmse_mm']['expected'], 6)
        self.assertAlmostEqual(result['depth_source_valid_rmse_mm']['value'], np.sqrt(9/6))
        self.assertEqual(result['scene_vector_epe_mm']['expected'], 5)

    def test_macro_equal_sequence_weights_and_failure_withholding(self):
        records = {sid: {'frame_ids': [0, 16], 'condition': 'both'} for sid in ['a', 'b']}
        rows = {}
        for sid, size, value in [('a', 100, 1.), ('b', 1, 9.)]:
            stat = statistic(np.full(size, value), np.ones(size))
            rows[sid] = {'status': 'complete', 'metrics': {'error': stat}, 'unique_pairs_scored': 1}
        self.assertEqual(dense_groups(rows, records)['all']['metrics']['error']['value'], 5.)
        rows['b']['status'] = 'failed'
        self.assertIsNone(dense_groups(rows, records)['all']['metrics']['error']['value'])
        self.assertEqual(dense_groups(rows, records)['all']['metrics']['error']['sequences_invalid_or_failed'], 1)

    def test_missing_pairs_do_not_get_primary_mean(self):
        stat = statistic(np.ones(3), np.ones(3))
        result = aggregate_dense_pairs([{'pair_index': 0, 'metrics': {'error': stat}}], 2)
        self.assertIsNone(result['metrics']['error']['value'])
        self.assertEqual(result['metrics']['error']['partial_coverage_value'], 1.)

    def test_improper_output_rotation_fails_instead_of_projection(self):
        r = np.repeat(np.eye(3)[None], 2, axis=0); r[1, 0, 0] = -1
        result = matrix_predictions(r, np.zeros((2, 3)))
        self.assertTrue(np.isfinite(result[0]).all())
        self.assertFalse(np.isfinite(result[1]).any())

    def test_actual_new40_pose_dense_manifest_window_contract(self):
        records = json.loads((MANIFESTS/'cross_region_40_pose_manifest.json').read_text())['sequences']
        native = json.loads((MANIFESTS/'cross_region_40_dense_manifest.json').read_text())
        plans = {sid: plan_windows(len(rec['frame_ids'])-1, 8) for sid, rec in records.items()}
        preflight_native(native, records, plans, digest_json)
        self.assertEqual(sum(len(r['frame_ids'])-1 for r in records.values()), 640)
        next(iter(native['sequences'].values()))['pairs'][0]['frame_ids'][1] += 1
        with self.assertRaisesRegex(ValueError, 'content hash'):
            preflight_native(native, records, plans, digest_json)

    def test_real40_camera_traces_through_loader_have_zero_perfect_pose_error(self):
        """Actual hash-bound camera traces, synthetic RGB solely for loader I/O."""
        records = json.loads((MANIFESTS/'cross_region_40_pose_manifest.json').read_text())['sequences']
        checked = json.loads((MANIFESTS/'cross_region_40_verified_manifest.json').read_text())['sequences']
        self.assertEqual(set(records), set(checked))
        translated = undefined = 0
        with tempfile.TemporaryDirectory() as tmp:
            for sid, record in records.items():
                verified = checked[sid]
                reflection = np.asarray(verified['world_reflection'], np.float64)
                proper_saved = np.asarray(verified['gt_c2w'], np.float64)
                raw = reflection @ proper_saved
                # Recover the exact archived raw camera bytes before constructing
                # the fixture; no invented or independently SO(3)-projected poses.
                self.assertEqual(hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
                                 record['gt_camera_trace_sha256'])
                self.assertTrue(np.all(np.linalg.det(raw[:, :3, :3]) < 0))
                rgb = np.zeros((2, 3, 3), np.uint8)
                image_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
                sequence_dir = Path(tmp)/hashlib.sha256(sid.encode()).hexdigest()[:16]
                sequence_dir.mkdir()
                paths = []
                for i in range(len(raw)-1):
                    path = sequence_dir/f'{i:03d}.npz'
                    np.savez(path, image_k=rgb, image_next=rgb, T_k=raw[i], T_next=raw[i+1],
                             intrinsic=np.asarray(record['intrinsic'], np.float64))
                    paths.append(str(path))
                fixture = {**record, 'source_files': paths+[paths[-1]],
                           'rgb_sha256': [image_hash]*len(raw)}
                _, actual_gt, _, loaded = load_sequence(fixture)
                np.testing.assert_allclose(actual_gt, proper_saved, atol=0, rtol=0)
                self.assertTrue(np.all(np.linalg.det(actual_gt[:, :3, :3]) > 0))
                perfect_relative = np.linalg.inv(raw[1:]) @ raw[:-1]
                score, _ = score_pose(actual_gt, perfect_relative)
                self.assertLess(score['rpe_r'], 1e-10)
                self.assertLess(score['translation_error_mm'], 1e-10)
                if score['gt_path_mm'] > 1e-7:
                    translated += 1
                    self.assertLess(score['ate_sim3_mm'], 1e-8)
                else:
                    undefined += 1
                    self.assertIsNone(score['ate_sim3_mm'])
                    self.assertEqual(score['ate_undefined_reason'], 'zero_reference_translation_path')
        self.assertEqual(translated, 24)
        self.assertEqual(undefined, 16)


if __name__ == '__main__':
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CoordinateEvaluationTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
