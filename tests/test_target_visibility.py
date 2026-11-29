"""Regression tests for target-raster visibility; no GPU or renderer required."""
import ast
import argparse
import hashlib
import io
from contextlib import redirect_stdout
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from visibility_from_target_zbuffer import CACHE_VERSION, visibility_from_target_zbuffer as visible, audit_raster_pixel_centers
from render_material_contract import validate_render_contract, sha256_file

HERE = Path(__file__).resolve().parent
SIM_DIR = HERE.parent / 'egodeform_sim'


class TargetVisibilityTests(unittest.TestCase):
    def test_matching_target_depth(self):
        result = visible([[[0, 0], [1, 0]]], [[10, 20]], [[True, True]],
                         [[10, 20]], [[True, True]])
        np.testing.assert_array_equal(result, [[True, True]])

    def test_occluder_and_inconsistent_foreground_are_rejected(self):
        result = visible([[[0, 0], [1, 0], [2, 0]]], [[20, 5, 10]],
                         [[True] * 3], [[10, 10, 10]], [[True] * 3])
        np.testing.assert_array_equal(result, [[False, False, True]])

    def test_moving_material_target_raster_permutation(self):
        uv = np.array([[[2, 0], [0, 0], [1, 0]]], dtype=float)
        material_z = np.array([[10., 20., 30.]])
        target_z = np.array([[20., 30., 10.]])
        result = visible(uv, material_z, np.ones((1, 3), bool), target_z, np.ones((1, 3), bool))
        np.testing.assert_array_equal(result, [[True, True, True]])
        # Reproduce the cached defect: source-indexed following depth is not a
        # target z-buffer. Every point in this permutation was falsely rejected.
        legacy = np.abs(material_z - material_z[0, uv[0, :, 0].astype(int)]) < .5
        self.assertFalse(legacy.any())

    def test_target_validity_is_sampled_at_destination(self):
        uv = [[[2, 0], [0, 0], [1, 0]]]
        result = visible(uv, [[10, 20, 30]], [[True] * 3],
                         [[20, 30, 10]], [[True, False, True]])
        np.testing.assert_array_equal(result, [[True, True, False]])

    def test_invalid_source_is_rejected_after_valid_destination_lookup(self):
        result = visible([[[1, 0], [0, 0]]], [[10, 20]], [[False, True]],
                         [[20, 10]], [[True, True]])
        np.testing.assert_array_equal(result, [[False, True]])

    def test_out_of_bounds_nonfinite_and_rounded_outside_are_not_clipped(self):
        uv = np.array([[[-.01, 0], [2., 0], [1.6, 0], [0, -.01], [0, 1],
                        [np.nan, 0], [np.inf, 0], [1e300, 0], [1.49, 0]]])
        with np.errstate(all='raise'):
            result = visible(uv, np.full((1, 9), 10.), np.ones((1, 9), bool),
                             [[10, 10]], [[True, True]])
        np.testing.assert_array_equal(result, [[False] * 8 + [True]])

    def test_nonpositive_or_nonfinite_material_depth(self):
        result = visible(np.zeros((1, 5, 2)), [[0, -1, np.nan, np.inf, 10]],
                         np.ones((1, 5), bool), [[10]], [[True]])
        np.testing.assert_array_equal(result, [[False] * 4 + [True]])

    def test_nonpositive_or_nonfinite_target_depth(self):
        uv = np.stack([np.arange(5), np.zeros(5)], axis=-1)[None]
        with np.errstate(all='raise'):
            result = visible(uv, np.full((1, 5), 10.), np.ones((1, 5), bool),
                             [[0, -1, np.nan, np.inf, 10]], np.ones((1, 5), bool))
        np.testing.assert_array_equal(result, [[False] * 4 + [True]])

    def test_strict_original_absolute_and_relative_tolerances(self):
        uv = np.stack([np.arange(4), np.zeros(4)], axis=-1)[None]
        result = visible(uv, [[10, 10, 100, 100]], np.ones((1, 4), bool),
                         [[10.49, 10.5, 100.99, 101.0]], np.ones((1, 4), bool))
        np.testing.assert_array_equal(result, [[True, False, True, False]])

    def test_different_source_and_target_raster_shapes(self):
        uv = [[[1, 1], [0, 0], [0, 1], [1, 0]]]
        result = visible(uv, [[40, 10, 30, 20]], np.ones((1, 4), bool),
                         [[10, 20], [30, 40]], np.ones((2, 2), bool))
        np.testing.assert_array_equal(result, np.ones((1, 4), bool))

    def test_numpy_rounding_ties_are_explicit(self):
        result = visible([[[.5, 0], [1.5, 0], [2.5, 0]]], [[10] * 3],
                         [[True] * 3], [[10] * 3], [[False, False, True]])
        np.testing.assert_array_equal(result, [[False, True, True]])

    def test_inputs_not_modified(self):
        args = [np.array([[[0., 0.]]]), np.array([[10.]]), np.array([[True]]),
                np.array([[10.]]), np.array([[True]])]
        before = [x.copy() for x in args]
        visible(*args)
        for actual, expected in zip(args, before):
            np.testing.assert_array_equal(actual, expected)

    def test_bad_shapes_masks_and_tolerances_fail_loudly(self):
        good = ([[[0, 0]]], [[10]], [[True]], [[10]], [[True]])
        with self.assertRaises(ValueError): visible([[0]], *good[1:])
        with self.assertRaises(ValueError): visible(good[0], [10], *good[2:])
        with self.assertRaises(ValueError): visible(*good[:3], [10], [True])
        with self.assertRaises(TypeError): visible(good[0], good[1], [[1]], *good[3:])
        with self.assertRaises(ValueError): visible(*good, absolute_tolerance_mm=-1)
        with self.assertRaises(ValueError): visible(*good, relative_tolerance=np.nan)

    def test_blender_half_pixel_centres_are_detected(self):
        yy, xx = np.indices((3, 4))
        uv = np.stack([xx + .5, yy + .5], axis=-1)
        audit = audit_raster_pixel_centers(uv, np.ones((3, 4), bool))
        self.assertEqual(audit['offset_uv'], [.5, .5])
        result = visible(uv - audit['offset_uv'], np.ones((3, 4)), np.ones((3, 4), bool),
                         np.ones((3, 4)), np.ones((3, 4), bool))
        self.assertTrue(result.all())

    def test_pixel_grid_axis_flip_rejected(self):
        yy, xx = np.indices((8, 8))
        uv = np.stack([xx + .5, 7.5 - yy], axis=-1)
        with self.assertRaises(ValueError): audit_raster_pixel_centers(uv, np.ones((8, 8), bool))

    def test_pixel_grid_offset_mismatch_rejected(self):
        yy, xx = np.indices((3, 4))
        uv = np.stack([xx + 1.5, yy + .5], axis=-1)
        with self.assertRaises(ValueError): audit_raster_pixel_centers(uv, np.ones((3, 4), bool))


class PatchedExporterIntegrationTests(unittest.TestCase):
    """Execute the actual patched export function with controlled file adapters.

    Only EXR/OpenCV/YAML readers are fixtures. Geometry uses independently
    implemented pinhole projection and known C2W poses. This does NOT verify the
    unavailable derive_ground_truth.project implementation or renderer channels.
    """
    def load_export_function(self, positions, target_positions, valid_next):
        path = SIM_DIR / 'prepare_training_pairs_v2.py'
        tree = ast.parse(path.read_text(encoding='utf8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'export_sequence')
        def project(points, c2w, intrinsic):
            world = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], axis=-1)
            camera = world @ np.linalg.inv(c2w).T
            pixels = camera[..., :3] @ intrinsic.T
            with np.errstate(divide='ignore', invalid='ignore'):
                uv = pixels[..., :2] / pixels[..., 2:3]
            return uv, camera[..., 2], None
        def read_exr(path):
            if path.stem == '000000':
                return positions.copy(), positions.copy(), np.ones((1, 3), bool)
            self.assertEqual(path.stem, '000016')
            return target_positions.copy(), target_positions.copy(), valid_next.copy()
        def imread(path, *args):
            return (np.full((1, 3), 1000, np.uint16) if 'depth' in Path(path).parts
                    else np.zeros((1, 3, 3), np.uint8))
        namespace = dict(np=np, json=json, hashlib=hashlib, Path=Path,
                         __file__=str(path), CACHE_VERSION=CACHE_VERSION,
                         MATERIAL_HORIZON_FRAMES=16, SOURCE_SNAPSHOT_SHA256='fixture',
                         ANCHOR_MM=.2, project=project, read_exr=read_exr,
                         visibility_from_target_zbuffer=visible,
                         audit_raster_pixel_centers=audit_raster_pixel_centers,
                         validate_render_contract=validate_render_contract,
                         yaml=SimpleNamespace(safe_load=lambda _: {'labels': {'tissue': {'cause': 'static'}}}),
                         cv2=SimpleNamespace(imread=imread, IMREAD_UNCHANGED=-1))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace['export_sequence']

    def run_fixture(self, bad_source_depth=False):
        positions = np.array([[[-10., 0, 10], [0., 0, 20], [30., 0, 30]]])
        if bad_source_depth:
            positions[0, 1, 2] = 0
        target_positions = positions[:, ::-1].copy()
        export = self.load_export_function(positions, target_positions, np.array([[True, True, False]]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);sequence = root / 'sequence';sequence.mkdir()
            (sequence / 'config.yaml').write_text('fixture', encoding='utf8')
            job = {'frames': 17, 'fps': 30, 'scene_id': 'known_rotation', 'version': 'camera_only',
                   'flow_horizon_frames': 16, 'render_frame_ids': [0, 16]}
            (sequence / 'job.json').write_text(json.dumps(job), encoding='utf8')
            rows=[]
            for i in (0,16):
                row={'frame_id':i,'next_frame_id':16 if i==0 else None}
                for kind,folder,ext in [('exr','gt','exr'),('rgb','rgb','png')]:
                    rel=f'{folder}/{i:06d}.{ext}'
                    (sequence/folder).mkdir(exist_ok=True)
                    (sequence/rel).write_bytes(b'reader fixture only')
                    row[kind+'_path']=rel;row[kind+'_sha256']=sha256_file(sequence/rel)
                rows.append(row)
            contract={'schema':'egorecon-render-material-v1','status':'complete','fps':30,
                      'frame_ids':[0,16],'flow_horizon_frames':16,
                      'job_sha256':sha256_file(sequence/'job.json'),'renderer_sha256':'a'*64,'frames':rows}
            (sequence/'render_contract.json').write_text(json.dumps(contract),encoding='utf8')
            np.save(sequence / 'rest_vertices.npy', positions.reshape(-1, 3))
            np.save(sequence / 'intrinsic.npy', [[1, 0, 1], [0, 1, 0], [0, 0, 1]])
            poses = np.tile(np.eye(4), (17, 1, 1));poses[16, :3, :3] = np.diag([-1., -1., 1.])
            np.save(sequence / 'poses.npy', poses)
            np.save(sequence / 'vertices.npy', np.stack([positions.reshape(-1,3)]*2))
            np.save(sequence / 'vertex_frame_ids.npy', [0,16])
            np.save(sequence / 'faces.npy', [[0,1,2]])
            inputs=('vertices.npy','vertex_frame_ids.npy','rest_vertices.npy','faces.npy','poses.npy','intrinsic.npy')
            job['input_sha256']={name:sha256_file(sequence/name) for name in inputs}
            (sequence/'job.json').write_text(json.dumps(job),encoding='utf8')
            contract['job_sha256']=sha256_file(sequence/'job.json');contract['input_sha256']=job['input_sha256']
            (sequence/'render_contract.json').write_text(json.dumps(contract),encoding='utf8')
            metadata = export(sequence, root / 'output', 16)
            with np.load(root / 'output' / 'known_rotation' / 'camera_only' / '000000.npz') as data:
                np.testing.assert_array_equal(data['visible'], [[False, not bad_source_depth, True]])
                if not bad_source_depth:
                    np.testing.assert_allclose(data['observed_flow_gt'][0, :, 0], [2, 0, -2])
                    np.testing.assert_allclose(data['camera_flow_gt'], data['observed_flow_gt'])
                    np.testing.assert_allclose(data['scene_flow_world'], 0)
            self.assertEqual(metadata['cache_version'], CACHE_VERSION)
            self.assertEqual(metadata['stride_frames'], 16)
            with self.assertRaises(FileExistsError): export(sequence, root / 'output', 16)
            with self.assertRaises(ValueError): export(sequence, root / 'different', 8)
            old = root / 'old_cache';old.mkdir()
            (old / 'dataset_summary.json').write_text('[{"scene_id":"legacy"}]', encoding='utf8')
            with self.assertRaises(ValueError): export(sequence, old, 16)
            self.assertFalse((old / 'known_rotation').exists())
            contract['frames'][0]['next_frame_id']=1
            (sequence/'render_contract.json').write_text(json.dumps(contract),encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'horizon mismatch'):
                export(sequence, root/'wrong_horizon',16)
            self.assertFalse((root/'wrong_horizon').exists())
            contract['frames'][0]['next_frame_id']=16
            (sequence/'render_contract.json').write_text(json.dumps(contract),encoding='utf8')
            (sequence/'gt'/'000016.exr').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'changed exr'):
                export(sequence, root/'changed_exr',16)
            self.assertFalse((root/'changed_exr').exists())
            np.save(sequence/'poses.npy',poses+1)
            with self.assertRaisesRegex(ValueError, 'Render input changed'):
                export(sequence,root/'changed_pose',16)
            self.assertFalse((root/'changed_pose').exists())

    def test_real_pinhole_rotation_reindexes_target_depth_and_mask(self):
        self.run_fixture()

    def test_exporter_rejects_nonpositive_source_depth(self):
        self.run_fixture(bad_source_depth=True)

    def test_missing_declared_horizon_is_rejected_before_reading(self):
        with self.assertRaisesRegex(ValueError, 'explicitly equal'):
            validate_render_contract(Path('does-not-exist'), {'frames':17, 'fps':30},16)

    def test_actual_remote_projection_implementation(self):
        source=SIM_DIR/'derive_ground_truth.py'
        tree=ast.parse(source.read_text(encoding='utf8'))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('project','camera_coordinates')]
        self.assertEqual(len(nodes),2)
        namespace={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
        c2w=np.eye(4);c2w[:3,3]=[3,4,5];K=np.array([[10,0,2],[0,10,3],[0,0,1]])
        pixels,depth,valid=namespace['project'](np.array([[4,6,15],[3,4,4]]),c2w,K)
        np.testing.assert_allclose(pixels[0],[3,5]);np.testing.assert_allclose(depth,[10,-1])
        np.testing.assert_array_equal(valid,[True,False])

    def test_cli_reports_nonzero_exit_when_export_fails(self):
        path = SIM_DIR / 'prepare_training_pairs_v2.py'
        tree = ast.parse(path.read_text(encoding='utf8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        def failed_export(*args):
            raise ValueError('fixture renderer contract mismatch')
        namespace = dict(argparse=argparse, json=json, Path=Path,
                         CACHE_VERSION=CACHE_VERSION, MATERIAL_HORIZON_FRAMES=16,
                         export_sequence=failed_export)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);sequence = root / 'sequence';sequence.mkdir()
            (sequence / 'job.json').write_text('{}', encoding='utf8')
            output = root / 'output'
            captured=io.StringIO()
            with redirect_stdout(captured), patch('sys.argv', ['exporter', str(sequence), '--output', str(output)]):
                with self.assertRaises(SystemExit) as caught:
                    namespace['main']()
            self.assertEqual(caught.exception.code, 1)
            self.assertIn('exported=0 failed=1',captured.getvalue())
            self.assertEqual(len(json.loads((output / 'failures.json').read_text())), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
