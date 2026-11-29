import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coordinate_geometry import (CACHE_VERSION, project_points, relative_pose, require_training_scope, require_training_qa,
                                 sha256_file, source_camera_displacement, validate_c2w, validate_pair)

# The literal base-camera orientation from the frozen renderer's
# scripts/prepare_simulation.py:base_camera_pose; determinant is -1.
ACTUAL_R0 = np.array([[0., 0., 1.], [-1., 0., 0.], [0., 1., 0.]])


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def pose(rotation=ACTUAL_R0, translation=(-65., 0., 0.)):
    value = np.eye(4)
    value[:3, :3], value[:3, 3] = rotation, translation
    return value


class CoordinateTests(unittest.TestCase):
    def test_qa_report_must_pass_full_dataset_and_remain_hash_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "qa.json"
            report_data = {"schema": "egorecon-corrected-training-data-audit-v1", "passed": True,
                           "role": "training", "full_dataset_audit": True, "full_expected_sequence_count": 1,
                           "requested_sequence_count": 1, "sequence_count": 1, "passed_sequences": 1,
                           "pairs_verified": 2, "frames_verified": 3}
            report.write_text(json.dumps(report_data), encoding="utf-8")
            manifest = {"sequences": {"fixture": {"pairs": [{}, {}]}}, "qa": {"schema": "egorecon-corrected-training-data-audit-v1", "status": "passed",
                               "full_dataset_audit": True, "raw_exr_policy": "retained",
                               "report_path": str(report.resolve()), "report_sha256": sha256_file(report)}}
            require_training_qa(manifest)
            broken = copy.deepcopy(manifest)
            broken["qa"]["full_dataset_audit"] = False
            with self.assertRaises(ValueError):
                require_training_qa(broken)
            report.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                require_training_qa(manifest)
            # A true current hash must not admit a report for only a subset.
            report_data["pairs_verified"] = 1
            report.write_text(json.dumps(report_data), encoding="utf-8")
            manifest["qa"]["report_sha256"] = sha256_file(report)
            with self.assertRaises(ValueError):
                require_training_qa(manifest)

    def test_actual_renderer_axes(self):
        self.assertAlmostEqual(np.linalg.det(ACTUAL_R0), -1.)
        # World +X is camera forward; world +Y camera left; world +Z down.
        actual = source_camera_displacement(np.eye(3), pose())
        np.testing.assert_array_equal(actual, [[0., 0., 1.], [-1., 0., 0.], [0., 1., 0.]])
        np.testing.assert_array_equal(source_camera_displacement(np.zeros((4, 3)), pose()), 0.)

    def test_gauge_invariance_includes_reflection_and_translation(self):
        rng = np.random.default_rng(219)
        vectors = rng.normal(size=(7, 9, 3))
        source = pose(ACTUAL_R0 @ rotation_y(.32), (2, 3, -6))
        reference = source_camera_displacement(vectors, source)
        for gauge in [rotation_y(-.79), np.diag([-1., 1., 1.]) @ rotation_y(.38)]:
            transform = pose(gauge, (19, -31, 8))
            moved_source = transform @ source
            moved_vectors = np.einsum("ij,...j->...i", gauge, vectors)
            np.testing.assert_allclose(source_camera_displacement(moved_vectors, moved_source), reference, atol=2e-6)

    def test_projection_closure_using_independent_world_points(self):
        source = pose(ACTUAL_R0 @ rotation_y(.14), (-65, 2, 3))
        target = pose(ACTUAL_R0 @ rotation_y(-.2), (-63, 3, 2))
        intrinsic = np.array([[220, 0, 160], [0, 217, 128], [0, 0, 1.]])
        world = np.array([[0, 8, -6], [5, -12, 7], [14, 6, 3.]])
        delta_world = np.array([[1, .3, -.2], [-2, 1, .4], [.1, -.8, 2.]])
        source_points = (np.linalg.inv(source) @ np.c_[world, np.ones(3)].T).T[:, :3]
        target_points = (np.linalg.inv(target) @ np.c_[world + delta_world, np.ones(3)].T).T[:, :3]
        relative = relative_pose(source, target)
        reconstructed = (relative[:3, :3] @ (source_points + source_camera_displacement(delta_world, source)).T).T + relative[:3, 3]
        np.testing.assert_allclose(project_points(reconstructed, intrinsic), project_points(target_points, intrinsic), atol=2e-6)
        # Rotating the vector after projection or adding it in target axes is wrong.
        wrong = (relative[:3, :3] @ source_points.T).T + relative[:3, 3] + source_camera_displacement(delta_world, source)
        self.assertGreater(np.max(np.abs(project_points(wrong, intrinsic) - project_points(target_points, intrinsic))), .1)

    def test_relative_pose_is_proper_with_reflected_cameras(self):
        relative = relative_pose(pose(), pose(ACTUAL_R0 @ rotation_y(.23)))
        np.testing.assert_allclose(relative[:3, :3], rotation_y(-.23), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(relative[:3, :3]), 1.)
        with self.assertRaises(ValueError):
            relative_pose(pose(), pose(np.eye(3)))

    def test_scale_is_not_silently_removed(self):
        bad = pose()
        bad[:3, :3] *= 1.01
        with self.assertRaises(ValueError):
            validate_c2w(bad)

    def test_pair_horizon_and_zero_control(self):
        item = {"source_frame_id": 32, "target_frame_id": 48, "flow_horizon_frames": 16,
                "source_timestamp_seconds": 32 / 30, "target_timestamp_seconds": 48 / 30,
                "T_k": pose(), "T_next": pose(), "T_relative": np.eye(4),
                "visible": np.ones((2, 3), dtype=bool), "scene_flow_world": np.zeros((2, 3, 3))}
        item.update({key: np.zeros((2, 3, 2)) for key in ["observed_flow_gt", "camera_flow_gt", "tissue_flow_gt"]})
        validate_pair(item, [32, 48], [32 / 30, 48 / 30])
        for key, bad in [("flow_horizon_frames", 1), ("target_frame_id", 33), ("target_timestamp_seconds", 33/30)]:
            broken = dict(item, **{key: bad})
            with self.assertRaises(ValueError):
                validate_pair(broken)
        broken = dict(item, T_relative=pose())
        with self.assertRaises(ValueError):
            validate_pair(broken)

    def test_train_scope_rejects_c2_and_old_label_contract(self):
        manifest = {"role": "training", "sequences": {"train": {"metadata": {
            "source_anatomy_id": "C3VDv2_c1", "mesh_id": "c1_source",
            "dense_gt_temporal_contract": {"cache_version": CACHE_VERSION, "status": "consistent", "source_frame_horizon": 16}}}}}
        require_training_scope(manifest)
        for field, value in [("source_anatomy_id", "C3VDv2_c2"), ("mesh_id", "c2_descending")]:
            broken = copy.deepcopy(manifest)
            broken["sequences"]["train"]["metadata"][field] = value
            with self.assertRaises(ValueError):
                require_training_scope(broken)
        broken = copy.deepcopy(manifest)
        broken["sequences"]["train"]["metadata"]["dense_gt_temporal_contract"]["cache_version"] = "legacy"
        with self.assertRaises(ValueError):
            require_training_scope(broken)


if __name__ == "__main__":
    unittest.main(verbosity=2)
