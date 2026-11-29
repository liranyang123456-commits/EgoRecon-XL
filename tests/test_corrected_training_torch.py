"""Run with cloud torch CPU; no model downloads and no held-out data needed."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from egorecon_model import DifferentiablePoseSolver, skew_rotation
from egorecon_xl_model import EgoReconXL, TemporalDeformationGraph, solver_pixel_grid
from egorecon_xl_data import CorrectedClipDataset
from coordinate_geometry import CACHE_VERSION, digest_json, sha256_file
from train_corrected_xl import warm_start
from retrain_losses import (compute_losses, graph_transport_smooth, local_variance_loss, masked_mean,
                            robust_flow_loss, rotation_error_degrees, source_depth_loss)


class CorrectedTrainingTests(unittest.TestCase):
    def test_half_pixel_centres_under_depth_translation_and_roll(self):
        # Analytic plane samples have edge-origin centres (j+.5,i+.5). For
        # z-translation and roll, projected flow depends on source pixel; a
        # lateral-translation-only test would miss the old half-pixel error.
        height, width = 16, 24
        yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        pixels = torch.stack([xx + .5, yy + .5], dim=-1).float()
        intrinsic = torch.tensor([[[200., 0., 12.], [0., 200., 8.], [0., 0., 1.]]])
        points = torch.cat([(pixels - intrinsic[0, :2, 2]) / 200 * 50, torch.full((height, width, 1), 50.)], dim=-1)
        for rotation, translation in [(torch.eye(3), torch.tensor([0., 0., 5.])),
                                      (skew_rotation(torch.tensor([[0., 0., .2]]))[0], torch.zeros(3))]:
            transformed = torch.einsum("ij,hwj->hwi", rotation, points) + translation
            projected = transformed[..., :2] / transformed[..., 2:] * 200 + intrinsic[0, :2, 2]
            actual_dense_flow = (projected - pixels).permute(2, 0, 1)[None]
            actual_pooled_flow = F.avg_pool2d(actual_dense_flow, 8)
            depth = torch.full((1, 2, 3, 1), 50.)
            grid = solver_pixel_grid(1, 2, 3, torch.device("cpu"))
            args = (depth, actual_pooled_flow, torch.ones(1, 1, 2, 3), intrinsic, rotation[None], translation[None])
            _, _, predicted = DifferentiablePoseSolver(steps=0)(*args, grid)
            expected = actual_pooled_flow.permute(0, 2, 3, 1).reshape(1, -1, 2)
            torch.testing.assert_close(predicted, expected, atol=4e-6, rtol=0)
            _, _, legacy = DifferentiablePoseSolver(steps=0)(*args, grid - .5)
            self.assertGreater(float(torch.linalg.vector_norm(legacy - expected, dim=-1).mean()), .05)
        torch.testing.assert_close(grid[0, 0, 0], torch.tensor([4., 4.]))

    def test_prior_pose_weights_supervise_seed_in_correct_pair_direction(self):
        rotations = skew_rotation(torch.tensor([[0., .01, 0.], [0., -.02, 0.]])).unsqueeze(0)
        relative = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1)
        relative[..., :3, :3] = rotations
        batch = {"T_relative": relative, "visible": torch.ones(1, 2, 1, 1, 1, dtype=torch.bool),
                 "depth_mm": torch.full((1, 2, 1, 1, 1), 50.),
                 "static_anchor": torch.ones(1, 2, 1, 1, 1, dtype=torch.bool),
                 "deforming": torch.zeros(1, 2, 1, 1, 1, dtype=torch.bool),
                 "instrument": torch.zeros(1, 2, 1, 1, 1, dtype=torch.bool)}
        for key, channels in [("observed_flow_gt", 2), ("camera_flow_gt", 2), ("tissue_flow_gt", 2), ("scene_flow_target", 3)]:
            batch[key] = torch.zeros(1, 2, channels, 1, 1)
        outputs = {"rotation": rotations, "seed_rotation": rotations.clone(),
                   "translation": torch.zeros(1, 2, 3), "seed_translation": torch.zeros(1, 2, 3),
                   "depth": batch["depth_mm"], "anchor_support": torch.zeros(1, 2, 1),
                   "graph_displacements": torch.zeros(1, 2, 3, 3)}
        for key, channels in [("observed_flow", 2), ("camera_flow", 2), ("tissue_flow", 2), ("scene_flow", 3),
                              ("layers", 3), ("visibility", 1), ("log_variance", 1)]:
            outputs[key] = torch.zeros(1, 2, channels, 1, 1)
        weights = {"rotation": 1., "seed_rotation": .1, "seed_translation": .05}
        matching = compute_losses(outputs, batch, loss_weights=weights)
        self.assertLess(float(matching["seed_rotation"]), 1e-6)
        # A fixed identity seed is wrong by mean(.01,.02) radians, even though
        # the final solver pose is perfect. These prior repair weights must
        # actually reach the seed head in the corrected runner.
        changed = dict(outputs, seed_rotation=torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1),
                       seed_translation=torch.tensor([[[2., 0., 0.], [2., 0., 0.]]]))
        wrong = compute_losses(changed, batch, loss_weights=weights)
        self.assertAlmostEqual(float(wrong["total"] - matching["total"]), .1 * .015 * 180 / torch.pi + .05 * 2., places=5)

    def test_loader_converts_actual_world_forward_to_camera_z(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            transform = np.eye(4)
            transform[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., 1., 0.]]
            item = {"T_k": transform, "T_next": transform, "T_relative": np.eye(4),
                    "image_k": np.zeros((256, 320, 3), np.uint8), "image_next": np.zeros((256, 320, 3), np.uint8),
                    "intrinsic": np.eye(3), "depth_mm": np.full((256, 320), 50., np.float32),
                    "source_frame_id": np.int32(0), "target_frame_id": np.int32(16), "flow_horizon_frames": np.int32(16),
                    "source_timestamp_seconds": np.float64(0), "target_timestamp_seconds": np.float64(16 / 30)}
            item.update({key: np.zeros((256, 320, 2), np.float32) for key in ["observed_flow_gt", "camera_flow_gt", "tissue_flow_gt"]})
            item.update({key: np.ones((256, 320), bool) for key in ["visible", "deforming"]})
            item.update({key: np.zeros((256, 320), bool) for key in ["static_anchor", "instrument"]})
            item["scene_flow_world"] = np.zeros((256, 320, 3), np.float32)
            item["scene_flow_world"][..., 0] = 1.
            path = root / "pair.npz"
            np.savez_compressed(path, **item)
            manifest = {"role": "training", "protocol": {"pair_stride_frames": 16, "source_fps": 30, "image_size_width_height": [320, 256]},
                        "sequences": {"fixture": {"metadata": {"source_anatomy_id": "C3VDv2_c1", "dense_gt_temporal_contract": {
                            "cache_version": CACHE_VERSION, "status": "consistent", "source_frame_horizon": 16}},
                            "pairs": [{"path_relative": "pair.npz", "file_sha256": sha256_file(path), "frame_ids": [0, 16], "timestamp_seconds": [0, 16 / 30]}]}}}
            report = root / "qa_fixture.json"
            report.write_text(json.dumps({"schema": "egorecon-corrected-training-data-audit-v1", "passed": True,
                                         "role": "training", "full_dataset_audit": True, "full_expected_sequence_count": 1,
                                         "requested_sequence_count": 1, "sequence_count": 1, "passed_sequences": 1,
                                         "pairs_verified": 1, "frames_verified": 2, "unit_test_fixture": True}), encoding="utf-8")
            manifest["qa"] = {"schema": "egorecon-corrected-training-data-audit-v1", "status": "passed",
                              "full_dataset_audit": True, "raw_exr_policy": "retained",
                              "report_path": str(report.resolve()), "report_sha256": sha256_file(report)}
            manifest["manifest_sha256"] = digest_json(manifest)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            sample = CorrectedClipDataset(root, manifest_path, clip_length=1)[0]
            torch.testing.assert_close(sample["scene_flow_target"][0, 2], torch.ones(256, 320))
            self.assertEqual(float(sample["scene_flow_target"][0, :2].abs().sum()), 0.)
            # No absolute pose is carried through the training minibatch as an
            # inference input; only T_relative supervises the pose loss.
            self.assertNotIn("T_k", sample)
            self.assertNotIn("T_next", sample)

    def test_warmstart_preserves_non3d_and_resets_3d_outputs(self):
        class SmallNetwork(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(2, 2)
                self.decoder = torch.nn.Module()
                self.decoder.scene_residual = torch.nn.Linear(2, 3)
                self.decoder.graph_weights = torch.nn.Linear(2, 2)
                self.graph = torch.nn.Module()
                self.graph.pair_displacement = torch.nn.Linear(4, 3)
        with tempfile.TemporaryDirectory() as temporary:
            model = SmallNetwork()
            initial_heads = {name: value.clone() for name, value in model.state_dict().items() if not name.startswith("backbone.")}
            old = {name: torch.full_like(value, 7.) for name, value in model.state_dict().items() if not name.startswith("graph.")}
            old["graph.offsets.weight"] = torch.full((3, 2), 9.)
            old["graph.offsets.bias"] = torch.full((3,), 9.)
            path = Path(temporary) / "old.pt"
            torch.save({"model": old, "optimizer": {"legacy_moments": "must not be restored"}, "step": 100000}, path)
            audit = warm_start(model, path)
            self.assertEqual(audit["legacy_step_counter"], 100000)
            torch.testing.assert_close(model.backbone.weight, torch.full_like(model.backbone.weight, 7.))
            for name, value in initial_heads.items():
                torch.testing.assert_close(model.state_dict()[name], value)

    def test_uncertainty_is_local_not_batch_scalar(self):
        prediction = torch.tensor([[[[0., 2.]], [[0., 0.]]]])
        logvar = torch.zeros(1, 1, 1, 2, requires_grad=True)
        loss = local_variance_loss(prediction, torch.zeros_like(prediction), logvar, torch.ones_like(logvar, dtype=torch.bool))
        loss.backward()
        torch.testing.assert_close(logvar.grad, torch.tensor([[[[.25, -.75]]]]))

    def test_depth_keeps_occluded_source_and_ignores_invalid(self):
        target = torch.tensor([[[[50., 50., 0., float("nan")]]]])
        prediction = torch.tensor([[[[50., 60., 9., 7.]]]], requires_grad=True)
        loss, rmse, valid = source_depth_loss(prediction, target)
        self.assertAlmostEqual(float(loss.detach()), .02, places=6)
        self.assertAlmostEqual(float(rmse), 50.**.5, places=5)
        self.assertEqual(valid.sum(), 2)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[[[0., .004, 0., 0.]]]]))

    def test_masked_invalid_vectors_have_finite_zero_gradient(self):
        prediction = torch.tensor([[[[0., float("nan")]], [[0., 2.]]]], requires_grad=True)
        target = torch.zeros_like(prediction)
        valid = torch.tensor([[[[True, False]]]])
        loss, epe = robust_flow_loss(prediction, target, valid)
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(float(epe), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(float(prediction.grad.abs().sum()), 0.)

    def test_pair_mask_broadcast_does_not_mix_batch_elements(self):
        values = torch.tensor([[[2., 5.]], [[10., 19.]]])
        valid = torch.tensor([[[[True, False]]], [[[False, True]]]])
        self.assertEqual(float(masked_mean(values, valid)), 10.5)

    def test_graph_transport_zero_for_same_world_motion(self):
        rotation = skew_rotation(torch.tensor([[0., 0., torch.pi / 2]]))[0]
        first = torch.tensor([1., 0., 0.])
        second = rotation @ first
        displacements = torch.stack([first, second]).reshape(1, 2, 1, 3).requires_grad_()
        rotations = torch.stack([rotation, torch.eye(3)]).unsqueeze(0).requires_grad_()
        loss = graph_transport_smooth(displacements, rotations, "source_camera")
        self.assertLess(float(loss.detach()), 1e-12)
        loss.backward()
        self.assertIsNone(rotations.grad)
        self.assertGreater(float(graph_transport_smooth(displacements, rotations, "world")), .5)

    def test_graph_one_pair_zero_regularizer_and_zero_head(self):
        graph = TemporalDeformationGraph(dimension=12, nodes=3)
        temporal = torch.randn(2, 2, 12, 2, 2)
        displacement = graph(temporal)
        self.assertEqual(tuple(displacement.shape), (2, 1, 3, 3))
        self.assertEqual(float(displacement.abs().sum()), 0.)
        loss = graph_transport_smooth(displacement, torch.eye(3).reshape(1, 1, 3, 3).expand(2, 1, 3, 3))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)

    def test_solver_flow_is_native_pixels_not_stride_pixels(self):
        # Analytic plane: fx=200, z=50mm, tx=2mm -> +8 native pixels.
        depth = torch.full((1, 2, 3, 1), 50.)
        grid = solver_pixel_grid(1, 2, 3, torch.device("cpu"))
        intrinsic = torch.tensor([[[200., 0., 160.], [0., 200., 128.], [0., 0., 1.]]])
        flow = torch.zeros(1, 2, 2, 3)
        flow[:, 0] = 8.
        _, _, actual = DifferentiablePoseSolver(steps=2)(depth, flow, torch.ones(1, 1, 2, 3), intrinsic,
                         torch.eye(3).unsqueeze(0), torch.tensor([[2., 0., 0.]]), grid)
        native = F.interpolate(actual.permute(0, 2, 1).reshape(1, 2, 2, 3), (16, 24), mode="bilinear", align_corners=False)
        torch.testing.assert_close(native[:, 0], torch.full((1, 16, 24), 8.), atol=3e-5, rtol=0)
        torch.testing.assert_close(native[:, 1], torch.zeros(1, 16, 24), atol=3e-5, rtol=0)

    def test_rotation_identity_and_small_angle_gradient(self):
        vectors = torch.tensor([[0., 0., 0.], [0., .001, 0.]], requires_grad=True)
        errors = rotation_error_degrees(skew_rotation(vectors), torch.eye(3).repeat(2, 1, 1))
        self.assertEqual(float(errors[0]), 0.)
        self.assertAlmostEqual(float(errors[1]), .001 * 180 / torch.pi, places=5)
        errors.sum().backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())

    def test_model_keeps_native_flow_scale_and_each_pairs_intrinsic(self):
        # Exercise the real forward/solver/upsampling path with analytic learned
        # head fixtures. fx200/400, depth50mm and tx2mm must give 8/16px.
        # This catches a factor8 in the model and reuse of the first pair's K.
        class Backbone(torch.nn.Module):
            def forward(self, images):
                return [images]
        class Temporal(torch.nn.Module):
            def forward(self, images):
                return images
        class Graph(torch.nn.Module):
            def forward(self, images):
                return images.new_zeros(1, 2, 1, 3)
        class Pose(torch.nn.Module):
            def forward(self, images):
                return {"rotation_vector": images.new_zeros(1, 2, 3),
                        "translation": images.new_tensor([[[2., 0., 0.], [2., 0., 0.]]]),
                        "anchor_support": images.new_zeros(1, 2, 1)}
        class Decoder(torch.nn.Module):
            def forward(self, images, skips, temporal):
                output = {key: images.new_zeros(2, channels, 16, 24) for key, channels in
                          [("observed_flow", 2), ("layers", 3), ("log_variance", 1),
                           ("visibility", 1), ("scene_residual", 3), ("graph_weights", 1)]}
                output["depth"] = images.new_full((2, 1, 16, 24), 50.)
                output["observed_flow"][0, 0] = 8.
                output["observed_flow"][1, 0] = 16.
                return output
        model = object.__new__(EgoReconXL)
        torch.nn.Module.__init__(model)
        model.backbone, model.temporal, model.graph = Backbone(), Temporal(), Graph()
        model.pose, model.decoder, model.solver = Pose(), Decoder(), DifferentiablePoseSolver(steps=0)
        model.scene_frame = "source_camera"
        model.eval()
        intrinsic = torch.tensor([[[[200., 0., 12.], [0., 200., 8.], [0., 0., 1.]],
                                   [[400., 0., 12.], [0., 400., 8.], [0., 0., 1.]]]])
        actual = model(torch.zeros(1, 3, 3, 16, 24), intrinsic)
        torch.testing.assert_close(actual["camera_flow"][0, 0, 0], torch.full((16, 24), 8.), atol=2e-5, rtol=0)
        torch.testing.assert_close(actual["camera_flow"][0, 1, 0], torch.full((16, 24), 16.), atol=2e-5, rtol=0)
        self.assertLess(float(actual["tissue_flow"].abs().max()), 2e-5)

    def test_inference_rejects_teacher_before_any_backbone(self):
        # Bypass large allocation: rejection occurs before model attributes are
        # read, so no Swin weights or fake inference output is involved.
        model = object.__new__(EgoReconXL)
        torch.nn.Module.__init__(model)
        model.eval()
        with self.assertRaisesRegex(ValueError, "Inference forbids"):
            model(torch.zeros(1), torch.zeros(1), depth_gt=torch.zeros(1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
