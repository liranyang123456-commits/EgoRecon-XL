"""Coordinate and pair contracts shared by corrected training and evaluation.

Camera x/right, y/down, z/forward are the axes used by the actual K projection.
The C2W orthogonal block is allowed to have determinant -1: old exported world
coordinates contain a common reflection. Do not project each C2W block to SO(3).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

CACHE_VERSION = "target-raster-zbuffer-horizon-v2"
CONTRACT_VERSION = "pair-displacement-source-camera-v2-raster"


def coordinate_contract(scene_frame="source_camera"):
    if scene_frame not in {"source_camera", "world"}:
        raise ValueError("scene_frame must be source_camera or world (gauge control)")
    return {
        "version": CONTRACT_VERSION,
        "scene_frame": scene_frame,
        "scene_units": "millimetres",
        "flow_units": "native_image_pixels",
        "pair_horizon_frames": 16,
        "source_fps": 30,
        "pixel_center_offset_uv": [0.5, 0.5],
        "solver_pool_stride": 8,
        "solver_pooled_pixel_centres": "8*j+4.0; original K unchanged",
        "graph_representation": "direct_per_pair_nodal_displacement",
        "rotation": "source_camera_to_target_camera",
        "translation": "source_camera_to_target_camera_mm",
        "inference_inputs": ["RGB", "intrinsics"],
        "source_camera_formula": "s_Ck = R_C2W_k.T @ (W_next - W_k)",
        "projection_formula": "X_next = R_relative @ (X_source + s_Ck) + t_relative",
    }


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_c2w(transform):
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("C2W must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("C2W has invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-5):
        raise ValueError("C2W orthogonal block is not O(3)")
    if not np.isclose(abs(np.linalg.det(rotation)), 1, atol=2e-5):
        raise ValueError("C2W has scale or shear")
    return transform


def source_camera_displacement(scene_flow_world, source_c2w):
    transform = validate_c2w(source_c2w)
    vectors = np.asarray(scene_flow_world)
    if vectors.shape[-1] != 3:
        raise ValueError("Scene flow vectors must use last-axis XYZ")
    return np.einsum("ij,...j->...i", transform[:3, :3].T, vectors).astype(np.float32)


def project_points(points, intrinsic):
    points = np.asarray(points, dtype=np.float64)
    pixels_h = np.einsum("ij,...j->...i", np.asarray(intrinsic), points)
    return pixels_h[..., :2] / pixels_h[..., 2:3]


def relative_pose(source_c2w, target_c2w):
    source = validate_c2w(source_c2w)
    target = validate_c2w(target_c2w)
    relative = np.linalg.inv(target) @ source
    if np.linalg.det(relative[:3, :3]) < 0:
        raise ValueError("Pair changes handedness; relative camera rotation is improper")
    return relative


def validate_pair(item, expected_frame_ids=None, expected_timestamps=None):
    for name in ["source_frame_id", "target_frame_id", "flow_horizon_frames",
                 "source_timestamp_seconds", "target_timestamp_seconds"]:
        if name not in item:
            raise ValueError("Old/ambiguous pair cache: missing " + name)
    source_id, target_id = int(item["source_frame_id"]), int(item["target_frame_id"])
    timestamps = np.array([float(item["source_timestamp_seconds"]), float(item["target_timestamp_seconds"])])
    if target_id - source_id != 16 or int(item["flow_horizon_frames"]) != 16:
        raise ValueError("Pair must represent exactly 16 source frames")
    if not np.allclose(timestamps, np.array([source_id, target_id]) / 30, atol=1e-7, rtol=0):
        raise ValueError("Pair timestamps disagree with 30 fps source frames")
    if expected_frame_ids is not None and [source_id, target_id] != list(expected_frame_ids):
        raise ValueError("Manifest and pair frame IDs differ")
    if expected_timestamps is not None and not np.allclose(timestamps, expected_timestamps, atol=1e-7, rtol=0):
        raise ValueError("Manifest and pair timestamps differ")
    actual = relative_pose(item["T_k"], item["T_next"])
    if not np.allclose(actual, item["T_relative"], atol=2e-5):
        raise ValueError("Relative pose does not map source camera to target camera")
    observed = np.asarray(item["observed_flow_gt"])
    if observed.shape[-1] != 2 or np.asarray(item["scene_flow_world"]).shape[-1] != 3:
        raise ValueError("Flow shape is invalid")
    visible = np.asarray(item["visible"], dtype=bool)
    for key in ["observed_flow_gt", "camera_flow_gt", "tissue_flow_gt", "scene_flow_world"]:
        if not np.isfinite(np.asarray(item[key])[visible]).all():
            raise ValueError("Nonfinite supervised flow: " + key)
    if not np.allclose((item["camera_flow_gt"] + item["tissue_flow_gt"])[visible], observed[visible], atol=2e-4):
        raise ValueError("Camera+tissue flow does not close to observed flow")


def require_training_scope(manifest):
    role = manifest.get("role", manifest.get("protocol", {}).get("role"))
    if role != "training":
        raise ValueError("Training requires explicit role=training manifest")
    sequences = manifest.get("sequences", {})
    if not sequences:
        raise ValueError("Manifest has no sequences")
    for key, sequence in sequences.items():
        metadata = sequence.get("metadata", {})
        anatomy = metadata.get("source_anatomy_id", metadata.get("anatomy_id"))
        if anatomy != "C3VDv2_c1":
            raise ValueError("Training is restricted to source C3VDv2_c1: " + key)
        for field in ("mesh_id", "scene_id", "anatomy_id", "source_anatomy_id"):
            if "c2_" in str(metadata.get(field, "")).lower() or str(metadata.get(field, "")).lower() == "c3vdv2_c2":
                raise ValueError("Held-out c2 region leaked into training metadata")
        temporal = metadata.get("dense_gt_temporal_contract", {})
        if temporal.get("cache_version") != CACHE_VERSION or temporal.get("status") != "consistent":
            raise ValueError("Training requires corrected horizon-v2 labels")
        if int(temporal.get("source_frame_horizon", -1)) != 16:
            raise ValueError("Temporal contract is not horizon16")


def require_training_qa(manifest):
    qa = manifest.get("qa", {})
    if qa.get("schema") != "egorecon-corrected-training-data-audit-v1":
        raise ValueError("Independent corrected-label QA schema missing")
    if qa.get("status") != "passed" or qa.get("full_dataset_audit") is not True:
        raise ValueError("Every training sequence must pass independent data QA")
    if qa.get("raw_exr_policy") not in {"verified_then_removed_per_sequence", "retained"}:
        raise ValueError("Unrecorded raw EXR audit/retention policy")
    report = Path(qa.get("report_path", ""))
    if not report.is_absolute() or not report.is_file():
        raise ValueError("Bound training QA report is not accessible at its absolute path")
    actual_sha256 = sha256_file(report)
    if actual_sha256 != qa.get("report_sha256"):
        raise ValueError("Independent training QA report hash differs")
    if manifest.get("qa_report_sha256", actual_sha256) != actual_sha256:
        raise ValueError("Top-level and QA training report hashes disagree")
    report_data = json.loads(report.read_text(encoding="utf-8"))
    if (report_data.get("schema") != qa["schema"] or report_data.get("passed") is not True
            or report_data.get("role") != "training" or report_data.get("full_dataset_audit") is not True):
        raise ValueError("Hash-bound QA report did not pass full training-data audit")
    sequences = manifest.get("sequences", {})
    sequence_count = len(sequences)
    pair_count = sum(len(sequence["pairs"]) for sequence in sequences.values())
    frame_count = pair_count + sequence_count
    if not sequence_count or not pair_count:
        raise ValueError("QA cannot admit an empty training manifest")
    expected_counts = {"full_expected_sequence_count": sequence_count, "requested_sequence_count": sequence_count,
                       "sequence_count": sequence_count, "passed_sequences": sequence_count,
                       "pairs_verified": pair_count, "frames_verified": frame_count}
    if any(report_data.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("QA sequence/pair/frame coverage differs from complete manifest")
