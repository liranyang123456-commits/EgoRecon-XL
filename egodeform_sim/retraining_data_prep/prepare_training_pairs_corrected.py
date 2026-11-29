# -*- coding: utf-8 -*-
"""Export new material-horizon-verified pairs with target-raster visibility.

Requires a complete renderer contract, matching input/output hashes, explicit
16-frame material correspondence, and consistent source/target pixel centres.
The sampled surface-to-nearest-vertex distance is only a mesh-spacing
diagnostic; it is not an analytic reconstruction error or an acceptance test.
Actual AOV material QA is performed by probe_rendered_material.py and the
full-cycle fixture/export verifier before any model evaluation.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deformation_utils import deform_points
from derive_ground_truth import project, read_exr
from visibility_from_target_zbuffer import CACHE_VERSION, visibility_from_target_zbuffer, audit_raster_pixel_centers
from render_material_contract import validate_render_contract

import cv2

ANCHOR_MM = 0.2
K_NEIGHBORS = 4
MATERIAL_HORIZON_FRAMES = 16
SOURCE_SNAPSHOT_SHA256 = "bc1588b7a7d37d30408271ef522f90d5151a402e16638b7b0dc3fe4e0f60fbe8"


def frame_positions(rest, tissue, index, fps):
    points = torch.from_numpy(rest)
    return deform_points(points, tissue, index / fps, backend="torch").numpy()


def vertex_max_displacement(rest, tissue, frames, fps, sample_step=1):
    """逐顶点 max_t ||V_t - V_0||（sample_step 抽帧，周期>=4s，步长1足够保守）。"""
    base = frame_positions(rest, tissue, 0, fps)
    max_disp = np.zeros(len(rest), dtype=np.float32)
    for index in range(0, frames, sample_step):
        current = frame_positions(rest, tissue, index, fps)
        max_disp = np.maximum(max_disp, np.linalg.norm(current - base, axis=1))
    return max_disp


def pixel_anchor_mask(pixel_world, vertex_positions, vertex_static, tree, valid=None):
    """像素世界坐标 -> k 近邻顶点全部静止才判静止（保守）。"""
    # cKDTree rejects NaN/Inf. Query only valid finite source positions.
    points = pixel_world.reshape(-1, 3)
    usable = np.isfinite(points).all(axis=1)
    if valid is not None:
        usable &= valid.reshape(-1)
    static = np.zeros(len(points), dtype=bool)
    if usable.any():
        _, neighbors = tree.query(points[usable], k=K_NEIGHBORS, workers=-1)
        static[usable] = vertex_static[neighbors].all(axis=1)
    return static.reshape(pixel_world.shape[:2])


def export_sequence(sequence, output_root, stride):
    # Remote source proved the old renderer wrote k+1, despite its exporter
    # claiming k+16. A stride whitelist alone is not a material-time contract.
    if stride != MATERIAL_HORIZON_FRAMES:
        raise ValueError("Only explicit, completed 16-frame material render contracts are supported")
    summary_path = output_root / "dataset_summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if any(record.get("cache_version") != CACHE_VERSION for record in previous):
            raise ValueError("Dataset summary contains another cache version; use a fresh output root")
    config = yaml.safe_load((sequence / "config.yaml").read_text(encoding="utf-8"))
    job = json.loads((sequence / "job.json").read_text(encoding="utf-8"))
    contract = validate_render_contract(sequence, job, stride)
    frames = job["frames"]
    fps = job["fps"]
    tissue = config["labels"]["tissue"]
    version = job["version"]
    cause = tissue["cause"]
    frozen = version in {"camera_only", "static_static"} or cause == "static" or tissue.get("amplitude_mm", 0.0) == 0

    rest = np.load(sequence / "rest_vertices.npy")
    intrinsic = np.load(sequence / "intrinsic.npy")
    poses = np.load(sequence / "poses.npy")
    output_dir = output_root / job["scene_id"] / version
    if output_dir.exists() and (any(output_dir.glob("*.npz")) or (output_dir / "metadata.json").exists()):
        raise FileExistsError("Refusing to mix visibility cache versions; use a fresh output root")
    output_dir.mkdir(parents=True, exist_ok=True)

    extras = job["training_extra_sha256"]
    for name, digest in extras.items():
        if hashlib.sha256((sequence/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed original-1024-frame static vertex target: "+name)
    vertex_static = np.load(sequence / "vertex_static.npy")
    if vertex_static.dtype != np.bool_ or vertex_static.shape != (len(rest),):
        raise ValueError("Invalid vertex static mask")
    stored_vertices = np.load(sequence / "vertices.npy", mmap_mode="r")
    ids = np.load(sequence / "vertex_frame_ids.npy")
    lookup = {int(fid): i for i, fid in enumerate(ids)}

    pair_indices = contract["pair_indices"]
    static_fractions = []
    nearest_vertex_distances = []
    raster_audits = {}
    for pair_index in pair_indices:
        next_index = pair_index + stride
        # following 必须取帧 k EXR 的 next_position 通道（物质点在 k+16 的位置），
        # 而不是帧 k+16 EXR 的 Position（那是同像素的另一个表面点，相机运动时含视差污染）
        position, following, valid = read_exr(sequence / "gt" / f"{pair_index:06d}.exr")
        target_position, _, valid_next = read_exr(sequence / "gt" / f"{next_index:06d}.exr")
        # Position from the NEXT EXR is already indexed by the TARGET raster.
        # following above is instead indexed by SOURCE material points.
        current_pixels, current_depth, _ = project(position, poses[pair_index], intrinsic)
        next_pixels, next_depth, _ = project(following, poses[next_index], intrinsic)
        frozen_pixels, frozen_depth, _ = project(position, poses[next_index], intrinsic)
        target_pixels, target_depth, _ = project(target_position, poses[next_index], intrinsic)
        source_shape = position.shape[:2]
        target_shape = target_position.shape[:2]
        if (position.shape != source_shape + (3,) or following.shape != position.shape
                or np.shape(valid) != source_shape or np.shape(valid_next) != target_shape
                or target_position.shape != target_shape + (3,)):
            raise ValueError("Unexpected EXR Position/material/valid array shapes")
        if np.asarray(valid).dtype.kind != "b" or np.asarray(valid_next).dtype.kind != "b":
            raise TypeError("Unverified EXR validity type: expected Boolean source/target masks")
        for pixels, z, expected in ((current_pixels, current_depth, source_shape),
                                    (next_pixels, next_depth, source_shape),
                                    (frozen_pixels, frozen_depth, source_shape),
                                    (target_pixels, target_depth, target_shape)):
            if np.shape(pixels) != expected + (2,) or np.shape(z) != expected:
                raise ValueError("Unverified project() return layout: expected HxWx2 pixels and HxW camera-z")
        valid = (np.asarray(valid, dtype=bool) & np.isfinite(position).all(axis=-1)
                 & np.isfinite(following).all(axis=-1)
                 & np.isfinite(current_pixels).all(axis=-1)
                 & np.isfinite(current_depth) & (current_depth > 0))
        valid_next = (np.asarray(valid_next, dtype=bool)
                      & np.isfinite(target_position).all(axis=-1)
                      & np.isfinite(target_depth) & (target_depth > 0))
        source_raster = audit_raster_pixel_centers(current_pixels, valid)
        target_raster = audit_raster_pixel_centers(target_pixels, valid_next)
        if source_raster["offset_uv"] != target_raster["offset_uv"]:
            raise ValueError("Source and target pixel-centre conventions disagree")
        raster_audits[str(pair_index)] = source_raster
        raster_audits[str(next_index)] = target_raster
        # Optional mesh-spacing diagnostic, not an analytic AOV reconstruction test.
        if not frozen and pair_index % (16 * stride) == 0:
            rebuilt = stored_vertices[lookup[pair_index]]
            tree_check = cKDTree(rebuilt)
            dist, _ = tree_check.query(position.reshape(-1, 3)[valid.reshape(-1)], k=1, workers=-1)
            nearest_vertex_distances.append(float(np.percentile(dist, 99)) if len(dist) else 0.0)
        if frozen:
            static = valid.copy()
        else:
            current_vertices = stored_vertices[lookup[pair_index]]
            tree = cKDTree(current_vertices)
            static = pixel_anchor_mask(position, current_vertices, vertex_static, tree, valid=valid) & valid
        deforming = valid & ~static
        instrument = np.zeros(static.shape, dtype=bool)
        # Use Position-derived camera-z directly. Do not call the legacy
        # process_sequence flow exporter or require its quantized depth PNGs.
        depth = np.where(valid, current_depth, 0).astype(np.float32)
        total = next_pixels - current_pixels
        camera = frozen_pixels - current_pixels
        scene_flow = following - position
        # A decomposition is defined only when its frozen-position projection is
        # finite and in front of the target camera. Actual visibility additionally
        # checks following depth and TARGET z/valid at the reprojected pixel.
        flow_source_valid = (valid & np.isfinite(frozen_pixels).all(axis=-1)
                             & np.isfinite(frozen_depth) & (frozen_depth > 0))
        visible = visibility_from_target_zbuffer(
            next_pixels - np.asarray(target_raster["offset_uv"]),
            next_depth, flow_source_valid, target_depth, valid_next,
        )
        rgb = cv2.imread(str(sequence / "rgb" / f"{pair_index:06d}.png"))
        rgb_next = cv2.imread(str(sequence / "rgb" / f"{next_index:06d}.png"))
        relative = np.linalg.inv(poses[next_index]) @ poses[pair_index]
        tissue_flow = total - camera
        np.savez_compressed(
            output_dir / f"{pair_index:06d}.npz",
            image_k=rgb, image_next=rgb_next, intrinsic=intrinsic,
            depth_mm=depth, depth_50mm=depth / 50.0,
            observed_flow_gt=total, camera_flow_gt=camera, tissue_flow_gt=tissue_flow,
            scene_flow_world=scene_flow, visible=visible,
            static_anchor=static, deforming=deforming, instrument=instrument,
            T_relative=relative, T_k=poses[pair_index], T_next=poses[next_index],
            source_frame_id=np.int32(pair_index), target_frame_id=np.int32(next_index),
            flow_horizon_frames=np.int32(stride),
            source_timestamp_seconds=np.float64(pair_index / fps),
            target_timestamp_seconds=np.float64(next_index / fps),
        )
        static_fractions.append(float(static.sum() / max(valid.sum(), 1)))
    metadata = {
        "scene_id": job["scene_id"], "version": version, "pairs": len(static_fractions),
        "anchor_threshold_mm": ANCHOR_MM,
        "mesh_id": job["mesh_id"],
        "mesh_sha256": job["mesh_sha256"],
        "source_anatomy_id": job["source_anatomy_id"],
        "training_extra_sha256": extras,
        "vertex_static_source": job["anchor_definition"],
        "static_fraction_median": float(np.median(static_fractions)) if static_fractions else 0.0,
        "static_fraction_min": float(np.min(static_fractions)) if static_fractions else 0.0,
        "static_fraction_max": float(np.max(static_fractions)) if static_fractions else 0.0,
        "surface_to_nearest_vertex_distance_p99_mm": max(nearest_vertex_distances) if nearest_vertex_distances else 0.0,
        "surface_to_vertex_diagnostic": "Sampled visible surface-to-nearest-vertex distance; mesh-spacing diagnostic, not analytic reconstruction error or a pass/fail test",
        "surface_to_vertex_sampling": "Every 16th exported pair (raw source index modulo 16*stride == 0), deforming sequences only",
        "frozen_tissue": bool(frozen),
        "cache_version": CACHE_VERSION,
        "stride_frames": stride,
        "next_position_horizon_frames": MATERIAL_HORIZON_FRAMES,
        "material_horizon_source": "completed renderer material contract with per-frame next IDs and EXR/RGB hashes",
        "render_contract_sha256": contract["contract_sha256"],
        "renderer_sha256": contract["renderer_sha256"],
        "render_frame_ids": contract["frame_ids"],
        "render_input_sha256": contract["input_sha256"],
        "raster_pixel_center_audits": raster_audits,
        "depth_source": "source EXR Position camera-z, float32 millimetres; no PNG quantization",
        "source_exporter_snapshot_sha256": SOURCE_SNAPSHOT_SHA256,
        "patched_exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "visibility_helper_sha256": hashlib.sha256((Path(__file__).parent / "visibility_from_target_zbuffer.py").read_bytes()).hexdigest(),
        "render_contract_validator_sha256": hashlib.sha256((Path(__file__).parent / "render_material_contract.py").read_bytes()).hexdigest(),
        "projection_source_sha256": hashlib.sha256(Path(project.__code__.co_filename).read_bytes()).hexdigest(),
        "visibility_target_depth": "next-frame EXR Position projected into target-camera z; target-raster indexing",
        "visibility_target_validity": "valid_next[y_target, x_target] with finite positive target depth",
        "visibility_absolute_tolerance_mm": 0.5,
        "visibility_relative_tolerance": 0.01,
        "visibility_sampling": "np.rint, finite/positive depth, continuous and rounded bounds; no edge clipping",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--only", help="只导出 scene_id 匹配的序列")
    args = parser.parse_args()
    if args.stride != MATERIAL_HORIZON_FRAMES:
        parser.error("Only explicit, completed 16-frame material render contracts are supported")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.sequence_root / "job.json"
    if root.exists():
        sequences = [args.sequence_root]
    else:
        sequences = [path.parent for path in sorted(args.sequence_root.glob("*/*/job.json"))]
    if args.only:
        sequences = [s for s in sequences if args.only in s.name or args.only in str(s.parent.name)]
    failed = []
    records = []
    for sequence in sequences:
        try:
            record = export_sequence(sequence, args.output, args.stride)
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        except Exception as error:  # noqa: BLE001
            failed.append({"sequence": str(sequence), "error": str(error)[:200]})
            print(f"FAIL {sequence}: {error}", flush=True)
    summary_path = args.output / "dataset_summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    if any(r.get("cache_version") != CACHE_VERSION for r in existing):
        raise ValueError("Dataset summary contains another cache version; use a fresh output root")
    by_key = {(r["scene_id"], r["version"]): r for r in existing}
    for record in records:
        by_key[(record["scene_id"], record["version"])] = record
    summary_path.write_text(json.dumps(list(by_key.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    if failed:
        (args.output / "failures.json").write_text(json.dumps(failed, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"exported={len(records)} failed={len(failed)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
