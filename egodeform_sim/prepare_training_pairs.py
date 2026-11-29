import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from derive_ground_truth import project, read_exr


def export_sequence(sequence, output_root, anchor_threshold_mm, stride=1):
    job = json.loads((sequence / "job.json").read_text(encoding="utf-8"))
    positions = []
    valids = []
    rest_positions = []
    for index in range(job["frames"]):
        position, _, valid, rest = read_exr(sequence / "gt" / f"{index:06d}.exr", include_rest=True)
        positions.append(position)
        valids.append(valid)
        rest_positions.append(rest)
    positions = np.stack(positions)
    valids = np.stack(valids)
    rest_positions = np.stack(rest_positions)
    trees = [cKDTree(rest_positions[index].reshape(-1, 3)) for index in range(job["frames"])]
    intrinsic = np.load(sequence / "intrinsic.npy")
    poses = np.load(sequence / "poses.npy")
    output_dir = output_root / job["scene_id"] / job["version"]
    output_dir.mkdir(parents=True, exist_ok=True)
    static_fractions = []
    for pair_index in range(0, job["frames"] - stride, stride):
        current_valid = valids[pair_index].reshape(-1)
        rest_current = rest_positions[pair_index].reshape(-1, 3)
        current_position = positions[pair_index].reshape(-1, 3)
        displacement = np.zeros(len(rest_current), dtype=np.float32)
        matched = np.zeros(len(rest_current), dtype=bool)
        for index in range(job["frames"]):
            distance, nearest = trees[index].query(rest_current)
            valid_match = (distance < 0.01) & valids[index].reshape(-1)[nearest]
            displacement = np.maximum(displacement, np.where(valid_match, np.linalg.norm(positions[index].reshape(-1, 3)[nearest] - current_position, axis=1), 0.0))
            matched |= valid_match
        current_valid &= matched
        current_valid = current_valid.reshape(valids[pair_index].shape)
        displacement = displacement.reshape(current_valid.shape)
        static = current_valid & (displacement <= anchor_threshold_mm)
        deforming = current_valid & ~static
        instrument = np.zeros(static.shape, dtype=bool)
        depth = cv2.imread(str(sequence / "depth" / f"{pair_index:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 100.0
        next_index = pair_index + stride
        if stride == 1:
            total = np.load(sequence / "flow_total" / f"{pair_index:06d}.npz")["flow"]
            camera = np.load(sequence / "flow_camera" / f"{pair_index:06d}.npz")["flow"]
            tissue = np.load(sequence / "flow_tissue" / f"{pair_index:06d}.npz")["flow"]
            scene_flow = np.load(sequence / "sflow_world" / f"{pair_index:06d}.npz")["flow"]
            visible = np.load(sequence / "visible" / f"{pair_index:06d}.npy")
        else:
            current = positions[pair_index]
            following = positions[next_index]
            current_pixels, _, _ = project(current, poses[pair_index], intrinsic)
            next_pixels, next_depth, _ = project(following, poses[next_index], intrinsic)
            frozen_pixels, _, _ = project(current, poses[next_index], intrinsic)
            total = next_pixels - current_pixels
            camera = frozen_pixels - current_pixels
            tissue = total - camera
            scene_flow = following - current
            _, following_depth, _ = project(following, poses[next_index], intrinsic)
            x = np.clip(np.round(np.nan_to_num(next_pixels[..., 0])).astype(int), 0, following.shape[1] - 1)
            y = np.clip(np.round(np.nan_to_num(next_pixels[..., 1])).astype(int), 0, following.shape[0] - 1)
            inside = (next_pixels[..., 0] >= 0) & (next_pixels[..., 0] < following.shape[1]) & (next_pixels[..., 1] >= 0) & (next_pixels[..., 1] < following.shape[0])
            depth_difference = np.abs(next_depth - following_depth[y, x])
            visible = valids[pair_index] & valids[next_index] & inside & (depth_difference < np.maximum(0.5, 0.01 * next_depth))
        rgb = cv2.imread(str(sequence / "rgb" / f"{pair_index:06d}.png"))
        rgb_next = cv2.imread(str(sequence / "rgb" / f"{next_index:06d}.png"))
        relative = np.linalg.inv(poses[next_index]) @ poses[pair_index]
        np.savez_compressed(
            output_dir / f"{pair_index:06d}.npz",
            image_k=rgb, image_next=rgb_next, intrinsic=intrinsic,
            depth_mm=depth, depth_50mm=depth / 50.0,
            observed_flow_gt=total, camera_flow_gt=camera, tissue_flow_gt=tissue,
            scene_flow_world=scene_flow, visible=visible,
            static_anchor=static, deforming=deforming, instrument=instrument,
            sequence_max_displacement_mm=displacement,
            T_relative=relative, T_k=poses[pair_index], T_next=poses[next_index],
        )
        static_fractions.append(float(static.sum() / max(current_valid.sum(), 1)))
    metadata = {
        "scene_id": job["scene_id"], "version": job["version"], "pairs": len(static_fractions),
        "anchor_threshold_mm": anchor_threshold_mm,
        "static_fraction_median": float(np.median(static_fractions)),
        "static_fraction_min": float(np.min(static_fractions)),
        "static_fraction_max": float(np.max(static_fractions)),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-threshold-mm", type=float, default=0.2)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    sequences = [args.sequence_root / "job.json"] if (args.sequence_root / "job.json").exists() else sorted(args.sequence_root.glob("*/**/job.json"))
    if not sequences:
        raise ValueError("No sequences found")
    records = [export_sequence(path.parent, args.output, args.anchor_threshold_mm, args.stride) for path in sequences]
    (args.output / "dataset_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Exported {sum(record['pairs'] for record in records)} pairs from {len(records)} sequences")


if __name__ == "__main__":
    main()
