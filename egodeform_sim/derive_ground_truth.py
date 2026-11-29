import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import OpenEXR

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_exr(path, include_rest=False):
    with OpenEXR.File(str(path)) as file:
        channels = file.channels()
        position = np.stack([
            channels["ViewLayer.Position.X"].pixels,
            channels["ViewLayer.Position.Y"].pixels,
            channels["ViewLayer.Position.Z"].pixels,
        ], axis=-1)
        following = channels["ViewLayer.next_position"].pixels[:, :, :3]
        alpha = channels["ViewLayer.Combined"].pixels[:, :, 3]
        if include_rest:
            rest = channels["ViewLayer.rest_position"].pixels[:, :, :3]
    if include_rest:
        return position, following, alpha > 0.5, rest
    return position, following, alpha > 0.5


def camera_coordinates(points, pose):
    return (points - pose[:3, 3]) @ pose[:3, :3]


def project(points, pose, intrinsic):
    camera = camera_coordinates(points, pose)
    depth = camera[..., 2]
    pixels = np.full(camera.shape[:-1] + (2,), np.nan, dtype=np.float64)
    valid = depth > 1e-6
    pixels[..., 0] = intrinsic[0, 0] * camera[..., 0] / np.maximum(depth, 1e-6) + intrinsic[0, 2]
    pixels[..., 1] = intrinsic[1, 1] * camera[..., 1] / np.maximum(depth, 1e-6) + intrinsic[1, 2]
    return pixels, depth, valid


def save_depth(path, depth, valid):
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    encoded[valid] = np.clip(np.round(depth[valid] * 100.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), encoded)


def flow_norm_image(flow, maximum):
    norm = np.linalg.norm(np.nan_to_num(flow), axis=-1)
    return np.clip(norm / max(maximum, 1e-6), 0.0, 1.0)


def build_tracks(vertices, poses, intrinsic, positions):
    track_indices = np.arange(0, vertices.shape[1], 500)
    tracks = vertices[:, track_indices]
    height, width = positions.shape[1:3]
    uv = np.full(tracks.shape[:2] + (2,), np.nan)
    visible = np.zeros(tracks.shape[:2], dtype=bool)
    for index in range(len(tracks)):
        pixels, depth, _ = project(tracks[index], poses[index], intrinsic)
        rendered_depth = camera_coordinates(positions[index], poses[index])[..., 2]
        x = np.clip(np.round(pixels[..., 0]).astype(int), 0, width - 1)
        y = np.clip(np.round(pixels[..., 1]).astype(int), 0, height - 1)
        inside = (pixels[..., 0] >= 0) & (pixels[..., 0] < width) & (pixels[..., 1] >= 0) & (pixels[..., 1] < height)
        difference = np.abs(depth - rendered_depth[y, x])
        visible[index] = inside & (depth > 0) & (difference < np.maximum(0.5, 0.01 * depth))
        uv[index] = pixels
    return track_indices, tracks, uv, visible


def process_sequence(sequence_dir):
    job = json.loads((sequence_dir / "job.json").read_text(encoding="utf-8"))
    intrinsic = np.load(sequence_dir / "intrinsic.npy")
    poses = np.load(sequence_dir / "poses.npy")
    vertices = np.load(sequence_dir / "vertices.npy") if (sequence_dir / "vertices.npy").exists() else None
    for directory in ["depth", "sflow_world", "visible", "flow_total", "flow_camera", "flow_tissue", "semantic", "cause", "qa"]:
        (sequence_dir / directory).mkdir(exist_ok=True)
    positions = []
    valid_masks = []
    for index in range(job["frames"]):
        position, following, valid = read_exr(sequence_dir / "gt" / f"{index:06d}.exr")
        positions.append(position)
        valid_masks.append(valid)
        _, depth, depth_valid = project(position, poses[index], intrinsic)
        valid &= depth_valid
        save_depth(sequence_dir / "depth" / f"{index:06d}.png", depth, valid)
        np.savez_compressed(sequence_dir / "sflow_world" / f"{index:06d}.npz", flow=(following - position).astype(np.float32), valid=valid)
        np.save(sequence_dir / "visible" / f"{index:06d}_position_valid.npy", valid)
    positions = np.stack(positions)
    valid_masks = np.stack(valid_masks)
    qa = {
        "scene_id": job["scene_id"],
        "version": job["version"],
        "frames": job["frames"],
        "max_scene_flow_mm": 0.0,
        "max_camera_flow_px": 0.0,
        "reprojection_median_mm": None,
        "reprojection_p95_mm": None,
    }
    camera_speeds = []
    static_fractions = []
    reprojection_errors = []
    for index in range(job["frames"] - 1):
        current = positions[index]
        following = positions[index + 1]
        current_valid = valid_masks[index]
        following_valid = valid_masks[index + 1]
        current_pixels, current_depth, _ = project(current, poses[index], intrinsic)
        next_pixels, next_depth, _ = project(following, poses[index + 1], intrinsic)
        frozen_pixels, _, _ = project(current, poses[index + 1], intrinsic)
        total = next_pixels - current_pixels
        camera = frozen_pixels - current_pixels
        tissue = total - camera
        height, width = current.shape[:2]
        x = np.clip(np.round(next_pixels[..., 0]).astype(int), 0, width - 1)
        y = np.clip(np.round(next_pixels[..., 1]).astype(int), 0, height - 1)
        inside = (next_pixels[..., 0] >= 0) & (next_pixels[..., 0] < width) & (next_pixels[..., 1] >= 0) & (next_pixels[..., 1] < height)
        _, following_depth, _ = project(following, poses[index + 1], intrinsic)
        depth_difference = np.abs(next_depth - following_depth[y, x])
        visible = current_valid & following_valid & inside & (depth_difference < np.maximum(0.5, 0.01 * next_depth))
        np.save(sequence_dir / "visible" / f"{index:06d}.npy", visible)
        np.savez_compressed(sequence_dir / "flow_total" / f"{index:06d}.npz", flow=total.astype(np.float32), visible=visible)
        np.savez_compressed(sequence_dir / "flow_camera" / f"{index:06d}.npz", flow=camera.astype(np.float32), visible=visible)
        np.savez_compressed(sequence_dir / "flow_tissue" / f"{index:06d}.npz", flow=tissue.astype(np.float32), visible=visible)
        scene_flow = np.load(sequence_dir / "sflow_world" / f"{index:06d}.npz")["flow"]
        qa["max_scene_flow_mm"] = max(qa["max_scene_flow_mm"], float(np.nanmax(np.linalg.norm(scene_flow, axis=-1))))
        qa["max_camera_flow_px"] = max(qa["max_camera_flow_px"], float(np.nanmax(np.linalg.norm(camera, axis=-1))))
        camera_speeds.append(float(np.nanmedian(np.linalg.norm(camera[current_valid], axis=-1)) / np.hypot(width, height)))
        static_fractions.append(float(np.mean(np.linalg.norm(scene_flow[current_valid], axis=-1) <= 0.05)))
        reprojection_errors.extend(depth_difference[visible].tolist())
        cause = np.zeros(current.shape[:2], dtype=np.uint8)
        cause[current_valid] = 1
        cv2.imwrite(str(sequence_dir / "semantic" / f"{index:06d}.png"), cause)
        cv2.imwrite(str(sequence_dir / "cause" / f"{index:06d}.png"), cause)
    if reprojection_errors:
        qa["reprojection_median_mm"] = float(np.median(reprojection_errors))
        qa["reprojection_p95_mm"] = float(np.percentile(reprojection_errors, 95))
    qa["camera_speed_ratio_median"] = float(np.median(camera_speeds)) if camera_speeds else 0.0
    qa["camera_speed_ratio_p75"] = float(np.percentile(camera_speeds, 75)) if camera_speeds else 0.0
    qa["static_fraction_median"] = float(np.median(static_fractions)) if static_fractions else 1.0
    qa["pairing_pass"] = True
    if job["version"] == "camera_only":
        qa["pairing_pass"] = qa["max_scene_flow_mm"] < 1e-4
    elif job["version"] == "tissue_only":
        qa["pairing_pass"] = qa["max_camera_flow_px"] < 1e-5
    qa["reprojection_pass"] = qa["reprojection_p95_mm"] is not None and qa["reprojection_p95_mm"] < 0.5
    np.savez(sequence_dir / "camera.npz", intrinsic=intrinsic, poses=poses, timestamps=np.arange(job["frames"]) / job["fps"])
    if vertices is not None:
        track_indices, tracks, uv, track_visibility = build_tracks(vertices, poses, intrinsic, positions)
        np.savez_compressed(
            sequence_dir / "tracks.npz", xyz_world=tracks, uv=uv, vis=track_visibility,
            vertex_indices=track_indices,
        )
        qa["track_count"] = len(track_indices)
        qa["track_visibility_mean"] = float(track_visibility.mean())
    (sequence_dir / "qa" / "metrics.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    middle = max((job["frames"] - 1) // 2, 0)
    rgb = cv2.imread(str(sequence_dir / "rgb" / f"{middle:06d}.png"))
    depth = cv2.imread(str(sequence_dir / "depth" / f"{middle:06d}.png"), cv2.IMREAD_UNCHANGED)
    total = np.load(sequence_dir / "flow_total" / f"{middle:06d}.npz")["flow"]
    camera = np.load(sequence_dir / "flow_camera" / f"{middle:06d}.npz")["flow"]
    tissue = np.load(sequence_dir / "flow_tissue" / f"{middle:06d}.npz")["flow"]
    maximum = float(np.percentile(np.linalg.norm(total[valid_masks[middle]], axis=-1), 95)) if valid_masks[middle].any() else 1.0
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    axes[0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    axes[0].set_title("RGB")
    axes[1].imshow(depth, cmap="magma")
    axes[1].set_title("Depth (0.01 mm/unit)")
    axes[2].imshow(flow_norm_image(total, maximum), cmap="viridis")
    axes[2].set_title("Total flow")
    axes[3].imshow(flow_norm_image(tissue, maximum), cmap="viridis")
    axes[3].set_title("Tissue residual")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"{job['scene_id']} | {job['version']}")
    fig.tight_layout()
    fig.savefig(sequence_dir / "qa" / "overview.png", dpi=160)
    plt.close(fig)
    return qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    jobs = [args.root / "job.json"] if (args.root / "job.json").exists() else sorted(args.root.glob("*/**/job.json"))
    jobs = [path for path in jobs if (path.parent / "gt" / "000000.exr").exists()]
    if not jobs:
        raise ValueError("No rendered sequences found")
    rows = [process_sequence(path.parent) for path in jobs]
    with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    passed = all(row["pairing_pass"] and row["reprojection_pass"] for row in rows)
    summary = {"sequences": len(rows), "all_pairing_pass": all(row["pairing_pass"] for row in rows), "all_reprojection_pass": all(row["reprojection_pass"] for row in rows), "all_pass": passed}
    (args.root / "qa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
