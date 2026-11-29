import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def make_pose(rotation, center):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = center
    return pose


def world_to_camera(pose):
    return np.linalg.inv(pose)


def project(points_world, poses, intrinsic):
    observations = []
    for pose in poses:
        points_camera = (world_to_camera(pose)[:3, :3] @ points_world.T).T + world_to_camera(pose)[:3, 3]
        pixels = (intrinsic @ points_camera.T).T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        observations.append(pixels)
    return np.stack(observations)


def load_mesh_points(path, rng, count, static_points):
    vertices = np.array([
        [float(value) for value in line.split()[1:4]]
        for line in path.open(encoding="utf-8") if line.startswith("v ")
    ])
    vertices = vertices - vertices.mean(axis=0) + np.array([0.0, 0.0, 85.0])
    visible = (
        (vertices[:, 2] > 60.0) & (vertices[:, 2] < 95.0)
        & (np.abs(vertices[:, 0]) < 12.0) & (np.abs(vertices[:, 1]) < 12.0)
    )
    vertices = vertices[visible]
    if len(vertices) < count:
        raise ValueError(f"Mesh has only {len(vertices)} usable vertices; {count} required")
    selected = vertices[rng.choice(len(vertices), count, replace=False)]
    selected = selected[np.argsort(selected[:, 0])]
    return selected


def generate_scene(seed, deformation_mm, frames=6, static_points=360, moving_points=240, mesh_path=None):
    rng = np.random.default_rng(seed)
    count = static_points + moving_points
    if mesh_path is None:
        canonical = np.column_stack([
            rng.uniform(-28.0, 28.0, count),
            rng.uniform(-20.0, 20.0, count),
            rng.uniform(55.0, 95.0, count),
        ])
    else:
        canonical = load_mesh_points(mesh_path, rng, count, static_points)
    phase = rng.uniform(0.0, 2.0 * np.pi, count)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    direction[:static_points] = 0.0
    times = np.arange(frames, dtype=float)
    trajectory = np.empty((frames, count, 3))
    for index, time in enumerate(times):
        displacement = deformation_mm * np.sin(1.25 * time + phase)[:, None] * direction
        trajectory[index] = canonical + displacement
    centers = np.column_stack([
        4.0 * times,
        np.zeros(frames),
        np.zeros(frames),
    ])
    rotations = np.stack([rotation_y(0.025 * t) @ rotation_x(0.012 * np.sin(0.5 * t)) for t in times])
    poses = np.stack([make_pose(rotations[i], centers[i]) for i in range(frames)])
    intrinsic = np.array([[420.0, 0.0, 320.0], [0.0, 420.0, 240.0], [0.0, 0.0, 1.0]])
    observations = np.stack([project(trajectory[i], poses[i:i + 1], intrinsic)[0] for i in range(frames)])
    observations += rng.normal(0.0, 0.35, observations.shape)
    return {
        "canonical": canonical,
        "trajectory": trajectory,
        "poses": poses,
        "observations": observations,
        "intrinsic": intrinsic,
        "static_mask": np.arange(count) < static_points,
        "baseline_mm": 4.0,
    }


def estimate_pose(observations, intrinsic, baseline_mm):
    poses = [np.eye(4)]
    rotation_errors = []
    direction_errors = []
    for index in range(len(observations) - 1):
        essential, _ = cv2.findEssentialMat(
            observations[index], observations[index + 1], intrinsic,
            method=cv2.RANSAC, prob=0.999, threshold=0.8,
        )
        _, rotation, translation, _ = cv2.recoverPose(
            essential, observations[index], observations[index + 1], intrinsic,
        )
        relative = np.eye(4)
        relative[:3, :3] = rotation
        relative[:3, 3] = translation[:, 0] * baseline_mm
        poses.append(poses[-1] @ np.linalg.inv(relative))
    return np.stack(poses)


def relative_pose_errors(estimated, reference):
    rotation_errors = []
    direction_errors = []
    for index in range(len(reference) - 1):
        estimated_relative = np.linalg.inv(estimated[index + 1]) @ estimated[index]
        reference_relative = np.linalg.inv(reference[index + 1]) @ reference[index]
        rotation_delta = estimated_relative[:3, :3].T @ reference_relative[:3, :3]
        angle = np.arccos(np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0))
        rotation_errors.append(np.degrees(angle))
        estimated_translation = estimated_relative[:3, 3]
        reference_translation = reference_relative[:3, 3]
        cosine = np.dot(estimated_translation, reference_translation) / (
            np.linalg.norm(estimated_translation) * np.linalg.norm(reference_translation)
        )
        direction_errors.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return float(np.mean(rotation_errors)), float(np.mean(direction_errors))


def projection_matrices(poses, intrinsic):
    matrices = []
    for pose in poses:
        camera = world_to_camera(pose)
        matrices.append((intrinsic @ camera[:3], camera[:3, :3], camera[:3, 3]))
    return matrices


def triangulate_static(observations, poses, intrinsic):
    matrices = projection_matrices(poses, intrinsic)
    points = []
    for point_index in range(observations.shape[1]):
        rows = []
        for frame_index, (projection, _, _) in enumerate(matrices):
            x, y = observations[frame_index, point_index]
            rows.append(x * projection[2] - projection[0])
            rows.append(y * projection[2] - projection[1])
        _, _, vt = np.linalg.svd(np.stack(rows))
        homogeneous = vt[-1]
        points.append(homogeneous[:3] / homogeneous[3])
    return np.stack(points)


def triangulate_dynamic(observations, poses, intrinsic, static_mask):
    matrices = projection_matrices(poses, intrinsic)
    midpoint = (len(poses) - 1) / 2.0
    times = np.arange(len(poses)) - midpoint
    normalized = observations.copy()
    normalized[:, :, 0] = (normalized[:, :, 0] - intrinsic[0, 2]) / intrinsic[0, 0]
    normalized[:, :, 1] = (normalized[:, :, 1] - intrinsic[1, 2]) / intrinsic[1, 1]
    initial = triangulate_static(observations, poses, intrinsic)
    canonical = []
    velocity = []
    for point_index in range(observations.shape[1]):
        if static_mask[point_index]:
            canonical.append(initial[point_index])
            velocity.append(np.zeros(3))
            continue

        def residual(parameters):
            points = parameters[:3] + times[:, None] * parameters[3:]
            residuals = []
            for frame_index, (_, rotation, translation) in enumerate(matrices):
                camera = rotation @ points[frame_index] + translation
                if camera[2] <= 0.1:
                    residuals.extend([10.0, 10.0])
                else:
                    residuals.extend(camera[:2] / camera[2] - normalized[frame_index, point_index])
            residuals.extend(0.0005 * (parameters[:3] - initial[point_index]))
            residuals.extend(0.0001 * parameters[3:])
            return np.array(residuals)

        solution = least_squares(
            residual, np.concatenate([initial[point_index], np.zeros(3)]),
            loss="soft_l1", f_scale=0.002, max_nfev=80,
        ).x
        canonical.append(solution[:3])
        velocity.append(solution[3:])
    return np.stack(canonical), np.stack(velocity)


def sim3_alignment(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (target - target_mean).T @ (source - source_mean) / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = np.trace(np.diag(singular) @ correction) / np.mean(np.sum((source - source_mean) ** 2, axis=1))
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def apply_sim3(points, alignment):
    scale, rotation, translation = alignment
    return (scale * rotation @ points.T).T + translation


def evaluate_reconstruction(scene, estimated_poses, dynamic):
    observations = scene["observations"]
    intrinsic = scene["intrinsic"]
    midpoint = len(observations) // 2
    reference = (scene["trajectory"][midpoint - 1] + scene["trajectory"][midpoint]) / 2.0
    if dynamic:
        canonical, velocity = triangulate_dynamic(observations, estimated_poses, intrinsic, scene["static_mask"])
    else:
        canonical = triangulate_static(observations, estimated_poses, intrinsic)
        velocity = np.zeros_like(canonical)
    alignment = sim3_alignment(canonical[scene["static_mask"]], reference[scene["static_mask"]])
    aligned = apply_sim3(canonical, alignment)
    shape_rmse = np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1)))
    camera_alignment = sim3_alignment(estimated_poses[:, :3, 3], scene["poses"][:, :3, 3])
    aligned_centers = apply_sim3(estimated_poses[:, :3, 3], camera_alignment)
    ate = np.sqrt(np.mean(np.sum((aligned_centers - scene["poses"][:, :3, 3]) ** 2, axis=1)))
    rotation_error, direction_error = relative_pose_errors(estimated_poses, scene["poses"])
    if dynamic:
        scale, rotation, _ = alignment
        aligned_velocity = (scale * rotation @ velocity.T).T
        reference_velocity = (scene["trajectory"][midpoint + 1] - scene["trajectory"][midpoint - 2]) / 3.0
        motion_epe = np.mean(np.linalg.norm(aligned_velocity - reference_velocity, axis=1))
    else:
        motion_epe = float("nan")
    return {
        "rotation_deg": rotation_error,
        "translation_direction_deg": direction_error,
        "ate_mm": ate,
        "shape_rmse_mm": shape_rmse,
        "motion_epe_mm_per_frame": motion_epe,
    }


def run_trial(seed, deformation_mm, mesh_path=None):
    scene = generate_scene(seed, deformation_mm, mesh_path=mesh_path)
    estimated_poses = estimate_pose(scene["observations"], scene["intrinsic"], scene["baseline_mm"])
    results = []
    if deformation_mm == 0.0:
        results.append({"experiment": "E1_static_rigid", "deformation_mm": 0.0, **evaluate_reconstruction(scene, estimated_poses, False)})
    else:
        results.append({"experiment": "E2_dynamic_rigid", "deformation_mm": deformation_mm, **evaluate_reconstruction(scene, estimated_poses, False)})
        results.append({"experiment": "E3_dynamic_gt_pose", "deformation_mm": deformation_mm, **evaluate_reconstruction(scene, scene["poses"], True)})
        results.append({"experiment": "E4_dynamic_estimated_pose", "deformation_mm": deformation_mm, **evaluate_reconstruction(scene, estimated_poses, True)})
    return results


def summarize(rows):
    groups = sorted({(row["experiment"], row["deformation_mm"]) for row in rows})
    metrics = ["rotation_deg", "translation_direction_deg", "ate_mm", "shape_rmse_mm", "motion_epe_mm_per_frame"]
    summary = []
    for experiment, deformation in groups:
        selected = [row for row in rows if row["experiment"] == experiment and row["deformation_mm"] == deformation]
        item = {"experiment": experiment, "deformation_mm": deformation, "trials": len(selected)}
        for metric in metrics:
            values = np.array([row[metric] for row in selected], dtype=float)
            values = values[np.isfinite(values)]
            item[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            item[f"{metric}_std"] = float(values.std()) if len(values) else float("nan")
            item[f"{metric}_median"] = float(np.median(values)) if len(values) else float("nan")
            item[f"{metric}_q25"] = float(np.percentile(values, 25)) if len(values) else float("nan")
            item[f"{metric}_q75"] = float(np.percentile(values, 75)) if len(values) else float("nan")
        item["pose_failure_rate"] = float(np.mean([
            row["rotation_deg"] > 10.0 or row["translation_direction_deg"] > 30.0 for row in selected
        ]))
        item["shape_failure_rate"] = float(np.mean([row["shape_rmse_mm"] > 10.0 for row in selected]))
        summary.append(item)
    return summary


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary, output_dir):
    colors = {
        "E1_static_rigid": "#222222",
        "E2_dynamic_rigid": "#c44e52",
        "E3_dynamic_gt_pose": "#4c72b0",
        "E4_dynamic_estimated_pose": "#55a868",
    }
    labels = {
        "E1_static_rigid": "E1 static + rigid",
        "E2_dynamic_rigid": "E2 dynamic + rigid",
        "E3_dynamic_gt_pose": "E3 dynamic + GT pose",
        "E4_dynamic_estimated_pose": "E4 dynamic + estimated pose",
    }
    for metric, ylabel in (("shape_rmse_mm", "Shape RMSE (mm)"), ("ate_mm", "ATE after Sim(3) (mm)")):
        fig, axis = plt.subplots(figsize=(7.2, 4.4))
        for experiment in colors:
            selected = [row for row in summary if row["experiment"] == experiment]
            if not selected:
                continue
            x = [row["deformation_mm"] for row in selected]
            y = np.array([row[f"{metric}_median"] for row in selected])
            q25 = np.array([row[f"{metric}_q25"] for row in selected])
            q75 = np.array([row[f"{metric}_q75"] for row in selected])
            axis.errorbar(x, y, yerr=np.stack([y - q25, q75 - y]), marker="o", capsize=3, label=labels[experiment], color=colors[experiment])
        axis.set_xlabel("Deformation amplitude (mm)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"{metric}.pdf")
        fig.savefig(output_dir / f"{metric}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--output", type=Path, default=Path("results/validation_v0"))
    parser.add_argument("--mesh", type=Path)
    args = parser.parse_args()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    amplitudes = [0.0, 0.5, 1.0, 2.0, 4.0]
    rows = []
    for trial in range(args.trials):
        for amplitude in amplitudes:
            rows.extend(run_trial(args.seed + trial, amplitude, mesh_path=args.mesh))
    summary = summarize(rows)
    save_csv(output_dir / "raw_metrics.csv", rows)
    save_csv(output_dir / "summary_metrics.csv", summary)
    plot_summary(summary, output_dir)
    metadata = {
        "seed": args.seed,
        "trials": args.trials,
        "deformation_amplitudes_mm": amplitudes,
        "geometry": "C3VDv2 c1_descending OBJ" if args.mesh else "synthetic random point cloud",
        "mesh_path": str(args.mesh.resolve()) if args.mesh else None,
        "frames": 6,
        "static_points": 360,
        "moving_points": 240,
        "pixel_noise_std": 0.35,
        "baseline_mm": 4.0,
        "dynamic_model": "per-point constant velocity over a six-frame window; static points use rigid triangulation",
        "motion_mask": "oracle static/dynamic mask in E3 and E4 to isolate pose and geometry from segmentation errors",
        "evaluation": "shape Sim(3) alignment uses static points only; trajectory uses all camera centers; rotation and translation-direction errors are evaluated without alignment",
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
