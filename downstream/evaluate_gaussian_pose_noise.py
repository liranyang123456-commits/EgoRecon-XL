import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deformation_utils import deform_points
from validate_gaussian_motion import GaussianScene, evaluate, load_sequence


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def perturb_poses(poses, translation_mm, rotation_deg, seed):
    rng = np.random.default_rng(seed)
    perturbed = poses.copy()
    for index in range(len(poses)):
        perturbed[index, :3, 3] += rng.normal(0.0, translation_mm, 3)
        rotation = rotation_y(rng.normal(0.0, np.deg2rad(rotation_deg))) @ rotation_x(rng.normal(0.0, np.deg2rad(rotation_deg)))
        perturbed[index, :3, :3] = perturbed[index, :3, :3] @ rotation
    return perturbed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=["static", "gt_motion"], required=True)
    parser.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--noise-deg", type=float, default=0.25)
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    job, images, depths, poses, intrinsic, rest = load_sequence(args.sequence)
    rng = np.random.default_rng(20261112)
    model = GaussianScene(rest[rng.choice(len(rest), min(args.points, len(rest)), replace=False)], device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    tissue = job["labels"]["tissue"]
    dynamic = args.mode == "gt_motion" and job["version"] not in {"camera_only", "static_static"}
    test_indices = sorted(set(range(2, job["frames"], 4)))
    results = []
    for noise in args.noise_mm:
        current_poses = perturb_poses(poses, noise, args.noise_deg, 20261112)
        mse, psnr, depth_error = evaluate(
            model, model.centers.detach(), images[test_indices], depths[test_indices], current_poses[test_indices],
            intrinsic, tissue, dynamic, device,
        )
        results.append({"translation_noise_mm": noise, "rotation_noise_deg": args.noise_deg, "test_mse": mse, "test_psnr_db": psnr, "test_depth_rmse_mm": depth_error})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
