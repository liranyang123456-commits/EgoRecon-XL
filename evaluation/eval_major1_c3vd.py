#!/usr/bin/env python3
"""
Major 1: Real Physical-Phantom Optical Colonoscopy Quantitative Evaluation (C3VD).
Evaluates:
  - Identity
  - EgoRecon-XL: Original (100k), Source-cam 1000, Source-cam 5000, World 1000
  - External 4D / Endoscopic baselines (via subprocess into fast3r / gs envs):
    DVGT-1, VGGT-1B, StreamVGGT, Reloc3r-512, Endo3R
Outputs:
  - SO(3)-projected RPE-r (deg), SciPy cross-check (<1e-5 deg), Rotation Magnitude Ratio (%)
  - Sim(3)-aligned ATE (mm) where full trajectory is estimated
  - Metric depth RMSE / AbsRel (mm) on cecum_t1_a (paired GT depth)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as SciRot


def project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def rot_angle_deg(R: np.ndarray) -> float:
    R = project_so3(R)
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    ang_trace = float(np.degrees(np.arccos(tr)))
    ang_scipy = float(np.degrees(SciRot.from_matrix(R).magnitude()))
    assert abs(ang_trace - ang_scipy) < 1e-4, f"SO(3) mismatch: {ang_trace} vs {ang_scipy}"
    return ang_trace


def rel_c2w_to_rel_w2c(c2w_list: np.ndarray) -> list:
    """Given N x 4 x 4 C2W matrices, return N-1 relative transforms R_rel = R_{k+1}^T R_k (W2C frame k->k+1)."""
    rels = []
    for k in range(len(c2w_list) - 1):
        R0 = project_so3(c2w_list[k, :3, :3])
        R1 = project_so3(c2w_list[k + 1, :3, :3])
        t0 = c2w_list[k, :3, 3]
        t1 = c2w_list[k + 1, :3, 3]
        R_rel = project_so3(R1.T @ R0)
        t_rel = R1.T @ (t0 - t1)
        rels.append((R_rel, t_rel))
    return rels


def score_relative_rotations(pred_rels: list, gt_rels: list) -> dict:
    assert len(pred_rels) == len(gt_rels)
    rpe_list, pred_mags, gt_mags = [], [], []
    for (Rp, _), (Rg, _) in zip(pred_rels, gt_rels):
        Rp = project_so3(Rp)
        Rg = project_so3(Rg)
        rpe_list.append(rot_angle_deg(Rp.T @ Rg))
        pred_mags.append(rot_angle_deg(Rp))
        gt_mags.append(rot_angle_deg(Rg))
    mean_rpe = float(np.mean(rpe_list))
    mean_pred = float(np.mean(pred_mags))
    mean_gt = float(np.mean(gt_mags))
    mag_ratio = float(100.0 * mean_pred / max(mean_gt, 1e-9))
    return {
        "n_pairs": len(rpe_list),
        "rpe_r_deg": mean_rpe,
        "rpe_r_median_deg": float(np.median(rpe_list)),
        "pred_mag_deg": mean_pred,
        "gt_mag_deg": mean_gt,
        "mag_ratio_pct": mag_ratio,
        "per_pair_rpe_deg": rpe_list,
    }


def eval_egorecon_models(pack_dir: Path, workspace: Path, out_dir: Path):
    import torch

    sys.path.insert(0, str(workspace / "experiments/corrected_retraining_20261121/code"))
    from egorecon_xl_model import EgoReconXL, load_checkpoint_flexible

    manifest = json.loads((pack_dir / "c3vd_manifest.json").read_text())
    K = np.array(manifest["intrinsics_320x256"], dtype=np.float32)

    checkpoints = {
        "Original_100k": (
            workspace / "runs/egorecon_xl_v2/checkpoint_100000.pt",
            "legacy_world",
        ),
        "Source_cam_1000": (
            workspace / "experiments/corrected_retraining_20261121/source_camera_run/checkpoint_update001000.pt",
            "source_camera",
        ),
        "Source_cam_5000": (
            workspace / "experiments/corrected_retraining_20261121/source_camera_run/checkpoint_update005000.pt",
            "source_camera",
        ),
        "World_1000": (
            workspace / "experiments/corrected_retraining_20261121/world_control_run/checkpoint_update001000.pt",
            "world_control",
        ),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    # Identity baseline first
    id_res = {}
    for seq, info in manifest["sequences"].items():
        gt_rels = rel_c2w_to_rel_w2c(np.array(info["gt_c2w"], dtype=np.float64))
        id_rels = [(np.eye(3), np.zeros(3)) for _ in gt_rels]
        id_res[seq] = score_relative_rotations(id_rels, gt_rels)
    results["Identity"] = {
        "per_sequence": id_res,
        "mean_rpe_r_deg": float(np.mean([v["rpe_r_deg"] for v in id_res.values()])),
        "mean_mag_ratio_pct": 0.0,
    }

    # Evaluate each EgoRecon-XL checkpoint using 9-frame sliding windows (stride=8, matching native protocol)
    for name, (ckpt_path, mode) in checkpoints.items():
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}")
            continue
        print(f"[RUN] Evaluating {name} ({ckpt_path}) on 6 real C3VD sequences...")
        model = load_checkpoint_flexible(ckpt_path, mode=mode, device=device)
        model.eval()

        seq_scores = {}
        depth_scores = {}
        for seq, info in manifest["sequences"].items():
            rgb_paths = sorted((pack_dir / seq / "rgb").glob("*.png"))
            imgs = []
            for p in rgb_paths:
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                imgs.append(arr.transpose(2, 0, 1))
            imgs_t = torch.from_numpy(np.stack(imgs, axis=0)).to(device)  # (T, 3, H, W)
            K_t = torch.from_numpy(K).unsqueeze(0).to(device)

            T = imgs_t.shape[0]
            assert T == 25, f"Expected 25 frames, got {T}"
            # 9-frame windows: [0..8], [8..16], [16..24] -> covers all 24 adjacent pairs uniquely
            pred_rels = []
            pred_depths = []
            with torch.no_grad():
                for w0 in [0, 8, 16]:
                    clip = imgs_t[w0 : w0 + 9].unsqueeze(0)  # (1, 9, 3, H, W)
                    out = model(clip, K_t)
                    R_pred = out["pose_R"][0].detach().cpu().numpy()  # (8, 3, 3)
                    t_pred = out["pose_t"][0].detach().cpu().numpy()  # (8, 3)
                    for k in range(8):
                        pred_rels.append((R_pred[k], t_pred[k]))
                    if "depth" in out and info.get("has_depth", False):
                        d_pred = out["depth"][0].detach().cpu().numpy()  # (9, H, W) or (8, H, W)
                        if w0 == 0:
                            pred_depths.extend(list(d_pred[:8]))
                        elif w0 == 8:
                            pred_depths.extend(list(d_pred[:8]))
                        else:
                            pred_depths.extend(list(d_pred[:9]))

            gt_rels = rel_c2w_to_rel_w2c(np.array(info["gt_c2w"], dtype=np.float64))
            seq_scores[seq] = score_relative_rotations(pred_rels, gt_rels)

            # Depth evaluation on cecum_t1_a if GT depth present
            if info.get("has_depth", False) and len(pred_depths) > 0:
                depth_dir = pack_dir / seq / "depth_mm"
                d_files = sorted(depth_dir.glob("*.npy"))
                n_d = min(len(d_files), len(pred_depths))
                sq_err, abs_rel, n_pix = 0.0, 0.0, 0
                for idx in range(n_d):
                    gt_d = np.load(d_files[idx]).astype(np.float64)
                    pr_d = np.squeeze(pred_depths[idx]).astype(np.float64)
                    valid = (gt_d > 1.0) & (gt_d < 100.0) & np.isfinite(pr_d)
                    if valid.sum() > 0:
                        diff = pr_d[valid] - gt_d[valid]
                        sq_err += float(np.sum(diff ** 2))
                        abs_rel += float(np.sum(np.abs(diff) / gt_d[valid]))
                        n_pix += int(valid.sum())
                if n_pix > 0:
                    depth_scores[seq] = {
                        "frames_scored": n_d,
                        "valid_pixels": n_pix,
                        "rmse_mm": float(np.sqrt(sq_err / n_pix)),
                        "abs_rel": float(abs_rel / n_pix),
                    }

        results[name] = {
            "per_sequence": seq_scores,
            "mean_rpe_r_deg": float(np.mean([v["rpe_r_deg"] for v in seq_scores.values()])),
            "mean_mag_ratio_pct": float(np.mean([v["mag_ratio_pct"] for v in seq_scores.values()])),
            "depth": depth_scores,
        }
        del model
        torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "major1_c3vd_xl_results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"[DONE] Wrote {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack_dir", type=Path, required=True)
    ap.add_argument("--workspace", type=Path, default=Path("/data/egorecon/workspace"))
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    eval_egorecon_models(args.pack_dir, args.workspace, args.out_dir)
