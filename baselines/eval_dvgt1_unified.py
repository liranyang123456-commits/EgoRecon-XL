"""Unified audited DVGT-1 evaluation across matched13, new40, and native100.

Follows DVGT-1 official preprocessing (load_fn crop mode, target width 512,
height rounded to multiple of 16, BICUBIC, [0,1]) and official C2W output
convention (ego_n_to_ego_0 from decode_pose(..., pose_encoding_type='absT_quaR'),
as documented in dvgt/evaluation/metrics/auc_pose_metrics.py:157).

Uses the exact frozen manifests, nine-frame windowing, tail-pair ownership,
SO(3) projection, and summary functions from independent_validation_20261121.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from torchvision import transforms as TF

VAL_DIR = Path("/data/egorecon/workspace/experiments/independent_validation_20261121")
sys.path.insert(0, str(VAL_DIR))
from evaluate_pose_manifest import (  # noqa: E402
    angles,
    load_sequence,
    sha256,
    so3,
    summarize,
    validate_manifest,
    write_json,
)
from evaluate_external_native_pose import relative_from_w2c, score_rotation_only  # noqa: E402
from native_cycle_core import plan_windows  # noqa: E402

DVGT_REPO = Path("/data/egorecon/sota/dvgt")
DVGT_CKPT = DVGT_REPO / "ckpt/dvgt1.pt"
OUT_ROOT = Path("/data/egorecon/workspace/experiments/dvgt1_matched_20261122")


def preprocess_pil_list(pil_images: list[Image.Image], target_size: int = 512) -> torch.Tensor:
    """Exact official DVGT load_fn.py crop mode -> (1, T, 1, 3, H, W) in [0, 1]."""
    to_tensor = TF.ToTensor()
    tensors = []
    for img in pil_images:
        img = img.convert("RGB")
        w, h = img.size
        new_w = target_size
        new_h = round(h * (new_w / w) / 16) * 16
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        t = to_tensor(img)
        if new_h > target_size:
            y0 = (new_h - target_size) // 2
            t = t[:, y0 : y0 + target_size, :]
        tensors.append(t)
    x = torch.stack(tensors, dim=0)  # (T, 3, H, W)
    if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid preprocessed tensor values")
    return x.unsqueeze(0).unsqueeze(2)  # (1, T, 1, 3, H, W)


def umeyama_sim3_ate(gt_t: np.ndarray, pred_t: np.ndarray) -> float | None:
    gt_t = np.asarray(gt_t, dtype=np.float64)
    pred_t = np.asarray(pred_t, dtype=np.float64)
    if np.linalg.norm(gt_t - gt_t.mean(0)) < 1e-8 or np.linalg.norm(pred_t - pred_t.mean(0)) < 1e-8:
        return None
    mx, my = gt_t.mean(0), pred_t.mean(0)
    cov = (gt_t - mx).T @ (pred_t - my) / len(gt_t)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var = ((pred_t - my) ** 2).sum() / len(pred_t)
    if var < 1e-12:
        return None
    s = (D * np.diag(S)).sum() / var
    aligned = (s * (R @ (pred_t - my).T)).T + mx
    return float(np.sqrt(((gt_t - aligned) ** 2).sum(axis=1).mean()))


def run_dvgt_window(model, decode_pose, pil_images: list[Image.Image], device: torch.device) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Run DVGT-1 on T images; return (c2w (T,4,4), w2c (T,4,4), processed_shape)."""
    x = preprocess_pil_list(pil_images).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(x)
    enc = pred["absolute_ego_pose_enc"]
    ego_n_to_0, _ = decode_pose(enc.float(), pose_encoding_type="absT_quaR")
    P = ego_n_to_0.detach().cpu().numpy().astype(np.float64)
    if P.ndim == 5:
        c2w = P[0, :, 0]
    elif P.ndim == 4:
        c2w = P[0]
    else:
        raise ValueError(f"Unexpected decoded pose shape {P.shape}")
    if c2w.shape != (len(pil_images), 4, 4) or not np.isfinite(c2w).all():
        raise ValueError(f"Invalid DVGT C2W output shape/values: {c2w.shape}")
    w2c = np.linalg.inv(c2w)
    shape = list(x.shape)
    del x, pred, enc, ego_n_to_0
    return c2w, w2c, shape


def eval_matched13(model, decode_pose, device, provenance_base):
    dest = OUT_ROOT / "matched13"
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("/data/egorecon/sota/matched_pose_20261120/manifest.json")
    split_path = Path("/data/egorecon/sota/matched_pose_20261120/split_audit.json")
    manifest = json.loads(manifest_path.read_text())
    split_audit = json.loads(split_path.read_text()) if split_path.exists() else {}
    t0 = time.time()
    rows = {}
    for sid, rec in sorted(manifest.items()):
        frames = rec["frames"]
        paths = [Path(f["path"]) for f in frames]
        assert len(paths) == 24, f"{sid}: expected 24 frames, got {len(paths)}"
        for p, f in zip(paths, frames):
            assert sha256(p) == f["sha256"], f"SHA mismatch on {p}"
            assert int(p.stem) == f["id"] and abs(f["id"] / 30.0 - f["timestamp_seconds"]) < 1e-8
        pils = [Image.open(p) for p in paths]
        c2w, w2c, shape = run_dvgt_window(model, decode_pose, pils, device)
        np.save(dest / f"{sid}_c2w.npy", c2w)
        np.save(dest / f"{sid}_w2c.npy", w2c)

        gt_c2w = np.asarray(rec["gt_c2w"], dtype=np.float64)
        rel = relative_from_w2c(w2c)
        row = score_rotation_only(gt_c2w, rel)
        # Cross-verify geodesic angles with scipy Rotation
        truth_rel = np.linalg.inv(gt_c2w[1:]) @ gt_c2w[:-1]
        err_scipy = np.degrees(
            Rotation.from_matrix(
                so3(truth_rel[:, :3, :3]).transpose(0, 2, 1) @ so3(rel[:, :3, :3])
            ).magnitude()
        )
        max_diff = float(np.max(np.abs(np.asarray(row["pair_rotation_error"]) - err_scipy)))
        assert max_diff < 1e-5, f"SciPy cross-check failed: {max_diff}"

        ate = umeyama_sim3_ate(gt_c2w[:, :3, 3], c2w[:, :3, 3])
        row.update(
            status="complete",
            ate_sim3_mm=ate,
            ate_undefined_reason=None if ate is not None else "zero_reference_or_predicted_translation",
            processed_shape=shape,
            scipy_crosscheck_max_deg=max_diff,
            split=split_audit.get(sid),
        )
        rows[sid] = row
        print(f"[matched13] {sid}: rpe_r={row['rpe_r']:.4f} deg, mag_ratio={row['rotation_ratio']}, ate={ate}", flush=True)
        torch.cuda.empty_cache()

    coupled = [k for k in rows if k.endswith("__both")]
    control = [k for k in rows if not k.endswith("__both")]
    held3 = [k for k in coupled if split_audit.get(k) == "test"]
    summary = {
        "coupled9_mean_rpe_r": float(np.mean([rows[k]["rpe_r"] for k in coupled])),
        "coupled9_median_rpe_r": float(np.median([rows[k]["rpe_r"] for k in coupled])),
        "control4_mean_rpe_r": float(np.mean([rows[k]["rpe_r"] for k in control])),
        "heldout3_mean_rpe_r": float(np.mean([rows[k]["rpe_r"] for k in held3])) if held3 else None,
        "heldout3_mean_ate_mm": float(np.mean([rows[k]["ate_sim3_mm"] for k in held3 if rows[k]["ate_sim3_mm"] is not None])) if held3 else None,
        "all13_mean_rpe_r": float(np.mean([rows[k]["rpe_r"] for k in rows])),
        "heldout3_keys": held3,
        "n_complete": len(rows),
    }
    prov = {**provenance_base, "benchmark": "matched13", "manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path), "context_frames": 24}
    write_json(dest / "results.json", {"status": "complete", "provenance": prov, "summary": summary, "sequences": rows, "elapsed_seconds": time.time() - t0})
    print("[matched13] SUMMARY:", json.dumps(summary, indent=2), flush=True)


def eval_native_manifest(model, decode_pose, device, provenance_base, tag: str, manifest_path: Path):
    dest = OUT_ROOT / tag
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    records = validate_manifest(manifest)
    prov = {
        **provenance_base,
        "benchmark": tag,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "context_frames": 9,
        "window_policy": "all_nonoverlap8_plus_tail",
        "translation_policy": "withheld: uncalibrated scale and independent nine-frame window gauges",
    }
    write_json(dest / "provenance.json", prov)
    rows = {}
    verified_records = {}
    t0 = time.time()
    for idx_s, (sid, record) in enumerate(records.items(), 1):
        rgb, gt, K, verified = load_sequence(record)
        pils = [Image.fromarray(im) for im in rgb]
        windows, coverage = plan_windows(len(rgb) - 1, 8, "all_nonoverlap8_plus_tail")
        relative = np.full((len(rgb) - 1, 4, 4), np.nan, dtype=np.float64)
        journal = []
        for win in windows:
            ids = win["pair_indices"]
            frame_ids = ids + [ids[-1] + 1]
            c2w, w2c, shape = run_dvgt_window(model, decode_pose, [pils[i] for i in frame_ids], device)
            transforms = relative_from_w2c(w2c)
            assert len(transforms) == len(ids)
            for local, pair_idx in enumerate(ids):
                if pair_idx in win["owned_pair_indices"]:
                    relative[pair_idx] = transforms[local]
            journal.append({
                "frame_indices": frame_ids,
                "owned_pairs": win["owned_pair_indices"],
                "source_frame_ids": [record["frame_ids"][i] for i in frame_ids],
                "timestamps_seconds": [record["timestamps_seconds"][i] for i in frame_ids],
                "processed_shape": shape,
                "c2w": c2w.tolist(),
                "relative": transforms.tolist(),
            })
        row = score_rotation_only(gt, relative)
        # Cross-verify geodesic angles with scipy Rotation
        truth_rel = np.linalg.inv(gt[1:]) @ gt[:-1]
        err_scipy = np.degrees(
            Rotation.from_matrix(
                so3(truth_rel[:, :3, :3]).transpose(0, 2, 1) @ so3(relative[:, :3, :3])
            ).magnitude()
        )
        max_diff = float(np.max(np.abs(np.asarray(row["pair_rotation_error"]) - err_scipy)))
        assert max_diff < 1e-5, f"SciPy cross-check failed on {sid}: {max_diff}"

        row.update(
            status="complete",
            translation_units="arbitrary; metrics withheld",
            coverage=coverage,
            identity_rpe_r=float(np.mean(row["pair_gt_rotation"])),
            scipy_crosscheck_max_deg=max_diff,
        )
        fname = hashlib.sha256(sid.encode()).hexdigest()[:16]
        np.savez_compressed(dest / f"{fname}_poses.npz", relative=relative)
        write_json(dest / f"{fname}_windows.json", {"sequence_id": sid, "windows": journal})
        row["pose_file"] = f"{fname}_poses.npz"
        row["windows_file"] = f"{fname}_windows.json"
        rows[sid] = row
        verified_records[sid] = verified
        if idx_s % 10 == 0 or idx_s == len(records) or idx_s <= 3:
            print(f"[{tag}] {idx_s}/{len(records)} {sid}: rpe_r={row['rpe_r']:.4f} deg, mag_ratio={row['rotation_ratio']}", flush=True)
        torch.cuda.empty_cache()

    groups = summarize(rows, records)
    # Extra summaries: equal-program weighting & 32 matched tissue intervention delta (if native100)
    extra = {}
    if tag == "native100":
        # Equal weighting across exact moving full-trajectory groups (same as tab:nativefull Prog.)
        prog_groups = {}
        for sid, rec in records.items():
            if rows[sid]["rotation_ratio"] is not None:
                gkey = rec.get("gt_camera_trace_sha256")
                prog_groups.setdefault(gkey, []).append(rows[sid]["rpe_r"])
        extra["moving_full_trajectory_group_count"] = len(prog_groups)
        extra["equal_program_mean_rpe_r"] = float(np.mean([np.mean(v) for v in prog_groups.values()]))
        # 32 matched camera-only vs coupled pairs
        cam_by_scene = {rec["scene_id"]: sid for sid, rec in records.items() if rec["version"] == "camera_only"}
        deltas, cam_scores, cpl_scores = [], [], []
        worsened, improved, tied = 0, 0, 0
        for sid, rec in records.items():
            if rec["version"] == "both" and rec["scene_id"] in cam_by_scene:
                csid = cam_by_scene[rec["scene_id"]]
                c_err = rows[csid]["rpe_r"]
                b_err = rows[sid]["rpe_r"]
                d = b_err - c_err
                cam_scores.append(c_err)
                cpl_scores.append(b_err)
                deltas.append(d)
                if abs(d) < 1e-12:
                    tied += 1
                elif d > 0:
                    worsened += 1
                else:
                    improved += 1
        extra["matched_tissue_pairs"] = len(deltas)
        extra["matched_cam_only_mean"] = float(np.mean(cam_scores))
        extra["matched_coupled_mean"] = float(np.mean(cpl_scores))
        extra["matched_delta_mean"] = float(np.mean(deltas))
        extra["matched_worsened"] = worsened
        extra["matched_improved"] = improved
        extra["matched_tied"] = tied
    elif tag == "new40":
        for region in ("descending", "sigmoid"):
            rkeys = [sid for sid, rec in records.items() if region in str(rec.get("mesh_id", "")).lower()]
            if rkeys:
                extra[f"{region}_mean_rpe_r"] = float(np.mean([rows[k]["rpe_r"] for k in rkeys]))
        for ver in ("both", "camera_only", "tissue_only"):
            vkeys = [sid for sid, rec in records.items() if rec["version"] == ver]
            extra[f"{ver}_mean_rpe_r"] = float(np.mean([rows[k]["rpe_r"] for k in vkeys]))
            extra[f"{ver}_n"] = len(vkeys)

    write_json(dest / "verified_manifest.json", {"sequences": verified_records})
    write_json(
        dest / "results.json",
        {
            "status": "complete",
            "provenance": prov,
            "groups": groups,
            "extra": extra,
            "sequences": rows,
            "elapsed_seconds": time.time() - t0,
        },
    )
    print(f"[{tag}] GROUPS:", json.dumps(groups, indent=2), flush=True)
    print(f"[{tag}] EXTRA:", json.dumps(extra, indent=2), flush=True)


def main():
    torch.manual_seed(20261122)
    np.random.seed(20261122)
    torch.set_num_threads(4)
    sys.path.insert(0, str(DVGT_REPO))
    os.chdir(DVGT_REPO)

    from dvgt.models.architectures.dvgt1 import DVGT1
    from dvgt.utils.pose_encoding import decode_pose

    device = torch.device("cuda")
    ckpt_sha = sha256(DVGT_CKPT)
    print(f"Loading DVGT-1 from {DVGT_CKPT} (sha256={ckpt_sha[:16]}...)", flush=True)
    model = DVGT1().to(device)
    state = torch.load(DVGT_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    print("DVGT-1 loaded cleanly (strict=True).", flush=True)

    provenance_base = {
        "method": "dvgt1",
        "checkpoint": str(DVGT_CKPT),
        "checkpoint_sha256": ckpt_sha,
        "precision": "bf16_forward_fp32_pose_decode",
        "seed": 20261122,
        "preprocessing": "official load_fn crop mode, width 512, height rounded to 16 (416 for 320x256), PIL BICUBIC, [0,1]",
        "camera_convention": "official OpenCV RDF C2W (ego_n_to_ego_0 from decode_pose absT_quaR); W2C = inv(C2W); relative = W2C_next @ inv(W2C_curr)",
        "runner_sha256": sha256(__file__),
        "torch_version": torch.__version__,
    }

    eval_matched13(model, decode_pose, device, provenance_base)
    eval_native_manifest(
        model, decode_pose, device, provenance_base,
        "new40",
        VAL_DIR / "new_mesh_eval_v3/pose_manifest.json",
    )
    eval_native_manifest(
        model, decode_pose, device, provenance_base,
        "native100",
        VAL_DIR / "full_native_external_manifest.json",
    )
    print("ALL_DVGT1_EVALS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
