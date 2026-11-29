# -*- coding: utf-8 -*-
"""Ego-motion 横评：VGGT-1B vs EgoRecon-XL 在 13 序列基准上。

VGGT: 逐序列前向（28 帧对齐子集），camera_pose[w2c OpenCV]。
统一指标（与 GT 同基准同协议）:
  RPE-t(mm)/RPE-r(deg)  逐对相对位姿误差（规范无关）
  ATE-Sim3(mm)          Umeyama 对齐后轨迹误差（规范+尺度无关）
  静止相机虚假运动(mm)   tissue_only/static 序列上逐对|Δt|均值（应≈0）
输出 /data/egorecon/sota/egomotion_report.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

BENCH = Path("/data/egorecon/sota/sota_benchmark")
OURS = Path("/data/egorecon/sota/xl_predictions_v3")
OUT = Path("/data/egorecon/sota/egomotion_report.json")
STATIC_CAMERA = {"core_bending_lateral_0.5mm__tissue_only", "static_relative__static_static"}


def umeyama_sim3_ate(gt_t, pred_t):
    mx, my = gt_t.mean(0), pred_t.mean(0)
    cov = (gt_t - mx).T @ (pred_t - my) / len(gt_t)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = ((pred_t - my) ** 2).sum() / len(pred_t)
    s = (D * S).sum() / max(var, 1e-9)
    aligned = (s * R @ (pred_t - my).T).T + mx
    return float(np.sqrt(((gt_t - aligned) ** 2).sum(1).mean()))


def rpe(T_gt, T_pr):
    ts, rs = [], []
    for k in range(min(len(T_gt), len(T_pr)) - 1):
        D = np.linalg.inv(np.linalg.inv(T_gt[k]) @ T_gt[k + 1]) @ (np.linalg.inv(T_pr[k]) @ T_pr[k + 1])
        ts.append(np.linalg.norm(D[:3, 3]))
        rs.append(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
    return float(np.mean(ts)), float(np.mean(rs))


def gt_chain(scene, version, n):
    pairdir = Path(f"/data/egorecon/data/training_pairs/expanded_v2_stride16/{scene}/{version}")
    files = sorted(pairdir.glob("*.npz"))
    T = [np.eye(4)]
    for f in files[: n - 1]:
        T.append(T[-1] @ np.linalg.inv(np.load(f)["T_relative"]))
    return np.stack(T)


def run_vggt(model, images_list):
    """images_list: [N,H,W,3] float 0-255。返回 [N,4,4] c2w。"""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    import torch.nn.functional as TF
    images = torch.as_tensor(np.stack(images_list), dtype=torch.float32).cuda() / 255.0
    images = images.permute(0, 3, 1, 2)[None]  # [1,S,3,H,W]
    # DINOv2 patch=14: 256x320 -> 252x322（位姿与分辨率无关）
    images = TF.interpolate(images.flatten(0, 1), size=(252, 322), mode="bilinear", align_corners=False).unflatten(0, (1, -1))
    with torch.no_grad():
        pred = model(images)
    pose = pred["pose_enc"]  # [B,S,14]
    extri, _ = pose_encoding_to_extri_intri(pose, images.shape[-2:])
    w2c = extri[0].cpu().numpy()  # [S,3,4] w2c
    w2c = np.concatenate([w2c, np.tile(np.eye(4)[3:], (len(w2c), 1, 1))], axis=1)
    return np.linalg.inv(w2c)


def main():
    sys.path.insert(0, "/data/egorecon/sota/VGGT")
    from vggt.models.vggt import VGGT

    model = VGGT()
    state = torch.load("/data/egorecon/sota/vggt_weights/model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model = model.cuda().eval()
    from PIL import Image

    report = {}
    for seq_dir in sorted(BENCH.iterdir()):
        name = seq_dir.name
        scene, _, version = name.partition("__")
        frames = sorted((seq_dir / "images_train").glob("*.png"))
        frame_ids = [int(f.stem) // 16 for f in frames]
        imgs = [np.array(Image.open(f)) for f in frames]
        gt = gt_chain(scene, version, 10**6)
        gt_sub = gt[frame_ids]
        vg = run_vggt(model, imgs)
        entry = {"vggt": dict(zip(("rpe_t", "rpe_r"), rpe(gt_sub, vg)))}
        entry["vggt"]["ate_sim3"] = umeyama_sim3_ate(gt_sub[:, :3, 3], vg[:, :3, 3])
        if name in STATIC_CAMERA or version == "tissue_only":
            entry["vggt"]["spurious_t"] = float(np.linalg.norm(np.diff(vg[:, :3, 3], axis=0), axis=1).mean())
        ours_path = OURS / name / "pred_poses.npy"
        if ours_path.exists():
            T = np.load(ours_path)[::2][: len(frame_ids)]
            entry["ours"] = dict(zip(("rpe_t", "rpe_r"), rpe(gt_sub, T)))
            entry["ours"]["ate_sim3"] = umeyama_sim3_ate(gt_sub[:, :3, 3], T[:, :3, 3])
            if name in STATIC_CAMERA or version == "tissue_only":
                entry["ours"]["spurious_t"] = float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).mean())
        report[name] = entry
        print(name, json.dumps(entry), flush=True)
    OUT.write_text(json.dumps(report, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
