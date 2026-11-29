# -*- coding: utf-8 -*-
"""Ego-motion 横评：MonST3R（CVPR'25 highlight，动态场景位姿）在 13 序列基准上。

协议与 run_vggt_bench.py / run_omega_bench.py 完全一致：
RPE-t(mm)/RPE-r(deg)/ATE-Sim3(mm)/静止相机虚假运动。
MonST3R 官方 demo 默认参数（swinstride-5 图、niter=300、temporal_smoothing=0.01、
flow_loss_weight=0.01 等）。输出 /data/egorecon/sota/egomotion_monst3r_report.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

BENCH = Path("/data/egorecon/sota/sota_benchmark")
OUT = Path("/data/egorecon/sota/egomotion_monst3r_report.json")
WEIGHTS = "/data/egorecon/sota/monst3r_weights"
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


def run_monst3r(model, frame_paths):
    """官方 demo 默认流程 → [N,4,4] c2w。"""
    from dust3r.inference import inference
    from dust3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

    imgs = load_images([str(p) for p in frame_paths], size=512)
    sg = "swinstride-5-noncyclic"
    pairs = make_pairs(imgs, scene_graph=sg, prefilter=None, symmetrize=True)
    output = inference(pairs, model, "cuda", batch_size=2)
    scene = global_aligner(output, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer,
                           verbose=False, shared_focal=True, temporal_smoothing_weight=0.01,
                           translation_weight=1.0, flow_loss_weight=0.01,
                           flow_loss_start_epoch=0.1, flow_loss_thre=25,
                           use_self_mask=True, num_total_iter=300, empty_cache=len(frame_paths) > 72)
    scene.compute_global_alignment(init="mst", niter=300, schedule="linear", lr=0.01)
    traj = scene.get_tum_poses()
    if isinstance(traj, (list, tuple)):  # save_tum_poses 的返回约定：traj[0] 才是位姿数组
        traj = traj[0]
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 7:  # TUM 行: tx ty tz qx qy qz qw
        qs = arr[:, 3:]
        ts = arr[:, :3]
        qn = qs / np.linalg.norm(qs, axis=1, keepdims=True)
        w, x, y, z = qn[:, 3], qn[:, 0], qn[:, 1], qn[:, 2]  # TUM 四元数 (x,y,z,w)
        Rs = np.stack([
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ], 1)
        poses = np.tile(np.eye(4), (len(arr), 1, 1))
        poses[:, :3, :3] = Rs
        poses[:, :3, 3] = ts
    else:
        poses = arr.reshape(-1, 4, 4)
    return poses  # [N,4,4] c2w


def main():
    sys.path.insert(0, "/data/egorecon/sota/MonST3R")
    os.chdir("/data/egorecon/sota/MonST3R")  # 其内部用相对路径引用 third_party 权重
    ckpts = sorted(Path(WEIGHTS).glob("*.pth")) + sorted(Path(WEIGHTS).glob("*.pt"))
    ckpt = str(ckpts[0]) if ckpts else WEIGHTS  # safetensors 目录布局，from_pretrained 直接吃目录
    from dust3r.model import AsymmetricCroCo3DStereo

    model = AsymmetricCroCo3DStereo.from_pretrained(ckpt).cuda().eval()

    report = {}
    for seq_dir in sorted(BENCH.iterdir()):
        name = seq_dir.name
        scene, _, version = name.partition("__")
        frames = sorted((seq_dir / "images_train").glob("*.png"))
        frame_ids = [int(f.stem) // 16 for f in frames]
        gt = gt_chain(scene, version, 10**6)
        gt_sub = gt[frame_ids]
        try:
            ms = run_monst3r(model, frames)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(name, "OOM，跳过", flush=True)
            continue
        entry = {"monst3r": dict(zip(("rpe_t", "rpe_r"), rpe(gt_sub, ms)))}
        entry["monst3r"]["ate_sim3"] = umeyama_sim3_ate(gt_sub[:, :3, 3], ms[:, :3, 3])
        if name in STATIC_CAMERA or version == "tissue_only":
            entry["monst3r"]["spurious_t"] = float(np.linalg.norm(np.diff(ms[:, :3, 3], axis=0), axis=1).mean())
        report[name] = entry
        print(name, json.dumps(entry), flush=True)
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(report, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
