# -*- coding: utf-8 -*-
"""Ego-motion 横评：Reloc3r-512（CVPR'25，相对位姿回归）在 13 序列基准上。

双帧相对位姿 → 链式绝对轨迹；输出约定（pose2to1 方向）用 RPE 自检自动消歧
（两种链向取 RPE-r 小者，仅消歧方向约定，不改数值）。
协议与其余横评一致。输出 /data/egorecon/sota/egomotion_reloc3r_report.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF
from PIL import Image

BENCH = Path("/data/egorecon/sota/sota_benchmark")
OUT = Path("/data/egorecon/sota/egomotion_reloc3r_report.json")
CKPT = "/data/egorecon/sota/reloc3r_weights/Reloc3r-512.pth"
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


def load_view(path, size=512):
    """Reloc3r 输入约定：长边≤512 且 H/W 为 patch 16 的倍数、±0.5 归一化。"""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    w2, h2 = int(w * scale) // 16 * 16, int(h * scale) // 16 * 16
    img = img.resize((w2, h2), Image.BILINEAR)
    x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    return x.unsqueeze(0)


def main():
    sys.path.insert(0, "/data/egorecon/sota/Endo_FASt3r")
    os.chdir("/data/egorecon/sota/Endo_FASt3r")
    from reloc3r.reloc3r_relpose import Reloc3rRelpose, inference_relpose

    device = "cuda"
    model = Reloc3rRelpose(img_size=512).to(device)
    sd = torch.load(CKPT, map_location=device, weights_only=False)
    sd = sd["model"] if "model" in sd else sd  # 镜像版是裸 state_dict
    model.load_state_dict(sd, strict=False)
    model.eval()
    print("Reloc3r 加载完成")

    report = {}
    for seq_dir in sorted(BENCH.iterdir()):
        name = seq_dir.name
        scene, _, version = name.partition("__")
        frames = sorted((seq_dir / "images_train").glob("*.png"))
        frame_ids = [int(f.stem) // 16 for f in frames]
        gt = gt_chain(scene, version, 10**6)
        gt_sub = gt[frame_ids]

        rels = []
        with torch.no_grad():
            for a, b in zip(frames[:-1], frames[1:]):
                v1 = {"img": load_view(str(a)).to(device)}
                v2 = {"img": load_view(str(b)).to(device)}
                pose_dict, _ = model(v1, v2)  # 注意：返回 (pose_dict, feat)；仓库 inference_relpose 解包顺序有误
                p = pose_dict["pose"][0].float().cpu().numpy().reshape(4, 4)
                rels.append(p)

        def chain(inv):
            T = [np.eye(4)]
            for p in rels:
                T.append(T[-1] @ (np.linalg.inv(p) if inv else p))
            return np.stack(T)

        c0, c1 = chain(False), chain(True)  # 方向约定消歧
        cand = [rpe(gt_sub, c) for c in (c0, c1)]
        ms = (c0, c1)[int(np.argmin([c[1] for c in cand]))]

        entry = {"reloc3r": dict(zip(("rpe_t", "rpe_r"), rpe(gt_sub, ms)))}
        entry["reloc3r"]["ate_sim3"] = umeyama_sim3_ate(gt_sub[:, :3, 3], ms[:, :3, 3])
        if name in STATIC_CAMERA or version == "tissue_only":
            entry["reloc3r"]["spurious_t"] = float(np.linalg.norm(np.diff(ms[:, :3, 3], axis=0), axis=1).mean())
        report[name] = entry
        print(name, json.dumps(entry), flush=True)
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(report, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
