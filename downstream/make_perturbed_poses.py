# -*- coding: utf-8 -*-
"""生成受控扰动的位姿文件（注入实验用）。

用途：EgoRecon-XL 训练完成前，先给重建后端喂不同误差水平的位姿，
绘制"位姿误差 → 重建退化"曲线；模型训练好后用预测位姿落到曲线上，
其相对位置直接证明解耦收益（同曲线上更低误差 = 更好重建）。

扰动模型：每帧独立 SO(3) 旋转扰动（σ_deg）+ 平移扰动（σ_mm），
再加缓慢漂移（模拟里程计累积误差）。
输出：.npy (N,4,4) w2c，仿真约定（左手世界 + OpenCV 相机），可直接喂
convert_to_endonerf.py --poses-file。

用法:
  python scripts/make_perturbed_poses.py <npz_dir> --out poses_perturbed.npy --sigma-rot 1.0 --sigma-trans 2.0 [--seed 0] [--drift 0.5]
"""
import argparse
from pathlib import Path

import numpy as np


def random_rotation(sigma_deg, rng):
    """小角度随机旋转（Rodrigues），sigma_deg 为角度标准差。"""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    angle = np.deg2rad(rng.normal(0, sigma_deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigma-rot", type=float, default=1.0, help="每帧旋转噪声标准差 deg")
    parser.add_argument("--sigma-trans", type=float, default=2.0, help="每帧平移噪声标准差 mm")
    parser.add_argument("--drift", type=float, default=0.5, help="每帧累积漂移 mm（随机游走步长）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = sorted(args.npz_dir.glob("*.npz"))
    poses = [np.load(f)["T_k"] for f in frames]
    walk = np.zeros(3)
    out = []
    for t in poses:
        t = t.copy()
        t[:3, :3] = random_rotation(args.sigma_rot, rng) @ t[:3, :3]
        walk = walk + rng.normal(0, args.drift, 3)
        t[:3, 3] = t[:3, 3] + rng.normal(0, args.sigma_trans, 3) + walk
        out.append(t)
    arr = np.stack(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, arr)
    # 报告实际引入的误差（相对 GT 的 RPE-t / RPE-r 中位数）
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_metrics import rpe
    err = rpe(poses, list(arr))
    meta = {"sigma_rot_deg": args.sigma_rot, "sigma_trans_mm": args.sigma_trans, "drift_mm": args.drift,
            "seed": args.seed, "realized_rpe_t_mm": err["rpe_t_mm"], "realized_rpe_r_deg": err["rpe_r_deg"], "frames": len(arr)}
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in meta.items()})


if __name__ == "__main__":
    main()
