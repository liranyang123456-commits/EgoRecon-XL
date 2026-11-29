# -*- coding: utf-8 -*-
"""用 EgoRecon-XL 处理 SimCol3D 公开数据 → 输出位姿预测 → 创建注入版 EndoNeRF 数据。

流程:
  1. 加载 SimCol3D 帧序列
  2. resize 到模型输入尺寸 (320x256)
  3. 滑窗前向 → 逐对相对位姿 → 链式绝对位姿
  4. 转换为 LLFF 格式 → 写入新的 poses_bounds.npy
  5. 创建注入版数据目录（原图 + 我们位姿）
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_frames(image_dir, size=(320, 256)):
    """加载帧序列，resize + 归一化。"""
    files = sorted(image_dir.glob("*.png"))
    if not files:
        files = sorted(image_dir.glob("*.jpg"))
    frames = []
    for f in files:
        img = Image.open(f).convert("RGB").resize(size, Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        # ImageNet 归一化
        arr = ((arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)).astype(np.float32)
        frames.append(arr)
    return np.stack(frames), files


def predict_poses(model, frames, intrinsic, clip_length=8, device="cuda", with_flow=False):
    """滑窗预测位姿（可选同时导出首对场景流）。"""
    n = len(frames)
    all_rot, all_trans, all_flow = [], [], []

    for start in range(0, n - clip_length + 1):
        clip = frames[start:start + clip_length]
        images = torch.from_numpy(clip.astype(np.float32)).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        T_frames = clip.shape[0]
        intr = torch.from_numpy(intrinsic.astype(np.float32)).unsqueeze(0).unsqueeze(0).expand(1, T_frames, 3, 3).contiguous().to(device)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(images, intr)

        # 取第一对（窗口起始），避免重复
        rot = out["rotation"][0, 0].float().cpu().numpy()  # (3,3)
        trans = out["translation"][0, 0].float().cpu().numpy()  # (3,)
        all_rot.append(rot)
        all_trans.append(trans)
        if with_flow and "scene_flow" in out:
            all_flow.append(out["scene_flow"][0, 0].float().cpu().numpy())  # [3,H,W]

    if with_flow:
        return np.stack(all_rot), np.stack(all_trans), all_flow
    return np.stack(all_rot), np.stack(all_trans)


def chain_poses(rots, transs):
    """逐对相对位姿 → 链式绝对位姿。"""
    n = len(rots)
    T = [np.eye(4)]
    for k in range(n):
        delta = np.eye(4)
        delta[:3, :3] = rots[k]
        delta[:3, 3] = transs[k]
        T.append(T[-1] @ np.linalg.inv(delta))
    return np.stack(T)


def to_llff(c2w_list, hwf, bounds):
    """c2w 列表 → LLFF poses_bounds.npy。"""
    N = len(c2w_list)
    poses = np.zeros((N, 17))
    for i, c2w in enumerate(c2w_list):
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        mat = np.zeros((3, 5))
        mat[:3, :3] = R
        mat[:, 3] = t
        mat[:, 4] = hwf
        poses[i, :15] = mat.flatten()
        poses[i, 15:] = bounds
    return poses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image-dir", type=Path, required=True, help="SimCol3D images/")
    parser.add_argument("--orig-poses", type=Path, required=True, help="原版 poses_bounds.npy")
    parser.add_argument("--output", type=Path, required=True, help="注入版数据目录")
    parser.add_argument("--focal", type=float, default=227.6)
    parser.add_argument("--cx", type=float, default=227.6)
    parser.add_argument("--cy", type=float, default=237.5)
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--flow-output", type=Path, default=None,
                        help="同时导出首对场景流到该目录（pred_scene_flow.npz, [N,3,h,w] fp16）")
    args = parser.parse_args()

    device = torch.device("cuda")

    # 加载模型
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    from egorecon_xl_model import EgoReconXL
    model = EgoReconXL(**{**config["model"], "pretrained": False}).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"模型加载: step {ckpt.get('step', '?')}")

    # 加载帧
    frames, files = load_frames(args.image_dir)
    print(f"帧数: {len(frames)}, 尺寸: {frames.shape[1:]}")

    # 构造内参 (resize 后的)
    H, W = frames.shape[1], frames.shape[2]
    orig_W = 475  # SimCol3D 原始分辨率
    scale = W / orig_W
    fx = args.focal * scale
    cx = args.cx * scale
    cy = args.cy * scale
    intrinsic = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float32)
    print(f"内参(resized): fx={fx:.1f} cx={cx:.1f} cy={cy:.1f}")

    # 预测位姿
    if args.flow_output is not None:
        rots, transs, flows = predict_poses(model, frames, intrinsic, args.clip_length, device, with_flow=True)
        args.flow_output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.flow_output / "pred_scene_flow.npz",
                            flow=np.stack(flows).astype(np.float16))
        print(f"场景流: {len(flows)} 对 → {args.flow_output}")
    else:
        rots, transs = predict_poses(model, frames, intrinsic, args.clip_length, device)
    print(f"预测对数: {len(rots)}")

    # 链式绝对位姿
    T = chain_poses(rots, transs)
    n_pred = len(T)

    # 补齐到帧数（如果滑窗没覆盖到最后一帧）
    orig_poses = np.load(args.orig_poses)
    n_total = len(orig_poses)
    if n_pred < n_total:
        T = np.vstack([T, np.tile(T[-1], (n_total - n_pred, 1, 1))])
    T = T[:n_total]

    # 使用原版的 near/far
    bounds = orig_poses[0, -2:]

    # 转换为 LLFF（行交错布局: index 4=H, 9=W, 14=F —— 必须用原图分辨率与原图焦距，
    # EndoNeRF 在原图上训练；预测时用 resize 焦距不影响旋转/平移的世界尺度）
    hwf = [orig_poses[0, 4], orig_poses[0, 9], orig_poses[0, 14]]
    new_poses = to_llff(T, hwf, bounds)

    # 创建注入版数据目录
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # 复制原版数据（symlink节省空间）
    for item in ["images", "depth", "masks"]:
        src = args.image_dir.parent / item
        if src.exists():
            dst = out / item
            if not dst.exists():
                dst.symlink_to(src.resolve())

    # 写入我们的位姿
    np.save(out / "poses_bounds.npy", new_poses)

    print(f"注入版数据: {out}")
    print(f"  位姿: {new_poses.shape} (我们预测)")
    det = np.linalg.det(new_poses[0, :15].reshape(3, 5)[:, :3])
    print(f"  det(R) = {det:.4f}")
    print(f"  位移范围: {T[:, :3, 3].min(axis=0)} ~ {T[:, :3, 3].max(axis=0)}")


if __name__ == "__main__":
    main()
