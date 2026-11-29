# -*- coding: utf-8 -*-
"""位姿替换对照数据生成：3DGS 方法零改动，GT 位姿 vs XL 解耦预测位姿。

对每个选定序列生成 28 帧对齐子集的两个变体：
  <seq>__gtpose : 基准 GT 位姿（子集原样）
  <seq>__xlpose : c2w 全部替换为 M @ T_pred（镜像右手系，与基准同约定）
"""
import json
import shutil
from pathlib import Path

import numpy as np

BENCH = Path("/data/egorecon/sota/sota_benchmark")
PRED = Path("/data/egorecon/sota/xl_predictions")
OUT = Path("/data/egorecon/sota/pose_swap")
M = np.diag([-1.0, 1.0, 1.0, 1.0])
SEQUENCES = [
    "camera_05_rcm_stop_and_go__camera_only",
    "core_peristalsis_lateral_2.0mm__both",
    "core_local_push_mixed_8.0mm__both",
]
MAX_PAIR = 55  # 预测覆盖 pair 0..54 -> 基准帧 000000..000864


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for seq in SEQUENCES:
        pred = np.load(PRED / seq / "pred_poses.npy")  # [N,4,4] 原始(左手)世界系 c2w
        src = BENCH / seq
        for split in ("train", "test"):
            data = json.loads((src / f"transforms_{split}.json").read_text())
            kept, swapped = [], []
            for frame in data["frames"]:
                index = int(Path(frame["file_path"]).stem)
                pair = index // 16  # 基准帧 index(视频帧号) -> stride-16 pair 序号
                if pair >= MAX_PAIR:
                    continue
                kept.append(frame)
                new = dict(frame)
                new["transform_matrix"] = (M @ pred[pair]).tolist()
                swapped.append(new)
            data["frames"] = kept
            (OUT / f"{seq}__gtpose").mkdir(parents=True, exist_ok=True)
            (OUT / f"{seq}__xlpose").mkdir(parents=True, exist_ok=True)
            (OUT / f"{seq}__gtpose" / f"transforms_{split}.json").write_text(json.dumps(data))
            data2 = dict(data)
            data2["frames"] = swapped
            (OUT / f"{seq}__xlpose" / f"transforms_{split}.json").write_text(json.dumps(data2))
        # 图像/深度/点云：符号链接到原目录文件
        for variant in ("gtpose", "xlpose"):
            dst = OUT / f"{seq}__{variant}"
            for folder in ("images_train", "images_test", "depth_train", "depth_test"):
                (dst / folder).mkdir(exist_ok=True)
                for f in (src / folder).glob("*.png"):
                    pair = int(f.stem) // 16
                    if pair < MAX_PAIR:
                        link = dst / folder / f.name
                        if not link.exists():
                            link.symlink_to(f)
            ply = dst / "points3d.ply"
            if not ply.exists():
                ply.symlink_to(src / "points3d.ply")
        print(f"{seq}: gt {len(kept)} 帧（各 split 同步过滤）")


if __name__ == "__main__":
    main()
