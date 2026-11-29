from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ClipDataset(Dataset):
    def __init__(self, root, scene_ids, versions=("camera_only", "tissue_only", "both"), clip_length=8, window_stride=1, image_size=None):
        self.root = Path(root)
        self.clips = []
        self.image_size = image_size
        for scene_id in scene_ids:
            for version in versions:
                files = sorted((self.root / scene_id / version).glob("*.npz"))
                for start in range(0, len(files) - clip_length + 1, window_stride):
                    self.clips.append(files[start:start + clip_length])
        if not self.clips:
            raise ValueError("No clips found")

    def __len__(self):
        return len(self.clips)

    def resize(self, item, key, width, height):
        value = item[key]
        if value.dtype == np.bool_:
            value = value.view(np.uint8)
        nearest = key in {"visible", "static_anchor", "deforming", "instrument"}
        resized = cv2.resize(value, (width, height), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
        if key in {"observed_flow_gt", "camera_flow_gt", "tissue_flow_gt"}:
            resized = resized * np.array([width / value.shape[1], height / value.shape[0]], dtype=np.float32)
        return resized

    def __getitem__(self, index):
        frames = []
        for path in self.clips[index]:
            with np.load(path) as data:
                item = {key: data[key] for key in data.files}
            if self.image_size:
                width, height = self.image_size
                original_height, original_width = item["image_k"].shape[:2]
                for key in ["image_k", "image_next", "observed_flow_gt", "camera_flow_gt", "tissue_flow_gt", "scene_flow_world", "depth_mm", "visible", "static_anchor", "deforming", "instrument"]:
                    item[key] = self.resize(item, key, width, height)
                intrinsic = item["intrinsic"].copy()
                intrinsic[0, :] *= width / original_width
                intrinsic[1, :] *= height / original_height
                item["intrinsic"] = intrinsic
            frames.append(item)
        for previous, following in zip(frames[:-1], frames[1:]):
            if not np.allclose(previous["T_next"], following["T_k"], atol=1e-7):
                raise ValueError("Clip pose targets do not match the next selected input frame")
            if not np.array_equal(previous["image_next"], following["image_k"]):
                raise ValueError("Clip RGB targets do not match the next selected input frame")
        clip = {
            "intrinsic": torch.as_tensor(np.stack([frame["intrinsic"] for frame in frames]), dtype=torch.float32),
            "T_relative": torch.as_tensor(np.stack([frame["T_relative"] for frame in frames]), dtype=torch.float32),
            "frame_indices": torch.as_tensor([int(path.stem) for path in self.clips[index]], dtype=torch.long),
        }
        for key in ["image_k", "image_next"]:
            values = np.stack([frame[key][..., ::-1] for frame in frames]).astype(np.float32) / 255.0
            values = (values - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
            clip[key] = torch.from_numpy(values.transpose(0, 3, 1, 2).copy())
        for key in ["observed_flow_gt", "camera_flow_gt", "tissue_flow_gt", "scene_flow_world"]:
            values = np.stack([frame[key] for frame in frames]).astype(np.float32)
            clip[key] = torch.from_numpy(values.transpose(0, 3, 1, 2).copy())
        for key in ["depth_mm", "visible", "static_anchor", "deforming", "instrument"]:
            values = np.stack([frame[key] for frame in frames])
            clip[key] = torch.as_tensor(values[:, None].copy())
        return clip
