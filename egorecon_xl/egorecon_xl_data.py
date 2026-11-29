"""Strict corrected-label loader; no unmanifested glob fallback or resizing."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from coordinate_geometry import (coordinate_contract, digest_json, require_training_scope, require_training_qa,
                                 sha256_file, source_camera_displacement, validate_pair)


class CorrectedClipDataset(Dataset):
    def __init__(self, root, manifest_path, clip_length=8, window_stride=1,
                 scene_frame="source_camera", training=True, verify_hashes=True):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.scene_frame = scene_frame
        self.coordinate_contract = coordinate_contract(scene_frame)
        expected = self.manifest.get("manifest_sha256")
        unsigned = {key: value for key, value in self.manifest.items() if key != "manifest_sha256"}
        if expected is None or expected != digest_json(unsigned):
            raise ValueError("Manifest content hash missing or inconsistent")
        if training:
            require_training_scope(self.manifest)
            require_training_qa(self.manifest)
        protocol = self.manifest["protocol"]
        if protocol.get("pair_stride_frames") != 16 or protocol.get("source_fps") != 30:
            raise ValueError("Manifest must use horizon16 at 30 fps")
        if list(protocol.get("image_size_width_height", [])) != [320, 256]:
            raise ValueError("Corrected training is native 320x256; resize is not implicit")
        if clip_length < 1 or window_stride < 1:
            raise ValueError("Invalid clip length or stride")
        self.clips = []
        self.pair_count = 0
        for sequence_id, sequence in sorted(self.manifest["sequences"].items()):
            pairs = sequence["pairs"]
            records = []
            for entry in pairs:
                path = (self.root / entry["path_relative"]).resolve()
                if self.root not in path.parents:
                    raise ValueError("Manifest pair escapes data root")
                if not path.is_file():
                    raise FileNotFoundError(path)
                if verify_hashes and sha256_file(path) != entry["file_sha256"]:
                    raise ValueError("Pair checksum mismatch: " + str(path))
                records.append((path, entry))
            for previous, following in zip(records[:-1], records[1:]):
                if previous[1]["frame_ids"][1] != following[1]["frame_ids"][0]:
                    raise ValueError("Sequence pairs are not consecutive: " + sequence_id)
            for start in range(0, len(records) - clip_length + 1, window_stride):
                self.clips.append(records[start:start + clip_length])
            self.pair_count += len(records)
        if not self.clips:
            raise ValueError("No complete training clips")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        frames = []
        for path, entry in self.clips[index]:
            with np.load(path, allow_pickle=False) as data:
                item = {key: data[key] for key in data.files}
            validate_pair(item, entry["frame_ids"], entry["timestamp_seconds"])
            if item["image_k"].shape != (256, 320, 3) or item["image_next"].shape != (256, 320, 3):
                raise ValueError("Pair RGB is not native 320x256")
            item["scene_flow_target"] = (source_camera_displacement(item["scene_flow_world"], item["T_k"])
                                          if self.scene_frame == "source_camera" else item["scene_flow_world"])
            frames.append(item)
        for previous, following in zip(frames[:-1], frames[1:]):
            if not np.allclose(previous["T_next"], following["T_k"], atol=1e-7):
                raise ValueError("Clip camera poses are discontinuous")
            if not np.array_equal(previous["image_next"], following["image_k"]):
                raise ValueError("Clip RGB frames are discontinuous")
        clip = {key: torch.from_numpy(np.stack([frame[key] for frame in frames]).astype(np.float32))
                for key in ["intrinsic", "T_relative"]}
        clip["frame_indices"] = torch.tensor([int(frame["source_frame_id"]) for frame in frames], dtype=torch.long)
        clip["target_frame_indices"] = torch.tensor([int(frame["target_frame_id"]) for frame in frames], dtype=torch.long)
        clip["timestamps"] = torch.tensor([[float(frame["source_timestamp_seconds"]), float(frame["target_timestamp_seconds"])] for frame in frames], dtype=torch.float64)
        for key in ["image_k", "image_next"]:
            values = np.stack([frame[key][..., ::-1] for frame in frames]).astype(np.float32) / 255.0
            values = (values - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
            clip[key] = torch.from_numpy(values.transpose(0, 3, 1, 2).copy())
        for key in ["observed_flow_gt", "camera_flow_gt", "tissue_flow_gt", "scene_flow_target"]:
            values = np.stack([frame[key] for frame in frames]).astype(np.float32)
            clip[key] = torch.from_numpy(values.transpose(0, 3, 1, 2).copy())
        for key in ["depth_mm", "visible", "static_anchor", "deforming", "instrument"]:
            values = np.stack([frame[key] for frame in frames])
            clip[key] = torch.from_numpy(values[:, None].copy())
        return clip


ClipDataset = CorrectedClipDataset
