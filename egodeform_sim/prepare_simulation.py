import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def base_camera_pose():
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = [-65.0, 0.0, 0.0]
    return pose


def smooth01(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def camera_trajectory(scene, frames, fps):
    config = scene["camera"]
    primitive = config["primitive"]
    base = base_camera_pose()
    poses = []
    for index in range(frames):
        time = index / fps
        progress = smooth01(index / max(frames - 1, 1))
        if config["temporal_pattern"] == "stop_and_go":
            progress = smooth01(np.minimum(index / max(frames * 0.45, 1), 1.0))
        translation_local = np.zeros(3)
        rotation_local = np.eye(3)
        translation_mm = config["translation_mm"] * progress
        rotation_rad = np.deg2rad(config["rotation_deg"] * progress)
        if primitive == "lateral":
            translation_local[0] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "optical":
            translation_local[2] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "mixed":
            translation_local[2] = translation_mm
            translation_local[0] = 0.35 * translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive != "static":
            raise ValueError(f"Unsupported M0 camera primitive: {primitive}")
        pose = np.eye(4)
        pose[:3, :3] = base[:3, :3] @ rotation_local
        pose[:3, 3] = base[:3, 3] + base[:3, :3] @ translation_local
        poses.append(pose)
    return np.stack(poses).astype(np.float64)


def deform_vertices(rest, scene, frames, fps):
    config = scene["tissue"]
    cause = config["cause"]
    amplitude = config["amplitude_mm"]
    trajectories = []
    for index in range(frames):
        time = index / fps
        points = rest.copy()
        if cause == "respiration":
            phase = 2.0 * np.pi * config["frequency_hz"] * time
            points[:, 2] += amplitude * np.sin(phase)
            points[:, 1] += 0.15 * amplitude * np.sin(phase) * np.tanh(rest[:, 0] / 25.0)
        elif cause == "peristalsis":
            center = -45.0 + config["wave_speed_mm_s"] * time
            gaussian = np.exp(-0.5 * ((rest[:, 0] - center) / 12.0) ** 2)
            radial = rest[:, 1:3]
            length = np.linalg.norm(radial, axis=1, keepdims=True)
            direction = radial / np.maximum(length, 1e-6)
            points[:, 1:3] -= amplitude * gaussian[:, None] * direction
        elif cause == "inflation":
            phase = 2.0 * np.pi * 0.2 * time
            radial = rest[:, 1:3]
            length = np.linalg.norm(radial, axis=1, keepdims=True)
            direction = radial / np.maximum(length, 1e-6)
            points[:, 1:3] += amplitude * np.sin(phase) * direction
        elif cause == "local_push":
            contact = np.array([8.0, 0.0, 0.0])
            distance = np.linalg.norm(rest - contact, axis=1)
            spatial = np.exp(-0.5 * (distance / 15.0) ** 2)
            temporal = smooth01((time - config["contact_time_s"]) / 0.25)
            points[:, 2] += amplitude * spatial * temporal
        elif cause == "global_rigid":
            points[:, 2] += amplitude * np.sin(2.0 * np.pi * 0.25 * time)
        elif cause != "static":
            raise ValueError(f"Unsupported tissue cause: {cause}")
        trajectories.append(points)
    return np.stack(trajectories).astype(np.float32)


def read_obj(path):
    vertices = []
    faces = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(value.split("/")[0]) - 1 for value in line.split()[1:4]])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/motion_taxonomy.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    m0 = config["sampling"]["m0"]
    mesh_path = root / m0["mesh"]
    vertices, faces = read_obj(mesh_path)
    rest = vertices - vertices.mean(axis=0, keepdims=True)
    frames = m0["frames_per_sequence"]
    fps = m0["fps"]
    width, height = m0["resolution"]
    focal = width / (2.0 * np.tan(np.deg2rad(70.0) / 2.0))
    intrinsic = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    output_root = root / m0["output"]
    for scene in m0["scenes"]:
        moving_vertices = deform_vertices(rest, scene, frames, fps)
        moving_poses = camera_trajectory(scene, frames, fps)
        for version in config["paired_versions"]:
            if version == "camera_only":
                frame_vertices = np.repeat(rest[None], frames, axis=0)
                frame_poses = moving_poses
            elif version == "tissue_only":
                frame_vertices = moving_vertices
                frame_poses = np.repeat(moving_poses[:1], frames, axis=0)
            else:
                frame_vertices = moving_vertices
                frame_poses = moving_poses
            sequence_dir = output_root / scene["scene_id"] / version
            sequence_dir.mkdir(parents=True, exist_ok=True)
            np.save(sequence_dir / "vertices.npy", frame_vertices)
            np.save(sequence_dir / "poses.npy", frame_poses)
            np.save(sequence_dir / "rest_vertices.npy", rest)
            np.save(sequence_dir / "faces.npy", faces)
            np.save(sequence_dir / "intrinsic.npy", intrinsic)
            job = {
                "scene_id": scene["scene_id"],
                "version": version,
                "frames": frames,
                "fps": fps,
                "resolution": [width, height],
                "sequence_dir": str(sequence_dir),
                "labels": scene,
                "paired_versions": config["paired_versions"],
                "units": config["units"],
                "coordinate_system": config["coordinate_system"],
            }
            (sequence_dir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
            (sequence_dir / "config.yaml").write_text(yaml.safe_dump(job, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Prepared {len(m0['scenes']) * len(config['paired_versions'])} sequences in {output_root}")


if __name__ == "__main__":
    main()
