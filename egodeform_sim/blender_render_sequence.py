import argparse
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--rgb-samples", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def make_material(job):
    imaging = job["labels"].get("imaging", "clean")
    material = bpy.data.materials.new("colon_mucosa")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.inputs["Roughness"].default_value = 0.16 if imaging == "specular" else 0.42
    shader.inputs["Specular IOR Level"].default_value = 0.55 if imaging == "specular" else 0.32
    shader.inputs["Subsurface Weight"].default_value = 0.03 if imaging == "specular" else 0.08
    rest = nodes.new("ShaderNodeAttribute")
    rest.attribute_name = "rest_position"
    rest.attribute_type = "GEOMETRY"
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.65 if imaging == "high_frequency_texture" else 0.12
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.72
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.18
    ramp.color_ramp.elements[0].color = (0.16, 0.018, 0.025, 1.0)
    ramp.color_ramp.elements[1].position = 0.82
    ramp.color_ramp.elements[1].color = (0.62, 0.19, 0.16, 1.0)
    links.new(rest.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    next_position = nodes.new("ShaderNodeAttribute")
    next_position.attribute_name = "next_position"
    next_position.attribute_type = "GEOMETRY"
    aov = nodes.new("ShaderNodeOutputAOV")
    aov.name = "next_position"
    links.new(next_position.outputs["Vector"], aov.inputs["Color"])
    rest_aov = nodes.new("ShaderNodeOutputAOV")
    rest_aov.name = "rest_position"
    links.new(rest.outputs["Vector"], rest_aov.inputs["Color"])
    return material


def configure_scene(job, device, rgb_samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = device
    scene.render.resolution_x = job["resolution"][0]
    scene.render.resolution_y = job["resolution"][1]
    scene.render.resolution_percentage = 100
    scene.render.fps = job["fps"]
    scene.render.film_transparent = True
    scene.render.use_motion_blur = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.cycles.use_denoising = False
    scene.cycles.samples = rgb_samples
    scene.cycles.use_adaptive_sampling = False
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.view_layers[0].use_pass_position = True
    aov = scene.view_layers[0].aovs.add()
    aov.name = "next_position"
    aov.type = "COLOR"
    rest_aov = scene.view_layers[0].aovs.add()
    rest_aov.name = "rest_position"
    rest_aov.type = "COLOR"
    world = bpy.data.worlds.new("World")
    world.color = (0.12, 0.08, 0.08)
    scene.world = world
    return scene


def main():
    args = parse_args()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    sequence_dir = Path(job["sequence_dir"])
    vertices = np.load(sequence_dir / "vertices.npy")
    poses = np.load(sequence_dir / "poses.npy")
    rest = np.load(sequence_dir / "rest_vertices.npy")
    faces = np.load(sequence_dir / "faces.npy")
    intrinsic = np.load(sequence_dir / "intrinsic.npy")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = configure_scene(job, args.device, args.rgb_samples)
    mesh = bpy.data.meshes.new("colon_mesh")
    mesh.from_pydata(rest.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("colon", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(make_material(job))
    rest_attribute = mesh.attributes.new("rest_position", "FLOAT_VECTOR", "POINT")
    rest_attribute.data.foreach_set("vector", rest.astype(np.float32).reshape(-1))
    next_attribute = mesh.attributes.new("next_position", "FLOAT_VECTOR", "POINT")
    next_attribute.data.foreach_set("vector", vertices[0].astype(np.float32).reshape(-1))
    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    camera_data.sensor_width = 36.0
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.lens = intrinsic[0, 0] * 36.0 / job["resolution"][0]
    camera_data.clip_start = 0.05
    camera_data.clip_end = 1000.0
    light_data = bpy.data.lights.new("endoscope_light", "AREA")
    # EGO_LIGHT_ENERGY 环境变量可覆盖默认能量（标定/重渲用；不设置时行为与原版一致）
    light_data.energy = float(os.environ.get("EGO_LIGHT_ENERGY", 0)) or (
        200.0 if job["labels"].get("imaging") == "low_light" else 2000.0)
    light_data.shape = "DISK"
    light_data.size = 25.0
    light = bpy.data.objects.new("endoscope_light", light_data)
    bpy.context.collection.objects.link(light)
    light.parent = camera
    light.location = (0.0, 0.0, 0.0)
    conversion = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
    rgb_dir = sequence_dir / "rgb"
    gt_dir = sequence_dir / "gt"
    rgb_dir.mkdir(exist_ok=True)
    gt_dir.mkdir(exist_ok=True)
    for index in range(job["frames"]):
        if args.resume and (rgb_dir / f"{index:06d}.png").exists() and (gt_dir / f"{index:06d}.exr").exists():
            continue
        current = vertices[index]
        following = vertices[index + 1] if index + 1 < job["frames"] else current
        mesh.vertices.foreach_set("co", current.astype(np.float32).reshape(-1))
        next_attribute.data.foreach_set("vector", following.astype(np.float32).reshape(-1))
        mesh.update()
        camera.matrix_world = Matrix(poses[index].tolist()) @ conversion
        scene.render.filepath = str(rgb_dir / f"{index:06d}.png")
        scene.render.image_settings.file_format = "PNG"
        scene.cycles.samples = 1 if job["labels"].get("imaging") == "noise" else args.rgb_samples
        bpy.ops.render.render(write_still=True)
        scene.render.filepath = str(gt_dir / f"{index:06d}.exr")
        scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "ZIP"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.filter_size = 0.01
        bpy.ops.render.render(write_still=True)
        print(f"FRAME_DONE {job['scene_id']} {job['version']} {index}", flush=True)


if __name__ == "__main__":
    main()
