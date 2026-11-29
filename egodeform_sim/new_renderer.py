import argparse
import json
import hashlib
import time
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_resume(sequence_dir, frame_ids, job_hash, renderer_hash, rgb_samples, device, resume, input_sha256, render_settings):
    """Existing pixels can be reused only under their original verified contract."""
    sequence_dir = Path(sequence_dir)
    actual = {p.relative_to(sequence_dir).as_posix() for sub, ext in [('rgb', '*.png'), ('gt', '*.exr')]
              for p in (sequence_dir / sub).glob(ext)}
    contract_path = sequence_dir / 'render_contract.json'
    if not resume:
        if actual or contract_path.exists():
            raise ValueError('Refusing to overwrite existing render outputs without --resume')
        return []
    if not actual and not contract_path.exists():
        return []
    if not contract_path.exists():
        raise ValueError('Existing outputs have no render contract; reuse is forbidden')
    old = json.loads(contract_path.read_text(encoding='utf8'))
    expected = {'schema': 'egorecon-render-material-v1', 'job_sha256': job_hash,
                'renderer_sha256': renderer_hash, 'frame_ids': frame_ids,
                'flow_horizon_frames': 16, 'rgb_samples': rgb_samples, 'render_device': device,
                'input_sha256': input_sha256, 'render_settings': render_settings}
    for key, value in expected.items():
        if old.get(key) != value:
            raise ValueError('Resume contract mismatch: ' + key)
    records = old.get('frames', [])
    if len({r['frame_id'] for r in records}) != len(records):
        raise ValueError('Duplicate resume frame records')
    covered = set()
    for record in records:
        fid = record['frame_id']
        if fid not in frame_ids:
            raise ValueError('Resume record has an unexpected frame')
        target = fid + 16 if fid != frame_ids[-1] else None
        if record.get('next_frame_id') != target:
            raise ValueError('Resume record has wrong material horizon')
        for kind, suffix in [('rgb', 'png'), ('exr', 'exr')]:
            sub = 'rgb' if kind == 'rgb' else 'gt'
            relative = f'{sub}/{fid:06d}.{suffix}'
            if record.get(kind + '_path') != relative:
                raise ValueError('Resume record path is not canonical')
            path = sequence_dir / relative
            if not path.is_file() or file_hash(path) != record.get(kind + '_sha256'):
                raise ValueError('Resume file is missing or has changed: ' + relative)
            covered.add(relative)
    if actual != covered:
        raise ValueError('Unrecorded render outputs exist; refusing to give old pixels a new contract')
    return records


def write_contract(sequence_dir, contract):
    path = Path(sequence_dir) / 'render_contract.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(contract, indent=2), encoding='utf8')
    temporary.replace(path)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--rgb-samples", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-frames", type=int, default=0, help="GT-only smoke; incomplete contract until all requested frames render")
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
    if not hasattr(aov,'aov_name'): raise RuntimeError('Blender 4.2 Shader AOV aov_name API is required')
    aov.aov_name = 'next_position'
    if aov.aov_name != 'next_position': raise RuntimeError('Failed to bind next_position shader AOV')
    links.new(next_position.outputs["Vector"], aov.inputs["Color"])
    rest_aov = nodes.new("ShaderNodeOutputAOV")
    rest_aov.name = "rest_position"
    if not hasattr(rest_aov,'aov_name'): raise RuntimeError('Blender 4.2 Shader AOV aov_name API is required')
    rest_aov.aov_name = 'rest_position'
    if rest_aov.aov_name != 'rest_position': raise RuntimeError('Failed to bind rest_position shader AOV')
    links.new(rest.outputs["Vector"], rest_aov.inputs["Color"])
    return material


def configure_scene(job, device, rgb_samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = device
    if device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        enabled = []
        for dev in prefs.devices:
            dev.use = dev.type == "CUDA"
            if dev.use: enabled.append(dev.name)
        if not enabled: raise RuntimeError("Requested GPU rendering but no CUDA Cycles device is enabled")
        print("CYCLES_CUDA", enabled, flush=True)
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
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.
    scene.view_settings.gamma = 1.
    scene.view_settings.use_curve_mapping = False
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
    if bpy.app.version[:2] != (4, 2): raise RuntimeError('This frozen rendering protocol requires Blender 4.2')
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    if job.get('render_seed',0) != 0: raise ValueError('Frozen rendering seed must be zero')
    render_settings={'blender_version':bpy.app.version_string,'cycles_seed':0,'animated_seed':False,
                     'light_energy':float(job.get('light_energy',2000.)),
                     'rgb_samples':args.rgb_samples,'gt_samples':1,'rgb_depth_bits':8,'gt_depth_bits':32,
                     'rgb_filter_size':1.5,'gt_filter_size':0.01,'rgb_color_mode':'RGB',
                     'display_device':'sRGB','view_transform':'AgX','look':'None','exposure':0.,'gamma':1.,
                     'motion_blur':False,'denoising':False,'adaptive_sampling':False,'film_transparent':True}
    sequence_dir = Path(job["sequence_dir"])
    required_inputs=['vertices.npy','vertex_frame_ids.npy','rest_vertices.npy','faces.npy','poses.npy','intrinsic.npy']
    input_hashes=job.get('input_sha256',{})
    if set(input_hashes)!=set(required_inputs): raise ValueError('Job must bind all six source arrays by SHA256')
    for filename in required_inputs:
        if file_hash(sequence_dir/filename)!=input_hashes[filename]:
            raise ValueError('Source array SHA256 mismatch: '+filename)
    vertices = np.load(sequence_dir / "vertices.npy", mmap_mode="r")
    vertex_frame_ids = np.load(sequence_dir / "vertex_frame_ids.npy").tolist()
    vertex_lookup = {int(k):i for i,k in enumerate(vertex_frame_ids)}
    frame_ids = [int(i) for i in job["render_frame_ids"]]
    horizon = int(job["flow_horizon_frames"])
    if horizon != 16: raise ValueError("This protocol requires an explicit 16-source-frame material horizon")
    if frame_ids != sorted(set(frame_ids)): raise ValueError("Render IDs must be ordered and unique")
    if frame_ids != list(range(0, int(job['frames']), horizon)) or frame_ids[-1] != int(job['frames']) - 1:
        raise ValueError('Full endpoint-inclusive stride-16 protocol is required')
    if any(i not in vertex_lookup for i in frame_ids): raise ValueError("Missing sampled vertex frame")
    if any(i + horizon not in vertex_lookup for i in frame_ids[:-1]): raise ValueError('Missing true horizon target')
    job_bytes = Path(args.job).read_bytes()
    job_hash = hashlib.sha256(job_bytes).hexdigest()
    renderer_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records = verify_resume(sequence_dir, frame_ids, job_hash, renderer_hash, args.rgb_samples, args.device, args.resume, input_hashes, render_settings)
    completed = {r['frame_id'] for r in records}
    contract={"schema":"egorecon-render-material-v1","status":"partial",
              "fps":job["fps"],"frame_ids":frame_ids,"flow_horizon_frames":horizon,"job_sha256":job_hash,
              "renderer_sha256":renderer_hash,"frames":records,"rgb_samples":args.rgb_samples,"render_device":args.device,
              "input_sha256":input_hashes,
              "render_settings":render_settings,
              "blender_version":bpy.app.version_string,"cycles_seed":0,"light_energy":float(job.get('light_energy',2000.)),
              "terminal_material_target":"null; terminal EXR contains current material positions and is not a scored source pair"}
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
    # A job-hashed setting, never an unrecorded environment-dependent override.
    light_data.energy = float(job.get('light_energy',2000.))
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
    rendered_this_call = 0
    for index in frame_ids:
        if index in completed:
            continue
        if args.limit_frames and rendered_this_call >= args.limit_frames: break
        current = vertices[vertex_lookup[index]]
        next_frame_id = index + horizon if index + horizon < int(job['frames']) else None
        following = vertices[vertex_lookup[next_frame_id]] if next_frame_id is not None else current
        mesh.vertices.foreach_set("co", current.astype(np.float32).reshape(-1))
        next_attribute.data.foreach_set("vector", following.astype(np.float32).reshape(-1))
        mesh.update()
        camera.matrix_world = Matrix(poses[index].tolist()) @ conversion
        scene.render.filter_size = 1.5
        scene.render.filepath = str(rgb_dir / f"{index:06d}.png")
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "8"
        scene.render.image_settings.color_mode = "RGB"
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
        rendered_this_call += 1
        rgb=rgb_dir/f"{index:06d}.png"; exr=gt_dir/f"{index:06d}.exr"
        records.append({"frame_id":index,"next_frame_id":next_frame_id,
                        "rgb_path":rgb.relative_to(sequence_dir).as_posix(),"rgb_sha256":file_hash(rgb),
                        "exr_path":exr.relative_to(sequence_dir).as_posix(),"exr_sha256":file_hash(exr)})
        records.sort(key=lambda r:r['frame_id'])
        contract['status']='complete' if len(records)==len(frame_ids) else 'partial'
        write_contract(sequence_dir, contract)
        print(f"FRAME_DONE {job['scene_id']} {job['version']} {index}", flush=True)
    contract['status']='complete' if len(records)==len(frame_ids) else 'partial'
    write_contract(sequence_dir, contract)
    print("RENDER_CONTRACT",contract["status"],len(records),flush=True)


if __name__ == "__main__":
    main()
