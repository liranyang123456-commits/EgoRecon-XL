"""Exact-trace non-alias CPU audit; this is not a model evaluation or OOD guarantee."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'remote_source/workspace/scripts'
sys.path[:0]=[str(HERE),str(SOURCE)]
from prepare_independent_generation import camera_program,FRAME_IDS,sha
from prepare_simulation import base_camera_pose
from prepare_expanded_simulation import camera_trajectory
from large_simulation import build_scenes

config_path=HERE/'remote_source/workspace/configs/expanded_v2.yaml'
config=yaml.safe_load(config_path.read_text(encoding='utf8'))
scenes=build_scenes(config);groups={}
for scene in scenes:
    key=json.dumps(scene['camera'],sort_keys=True)
    groups.setdefault(key,[]).append(scene['scene_id'])
retained=[]
for key,members in groups.items():
    poses=camera_trajectory({'camera':json.loads(key)},1024,30)[np.arange(0,1024,16)]
    rel=np.linalg.inv(poses[1:])@poses[:-1]
    retained.append((members,rel))
rows=[]
for n in range(1,7):
    poses,meta=camera_program(n,base_camera_pose());poses=poses[FRAME_IDS]
    rel=np.linalg.inv(poses[1:])@poses[:-1]
    matches=[];closest=None
    for members,old in retained:
        for start in range(len(old)-len(rel)+1):
            other=old[start:start+len(rel)]
            difference=rel[:,:3,:3]@other[:,:3,:3].transpose(0,2,1)
            cos=np.clip((np.trace(difference,axis1=1,axis2=2)-1)/2,-1,1)
            degrees=float(np.degrees(np.arccos(cos)).mean())
            entry={'source_scene_ids':members,'native_pair_window_start':start,'mean_relative_rotation_trace_distance_deg':degrees,
                   'maximum_absolute_rotation_matrix_difference':float(np.max(np.abs(rel[:,:3,:3]-other[:,:3,:3])))}
            if closest is None or degrees<closest['mean_relative_rotation_trace_distance_deg']:closest=entry
            if np.allclose(rel[:,:3,:3],other[:,:3,:3],rtol=0,atol=1e-10):matches.append(entry)
    rows.append({'camera_program_id':meta['camera_program_id'],'exact_rotation_trace_aliases':matches,'closest_existing_window':closest,
                 'native_rotation_trace_sha256':hashlib.sha256(np.ascontiguousarray(rel[:,:3,:3]).tobytes()).hexdigest()})
out={'status':'pass_no_exact_trace_alias' if all(not r['exact_rotation_trace_aliases'] for r in rows) else 'blocked_trace_alias',
     'comparison':'new16 consecutive relative rotations vs every length16 native-stride contiguous window in every distinct recovered original camera configuration',
     'old_configurations':len(scenes),'unique_camera_configurations':len(retained),'old_native_pairs_each':63,'new_native_pairs_each':16,
     'source_config_sha256':sha(config_path),'source_camera_generator_sha256':sha(SOURCE/'prepare_expanded_simulation.py'),
     'source_scene_builder_sha256':sha(SOURCE/'large_simulation.py'),'new_camera_generator_sha256':sha(HERE/'prepare_independent_generation.py'),
     'models_evaluated':0,'scope':'Source-code reference trajectories, no mesh/image or learned output. Exact non-aliasing does not prove independent motion families or broad out-of-distribution generalization.',
     'programs':rows}
(HERE/'new_camera_trace_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps({'status':out['status'],'unique_original_camera_configs':len(retained),'mean_angular_trace_distances_deg':[r['closest_existing_window']['mean_relative_rotation_trace_distance_deg'] for r in rows]},indent=2))
if out['status'].startswith('blocked'):sys.exit(1)
