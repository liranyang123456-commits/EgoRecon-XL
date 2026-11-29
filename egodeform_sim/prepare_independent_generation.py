"""Prepare isolated sparse rendering jobs using the recovered EgoDeform-Sim source.

No inference is performed. Mesh identity must be registered before preparation.
Raw poses cover 257 source frames; only the 17 stride-16 vertex states are stored.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


FRAMES, FPS, STRIDE = 257, 30, 16
FRAME_IDS = np.arange(0, FRAMES, STRIDE)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):h.update(b)
    return h.hexdigest()


def axis_rotation(axis, angle):
    axis=np.asarray(axis,float);axis=axis/np.linalg.norm(axis)
    x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)


def apply_base_anchor(default_base, anchor):
    """Accept legacy XYZ or an explicit geometry-only full base pose.

    The original fixed world reflection is retained (det R=-1); every
    prescribed local camera trajectory is composed with the same base.
    """
    base=np.asarray(default_base,dtype=float).copy()
    if isinstance(anchor,dict):
        base=np.asarray(anchor['base_pose'],dtype=float)
        if base.shape!=(4,4) or not np.isfinite(base).all():raise ValueError('Base pose must be a finite4x4 matrix')
        if not np.allclose(base[3],[0,0,0,1],rtol=0,atol=1e-12):raise ValueError('Invalid homogeneous base-pose row')
    else:
        xyz=np.asarray(anchor,dtype=float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all():raise ValueError('Legacy anchor must be finite XYZ')
        base[:3,3]=xyz
    R=base[:3,:3]
    if not np.allclose(R.T@R,np.eye(3),rtol=0,atol=1e-10) or not np.isclose(np.linalg.det(R),-1,rtol=0,atol=1e-10):
        raise ValueError('Base orientation must retain the original orthogonal fixed-reflection convention')
    return base.copy()


def camera_program(program_number, base):
    """Six prescribed, deterministic multi-axis traces; no tissue input or GT fitting."""
    specs=[(7.,3.),(0.,6.),(11.,9.),(5.,7.),(0.,13.),(9.,4.5)]
    translation_mm,rotation_deg=specs[program_number-1]
    seed=2026112100+program_number;rng=np.random.default_rng(seed)
    axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
    axis2=np.cross(axis,rng.normal(size=3));axis2/=np.linalg.norm(axis2)
    u=np.arange(FRAMES,dtype=float)/(FRAMES-1);smooth=u*u*(3-2*u)
    poses=[]
    for t,s in zip(u,smooth):
        if program_number==1:
            phase=s; phase2=.22*np.sin(np.pi*t);trans=np.array([s,0,0])
        elif program_number==2:
            phase=np.sin(np.pi*t);phase2=.45*np.sin(2*np.pi*t);trans=np.zeros(3)
        elif program_number==3:
            phase=.5*(1-np.cos(2*np.pi*t));phase2=.30*np.sin(4*np.pi*t);trans=np.array([.35*phase,.08*np.sin(2*np.pi*t),phase])
        elif program_number==4:
            q=np.clip((t-.15)/.5,0,1);phase=q*q*(3-2*q);phase2=.18*np.sin(3*np.pi*t);trans=np.array([.12*phase,0,.5*phase])
        elif program_number==5:
            axis=np.array([0.,0.,1.]);phase=t;phase2=0.;trans=np.zeros(3)
        else:
            phase=np.sin(2*np.pi*t)*(.3+.7*t);phase2=.35*np.sin(3*np.pi*t);trans=np.array([.6*np.sin(2*np.pi*t),.08*np.sin(4*np.pi*t),.5*t])
        R=axis_rotation(axis,np.deg2rad(rotation_deg)*phase)@axis_rotation(axis2,np.deg2rad(rotation_deg)*phase2)
        p=np.eye(4);p[:3,:3]=base[:3,:3]@R;p[:3,3]=base[:3,3]+base[:3,:3]@(translation_mm*trans)
        poses.append(p)
    return np.stack(poses),{'camera_program_id':f'P{program_number:02d}', 'seed':seed,
        'primitive':['lateral_multiaxis','yaw_pitch_two_frequency','mixed_periodic','stop_go_multiaxis','roll_constant','zigzag_multiaxis'][program_number-1],
        'translation_mm':translation_mm,'rotation_deg':rotation_deg,'axis':axis.tolist(),'secondary_axis':axis2.tolist(),
        'relation':'R0_independent','source':'prepare_independent_generation.camera_program; unchanged relative traces from protocol v2, placement amendment v3'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-scripts',type=Path,required=True)
    p.add_argument('--mesh-registry',type=Path,required=True,help='JSON {meshes:[{mesh_id,path,sha256,source_anatomy_id,eligibility_verified}]}')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--anchor-json',type=Path,help='Geometry-only placement: mesh_id -> legacy XYZ or {base_pose:4x4,mesh_sha256}. Recorded and hashed in every job.')
    a=p.parse_args()
    sys.path.insert(0,str(a.source_scripts.resolve()))
    from prepare_simulation import base_camera_pose,read_obj
    from prepare_expanded_simulation import deform_vertices
    import yaml
    registry=json.loads(a.mesh_registry.read_text(encoding='utf8'))
    selected=registry['meshes'];anchors=json.loads(a.anchor_json.read_text()) if a.anchor_json else {}
    if len(selected)!=2:raise ValueError('Primary design requires exactly two prospectively registered new mesh assets')
    excluded={'c1_descending','c1_ascending','c1_cecum','c1_transverse1','c2_cecum'}
    if len({m['mesh_id'] for m in selected})!=2:raise ValueError('Duplicate mesh identity')
    all_jobs=[];metadata={};camera_signatures={};phase_checks={}
    for mesh in selected:
        mid=mesh['mesh_id'];path=Path(mesh['path'])
        if mid in excluded or not mesh.get('eligibility_verified'):raise ValueError(f'Unverified/newly ineligible mesh {mid}')
        source_anatomy=mesh.get('source_anatomy_id')
        if not isinstance(source_anatomy,str) or not source_anatomy.strip():raise ValueError('A verified source_anatomy_id is required separately from regional mesh_id')
        if mid in {'c2_descending','c2_sigmoid'} and source_anatomy!='C3VDv2_c2':
            raise ValueError('Both planned c2 regional meshes must retain the shared C3VDv2_c2 source anatomy')
        if sha(path)!=mesh['sha256']:raise ValueError(f'Mesh SHA mismatch: {mid}')
        verts,faces=read_obj(path);center=verts.mean(0);rest=verts-center
        if not len(rest) or not len(faces):raise ValueError('Empty mesh')
        base=base_camera_pose()
        if mid in anchors:
            if isinstance(anchors[mid],dict) and anchors[mid].get('mesh_sha256')!=mesh['sha256']:
                raise ValueError('Full base-pose anchor is not bound to the registered mesh SHA')
            base=apply_base_anchor(base,anchors[mid])
        # Retains the original generator's fixed world reflection convention.
        # The scorer uses a shared world reflection to make c2w right handed.
        K=np.array([[320/(2*np.tan(np.deg2rad(35))),0,160],[0,320/(2*np.tan(np.deg2rad(35))),128],[0,0,1]],float)
        tissue_states={}
        for tid,amp,cycles in [('D01',2.,2),('D02',4.,3)]:
            frequency=cycles*FPS/(FRAMES-1)
            tissue={'cause':'respiration','kinematics':'K3_smooth_nonrigid','extent':'full',
                    'amplitude_mm':amp,'frequency_hz':frequency,'phase_radians':0.,'relation':'R0_independent'}
            samples=deform_vertices(rest,tissue,len(FRAME_IDS),FPS/STRIDE)
            endpoint_error=float(np.max(np.abs(samples[-1]-samples[0])))
            if endpoint_error>1e-4:raise ValueError('Prescribed complete tissue periods did not return to initial material state')
            tissue_states[tid]=(tissue,samples)
            phase_checks[mid+'__'+tid]={'cycles':cycles,'frequency_hz':frequency,'period_seconds':1/frequency,
                'sampled_time_bounds_seconds':[0,(FRAMES-1)/FPS],'endpoint_max_coordinate_error_mm':endpoint_error,
                'sampled_phase_radians':(2*np.pi*frequency*FRAME_IDS/FPS).tolist(),
                'scope':'analytical reference material phase coverage, not model accuracy'}
        paths={}
        for n in range(1,7):
            poses,camera=camera_program(n,base)
            rel=np.linalg.inv(poses[FRAME_IDS[1:]])@poses[FRAME_IDS[:-1]]
            signature=hashlib.sha256(np.ascontiguousarray(rel[:,:3,:3]).tobytes()).hexdigest()
            paths[n]=(poses,camera);camera_signatures.setdefault(mid,{})[camera['camera_program_id']]=signature
        if len(set(camera_signatures[mid].values()))!=6:raise ValueError('Camera rotation programs are not distinct')
        cases=[]
        for n in range(1,7):cases.append((f'{mid}_P{n:02d}_D00','camera_only',n,None))
        for tid in ['D01','D02']:cases.append((f'{mid}_P00_{tid}','tissue_only',0,tid))
        for n in range(1,7):
            for tid in ['D01','D02']:cases.append((f'{mid}_P{n:02d}_{tid}','both',n,tid))
        for scene,condition,n,tid in cases:
            folder=a.output/scene/condition;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'job.json').exists():raise FileExistsError(f'Refusing to overwrite prepared job {folder}')
            poses,camera=paths[n] if n else (np.repeat(base[None],FRAMES,axis=0),{'camera_program_id':'P00','primitive':'static','relation':'R0_independent'})
            if tid:
                tissue,states=tissue_states[tid]
            else:
                tissue={'cause':'static','amplitude_mm':0.,'frequency_hz':None,'relation':'R0_independent'}
                states=np.repeat(rest[None],len(FRAME_IDS),axis=0)
            np.save(folder/'vertices.npy',states.astype(np.float32));np.save(folder/'vertex_frame_ids.npy',FRAME_IDS)
            np.save(folder/'rest_vertices.npy',rest);np.save(folder/'faces.npy',faces);np.save(folder/'poses.npy',poses);np.save(folder/'intrinsic.npy',K)
            job={'scene_id':scene,'version':condition,'frames':FRAMES,'fps':FPS,'resolution':[320,256],
                'light_energy':2000.,'render_seed':0,
                'sequence_dir':str(folder.resolve()),'render_frame_ids':FRAME_IDS.tolist(),'flow_horizon_frames':STRIDE,
                'labels':{'camera':camera,'tissue':tissue,'imaging':'clean'},'mesh':str(path.resolve()),'mesh_sha256':mesh['sha256'],
                'mesh_id':mid,'source_anatomy_id':mesh.get('source_anatomy_id'),'mesh_center_translation':center.tolist(),
                'anchor_metadata_sha256':sha(a.anchor_json) if a.anchor_json else None,
                'base_camera_pose':base.tolist(),'vertex_storage':'sampled frames indexed by vertex_frame_ids.npy',
                'input_sha256':{f:sha(folder/f) for f in ['vertices.npy','vertex_frame_ids.npy','rest_vertices.npy','faces.npy','poses.npy','intrinsic.npy']},
                'generator_source_sha256':{f:sha(a.source_scripts/f) for f in ['prepare_simulation.py','prepare_expanded_simulation.py','deformation_utils.py']},
                'generation_adapter_sha256':sha(Path(__file__))}
            (folder/'job.json').write_text(json.dumps(job,indent=2),encoding='utf8');(folder/'config.yaml').write_text(yaml.safe_dump(job,sort_keys=False),encoding='utf8')
            name=scene+'__'+condition
            tissue_meta=dict(tissue)
            if tid:tissue_meta.update({'period_seconds':1/tissue['frequency_hz'],'cycles_in_sampled_bounds':2 if tid=='D01' else 3,
                                     'period_verified_from_generator':True,'phase_coverage_verified_from_material_gt':True})
            metadata[name]={'scene_id':scene,'mesh_id':mid,'anatomy_id':source_anatomy,'source_anatomy_id':source_anatomy,
                'anatomy_scope_note':'mesh_id denotes a regional asset; anatomy_id and source_anatomy_id denote its shared source colon. Regions are not independent anatomies.',
                'mesh_sha256':mesh['sha256'],'mesh_eligibility_verified':True,'camera_program_id':f'P{n:02d}','tissue_program_id':tid or'D00',
                'condition':condition,'version':condition,'fps':FPS,'tissue_program':tissue_meta,
                'counterfactual_camera_only_sequence':f'{mid}_P{n:02d}_D00__camera_only' if condition=='both' else None,
                'counterfactual_tissue_only_sequence':f'{mid}_P00_{tid}__tissue_only' if condition=='both' else None}
            all_jobs.append(str((folder/'job.json').resolve()))
    (a.output/'jobs.json').write_text(json.dumps(all_jobs,indent=2),encoding='utf8')
    (a.output/'sequence_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    (a.output/'generation_preflight.json').write_text(json.dumps({'status':'prepared_not_rendered_no_model_results','sequences':len(all_jobs),
       'raw_frames_per_sequence':FRAMES,'rendered_frame_ids':FRAME_IDS.tolist(),'flow_horizon_frames':STRIDE,'rendered_images_planned':len(all_jobs)*len(FRAME_IDS),
       'camera_rotation_signatures':camera_signatures,'tissue_phase_checks':phase_checks,'mesh_registry_sha256':sha(a.mesh_registry)},indent=2),encoding='utf8')
    print(json.dumps({'prepared_sequences':len(all_jobs),'render_times':len(all_jobs)*len(FRAME_IDS),'models_evaluated':0}))


if __name__=='__main__':main()
