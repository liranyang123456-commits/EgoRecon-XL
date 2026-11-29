"""Re-render the frozen original c1 training split with explicit 16-frame AOVs.

Original trajectories are evaluated with 1024 source frames at 30 Hz. Rendering
uses exactly their 64 native stride-16 samples, ending at source frame 1008.
The render job therefore ends at 1009; it does NOT regenerate a shorter motion.
No c2 geometry or holdout program is accepted here.
"""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    for x in ['source-scripts','config','split','mesh-root','geometry-audit','output']:
        p.add_argument('--'+x,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.source_scripts))
    import yaml
    from prepare_simulation import read_obj
    from prepare_expanded_simulation import camera_trajectory,deform_vertices
    from large_simulation import build_scenes
    config=yaml.safe_load(a.config.read_text());split=json.loads(a.split.read_text())
    audit=json.loads(a.geometry_audit.read_text())
    assert config['frames_per_sequence']==1024 and config['fps']==30 and config['resolution']==[320,256]
    allowed={'c1_ascending','c1_cecum','c1_descending','c1_transverse1'}
    train=set(split['train_scenes']); assert len(train)==155 and not train.intersection(split['test_scenes'])
    scenes=[s for s in build_scenes(config) if s['scene_id'] in train]
    assert len(scenes)==len(train)
    a.output.mkdir(parents=True,exist_ok=False)
    frame_ids=np.arange(0,1024,16); metadata={};jobs=[];counts=collections.Counter()
    mesh_cache={}
    for mid in sorted(allowed):
        path=a.mesh_root/mid/(mid+'.obj')
        expected=audit['assets'][mid]['sha256'];assert sha(path)==expected
        v,f=read_obj(path);center=v.mean(0);rest=v-center
        mesh_cache[mid]=(path,expected,rest,f,center)
    K=np.array([[320/(2*np.tan(np.deg2rad(35))),0,160],[0,320/(2*np.tan(np.deg2rad(35))),128],[0,0,1]],float)
    generator_hash={n:sha(a.source_scripts/n) for n in ['prepare_simulation.py','prepare_expanded_simulation.py','large_simulation.py','deformation_utils.py']}
    for scene in scenes:
        sid=scene['scene_id'];mid=split['mesh_of_scene'][sid];assert mid in allowed
        mesh,digest,rest,faces,center=mesh_cache[mid]
        # Full 1024-frame evaluation retains trajectory normalization, random walk,
        # static-fraction rules and the original physical deformation time.
        dense_vertices=deform_vertices(rest,scene['tissue'],1024,30)
        max_disp=np.linalg.norm(dense_vertices-dense_vertices[:1],axis=-1).max(0)
        moving_vertices=dense_vertices[frame_ids].copy();del dense_vertices
        moving_poses=camera_trajectory(scene,1024,30)
        for version in scene['versions']:
            frozen=version in {'camera_only','static_static'}
            folder=a.output/sid/version;folder.mkdir(parents=True)
            states=np.repeat(rest[None],len(frame_ids),0).astype(np.float32) if frozen else moving_vertices
            poses=np.repeat(moving_poses[:1],1024,0) if version in {'tissue_only','static_static'} else moving_poses
            vertex_static=np.ones(len(rest),bool) if frozen else max_disp<=0.2
            arrays={'vertices.npy':states,'vertex_frame_ids.npy':frame_ids,'rest_vertices.npy':rest,'faces.npy':faces,'poses.npy':poses,'intrinsic.npy':K,'vertex_static.npy':vertex_static,'vertex_max_displacement.npy':np.zeros_like(max_disp) if frozen else max_disp}
            for name,value in arrays.items():np.save(folder/name,value)
            job={'scene_id':sid,'version':version,'frames':1009,'fps':30,'resolution':[320,256],
                 'original_generator_frames':1024,'sequence_dir':str(folder.resolve()),
                 'render_frame_ids':frame_ids.tolist(),'flow_horizon_frames':16,
                 'labels':{'camera':scene['camera'],'tissue':scene['tissue'],'imaging':scene.get('imaging','clean')},
                 'mesh':str(mesh),'mesh_id':mid,'mesh_sha256':digest,'source_anatomy_id':'C3VDv2_c1',
                 'mesh_center_translation':center.tolist(),'light_energy':2000.,'render_seed':0,
                 'vertex_storage':'64 sparse states; original 1024-frame generator, no time rescaling',
                 'input_sha256':{n:sha(folder/n) for n in list(arrays)[:6]},
                 'training_extra_sha256':{n:sha(folder/n) for n in list(arrays)[6:]},
                 'generator_source_sha256':generator_hash,'generation_adapter_sha256':sha(__file__),
                 'split_sha256':sha(a.split),'config_sha256':sha(a.config),
                 'anchor_definition':'max vertex displacement from t0 over all original 1024 source times <=0.2mm; same conservative nearest4 vertex pixel assignment'}
            (folder/'job.json').write_text(json.dumps(job,indent=2));(folder/'config.yaml').write_text(yaml.safe_dump(job,sort_keys=False))
            jobs.append(str((folder/'job.json').resolve()));counts[mid]+=1
            metadata[sid+'__'+version]={'scene_id':sid,'version':version,'condition':version,'mesh_id':mid,'mesh_sha256':digest,'source_anatomy_id':'C3VDv2_c1','anatomy_id':'C3VDv2_c1','role':'training','camera':scene['camera'],'tissue':scene['tissue'],'frame_ids':frame_ids.tolist(),'timestamps_seconds':(frame_ids/30).tolist(),'raw_sequence_path':str(folder.resolve())}
        print(json.dumps({'prepared_scene':sid,'mesh_id':mid,'sequences':len(jobs)}),flush=True)
    assert len(jobs)==433
    (a.output/'jobs.json').write_text(json.dumps(jobs,indent=2))
    (a.output/'sequence_metadata.json').write_text(json.dumps(metadata,indent=2))
    (a.output/'generation_plan.json').write_text(json.dumps({'status':'prepared_not_rendered','scenes':155,'sequences':len(jobs),'images':len(jobs)*64,'pairs':len(jobs)*63,'meshes':dict(counts),'role':'training','source_anatomy_id':'C3VDv2_c1','new_holdout_used':False,'rgb_regenerated':True,'same_rgb_label_ablation':False,'original_source_frames':1024,'render_job_frames':1009,'frame_ids':frame_ids.tolist(),'source_fps':30,'code_sha256':sha(__file__)},indent=2))


if __name__=='__main__':main()
