"""Read-only full-cycle QA of the actual 16-pair analytical tube export.

No model inference. This validates a unit fixture, not anatomy or benchmark
performance. Reconstructs labels and visibility from actual source/target EXRs.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

from render_material_contract import validate_render_contract, sha256_file
from visibility_from_target_zbuffer import CACHE_VERSION, audit_raster_pixel_centers


def load_projection(scripts):
    p=Path(scripts)/'derive_ground_truth.py'
    spec=importlib.util.spec_from_file_location('verified_actual_projection',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def stat(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return {'n':int(x.size),'median':float(np.median(x)),'p99':float(np.percentile(x,99)),
            'max':float(np.max(x))} if x.size else {'n':0}


def verify(sequence,pairs,scripts,analytic_tolerance_mm=.002):
    sequence=Path(sequence);pairs=Path(pairs);scripts=Path(scripts)
    job=json.loads((sequence/'job.json').read_text(encoding='utf8'))
    if job.get('unit_fixture_only') is not True or job.get('benchmark_eligible') is not False:
        raise ValueError('This verifier is exclusively for the declared analytical unit fixture')
    if not (pairs/'metadata.json').exists():pairs=pairs/job['scene_id']/job['version']
    metadata=json.loads((pairs/'metadata.json').read_text(encoding='utf8'))
    contract=validate_render_contract(sequence,job,16)
    expected_ids=list(range(0,256,16))
    if contract['pair_indices']!=expected_ids or contract['frame_ids']!=list(range(0,257,16)):
        raise ValueError('Expected all 17 raw frames and 16 complete source-target pairs')
    if sorted(int(p.stem) for p in pairs.glob('*.npz'))!=expected_ids:
        raise ValueError('Export must contain exactly the 16 expected pair files')
    projection=load_projection(scripts);K=np.load(sequence/'intrinsic.npy');poses=np.load(sequence/'poses.npy')
    if poses.shape!=(257,4,4) or not np.isfinite(poses).all():raise ValueError('Invalid full raw-frame C2W array')
    tissue=job['labels']['tissue'];A=float(tissue['amplitude_mm']);f=float(tissue['frequency_hz']);fps=float(job['fps'])
    if tissue['cause']!='respiration' or job['version']!='tissue_only':raise ValueError('Expected the respiration tissue-only fixture')
    failures=[]
    def require(condition,message):
        if not bool(condition):failures.append(message)
    require(metadata.get('cache_version')==CACHE_VERSION,'cache version differs from verified horizon-v2')
    require(np.max(np.abs(poses-poses[0]))<1e-12,'C2W is not constant')
    require(abs(f*256/fps-2)<1e-12,'interval is not exactly two material cycles')
    require(metadata.get('render_contract_sha256')==contract['contract_sha256'],'export metadata render contract hash mismatch')

    frames={}
    for i in contract['frame_ids']:
        position,following,alpha,rest=projection.read_exr(sequence/'gt'/f'{i:06d}.exr',include_rest=True)
        uv,z,_=projection.project(position,poses[i],K)
        valid=(alpha & np.isfinite(position).all(-1) & np.isfinite(uv).all(-1) & np.isfinite(z) & (z>0))
        audit=audit_raster_pixel_centers(uv,valid)
        frames[i]=(position,following,alpha,rest,uv,z,valid,audit)
    rows=[]
    for i in expected_ids:
        j=i+16;p=pairs/f'{i:06d}.npz'
        with np.load(p,allow_pickle=False) as file:d={k:file[k] for k in file.files}
        for key,value in [('source_frame_id',i),('target_frame_id',j),('flow_horizon_frames',16)]:
            require(key in d and int(d[key])==value,f'{i}: missing/wrong {key}')
        for key,value in [('source_timestamp_seconds',i/fps),('target_timestamp_seconds',j/fps)]:
            require(key in d and abs(float(d[key])-value)<1e-12,f'{i}: missing/wrong {key}')
        require(np.allclose(d['T_k'],poses[i],atol=1e-12,rtol=0),f'{i}: source C2W differs')
        require(np.allclose(d['T_next'],poses[j],atol=1e-12,rtol=0),f'{i}: target C2W differs')
        require(np.allclose(d['T_relative'],np.eye(4),atol=1e-12,rtol=0),f'{i}: relative pose not identity')
        require(np.array_equal(d['intrinsic'],K),f'{i}: intrinsics differ')
        pos,nxt,alpha,rest,uv0,z0,source0,audit0=frames[i]
        target,_,_,_,_,target_z,target_valid,auditt=frames[j]
        source=source0 & np.isfinite(nxt).all(-1)
        uv1,z1,_=projection.project(nxt,poses[j],K)
        uvf,zf,_=projection.project(pos,poses[j],K)
        expected_depth=np.where(source,z0,0).astype(np.float32)
        require(d['depth_mm'].dtype==np.float32,f'{i}: depth dtype is not float32')
        require(np.array_equal(d['depth_mm'],expected_depth),f'{i}: depth differs from direct EXR camera-z')
        require(np.array_equal(d['depth_50mm'],expected_depth/50.),f'{i}: normalized depth differs')
        expected_total=uv1-uv0;expected_camera=uvf-uv0;expected_scene=nxt-pos
        require(np.allclose(d['observed_flow_gt'][source],expected_total[source],atol=1e-9,rtol=0),f'{i}: total flow differs from actual material AOV')
        require(np.allclose(d['camera_flow_gt'][source],expected_camera[source],atol=1e-9,rtol=0),f'{i}: camera flow differs')
        require(np.allclose(d['scene_flow_world'][source],expected_scene[source],atol=1e-7,rtol=0),f'{i}: 3D scene-flow differs')
        camera_max=float(np.max(np.abs(d['camera_flow_gt'][source])))
        algebra=float(np.max(np.abs(d['observed_flow_gt'][source]-d['tissue_flow_gt'][source])))
        require(camera_max<1e-9,f'{i}: static-camera flow is nonzero')
        require(algebra<1e-9,f'{i}: observed flow is not tissue flow')

        # Independent direct target raster check. Do not use the helper's output
        # as the reference for the exporter that called that same helper.
        uv=uv1-np.asarray(auditt['offset_uv']);height,width=target_z.shape
        candidate=(source & np.isfinite(uv).all(-1) & np.isfinite(z1) & (z1>0)
                   & np.isfinite(uvf).all(-1) & np.isfinite(zf) & (zf>0)
                   & (uv[...,0]>=0) & (uv[...,0]<width) & (uv[...,1]>=0) & (uv[...,1]<height))
        x=np.zeros(source.shape,np.int64);y=x.copy()
        x[candidate]=np.rint(uv[...,0][candidate]).astype(np.int64)
        y[candidate]=np.rint(uv[...,1][candidate]).astype(np.int64)
        candidate &= (x>=0)&(x<width)&(y>=0)&(y<height)
        expected_visible=np.zeros(source.shape,bool)
        src_y,src_x=np.nonzero(candidate)
        sampled_z=target_z[y[candidate],x[candidate]]
        hit=target_valid[y[candidate],x[candidate]] & np.isfinite(sampled_z) & (sampled_z>0)
        agreement=np.zeros(hit.shape,bool)
        agreement[hit]=np.abs(z1[candidate][hit]-sampled_z[hit])<np.maximum(.5,.01*z1[candidate][hit])
        expected_visible[src_y,src_x]=hit&agreement
        require(d['visible'].dtype==np.bool_,f'{i}: visibility dtype not Boolean')
        mismatch=int(np.count_nonzero(d['visible']!=expected_visible))
        require(mismatch==0,f'{i}: {mismatch} visibility pixels disagree with independent target-z-buffer check')
        require(d['visible'].any(),f'{i}: no visible correspondence')

        phase0=2*np.pi*f*i/fps;phase1=2*np.pi*f*j/fps
        delta=A*(np.sin(phase1)-np.sin(phase0))
        expected=np.zeros_like(expected_scene[source]);expected[:,2]=delta
        expected[:,1]=.15*delta*np.tanh(rest[source,0]/25.)
        phase_error=stat(np.linalg.norm(d['scene_flow_world'][source]-expected,axis=-1))
        require(phase_error['p99']<=analytic_tolerance_mm,f'{i}: analytic phase/material error exceeds fixture tolerance')
        rows.append({'source_frame':i,'target_frame':j,'source_seconds':i/fps,'target_seconds':j/fps,
                     'source_phase_radians_mod_2pi':float(phase0%(2*np.pi)),
                     'expected_delta_z_mm':float(delta),'median_saved_delta_z_mm':float(np.median(d['scene_flow_world'][source,2])),
                     'analytic_delta_error_mm':phase_error,'source_pixels':int(source.sum()),
                     'visible_pixels':int(d['visible'].sum()),'visible_fraction':float(d['visible'].sum()/source.sum()),
                     'visibility_disagreement_pixels':mismatch,'invalid_target_candidates':int((~hit).sum()),
                     'depth_disagreeing_valid_target_candidates':int((hit&~agreement).sum()),
                     'camera_flow_max_abs_px':camera_max,'observed_minus_tissue_max_abs_px':algebra,
                     'source_pixel_center_offset_uv':audit0['offset_uv'],'target_pixel_center_offset_uv':auditt['offset_uv'],
                     'pair_sha256':sha256_file(p)})

    closure=[]
    for a,b in [(0,128),(128,256),(0,256)]:
        valid_a,valid_b=frames[a][6],frames[b][6];both=valid_a&valid_b
        error=stat(np.linalg.norm(frames[a][0][both]-frames[b][0][both],axis=-1))
        iou=float(both.sum()/max((valid_a|valid_b).sum(),1))
        require(error.get('p99',float('inf'))<=analytic_tolerance_mm,f'{a}->{b}: actual EXR cycle closure failed')
        require(iou>=.99,f'{a}->{b}: large cycle-closure visibility-mask mismatch')
        closure.append({'from_frame':a,'to_frame':b,'position_error_mm':error,'valid_mask_iou':iou})
    vertices=np.load(sequence/'vertices.npy',mmap_mode='r')
    vertex_error=float(max(np.linalg.norm(vertices[0]-vertices[8],axis=-1).max(),np.linalg.norm(vertices[0]-vertices[16],axis=-1).max()))
    require(vertex_error<=2e-5,'input vertex cycle closure failed')
    diagnostic=metadata.get('surface_to_nearest_vertex_distance_p99_mm',metadata.get('rebuild_error_p99_mm'))
    return {'audit_type':'actual_exported_full_cycle_unit_fixture_QA_not_model_result','unit_fixture_only':True,
            'benchmark_eligible':False,'model_inference_performed':False,'sequence':str(sequence),'pairs':str(pairs),
            'cache_version':metadata.get('cache_version'),'render_contract_sha256':contract['contract_sha256'],
            'renderer_sha256':contract['renderer_sha256'],'exporter_sha256':metadata.get('patched_exporter_sha256'),
            'frames_verified':17,'pairs_verified':16,'cycles_verified':2,'all_phase_rows':rows,
            'actual_EXR_cycle_closure':closure,'input_vertex_cycle_closure_max_mm':vertex_error,
            'analytic_fixture_p99_tolerance_mm':analytic_tolerance_mm,
            'surface_to_nearest_vertex_spacing_diagnostic_mm':diagnostic,
            'legacy_diagnostic_field_present':'rebuild_error_p99_mm' in metadata,
            'spacing_diagnostic_interpretation':'Distance to nearest mesh vertex is a sampling/mesh-spacing quantity, not an analytic reconstruction error. It is not compared to the material-AOV tolerance.',
            'failures':failures,'passed':not failures}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sequence',type=Path,required=True)
    parser.add_argument('--pairs',type=Path,required=True);parser.add_argument('--scripts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:result=verify(args.sequence,args.pairs,args.scripts)
    except Exception as error:
        result={'audit_type':'actual_exported_full_cycle_unit_fixture_QA_not_model_result',
                'unit_fixture_only':True,'benchmark_eligible':False,'model_inference_performed':False,
                'passed':False,'fatal_error':repr(error)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'passed':result['passed'],'pairs_verified':result.get('pairs_verified'),
                      'failures':result.get('failures'),'fatal_error':result.get('fatal_error')},indent=2))
    if not result['passed']:sys.exit(1)
