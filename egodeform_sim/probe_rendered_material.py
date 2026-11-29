"""Read-only QA of actual rendered Position/material AOVs before model inference."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch

from visibility_from_target_zbuffer import visibility_from_target_zbuffer, audit_raster_pixel_centers
from render_material_contract import sha256_file


def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def stats(values):
    values=np.asarray(values);values=values[np.isfinite(values)]
    return ({'n':int(values.size),'median':float(np.median(values)),
             'p95':float(np.percentile(values,95)),'p99':float(np.percentile(values,99)),
             'max':float(np.max(values))} if values.size else {'n':0})


def probe(sequence, scripts, source_id=0, horizon=16, tolerance_mm=.15):
    sequence=Path(sequence);scripts=Path(scripts)
    if horizon!=16:raise ValueError('This QA protocol requires horizon16')
    projection=load_module('actual_derive_ground_truth',scripts/'derive_ground_truth.py')
    deform=load_module('actual_deformation_utils',scripts/'deformation_utils.py')
    job=json.loads((sequence/'job.json').read_text(encoding='utf8'))
    contract=json.loads((sequence/'render_contract.json').read_text(encoding='utf8'))
    if (contract.get('schema')!='egorecon-render-material-v1'
            or contract.get('status') not in ('partial','complete')
            or contract.get('job_sha256')!=sha256_file(sequence/'job.json')
            or job.get('flow_horizon_frames')!=horizon or contract.get('flow_horizon_frames')!=horizon):
        raise ValueError('Missing or inconsistent material render contract')
    inputs=job.get('input_sha256',{})
    if contract.get('input_sha256')!=inputs or len(inputs)!=6:
        raise ValueError('Render input lineage incomplete')
    for filename,expected in inputs.items():
        if sha256_file(sequence/filename)!=expected:raise ValueError('Render input changed: '+filename)
    target_id=source_id+horizon;K=np.load(sequence/'intrinsic.npy');poses=np.load(sequence/'poses.npy')
    source_path=sequence/'gt'/f'{source_id:06d}.exr';target_path=sequence/'gt'/f'{target_id:06d}.exr'
    records={r['frame_id']:r for r in contract.get('frames',[])}
    if records.get(source_id,{}).get('next_frame_id')!=target_id:
        raise ValueError('Source material target does not match requested pair')
    for i,path in [(source_id,source_path),(target_id,target_path)]:
        if records.get(i,{}).get('exr_sha256')!=sha256_file(path):
            raise ValueError('EXR changed or not recorded by renderer')
    position,following,valid,rest=projection.read_exr(source_path,include_rest=True)
    target,_,target_valid=projection.read_exr(target_path)
    uv0,z0,_=projection.project(position,poses[source_id],K)
    uv1,z1,_=projection.project(following,poses[target_id],K)
    uvt,zt,_=projection.project(target,poses[target_id],K)
    valid=valid & np.isfinite(position).all(-1) & np.isfinite(following).all(-1) & np.isfinite(rest).all(-1) & (z0>0)
    target_valid=target_valid & np.isfinite(target).all(-1) & np.isfinite(zt) & (zt>0)
    raster0=audit_raster_pixel_centers(uv0,valid);raster1=audit_raster_pixel_centers(uvt,target_valid)
    visible=visibility_from_target_zbuffer(uv1-raster1['offset_uv'],z1,valid,zt,target_valid)
    tissue=job['labels']['tissue'];frozen=job['version'] in ('camera_only','static_static') or tissue['cause']=='static'
    if 'static_fraction_target' in tissue:raise ValueError('Unsupported frozen-vertex selection branch')
    points=torch.from_numpy(rest[valid].astype(np.float32))
    def at(frame):
        return points.numpy() if frozen else deform.deform_points(points,tissue,frame/job['fps'],'torch').numpy()
    source_error=np.linalg.norm(position[valid]-at(source_id),axis=-1)
    target_error=np.linalg.norm(following[valid]-at(target_id),axis=-1)
    one_error=np.linalg.norm(following[valid]-at(source_id+1),axis=-1)
    source_stats=stats(source_error);target_stats=stats(target_error);one_stats=stats(one_error)
    passed=(source_stats.get('p99',float('inf')) <= tolerance_mm
            and target_stats.get('p99',float('inf')) <= tolerance_mm
            and raster0['offset_uv']==raster1['offset_uv'] and visible.any())
    return {'audit_type':'actual_rendered_material_AOV_QA_not_model_result',
            'unit_fixture_only':bool(job.get('unit_fixture_only',False)),
            'benchmark_eligible':bool(job.get('benchmark_eligible',False)),
            'model_inference_performed':False,'render_contract_status':contract['status'],
            'sequence':str(sequence),'source_frame':source_id,'target_frame':target_id,
            'job_declared_horizon':job.get('flow_horizon_frames'),'fps':job['fps'],
            'source_EXR_sha256':sha256_file(source_path),'target_EXR_sha256':sha256_file(target_path),
            'actual_project_source_sha256':sha256_file(scripts/'derive_ground_truth.py'),
            'actual_deform_source_sha256':sha256_file(scripts/'deformation_utils.py'),
            'source_raster':raster0,'target_raster':raster1,
            'source_position_vs_analytic_rest_error_mm':source_stats,
            'following_vs_horizon16_analytic_material_error_mm':target_stats,
            'following_vs_horizon1_analytic_material_error_mm':one_stats,
            'valid_source_pixels':int(valid.sum()),'target_zbuffer_visible_pixels':int(visible.sum()),
            'target_zbuffer_visible_fraction':float(visible.sum()/max(valid.sum(),1)),
            'analytic_material_p99_tolerance_mm':tolerance_mm,'passed':bool(passed),
            'interpretation':'Analytic deformation of interpolated rest points can differ from interpolation of deformed mesh vertices for nonlinear fields. This tolerance is a mesh interpolation QA bound, not a motion accuracy score.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('sequence',type=Path)
    parser.add_argument('--scripts',type=Path,required=True);parser.add_argument('--source',type=int,default=0)
    parser.add_argument('--horizon',type=int,default=16);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=probe(args.sequence,args.scripts,args.source,args.horizon)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
    if not report['passed']:sys.exit(1)
