"""Read-only actual-render and optional exported-pair QA before model inference.

Default scope is the prospectively frozen 40-sequence/640-pair design. A worker
imports the recovered projection/deformation modules once, reads each of its
17 EXRs once, and cross-checks its first pair against the frozen probe. No
renderer, exporter, data, protocol, or checkpoint is changed by this script.
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from render_material_contract import validate_render_contract, sha256_file
from visibility_from_target_zbuffer import CACHE_VERSION, audit_raster_pixel_centers

IDS = list(range(0, 257, 16))
_RUNTIME = None


def distribution(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    result = {'count': int(values.size), 'nonfinite': int(values.size-finite.size)}
    if finite.size:
        result.update(dict(zip(('min','p01','p50','p95','p99','max'),
                               map(float, np.percentile(finite, [0,1,50,95,99,100])))))
    return result


def independent_visibility(uv, depth, source, target_depth, target_valid):
    """Independent raster implementation, deliberately not the exporter helper."""
    h, w = target_depth.shape
    candidate = (source & np.isfinite(uv).all(-1) & np.isfinite(depth) & (depth > 0)
                 & (uv[...,0] >= 0) & (uv[...,0] < w)
                 & (uv[...,1] >= 0) & (uv[...,1] < h))
    xx = np.zeros(source.shape, np.int64); yy = xx.copy()
    xx[candidate] = np.rint(uv[...,0][candidate]).astype(np.int64)
    yy[candidate] = np.rint(uv[...,1][candidate]).astype(np.int64)
    candidate &= (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    result = np.zeros(source.shape, bool)
    sampled = target_depth[yy[candidate],xx[candidate]]
    valid_hit = (target_valid[yy[candidate],xx[candidate]]
                 & np.isfinite(sampled) & (sampled > 0))
    agreement = np.zeros(sampled.shape, bool)
    agreement[valid_hit] = (np.abs(depth[candidate][valid_hit]-sampled[valid_hit])
                          < np.maximum(.5,.01*depth[candidate][valid_hit]))
    result[candidate] = valid_hit & agreement
    return result, {'candidate_pixels':int(candidate.sum()),
                    'out_of_bounds_or_invalid_projection_pixels':int(source.sum()-candidate.sum()),
                    'invalid_target_candidates':int((~valid_hit).sum()),
                    'depth_disagreement_candidates':int((valid_hit & ~agreement).sum())}


def phase_schedule(tissue, frozen, fps=30, ids=IDS):
    if frozen:
        return {'frozen':True, 'cycles':0, 'phase_radians':None,
                'exact_rendered_cycle_boundary_ids':list(ids), 'valid':True}
    if tissue.get('cause') != 'respiration':
        raise ValueError('This prospective QA covers static and respiration programs only')
    f = float(tissue['frequency_hz'])
    phase = 2*np.pi*f*np.asarray(ids)/fps
    cycles = f*(ids[-1]-ids[0])/fps
    valid = abs(cycles-round(cycles)) < 1e-10 and round(cycles) in (2,3)
    # A material phase between rendered times is not fabricated as an image.
    boundaries = [i for i,ph in zip(ids,phase) if abs(ph/(2*np.pi)-round(ph/(2*np.pi))) < 1e-10]
    return {'frozen':False,'cycles':int(round(cycles)), 'frequency_hz':f,
            'phase_radians':phase.tolist(), 'phase_mod_2pi':np.mod(phase,2*np.pi).tolist(),
            'maximum_phase_step_radians':float(np.max(np.diff(phase))),
            'exact_rendered_cycle_boundary_ids':boundaries,
            'unrendered_boundary_note':'D02 intermediate cycle ends are between sampled times; only rendered boundaries are tested in image space.',
            'valid':bool(valid and np.max(np.diff(phase)) < np.pi)}


def rgb_summary(rgb, valid):
    values = rgb[valid]
    return {'shape':list(rgb.shape),'dtype':str(rgb.dtype),
            'foreground_fraction':float(valid.mean()),
            'all_pixel_channels':distribution(rgb),
            'foreground_pixel_channels':distribution(values),
            'foreground_std':float(np.std(values)) if values.size else None,
            'foreground_all_channels_zero_fraction':float(np.all(values == 0,axis=-1).mean()) if values.size else None,
            'foreground_all_channels_255_fraction':float(np.all(values == 255,axis=-1).mean()) if values.size else None}


def check_npz(d, expected):
    """Checks the stored pair against actual EXR/image-derived references."""
    failures = []
    def require(ok, message):
        if not bool(ok): failures.append(message)
    source = expected['source']; visible = expected['visible']
    required = {'image_k','image_next','intrinsic','depth_mm','depth_50mm',
                'observed_flow_gt','camera_flow_gt','tissue_flow_gt','scene_flow_world',
                'visible','static_anchor','deforming','instrument','T_relative','T_k','T_next',
                'source_frame_id','target_frame_id','flow_horizon_frames',
                'source_timestamp_seconds','target_timestamp_seconds'}
    if not required.issubset(d):
        return ['Missing NPZ keys: '+', '.join(sorted(required-set(d)))]
    for key in ('source_frame_id','target_frame_id','flow_horizon_frames'):
        require(np.ndim(d[key])==0 and int(d[key])==expected[key], 'Wrong '+key)
    for key in ('source_timestamp_seconds','target_timestamp_seconds'):
        require(np.ndim(d[key])==0 and abs(float(d[key])-expected[key])<1e-12, 'Wrong '+key)
    for key in ('T_k','T_next','T_relative','intrinsic'):
        require(d[key].shape==expected[key].shape and np.allclose(d[key],expected[key],rtol=0,atol=1e-12), 'Wrong '+key)
    for key in ('image_k','image_next'):
        require(d[key].dtype==np.uint8 and np.array_equal(d[key],expected[key]), 'Wrong decoded BGR '+key)
    depth=expected['depth_mm']
    require(d['depth_mm'].dtype==np.float32 and np.array_equal(d['depth_mm'],depth), 'Depth is not direct float32 EXR camera-z')
    require(np.array_equal(d['depth_50mm'],depth/50.), 'Normalized depth differs')
    for key in ('observed_flow_gt','camera_flow_gt','tissue_flow_gt','scene_flow_world'):
        if d[key].shape != expected[key].shape:
            failures.append('Wrong shape '+key); continue
        require(np.isfinite(d[key][source]).all(), 'Nonfinite valid-source '+key)
        require(np.allclose(d[key][source],expected[key][source],rtol=0,atol=1e-7), 'Wrong EXR-derived '+key)
    require(d['visible'].dtype==np.bool_ and np.array_equal(d['visible'],visible), 'Visibility differs from independent target-raster reference')
    for key in ('static_anchor','deforming','instrument'):
        require(d[key].shape==source.shape and d[key].dtype==np.bool_, 'Invalid Boolean '+key)
    if all(d[k].shape==source.shape and d[k].dtype==np.bool_ for k in ('static_anchor','deforming','instrument')):
        require(np.array_equal(d['static_anchor'] | d['deforming'], source), 'Static/deforming union differs from source validity')
        require(not np.any(d['static_anchor'] & d['deforming']), 'Static/deforming masks overlap')
        require(not np.any(d['instrument']), 'Unexpected instrument labels in clean no-instrument scene')
        if expected['frozen']:
            require(np.array_equal(d['static_anchor'], source), 'Frozen tissue not entirely static')
        else:
            # Both declared respiration programs move every vertex >0.2mm over a full cycle.
            require(not np.any(d['static_anchor']), 'Unexpected static anchors under global respiration')
    if all(d[k].shape==expected[k].shape for k in ('observed_flow_gt','camera_flow_gt','tissue_flow_gt')):
        require(np.allclose(d['observed_flow_gt'][source],d['camera_flow_gt'][source]+d['tissue_flow_gt'][source],rtol=0,atol=1e-7), 'Flow decomposition inconsistent')
    return failures


def load_runtime(scripts):
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        torch.set_num_threads(1)
        import probe_rendered_material as probe
        projection=probe.load_module('batch_actual_projection',Path(scripts)/'derive_ground_truth.py')
        deform=probe.load_module('batch_actual_deform',Path(scripts)/'deformation_utils.py')
        _RUNTIME=(torch,probe,projection,deform)
    return _RUNTIME


def audit_sequence(task):
    sequence,scripts,pairs_root,protocol,options = task
    sequence=Path(sequence); scripts=Path(scripts)
    failures=[]; warnings=[]
    def require(ok,message):
        if not bool(ok):failures.append(message)
    job=json.loads((sequence/'job.json').read_text(encoding='utf8'))
    result={'sequence':str(sequence),'scene_id':job['scene_id'],'condition':job['version'],
            'mesh_id':job.get('mesh_id'),'source_anatomy_id':job.get('source_anatomy_id'),
            'unit_fixture_only':bool(job.get('unit_fixture_only',False)),'model_inference_performed':False}
    try:
        if result['unit_fixture_only'] and not options['allow_unit_fixture']:
            raise ValueError('Unit fixture cannot enter the real-mesh batch denominator')
        contract=validate_render_contract(sequence,job,16)
        require(contract['frame_ids']==IDS and contract['pair_indices']==IDS[:-1], 'Expected 17 frames and 16 native pairs')
        require(job['frames']==257 and job['fps']==30, 'Unexpected duration or FPS')
        if protocol:
            require(contract['renderer_sha256']==protocol['actual_full_tube_pipeline_QA']['render_contract']['renderer_sha256'], 'Renderer differs from frozen protocol')
            if not result['unit_fixture_only']:
                selected={m['mesh_id']:m for m in protocol['split']['selected_new_meshes']}
                require(job.get('mesh_id') in selected, 'Mesh not in prospective selection')
                if job.get('mesh_id') in selected:
                    m=selected[job['mesh_id']]
                    require(job.get('mesh_sha256')==m['mesh_sha256'], 'Registered mesh SHA differs')
                    require(job.get('source_anatomy_id')==m['source_anatomy_id'], 'Source anatomy differs')
        torch,probe,projection,deform=load_runtime(scripts)
        import yaml
        config=yaml.safe_load((sequence/'config.yaml').read_text(encoding='utf8'))
        require(config['labels']==job['labels'],'Exporter config labels differ from render job')
        tissue=job['labels']['tissue'];condition=job['version']
        frozen=condition in ('camera_only','static_static') or tissue['cause']=='static' or tissue.get('amplitude_mm',0)==0
        if 'static_fraction_target' in tissue:raise ValueError('Unsupported frozen-vertex branch')
        phase=phase_schedule(tissue,frozen);require(phase['valid'],'Invalid two/three-cycle material phase schedule')
        K=np.load(sequence/'intrinsic.npy');poses=np.load(sequence/'poses.npy')
        require(poses.shape==(257,4,4) and np.isfinite(poses).all(),'Invalid full raw C2W array')
        require(np.isfinite(K).all() and K.shape==(3,3),'Invalid intrinsics')
        require(np.allclose(poses[:,3,:],[0,0,0,1],atol=1e-10,rtol=0),'Invalid homogeneous row')
        determinants=np.linalg.det(poses[:,:3,:3])
        require(np.allclose(determinants,-1,rtol=0,atol=1e-10),'Changed source fixed-reflection handedness')
        require(np.max(np.abs(np.swapaxes(poses[:,:3,:3],1,2)@poses[:,:3,:3]-np.eye(3)))<1e-10,'Nonorthogonal camera matrices')
        if condition=='tissue_only':require(np.max(np.abs(poses-poses[0]))<1e-12,'Tissue-only C2W not constant')
        result.update({'render_contract_sha256':contract['contract_sha256'],'renderer_sha256':contract['renderer_sha256'],
                       'job_sha256':sha256_file(sequence/'job.json'),'input_sha256':contract['input_sha256'],
                       'camera_determinant_range':[float(determinants.min()),float(determinants.max())],
                       'material_phase':phase})
        def deform_at(points,raw):
            p=torch.from_numpy(np.asarray(points,dtype=np.float32))
            return p.numpy() if frozen else deform.deform_points(p,tissue,raw/30.,'torch').numpy()
        # All stored mesh vertices, not just projected pixel interpolation.
        rest_vertices=np.load(sequence/'rest_vertices.npy');vertices=np.load(sequence/'vertices.npy',mmap_mode='r')
        vertex_ids=np.load(sequence/'vertex_frame_ids.npy')
        require(np.array_equal(vertex_ids,IDS),'Sparse vertex raw IDs differ')
        require(vertices.shape==(17,len(rest_vertices),3),'Unexpected sparse vertex array shape')
        vertex_errors=[]
        for n,raw in enumerate(IDS):
            err=np.linalg.norm(vertices[n]-deform_at(rest_vertices,raw),axis=-1)
            vertex_errors.append({'frame':raw,**distribution(err)})
            require(np.max(err)<1e-4,f'{raw}: stored vertices differ from declared phase/material field')
        vertex_closure=float(np.linalg.norm(vertices[-1]-vertices[0],axis=-1).max())
        require(vertex_closure<1e-4,'Stored material endpoints do not close')
        result['all_vertex_phase_checks']=vertex_errors;result['vertex_endpoint_closure_max_mm']=vertex_closure
        frames={};frame_rows=[]
        for raw in IDS:
            pos,nxt,alpha,rest=projection.read_exr(sequence/'gt'/f'{raw:06d}.exr',include_rest=True)
            uv,z,_=projection.project(pos,poses[raw],K)
            valid=alpha & np.isfinite(pos).all(-1) & np.isfinite(uv).all(-1) & np.isfinite(z) & (z>0)
            material_valid=valid & np.isfinite(rest).all(-1) & np.isfinite(nxt).all(-1)
            require(np.array_equal(material_valid,valid),f'{raw}: invalid material AOV at valid surface')
            raster=audit_raster_pixel_centers(uv,valid)
            rgb=np.asarray(Image.open(sequence/'rgb'/f'{raw:06d}.png').convert('RGB'))
            require(rgb.shape==pos.shape and rgb.dtype==np.uint8,f'{raw}: RGB/Position shape or dtype mismatch')
            source_error=distribution(np.linalg.norm(pos[material_valid]-deform_at(rest[material_valid],raw),axis=-1))
            require(source_error.get('p99',float('inf'))<=options['material_p99_mm'],f'{raw}: source material interpolation exceeds threshold')
            require(valid.any(),f'{raw}: empty foreground')
            rgbstats=rgb_summary(rgb,valid)
            require(rgbstats['foreground_std'] is not None and rgbstats['foreground_std']>0,f'{raw}: constant foreground RGB')
            if valid.mean()<.8:warnings.append(f'{raw}: dense foreground fraction below 0.8; geometry grid fraction is a different statistic')
            frames[raw]=(pos,nxt,alpha,rest,uv,z,valid,raster,rgb)
            frame_rows.append({'frame':raw,'timestamp_seconds':raw/30.,'raster':raster,
                               'RGB':rgbstats,'depth_mm':distribution(z[valid]),
                               'invalid_foreground_position_count':int((alpha & ~valid).sum()),
                               'source_analytic_material_error_mm':source_error,
                               'rgb_relative_path':f'rgb/{raw:06d}.png'})
        probe_report=probe.probe(sequence,scripts,0,16,options['material_p99_mm'])
        require(probe_report['passed'],'Frozen first-pair probe failed')
        result['frozen_probe_first_pair']=probe_report
        pairs=None;meta=None
        if pairs_root:
            pairs=Path(pairs_root)/job['scene_id']/condition
            meta=json.loads((pairs/'metadata.json').read_text(encoding='utf8'))
            require(sorted(int(p.stem) for p in pairs.glob('*.npz'))==IDS[:-1],'Expected exactly 16 exported pairs')
            require(meta.get('cache_version')==CACHE_VERSION,'Wrong exported cache version')
            require(meta.get('render_contract_sha256')==contract['contract_sha256'],'Export contract SHA differs')
            require(meta.get('render_input_sha256')==contract['input_sha256'],'Export input hashes differ')
            if protocol:
                require(meta.get('patched_exporter_sha256')==protocol['corrected_exporter_lineage']['files_sha256']['prepare_training_pairs_v2.py'],'Exporter differs from frozen protocol')
            result['export_metadata_sha256']=sha256_file(pairs/'metadata.json')
            result['exporter_sha256']=meta.get('patched_exporter_sha256')
        rows=[]
        for raw in IDS[:-1]:
            target=raw+16;pos,nxt,alpha,rest,uv0,z0,valid,raster,rgb=frames[raw]
            tpos,_,_,_,tuv,tz,tvalid,traster,trgb=frames[target]
            source=valid & np.isfinite(nxt).all(-1)
            uv1,z1,_=projection.project(nxt,poses[target],K)
            uvf,zf,_=projection.project(pos,poses[target],K)
            flow_source=source & np.isfinite(uvf).all(-1) & np.isfinite(zf) & (zf>0)
            visible,vstats=independent_visibility(uv1-np.asarray(traster['offset_uv']),z1,flow_source,tz,tvalid)
            require(raster['offset_uv']==traster['offset_uv'],f'{raw}: changed pixel-center convention')
            require(visible.any(),f'{raw}: zero visible material correspondences')
            error16=distribution(np.linalg.norm(nxt[source]-deform_at(rest[source],target),axis=-1))
            error1=distribution(np.linalg.norm(nxt[source]-deform_at(rest[source],raw+1),axis=-1))
            require(error16.get('p99',float('inf'))<=options['material_p99_mm'],f'{raw}: next16 material interpolation exceeds threshold')
            total=uv1-uv0;camera=uvf-uv0;tissue_flow=total-camera;scene=nxt-pos
            material_max=float(np.linalg.norm(scene[source],axis=-1).max())
            camera_max=float(np.abs(camera[source]).max())
            if frozen:require(material_max<=1e-4,f'{raw}: frozen material displacement exceeds 1e-4 mm')
            if condition=='tissue_only':require(camera_max<=1e-5,f'{raw}: tissue-only camera flow exceeds 1e-5 px')
            row={'source_frame':raw,'target_frame':target,'source_seconds':raw/30.,'target_seconds':target/30.,
                 'following_vs_horizon16_material_error_mm':error16,'following_vs_horizon1_material_error_mm':error1,
                 'source_pixels':int(source.sum()),'visible_pixels':int(visible.sum()),'visible_fraction':float(visible.sum()/max(source.sum(),1)),
                 'source_positive_target_projection_pixels':int((source & np.isfinite(z1) & (z1>0)).sum()),
                 'material_displacement_mm':distribution(np.linalg.norm(scene[source],axis=-1)),
                 'camera_flow_magnitude_px':distribution(np.linalg.norm(camera[source],axis=-1)),
                 'total_flow_magnitude_px':distribution(np.linalg.norm(total[source],axis=-1)),
                 'tissue_flow_magnitude_px':distribution(np.linalg.norm(tissue_flow[source],axis=-1)),
                 'camera_flow_max_abs_px':camera_max,'material_flow_max_norm_mm':material_max,**vstats}
            if raw==0:
                require(abs(error16['p99']-probe_report['following_vs_horizon16_analytic_material_error_mm']['p99'])<1e-8,'Batch kernel differs from frozen probe material check')
                require(int(visible.sum())==probe_report['target_zbuffer_visible_pixels'],'Batch visibility differs from first-pair probe')
            if pairs:
                path=pairs/f'{raw:06d}.npz'
                with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
                expected={'source':source,'visible':visible,'frozen':frozen,'source_frame_id':raw,'target_frame_id':target,'flow_horizon_frames':16,
                          'source_timestamp_seconds':raw/30.,'target_timestamp_seconds':target/30.,'T_k':poses[raw],'T_next':poses[target],
                          'T_relative':np.linalg.inv(poses[target])@poses[raw],'intrinsic':K,'image_k':rgb[...,::-1],'image_next':trgb[...,::-1],
                          'depth_mm':np.where(source,z0,0).astype(np.float32),'observed_flow_gt':total,'camera_flow_gt':camera,
                          'tissue_flow_gt':tissue_flow,'scene_flow_world':scene}
                errors=check_npz(d,expected);failures.extend(f'{raw}: {s}' for s in errors)
                row['export_QA']={'passed':not errors,'failures':errors,'npz_sha256':sha256_file(path),
                                  'visibility_disagreement_pixels':int(np.count_nonzero(d['visible']!=visible)) if 'visible' in d and d['visible'].shape==visible.shape else None}
            rows.append(row)
        closure=[]
        if condition=='tissue_only':
            boundaries=phase['exact_rendered_cycle_boundary_ids']
            for raw in boundaries[1:]:
                a,b=frames[boundaries[0]],frames[raw];both=a[6]&b[6]
                errors=distribution(np.linalg.norm(a[0][both]-b[0][both],axis=-1))
                iou=float(both.sum()/max((a[6]|b[6]).sum(),1))
                require(errors.get('p99',float('inf'))<=options['material_p99_mm'] and iou>=.99,f'{raw}: tissue-only EXR cycle closure failed')
                closure.append({'from_frame':boundaries[0],'to_frame':raw,'position_error_mm':errors,'valid_mask_iou':iou})
        else:
            closure=[{'status':'not compared at same raster because camera moves; material mesh endpoints checked separately'}]
        result.update({'frames':frame_rows,'pairs':rows,'tissue_only_rendered_cycle_closure':closure,
                       'frames_verified':17,'pairs_verified':16,'export_pairs_verified':16 if pairs else 0})
        # Rehash the small contract after reads; record it for an immutable input freeze.
        require(sha256_file(sequence/'render_contract.json')==contract['contract_sha256'],'Render contract changed during QA')
    except Exception as error:
        failures.append('Fatal: '+repr(error))
    result.update({'passed':not failures,'failures':failures,'warnings':warnings})
    return result


def discover(root):
    root=Path(root)
    paths=[root/'job.json'] if (root/'job.json').is_file() else sorted(root.glob('*/*/job.json'))
    return [str(p.parent.resolve()) for p in paths]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequences-root',type=Path,required=True);p.add_argument('--scripts',type=Path,required=True)
    p.add_argument('--pairs-root',type=Path);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--expected-sequences',type=int,default=40);p.add_argument('--allow-unit-fixture',action='store_true')
    p.add_argument('--material-p99-mm',type=float,default=.15)
    a=p.parse_args()
    if a.workers<1 or a.workers>4:raise ValueError('Use one to four workers')
    if a.material_p99_mm<=0:raise ValueError('Positive material QA tolerance required')
    protocol=json.loads(a.protocol.read_text(encoding='utf8'))
    expected_code=protocol['corrected_exporter_lineage']['files_sha256']
    for name in ('probe_rendered_material.py','render_material_contract.py','visibility_from_target_zbuffer.py'):
        if sha256_file(Path(__file__).with_name(name))!=expected_code[name]:
            raise ValueError('Frozen QA dependency changed: '+name)
    recovered=protocol['generator_recovery']['actual_files_sha256']
    for name in ('derive_ground_truth.py','deformation_utils.py'):
        if sha256_file(a.scripts/name)!=recovered[name]:
            raise ValueError('Recovered actual source changed: '+name)
    paths=discover(a.sequences_root)
    if not paths:raise ValueError('No rendered jobs found')
    options={'allow_unit_fixture':a.allow_unit_fixture,'material_p99_mm':a.material_p99_mm}
    tasks=[(s,str(a.scripts.resolve()),str(a.pairs_root.resolve()) if a.pairs_root else None,protocol,options) for s in paths]
    # Avoid multiplicative BLAS/OpenMP thread pools within the four workers.
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    if a.workers==1:
        results=[audit_sequence(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
            results=[]
            for r in pool.map(audit_sequence,tasks):
                results.append(r);print(json.dumps({'completed':len(results),'total':len(tasks),'scene':r['scene_id'],'passed':r['passed']}),flush=True)
    failures=[]
    if len(paths)!=a.expected_sequences:failures.append(f'Expected {a.expected_sequences} sequences, found {len(paths)}; incomplete denominators cannot pass')
    keys=[r['scene_id']+'__'+r['condition'] for r in results]
    if len(keys)!=len(set(keys)):failures.append('Duplicate scene-condition identity')
    if a.expected_sequences==40 and not a.allow_unit_fixture:
        expected=set()
        for mesh in protocol['split']['target_new_mesh_ids']:
            expected.update(f'{mesh}_P{n:02d}_D00__camera_only' for n in range(1,7))
            expected.update(f'{mesh}_P00_D{d:02d}__tissue_only' for d in (1,2))
            expected.update(f'{mesh}_P{n:02d}_D{d:02d}__both' for n in range(1,7) for d in (1,2))
        if set(keys)!=expected:failures.append('Sequence identities do not match frozen 2-mesh factorial design')
    if not all(r['passed'] for r in results):failures.append('One or more sequence-level checks failed; see retained per-pair failures')
    report={'audit_type':'actual_rendered_and_exported_new_sequence_QA_not_model_result',
            'model_inference_performed':False,'protocol_id':protocol['protocol_id'],'protocol_sha256':sha256_file(a.protocol),
            'script_sha256':sha256_file(__file__),'frozen_probe_sha256':sha256_file(Path(__file__).with_name('probe_rendered_material.py')),
            'actual_projection_source_sha256':sha256_file(a.scripts/'derive_ground_truth.py'),
            'actual_deformation_source_sha256':sha256_file(a.scripts/'deformation_utils.py'),
            'expected_sequences':a.expected_sequences,'sequence_count':len(results),'passed_sequences':sum(r['passed'] for r in results),
            'frames_verified':sum(r.get('frames_verified',0) for r in results),'pairs_verified':sum(r.get('pairs_verified',0) for r in results),
            'export_pairs_verified':sum(r.get('export_pairs_verified',0) for r in results),
            'thresholds':{'material_interpolation_p99_mm':a.material_p99_mm,'frozen_material_max_mm':1e-4,'fixed_camera_max_px':1e-5,'stored_vertex_max_error_mm':1e-4},
            'interpretation':'Material interpolation tolerance is a render/mesh QA bound, not model accuracy. Full RGB contact sheets require human review. Two regional meshes share one source anatomy.',
            'all_sequences':results,'failures':failures,'passed':not failures}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('passed','sequence_count','passed_sequences','pairs_verified','export_pairs_verified','failures')},indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
