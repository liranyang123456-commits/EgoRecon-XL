"""Evaluate a frozen NPZ frame manifest; never select conventions using GT.

Network inputs: RGB and K only. GT is used for manifest verification and scoring.
Pure NumPy/SciPy metric functions are importable without CUDA or PyTorch.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
from native_cycle_core import plan_windows


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path)
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def validate_manifest(manifest):
    records=manifest['sequences']
    if not records:raise ValueError('Empty manifest')
    if manifest.get('failures') or manifest.get('failed_sequence_count',0):
        raise ValueError('Manifest has failed inputs; do not silently evaluate only the surviving subset')
    if manifest.get('declared_sequence_count',len(records))!=len(records):
        raise ValueError('Declared sequence denominator differs from available inputs')
    return records


def so3(matrices):
    x=np.asarray(matrices,dtype=np.float64)
    if x.shape[-2:]!=(3,3) or not np.isfinite(x).all():raise ValueError('Invalid rotation matrices')
    u,_,vt=np.linalg.svd(x)
    sign=np.broadcast_to(np.eye(3),x.shape).copy()
    sign[...,-1,-1]=np.linalg.det(u@vt)
    return u@sign@vt


def angles(matrices):
    return np.degrees(Rotation.from_matrix(so3(matrices)).magnitude())


def chain_c2w(relative_k_to_next):
    poses=[np.eye(4)]
    for transform in relative_k_to_next:poses.append(poses[-1]@np.linalg.inv(transform))
    return np.stack(poses)


def score_pose(gt_c2w,relative,seed_rotation=None):
    gt=np.asarray(gt_c2w,dtype=np.float64)
    pred=np.asarray(relative,dtype=np.float64).copy()
    n=len(gt)-1
    if n<1 or gt.shape!=(n+1,4,4) or pred.shape!=(n,4,4):raise ValueError('Pose count/shape mismatch')
    if not np.isfinite(gt).all() or not np.isfinite(pred).all():raise ValueError('Nonfinite poses')
    pred[:,:3,:3]=so3(pred[:,:3,:3])
    truth=np.linalg.inv(gt[1:])@gt[:-1]
    gr=so3(truth[:,:3,:3]);pr=pred[:,:3,:3]
    ge,pe=angles(gr),angles(pr)
    errors=angles(gr.transpose(0,2,1)@pr)
    poses=chain_c2w(pred)
    gt_path=float(np.linalg.norm(np.diff(gt[:,:3,3],axis=0),axis=-1).sum())
    pred_path=float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=-1).sum())
    x,y=poses[:,:3,3],gt[:,:3,3]
    xc,yc=x-x.mean(0),y-y.mean(0)
    pred_variance=float(np.sum(xc*xc)/len(x))
    ate=None;ate_reason=None
    if gt_path<=1e-7:ate_reason='zero_reference_translation_path'
    elif pred_variance<=1e-20:ate_reason='zero_predicted_translation_variance'
    else:
        u,sv,vt=np.linalg.svd(yc.T@xc/len(x))
        sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt)
        scale=float((sv*np.diag(sign)).sum()/pred_variance)
        fitted=(scale*(u@sign@vt)@xc.T).T+y.mean(0)
        ate=float(np.sqrt(np.mean(np.sum((fitted-y)**2,axis=-1))))
    record={'frames':n+1,'pairs':n,'rpe_r':float(errors.mean()),
            'pair_rotation_error':errors.tolist(),'pair_gt_rotation':ge.tolist(),
            'pair_pred_rotation':pe.tolist(),'gt_rotation_degrees':float(ge.mean()),
            'pred_rotation_degrees':float(pe.mean()),
            'rotation_ratio':float(pe.mean()/ge.mean()) if ge.mean()>1e-7 else None,
            'translation_error_mm':float(np.linalg.norm(pred[:,:3,3]-truth[:,:3,3],axis=-1).mean()),
            'gt_path_mm':gt_path,'predicted_path_mm':pred_path,
            'path_ratio':pred_path/gt_path if gt_path>1e-7 else None,
            'ate_sim3_mm':ate,'ate_undefined_reason':ate_reason}
    if seed_rotation is not None:
        sr=so3(seed_rotation)
        if sr.shape!=gr.shape:raise ValueError('Seed/final count mismatch')
        record['head_rpe_r']=float(angles(gr.transpose(0,2,1)@sr).mean())
        record['final_minus_head_rpe_r']=record['rpe_r']-record['head_rpe_r']
    return record,poses


def load_sequence(rec):
    paths=rec['source_files'];ids=rec['frame_ids'];times=rec['timestamps_seconds']
    if not (len(paths)==len(ids)==len(times)>1):raise ValueError('Frame metadata length mismatch')
    if np.any(np.diff(ids)<=0) or np.any(np.diff(times)<=0):raise ValueError('Non-increasing timestamps/IDs')
    fields=rec.get('frame_source_fields',[{'image':'image_k','pose':'T_k'} for _ in paths])
    if len(fields)!=len(paths):raise ValueError('Frame-source-field count mismatch')
    images=[];poses=[];rgb_hashes=[];intrinsics=[]
    for path,field in zip(paths,fields):
        if isinstance(field,str):field={'image':field,'pose':'T_next' if field=='image_next' else 'T_k'}
        if field not in ({'image':'image_k','pose':'T_k'},{'image':'image_next','pose':'T_next'}):
            raise ValueError('Unsupported RGB/pose source pairing')
        with np.load(path,allow_pickle=False) as data:
            rgb=data[field['image']][...,::-1].copy()
            pose=np.asarray(data[field['pose']],dtype=np.float64)
            K=np.asarray(data['intrinsic'],dtype=np.float64)
        if rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected BGR uint8 NPZ input')
        images.append(rgb);poses.append(pose);intrinsics.append(K)
        rgb_hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
    gt=np.stack(poses);K=intrinsics[0]
    if K.shape!=(3,3) or not all(np.array_equal(k,K) for k in intrinsics):raise ValueError('Intrinsics change within clip')
    if not np.isfinite(gt).all() or not np.isfinite(K).all():raise ValueError('Nonfinite GT/calibration')
    if K[0,0]<=0 or K[1,1]<=0 or abs(np.linalg.det(K))<1e-12:raise ValueError('Invalid intrinsics')
    if 'intrinsic' in rec and not np.array_equal(K,np.asarray(rec['intrinsic'])):
        raise ValueError('Frozen intrinsic matrix mismatch')
    raw_gt_digest=hashlib.sha256(np.ascontiguousarray(gt).tobytes()).hexdigest()
    if rec.get('gt_camera_trace_sha256',raw_gt_digest)!=raw_gt_digest:
        raise ValueError('Frozen raw GT camera trace hash mismatch')
    det=np.linalg.det(gt[:,:3,:3])
    reflection=np.eye(4)
    if np.all(det<0):reflection=np.diag([-1.,1.,1.,1.]);gt=reflection@gt
    elif not np.all(det>0):raise ValueError('Inconsistent camera handedness')
    if not np.allclose(gt[:,:3,:3]@gt[:,:3,:3].transpose(0,2,1),np.eye(3),atol=1e-5):
        raise ValueError('GT rotations are not orthonormal')
    if not np.allclose(gt[:,3,:],[0,0,0,1],atol=1e-8):raise ValueError('Invalid homogeneous GT poses')
    if 'rgb_sha256' in rec and rec['rgb_sha256']!=rgb_hashes:raise ValueError('Input RGB hash mismatch')
    if 'gt_c2w' in rec and not np.allclose(gt,np.asarray(rec['gt_c2w']),atol=1e-8,rtol=0):
        raise ValueError('Frozen GT manifest mismatch')
    verified={**rec,'rgb_sha256':rgb_hashes,'gt_c2w':gt.tolist(),'intrinsic':K.tolist(),
              'world_reflection':reflection.tolist()}
    return np.stack(images),gt,K,verified


METRICS=['rpe_r','rotation_ratio','translation_error_mm','path_ratio','ate_sim3_mm','head_rpe_r']


def summarize(rows,records):
    groups={'all':list(records)}
    for field in ['condition','mesh_id','camera_program_id']:
        values=sorted({str(r.get(field,'unspecified')) for r in records.values()})
        for value in values:groups[field+':'+value]=[n for n,r in records.items() if str(r.get(field,'unspecified'))==value]
    result={}
    for name,members in groups.items():
        ok=[rows[n] for n in members if n in rows and rows[n].get('status')=='complete']
        metrics={}
        for metric in METRICS:
            values=[r[metric] for r in ok if r.get(metric) is not None]
            subset_mean=float(np.mean(values)) if values else None
            metrics[metric]={'n_valid':len(values),'mean':subset_mean if len(ok)==len(members) else None,
                             'mean_valid_subset':subset_mean,
                             'median':float(np.median(values)) if values else None}
        result[name]={'n_expected':len(members),'n_success':len(ok),
                      'n_failed_or_missing':len(members)-len(ok),'metrics':metrics}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--implementation-dir',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--expected-checkpoint-sha256',help='Frozen checkpoint identity from remote preflight')
    parser.add_argument('--model-config',type=Path,required=True,help='Resolved config with model dictionary')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--context',type=int,default=9)
    parser.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.context<2 or args.context>32:parser.error('Context must be 2..32')
    if args.output.exists():parser.error('Output already exists: choose a fresh directory')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    records=validate_manifest(manifest)
    checkpoint_digest=sha256(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_digest!=args.expected_checkpoint_sha256:
        parser.error('Checkpoint identity differs from frozen preflight')
    cfg=json.loads(args.model_config.read_text(encoding='utf-8'))['model']
    import torch
    sys.path.insert(0,str(args.implementation_dir.resolve()))
    from egorecon_xl_model import EgoReconXL
    torch.set_num_threads(4);torch.manual_seed(20261121);np.random.seed(20261121)
    model=EgoReconXL(**{**cfg,'pretrained':False}).to(args.device).eval()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'],strict=True);del checkpoint
    args.output.mkdir(parents=True)
    provenance={'status':'running','manifest_sha256':sha256(args.manifest),
                'checkpoint_sha256':checkpoint_digest,'checkpoint':str(args.checkpoint),
                'config_sha256':sha256(args.model_config),'context':args.context,
                'precision':args.precision,'seed':20261121,'gt_used_for_model_input':False,
                'code_sha256':{f.name:sha256(f) for f in args.implementation_dir.glob('*.py')},
                'evaluator_sha256':sha256(__file__),'torch':torch.__version__,
                'sampling':'full 8-pair windows plus full tail; first-window ownership prevents duplicate scoring',
                'score_direction':'T_k_to_next = inv(C2W_next) @ C2W_k; no GT-selected inversion'}
    write_json(args.output/'provenance.json',provenance)
    cached={}
    def capture(_,inputs,output):cached['rotvec']=output['rotation_vector'].detach().float().cpu().numpy()[0]
    handle=model.pose.register_forward_hook(capture)
    rows={};verified={};start=time.time()
    for name,record in sorted(records.items()):
        begin_time=time.time()
        try:
            images,gt,K,actual=load_sequence(record)
            rotations=[];translations=[];seeds=[]
            window_plan,coverage=plan_windows(len(images)-1,args.context-1)
            for window in window_plan:
                begin=window['start_pair']
                block=images[begin:begin+args.context].astype(np.float32)/255
                block=(block-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                x=torch.from_numpy(block.transpose(0,3,1,2).copy())[None].to(args.device)
                calibration=torch.as_tensor(K,dtype=torch.float32,device=args.device)[None,None]
                with torch.inference_mode(),torch.autocast(device_type=torch.device(args.device).type,
                          dtype=torch.bfloat16,enabled=args.precision=='bf16'):
                    output=model(x,calibration)
                owned=np.asarray(window['owned_pair_indices'])-begin
                rotations.extend(output['rotation'][0].float().cpu().numpy()[owned])
                translations.extend(output['translation'][0].float().cpu().numpy()[owned])
                seeds.extend(cached.pop('rotvec')[owned])
                del output,x,calibration
            relative=np.tile(np.eye(4),(len(rotations),1,1))
            relative[:,:3,:3]=np.asarray(rotations);relative[:,:3,3]=np.asarray(translations)
            metrics,poses=score_pose(gt,relative,Rotation.from_rotvec(np.asarray(seeds)).as_matrix())
            identity,_=score_pose(gt,np.tile(np.eye(4),(len(gt)-1,1,1)))
            metrics.update({'status':'complete','seconds':time.time()-begin_time,
                            'identity_rpe_r':identity['rpe_r'],'source_sequence':name,
                            'window_plan':window_plan,'coverage':coverage})
            # Manifest names cannot escape the fresh output directory.
            safe=hashlib.sha256(name.encode()).hexdigest()[:24]
            np.savez_compressed(args.output/(safe+'_poses.npz'),c2w=poses,relative=relative,
                                head_rotation=Rotation.from_rotvec(np.asarray(seeds)).as_matrix())
            metrics['pose_file']=safe+'_poses.npz';rows[name]=metrics;verified[name]=actual
        except Exception as error:
            rows[name]={'status':'failed','error_type':type(error).__name__,'error':str(error),
                        'seconds':time.time()-begin_time}
        write_json(args.output/'per_sequence.json',rows)
        write_json(args.output/'verified_manifest.json',{'sequences':verified})
        write_json(args.output/'summary.json',summarize(rows,records))
        print(json.dumps({'sequence':name,'status':rows[name]['status'],
                          'done':len(rows),'expected':len(records)},allow_nan=False),flush=True)
    handle.remove()
    failures=sum(r['status']!='complete' for r in rows.values())
    provenance.update(status='complete_with_failures' if failures else 'complete',
                      elapsed_seconds=time.time()-start,failures=failures)
    write_json(args.output/'provenance.json',provenance)
    if failures:raise SystemExit(2)


if __name__=='__main__':main()
