"""Frozen nine-frame VGGT/StreamVGGT comparisons on a verified NPZ manifest.

Translation metrics are withheld: independently scaled windows cannot supply a
metric trajectory. No convention or scale is selected against reference poses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
from evaluate_pose_manifest import load_sequence, validate_manifest, angles, so3, summarize, sha256, write_json
from native_cycle_core import plan_windows


def relative_from_w2c(w2c):
    w=np.asarray(w2c,dtype=np.float64)
    if w.ndim!=3 or w.shape[1:] not in [(3,4),(4,4)] or not np.isfinite(w).all():
        raise ValueError('Invalid external camera output')
    if w.shape[1]==3:
        w=np.concatenate([w,np.broadcast_to([[[0.,0.,0.,1.]]],(len(w),1,4))],axis=1)
    if not np.allclose(w[:,3,:],[0,0,0,1],rtol=0,atol=1e-7):raise ValueError('Nonhomogeneous external poses')
    if np.any(np.linalg.det(w[:,:3,:3])<=1e-6):raise ValueError('Degenerate/improper external rotations')
    if not np.allclose(w[:,:3,:3] @ w[:,:3,:3].transpose(0,2,1),np.eye(3),rtol=0,atol=1e-3):
        raise ValueError('Nonorthogonal external camera rotations')
    return w[1:] @ np.linalg.inv(w[:-1])


def score_rotation_only(gt_c2w,relative):
    """Do not construct a trajectory from independently scaled window translations."""
    gt=np.asarray(gt_c2w,dtype=np.float64);relative=np.asarray(relative,dtype=np.float64)
    if gt.ndim!=3 or gt.shape[1:]!=(4,4) or len(gt)<2 or relative.shape!=(len(gt)-1,4,4):
        raise ValueError('Pose count/shape mismatch')
    if not np.isfinite(gt).all() or not np.isfinite(relative).all():raise ValueError('Nonfinite poses')
    truth=np.linalg.inv(gt[1:]) @ gt[:-1]
    reference=so3(truth[:,:3,:3]);prediction=so3(relative[:,:3,:3])
    reference_angle=angles(reference);prediction_angle=angles(prediction)
    error=angles(reference.transpose(0,2,1) @ prediction)
    return {'frames':len(gt),'pairs':len(gt)-1,'rpe_r':float(error.mean()),
            'pair_rotation_error':error.tolist(),'pair_gt_rotation':reference_angle.tolist(),
            'pair_pred_rotation':prediction_angle.tolist(),
            'gt_rotation_degrees':float(reference_angle.mean()),
            'pred_rotation_degrees':float(prediction_angle.mean()),
            'rotation_ratio':float(prediction_angle.mean()/reference_angle.mean()) if reference_angle.mean()>1e-7 else None,
            'identity_rpe_r':float(reference_angle.mean()),
            'translation_error_mm':None,'path_ratio':None,'ate_sim3_mm':None,'predicted_path_mm':None,
            'ate_undefined_reason':'independent_unscaled_external_windows'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--method',choices=['vggt','streamvggt'],required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--repository')
    p.add_argument('--checkpoint')
    p.add_argument('--expected-checkpoint-sha256',help='Optional frozen preflight identity; never select weights against test scores')
    a=p.parse_args()
    dest=Path(a.output).resolve();dest.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path(a.manifest).read_text());records=validate_manifest(manifest)
    import torch
    from PIL import Image
    torch.manual_seed(20261121);np.random.seed(20261121);torch.set_num_threads(4)
    root=Path('/data/egorecon/sota')
    repo=Path(a.repository or root/('VGGT' if a.method=='vggt' else 'StreamVGGT/src')).resolve()
    sys.path.insert(0,str(repo))
    if a.method=='vggt':
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        import vggt.models.vggt as implementation_module
        model=VGGT()
        ckpt=Path(a.checkpoint or root/'vggt_weights/model.pt')
    else:
        from streamvggt.models.streamvggt import StreamVGGT
        from streamvggt.utils.load_fn import load_and_preprocess_images
        from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
        import streamvggt.models.streamvggt as implementation_module
        model=StreamVGGT()
        ckpt=Path(a.checkpoint or root/'StreamVGGT/ckpt/checkpoints.pth')
    if not Path(implementation_module.__file__).resolve().is_relative_to(repo):
        raise RuntimeError('External model imported from a different repository')
    checkpoint_hash=sha256(ckpt)
    if a.expected_checkpoint_sha256 and checkpoint_hash!=a.expected_checkpoint_sha256:
        raise ValueError('Checkpoint identity differs from frozen preflight')
    state=torch.load(ckpt,map_location='cpu',weights_only=False)
    model.load_state_dict(state.get('model',state),strict=True)
    del state
    model=model.cuda().eval()
    provenance={'method':a.method,'checkpoint':str(ckpt),'checkpoint_sha256':checkpoint_hash,
                'manifest_sha256':sha256(a.manifest),'precision':'bf16','seed':20261121,
                'context_frames':9,'preprocessing':'official load_and_preprocess_images(mode=crop), width518',
                'input_matching':'identical raw RGB/frame IDs/timestamps; method-native preprocessing differs from XL320x256',
                'crop_note':'For320x256 source images, official width518 resizing rounds height to420; no height crop occurs.',
                'camera_convention':'official OpenCV W2C; relative = W2C_next @ inverse(W2C_current)',
                'stream_mode':'inference() sequential KV cache reset per nine-frame window' if a.method=='streamvggt' else 'joint nine-frame forward',
                'translation_policy':'withheld: uncalibrated scale and independent window gauges',
                'source_sha256':{str(x.relative_to(repo)):sha256(x) for x in repo.rglob('*.py') if x.is_file()},
                'runner_sha256':sha256(__file__),'torch_version':torch.__version__}
    write_json(dest/'provenance.json',provenance)
    rows={};verified_records={};start=time.time()
    with tempfile.TemporaryDirectory(prefix='egorecon_native_rgb_') as temp:
        temp=Path(temp)
        for sid,record in records.items():
            try:
                rgb,gt,K,verified=load_sequence(record)
                paths=[]
                for i,im in enumerate(rgb):
                    f=temp/f'{i:06d}.png';Image.fromarray(im).save(f);paths.append(str(f))
                windows,coverage=plan_windows(len(rgb)-1,8,'all_nonoverlap8_plus_tail')
                relative=np.full((len(rgb)-1,4,4),np.nan);journal=[]
                for win in windows:
                    ids=win['pair_indices'];frame_ids=ids+[ids[-1]+1]
                    images=load_and_preprocess_images([paths[i] for i in frame_ids],mode='crop').cuda()
                    if images.ndim!=4 or images.shape[0]!=len(frame_ids) or images.shape[1]!=3:
                        raise ValueError('Official preprocessing changed frame order/count/channel contract')
                    if not torch.isfinite(images).all() or images.min()<0 or images.max()>1:
                        raise ValueError('Official preprocessing must return finite RGB values in[0,1]')
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        if a.method=='vggt':
                            prediction=model(images)
                            encoded=prediction['pose_enc']
                        else:
                            views=[{'img':images[i][None]} for i in range(len(images))]
                            prediction=model.inference(views)
                            encoded=torch.stack([r['camera_pose'].squeeze(0) for r in prediction.ress])[None]
                        ext,_=pose_encoding_to_extri_intri(encoded,images.shape[-2:])
                    transforms=relative_from_w2c(ext[0].float().cpu().numpy())
                    if len(transforms)!=len(ids):raise ValueError('External pose count differs from frozen input')
                    for local,index in enumerate(ids):
                        if index in win['owned_pair_indices']:relative[index]=transforms[local]
                    journal.append({'frame_indices':frame_ids,'owned_pairs':win['owned_pair_indices'],
                                    'source_frame_ids':[record['frame_ids'][i] for i in frame_ids],
                                    'timestamps_seconds':[record['timestamps_seconds'][i] for i in frame_ids],
                                    'processed_shape':list(images.shape),'relative':transforms.tolist()})
                    del prediction,encoded,images,ext
                row=score_rotation_only(gt,relative)
                row.update(status='complete',translation_units='arbitrary; metrics withheld',coverage=coverage,
                           identity_rpe_r=float(np.mean(row['pair_gt_rotation'])))
                filename=hashlib.sha256(sid.encode()).hexdigest()[:16]
                np.savez_compressed(dest/f'{filename}_poses.npz',relative=relative)
                write_json(dest/f'{filename}_windows.json',{'sequence_id':sid,'windows':journal})
                row['pose_file']=f'{filename}_poses.npz';row['windows_file']=f'{filename}_windows.json'
                verified_records[sid]=verified
            except Exception as error:
                row={'status':'failed','error':f'{type(error).__name__}: {error}'}
                torch.cuda.empty_cache()
            rows[sid]=row
            write_json(dest/'verified_manifest.json',{'sequences':verified_records})
            write_json(dest/'results.json',{'status':'running','provenance':provenance,'sequences':rows,'groups':summarize(rows,records)})
            print(a.method,sid,row['status'],row.get('rpe_r',row.get('error')),flush=True)
    status='complete' if len(rows)==len(records) and all(r['status']=='complete' for r in rows.values()) else 'incomplete'
    write_json(dest/'results.json',{'status':status,'provenance':provenance,'sequences':rows,
                                  'groups':summarize(rows,records),'elapsed_seconds':time.time()-start})
    if status!='complete':raise SystemExit('External inference incomplete; failed cases retained')


if __name__=='__main__':main()
