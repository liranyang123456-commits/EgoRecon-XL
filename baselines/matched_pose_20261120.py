import os, sys, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path('/data/egorecon')
OUT=ROOT/'sota/matched_pose_20261120'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'workspace/scripts'))
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)

def manifest():
    records={}
    for seq in sorted((ROOT/'sota/sota_benchmark').iterdir()):
        paths=sorted((seq/'images_train').glob('*.png'))
        if not paths: continue
        scene,version=seq.name.split('__')
        frames=[]
        poses=[]
        for p in paths:
            f=int(p.stem)
            src=ROOT/'data/training_pairs/expanded_v2_stride16_v2'/scene/version/f'{f:06d}.npz'
            with np.load(src) as d:
                poses.append(d['T_k'])
                K=d['intrinsic']
                rgb=np.asarray(Image.open(p).convert('RGB'))
                assert np.array_equal(rgb,d['image_k'][...,::-1]), (seq.name,f,'RGB mismatch')
            frames.append(dict(id=f,timestamp_seconds=f/30,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        poses=np.stack(poses)
        if np.linalg.det(poses[0,:3,:3]) < 0:
            poses=np.diag([-1.,1.,1.,1.])@poses
        assert np.allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-5)
        records[seq.name]=dict(frames=frames,intrinsics=K.tolist(),gt_c2w=poses.tolist())
    (OUT/'manifest.json').write_text(json.dumps(records,indent=2))
    return records

def evaluate(gt,pred):
    assert gt.shape==pred.shape and np.isfinite(pred).all()
    dg=np.linalg.inv(gt[:-1])@gt[1:]
    dp=np.linalg.inv(pred[:-1])@pred[1:]
    dr=np.linalg.inv(dg)@dp
    angle=np.degrees(np.arccos(np.clip((np.trace(dr[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
    return dict(rpe_r=float(angle.mean()),pair_rotation_degrees=angle.tolist(),frames=len(gt))

def run(method, records):
    if method=='xl':
        from egorecon_xl_model import EgoReconXL
        checkpoint=ROOT/'runs/xl_expanded_clean/checkpoint_step0100000.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        config=json.load(open(ROOT/'runs/xl_expanded_clean/resolved_config.json'))
        model=EgoReconXL(**{**config['model'],'pretrained':False}).cuda().eval()
        model.load_state_dict(state['model'])
        (OUT/'xl_checkpoint.json').write_text(json.dumps(dict(path=str(checkpoint),step=state['step'],sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())))
        del state
    elif method=='omega':
        sys.path.insert(0,str(ROOT/'sota/vggt-omega'))
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        model=VGGTOmega().eval()
        incompat=model.load_state_dict(torch.load(ROOT/'sota/vggt_omega_1b_512.pt',map_location='cpu',weights_only=True),strict=False)
        print(incompat,flush=True)
        model=model.cuda()
    elif method=='vggt':
        sys.path.insert(0,str(ROOT/'sota/VGGT'))
        from vggt.models.vggt import VGGT
        from run_vggt_bench import run_vggt
        model=VGGT()
        sd=torch.load(ROOT/'sota/vggt_weights/model.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(sd.get('model',sd))
        model=model.cuda().eval()
        del sd
    elif method=='reloc3r':
        sys.path.insert(0,str(ROOT/'sota/Endo_FASt3r'))
        from reloc3r.reloc3r_relpose import Reloc3rRelpose
        from run_reloc3r_bench import load_view
        model=Reloc3rRelpose(img_size=512).cuda().eval()
        sd=torch.load(ROOT/'sota/reloc3r_weights/Reloc3r-512.pth',map_location='cpu',weights_only=False)
        print(model.load_state_dict(sd.get('model',sd),strict=False),flush=True)
        del sd
    elif method=='monst3r':
        sys.path.insert(0,str(ROOT/'sota/MonST3R'))
        os.chdir(ROOT/'sota/MonST3R')
        from dust3r.model import AsymmetricCroCo3DStereo
        from run_monst3r_bench import run_monst3r
        folder=ROOT/'sota/monst3r_weights'
        ckpts=sorted(folder.glob('*.pth'))+sorted(folder.glob('*.pt'))
        model=AsymmetricCroCo3DStereo.from_pretrained(str(ckpts[0]) if ckpts else str(folder)).cuda().eval()
    suffix=os.environ.get("MATCH_SHARD", "")
    report_path=OUT/f"{method}{suffix}.json"
    report=json.load(open(report_path)) if report_path.exists() else {}
    for index,(name,rec) in enumerate(records.items()):
        if suffix and index % 2 != int(suffix): continue
        if name in report: continue
        paths=[x['path'] for x in rec['frames']]
        gt=np.array(rec['gt_c2w'])
        print('START',method,name,flush=True)
        start=time.time()
        if method=='xl':
            rgb=np.stack([np.array(Image.open(p).convert('RGB')) for p in paths]).astype(np.float32)/255
            rgb=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            x=torch.from_numpy(rgb.transpose(0,3,1,2).copy())[None].cuda()
            K=torch.tensor(rec['intrinsics'],dtype=torch.float32)[None,None].cuda()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(x,K)
            R=output['rotation'][0].float().cpu().numpy()
            t=output['translation'][0].float().cpu().numpy()
            pred=[np.eye(4)]
            for r,tr in zip(R,t):
                rel=np.eye(4);rel[:3,:3]=r;rel[:3,3]=tr
                pred.append(pred[-1]@np.linalg.inv(rel))
            pred=np.stack(pred)
            del output,x
        elif method=='omega':
            chunks=[]
            for begin in range(0,len(paths)-1,11):
                blk=paths[begin:begin+12]
                x=load_and_preprocess_images(blk,image_resolution=512).cuda()
                with torch.inference_mode():
                    output=model(x)
                ext,_=encoding_to_camera(output['pose_enc'],output['images'].shape[-2:])
                ext=ext[0].float().cpu().numpy()
                w2c=np.tile(np.eye(4),(len(ext),1,1));w2c[:,:3]=ext
                pose=np.linalg.inv(w2c)
                if chunks:
                    align=chunks[-1][-1]@np.linalg.inv(pose[0])
                    pose=(align@pose)[1:]
                chunks.append(pose)
                del output,x
            pred=np.concatenate(chunks)
        elif method=='vggt':
            pred=run_vggt(model,[np.array(Image.open(p)) for p in paths])
        elif method=='reloc3r':
            pred=[np.eye(4)]
            with torch.inference_mode():
                for a,b in zip(paths[:-1],paths[1:]):
                    output,_=model({'img':load_view(a).cuda()},{'img':load_view(b).cuda()})
                    rel=output['pose'][0].float().cpu().numpy().reshape(4,4)
                    pred.append(pred[-1]@rel)
            pred=np.stack(pred)
        elif method=='monst3r':
            pred=run_monst3r(model,paths)
        np.save(OUT/f'{method}__{name}.npy',pred)
        report[name]=evaluate(gt,pred)
        report[name]['seconds']=time.time()-start
        report_path.write_text(json.dumps(report,indent=2))
        print('DONE',method,name,report[name]['rpe_r'],flush=True)
        torch.cuda.empty_cache()
    print('COMPLETE',method,flush=True)

if __name__=='__main__':
    method=sys.argv[1]
    records=manifest() if method=='manifest' else json.load(open(OUT/'manifest.json'))
    if method!='manifest':run(method,records)

