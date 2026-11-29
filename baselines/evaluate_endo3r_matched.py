"""Endo3R on frozen RGB/frame-ID/timestamp manifests; nine-frame online windows.

Run from any directory. No GT depth, camera poses, K, motion, or masks enter the
external network. Translation is uncalibrated and deliberately not scored.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from endo3r_pose_adapter import (
    PNP_POLICY, SEED, array_hash, window_seed, pointmaps_to_poses,
    assign_owned_pairs, strict_pair_summary, nullable_matrices,
)

EXPECTED_ENDO3R = '0e21883b193575f1bc444715a0738bff85a7e152130e7e43e3427fec0943bd2d'
EXPECTED_DUST3R = '9f194a32e34fc124ed10f64115b8e848b7da87c2d1ed131d34b4806721c19dbd'
EXPECTED_RAFT = 'fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1'


def git_state(repo):
    def run(*args):
        try:
            return subprocess.check_output(['git', '-C', str(repo), *args],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {'commit': run('rev-parse', 'HEAD'), 'status': run('status', '--short'),
            'submodules': run('submodule', 'status', '--recursive')}


def verify_source_identity(repo, expected_commit, source_manifest, repository_state, sha256):
    actual = {x.relative_to(repo).as_posix(): sha256(x)
              for x in repo.rglob('*.py') if x.is_file()}
    if source_manifest.is_file():
        frozen = json.loads(source_manifest.read_text(encoding='utf-8'))
        if frozen.get('official_commit') != expected_commit:
            raise ValueError('Source manifest official commit differs from frozen expected commit')
        if not frozen.get('source_hashes') or actual != frozen['source_hashes']:
            expected = frozen.get('source_hashes', {})
            different = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
            raise ValueError('Repository files differ from official source manifest: ' + ', '.join(different[:12]))
        verification = {
            'basis': 'exact complete Python-source hash set',
            'source_manifest_sha256': sha256(source_manifest),
            'verified_official_commit_by_content': frozen['official_commit'],
            'verified_python_file_count': len(actual),
            'cloud_source_tar_sha256': frozen.get('cloud_source_tar_sha256'),
            'cloud_source_tar_name': frozen.get('cloud_source_tar_name'),
            'note': 'Content equality establishes source identity; it does not imply a cloud Git checkout exists.',
        }
    elif expected_commit and repository_state['commit'] == expected_commit and repository_state['status'] == '':
        verification = {'basis': 'clean Git checkout at frozen official commit',
                        'verified_git_commit': expected_commit}
    else:
        raise ValueError('No verified official source identity: provide the frozen source manifest or a clean matching Git checkout')
    return actual, verification


def build_official_batch(rgb, directory, Demo, torch, device):
    """Use the official Demo reader in an isolated image-only window directory."""
    from PIL import Image
    names = [f'{i:06d}.png' for i in range(len(rgb))]
    for name, image in zip(names, rgb):
        Image.fromarray(image).save(directory / name)
    dataset = Demo(ROOT=str(directory), resolution=(320, 256), full_video=True,
                   kf_every=1, seed=SEED)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=1,
                        shuffle=False, num_workers=0)))
    if len(batch) != len(rgb):
        raise ValueError('Official loader changed the frozen chronological frame count')
    detail = []
    for i, view in enumerate(batch):
        if view['instance'] != [names[i]]:
            raise ValueError('Official loader changed the frozen chronological frame order')
        origin = view['origin_img'][0].numpy()
        image = view['img']
        expected_normalized = torch.from_numpy(origin.copy()).permute(2, 0, 1).float() / 127.5 - 1
        if image.shape != (1, 3, 256, 320) or not torch.allclose(image[0], expected_normalized, atol=1e-6):
            raise ValueError('Official RGB normalization/shape contract changed')
        # Native manifests are 320x256. Verify official resize preserves those bytes.
        if rgb[i].shape == origin.shape and not np.array_equal(rgb[i], origin):
            raise ValueError('Unexpected pixel changes for native-size official preprocessing')
        detail.append({'frame_local_index': i, 'image_name': names[i],
                       'raw_rgb_sha256': array_hash(rgb[i]),
                       'processed_rgb_sha256': array_hash(origin),
                       'processed_shape': list(image.shape)})
        # Deliberately remove dummy or real geometry fields before inference.
        batch[i] = {'img': image.to(device), 'origin_img': view['origin_img'],
                    'true_shape': view['true_shape']}
    return batch, detail


def infer_window(model, batch, estimate_focal, torch, seed):
    with torch.inference_mode():
        predictions, predictions_all = model.forward(batch, eval=True, uncertainty_check=True)
    if len(predictions) != len(batch):
        raise ValueError('Endo3R changed frozen frame count')
    first = predictions[0]['pts3d'].detach().float().cpu()
    if first.ndim != 4 or first.shape[0] != 1 or first.shape[-1] != 3:
        raise ValueError('Invalid first-frame pointmap shape')
    _, height, width, _ = first.shape
    if not torch.isfinite(first).all():
        raise ValueError('Nonfinite first pointmap; cannot estimate official focal')
    principal = torch.tensor((width / 2, height / 2))
    focal = float(estimate_focal(first, principal, focal_mode='weiszfeld').item())
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('Invalid predicted focal; no GT-intrinsic fallback allowed')
    intrinsic = np.eye(3)
    intrinsic[0, 0] = intrinsic[1, 1] = focal
    intrinsic[:2, 2] = [width / 2, height / 2]
    pointmaps = []
    for i, pred in enumerate(predictions):
        pts = pred['pts3d' if i == 0 else 'pts3d_in_other_view']
        if tuple(pts.shape) != (1, height, width, 3):
            raise ValueError('Inconsistent global pointmap shapes')
        pointmaps.append(pts[0].detach().float().cpu().numpy())
    w2c, relative, pnp = pointmaps_to_poses(pointmaps, intrinsic, seed)
    return relative, {'focal_predicted_pixels': focal, 'intrinsic_predicted': intrinsic.tolist(),
                      'w2c': nullable_matrices(w2c), 'relative': nullable_matrices(relative),
                      'pointmap_sha256': [array_hash(x) for x in pointmaps], 'pnp': pnp}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--validation-code', type=Path, required=True)
    p.add_argument('--repository', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--dust3r-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--expected-repository-commit', default='8145c8e5535d2111974561e7d1cc06f1d008fe5e')
    p.add_argument('--expected-source-manifest', type=Path,
                   default=Path(__file__).with_name('official_source_manifest.json'))
    a = p.parse_args()
    for key in ('manifest', 'validation_code', 'repository', 'checkpoint', 'dust3r_checkpoint', 'output', 'expected_source_manifest'):
        setattr(a, key, getattr(a, key).resolve())
    sys.path.insert(0, str(a.validation_code))
    from evaluate_pose_manifest import load_sequence, validate_manifest, angles, so3, summarize, sha256, write_json
    from native_cycle_core import plan_windows
    records = validate_manifest(json.loads(a.manifest.read_text(encoding='utf-8')))
    a.output.mkdir(parents=True, exist_ok=False)
    plans = {sid: plan_windows(len(rec['frame_ids']) - 1, 8, 'all_nonoverlap8_plus_tail')
             for sid, rec in records.items()}
    rows, verified_records = {}, {}
    started = time.time()
    provenance = {
        'method': 'Endo3R', 'adapter_schema': 'egorecon-endo3r-frozen-nine-frame-v1',
        'repository': str(a.repository), 'repository_state': git_state(a.repository),
        'official_repository': 'https://github.com/wrld/Endo3R',
        'manifest_sha256': sha256(a.manifest), 'context_frames': 9,
        'window_policy': 'all_nonoverlap8_plus_tail, first-window pair ownership',
        'preprocessing': 'official Demo, resolution=(320,256), full_video=True, kf_every=1; ImgNorm [-1,1]',
        'input_matching': 'identical raw RGB/frame IDs/timestamps; no additional frame selection',
        'network_input': 'RGB only; GT K, depth, poses, masks and motion are never passed',
        'mode': 'online chronological forward, fresh spatial/temporal memory for every window',
        'uncertainty_check': True, 'precision': 'fp32; official internal AMP settings retained',
        'pnp': PNP_POLICY, 'seed': SEED,
        'camera_convention': 'OpenCV W2C; relative = W2C_next @ inv(W2C_current)',
        'intrinsics': 'focal estimated from first pointmap using official weiszfeld, principal point image center',
        'translation_policy': 'no scaling/alignment to GT; arbitrary independent window gauges; all translation metrics withheld',
        'compatibility_patch': 'move newly-created RAFT to CUDA only; preserve official RAFT training/BatchNorm mode',
        'training_context': 'official training code is not released; nine-frame inference is valid but training context is not independently verified',
        'runner_sha256': sha256(__file__),
        'adapter_sha256': sha256(Path(__file__).with_name('endo3r_pose_adapter.py')),
        'metric_source_sha256': {name: sha256(a.validation_code / name) for name in
            ['evaluate_pose_manifest.py', 'native_cycle_core.py']},
    }
    def save(status):
        expected_windows = sum(len(x[0]) for x in plans.values())
        successful_windows = sum(r.get('successful_windows', 0) for r in rows.values())
        expected_pairs = sum(len(r['frame_ids']) - 1 for r in records.values())
        successful_pairs = sum(r.get('successful_pairs', 0) for r in rows.values())
        success = sum(r.get('status') == 'complete' for r in rows.values())
        write_json(a.output / 'provenance.json', provenance)
        write_json(a.output / 'verified_manifest.json', {'sequences': verified_records})
        write_json(a.output / 'results.json', {'status': status, 'provenance': provenance,
            'sequences': rows, 'groups': summarize(rows, records), 'elapsed_seconds': time.time() - started,
            'denominators': {'expected_sequences': len(records), 'successful_sequences': success,
                'failed_or_pending_sequences': len(records) - success,
                'expected_windows': expected_windows, 'successful_windows': successful_windows,
                'failed_or_pending_windows': expected_windows - successful_windows,
                'expected_owned_pairs': expected_pairs, 'successful_owned_pairs': successful_pairs,
                'failed_or_pending_owned_pairs': expected_pairs - successful_pairs}})
    save('initializing')
    try:
        source_hashes, verification = verify_source_identity(a.repository,
            a.expected_repository_commit, a.expected_source_manifest,
            provenance['repository_state'], sha256)
        provenance['source_sha256'] = source_hashes
        provenance['source_identity_verification'] = verification
        weights = [('endo3r', a.checkpoint, EXPECTED_ENDO3R),
                   ('dust3r', a.dust3r_checkpoint, EXPECTED_DUST3R),
                   ('raft', a.repository / 'checkpoints/raft-things.pth', EXPECTED_RAFT)]
        provenance['weights'] = {}
        for name, path, expected in weights:
            digest = sha256(path)
            provenance['weights'][name] = {'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}
            if digest != expected:
                raise ValueError(f'{name} checkpoint identity differs from frozen preflight')
        import torch
        import cv2
        torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4); cv2.setNumThreads(4)
        device = torch.device(a.device)
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Official uncertainty branch requires CUDA')
        torch.cuda.set_device(device)
        sys.path.insert(0, str(a.repository))
        sys.path.insert(0, str(a.repository / 'croco'))
        os.chdir(a.repository)  # Official memory helper loads ./checkpoints/raft-things.pth.
        import dust3r.model as implementation
        from dust3r.datasets.demo import Demo
        from dust3r.post_process import estimate_focal_knowing_depth
        for module in (implementation, sys.modules[Demo.__module__]):
            if not Path(module.__file__).resolve().is_relative_to(a.repository):
                raise RuntimeError('Endo3R implementation imported from another repository')
        official_memory = implementation.SpatialTempralMemory
        class DeviceMemory(official_memory):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sf_model = self.sf_model.to(device)
        implementation.SpatialTempralMemory = DeviceMemory
        # Namespace is present in the official DUSt3R checkpoint metadata.
        safe = torch.serialization.safe_globals([argparse.Namespace]) if hasattr(torch.serialization, 'safe_globals') else contextlib.nullcontext()
        with safe:
            model = implementation.Endo3R(dus3r_name=str(a.dust3r_checkpoint), use_feat=False)
        state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        incompatible = model.load_state_dict(state['model'], strict=False)
        provenance['state_dict_missing'] = list(incompatible.missing_keys)
        provenance['state_dict_unexpected'] = list(incompatible.unexpected_keys)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError('Checkpoint architecture mismatch; no partial model evaluation permitted')
        del state
        model = model.to(device).eval()
        provenance.update(torch_version=torch.__version__, opencv_version=cv2.__version__,
                          cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device))
        save('running')
    except Exception as error:
        for sid, record in records.items():
            rows[sid] = {'status': 'failed', 'error': f'initialization: {type(error).__name__}: {error}',
                         'expected_pairs': len(record['frame_ids']) - 1, 'successful_pairs': 0,
                         'failed_pairs': len(record['frame_ids']) - 1,
                         'expected_windows': len(plans[sid][0]), 'successful_windows': 0}
        save('failed_initialization')
        raise
    for sid, record in records.items():
        windows, coverage = plans[sid]
        journal = []
        filename = hashlib.sha256(sid.encode()).hexdigest()[:16]
        relative = np.full((len(record['frame_ids']) - 1, 4, 4), np.nan)
        try:
            rgb, gt, unused_gt_intrinsic, verified = load_sequence(record)
            verified_records[sid] = verified
            for win in windows:
                ids = win['pair_indices']; indices = ids + [ids[-1] + 1]
                entry = {'window_id': win['window_id'], 'frame_indices': indices,
                         'owned_pairs': win['owned_pair_indices'],
                         'source_frame_ids': [record['frame_ids'][i] for i in indices],
                         'timestamps_seconds': [record['timestamps_seconds'][i] for i in indices]}
                try:
                    with tempfile.TemporaryDirectory(prefix='endo3r_rgb_') as temp:
                        with open(a.output / f'{filename}_official.log', 'a', encoding='utf-8') as log, contextlib.redirect_stdout(log):
                            batch, detail = build_official_batch(rgb[indices], Path(temp), Demo, torch, device)
                            rel, extraction = infer_window(model, batch, estimate_focal_knowing_depth,
                                                          torch, window_seed(sid, win['window_id']))
                    assign_owned_pairs(relative, rel, win)
                    entry.update(extraction, preprocessing=detail,
                                 status='complete' if np.isfinite(rel).all() else 'failed')
                    del batch, rel
                except Exception as error:
                    entry.update(status='failed', error=f'{type(error).__name__}: {error}')
                    torch.cuda.empty_cache()
                journal.append(entry)
                write_json(a.output / f'{filename}_windows.json', {'sequence_id': sid, 'windows': journal})
                print('Endo3R', sid, 'window', win['window_id'], entry['status'], flush=True)
            row = strict_pair_summary(gt, relative, angles, so3)
            row['status'] = 'complete' if all(w['status'] == 'complete' for w in journal) and row['failed_pairs'] == 0 else 'failed'
            row.update(coverage=coverage, pose_file=f'{filename}_poses.npz',
                       windows_file=f'{filename}_windows.json')
        except Exception as error:
            row = {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                   'expected_pairs': len(relative), 'successful_pairs': 0, 'failed_pairs': len(relative)}
            torch.cuda.empty_cache()
        row.update(expected_windows=len(windows), successful_windows=sum(w['status'] == 'complete' for w in journal))
        row['failed_windows'] = row['expected_windows'] - row['successful_windows']
        np.savez_compressed(a.output / f'{filename}_poses.npz', relative=relative)
        rows[sid] = row
        save('running')
        print('Endo3R', sid, row['status'], row.get('rpe_r', row.get('error')), flush=True)
    complete = all(row['status'] == 'complete' for row in rows.values())
    save('complete' if complete else 'incomplete')
    if not complete:
        raise SystemExit('Endo3R incomplete; failed windows/pairs retained in results.json')


if __name__ == '__main__':
    main()
