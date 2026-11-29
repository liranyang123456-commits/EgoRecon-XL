#!/usr/bin/env python3
"""Major 3: controlled corrected-data multi-seed and single-factor ablation runs (v3).

Three prespecified 1,000-update continuations from the same verified 16-frame cache, 100k
warm-start and frozen protocol as Source-cam 1000. Each arm differs from it in exactly one
factor; batch composition (2 x 4 = 8 clips/update) is unchanged:
    seed2     training.seed = 20261122                         (multi-seed stability)
    nosolver  model.solver_steps = 0                           (isolates Gauss-Newton refinement)
    nograph   training.loss_weights.graph_smooth = 0.0         (isolates camera-transport regularizer)

Training uses the audited train_corrected_xl.py. Evaluation uses the audited
evaluate_corrected_unified.py, invoked with the scope-specific frozen manifests exactly as the
original frozen orchestration invoked it:
    new40_dense_pose   new_mesh_eval_v3/pose_manifest.json + new_mesh_eval_v3/native_manifest.json
    existing100_pose   full_native_external_manifest.json

Arms may run concurrently: `--arms a,b` selects a subset, and every process writes its own driver
log, nohup log and per-arm manifest. An arm with a complete checkpoint is not retrained; a scope
with verified results is not re-evaluated; evaluations wait for free GPU memory.
"""
import argparse
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path

BASE = Path('/data/egorecon/workspace/experiments/corrected_retraining_20261121')
OUT_ROOT = Path('/data/egorecon/workspace/experiments/major3_ablations_20261123')
PY = '/data/miniconda/envs/torch/bin/python'
WARMSTART = Path('/data/egorecon/runs/xl_expanded_clean/checkpoint_step0100000.pt')
VALIDATION_CODE = Path('/data/egorecon/workspace/experiments/independent_validation_20261121')
SCOPES = {
    'new40_dense_pose': {
        'pose_manifest': VALIDATION_CODE / 'new_mesh_eval_v3' / 'pose_manifest.json',
        'native_manifest': VALIDATION_CODE / 'new_mesh_eval_v3' / 'native_manifest.json',
        'products': ('results.json', 'dense_results.json')},
    'existing100_pose': {
        'pose_manifest': VALIDATION_CODE / 'full_native_external_manifest.json',
        'native_manifest': None,
        'products': ('results.json',)},
}
UPDATES = 1000
VARIANTS = {
    'seed2': {'desc': 'Independent seed 20261122 (multi-seed stability)',
              'apply': lambda cfg: cfg['training'].update(seed=20261122)},
    'nosolver': {'desc': 'Disable Gauss-Newton geometric solver (model.solver_steps=0)',
                 'apply': lambda cfg: cfg['model'].update(solver_steps=0)},
    'nograph': {'desc': 'Disable camera-transport graph regularizer (graph_smooth=0.0)',
                'apply': lambda cfg: cfg['training']['loss_weights'].update(graph_smooth=0.0)},
}
LOG = None


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    with LOG.open('a', encoding='utf8') as f:
        f.write(line + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(cmd, logfile):
    log('$ ' + ' '.join(str(c) for c in cmd))
    with open(logfile, 'ab') as out:
        rc = subprocess.run([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'command failed ({rc}): see {logfile}')


def gpu_free_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True)
    return int(out.stdout.strip().splitlines()[0])


def wait_gpu(threshold_mib):
    consecutive = 0
    while consecutive < 3:
        consecutive = consecutive + 1 if gpu_free_mib() >= threshold_mib else 0
        if consecutive < 3:
            time.sleep(15)
    log(f'gpu ready: {gpu_free_mib()} MiB free')


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='seed2,nosolver,nograph')
    ap.add_argument('--gpu-free-mib', type=int, default=20000)
    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(',') if x.strip()]
    unknown = [a for a in arms if a not in VARIANTS]
    if unknown:
        raise SystemExit(f'unknown arms: {unknown}')
    tag = '_'.join(arms)
    for sub in ('', 'configs', 'logs'):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)
    LOG = OUT_ROOT / f'major3_driver_{tag}.log'
    base_cfg = json.loads((BASE / 'code' / 'source_camera_5000.json').read_text())
    stamp = time.strftime('%Y%m%d_%H%M%S')

    for key in arms:
        run_dir = OUT_ROOT / f'source_1000_{key}'
        ckpt = run_dir / f'checkpoint_update{UPDATES:06d}.pt'
        complete = run_dir / 'training_complete.json'
        log(f'=== [{key}] {VARIANTS[key]["desc"]} ===')
        trained = False
        if ckpt.exists() and complete.exists():
            record = json.loads(complete.read_text())
            trained = record.get('status') == 'complete' and record.get('optimizer_updates') == UPDATES
        if not trained:
            if run_dir.exists() and any(run_dir.iterdir()):
                run_dir.rename(OUT_ROOT / f'{run_dir.name}.incomplete_{stamp}')
                log(f'[{key}] moved an incomplete run directory aside')
            run_dir.mkdir(parents=True)
            cfg = copy.deepcopy(base_cfg)
            cfg['training']['optimizer_updates'] = UPDATES
            cfg['training']['save_updates'] = [UPDATES]
            VARIANTS[key]['apply'](cfg)
            # The trainer requires an EMPTY output directory: config and logs live outside it.
            cfg_path = OUT_ROOT / 'configs' / f'config_{key}.json'
            cfg_path.write_text(json.dumps(cfg, indent=2))
            run([PY, BASE / 'code' / 'train_corrected_xl.py', '--config', cfg_path,
                 '--data', BASE / 'training_pairs', '--manifest', BASE / 'training_native_manifest.json',
                 '--warmstart', WARMSTART, '--output', run_dir],
                OUT_ROOT / 'logs' / f'{key}_train.log')
        else:
            log(f'[{key}] checkpoint complete, skipping training')
        digest = sha256(ckpt)
        entry = {'desc': VARIANTS[key]['desc'], 'checkpoint': str(ckpt), 'checkpoint_sha256': digest,
                 'config': str(OUT_ROOT / 'configs' / f'config_{key}.json'), 'scopes': {}}
        for scope, spec in SCOPES.items():
            out_dir = run_dir / 'corrected_evaluation' / f'source1000_{key}_{scope}'
            provenance = out_dir / 'provenance.json'
            if all((out_dir / name).exists() for name in spec['products']) and provenance.exists():
                if json.loads(provenance.read_text()).get('checkpoint_sha256') == digest:
                    log(f'[{key}] {scope}: verified results already present, skipping evaluation')
                    entry['scopes'][scope] = str(out_dir)
                    continue
            if out_dir.exists() and any(out_dir.iterdir()):
                out_dir.rename(out_dir.with_name(out_dir.name + f'.failed_{stamp}'))
                log(f'[{key}] {scope}: moved an unfinished evaluation directory aside')
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            wait_gpu(args.gpu_free_mib)
            cmd = [PY, BASE / 'evaluation' / 'evaluate_corrected_unified.py',
                   '--validation-code', VALIDATION_CODE, '--implementation-dir', BASE / 'code',
                   '--checkpoint', ckpt, '--expected-checkpoint-sha256', digest,
                   '--scene-frame', 'source_camera', '--scope', scope,
                   '--pose-manifest', spec['pose_manifest']]
            if spec['native_manifest'] is not None:
                cmd += ['--native-manifest', spec['native_manifest']]
            cmd += ['--output', out_dir]
            run(cmd, OUT_ROOT / 'logs' / f'{key}_{scope}.log')
            entry['scopes'][scope] = str(out_dir)
            (OUT_ROOT / f'manifest_{key}.json').write_text(json.dumps(entry, indent=2))
            log(f'[{key}] {scope}: evaluated')
        (OUT_ROOT / f'manifest_{key}.json').write_text(json.dumps(entry, indent=2))
        log(f'[{key}] complete')
    log(f'[DONE] Major 3 runner finished ({tag}).')


if __name__ == '__main__':
    main()
