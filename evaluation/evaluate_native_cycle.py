"""Evaluate one checkpoint against a frozen native-window manifest.

Run conditions as separate processes: original/fixed modules have identical names.
Actual model and preprocessing are imported from the verified implementation.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from native_cycle_core import (SCHEMA, METRIC_PROTOCOL, digest_json, sha256_file, write_json,
    dense_pair_metrics, pose_pair_metrics, aggregate_pairs, aggregate_groups)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--implementation', choices=['original', 'fixed'], required=True)
    p.add_argument('--implementation-dir', help='default: verified rotation_fix_20261120/{implementation}')
    p.add_argument('--config', default='/data/egorecon/runs/xl_expanded_clean/resolved_config.json')
    p.add_argument('--source-root', help='relocated native NPZ root; file hashes must still match')
    p.add_argument('--tag', required=True); p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--allow-smoke', action='store_true', help='allow explicitly labelled diagnostic smoke manifest')
    p.add_argument('--pose-only', action='store_true', help='primary valid path when legacy dense GT has mixed temporal horizons')
    p.add_argument('--allow-legacy-dense-diagnostic', action='store_true', help='explicitly allow invalid-horizon legacy dense scoring; never valid benchmark results')
    a = p.parse_args()
    manifest = json.loads(Path(a.manifest).read_text(encoding='utf-8'))
    claimed = manifest.pop('manifest_sha256')
    if digest_json(manifest) != claimed or manifest['schema'] != SCHEMA:
        raise ValueError('manifest integrity/schema error')
    if manifest['protocol']['metric_protocol'] != METRIC_PROTOCOL:
        raise ValueError('metric protocol mismatch')
    if manifest['protocol'].get('allow_unknown_timing_diagnostic_only'):
        raise ValueError('primary inference requires verified timestamps; rebuild manifest with verified fps metadata')
    if manifest['protocol'].get('scope') == 'diagnostic_smoke_only' and not a.allow_smoke:
        raise ValueError('diagnostic smoke manifest requires --allow-smoke; never label as full-duration result')
    dense_mismatch = any(s['metadata'].get('dense_gt_temporal_contract', {}).get('status') == 'inconsistent'
                         for s in manifest['sequences'].values())
    if dense_mismatch and not a.pose_only and not a.allow_legacy_dense_diagnostic:
        raise ValueError('legacy dense GT uses k-to-k+1 material motion with k-to-k+16 RGB/pose; use --pose-only')
    if sha256_file(a.config) != manifest['config_sha256']:
        raise ValueError('different resolved config from frozen manifest')
    manifest['manifest_sha256'] = claimed
    source = Path(a.source_root or manifest['source_root'])
    dest = Path(a.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f'{a.tag}.json'; journal = dest / f'{a.tag}_windows.jsonl'
    if (out.exists() or journal.exists()) and not a.overwrite:
        raise FileExistsError('output exists; use a new output directory/tag or explicit --overwrite')
    implementation_dir = Path(a.implementation_dir or f'/data/egorecon/workspace/experiments/rotation_fix_20261120/{a.implementation}').resolve()
    sys.path.insert(0, str(implementation_dir))
    import torch
    from egorecon_xl_model import EgoReconXL
    from egorecon_xl_data import ClipDataset
    import egorecon_xl_model, egorecon_xl_data
    for module in (egorecon_xl_model, egorecon_xl_data):
        if Path(module.__file__).resolve().parent != implementation_dir:
            raise RuntimeError('model/loader imported from unexpected path')
    if a.precision == 'bf16' and not a.device.startswith('cuda'):
        raise ValueError('BF16 protocol requires CUDA; use explicit fp32 for CPU smoke only')
    torch.set_num_threads(4); torch.manual_seed(0)
    config = json.loads(Path(a.config).read_text(encoding='utf-8'))
    model = EgoReconXL(**{**config['model'], 'pretrained': False}).to(a.device).eval()
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    provenance = {'tag': a.tag, 'checkpoint': str(Path(a.checkpoint).resolve()), 'checkpoint_sha256': sha256_file(a.checkpoint),
                  'implementation': a.implementation, 'implementation_dir': str(implementation_dir),
                  'model_code_sha256': {f.name: sha256_file(f) for f in implementation_dir.glob('*.py')},
                  'evaluation_code_sha256': {f.name: sha256_file(f) for f in Path(__file__).parent.glob('*native_cycle*.py')},
                  'manifest_sha256': claimed, 'config_sha256': sha256_file(a.config), 'evaluation_seed': 0,
                  'device': a.device, 'precision': a.precision, 'teacher_forcing': False,
                  'torch_version': torch.__version__, 'metric_protocol': METRIC_PROTOCOL,
                  'input_protocol': manifest['protocol'],
                  'evaluation_scope': 'pose_only' if a.pose_only else ('pose_and_legacy_dense_invalid_diagnostic' if dense_mismatch else 'pose_and_dense'),
                  'legacy_dense_temporal_mismatch_present': dense_mismatch,
                  'condition_identity': 'checkpoint bytes; repeated identical hashes are not independent trials'}
    report = {'schema': SCHEMA, 'status': 'running', 'provenance': provenance, 'sequences': {},
              'excluded_configured_combinations': manifest['excluded_configured_combinations']}
    started = time.time()
    metric_names = set()
    with journal.open('w', encoding='utf-8') as jf:
        for sid, sequence in manifest['sequences'].items():
            owned_rows, failures = [], []
            md = sequence['metadata']
            try:
                for pair in sequence['pairs']:
                    path = source / pair['path_relative']
                    if sha256_file(path) != pair['file_sha256']:
                        raise ValueError(f'native source changed: {path}')
                # Construct exact existing preprocessing object without its all-window enumeration.
                # __getitem__ only reads .clips and .image_size, verified in source snapshot.
                ds = ClipDataset.__new__(ClipDataset)
                ds.image_size = manifest['protocol']['image_size_width_height']
                ds.clips = [[source / sequence['pairs'][i]['path_relative'] for i in w['pair_indices']] for w in sequence['windows']]
                for wi, window in enumerate(sequence['windows']):
                    wb = {'sequence_id': sid, 'window_id': window['window_id'], 'frame_ids': window['frame_ids'],
                          'timestamp_seconds': window['timestamp_seconds'], 'owned_pair_indices': window['owned_pair_indices'],
                          'pairs': [], 'status': 'running'}
                    try:
                        batch_cpu = ds[wi]
                        expected_ids = window['frame_ids'][:-1]
                        if batch_cpu['frame_indices'].tolist() != expected_ids:
                            raise ValueError('loader selected different frame IDs')
                        batch = {k: batch_cpu[k][None].to(a.device) for k in ('image_k', 'intrinsic', 'image_next')}
                        ac = torch.autocast('cuda', dtype=torch.bfloat16) if a.precision == 'bf16' else nullcontext()
                        with torch.inference_mode(), ac:
                            prediction = model(batch['image_k'], batch['intrinsic'], image_next=batch['image_next'])
                        pred_keys = ['rotation', 'translation'] if a.pose_only else ['observed_flow', 'camera_flow', 'tissue_flow', 'scene_flow', 'depth', 'rotation', 'translation']
                        pred = {k: prediction[k][0].float().cpu().numpy() for k in pred_keys}
                        gt_keys = ['T_relative'] if a.pose_only else list(batch_cpu)
                        gt = {k: batch_cpu[k].cpu().numpy() for k in gt_keys}
                        # Training loader casts pose labels to FP32; evaluation keeps
                        # the native reference's original float64 values.
                        native_relative = []
                        for native_path in ds.clips[wi]:
                            with np.load(native_path, allow_pickle=False) as native_pair:
                                native_relative.append(native_pair['T_relative'])
                        gt['T_relative'] = np.stack(native_relative).astype(np.float64)
                        for local, pi in enumerate(window['pair_indices']):
                            pp, gg = {k: v[local] for k, v in pred.items()}, {k: v[local] for k, v in gt.items()}
                            metrics = {} if a.pose_only else dense_pair_metrics(pp, gg, 8 if a.implementation == 'original' else 1)
                            metrics.update(pose_pair_metrics(pp['rotation'], pp['translation'], gg['T_relative']))
                            metric_names.update(metrics)
                            pair_row = {'pair_index': pi, 'frame_ids': sequence['pairs'][pi]['frame_ids'],
                                        'timestamp_seconds': sequence['pairs'][pi]['timestamp_seconds'],
                                        'owned': pi in window['owned_pair_indices'], 'metrics': metrics}
                            wb['pairs'].append(pair_row)
                        # Commit ownership only after the entire window's metrics succeed.
                        owned_rows.extend(r for r in wb['pairs'] if r['owned'])
                        wb.update(aggregate_pairs(wb['pairs'])); wb['status'] = 'complete'
                        del prediction, batch
                    except Exception as exc:
                        wb['status'] = 'failed'; wb['error'] = f'{type(exc).__name__}: {exc}'
                        failures.append({'window_id': window['window_id'], 'error': wb['error']})
                        if a.device.startswith('cuda'):
                            torch.cuda.empty_cache()
                    jf.write(json.dumps(wb, allow_nan=False) + '\n'); jf.flush()
            except Exception as exc:
                failures.append({'window_id': None, 'error': f'{type(exc).__name__}: {exc}'})
            if len({r['pair_index'] for r in owned_rows}) != len(owned_rows):
                raise RuntimeError('duplicate primary pair ownership')
            summary = aggregate_pairs(owned_rows)
            complete = not failures and len(owned_rows) == sequence['coverage']['unique_scored_pairs']
            if not complete:
                for stat in summary['metrics'].values():
                    stat['partial_coverage_value'] = stat['value']; stat['value'] = None
                summary['rotation_amplitude_ratio'] = None
            row = {'metadata': md, 'coverage': sequence['coverage'], 'status': 'complete' if complete else 'incomplete',
                   'unique_pairs_scored': len(owned_rows), 'failures': failures, **summary}
            report['sequences'][sid] = row
            report['groups'] = aggregate_groups(list(report['sequences'].values()), sorted(metric_names))
            write_json(out, report)
            print(a.tag, sid, row['status'], len(owned_rows), '/', sequence['coverage']['unique_scored_pairs'], flush=True)
    report['status'] = 'complete' if all(r['status'] == 'complete' for r in report['sequences'].values()) else 'incomplete'
    report['elapsed_seconds'] = time.time() - started
    report['windows_jsonl'] = journal.name; report['windows_jsonl_sha256'] = sha256_file(journal)
    write_json(out, report)
    if report['status'] != 'complete':
        raise SystemExit('evaluation incomplete: failed cases retained; inspect failures before reporting')

if __name__ == '__main__':
    main()
