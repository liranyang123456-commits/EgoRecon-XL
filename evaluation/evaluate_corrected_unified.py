"""One RGB/K forward per frozen window for corrected XL dense and pose scoring.

New40: 640 matched pairs with corrected dense labels and poses. Existing100:
6300 matched pose pairs only; legacy dense temporal labels are not scored.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np


def matrix_predictions(rotation, translation):
    r, t = np.asarray(rotation, np.float64), np.asarray(translation, np.float64)
    if r.ndim != 3 or r.shape[1:] != (3, 3) or t.shape != (len(r), 3):
        raise ValueError('Model pose shape mismatch')
    matrices = np.broadcast_to(np.eye(4), (len(r), 4, 4)).copy()
    matrices[:, :3, :3], matrices[:, :3, 3] = r, t
    valid = np.isfinite(matrices).all(axis=(1, 2))
    for i in np.flatnonzero(valid):
        if not np.allclose(r[i].T @ r[i], np.eye(3), atol=2e-3) or not np.isclose(np.linalg.det(r[i]), 1., atol=2e-3):
            valid[i] = False
    matrices[~valid] = np.nan
    return matrices


def pose_groups_with_baselines(rows, records, summarize):
    groups = summarize(rows, records)
    for name, group in groups.items():
        if name == 'all':
            ids = list(records)
        else:
            field, value = name.split(':', 1)
            ids = [sid for sid, record in records.items() if str(record.get(field, 'unspecified')) == value]
        for key in ('identity_rpe_r', 'zero_translation_error_mm'):
            values = [rows.get(sid, {}).get(key) for sid in ids]
            good = [value for value in values if value is not None and np.isfinite(value)]
            diagnostic = float(np.mean(good)) if good else None
            group['metrics'][key] = {'n_valid': len(good),
                'mean': diagnostic if len(good) == len(ids) else None,
                'mean_valid_subset': diagnostic,
                'median': float(np.median(good)) if good else None}
    return groups


def preflight_native(native, records, plans, digest_json):
    unsigned = dict(native); expected = unsigned.pop('manifest_sha256')
    if digest_json(unsigned) != expected:
        raise ValueError('Native dense manifest content hash mismatch')
    if set(native['sequences']) != set(records):
        raise ValueError('Dense/pose sequence sets differ')
    protocol = native['protocol']
    if protocol['image_size_width_height'] != [320, 256] or protocol['pair_stride_frames'] != 16:
        raise ValueError('Dense labels must use native 320x256 / horizon16')
    for sid, seq in native['sequences'].items():
        record = records[sid]
        if len(seq['pairs']) != len(record['frame_ids']) - 1:
            raise ValueError('Dense/pose pair counts differ: ' + sid)
        temporal = seq['metadata']['dense_gt_temporal_contract']
        if temporal['status'] != 'consistent' or temporal.get('cache_version') != 'target-raster-zbuffer-horizon-v2':
            raise ValueError('Only corrected dense temporal labels may be scored: ' + sid)
        if temporal.get('source_frame_horizon') != 16:
            raise ValueError('Incorrect material horizon: ' + sid)
        for i, pair in enumerate(seq['pairs']):
            if pair['frame_ids'] != record['frame_ids'][i:i+2]:
                raise ValueError('Dense/pose frame IDs differ: ' + sid)
            if not np.allclose(pair['timestamp_seconds'], record['timestamps_seconds'][i:i+2], atol=1e-12, rtol=0):
                raise ValueError('Dense/pose timestamps differ: ' + sid)
        if len(seq['windows']) != len(plans[sid][0]):
            raise ValueError('Dense/pose window count differs')
        for expected_window, actual in zip(plans[sid][0], seq['windows']):
            if any(actual[k] != expected_window[k] for k in expected_window):
                raise ValueError('Dense/pose window ownership differs')


def load_dense_reference(source, sequence, rgb, gt_relative, calibration, sha256, validate_pair):
    """Verify native bytes and raw O(3) labels; never pass them into the network."""
    result = []
    for i, pair in enumerate(sequence['pairs']):
        path = (source / pair['path_relative']).resolve()
        if source not in path.parents or sha256(path) != pair['file_sha256']:
            raise ValueError('Dense source path/hash mismatch')
        with np.load(path, allow_pickle=False) as z:
            item = {key: z[key] for key in z.files}
        validate_pair(item, pair['frame_ids'], pair['timestamp_seconds'])
        if not np.array_equal(item['image_k'][..., ::-1], rgb[i]) or not np.array_equal(item['image_next'][..., ::-1], rgb[i+1]):
            raise ValueError('Dense NPZ and pose-manifest RGB differ')
        if not np.array_equal(item['intrinsic'], calibration):
            raise ValueError('Dense/pose K differs')
        if not np.allclose(item['T_relative'], gt_relative[i], atol=2e-5, rtol=0):
            raise ValueError('Dense/pose relative transforms differ')
        for field, image in [('rgb_k_sha256', rgb[i]), ('rgb_next_sha256', rgb[i+1])]:
            if hashlib.sha256(image.copy().tobytes()).hexdigest() != pair[field]:
                raise ValueError('Dense frozen RGB hash mismatch')
        target = {key: item[key].transpose(2, 0, 1) for key in
                  ['observed_flow_gt', 'camera_flow_gt', 'tissue_flow_gt', 'scene_flow_world']}
        target.update(depth_mm=item['depth_mm'], visible=item['visible'], T_k=item['T_k'])
        result.append(target)
    metadata_file = (source / sequence['pairs'][0]['path_relative']).parent / 'metadata.json'
    expected = sequence['metadata']['dense_gt_temporal_contract']['export_metadata_sha256']
    if sha256(metadata_file) != expected:
        raise ValueError('Corrected export metadata hash mismatch')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pose-manifest', type=Path, required=True)
    p.add_argument('--native-manifest', type=Path)
    p.add_argument('--source-root', type=Path)
    p.add_argument('--validation-code', type=Path, required=True)
    p.add_argument('--implementation-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-checkpoint-sha256', required=True)
    p.add_argument('--scene-frame', choices=['source_camera', 'world'], required=True)
    p.add_argument('--scope', choices=['new40_dense_pose', 'existing100_pose', 'diagnostic_smoke'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    for field in ['pose_manifest', 'native_manifest', 'source_root', 'validation_code', 'implementation_dir', 'checkpoint', 'output']:
        if getattr(a, field) is not None:
            setattr(a, field, getattr(a, field).resolve())
    sys.path.insert(0, str(a.validation_code))
    from evaluate_pose_manifest import load_sequence, validate_manifest, score_pose, angles, summarize, sha256, write_json
    from native_cycle_core import plan_windows, digest_json, pose_pair_metrics
    from coordinate_dense_metrics import dense_metrics, dense_prediction_valid, aggregate_dense_pairs, dense_groups, PROTOCOL
    records = validate_manifest(json.loads(a.pose_manifest.read_text(encoding='utf-8')))
    total_pairs = sum(len(r['frame_ids'])-1 for r in records.values())
    expected = {'new40_dense_pose': (40, 640), 'existing100_pose': (100, 6300)}
    if a.scope in expected and (len(records), total_pairs) != expected[a.scope]:
        raise ValueError('Full-design sequence/pair denominator differs from frozen protocol')
    if a.scope == 'new40_dense_pose' and a.native_manifest is None:
        raise ValueError('New40 requires corrected native dense manifest')
    if a.scope == 'existing100_pose' and a.native_manifest is not None:
        raise ValueError('Legacy dense labels must not enter existing100 evaluation')
    plans = {sid: plan_windows(len(rec['frame_ids'])-1, 8, 'all_nonoverlap8_plus_tail') for sid, rec in records.items()}
    if any(len(win['pair_indices']) != 8 for windows, _ in plans.values() for win in windows):
        raise ValueError('Fixed context must be exactly nine images')
    native = json.loads(a.native_manifest.read_text(encoding='utf-8')) if a.native_manifest else None
    if native:
        preflight_native(native, records, plans, digest_json)
        source = (a.source_root or Path(native['source_root'])).resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    checkpoint_sha = sha256(a.checkpoint)
    if checkpoint_sha != a.expected_checkpoint_sha256:
        raise ValueError('Checkpoint identity differs from predeclared checkpoint')
    provenance = {'scope': a.scope, 'checkpoint': str(a.checkpoint), 'checkpoint_sha256': checkpoint_sha,
        'pose_manifest_sha256': sha256(a.pose_manifest),
        'native_manifest_sha256': sha256(a.native_manifest) if native else None,
        'scene_frame': a.scene_frame, 'precision': a.precision, 'seed': 20261121,
        'input_contract': 'RGB/K only, normalized once; GT camera poses/depth/flows never passed to model',
        'context_frames': 9, 'window_ownership': 'first-window, full eight-pair windows plus tail',
        'pose_dense_same_forward': True, 'camera_convention': 'source to target: inv(C2W_next) @ C2W_source',
        'translation_units': 'millimetres in target camera axes', 'dense_protocol': PROTOCOL,
        'code_sha256': {path.name: sha256(path) for path in a.implementation_dir.glob('*.py')},
        'evaluator_sha256': {path.name: sha256(path) for path in Path(__file__).parent.glob('*.py')},
        'shared_metric_sha256': {name: sha256(a.validation_code / name) for name in
                                ['evaluate_pose_manifest.py', 'native_cycle_core.py']}}
    rows, dense_rows, verified = {}, {}, {}
    started = time.time()
    def save(status):
        complete = sum(r.get('status') == 'complete' for r in rows.values())
        scored = sum(r.get('successful_pairs', 0) for r in rows.values())
        windows_complete = sum(r.get('successful_windows', 0) for r in rows.values())
        result = {'status': status, 'provenance': provenance, 'sequences': rows,
            'groups': pose_groups_with_baselines(rows, records, summarize), 'elapsed_seconds': time.time()-started,
            'denominators': {'expected_sequences': len(records), 'successful_sequences': complete,
                'failed_or_pending_sequences': len(records)-complete, 'expected_pairs': total_pairs,
                'successful_pairs': scored, 'failed_or_pending_pairs': total_pairs-scored,
                'expected_windows': sum(len(x[0]) for x in plans.values()), 'successful_windows': windows_complete,
                'failed_or_pending_windows': sum(len(x[0]) for x in plans.values())-windows_complete}}
        write_json(a.output / 'results.json', result)
        write_json(a.output / 'provenance.json', provenance)
        write_json(a.output / 'verified_manifest.json', {'sequences': verified})
        if native:
            successful_dense_pairs = sum(r.get('successful_pairs', 0) for r in dense_rows.values())
            successful_dense_sequences = sum(r.get('status') == 'complete' for r in dense_rows.values())
            successful_dense_windows = sum(r.get('successful_windows', 0) for r in dense_rows.values())
            expected_windows = sum(len(x[0]) for x in plans.values())
            dense_status = status
            if status in ('complete', 'incomplete'):
                dense_status = 'complete' if successful_dense_sequences == len(records) else 'incomplete'
            write_json(a.output / 'dense_results.json', {'status': dense_status, 'provenance': provenance,
                'sequences': dense_rows, 'groups': dense_groups(dense_rows, records),
                'denominators': {'expected_sequences': len(records), 'successful_sequences': successful_dense_sequences,
                    'failed_or_pending_sequences': len(records)-successful_dense_sequences,
                    'expected_pairs': total_pairs, 'successful_pairs': successful_dense_pairs,
                    'failed_or_pending_pairs': total_pairs-successful_dense_pairs,
                    'expected_windows': expected_windows, 'successful_windows': successful_dense_windows,
                    'failed_or_pending_windows': expected_windows-successful_dense_windows},
                'pose_denominators': result['denominators']})
    save('initializing')
    try:
        import torch
        sys.path.insert(0, str(a.implementation_dir))
        from corrected_inference import load_corrected_checkpoint, predict_rgb
        from coordinate_geometry import validate_pair
        import corrected_inference
        if Path(corrected_inference.__file__).resolve().parent != a.implementation_dir:
            raise RuntimeError('Incorrect model implementation import')
        model, checkpoint = load_corrected_checkpoint(a.checkpoint, a.device, a.scene_frame)
        for name, digest in checkpoint['run']['code_sha256'].items():
            if provenance['code_sha256'].get(name) != digest:
                raise ValueError('Inference code differs from checkpoint training source: ' + name)
        provenance.update(coordinate_contract=checkpoint['coordinate_contract'], training_run=checkpoint['run'],
            optimizer_updates=checkpoint['optimizer_updates'], global_microstep=checkpoint['global_microstep'],
            samples_seen=checkpoint['samples_seen'], torch_version=torch.__version__)
        del checkpoint
        torch.set_num_threads(4); torch.manual_seed(20261121); np.random.seed(20261121)
        if a.precision == 'bf16' and not a.device.startswith('cuda'):
            raise ValueError('BF16 requires CUDA; CPU diagnostics must explicitly use FP32')
        save('running')
    except Exception as error:
        for sid, record in records.items():
            rows[sid] = {'status': 'failed', 'error': f'initialization: {type(error).__name__}: {error}',
                'expected_pairs': len(record['frame_ids'])-1, 'successful_pairs': 0, 'successful_windows': 0}
            dense_rows[sid] = {'status': 'failed', 'metrics': {}, 'unique_pairs_scored': 0}
        save('failed_initialization')
        raise
    for sid, record in records.items():
        windows, coverage = plans[sid]
        relative = np.full((len(record['frame_ids'])-1, 4, 4), np.nan)
        dense_pair_rows, journal, errors = [], [], []
        safe = hashlib.sha256(sid.encode()).hexdigest()[:20]
        try:
            rgb, gt, calibration, actual = load_sequence(record)
            if rgb.shape[1:] != (256, 320, 3):
                raise ValueError('RGB must be native 320x256')
            verified[sid] = actual
            gt_relative = np.linalg.inv(gt[1:]) @ gt[:-1]
            reference = load_dense_reference(source, native['sequences'][sid], rgb, gt_relative,
                calibration, sha256, validate_pair) if native else None
            for win in windows:
                ids = win['pair_indices']; fi = ids + [ids[-1]+1]
                entry = {'window_id': win['window_id'], 'pair_indices': ids, 'owned_pair_indices': win['owned_pair_indices'],
                    'source_frame_ids': [record['frame_ids'][i] for i in fi],
                    'timestamps_seconds': [record['timestamps_seconds'][i] for i in fi],
                    'rgb_sha256': [actual['rgb_sha256'][i] for i in fi]}
                try:
                    block = rgb[fi].astype(np.float32)/255
                    block = (block-np.array([.485,.456,.406], np.float32))/np.array([.229,.224,.225], np.float32)
                    images = torch.from_numpy(block.transpose(0,3,1,2).copy())[None].to(a.device)
                    intrinsic = torch.from_numpy(np.repeat(calibration[None], len(ids), axis=0).astype(np.float32))[None].to(a.device)
                    with torch.inference_mode(), torch.autocast(device_type=torch.device(a.device).type,
                            dtype=torch.bfloat16, enabled=a.precision == 'bf16'):
                        output = predict_rgb(model, images, intrinsic)
                    keys = ['rotation', 'translation'] + (['observed_flow', 'camera_flow', 'scene_flow', 'depth'] if native else [])
                    pred = {key: output[key][0].float().cpu().numpy() for key in keys}
                    rel = matrix_predictions(pred['rotation'], pred['translation'])
                    if len(rel) != len(ids):
                        raise ValueError('Model prediction count differs from frozen pair count')
                    window_dense = []
                    for local, index in enumerate(ids):
                        if index in win['owned_pair_indices']:
                            relative[index] = rel[local]
                        if native:
                            pp = {key: value[local] for key, value in pred.items()}
                            metrics = dense_metrics(pp, reference[index], a.scene_frame)
                            metrics.update(pose_pair_metrics(pp['rotation'], pp['translation'], gt_relative[index]))
                            window_dense.append({'pair_index': index, 'frame_ids': record['frame_ids'][index:index+2],
                                'timestamps_seconds': record['timestamps_seconds'][index:index+2], 'metrics': metrics,
                                'dense_prediction_valid': dense_prediction_valid(metrics),
                                'owned': index in win['owned_pair_indices']})
                    dense_pair_rows.extend(row for row in window_dense if row['owned'])
                    entry.update(status='complete' if np.isfinite(rel).all() else 'failed_nonfinite_pose',
                        relative=[x.tolist() if np.isfinite(x).all() else None for x in rel], pairs=window_dense)
                    if native:
                        entry['dense_status'] = 'complete' if all(r['dense_prediction_valid'] for r in window_dense) else 'invalid_prediction'
                    del output, images, intrinsic
                except Exception as error:
                    entry.update(status='failed', error=f'{type(error).__name__}: {error}')
                    errors.append(entry['error']); torch.cuda.empty_cache()
                journal.append(entry)
                write_json(a.output / f'{safe}_windows.json', {'sequence_id': sid, 'windows': journal})
                print('corrected XL', sid, 'window', win['window_id'], entry['status'], flush=True)
            valid = np.isfinite(relative).all(axis=(1,2))
            row = {'status': 'complete' if valid.all() and all(w['status'] == 'complete' for w in journal) else 'failed',
                   'expected_pairs': len(relative), 'successful_pairs': int(valid.sum()),
                   'failed_pairs': int((~valid).sum()), 'errors': errors, 'coverage': coverage}
            if valid.all():
                metrics, c2w = score_pose(gt, relative)
                row.update(metrics)
                if row['status'] != 'complete':
                    for key in ['rpe_r', 'rotation_ratio', 'translation_error_mm', 'path_ratio',
                                'ate_sim3_mm', 'pred_rotation_degrees']:
                        row[key + '_incomplete_diagnostic'] = row.get(key)
                        row[key] = None
            else:
                c2w = np.full((len(rgb),4,4), np.nan)
                row.update(rpe_r=None, rotation_ratio=None, translation_error_mm=None, path_ratio=None, ate_sim3_mm=None)
            row['identity_rpe_r'] = float(angles(gt_relative[:, :3, :3]).mean())
            row['zero_translation_error_mm'] = float(np.linalg.norm(gt_relative[:, :3, 3], axis=-1).mean())
        except Exception as error:
            row = {'status': 'failed', 'error': f'{type(error).__name__}: {error}', 'expected_pairs': len(relative),
                   'successful_pairs': 0, 'failed_pairs': len(relative)}
            c2w = np.full((len(relative)+1,4,4), np.nan)
            torch.cuda.empty_cache()
        row.update(successful_windows=sum(w['status'] == 'complete' for w in journal),
            expected_windows=len(windows), pose_file=f'{safe}_poses.npz', windows_file=f'{safe}_windows.json')
        write_json(a.output / f'{safe}_windows.json', {'sequence_id': sid, 'windows': journal,
                                                     'sequence_status': row['status']})
        np.savez_compressed(a.output / f'{safe}_poses.npz', relative=relative, c2w=c2w)
        rows[sid] = row
        if native:
            dense_summary = aggregate_dense_pairs(dense_pair_rows, len(relative))
            dense_complete = row['status'] == 'complete' and dense_summary['successful_pairs'] == len(relative)
            if not dense_complete:
                for stat in dense_summary['metrics'].values():
                    stat['incomplete_diagnostic_value'] = stat['value']; stat['value'] = None
            dense_rows[sid] = {**dense_summary, 'status': 'complete' if dense_complete else 'failed',
                              'successful_windows': sum(w.get('dense_status') == 'complete' for w in journal),
                              'metadata': native['sequences'][sid]['metadata']}
        save('running')
        print('corrected XL', sid, row['status'], row.get('rpe_r'), flush=True)
    status = 'complete' if all(row['status'] == 'complete' for row in rows.values()) else 'incomplete'
    save(status)
    if status != 'complete' or (native and any(row['status'] != 'complete' for row in dense_rows.values())):
        raise SystemExit('Evaluation incomplete; all failed/pending denominators retained')


if __name__ == '__main__':
    main()
