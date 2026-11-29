"""Reloc3r-512 pairwise rotation evaluation on the frozen native manifest.

The model returns camera 2 -> camera 1. This direction is frozen from the
implementation and the earlier matched adapter, never selected with GT. Each
native pair is inferred once, with two input images (XL uses nine-frame windows).
Translation has unknown scale and is saved for provenance but never scored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from evaluate_pose_manifest import load_sequence, validate_manifest, summarize, sha256, write_json
from evaluate_external_native_pose import score_rotation_only


def preprocess_rgb(rgb, size=512):
    """Match verified run_reloc3r_bench.load_view, without a PNG round trip."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Reloc3r requires HWC RGB uint8 images')
    height, width = rgb.shape[:2]
    if min(height, width) < 1 or size != 512:
        raise ValueError('Expected nonempty images and the frozen 512 model size')
    scale = size / max(width, height)
    resized = (int(width * scale) // 16 * 16, int(height * scale) // 16 * 16)
    if min(resized) < 16:
        raise ValueError('Image aspect ratio produces an empty patch dimension')
    image = Image.fromarray(rgb).resize(resized, Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return np.ascontiguousarray((array - np.float32(.5)) / np.float32(.5))


def relative_from_second_to_first(model_pose):
    """Convert the fixed second-to-first contract to native current-to-next.

    No GT argument is accepted. A malformed model transform fails its pair;
    arbitrary scaling/reflection is not silently repaired into a rotation.
    """
    pose = np.asarray(model_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Expected one finite 4x4 Reloc3r transform')
    if not np.allclose(pose[3], [0, 0, 0, 1], rtol=0, atol=1e-6):
        raise ValueError('Nonhomogeneous Reloc3r transform')
    rotation = pose[:3, :3]
    if np.linalg.det(rotation) <= 0 or not np.allclose(
        # The actual model enables TF32; its SVD reconstruction matmuls have
        # ~0.002 maximum entrywise orthogonality error in archived predictions.
        # Retain this bounded numerical residual and use the common SO(3) scorer.
        rotation @ rotation.T, np.eye(3), rtol=0, atol=5e-3
    ):
        raise ValueError('Improper or nonorthogonal Reloc3r rotation')
    return np.linalg.inv(pose)


def score_reloc3r_rotation(gt_c2w, relative):
    result = score_rotation_only(gt_c2w, relative)
    result['ate_undefined_reason'] = 'pairwise_relative_translation_has_uncalibrated_scale'
    result['translation_units'] = 'arbitrary; all translation and trajectory metrics withheld'
    return result


def module_sources(repository):
    """Record actual imported in-repository files as well as the full snapshot."""
    result = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_file() and path.is_relative_to(repository):
            result[name] = {'path': str(path.relative_to(repository)), 'sha256': sha256(path)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repository', type=Path, default=Path('/data/egorecon/sota/Endo_FASt3r'))
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('/data/egorecon/sota/reloc3r_weights/Reloc3r-512.pth'))
    parser.add_argument('--expected-checkpoint-sha256')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a fresh directory')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    records = validate_manifest(manifest)
    checkpoint_hash = sha256(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_hash != args.expected_checkpoint_sha256:
        parser.error('Checkpoint differs from the frozen preflight identity')

    import torch
    torch.manual_seed(20261121)
    np.random.seed(20261121)
    torch.set_num_threads(4)
    repository = args.repository.resolve()
    sys.path.insert(0, str(repository))
    from reloc3r.reloc3r_relpose import Reloc3rRelpose
    import reloc3r.reloc3r_relpose as implementation
    if not Path(implementation.__file__).resolve().is_relative_to(repository):
        raise RuntimeError('Reloc3r imported from a different repository')
    for module_name in ['models.blocks', 'models.pos_embed']:
        dependency = Path(sys.modules[module_name].__file__).resolve()
        if not dependency.is_relative_to(repository / 'croco'):
            raise RuntimeError('Reloc3r CroCo dependency imported from a different repository: ' + module_name)
    model = Reloc3rRelpose(img_size=512)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    # Earlier scripts allowed non-strict loading; this run must account for all weights.
    model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
    del checkpoint
    model = model.to(args.device).eval()
    args.output.mkdir(parents=True)
    provenance = {
        'method': 'reloc3r512', 'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': checkpoint_hash, 'manifest_sha256': sha256(args.manifest),
        'repository': str(repository), 'precision': 'fp32', 'seed': 20261121,
        'context_frames': 2, 'comparison_context_note': 'Reloc3r uses independent pairs; XL uses nine-frame windows',
        'preprocessing': 'verified historical Reloc3r adapter: long side512, floor each dimension to16, PIL bilinear, RGB[-1,1]',
        'input_matching': 'identical raw RGB/frame IDs/timestamps; model-native resize differs from XL320x256',
        'network_inputs': 'two RGB tensors only; no GT poses, calibration, or labels',
        'camera_convention': 'model pose maps camera2 to camera1; native relative = inverse(model pose)',
        'direction_selection': 'fixed before inference; no GT-selected direction, scale, or convention',
        'direction_evidence': 'reloc3r implementation and matched_pose_20261120.py fixed pred_next=pred_current@model_pose',
        'historical_warning': 'run_reloc3r_bench.py GT-selected chain direction is deliberately not reused',
        'translation_policy': 'all metric translation, path and ATE values withheld because scale is uncalibrated',
        'rotation_numerics': 'raw transforms retained; reject reflection/nonfinite or max|RRt-I|>0.005; common polar-SO3 scoring handles bounded TF32 residuals',
        'sampling': 'all consecutive native-manifest pairs exactly once; final image_next is included by common loader',
        'source_sha256': {str(p.relative_to(repository)): sha256(p) for p in repository.rglob('*.py') if p.is_file()},
        'imported_sources': module_sources(repository),
        'evaluator_sha256': sha256(__file__),
        'shared_source_sha256': {name: sha256(Path(__file__).with_name(name)) for name in
                                 ['evaluate_pose_manifest.py', 'evaluate_external_native_pose.py', 'native_cycle_core.py']},
        'torch_version': torch.__version__, 'numpy_version': np.__version__,
        'torch_cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'checkpoint_load_policy': 'strict=True: no missing or unexpected keys accepted',
    }
    write_json(args.output / 'provenance.json', provenance)
    rows, verified_records = {}, {}
    started = time.time()
    for sid, record in sorted(records.items()):
        begin = time.time()
        journal = []
        expected_pairs = len(record['frame_ids']) - 1
        try:
            rgb, gt, _, verified = load_sequence(record)
            verified_records[sid] = verified
            relative = np.full((len(rgb)-1, 4, 4), np.nan)
            native_output = np.full_like(relative, np.nan)
            for index in range(len(rgb)-1):
                pair = {'pair_index': index,
                        'source_frame_ids': record['frame_ids'][index:index+2],
                        'timestamps_seconds': record['timestamps_seconds'][index:index+2]}
                first = second = prediction = features = pose_tensor = None
                try:
                    first = torch.from_numpy(preprocess_rgb(rgb[index]))[None].to(args.device)
                    second = torch.from_numpy(preprocess_rgb(rgb[index+1]))[None].to(args.device)
                    with torch.inference_mode():
                        prediction, features = model({'img': first}, {'img': second})
                    pose_tensor = prediction['pose']
                    if tuple(pose_tensor.shape) not in [(1, 4, 4), (1, 16)]:
                        raise ValueError('Unexpected Reloc3r pose output shape: ' + str(tuple(pose_tensor.shape)))
                    native_output[index] = pose_tensor[0].float().cpu().numpy().reshape(4, 4)
                    relative[index] = relative_from_second_to_first(native_output[index])
                    raw_rotation = native_output[index, :3, :3]
                    pair.update(status='complete', processed_shape=list(first.shape),
                                raw_rotation_determinant=float(np.linalg.det(raw_rotation)),
                                raw_rotation_max_orthogonality_error=float(np.max(np.abs(raw_rotation @ raw_rotation.T - np.eye(3)))))
                except Exception as error:
                    pair.update(status='failed', error=f'{type(error).__name__}: {error}')
                finally:
                    first = second = prediction = features = pose_tensor = None
                if pair['status'] != 'complete':
                    if str(args.device).startswith('cuda'):
                        torch.cuda.empty_cache()
                journal.append(pair)
            n_success = sum(p['status'] == 'complete' for p in journal)
            if n_success == expected_pairs:
                row = score_reloc3r_rotation(gt, relative)
                row['status'] = 'complete'
            else:
                row = {'status': 'failed', 'rpe_r': None,
                       'error': 'Incomplete native pairs; no surviving-pair sequence mean is ranked'}
            row.update(expected_pairs=expected_pairs, successful_pairs=n_success,
                       invalid_or_missing_pairs=expected_pairs-n_success,
                       coverage={'available_pairs': expected_pairs, 'unique_primary_pairs': n_success,
                                 'overlap_pairs_scored_twice': 0, 'context_frames': 2})
            safe = hashlib.sha256(sid.encode()).hexdigest()[:24]
            np.savez_compressed(args.output / (safe + '_poses.npz'),
                                relative=relative, raw_second_to_first=native_output)
            write_json(args.output / (safe + '_pairs.json'), {'sequence_id': sid, 'pairs': journal})
            row.update(pose_file=safe+'_poses.npz', pairs_file=safe+'_pairs.json')
        except Exception as error:
            row = {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                   'expected_pairs': expected_pairs, 'successful_pairs': 0,
                   'invalid_or_missing_pairs': expected_pairs}
        row['seconds'] = time.time()-begin
        rows[sid] = row
        write_json(args.output / 'verified_manifest.json', {'sequences': verified_records})
        write_json(args.output / 'results.json', {'status': 'running', 'provenance': provenance,
                   'sequences': rows, 'groups': summarize(rows, records)})
        print('reloc3r512', sid, row['status'], row.get('rpe_r', row.get('error')), flush=True)
    status = 'complete' if len(rows) == len(records) and all(r['status'] == 'complete' for r in rows.values()) else 'incomplete'
    provenance['imported_sources'] = module_sources(repository)
    write_json(args.output / 'provenance.json', provenance)
    write_json(args.output / 'results.json', {'status': status, 'provenance': provenance,
               'sequences': rows, 'groups': summarize(rows, records), 'elapsed_seconds': time.time()-started,
               'denominators': {'expected_sequences': len(records), 'expected_unique_pairs': sum(len(r['frame_ids'])-1 for r in records.values()),
                                'successful_unique_pairs': sum(r['successful_pairs'] for r in rows.values()),
                                'failed_or_missing_unique_pairs': sum(r['invalid_or_missing_pairs'] for r in rows.values())}})
    if status != 'complete':
        raise SystemExit('Reloc3r inference incomplete; failed inputs/pairs retained in denominators')


if __name__ == '__main__':
    main()
