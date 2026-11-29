#!/usr/bin/env python3
"""Resume an interrupted corrected-data continuation from one of its own checkpoints.

The audited trainer (train_corrected_xl.py) only starts fresh runs, so after a machine shutdown an
unfinished run would restart from its warm-start and repeat every update. This wrapper restores the
model, the optimizer state and the step counters from the latest checkpoint of an interrupted run and
continues it to the same budget.

Data order: the trainer's loader is DataLoader(shuffle=True, generator=seeded, drop_last=True) with
persistent worker processes. Its order is reproduced by replaying that generator (see replay_order) and
the microbatches the interrupted run had already consumed are skipped without loading them for training.
The dataset has no random augmentation, so the resumed run sees exactly the batches an uninterrupted run
would have seen; only dropout randomness and GPU non-determinism differ.

Two checks guard the replay. replay_self_test() compares it with a real DataLoader built like the
trainer's, across epoch boundaries, before anything is resumed. The trainer also logs a running digest
of the images and frame indices of every microbatch it consumed; before training continues, the digest
of the replayed prefix is recomputed, over the first microbatches of the run up to the checkpoint
(at most VERIFY_CAP_MICROBATCHES), and must equal every digest the interrupted run logged inside that
range, otherwise the resume is refused.

Nothing of the interrupted run is overwritten: history is appended, a resume record is written and the
original run manifest is kept. The configuration, the training data, the budget and the training code
must be identical to those recorded in the checkpoint, otherwise the resume is refused.

The wrapper lives outside the frozen training-code directory: --code-dir points at the directory that
holds train_corrected_xl.py and its modules, whose files must be unchanged since the interrupted run.

Usage:
  train_corrected_xl_resume.py --self-test
  train_corrected_xl_resume.py --code-dir CODE --config C --data D --manifest M --output RUN_DIR
                               --resume CKPT [--recovery-every N] [--device cuda]
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

# replay_order mirrors the DataLoader internals of this torch series.
TORCH_SERIES = '2.5.'
# The replayed prefix is read and digested again up to this many microbatches (a few minutes). The order of
# the loader's first epoch is one permutation, so a prefix of it verifies that epoch as a whole.
VERIFY_CAP_MICROBATCHES = 8000
VERIFY_WORKERS = 24


def trainer_loader(dataset, batch_size, seed, workers):
    """The DataLoader exactly as train_corrected_xl.py builds it."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=workers > 0)


def replay_order(length, seed, batch_size, microbatches, persistent):
    """Microbatch index lists in the order of the trainer's loader, as many as asked for.

    Every iterator of that loader takes its permutations from the seeded generator: RandomSampler draws one
    permutation for the epoch and, once it is advanced past its last sample, a second one for the empty
    remainder. A newly created iterator draws the worker base seed before that. With persistent workers the
    iterator is created once and later epochs only reset it, without a draw.
    """
    if not torch.__version__.startswith(TORCH_SERIES):
        raise RuntimeError(f'replay_order mirrors the DataLoader of torch {TORCH_SERIES}x; this environment '
                           f'runs torch {torch.__version__}')
    generator = torch.Generator().manual_seed(seed)
    order = []
    while len(order) < microbatches:
        if not order or not persistent:
            torch.empty((), dtype=torch.int64).random_(generator=generator)       # worker base seed
        permutation = torch.randperm(length, generator=generator).tolist()
        torch.randperm(length, generator=generator)                                # empty remainder, still advances the generator
        order += [permutation[i:i + batch_size] for i in range(0, length - length % batch_size, batch_size)]
    return order[:microbatches]


def replay_self_test():
    """The replay must reproduce the real loader's order exactly, across epoch boundaries, for both loader
    configurations the trainer can build (with and without worker processes)."""
    for workers in (0, 4):
        for length, batch_size, seed in ((37, 4, 0), (50, 2, 20261121), (23, 3, 7), (64, 8, 12345)):
            loader = trainer_loader(list(range(length)), batch_size, seed, workers)
            real = []
            for _ in range(4):                      # four epochs of one loader object, as the trainer uses it
                real += [batch.tolist() for batch in loader]
            if replay_order(length, seed, batch_size, len(real), persistent=workers > 0) != real:
                raise RuntimeError(f'data-order replay differs from the DataLoader for length {length}, '
                                   f'batch {batch_size}, seed {seed}, workers {workers}')
            del loader
    return True


class FollowUp(Sampler):
    """Yields given microbatches, in order."""

    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def verify_prefix(dataset, prefix, logged, accumulation, workers):
    """The trainer's running digest of the microbatches before the checkpoint, recomputed from the replayed order.

    Every digest the interrupted run logged up to the checkpoint must be reproduced, otherwise the resumed run
    would not continue the same data order and the resume is refused. The digest is returned, so that the
    resumed segment extends it to the whole run as the trainer would have.
    """
    expected = {int(record['optimizer_updates']): record['training_order_sha256'] for record in logged
                if 'training_order_sha256' in record and int(record['optimizer_updates']) * accumulation <= len(prefix)}
    if not expected:
        raise ValueError('The interrupted run logged no training-order digest up to the checkpoint; '
                         'the replayed order cannot be verified')
    loader = DataLoader(dataset, batch_sampler=FollowUp(prefix), num_workers=max(workers, VERIFY_WORKERS))
    digest = hashlib.sha256()
    microstep = 0
    started = time.monotonic()
    for batch in loader:
        digest.update(batch['image_k'].numpy().tobytes())
        digest.update(batch['frame_indices'].numpy().tobytes())
        microstep += 1
        update, remainder = divmod(microstep, accumulation)
        if remainder == 0 and update in expected and digest.hexdigest() != expected[update]:
            raise ValueError(f'The replayed data order differs from the interrupted run at optimizer update {update}')
        if microstep % 2000 == 0:
            print(json.dumps({'verifying_data_order': microstep, 'of': len(prefix),
                              'seconds': round(time.monotonic() - started, 1)}), flush=True)
    del loader
    return digest, len(expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-dir', type=Path, help='directory holding train_corrected_xl.py and its modules')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, help='the interrupted run directory')
    parser.add_argument('--resume', type=Path, help='a checkpoint saved by that run')
    parser.add_argument('--recovery-every', type=int, default=0,
                        help='also write a rolling recovery checkpoint (checkpoint_recovery.pt) every N updates')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    replay_self_test()
    if args.self_test:
        print('REPLAY_SELF_TEST_OK', flush=True)
        return
    missing = [name for name in ('code_dir', 'config', 'data', 'manifest', 'output', 'resume')
               if getattr(args, name) is None]
    if missing:
        raise SystemExit('--code-dir, --config, --data, --manifest, --output and --resume are required')
    script_root = args.code_dir.resolve()
    sys.path.insert(0, str(script_root))
    import train_corrected_xl  # noqa: E402  (the audited trainer; only its checkpoint writer is reused)
    from coordinate_geometry import coordinate_contract, sha256_file  # noqa: E402
    from egorecon_xl_data import CorrectedClipDataset  # noqa: E402
    from egorecon_xl_model import EgoReconXL  # noqa: E402
    from retrain_losses import compute_losses  # noqa: E402
    save_checkpoint = train_corrected_xl.save_checkpoint

    config = json.loads(args.config.read_text(encoding='utf-8'))
    training, model_config = dict(config['training']), dict(config['model'])
    scene_frame = model_config.get('scene_frame', 'source_camera')
    budget = int(training['optimizer_updates'])
    accumulation = int(training.get('accumulation', 1))
    batch_size = int(training['batch_size'])
    workers = int(training.get('workers', 0))
    milestones = sorted(set(int(x) for x in training.get('save_updates', []) + [budget]))
    seed = int(training['seed'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    run = checkpoint['run']
    without_pretrained = lambda cfg: {k: v for k, v in cfg.items() if k != 'pretrained'}  # noqa: E731
    if run['training'] != training or without_pretrained(run['model']) != without_pretrained(model_config) \
            or run.get('data') != config['data']:
        raise ValueError('The checkpoint was trained with a different configuration')
    if run.get('optimizer_update_budget') != budget or run.get('microbatch_accumulation') != accumulation:
        raise ValueError('Budget or accumulation differs from the interrupted run')
    code_sha = {path.name: sha256_file(path) for path in sorted(script_root.glob('*.py'))}
    for name, digest in run['code_sha256'].items():
        if code_sha.get(name) != digest:
            raise ValueError('Training code changed since the interrupted run: ' + name)
    if (args.output / 'training_complete.json').exists():
        raise ValueError('The run directory already holds a completed run')
    for name in ('history.jsonl', 'run_manifest.json', 'training_manifest_snapshot.json'):
        if not (args.output / name).exists():
            raise ValueError('Not an interrupted run directory: ' + name + ' is missing')
    start_update = int(checkpoint['optimizer_updates'])
    microstep = int(checkpoint['global_microstep'])
    samples_seen = int(checkpoint['samples_seen'])
    skip = start_update * accumulation
    if skip != microstep or samples_seen != microstep * batch_size:
        raise ValueError('Checkpoint counters are inconsistent')
    if not 0 < start_update <= budget:
        raise ValueError('The checkpoint is not inside the training budget')
    if checkpoint.get('coordinate_contract') != coordinate_contract(scene_frame):
        raise ValueError('Checkpoint coordinate contract differs from the configuration')

    dataset = CorrectedClipDataset(args.data, args.manifest, scene_frame=scene_frame,
                                   clip_length=int(config['data'].get('clip_length', 8)),
                                   window_stride=int(config['data'].get('window_stride', 1)),
                                   training=True, verify_hashes=True)
    if dataset.manifest['manifest_sha256'] != run['manifest_sha256'] \
            or len(dataset) != run['training_clip_count'] or dataset.pair_count != run['training_pair_count']:
        raise ValueError('The training data differ from the interrupted run')
    order = replay_order(len(dataset), seed, batch_size, budget * accumulation, persistent=workers > 0)

    history = args.output / 'history.jsonl'
    previous = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines() if line.strip()]
    logged = [record for record in previous if 'optimizer_updates' in record]
    # The interrupted attempt usually logged some updates after its last checkpoint. Those updates are trained
    # again; their log lines are kept, and the resumed segment is marked in its own lines.
    before = [record for record in logged if int(record['optimizer_updates']) <= start_update]
    elapsed_before = float(before[-1]['elapsed_seconds']) if before else 0.0
    # The digest the interrupted run had accumulated at the checkpoint is recomputed over the replayed prefix,
    # which also proves that the replayed order is the order that run consumed.
    verify_upto = min(skip, VERIFY_CAP_MICROBATCHES)
    order_digest, verified_digests = verify_prefix(dataset, order[:verify_upto], logged, accumulation, workers)
    if verify_upto < skip:
        # Only part of the skipped range could be digested, so the resumed segment keeps a digest of its own.
        order_digest = hashlib.sha256()
    loader = DataLoader(dataset, batch_sampler=FollowUp(order[skip:]), num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    del order

    model_config['pretrained'] = False
    model = EgoReconXL(**model_config)
    model.load_state_dict(checkpoint['model'], strict=True)
    device = torch.device(args.device)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training['learning_rate']),
                                  weight_decay=float(training.get('weight_decay', .01)))
    optimizer.load_state_dict(checkpoint['optimizer'])
    resume_sha = sha256_file(args.resume)
    del checkpoint

    last_logged = int(logged[-1]['optimizer_updates']) if logged else 0
    record = {'resume': {'from_update': start_update, 'global_microstep': microstep, 'samples_seen': samples_seen,
                         'skipped_microbatches': skip, 'checkpoint': str(args.resume), 'checkpoint_sha256': resume_sha,
                         'updates_trained_again': max(last_logged - start_update, 0),
                         'data_order': 'replayed from the seeded generator of the original loader; consumed microbatches skipped',
                         'data_order_verified': f'{verified_digests} logged training-order digests reproduced '
                                                f'over the first {verify_upto} microbatches (digest of the '
                                                f'{"whole run" if verify_upto == skip else "resumed segment only"})',
                         'recovery_every_updates': args.recovery_every, 'code_sha256': code_sha,
                         'wrapper_sha256': sha256_file(Path(__file__))}}
    with history.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)
    if start_update == budget:
        # The final checkpoint had been saved and only the completion record was lost.
        final = {'status': 'complete', 'optimizer_updates': budget, 'global_microstep': microstep,
                 'expected_global_microstep': budget * accumulation, 'samples_seen': samples_seen,
                 'training_order_sha256': before[-1].get('training_order_sha256') if before else None,
                 'elapsed_seconds': elapsed_before,
                 'final_checkpoint': args.resume.name,
                 'final_training_metrics': {k: v for k, v in (before[-1] if before else {}).items()
                                            if isinstance(v, float) and k not in ('elapsed_seconds', 'gradient_norm')},
                 'heldout_evaluation': 'not run by training process',
                 'completion_record_written_after_resume': True}
        (args.output / 'training_complete.json').write_text(json.dumps(final, indent=2, allow_nan=False), encoding='utf-8')
        return

    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    iterator = iter(loader)
    started = time.monotonic()
    for update in range(start_update + 1, budget + 1):
        optimizer.zero_grad(set_to_none=True)
        aggregate = {}
        teacher_flow = update <= int(training.get('gt_flow_optimizer_updates', 0))
        teacher_depth = update <= int(training.get('gt_depth_optimizer_updates', 0))
        for _ in range(accumulation):
            batch = next(iterator)
            order_digest.update(batch['image_k'].numpy().tobytes())
            order_digest.update(batch['frame_indices'].numpy().tobytes())
            samples_seen += batch['image_k'].shape[0]
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch['image_k'], batch['intrinsic'], image_next=batch['image_next'],
                                observed_flow_gt=batch['observed_flow_gt'] if teacher_flow else None,
                                depth_gt=batch['depth_mm'] if teacher_depth else None)
            losses = compute_losses(outputs, batch, scene_frame, training.get('loss_weights'))
            if not torch.isfinite(losses['total']):
                raise FloatingPointError('Nonfinite loss at optimizer update ' + str(update))
            (losses['total'] / accumulation).backward()
            for key, value in losses.items():
                aggregate[key] = aggregate.get(key, 0.0) + float(value.detach()) / accumulation
            microstep += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get('gradient_clip', 1.)),
                                                  error_if_nonfinite=True)
        optimizer.step()
        if update % int(training.get('log_every_updates', 10)) == 0 or update in milestones:
            entry = {'optimizer_updates': update, 'global_microstep': microstep, 'samples_seen': samples_seen,
                     'teacher_flow': teacher_flow, 'teacher_depth': teacher_depth, 'gradient_norm': float(grad_norm),
                     'elapsed_seconds': elapsed_before + time.monotonic() - started,
                     'training_order_sha256': order_digest.hexdigest(), 'resumed_segment': True, **aggregate}
            print(json.dumps(entry, allow_nan=False), flush=True)
            with history.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(entry, allow_nan=False) + '\n')
        if update in milestones:
            save_checkpoint(args.output / f'checkpoint_update{update:06d}.pt', model, optimizer, run, update, microstep, samples_seen)
        elif args.recovery_every and update % args.recovery_every == 0:
            recovery = args.output / 'checkpoint_recovery.pt'
            save_checkpoint(recovery, model, optimizer, run, update, microstep, samples_seen)
            # Written after the checkpoint, so that a sidecar always describes a complete file.
            (args.output / 'checkpoint_recovery.json').write_text(
                json.dumps({'optimizer_updates': update, 'global_microstep': microstep,
                            'samples_seen': samples_seen}), encoding='utf-8')

    if microstep != budget * accumulation:
        raise RuntimeError('Microstep counter does not close the budget')
    final = {'status': 'complete', 'optimizer_updates': budget, 'global_microstep': microstep,
             'expected_global_microstep': budget * accumulation, 'samples_seen': samples_seen,
             'training_order_sha256': order_digest.hexdigest(),
             'elapsed_seconds': elapsed_before + time.monotonic() - started,
             'final_checkpoint': f'checkpoint_update{budget:06d}.pt', 'final_training_metrics': aggregate,
             'heldout_evaluation': 'not run by training process',
             'resumed': {'from_update': start_update, 'checkpoint_sha256': resume_sha,
                         'training_order_sha256_covers': ('the whole run: the digest before the checkpoint was '
                                                          'recomputed from the replayed order and compared with the '
                                                          'logged digests' if verify_upto == skip else
                                                          'updates after the resume only: the logged digests were '
                                                          'reproduced over the first microbatches of the run')}}
    (args.output / 'training_complete.json').write_text(json.dumps(final, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
