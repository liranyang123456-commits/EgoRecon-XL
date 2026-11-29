"""Run frozen XL models with corrected dense scoring; reuse unmodified native runner.

All evaluate_native_cycle.py arguments are forwarded, plus --frozen-protocol.
The legacy runner is reused only for verified input loading, inference, journals
and failure accounting. Its dense scoring function is explicitly replaced in
memory and every output provenance block records this change before writing.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import evaluate_native_cycle as runner
from native_cycle_core import sha256_file, digest_json
from new_dense_metrics import dense_pair_metrics, DENSE_PROTOCOL

def preflight(manifest_path, protocol_path, source_root, checkpoint_path, implementation):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    check = dict(manifest); claimed = check.pop('manifest_sha256')
    if digest_json(check) != claimed:
        raise ValueError('Native manifest checksum mismatch')
    protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    if not protocol['protocol_id'].endswith('_v3'):
        raise ValueError('Corrected new-region v3 protocol required')
    ck = sha256_file(checkpoint_path)
    models = [m for m in protocol['models'] if m['checkpoint_sha256'] == ck and m['implementation'] == implementation]
    if len(models) != 1:
        raise ValueError('Checkpoint/implementation is not one of the three frozen XL models')
    records = manifest['sequences']
    if len(records) != 40 or manifest['protocol']['image_size_width_height'] != [320,256]:
        raise ValueError('Full corrected design must contain 40 native 320x256 sequences')
    root = Path(source_root or manifest['source_root'])
    cells = set(); metadata_hashes = {}
    for sid, seq in records.items():
        md = seq['metadata']; cells.add((md['mesh_id'], md['camera_program_id'], md['tissue_program_id'], md['version']))
        if md.get('fps') != 30 or len(seq['pairs']) != 16 or seq['coverage']['unique_scored_pairs'] != 16:
            raise ValueError('Wrong cadence/full sequence coverage: '+sid)
        paths = [root / row['path_relative'] for row in seq['pairs']]
        meta_path = paths[0].parent / 'metadata.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if (meta.get('cache_version') != 'target-raster-zbuffer-horizon-v2'
                or meta.get('stride_frames') != 16 or meta.get('next_position_horizon_frames') != 16
                or meta.get('pairs') != 16 or len(meta.get('render_contract_sha256','')) != 64
                or meta.get('depth_source') != 'source EXR Position camera-z, float32 millimetres; no PNG quantization'):
            raise ValueError('Unverified corrected exporter contract: '+sid)
        metadata_hashes[sid] = sha256_file(meta_path)
        for i, (path, row) in enumerate(zip(paths, seq['pairs'])):
            ids = [i*16,(i+1)*16]
            if row['frame_ids'] != ids or not np.allclose(row['timestamp_seconds'], np.array(ids)/30, atol=1e-12, rtol=0):
                raise ValueError('Wrong frozen sample indices/timestamps: '+sid)
            if row['source_image_shape'] != [256,320,3]:
                raise ValueError('Scoring requires native model-sized RGB without interpolation')
            # Read scalar fields only; the parent runner verifies every complete
            # NPZ checksum before inference, including all RGB/GT arrays.
            with np.load(path, allow_pickle=False) as z:
                actual = [int(z['source_frame_id']),int(z['target_frame_id'])]
                if actual != ids or int(z['flow_horizon_frames']) != 16:
                    raise ValueError('NPZ material horizon/source frame mismatch')
                if not np.allclose([float(z['source_timestamp_seconds']),float(z['target_timestamp_seconds'])], np.array(ids)/30, atol=1e-12, rtol=0):
                    raise ValueError('NPZ material timestamp mismatch')
    meshes = set(protocol['split']['target_new_mesh_ids'])
    programs = {p['camera_program_id'] for p in protocol['design']['camera_programs']}
    tissues = {p['tissue_program_id'] for p in protocol['design']['tissue_programs']}
    expected = {(m,p,'D00','camera_only') for m in meshes for p in programs}
    expected |= {(m,'P00',d,'tissue_only') for m in meshes for d in tissues}
    expected |= {(m,p,d,'both') for m in meshes for p in programs for d in tissues}
    if cells != expected or len(cells) != 40:
        raise ValueError('Incomplete or duplicated prospective factor design')
    return {'protocol_id': protocol['protocol_id'], 'protocol_sha256': sha256_file(protocol_path),
            'frozen_model_id': models[0]['id'], 'export_metadata_sha256': metadata_hashes,
            'dense_metric_protocol': DENSE_PROTOCOL,
            'adapter_code_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in
                ['evaluate_new_dense.py','new_dense_metrics.py','evaluate_native_cycle.py','native_cycle_core.py']}}

def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--frozen-protocol', required=True)
    options, forwarded = p.parse_known_args()
    values = argparse.ArgumentParser(add_help=False)
    for name in ['manifest','checkpoint','implementation','source-root']:
        values.add_argument('--'+name, required=name != 'source-root')
    args, _ = values.parse_known_args(forwarded)
    if any(flag in forwarded for flag in ['--pose-only','--allow-smoke','--allow-legacy-dense-diagnostic']):
        raise ValueError('New dense primary requires complete corrected design; diagnostic bypasses forbidden')
    audit = preflight(args.manifest, options.frozen_protocol, args.source_root, args.checkpoint, args.implementation)
    runner.dense_pair_metrics = dense_pair_metrics
    original_write = runner.write_json
    def write_with_dense_provenance(path, value):
        if 'provenance' in value:
            value['schema'] = 'egorecon-new-region-corrected-dense-v1'
            value['provenance'].update(audit)
            value['provenance']['metric_protocol'] = DENSE_PROTOCOL
            value['provenance']['evaluation_scope'] = 'new_region_corrected_dense_magnitude_and_pose'
        original_write(path, value)
    runner.write_json = write_with_dense_provenance
    sys.argv = [sys.argv[0]] + forwarded
    runner.main()

if __name__ == '__main__':
    main()
