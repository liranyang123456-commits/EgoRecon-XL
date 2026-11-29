"""Run available external pose models on the bridge-verified full native cohort."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/data/miniconda/envs/fast3r/bin/python'
manifest = ROOT/'full_native_external_manifest.json'
bridge = json.loads((ROOT/'full_native_external_bridge_audit.json').read_text())
assert bridge['status'] == 'matched'
assert bridge['matched_sequences'] == 100 and bridge['matched_unique_pairs'] == 6300
assert bridge['external_manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
tasks = [('vggt','external_smoke_vggt2'), ('streamvggt','external_smoke_stream'), ('reloc3r','external_smoke_reloc3r')]
frozen = []
for method, smoke in tasks:
    data = json.loads((ROOT/smoke/'results.json').read_text())
    assert data['status'] == 'complete'
    provenance = data['provenance']
    dest = ROOT/('external_full_native_'+method)
    assert not dest.exists(), f'Refuse overwrite: {dest}'
    entry = 'evaluate_reloc3r_native_pose.py' if method == 'reloc3r' else 'evaluate_external_native_pose.py'
    cmd = [PYTHON, str(ROOT/entry), '--manifest', str(manifest), '--output', str(dest),
           '--expected-checkpoint-sha256', provenance['checkpoint_sha256']]
    if method != 'reloc3r':
        cmd += ['--method',method]
    frozen.append({'method':method, 'command':cmd, 'checkpoint_sha256':provenance['checkpoint_sha256'],
                   'runner_sha256':hashlib.sha256((ROOT/entry).read_bytes()).hexdigest()})
plan = {'status':'frozen_before_full_inference', 'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'manifest_sha256':bridge['external_manifest_sha256'], 'sequences':100,'unique_pairs_per_method':6300,
        'purpose':'existing held-out mesh; complete native pose-only comparison, not new anatomy or corrected-data training',
        'dense_scores_excluded':True, 'max_concurrent_gpu_jobs':2, 'tasks':frozen}
(ROOT/'external_full_native_plan.json').write_text(json.dumps(plan,indent=2))

def run(task):
    method=task['method'];start=time.time()
    with (ROOT/('external_full_native_'+method+'.log')).open('w') as log:
        completed=subprocess.run(task['command'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    receipt={'method':method,'exit_code':completed.returncode,'wall_seconds':time.time()-start}
    print(json.dumps(receipt),flush=True)
    return receipt

with ThreadPoolExecutor(max_workers=2) as executor:
    receipts=list(executor.map(run,frozen))
(ROOT/'external_full_native_execution.json').write_text(json.dumps(receipts,indent=2))
if any(x['exit_code'] for x in receipts):
    raise SystemExit('One or more full-native baseline runs failed; preserve failures for inspection.')
