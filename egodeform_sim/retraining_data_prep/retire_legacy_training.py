"""Retire only the identified superseded bad-label run after its next checkpoint."""
import hashlib,json,os,signal,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/data/egorecon/workspace/experiments/corrected_retraining_20261121')
RUN=Path('/data/egorecon/runs/xl_v3_b32')
PID=17203
expected=('train_egorecon_xl.py','/data/egorecon/runs/xl_v3_b32','expanded_v2_stride16_v2')
path=RUN/'checkpoint_step0111000.pt'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
started=time.time()
while time.time()-started<1800:
 proc=Path(f'/proc/{PID}/cmdline')
 if not proc.exists():raise SystemExit('Legacy training already exited; no signal sent')
 cmd=proc.read_bytes().replace(b'\x00',b' ').decode()
 if not all(s in cmd for s in expected):raise RuntimeError('PID identity changed; refusing signal')
 if path.is_file() and path.stat().st_size>2_000_000_000:
  size=path.stat().st_size;time.sleep(10)
  if size!=path.stat().st_size:continue
  import torch
  checkpoint=torch.load(path,map_location='cpu',weights_only=False)
  step=checkpoint.get('step');del checkpoint
  if step!=111000:raise RuntimeError(f'Unexpected saved microstep {step}')
  receipt={'status':'retiring_superseded_legacy_cache_training','pid':PID,'command':cmd,'checkpoint_path':str(path),'checkpoint_sha256':sha(path),'checkpoint_bytes':size,'saved_microstep':step,'reason':'User requested corrected training; this run still uses confirmed invalid temporal/3D labels. All saved checkpoints and logs preserved.','utc':datetime.now(timezone.utc).isoformat()}
  (ROOT/'legacy_training_retirement.json').write_text(json.dumps(receipt,indent=2))
  # This trainer has no checkpoint signal handler. Its latest complete checkpoint
  # was independently deserialized above; no files are deleted.
  os.kill(PID,signal.SIGTERM)
  time.sleep(3);receipt['process_exited']=not Path(f'/proc/{PID}').exists()
  (ROOT/'legacy_training_retirement.json').write_text(json.dumps(receipt,indent=2))
  print(json.dumps(receipt),flush=True);break
 time.sleep(10)
else:raise RuntimeError('Next checkpoint did not appear; no signal sent')
