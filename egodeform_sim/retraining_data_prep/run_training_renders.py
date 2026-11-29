"""Resume-safe original-c1 rendering; retains all planned failures in status."""
import argparse,concurrent.futures,datetime,json,os,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 for x in ['raw','blender','renderer','validation-code','output']:
  p.add_argument('--'+x,type=Path,required=True)
 p.add_argument('--workers',type=int,default=4);p.add_argument('--max-jobs',type=int)
 p.add_argument('--stream-generation',action='store_true')
 a=p.parse_args();sys.path.insert(0,str(a.validation_code))
 from render_material_contract import validate_render_contract,sha256_file
 jobs=[] if a.stream_generation else json.loads((a.raw/'jobs.json').read_text())
 if not a.stream_generation:assert len(jobs)==433 and len(set(jobs))==433
 if a.max_jobs:jobs=jobs[:a.max_jobs]
 a.output.mkdir(parents=True,exist_ok=True);lock=a.output/'runner.lock'
 fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 state={'status':'running','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs_sha256':None if a.stream_generation else sha256_file(a.raw/'jobs.json'),'renderer_sha256':sha256_file(a.renderer),'expected_sequences':433 if a.stream_generation else len(jobs),'diagnostic_subset':bool(a.max_jobs),'sequences':{}}
 def save():
  q=a.output/'render_status.json.tmp';q.write_text(json.dumps(state,indent=2));q.replace(a.output/'render_status.json')
 def render(path):
  t=time.time();path=Path(path);job=json.loads(path.read_text());sid=job['scene_id']+'__'+job['version'];record={'status':'failed','job_path':str(path)}
  try:
   assert job['source_anatomy_id']=='C3VDv2_c1' and job['mesh_id'].startswith('c1_')
   assert job['frames']==1009 and job['original_generator_frames']==1024 and job['render_frame_ids']==list(range(0,1024,16))
   cmd=[str(a.blender),'--background','--threads','4','--python',str(a.renderer),'--','--job',str(path),'--device','GPU','--rgb-samples','4','--resume']
   log=a.output/(sid+'.log')
   with log.open('a') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
   receipt=validate_render_contract(path.parent,job,16)
   assert len(receipt['pair_indices'])==63
   record.update(status='complete',contract_sha256=receipt['contract_sha256'],pairs=63,images=64)
  except Exception as e:record['error']=str(e)
  record['elapsed_seconds']=time.time()-t;return sid,record
 try:
  save()
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
   if a.stream_generation:
    submitted=set();pending=set()
    while True:
     ready=[str(p) for p in sorted(a.raw.glob('*/*/job.json')) if (p.parent/'config.yaml').exists()]
     for path in ready:
      if path not in submitted and len(pending)<a.workers:
       submitted.add(path);pending.add(pool.submit(render,path))
     if pending:
      done,pending=concurrent.futures.wait(pending,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
      for f in done:
       sid,record=f.result();state['sequences'][sid]=record;save();print(json.dumps({'sequence':sid,**record}),flush=True)
     else:time.sleep(5)
     if (a.raw/'jobs.json').exists():
      final_jobs=json.loads((a.raw/'jobs.json').read_text());assert len(final_jobs)==433
      if len(submitted)==433 and not pending:
       assert set(final_jobs)==submitted;state['jobs_sha256']=sha256_file(a.raw/'jobs.json');break
   else:
    for sid,record in pool.map(render,jobs):
     state['sequences'][sid]=record;save();print(json.dumps({'sequence':sid,**record}),flush=True)
  state['status']='complete' if all(v['status']=='complete' for v in state['sequences'].values()) else 'failed'
  state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
 finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
