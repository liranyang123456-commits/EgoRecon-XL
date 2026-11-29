"""Hardlink only identical, completed, hash-bound inputs created by this run.

No data bytes or paths change. Each duplicate is independently rehashed before
an atomic replacement by a hardlink to an identical canonical input. Render and
QA readers can keep existing descriptors open safely. No original data touched.
"""
import argparse,collections,hashlib,json,os,time
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args()
 root=a.run_root.resolve();raw=(root/'training_raw').resolve()
 assert root.name=='corrected_retraining_20261121' and raw.parent==root
 jobs=json.loads((raw/'jobs.json').read_text());assert len(jobs)==433 and len(set(jobs))==433
 groups=collections.defaultdict(list)
 for s in jobs:
  jobpath=Path(s).resolve();assert raw in jobpath.parents
  job=json.loads(jobpath.read_text());assert job['source_anatomy_id']=='C3VDv2_c1'
  for name,h in {**job['input_sha256'],**job['training_extra_sha256']}.items():
   path=(jobpath.parent/name).resolve();assert path.parent==jobpath.parent and path.suffix=='.npy'
   assert not path.is_symlink();groups[h].append(path)
 receipt={'status':'running','policy':'same bytes, same paths, immutable new-run inputs; independent SHA256 before hardlink','groups':[],'bytes_saved':0}
 dest=root/'input_deduplication.json'
 def save():
  temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(receipt,indent=2));temp.replace(dest)
 save()
 for digest,paths in groups.items():
  paths=sorted(paths)
  if len(paths)<2:continue
  canonical=paths[0];assert sha(canonical)==digest
  row={'sha256':digest,'canonical':str(canonical),'bytes':canonical.stat().st_size,'linked_paths':[]}
  for path in paths[1:]:
   assert path.stat().st_size==canonical.stat().st_size and sha(path)==digest
   if path.stat().st_ino!=canonical.stat().st_ino:
    temporary=path.with_name(path.name+'.dedup_link.tmp');assert not temporary.exists()
    os.link(canonical,temporary);os.replace(temporary,path)
    assert path.stat().st_ino==canonical.stat().st_ino
    receipt['bytes_saved']+=path.stat().st_size
   row['linked_paths'].append(str(path))
  receipt['groups'].append(row);save()
  print(json.dumps({'groups':len(receipt['groups']),'bytes_saved':receipt['bytes_saved']}),flush=True)
 receipt['status']='complete';save()

if __name__=='__main__':main()
