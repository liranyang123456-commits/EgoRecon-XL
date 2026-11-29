"""Post-run independent protocol, export-metadata, QA and scoring-code binding.

Read-only audit; intentionally does not change the frozen inference wrapper.
"""
import argparse
import json
from pathlib import Path
from native_cycle_core import digest_json, sha256_file, write_json

def audit(manifest_path,protocol_path,qa_path,reports,code_dir):
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    protocol=json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    qa=json.loads(Path(qa_path).read_text(encoding='utf-8'))
    failures=[];body=dict(manifest);claim=body.pop('manifest_sha256');ph=sha256_file(protocol_path)
    def require(condition,message):
        if not condition:failures.append(message)
    require(digest_json(body)==claim,'Native manifest checksum differs')
    require(manifest['protocol'].get('prospective_protocol_sha256')==ph,'Native prospective protocol SHA differs')
    require(manifest['protocol'].get('prospective_protocol_id')==protocol['protocol_id'],'Native prospective protocol ID differs')
    proof=manifest['input_preflight']['independent_numerical_render_qa']
    require(proof['sha256']==sha256_file(qa_path),'Independent QA receipt SHA differs')
    for key,value in {'protocol_sha256':ph,'passed':True,'expected_sequences':40,'sequence_count':40,
                      'passed_sequences':40,'frames_verified':680,'pairs_verified':640,'export_pairs_verified':640}.items():
        require(qa.get(key)==value,'QA receipt differs: '+key)
    records={r['scene_id']+'__'+r['condition']:r for r in qa['all_sequences']}
    require(set(records)==set(manifest['sequences']),'QA sequence identities differ')
    checked_pairs=0;run_audits={}
    for sid,seq in manifest['sequences'].items():
        expected=seq['metadata']['dense_gt_temporal_contract']['export_metadata_sha256']
        r=records[sid];require(r['export_metadata_sha256']==expected,'QA/export metadata differs: '+sid)
        pairs={p['source_frame']:p for p in r['pairs']}
        for row in seq['pairs']:
            p=pairs[row['frame_ids'][0]];q=p['export_QA']
            require(q['npz_sha256']==row['file_sha256'],'QA/native NPZ bytes differ: '+sid)
            require(q.get('passed') is True and q.get('visibility_disagreement_pixels')==0,'Pair QA failed: '+sid)
            checked_pairs+=1
    for method,path in reports.items():
        result=json.loads(Path(path).read_text(encoding='utf-8'));p=result['provenance']
        model=next(m for m in protocol['models'] if m['id']==method)
        require(p['protocol_sha256']==ph and p['manifest_sha256']==claim,'Run protocol/manifest differs: '+method)
        require(p['checkpoint_sha256']==model['checkpoint_sha256'],'Frozen checkpoint differs: '+method)
        for sid,seq in manifest['sequences'].items():
            require(p['export_metadata_sha256'][sid]==seq['metadata']['dense_gt_temporal_contract']['export_metadata_sha256'],
                'Run export metadata changed after preflight: '+method+'/'+sid)
        for name,h in p['adapter_code_sha256'].items():
            require(sha256_file(Path(code_dir)/name)==h,'Retained evaluator code differs: '+name)
        run_audits[method]={'report_sha256':sha256_file(path),'checkpoint_sha256':p['checkpoint_sha256'],
            'scoring_code_sha256':p['adapter_code_sha256'],'export_metadata_hashes_checked':len(manifest['sequences'])}
    return {'status':'matched' if not failures and len(reports)==3 else 'mismatch_or_incomplete',
        'failures':failures,'native_manifest_file_sha256':sha256_file(manifest_path),
        'protocol_sha256':ph,'independent_QA_sha256':sha256_file(qa_path),
        'matched_sequence_count':len(records),'native_QA_pairs_checked':checked_pairs,'runs':run_audits,
        'timing':'Post-inference audit; frozen evaluator and result bytes unchanged.',
        'scope':'Confirms protocol, model, metadata, renderer/export QA and scoring-code identity; does not turn poor predictions into successful reconstruction.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['manifest','protocol','qa','output']:p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--code-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--run',action='append',required=True,metavar='METHOD=REPORT.json');a=p.parse_args();reports={}
    for value in a.run:
        method,sep,path=value.partition('=')
        if not sep or method not in ['original','control','repaired'] or method in reports:raise ValueError('Invalid run argument')
        reports[method]=path
    result=audit(a.manifest,a.protocol,a.qa,reports,a.code_dir);result['audit_script_sha256']=sha256_file(__file__)
    write_json(a.output,result);print(json.dumps({'status':result['status'],'failures':result['failures']}))
    if result['status']!='matched':raise SystemExit(2)

if __name__=='__main__':main()
