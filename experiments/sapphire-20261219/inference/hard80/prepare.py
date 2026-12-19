import csv,json,hashlib,sys,random,collections,re
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
src=root/'noise/randomized'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
def read(name):return list(map(json.loads,(src/name).read_bytes().splitlines()))
def emit(name,seq):
    (here/name).write_bytes(b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in seq))
if (here/'runs').exists():raise SystemExit('Inputs locked. Rebuild only in a fresh directory.')
mf=json.loads((src/'manifest.json').read_bytes())
for fn in ('private_key.jsonl','inputs.jsonl'):assert sha((src/fn).read_bytes())==mf['sha256'][fn]
folds={r['pair']:int(r['fold']) for r in csv.DictReader((root/'noise_audit/features.csv').read_text('utf-8-sig').splitlines()) if r['version']=='v3'}
assert len(folds)==100
keys=read('private_key.jsonl')
prompts={r['request_id']:r['prompt'] for r in read('inputs.jsonl')}
seed=19122026
rng=random.Random(seed)
sel=[]
for ext in (False,True):
    pool=sorted({k['pair_id'] for k in keys if k['external_witness']==ext and folds[k['pair_id']]!=0})
    sel.extend(rng.sample(pool,5))
take=[k for k in keys if k['pair_id'] in sel and k['mode'] in ('full','project')]
rng.shuffle(take)
assert len(take)==len({(k['pair_id'],k['mode'],k['gold']) for k in take})==40
jobs=[]
for k in take:
    p=prompts[k['request_id']]
    lines=p.splitlines()
    ctx=re.search(r'контексте (C\d+)',lines[1])[1]
    need=set(re.findall(r'[ABCDE]=[LR]',lines[1]))
    assert len(need)==3
    found=collections.defaultdict(list)
    for line in lines[3:]:
        fid,doc,c,obj,feat=line.split()
        if c==ctx and feat in need:found[obj].append(fid)
    witness=[sorted(fids) for fids in found.values() if len(fids)==3]
    assert witness==([sorted(k['evidence_ids'])] if k['gold']=='yes' else [])
    jobs.append(dict(request_id=k['request_id'],prompt=p))
assert len(set(x['prompt'] for x in jobs))==40
emit('inputs.jsonl',jobs)
emit('private_key.jsonl',[dict({f:k[f] for f in ('request_id','pair_id','item_id','mode','external_witness','gold','evidence_ids','n_edges')},fold=folds[k['pair_id']],dataset='hard-v3',case_id=k['item_id'],representation='split') for k in take])
plan=dict(seed=seed,excluded_fold=0,sample=sel,python=sys.version,models={'qwen':'qwen3.6-35b-a3b/latest','deepseek':'deepseek-v4.1-flash'},temperature=0,reasoning_effort='low',max_tokens=8192,per_model=40,max_attempts=80,workers_per_model=4,sha256={n:sha((here/n).read_bytes()) for n in ['inputs.jsonl','private_key.jsonl']},source=mf['sha256']['inputs.jsonl'])
(here/'plan.json').write_bytes(json.dumps(plan,indent=2).encode())
print(sel,collections.Counter((k['external_witness'],k['gold'],k['mode']) for k in take))
