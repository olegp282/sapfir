"""Rebuild benchmark prompts locally in the recorded request order."""
from pathlib import Path
from collections import defaultdict
import json, hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
def write(path,items):
    path.write_bytes(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in items).encode())
def build():
    queue=[]
    def add(ds,pair,case,mode,rep,gold,ids,prompt,phase,source):
        rid=hashlib.sha256(prompt.encode()).hexdigest()[:32]
        queue.append(dict(request_id=rid,dataset=ds,pair_id=pair,case_id=case,
                          mode=mode,representation=rep,gold=gold,evidence_ids=ids,
                          prompt=prompt,phase=phase,source=source))
    for ds in ('legal','icews','conditional'):
        data=read(HERE/('icews_cases.jsonl' if ds=='icews' else ds+'.jsonl'))
        pairs=defaultdict(list)
        for x in data:
            pairs[x['pair_id']].append(x)
        for i,(pid,items) in enumerate(pairs.items()):
            assert len(items)==2 and sorted(x['gold'] for x in items)==['no','yes']
            assert items[0]['rows']==items[1]['rows']
            for j,x in enumerate(items):
                for mode in ['full','projected']:
                    rows=[r for r in x['rows'] if mode=='full' or r['context'] in x['allowed']]
                    ids=[r['id'] for r in rows]
                    assert len(ids)==len(set(ids)) and len(ids)>0
                    assert (len(ids)==len(x['rows'])) == (mode=='full')
                    assert set(x['evidence_ids'])<=set(ids)
                    assert (len(x['evidence_ids'])>0)==(x['gold']=='yes')
                    task=('Отвечай только по приведённым записям для указанного в вопросе контекста. '
                          'Учитывай все условия вопроса. Верни только JSON с полями answer и evidence_ids. '
                          'При yes перечисли ID всех необходимых подтверждающих записей, при no верни пустой список. '
                          'Если ответ нельзя определить, верни insufficient и пустой список.')
                    if ds=='legal':
                        task+=' При yes нужны оба фрагмента требуемой редакции.'
                    if ds=='conditional':
                        task+=' Оценивай только запрошенное условие по приведённым отрывкам.'
                    prompt=task+'\n\n'+x['question']+'\n\nid\tcontext\ttext\n'+'\n'.join(
                        r['id']+'\t'+r['context']+'\t'+r['text'] for r in rows)
                    add(ds,pid,pid+'-'+str(j),mode,'source',x['gold'],x['evidence_ids'],prompt,0 if i==0 else 1,x['source'])
    assert len(set(q['request_id'] for q in queue))==len(queue)

    prompts={q['request_id']:q['prompt'] for q in queue}
    prompts.update({x['request_id']:x['prompt'] for x in read(HERE/'core.jsonl')})
    order=json.loads((HERE/'order.json').read_bytes())
    (HERE/'queue').mkdir(exist_ok=True)
    for name,ids in order.items():
        write(ROOT/(name+'.jsonl'),[dict(request_id=i,prompt=prompts[i]) for i in ids])
    records={q['request_id']:{k:v for k,v in q.items() if k!='prompt'} for q in queue}
    ids=order['transfer112/archived_inputs']+order['transfer112/inputs']
    write(ROOT/'transfer112/private_key.jsonl',[records[i] for i in ids])
    for folder in ('transfer112','retry3'):
        plan=json.loads((ROOT/folder/'plan.json').read_bytes())
        for name,expected in plan['sha256'].items():
            if hashlib.sha256((ROOT/folder/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Input mismatch in {folder}/{name}')
    print('OK: 16 pilot inputs, 112 transfer inputs, 3 retry IDs')

if __name__=='__main__':
    build()
