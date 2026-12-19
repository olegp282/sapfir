"""One authorized batch only. No retries, no redirects, no credential logging."""
from pathlib import Path
import urllib.request as http
import urllib.error
import json, time, hashlib, concurrent.futures, datetime, os

if '--execute-paid' not in __import__('sys').argv:
    raise SystemExit('Paid inference disabled. Use offline reproduce.py or explicitly opt in with --execute-paid.')
base = Path(__file__).resolve().parent
jobs = [json.loads(s) for s in (base/'queue/0_check.jsonl').read_text('utf-8').splitlines()]
assert len(jobs)==len(set(j["request_id"] for j in jobs))==16
assert all(set(j)=={'request_id','prompt'} and hashlib.sha256(j['prompt'].encode()).hexdigest()[:32]==j['request_id'] for j in jobs)
model='qwen3.6-35b-a3b/latest'
endpoint='https://ai.api.cloud.yandex.net/v1/chat/completions'
folder=os.environ['YANDEX_FOLDER_ID']
key=os.environ['YANDEX_API_KEY']
assert folder and key
schema={'type':'object','additionalProperties':False,'properties':{
    'answer':{'type':'string','enum':['yes','no','insufficient']},
    'evidence_ids':{'type':'array','items':{'type':'string'}}},'required':['answer','evidence_ids']}
class Direct(http.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

out=base/'qwen36_16'
out.mkdir(exist_ok=True)
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def call(i):
    job=jobs[i]
    dest=out/(job['request_id']+'.json')
    payload={'model':'gpt://'+folder+'/'+model,'messages':[{'role':'user','content':job['prompt']}],
             'temperature':0,'reasoning_effort':'low','max_tokens':1536,
             'response_format':{'type':'json_schema','json_schema':{'name':'fact_check','strict':True,'schema':schema}}}
    req=http.Request(endpoint,data=json.dumps(payload,ensure_ascii=False).encode(),
        headers={'Authorization':'Api-Key '+key,'x-folder-id':folder,'Content-Type':'application/json'})
    opener=http.build_opener(Direct())
    t=time.monotonic()
    entry=dict(request_id=job['request_id'],start=now(),response=None,http=None)
    def clean(x):
        return str(x).replace(key,'[redacted]').replace(folder,'[project]')[:350]
    with dest.open('x', encoding='utf-8') as f:
        try:
            with opener.open(req,timeout=155) as r:
                entry['http']=r.status
                result=json.load(r)
            choice=result['choices'][0]
            content=choice['message'].get('content')
            entry.update(model=clean(result.get('model',model)),usage=result.get('usage',{}),
                         finish_reason=choice.get('finish_reason'),content=content)
            if content:
                try:
                    entry['response']=json.loads(content)
                except ValueError:
                    entry['error']='non-JSON content'
        except urllib.error.HTTPError as e:
            entry['http']=e.code
            try:
                err=json.loads(e.read())
                entry['error']=clean(err.get('error',err).get('message','Request rejected'))
            except Exception:
                entry['error']='HTTP error'
        except Exception as e:
            entry['error']=clean(e)
        entry.update(seconds=round(time.monotonic()-t,3),end=now())
        json.dump(entry,f,ensure_ascii=False)
    print(i+1,entry['http'],entry.get('finish_reason'),entry['seconds'],entry.get('error',''),flush=True)
    return entry['http']==200

remaining=[i for i,j in enumerate(jobs) if not (out/(j['request_id']+'.json')).exists()]
if remaining and call(remaining[0]):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for idx in range(1,len(remaining),4):
            results=list(pool.map(call,remaining[idx:idx+4]))
            if not all(results):
                break
