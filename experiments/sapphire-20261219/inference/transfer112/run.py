"""Yandex paid inference. Never replay a claimed request. Launch explicitly only."""
import urllib.request as http,urllib.error,concurrent.futures as cf,json,os,time,sys,threading,hashlib,datetime
from pathlib import Path
base=Path(__file__).resolve().parent
schema={'type':'object','additionalProperties':False,'properties':{'answer':{'type':'string','enum':['yes','no','insufficient']},'evidence_ids':{'type':'array','items':{'type':'string'}}},'required':['answer','evidence_ids']}
class Direct(http.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
    if '--execute-paid' not in sys.argv:raise SystemExit('No inference. Use offline reproduce.py or opt in with --execute-paid.')
    key,folder=os.environ['YANDEX_API_KEY'],os.environ['YANDEX_FOLDER_ID']
    assert key and folder
    plan=json.loads((base/'plan.json').read_bytes())
    assert plan['models']=={'qwen':'qwen3.6-35b-a3b/latest'}
    for name,digest in plan['sha256'].items():assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest
    jobs=list(map(json.loads,(base/'inputs.jsonl').read_bytes().splitlines()))
    assert len(jobs)==len({x['request_id'] for x in jobs})==112 and all(set(x)=={'request_id','prompt'} for x in jobs)
    assert plan['max_tokens']==8192 and plan['temperature']==0 and plan['reasoning_effort']=='low'
    assert hashlib.sha256((base/'inputs.jsonl').read_bytes()).hexdigest()=='37c2c5c21e0c7d3c1907735cf19f4e9ffa68e718cdceda0a1d212bc459a6d56a'
    lock=threading.Lock()
    def clean(s):return str(s).replace(key,'[redacted]').replace(folder,'[project]')[:300]
    def log(*args):
        with lock:
            line=now()+' '+' '.join(map(str,args))
            with (base/'events.log').open('a',encoding='utf8') as f:print(line,file=f)
            print(line,flush=True)
    def batch(label):
        model=plan['models'][label]
        out=base/'runs'/label
        out.mkdir(parents=True,exist_ok=True)
        claims=base/'claims'/label
        claims.mkdir(parents=True,exist_ok=True)
        stop=threading.Event()
        def call(i):
            j=jobs[i]
            rid=j['request_id']
            dest=out/(rid+'.json')
            if stop.is_set() or dest.exists():return
            payload={'model':'gpt://'+folder+'/'+model,'messages':[{'role':'user','content':j['prompt']}],
             'temperature':0,'reasoning_effort':'low','max_tokens':8192,
             'response_format':{'type':'json_schema','json_schema':{'name':'fact_check','strict':True,'schema':schema}}}
            req=http.Request('https://ai.api.cloud.yandex.net/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Authorization':'Api-Key '+key,'x-folder-id':folder,'Content-Type':'application/json'})
            try:
                with (claims/rid).open('x') as c:c.write(now())
            except FileExistsError:return
            t=time.monotonic()
            row=dict(request_id=rid,index=i,start=now(),http=None,response=None)
            log(label,i,'SENT',rid)
            try:
                with http.build_opener(Direct()).open(req,timeout=380) as stream:
                    row['http']=stream.status
                    result=json.load(stream)
                choice=result['choices'][0]
                content=choice['message'].get('content')
                row.update(model=clean(result.get('model',model)),usage=result.get('usage',{}),finish_reason=choice.get('finish_reason'),content=content)
                if content:
                    try:row['response']=json.loads(content)
                    except ValueError:row['error']='non-JSON content'
            except urllib.error.HTTPError as e:
                row['http']=e.code
                try:row['error']=clean(json.loads(e.read())['error']['message'])
                except Exception:row['error']='HTTP error'
                if e.code in (400,401,402,403,404,429):stop.set()
            except Exception as e:
                row['error']=clean(e)
                if row.get('http') is None and isinstance(e,urllib.error.URLError):stop.set()
            row.update(seconds=round(time.monotonic()-t,3),end=now())
            temp=dest.with_suffix('.part')
            temp.write_bytes(json.dumps(row,ensure_ascii=False).encode())
            temp.replace(dest)
            log(label,i,'RECEIVED',row['http'],row.get('finish_reason'),row['seconds'],row.get('error',''))
        with cf.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(call,range(112)))
        log(label,'DONE',len(list(out.glob('*.json'))))
    with cf.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(batch,plan['models']))
if __name__=='__main__':main()
