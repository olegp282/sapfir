import json
from pathlib import Path
import os,random,platform,time,gc,shutil,hashlib,traceback
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
def prepare_gpu(cfg,folder):
    import torch,transformers,huggingface_hub as hub
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4 in Kaggle Settings.')
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    mid=cfg['model']
    sha=cfg['revision'] or hub.model_info(mid).sha
    assert sha and len(sha)==40
    env=dict(python=platform.python_version(),gpu=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory,
             torch=str(torch.__version__),transformers=transformers.__version__,huggingface_hub=hub.__version__,model=mid,revision=sha)
    (folder/'environment.json').write_text(json.dumps(env,indent=2))
    print(env,flush=True)
    tok=AutoTokenizer.from_pretrained(mid,revision=sha,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(mid,revision=sha,torch_dtype=torch.float16,trust_remote_code=False,
             use_safetensors=True,attn_implementation='sdpa').to('cuda:0').eval()
    eos=model.generation_config.eos_token_id
    if eos is None:eos=tok.eos_token_id
    stop=set(eos if isinstance(eos,(list,tuple)) else [eos])
    @torch.inference_mode()
    def infer(batch):
        prompts=[tok.apply_chat_template([{'role':'user','content':x['prompt']}],tokenize=False,add_generation_prompt=True) for x in batch]
        ids=tok(prompts,padding=True,truncation=False,return_tensors='pt',add_special_tokens=False).to('cuda:0')
        width=ids['input_ids'].shape[1]
        if width+cfg['limit']>min(16384,model.config.max_position_embeddings):raise RuntimeError('Context overflow, no truncation allowed')
        lengths=ids['attention_mask'].sum(1).tolist()
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=model.generate(**ids,max_new_tokens=cfg['limit'],do_sample=False,num_beams=1,pad_token_id=tok.pad_token_id,eos_token_id=eos,use_cache=True,return_dict_in_generate=False)
        generated=result[:,width:].tolist()
        sec=time.perf_counter()-start
        out=[]
        for job,seq,n in zip(batch,generated,lengths):
            cut=next((i+1 for i,t in enumerate(seq) if t in stop),None)
            tokens=seq[:cut]
            out.append(dict(request_id=job['request_id'],model_id=mid,content=tok.decode(tokens,skip_special_tokens=True),
                    prompt_tokens=n,completion_tokens=len(tokens),batch_seconds=round(sec,5),batch_size=len(batch),
                    finish_reason='stop' if cut else 'length',origin='generated'))
        assert len(out)==len(batch)
        return out
    def safe(batch):
        try:return infer(batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch)==1:raise
        gc.collect()
        torch.cuda.empty_cache()
        half=len(batch)//2
        return safe(batch[:half])+safe(batch[half:])
    return safe
