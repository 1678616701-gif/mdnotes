"""Llama 2 13B FP16, 4-way TP. Layerwise replay. Only AllReduce windows timed."""
import os,sys,json,contextlib
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

phase,config=sys.argv[1:]
assert phase in ('Prefill','Decode')
pre=phase=='Prefill'
rank=int(os.environ['LOCAL_RANK'])
root=Path.home()/'a100-pd4-llama2-13b/ringtree-1215-01/model'
out=Path(os.environ['OUTPUT'])
cache=out/'kv'
cfg=json.loads((root/'config.json').read_text())
assert (cfg['num_hidden_layers'],cfg['hidden_size'],cfg['num_key_value_heads'],cfg['intermediate_size'])==(40,5120,40,13824)
torch.set_grad_enabled(False)
torch.set_num_threads(1)
torch.cuda.set_device(rank)
dev=torch.device('cuda',rank)
# Bound PyTorch allocations per process. NCCL and CUDA context are separate.
torch.cuda.set_per_process_memory_fraction(1536*2**20/torch.cuda.get_device_properties(rank).total_memory,rank)
dist.init_process_group('nccl',device_id=dev,timeout=timedelta(seconds=120))
assert dist.get_world_size()==4 and torch.cuda.nccl.version()==(2,30,7)
def info(*args):
    if rank==0: print(*args,flush=True)
info(phase,config,'torch',torch.__version__,'nccl',torch.cuda.nccl.version())
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
assert sum(k.endswith('.weight') for k in index)==363
stack=contextlib.ExitStack()
files={name:stack.enter_context(safe_open(str(root/name),framework='pt',device='cpu')) for name in set(index.values())}
def shard(name):
    # q,k,v,gate,up split output features. o,down split input features.
    key=name+'.weight'
    z=files[index[key]].get_slice(key)
    if name.endswith(('o_proj','down_proj')):
        n=z.get_shape()[1]//4
        a=z[:,rank*n:(rank+1)*n]
    elif name.endswith('_proj'):
        n=z.get_shape()[0]//4
        a=z[rank*n:(rank+1)*n,:]
    else:
        a=z[:]
    return a.contiguous().to(dev,torch.float16)

tok=Tokenizer.from_file(str(root/'tokenizer.json'))
ids=tok.encode('The history of science is a story of discovery and collaboration. '*600,add_special_tokens=False).ids
prompt=torch.tensor([[cfg['bos_token_id']]+ids[:4095]])
assert prompt.shape==(1,4096)
inputs=prompt if pre else prompt[:,-1:]
# Index embedding on CPU to avoid keeping a 32000 x 5120 table on the GPU.
key='model.embed_tokens.weight'
x=F.embedding(inputs,files[index[key]].get_tensor(key)).to(dev,torch.float16)
t=inputs.shape[1]
freq=torch.outer(torch.arange(4096-t,4096,device=dev),10000.**(-torch.arange(0,128,2,device=dev).float()/128)).repeat(1,2)
co,si=freq.cos().half(),freq.sin().half()
def norm(x,w):
    h=x.float()
    return (h*torch.rsqrt(h.square().mean(-1,keepdim=True)+cfg['rms_norm_eps'])).half()*w
def split(y):
    return y.view(1,t,10,128).transpose(1,2)
def rotate(y):
    l,r=y.chunk(2,-1)
    return y*co+torch.cat((-r,l),-1)*si

# Reuse CUDA events after synchronizing each layer.
events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(8)]
def reduce(y,idx):
    assert y.shape==(1,t,5120) and y.dtype==torch.float16 and y.is_contiguous()
    a,b=events[idx]
    a.record()
    dist.all_reduce(y,op=dist.ReduceOp.SUM)
    b.record()
    return y
def block(x,w,prefix,rep):
    n,q,k,v,o,n2,g,u,down=w
    h=norm(x,n)
    Q=rotate(split(F.linear(h,q)))
    K=rotate(split(F.linear(h,k)))
    V=split(F.linear(h,v))
    if not pre:
        K=torch.cat((prefix[0],K),dim=2)
        V=torch.cat((prefix[1],V),dim=2)
    z=F.scaled_dot_product_attention(Q,K,V,is_causal=pre)
    x=x+reduce(F.linear(z.transpose(1,2).reshape(1,t,1280),o),2*rep)
    h=norm(x,n2)
    x=x+reduce(F.linear(F.silu(F.linear(h,g))*F.linear(h,u),down),2*rep+1)
    return x,K,V

names=['input_layernorm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
us=[[] for _ in range(3)]
for layer in range(40):
    w=[shard(f'model.layers.{layer}.'+n) for n in names]
    f=cache/f'{rank}-{layer}.pt'
    prefix=None if pre else torch.load(f,map_location='cpu',weights_only=True).to(dev)
    if not pre: assert prefix.shape==(2,1,10,4095,128)
    # Same hidden input for warmup and all three measurements, propagate once.
    for rep in range(4):
        nxt,K,V=block(x,w,prefix,rep)
        if rep<3: del nxt,K,V
    torch.cuda.synchronize()
    for rep in range(3):
        for a,b in events[2+2*rep:4+2*rep]:
            us[rep].append(a.elapsed_time(b)*1000)
    if pre and config=='Auto':
        # Causal masking ensures positions 0..4094 do not see token 4095.
        torch.save(torch.stack([K[:,:,:4095].cpu(),V[:,:,:4095].cpu()]),f)
    x=nxt
    del w,K,V,nxt,prefix
    if layer%10==9: info('layers',layer+1,'peak MiB',torch.cuda.max_memory_allocated()/2**20)
assert all(len(row)==80 for row in us)
h=norm(x[:,-1:],shard('model.norm'))
# Chunk vocabulary projection, outside all timed intervals.
key='lm_head.weight'
z=files[index[key]].get_slice(key)
logits=torch.cat([F.linear(h,z[i:i+4000,:].to(dev,torch.float16)) for i in range(0,32000,4000)],-1).float()
assert torch.isfinite(logits).all()
token=logits.argmax().item()
record=dict(phase=phase,config=config,rank=rank,us=us,bytes=t*10240,token=token,
            peak_mib=torch.cuda.max_memory_allocated()/2**20,top5=logits.flatten().topk(5).indices.tolist())
(out/f'{phase}-{config}-rank{rank}.json').write_text(json.dumps(record))
if pre and config=='Auto' and rank==0: torch.save(logits.cpu(),out/'ref.pt')
if not(pre and config=='Auto'):
    ref=torch.load(out/'ref.pt',weights_only=True)
    info('max abs logit delta',float((ref-logits.cpu()).abs().max()))
info('done',phase,config,'token',token)
stack.close()
dist.destroy_process_group()

