"""Record spatial summaries without altering native CFG or PAG generation."""
import argparse
import hashlib
import json
import os
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from flux_dpg100_individual import pipeline_for, settings_for, class_for
from flux_repr_observer import FluxObserver, LAYERS, query_grid
from flux_repr_pilot import load_handle, token_metadata, write_json
from gallery import OUTPUT, sha

SPECIAL = ('d4', 's1')
FIELDS = ('phrase0','phrase1','self','other_image','text')
GIB = 1024**3

def pooled(x, side=16):
    return F.avg_pool2d(x.transpose(1,2).reshape(1,-1,64,64).float(), 64//side)[0]

def rmsmap(x):
    return x.float().square().mean(0).sqrt()

def array(x):
    a=x.detach().cpu().numpy().astype(np.float16)
    if not np.isfinite(a).all():
        raise ValueError('Non-finite map')
    return a

def vector_map(x):
    return x.float().square().mean(-1).sqrt().reshape(64,64)

def cosine(x,y):
    a,b=x.double().flatten(),y.double().flatten()
    den=a.norm()*b.norm()
    return float((a.dot(b)/den).clamp(-1,1)) if den else None

class Observe(FluxObserver):
    def __init__(self, pipe, tokens, dest, cfg_states, grid):
        super().__init__(pipe,tokens,snapshots=range(1,31))
        self.dest,self.cfg_states,self.head_grid=dest,cfg_states,grid
        self.prev_feat={};self.pred={};self.estimates=[];self.records=[]
        self.indices={};self.input_grid=None;self.image_ids=None
        self.reset_bank()

    def reset_bank(self):
        b=len(self.expected_branches)
        self.bank={'block':np.zeros((b,25,3,16,16),np.float16),
                   'attn':np.zeros((b,25,len(FIELDS),16,16),np.float16),
                   'heads':np.zeros((b,2,24,len(FIELDS),self.head_grid,self.head_grid),np.float16)}
        if b==3:
            self.bank['branch_l2']=np.zeros((25,16,16),np.float16)
            self.bank['isolated']=np.zeros((2,16,16),np.float16)
        self.clean={};self.seen_blocks=set();self.seen_attn=set();self.isolated=set()

    def before_block(self,mod,args,kw):
        hidden=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        self.input_grid=pooled(hidden[:,-self.image_len:])

    def _capture_block(self,layer,output):
        h=output if isinstance(output,torch.Tensor) else output[-1]
        h=pooled(h[:,-self.image_len:])
        b=self.expected_branches.index(self.branch);l=LAYERS.index(layer)
        key=(b,l)
        if key in self.seen_blocks: raise RuntimeError('Duplicate block')
        self.seen_blocks.add(key)
        bank=self.bank['block'][b,l]
        bank[0]=array(rmsmap(h))
        bank[1]=array(rmsmap(h-self.input_grid))
        if self.step>1: bank[2]=array(rmsmap(h-self.prev_feat[key].to(h.device)))
        self.prev_feat[key]=h.cpu()
        self.input_grid=None
        if 'branch_l2' in self.bank:
            if self.branch=='cond':self.clean[l]=self.prev_feat[key]
            if self.branch=='pag':self.bank['branch_l2'][l]=array(rmsmap(h-self.clean[l].to(h.device)))

    def _dispatch_wrapper(self, original):
        def dispatch(q,k,v,*args,**kw):
            out=original(q,k,v,*args,**kw)
            layer=self.layer
            if layer is None:return out
            special=layer in SPECIAL
            if special and self.branch=='pag':
                if kw.get('attn_mask') is None:raise RuntimeError('Missing PAG mask')
                # Same Q/K/V and kernel; remove only the image-image mask (native text-to-image has no other mask).
                clean=original(q,k,v,*args,**{**kw,'attn_mask':None})
                diff=(out[:,-self.image_len:].float()-clean[:,-self.image_len:].float()).flatten(2)
                self.bank['isolated'][SPECIAL.index(layer)]=array(rmsmap(pooled(diff)))
                self.isolated.add(layer)
                del clean,diff
            self.capture_probs(q,k,kw.get('attn_mask'),special)
            return out
        return dispatch

    def capture_probs(self,q,k,mask,special):
        b=self.expected_branches.index(self.branch);l=LAYERS.index(self.layer)
        if (b,l) in self.seen_attn:raise RuntimeError('Duplicate attention')
        self.seen_attn.add((b,l))
        g=self.head_grid if special else 16
        if g not in self.indices:self.indices[g]=query_grid(64,64,g)[0].to(q.device)
        pos=self.indices[g]+self.text_len
        keys=k.transpose(1,2).float()
        positive=self.branch!='uncond'
        chunks=[]
        for start in range(0,len(pos),32):
            idx=pos[start:start+32]
            probs=(q.index_select(1,idx).transpose(1,2).float() @ keys.transpose(-2,-1))*(q.shape[-1]**-.5)
            if mask is not None:
                m=mask if mask.shape[-2]==1 else mask.index_select(-2,idx)
                if m.dtype==torch.bool:probs.masked_fill_(~m,-torch.inf)
                else:probs+=m
            a=probs.softmax(-1)[0]
            self_mass=a.gather(-1,idx[None,:,None].expand(a.shape[0],-1,1)).squeeze(-1)
            text_mass=a[...,:self.text_len].sum(-1)
            other=(a[...,self.text_len:].sum(-1)-self_mass).clamp_min(0)
            if special and self.branch=='pag':
                if float(other.max())>1e-6 or not bool((text_mass>0).any()):raise RuntimeError('PAG mask invariant')
            phrases=[a[...,indices].sum(-1) if positive else torch.zeros_like(text_mass) for indices in self.tokens['word_indices']]
            chunks.append(torch.stack([*phrases,self_mass,other,text_mass],dim=1))
        values=torch.cat(chunks,-1).reshape(24,len(FIELDS),g,g)
        if special:self.bank['heads'][b,SPECIAL.index(self.layer)]=array(values)
        means=values.mean(0)
        if g!=16:means=F.avg_pool2d(means,g//16)
        self.bank['attn'][b,l]=array(means)

    def branch_output(self,mod,args,kw,out):
        self.pred[self.branch]=out[0][:,:self.image_len].detach()
        if self.image_ids is None:self.image_ids=kw['img_ids'].detach().clone()

    def __enter__(self):
        super().__enter__()
        tr=self.pipe.transformer
        for block in [*tr.transformer_blocks,*tr.single_transformer_blocks]:
            self.hooks.append(block.register_forward_pre_hook(self.before_block,with_kwargs=True))
        self.hooks.append(tr.register_forward_hook(self.branch_output,with_kwargs=True))
        old=self.pipe.scheduler.step
        def step(v,t,z,*args,**kw):
            i=self.step
            sigma=float(self.pipe.scheduler.sigmas[i-1])
            self.estimates.append((z.float()-sigma*v.float()).to(z.dtype).cpu())
            result=old(v,t,z,*args,**kw)
            after=result[0];delta=after.float()-z.float()
            if self.seen_blocks!=self.seen_attn or len(self.seen_blocks)!=25*len(self.expected_branches):raise RuntimeError('Incomplete block data')
            maps=[vector_map(z),vector_map(delta),vector_map(v)]
            info={'step':i,'sigma':sigma,'update_rms':float(delta.square().mean().sqrt())}
            if 'pag' in self.pred:
                if self.isolated!=set(SPECIAL):raise RuntimeError('Missing isolated attention')
                orig,neg,weak=[self.pred[b].float() for b in ('cond','uncond','pag')]
                corr=1.5*(orig-weak); scale=(4.5-7)*(orig-neg)
                ref=torch.from_numpy(self.cfg_states[i-1]).to(z.device)
                ref_next=torch.from_numpy(self.cfg_states[i]).to(z.device)
                if i==1 and not torch.equal(ref,z):raise RuntimeError('Initial noise differs')
                ref_delta=ref_next.float()-ref.float()
                maps.extend([vector_map(corr),vector_map(scale),vector_map(after.float()-ref_next.float()),vector_map(delta-ref_delta)])
                info.update(cosine_with_cfg=cosine(delta,ref_delta),pag_term_rms=float(corr.square().mean().sqrt()),scale_term_rms=float(scale.square().mean().sqrt()))
            self.bank['latent']=array(torch.stack(maps))
            np.savez_compressed(self.dest/f'step{i:02}.npz',**self.bank)
            self.records.append(info)
            self.pred.clear();self.reset_bank()
            return result
        self._patch(self.pipe.scheduler,'step',step)
        return self

    @torch.no_grad()
    def previews(self):
        pipe=self.pipe; vae=pipe.vae
        for i,packed in enumerate(self.estimates,1):
            x=pipe._unpack_latents_with_ids(packed.to(self.image_ids.device),self.image_ids,64,64)
            mean=vae.bn.running_mean.view(1,-1,1,1).to(x)
            std=(vae.bn.running_var.view(1,-1,1,1)+vae.config.batch_norm_eps).sqrt().to(x)
            x=pipe._unpatchify_latents(x*std+mean)
            im=pipe.image_processor.postprocess(vae.decode(x,return_dict=False)[0],output_type='pil')[0]
            im.resize((320,320),Image.Resampling.LANCZOS).save(self.dest/f'preview{i:02}.jpg',quality=84)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('pid');parser.add_argument('method',choices=('cfg','pag'))
    args=parser.parse_args(); m=args.method
    p=next(x for x in json.loads((OUTPUT/'manifest.json').read_text()) if x['id']==args.pid)
    s=p['sources'][m]; source=Path(s['path'])
    if sha(source)!=s['sha256'] or s['settings']!=settings_for(m,'current') or s['pipeline']!=pipeline_for(m):raise RuntimeError('Source/config changed')
    dest=OUTPUT/p['id']/m
    if (dest/'complete.json').is_file():raise SystemExit('Existing committed run; choose resume mode in job wrapper')
    tmp=dest.with_name(m+'.working');tmp.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
    handle=load_handle({'model_path':s['model_path'],'methods':{m:{**s,'class':class_for(m)}}},m)
    ref_file=dest.parent/'cfg/latent-states.npy'
    ref=np.load(ref_file,mmap_mode='r') if m=='pag' else None
    grid=int(os.getenv('TRACE_HEAD_GRID','32'))
    if grid not in (16,32):raise ValueError(grid)
    observer=Observe(handle.pipe,token_metadata(handle.pipe,p),tmp,ref,grid)
    with torch.inference_mode(),observer:
        actual=handle.generate(p['text'],seed=0,n=1)[0].convert('RGB')
    with Image.open(source) as im: equal=actual.tobytes()==im.convert('RGB').tobytes() and im.size==actual.size
    if not equal:raise RuntimeError('Observed image differs from archived native PNG')
    if len(observer.records)!=30 or len(observer.latents)!=31:raise RuntimeError('Incomplete trajectory')
    shutil.copyfile(source,tmp/'original.png')
    observer.previews()
    np.save(tmp/'latent-states.npy',torch.stack(observer.latents).numpy(),allow_pickle=False)
    peak=torch.cuda.max_memory_reserved()
    meta=dict(method=m,id=p['id'],seed=0,pixel_equal=equal,source_sha256=s['sha256'],branches=observer.expected_branches,
              layers=LAYERS,fields=FIELDS,head_grid=grid,steps=observer.records,seconds=time.monotonic()-t0,
              peak_reserved_bytes=peak,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cpu_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(tmp/'complete.json',meta)
    handle.close()
    tmp.rename(dest)
    print('COMMITTED',p['id'],m,'peak GiB',peak/GIB,'seconds',meta['seconds'],flush=True)
if __name__=='__main__':main()
