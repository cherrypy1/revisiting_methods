"""Measure the two velocity terms on the unmodified, free-running PAG trajectory."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from capture import GIB, vector_map
from flux_dpg100_individual import class_for, pipeline_for, settings_for
from flux_repr_observer import FluxObserver
from flux_repr_pilot import load_handle, write_json
from gallery import OUTPUT, sha


def decompose(cfg, pag):
    # One projection in the full latent space, over every position and channel.
    cfg = cfg.double()
    pag = pag.double()
    cc = cfg.square().mean(-1)
    pp = pag.square().mean(-1)
    cp = (cfg*pag).mean(-1)
    cc_mean, pp_mean, cp_mean = (float(m.mean()) for m in (cc, pp, cp))
    cfg_rms, pag_rms = math.sqrt(cc_mean), math.sqrt(pp_mean)
    alpha = cp_mean/cc_mean if cc_mean else 0.
    orth = pag - alpha*cfg
    oo = orth.square().mean(-1)
    orth_rms = float(oo.mean().sqrt())
    if abs(float((orth*cfg).mean())) > 1e-10*max(cfg_rms*pag_rms,1e-12):
        raise ValueError('Global perpendicular component is not orthogonal')
    if not math.isclose(pp_mean, alpha**2*cc_mean+orth_rms**2, rel_tol=1e-10, abs_tol=1e-16):
        raise ValueError('Projection norm identity failed')
    cosine = max(-1.,min(1., cp_mean/(cfg_rms*pag_rms))) if cfg_rms and pag_rms else None
    data = torch.stack([cc, pp, cp, oo]).reshape(4,64,64).float().cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite geometry')
    return data, dict(cfg=cfg_rms, pag=pag_rms, perpendicular=orth_rms, cosine=cosine,
                      parallel=alpha*cfg_rms, alpha=alpha)


def run_case(handle, case, folder):
    pid=case['id']
    source=OUTPUT/pid/'pag'
    metadata=json.loads((source/'complete.json').read_text())
    state_path=source/'latent-states.npy'
    state_digest=sha(state_path)
    image_digest=case['sources']['pag']['sha256']
    if (metadata['method']!='pag' or metadata['id']!=pid or metadata['seed']!=0 or not metadata['pixel_equal']
            or metadata['source_sha256']!=image_digest or sha(source/'original.png')!=image_digest):
        raise ValueError('Archived PAG run identity mismatch')
    dest=folder/(pid+'.npz'); meta_path=folder/(pid+'.json')
    if meta_path.exists() and dest.exists():
        saved=json.loads(meta_path.read_text())
        if saved['state_sha256']==state_digest and saved['maps_sha256']==sha(dest) and saved['png_sha256']==image_digest:
            return

    states=torch.from_numpy(np.load(state_path))
    pipe=handle.pipe
    observer=FluxObserver(pipe,{},snapshots=())
    preds={}; maps=[]; stats=[]
    torch.cuda.reset_peak_memory_stats()

    def output(module,args,value):
        if observer.branch not in ('cond','uncond','pag') or observer.branch in preds:
            raise RuntimeError('Unexpected branch order')
        preds[observer.branch]=value[0][:,:observer.image_len].detach()

    with torch.inference_mode(), observer:
        observer.hooks.append(pipe.transformer.register_forward_hook(output))
        native_step=pipe.scheduler.step

        def step(velocity,timestep,sample,*args,**kwargs):
            i=observer.step
            c,u,w=[preds.pop(key) for key in ('cond','uncond','pag')]
            if not torch.equal(velocity,u+4.5*(c-u)+1.5*(c-w)):
                raise RuntimeError('Native PAG prediction mismatch')
            if not torch.equal(sample.cpu(),states[i-1]) or float(pipe.scheduler.sigmas[i-1])!=metadata['steps'][i-1]['sigma']:
                raise RuntimeError(f'PAG input or schedule differs at step {i}')
            diff=c.float()-u.float()
            pag=1.5*(c.float()-w.float())
            cfg=4.5*diff
            with np.load(source/f'step{i:02}.npz') as prev:
                latent=prev['latent']
                for index,value in [(3,pag),(4,-2.5*diff)]:
                    if not np.array_equal(latent[index],vector_map(value).cpu().numpy().astype('f2')):
                        raise ValueError('Archived component amplitude does not match')
            data,row=decompose(cfg,pag)
            result=native_step(velocity,timestep,sample,*args,**kwargs)
            if not torch.equal(result[0].cpu(),states[i]):
                raise RuntimeError(f'PAG update differs at step {i}')
            maps.append(data); stats.append(dict(step=i,**row))
            return result

        observer._patch(pipe.scheduler,'step',step)
        image=handle.generate(case['text'],seed=0,n=1)[0].convert('RGB')

    from PIL import Image
    with Image.open(source/'original.png') as ref:
        if image.size!=ref.size or image.tobytes()!=ref.convert('RGB').tobytes():
            raise ValueError('Final PAG pixels differ')
    if len(stats)!=30 or not torch.equal(torch.stack(observer.latents),states):
        raise ValueError('Incomplete natural trajectory')
    peak=torch.cuda.max_memory_reserved()
    if peak>28*GIB: raise RuntimeError('VRAM exceeded 28 GiB')
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,moments=np.stack(maps))
    os.replace(tmp,dest)
    write_json(meta_path,dict(id=pid,seed=0,trajectory='pag',projection='global',
                              cfg_scale=4.5,pag_scale=1.5,field_order=['cc','pp','cp','oo'],
                              state_sha256=state_digest,png_sha256=image_digest,maps_sha256=sha(dest),
                              peak_reserved_bytes=peak,steps=stats))
    print('Verified',pid,flush=True)


def main():
    cases=json.loads((OUTPUT/'manifest.json').read_text())
    entries=[case['sources']['pag'] for case in cases]
    first=entries[0]
    if (len(cases)!=5 or any(e['settings']!=settings_for('pag','current') or
            e['settings']['guidance_scale']!=4.5 or e['settings']['pag_scale']!=1.5 or
            e['pipeline']!=pipeline_for('pag') or e['model_path']!=first['model_path'] for e in entries)):
        raise ValueError('PAG model or generation settings changed')
    folder=OUTPUT/'pag_geometry';folder.mkdir(exist_ok=True)
    model={'model_path':first['model_path'],'methods':{'pag':{**first,'class':class_for('pag')}}}
    handle=load_handle(model,'pag')
    try:
        for case in cases: run_case(handle,case,folder)
    finally:
        handle.close()


if __name__=='__main__':
    main()
