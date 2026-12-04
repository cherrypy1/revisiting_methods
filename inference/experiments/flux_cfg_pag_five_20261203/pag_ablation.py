"""Intervene on the global parallel/orthogonal PAG velocity component at every native step."""
import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from capture import GIB
from flux_dpg100_individual import class_for, pipeline_for, settings_for
from flux_repr_observer import FluxObserver
from flux_repr_pilot import load_handle, write_json
from gallery import OUTPUT, sha

GROUPS = {'native': ('cfg_only','full','parallel','orthogonal'),
          'matched': ('parallel_matched','orthogonal_matched')}
IDS = ('16','COCOval2014000000010363')


def rms(x):
    return float(x.double().square().mean().sqrt())


def intervention(mode, c, u, weak, target):
    base = u + 4.5*(c-u)
    native = base + 1.5*(c-weak)
    C = 4.5*(c.double()-u.double())
    P = 1.5*(c.double()-weak.double())
    cc = C.square().mean()
    alpha = float((P*C).mean()/cc) if cc else 0.
    parallel = alpha*C
    perpendicular = P-parallel
    if not torch.allclose(P, parallel+perpendicular, atol=1e-12,rtol=1e-12):
        raise ValueError('Reconstruction failed')
    if abs(float((C*perpendicular).mean())) > 1e-9*max(1e-12,rms(C)*rms(P)):
        raise ValueError('Invalid orthogonal projection')
    factor = 1.
    if mode=='cfg_only':
        added=torch.zeros_like(P)
        result=base
    elif mode=='full':
        added=P
        result=native
    else:
        added=parallel if mode.startswith('parallel') else perpendicular
        if mode.endswith('_matched'):
            mag=rms(added)
            if mag==0 and target:raise ValueError('Cannot normalize a zero component')
            factor=target/mag if mag else 0.
            added=added*factor
            if not math.isclose(rms(added), target, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError('Amplitude mismatch')
        result=base+added.to(base.dtype)
    actual=rms(result.double()-base.double())
    if not torch.isfinite(result).all() or abs(actual-rms(added))>max(.001,.01*rms(added)):
        raise ValueError('Nonfinite output or excessive rounding of intervention')
    return native, result, dict(alpha=alpha, cfg_rms=rms(C), pag_rms=rms(P),
                                parallel_rms=rms(parallel), orthogonal_rms=rms(perpendicular),
                                multiplier=factor, applied_rms=rms(added), realized_rms=actual,
                                full_reference_rms=target)


@torch.inference_mode()
def run(handle, case, mode, root, settings):
    pid=case['id']
    old=OUTPUT/pid
    baseline='cfg45' if mode=='cfg_only' else 'pag'
    reference=np.load(old/baseline/'latent-states.npy',mmap_mode='r')
    pag_meta=json.loads((old/'pag/complete.json').read_text())
    geom=json.loads((OUTPUT/'pag_geometry'/(pid+'.json')).read_text())
    exp=dict(id=pid, seed=0, mode=mode, settings=settings,
             model=case['sources']['pag']['model_path'],pipeline=case['sources']['pag']['pipeline'],
             pag_trajectory_sha256=geom['state_sha256'])
    if geom['state_sha256']!=sha(old/'pag/latent-states.npy') or geom['png_sha256']!=case['sources']['pag']['sha256']:
        raise ValueError('PAG reference mismatch')
    schedule=[step['pag'] for step in geom['steps']]
    if len(schedule)!=30 or not all(math.isclose(x,r['pag_term_rms'],rel_tol=1e-6) for x,r in zip(schedule,pag_meta['steps'])):
        raise ValueError('PAG reference amplitude schedule mismatch')
    dest=root/pid/mode
    if dest.exists():
        rec=json.loads((dest/'run.json').read_text())
        names={'original.png',*(f'preview{i:02}.jpg' for i in range(1,31))}
        if (rec['experiment']!=exp or [s['full_reference_rms'] for s in rec['steps']]!=schedule
                or set(rec['files'])!=names or any(sha(dest/name)!=h for name,h in rec['files'].items())):
            raise ValueError(f'Existing output differs from request: {dest}')
        return
    pipe=handle.pipe
    obs=FluxObserver(pipe,{},snapshots=())
    preds={};rows=[];estimates=[];image_ids=None
    torch.cuda.reset_peak_memory_stats()

    def branch(module,args,kwargs,out):
        nonlocal image_ids
        if obs.branch in preds or obs.branch not in ('cond','uncond','pag'):
            raise RuntimeError(f'Unexpected branch {obs.branch}')
        preds[obs.branch]=out[0][:,:obs.image_len].detach()
        if image_ids is None:image_ids=kwargs['img_ids'].detach().clone()

    with obs:
        obs.hooks.append(pipe.transformer.register_forward_hook(branch,with_kwargs=True))
        scheduler_step=pipe.scheduler.step

        def step(velocity,timestep,sample,*args,**kwargs):
            i=obs.step
            c,u,weak=[preds.pop(key) for key in ('cond','uncond','pag')]
            native,modified,row=intervention(mode,c,u,weak,geom['steps'][i-1]['pag'])
            if not torch.equal(native,velocity):raise ValueError('Native PAG formula differs')
            if i==1 and not np.array_equal(sample.cpu().numpy(),reference[0]):
                raise ValueError('Starting noise differs')
            sigma=float(pipe.scheduler.sigmas[i-1])
            if sigma!=pag_meta['steps'][i-1]['sigma']:raise ValueError('Schedule mismatch')
            if i==1 and not math.isclose(row['pag_rms'],geom['steps'][0]['pag'],rel_tol=1e-6):
                raise ValueError('Initial branch predictions differ')
            estimates.append((sample.float()-sigma*modified.float()).to(sample.dtype).cpu())
            result=scheduler_step(modified,timestep,sample,*args,**kwargs)
            if mode in ('cfg_only','full') and not np.array_equal(result[0].cpu().numpy(),reference[i]):
                raise ValueError(f'{mode} control diverged on step {i}')
            rows.append(dict(step=i,sigma=sigma,**row))
            return result
        obs._patch(pipe.scheduler,'step',step)
        image=handle.generate(case['text'],seed=0,n=1)[0].convert('RGB')

    if image.size!=(1024,1024) or len(rows)!=30 or len(obs.latents)!=31 or preds:
        raise ValueError('Incomplete run')
    control_verified=mode in ('cfg_only','full')
    if control_verified:
        with Image.open(old/baseline/'original.png') as ref:
            if image.tobytes()!=ref.convert('RGB').tobytes():raise ValueError('Final control pixels differ')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ablation-',dir=dest.parent) as stage:
        tmp=Path(stage)/'run';tmp.mkdir()
        image.save(tmp/'original.png')
        vae=pipe.vae
        for n,packed in enumerate(estimates,1):
            x=pipe._unpack_latents_with_ids(packed.to(image_ids.device),image_ids,64,64)
            mean=vae.bn.running_mean.view(1,-1,1,1).to(x)
            std=(vae.bn.running_var.view(1,-1,1,1)+vae.config.batch_norm_eps).sqrt().to(x)
            x=pipe._unpatchify_latents(x*std+mean)
            frame=pipe.image_processor.postprocess(vae.decode(x,return_dict=False)[0],output_type='pil')[0]
            frame.resize((320,320),Image.Resampling.LANCZOS).save(tmp/f'preview{n:02}.jpg',quality=84)
        peak=torch.cuda.max_memory_reserved()
        if peak>28*GIB:raise RuntimeError('GPU memory exceeded budget')
        hashes={f.name:sha(f) for f in tmp.iterdir()}
        write_json(tmp/'run.json',dict(experiment=exp,control_verified=control_verified,
                                      peak_bytes=peak,steps=rows,files=hashes))
        tmp.rename(dest)
    print(pid,mode,'verified',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('pid',choices=IDS)
    parser.add_argument('group',choices=GROUPS)
    args=parser.parse_args()
    case=next(c for c in json.loads((OUTPUT/'manifest.json').read_text()) if c['id']==args.pid)
    s=case['sources']['pag'];settings=settings_for('pag','current')
    if s['settings']!=settings or s['pipeline']!=pipeline_for('pag') or settings['guidance_scale']!=4.5 or settings['pag_scale']!=1.5:
        raise ValueError('Wrong PAG config')
    handle=load_handle({'model_path':s['model_path'],'methods':{'pag':{**s,'class':class_for('pag')}}},'pag')
    try:
        for mode in GROUPS[args.group]:
            run(handle,case,mode,OUTPUT/'pag_ablation',settings)
    finally:
        handle.close()


if __name__=='__main__':main()
