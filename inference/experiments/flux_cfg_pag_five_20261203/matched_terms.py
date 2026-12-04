"""Measure both changes from CFG 4.5 on the exact same saved control latent."""
import argparse
import json
import os

import numpy as np
import torch

from capture import GIB, cosine, vector_map
from flux_dpg100_individual import class_for, pipeline_for, settings_for
from flux_repr_observer import FluxObserver
from flux_repr_pilot import load_handle, write_json
from gallery import OUTPUT, sha


def measure(case):
    pid = case['id']
    folder = OUTPUT/pid/'cfg45'
    states_path = folder/'latent-states.npy'
    dest = folder/'matched_terms.npz'
    meta_path = folder/'matched_terms.json'
    if meta_path.exists():
        saved = json.loads(meta_path.read_text())
        if saved['state_sha256'] == sha(states_path) and saved['maps_sha256'] == sha(dest):
            return
    entry = case['sources']['pag']
    if entry['settings'] != settings_for('pag', 'current') or entry['pipeline'] != pipeline_for('pag'):
        raise ValueError('PAG reference config differs')
    archived = json.loads((folder.parent/'pag/complete.json').read_text())
    control = json.loads((folder/'complete.json').read_text())
    states = torch.from_numpy(np.load(states_path))
    handle = load_handle({'model_path': entry['model_path'],
                          'methods': {'pag': {**entry, 'class': class_for('pag')}}}, 'pag')
    rows, maps, preds = [], [], {}
    observer = FluxObserver(handle.pipe, {}, reference={'latents': states}, snapshots=())
    torch.cuda.reset_peak_memory_stats()

    def output(module, args, result):
        name = observer.branch
        if name in preds or name not in observer.expected_branches:
            raise RuntimeError(f'Unexpected branch {name}')
        preds[name] = result[0][:, :observer.image_len].detach()

    try:
        with torch.inference_mode(), observer:
            observer.hooks.append(handle.pipe.transformer.register_forward_hook(output))
            replay_step = handle.pipe.scheduler.step

            def step(velocity, timestep, sample, *args, **kwargs):
                n = observer.step
                cond, uncond, pert = [preds[key] for key in ('cond', 'uncond', 'pag')]
                # Verify the exact arithmetic, including FP16 rounding, of the native guided call.
                if not torch.equal(velocity, uncond + 4.5*(cond-uncond) + 1.5*(cond-pert)):
                    raise RuntimeError('Guidance formula differs from native velocity')
                with np.load(folder/f'step{n:02}.npz') as trace:
                    recorded = trace['latent'][2]
                reproduced = vector_map(uncond + 4.5*(cond-uncond)).cpu().numpy().astype('f2')
                if not np.array_equal(recorded, reproduced):
                    raise ValueError(f'Native CFG 4.5 output map mismatch at step {n}')
                std = cond.float()-uncond.float()
                pag = 1.5*(cond.float()-pert.float())
                scale = 2.5*std
                first, second = vector_map(pag), vector_map(scale)
                local_dot = (pag*scale).mean(-1).reshape(64,64)
                denom = first*second
                local_cos = torch.where(denom > 0, (local_dot/denom).clamp(-1,1), 0)
                if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                    raise ValueError('Nonfinite map')
                record = {'step': n, 'pag_rms': float(pag.square().mean().sqrt()),
                          'scale_rms': float(scale.square().mean().sqrt()), 'cosine': cosine(pag, scale)}
                if n == 1:
                    for key, old in [('pag_rms','pag_term_rms'),('scale_rms','scale_term_rms')]:
                        if abs(record[key]-archived['steps'][0][old]) > 1e-6:
                            raise ValueError('First shared-latent check failed')
                sigma = float(handle.pipe.scheduler.sigmas[n-1])
                if sigma != control['steps'][n-1]['sigma']:
                    raise ValueError('Schedule mismatch')
                maps.append(torch.stack([first,second,local_cos,denom>0]).cpu().numpy().astype('f2'))
                rows.append(record)
                preds.clear()
                return replay_step(velocity,timestep,sample,*args,**kwargs)

            observer._patch(handle.pipe.scheduler, 'step', step)
            handle.generate(case['text'],seed=0,n=1,output_type='latent')
        if len(rows) != 30 or not torch.equal(torch.stack(observer.latents), states):
            raise RuntimeError('Replay did not visit the control trajectory')
        peak = torch.cuda.max_memory_reserved()
        if peak > 28*GIB:
            raise RuntimeError('Replay exceeded the VRAM budget')
        tmp = dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, maps=np.stack(maps))
        os.replace(tmp,dest)
        write_json(meta_path, dict(id=pid, seed=0, trajectory='cfg45', cfg_speed_verified=True, scale_change=[4.5,7.0],
                                   pag_scale=1.5, state_sha256=sha(states_path), maps_sha256=sha(dest),
                                   peak_reserved_bytes=peak, steps=rows))
    finally:
        handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('id')
    pid = parser.parse_args().id
    measure(next(c for c in json.loads((OUTPUT/'manifest.json').read_text()) if c['id']==pid))
