"""Measure a CFG control using the same CFG pipeline, seed and observer."""
import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from capture import FIELDS, GIB, LAYERS, Observe
from cfgbench.benchmarks.base import GenItem, PromptSpec
from cfgbench.benchmarks.dpg import DPGAdapter
from flux_dpg100_individual import class_for, pipeline_for, settings_for
from flux_repr_pilot import checked_score, load_handle, token_metadata, write_json
from gallery import OUTPUT, sha


def record(case, base, dest, scale):
    start = time.monotonic()
    src = case['sources']['cfg']
    pag = case['sources']['pag']
    if (src['settings'] != settings_for('cfg', 'current') or src['pipeline'] != pipeline_for('cfg')
            or src['model_path'] != pag['model_path'] or pag['settings']['guidance_scale'] != 4.5):
        raise ValueError('Reference model or settings changed')
    settings = {**src['settings'], 'guidance_scale': scale}
    cfg_meta = json.loads((base/'cfg/complete.json').read_text())
    pag_meta = json.loads((base/'pag/complete.json').read_text())
    if not (cfg_meta['head_grid'] == pag_meta['head_grid'] and cfg_meta['seed'] == pag_meta['seed'] == 0):
        raise ValueError('Incompatible traces')
    entry = dict(pipeline=src['pipeline'], settings=settings, **{'class': class_for('cfg')})
    torch.cuda.reset_peak_memory_stats()
    handle = load_handle({'model_path': src['model_path'], 'methods': {'cfg': entry}}, 'cfg')
    try:
        # Keep new data private until a complete trace matches a native repeat.
        with tempfile.TemporaryDirectory(prefix=f'.{dest.name}-', dir=base) as staging:
            tmp = Path(staging)/'capture'
            tmp.mkdir()
            with torch.inference_mode():
                reference = handle.generate(case['text'], seed=0, n=1)[0].convert('RGB')
                observer = Observe(handle.pipe, token_metadata(handle.pipe, case), tmp, None, cfg_meta['head_grid'])
                with observer:
                    image = handle.generate(case['text'], seed=0, n=1)[0].convert('RGB')
                if reference.size != image.size or image.size != (1024, 1024) or reference.tobytes() != image.tobytes():
                    raise RuntimeError('Observer changed the native output')
                observer.previews()
            states = torch.stack(observer.latents).numpy()
            if states.shape != (31, 1, 4096, 128) or len(observer.records) != 30:
                raise RuntimeError('Incomplete control trace')
            for baseline in ('cfg', 'pag'):
                other = np.load(base/baseline/'latent-states.npy', mmap_mode='r')
                if not np.array_equal(states[0], other[0]):
                    raise RuntimeError(f'Initial noise differs from {baseline}')
            peak = torch.cuda.max_memory_reserved()
            if peak > 28 * GIB:
                raise RuntimeError('Control exceeded the VRAM budget')
            np.save(tmp/'latent-states.npy', states, allow_pickle=False)
            image.save(tmp/'original.png')
            write_json(tmp/'complete.json', dict(
                method=dest.name, id=case['id'], seed=0, pipeline=src['pipeline'], model_path=src['model_path'],
                settings=settings, pixel_equal=True, source_sha256=sha(tmp/'original.png'),
                branches=observer.expected_branches, layers=LAYERS, fields=FIELDS, head_grid=cfg_meta['head_grid'],
                steps=observer.records, peak_reserved_bytes=peak, peak_cpu_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=time.monotonic()-start))
            tmp.rename(dest)
    finally:
        handle.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('id')
    parser.add_argument('--scale', type=float, choices=(4.5, 6.0), default=4.5)
    args = parser.parse_args()
    scale = args.scale
    case = next(c for c in json.loads((OUTPUT/'manifest.json').read_text()) if c['id'] == args.id)
    base = OUTPUT/case['id']
    dest = base/('cfg45' if scale == 4.5 else 'cfg6')
    if not dest.exists():
        record(case, base, dest, scale)
    meta = json.loads((dest/'complete.json').read_text())
    image = dest/'original.png'
    digest = sha(image)
    if (meta['method'] != dest.name or meta['id'] != case['id'] or meta['settings'] != {**case['sources']['cfg']['settings'], 'guidance_scale': scale}
            or digest != meta['source_sha256'] or not meta['pixel_equal']):
        raise RuntimeError('Control provenance mismatch')
    score = dest/'score.json'
    if score.is_file():
        saved = json.loads(score.read_text())
        if saved['image_sha256'] == digest and saved['id'] == args.id:
            checked_score(saved['dpg'])
            return
    item = GenItem(args.id, PromptSpec(args.id, case['text'], 'dpg'), image, score, 0)
    with tempfile.TemporaryDirectory(prefix='control-dpg-') as scratch:
        dpg = checked_score(DPGAdapter().evaluate([item], Path(scratch))[args.id]['dpg'])
    write_json(score, dict(id=args.id, image_sha256=digest, dpg=dpg))
    print('Scored', args.id, dpg)


if __name__ == '__main__':
    main()
