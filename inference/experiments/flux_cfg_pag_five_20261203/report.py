"""Verify and package real per-step measurements into a single offline HTML."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LIMIT = 28 * 1024**3

def require(test, message):
    if not test: raise ValueError(message)

def thumb(path, size, quality=86):
    with Image.open(path) as im:
        im=im.convert('RGB')
        im.thumbnail((size,size),Image.Resampling.LANCZOS)
        b=io.BytesIO()
        im.save(b,'JPEG',quality=quality)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())

def check(root, case, control=False, cfg6=False):
    pid=case['id']
    cfg=np.load(root/pid/'cfg/latent-states.npy',mmap_mode='r')
    terms=[]
    branches_by_method={'cfg':['cond','uncond'],'pag':['cond','uncond','pag']}
    if control: branches_by_method['cfg45']=['cond','uncond']
    if cfg6: branches_by_method={'cfg45':['cond','uncond'],'pag':['cond','uncond','pag'],'cfg6':['cond','uncond']}
    for method,branches in branches_by_method.items():
        d=root/pid/method
        m=json.loads((d/'complete.json').read_text())
        states=np.load(d/'latent-states.npy',mmap_mode='r')
        require(m['id']==pid and m['method']==method and m['seed']==0 and m['branches']==branches, f'Identity {d}')
        source=case['sources'][method]['sha256'] if method in case['sources'] else json.loads((d/'score.json').read_text())['image_sha256']
        require(m['pixel_equal'] and m['source_sha256']==source==hashlib.sha256((d/'original.png').read_bytes()).hexdigest(),f'Source PNG {d}')
        require(states.shape==(31,1,4096,128) and np.array_equal(states[0],cfg[0]),f'State coverage {d}')
        require(m['peak_reserved_bytes']<=LIMIT,f'VRAM exceeds 28 GiB: {d}')
        require(len(m['steps'])==30 and len(m['layers'])==25 and len(m['fields'])==5,f'Coverage {d}')
        for i,s in enumerate(m['steps'],1):
            require(s['step']==i,f'Step index {d}')
            with Image.open(d/f'preview{i:02}.jpg') as im:
                require(im.size==(320,320),'Preview size')
                im.verify()
            with np.load(d/f'step{i:02}.npz',allow_pickle=False) as rec:
                n=len(branches); g=m['head_grid']
                shapes={'block':(n,25,3,16,16),'attn':(n,25,5,16,16),'heads':(n,2,24,5,g,g),'latent':(7 if method=='pag' else 3,64,64)}
                if method=='pag':shapes.update(branch_l2=(25,16,16),isolated=(2,16,16))
                for k,shape in shapes.items():
                    a=rec[k]
                    require(a.shape==shape and np.isfinite(a).all(), f'{d} step {i} {k} shape/finite')
                if method=='pag':
                    h=rec['heads'][2]
                    require(np.max(h[:,:,3])<=1e-6 and np.max(np.abs(h[:,:,2].astype('f4')+h[:,:,4]-1))<.002, 'PAG mask')
                    require(np.max(rec['branch_l2'][:4])==0,'PAG differs before d4')
                delta=states[i].astype('f4')-states[i-1].astype('f4')
                require(abs(float(np.sqrt(np.mean(delta**2)))-s['update_rms'])<2e-6,'Update RMS mismatch')
        with Image.open(d/'original.png') as im, Image.open(d/'preview30.jpg') as last:
            reference_image=np.asarray(im.convert('RGB').resize(last.size,Image.Resampling.LANCZOS),dtype='f4')
            final_preview_mae=float(np.mean(np.abs(reference_image-np.asarray(last.convert('RGB'),dtype='f4'))))
            require(final_preview_mae<8, f'Final clean estimate diverges from original: {d} ({final_preview_mae})')
        terms.append(dict(method=method,bytes=size(d),vram_GiB=m['peak_reserved_bytes']/1024**3,
                          cpu_GiB=m['peak_cpu_kib']/1024**2,final_preview_mae=final_preview_mae,seconds=m['seconds']))
    return terms

def encoded(a):
    """Sqrt-compand each spatial map to 8 bits for display; scales restore common physical units."""
    a=a.astype('f4')
    dims=a.shape
    a=a.reshape(-1,dims[-2]*dims[-1]); scales=a.max(axis=1)
    q=np.round(255*np.sqrt(a/np.where(scales[:,None]>0,scales[:,None],1))).astype('u1')
    payload=scales.astype('<f4').tobytes()+q.tobytes()
    return [list(dims),base64.b64encode(zlib.compress(payload,3)).decode()]

def build(root, cases, comparison=None, cfg6=False):
    methods=('cfg','cfg45','pag') if comparison else ('cfg','pag')
    if cfg6: methods=('cfg45','pag','cfg6')
    template=(HERE/'viewer.html').read_text()
    out=root/('cfg45-pag-cfg6.html' if cfg6 else 'three.html' if comparison else 'index.html'); tmp=out.with_suffix('.html.tmp')
    before,after=template.split('<!--EMBED-->')
    notes={case['id']:case.get('six_note' if cfg6 else 'control_note') for case in json.loads((HERE/'cases.json').read_text())} if comparison else {}
    with tmp.open('w') as f:
        f.write(before)
        f.write('<script type="application/json" id="catalog">')
        catalog=[]
        for c in cases:
            item={k:c[k] for k in ('id','words','text','note')};item['methods']={}
            for method in methods:
                d=root/c['id']/method
                data=json.loads((d/'complete.json').read_text())
                entry={k:data[k] for k in ('branches','fields','layers','head_grid','steps')}
                if cfg6 and method=='pag':
                    entry['steps']=[{k:v for k,v in row.items() if k not in ('cosine_with_cfg','scale_term_rms')} for row in entry['steps']]
                dpg=comparison[c['id']]['scores'][method] if comparison else c['sources'][method]['dpg']
                entry.update(dpg=dpg,archive_bytes=size(d),vram_bytes=data['peak_reserved_bytes'],original=thumb(d/'original.png',512),
                             previews=[thumb(d/f'preview{i:02}.jpg',320) for i in range(1,31)],overview=[],perturb_overview=[])
                for i in range(1,31):
                    with np.load(d/f'step{i:02}.npz') as arrays:
                        entry['overview'].append(arrays['block'][0,:,1].astype('f4').mean(axis=(-2,-1)).tolist())
                        if method=='pag':
                            entry['perturb_overview'].append(arrays['branch_l2'].astype('f4').mean(axis=(-2,-1)).tolist())
                item['methods'][method]=entry
            if comparison:
                item['comparison']=comparison[c['id']]['steps']
                item['note']=notes.get(c['id']) or ('' if cfg6 else 'CFG 7 и PAG 4,5. '+item['note'])
            catalog.append(item)
        f.write(json.dumps(catalog,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')); f.write('</script>\n')
        for c in cases:
            if comparison:
                with np.load(root/c['id']/'cfg45/matched_terms.npz') as archive:
                    all_maps=archive['maps'].astype('f4')
                for i,maps in enumerate(all_maps,1):
                    if cfg6:
                        from three_way import residual_maps
                        # Use vector differences before reducing channels, including the cross term in |A-B|.
                        changes=np.stack((maps[0], (1.5/2.5)*maps[1], residual_maps(maps)[1]))
                        payload={'changes':encoded(changes)}
                    else:
                        maps[2]=(maps[2]+1)/2
                        payload={'terms':encoded(maps)}
                    f.write(f'<script type="application/json" id="terms-{c["id"]}-{i}">')
                    json.dump(payload,f,separators=(',',':'))
                    f.write('</script>\n')
            for method in methods:
                d=root/c['id']/method
                for i in range(1,31):
                    with np.load(d/f'step{i:02}.npz') as arr:
                        payload={key:encoded(arr[key][:4] if cfg6 and method=='pag' and key=='latent' else arr[key]) for key in arr.files}
                    f.write(f'<script type="application/json" id="data-{c["id"]}-{method}-{i}">')
                    json.dump(payload,f,separators=(',',':'))
                    f.write('</script>\n')
        f.write(after)
    os.replace(tmp,out)
    print('HTML',out,size(root),out.stat().st_size)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path);parser.add_argument('--check',metavar='PROMPT')
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--cfg6',action='store_true')
    a=parser.parse_args();a.control=a.control or a.cfg6
    cases=json.loads((a.root/'manifest.json').read_text())
    selected=[c for c in cases if c['id']==a.check] if a.check else cases
    require(len(selected)==(1 if a.check else 5),'Case count')
    result={c['id']:check(a.root,c,a.control,a.cfg6) for c in selected}
    comparison=None
    if a.control:
        from three_way import verify_control, triptych, generation_strip
        comparison={c['id']:verify_control(a.root,c,a.cfg6) for c in selected}
    bytes_done=sum(t['bytes'] for group in result.values() for t in group)
    projected=(5/len(selected))*bytes_done*1.3
    print(json.dumps({'measured':result,'bytes':bytes_done,'projected_bytes_with_margin':projected}))
    require(projected<2*1024**3,'Projected disk budget exceeds 2 GiB')
    if not a.check:
        build(a.root,cases,comparison,a.cfg6)
        if comparison:
            triptych(a.root,cases,comparison,a.cfg6)
            if a.cfg6: generation_strip(a.root,cases)
            (a.root/('comparison-cfg45-pag-cfg6.json' if a.cfg6 else 'comparison.json')).write_text(json.dumps(comparison,indent=2,allow_nan=False))
        (a.root/('validation-cfg45-pag-cfg6.json' if a.cfg6 else 'validation-three.json' if comparison else 'validation.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
