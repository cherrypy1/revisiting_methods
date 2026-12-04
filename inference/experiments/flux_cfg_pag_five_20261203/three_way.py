"""Validate the matched-state replay and measure the three free-running trajectories."""
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

METHODS = ('cfg','cfg45','pag')
PAIRS = (('cfg45','pag'),('cfg45','cfg'),('cfg','pag'))


def digest(path):
    hasher=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return json.loads(path.read_text())


def full_guidance_maps(maps):
    """Vector norms and angles relative to the unconditional velocity on one input."""
    a, step7, cos, _ = maps.astype('f8')
    base = (4.5 / 2.5) * step7
    pag = np.sqrt(np.maximum(0, base**2 + a**2 + 2*base*a*cos))
    cfg6 = (6 / 2.5) * step7
    valid = (pag > 0) & (cfg6 > 0)
    direction = np.divide(base + a*cos, pag, out=np.zeros_like(pag), where=valid)
    return np.stack((pag, cfg6, direction.clip(-1,1), valid))


def residual_maps(maps):
    """Compare PAG minus CFG4.5 with PAG minus CFG6 on identical input vectors."""
    a, step7, cos, _ = maps.astype('f8')
    b = (1.5 / 2.5) * step7
    residual = np.sqrt(np.maximum(0, a**2 + b**2 - 2*a*b*cos))
    valid = (a > 0) & (residual > 0)
    direction = np.divide(a-b*cos,residual,out=np.zeros_like(a),where=valid)
    return np.stack((a,residual,direction.clip(-1,1),valid))


def verify_control(root, case, cfg6=False):
    p=root/case['id']; d=p/'cfg45'
    meta=read(d/'complete.json'); score=read(d/'score.json'); shared=read(d/'matched_terms.json')
    expected={**case['sources']['cfg']['settings'], 'guidance_scale':4.5}
    if not (meta['settings']==expected and meta['pipeline']==case['sources']['cfg']['pipeline']
            and meta['model_path']==case['sources']['cfg']['model_path'] and meta['pixel_equal']
            and score['image_sha256']==meta['source_sha256']==digest(d/'original.png')
            and score['id']==meta['id']==shared['id']==case['id'] and 0<=score['dpg']<=1):
        raise ValueError(f'Control identity or score mismatch for {p}')
    if not (shared['trajectory']=='cfg45' and shared['scale_change']==[4.5,7.0] and shared['pag_scale']==1.5
            and shared['state_sha256']==digest(d/'latent-states.npy')
            and shared['maps_sha256']==digest(d/'matched_terms.npz')
            and shared['peak_reserved_bytes']<=28*1024**3 and shared.get('cfg_speed_verified')):
        raise ValueError(f'Unverified replay for {p}')
    with np.load(d/'matched_terms.npz') as f:
        maps=f['maps'].astype('f8')
    if maps.shape!=(30,4,64,64) or not np.isfinite(maps).all() or len(shared['steps'])!=30:
        raise ValueError('Missing or nonfinite matched maps')
    methods=('cfg45','pag','cfg6') if cfg6 else METHODS
    pairs=(('cfg45','pag'),('cfg6','pag'),('cfg45','cfg6')) if cfg6 else PAIRS
    if cfg6:
        ctrl6=read(p/'cfg6/complete.json')
        score6=read(p/'cfg6/score.json')
        if not (ctrl6['method']=='cfg6' and ctrl6['id']==score6['id']==case['id']
                and ctrl6['settings']=={**expected, 'guidance_scale':6.0}
                and ctrl6['pipeline']==meta['pipeline'] and ctrl6['model_path']==meta['model_path']
                and score6['image_sha256']==ctrl6['source_sha256']==digest(p/'cfg6/original.png')
                and 0<=score6['dpg']<=1):
            raise ValueError(f'CFG 6 provenance mismatch for {p}')
        with np.load(p/'cfg6/step01.npz') as six, np.load(d/'step01.npz') as four:
            for key in ('block','attn','heads'):
                if not np.array_equal(six[key],four[key]):
                    raise ValueError('Ordinary branches differ on the same initial input')
    states={m: np.load(p/m/'latent-states.npy',mmap_mode='r') for m in methods}
    records=[]
    for i,(mr,signals) in enumerate(zip(shared['steps'],maps,strict=True),1):
        a,b,local_cos,valid=signals
        if not (mr['step']==i and (a>=0).all() and (b>=0).all() and (np.abs(local_cos)<=1).all()
                and np.isin(valid,[0,1]).all() and np.all(local_cos[valid==0]==0)):
            raise ValueError('Invalid local amplitude or direction')
        ar,br=np.sqrt((a*a).mean()),np.sqrt((b*b).mean())
        if not np.allclose([ar,br,(a*b*local_cos).mean()/(ar*br)],
                           [mr['pag_rms'],mr['scale_rms'],mr['cosine']],rtol=.001,atol=.0002):
            raise ValueError('Global vector metrics disagree with the spatial maps')
        diffs={}
        for m,n in pairs:
            x,y=[states[k][i].astype('f8') for k in (m,n)]
            u,v=x-states[m][i-1],y-states[n][i-1]
            diffs[m+'_'+n]=dict(
                state_rms=float(np.sqrt(((x-y)**2).mean())),
                update_diff_rms=float(np.sqrt(((u-v)**2).mean())),
                update_cos=float((u*v).mean()/np.sqrt((u*u).mean()*(v*v).mean())))
        corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.std()>0 and b.std()>0 else None
        mr=dict(mr)
        if cfg6:
            # matched_terms stores the 4.5 -> 7.0 increment. Convert to 4.5 -> 6.0.
            p_rms, d_rms, cos_ab = mr['pag_rms'], mr['scale_rms']/2.5, mr['cosine']
            left=4.5*d_rms
            full_pag=float(np.sqrt(left**2 + p_rms**2 + 2*left*p_rms*cos_ab))
            total=full_guidance_maps(signals)
            if not np.allclose(np.sqrt((total[:2]**2).mean(axis=(1,2))), [full_pag,6*d_rms],rtol=.001):
                raise ValueError('Total guidance disagrees with spatial norms')
            mr.update(scale_rms=1.5*d_rms, full_pag_rms=full_pag, full_cfg6_rms=6*d_rms,
                      full_ratio=full_pag/(6*d_rms), full_cosine=float(np.clip((left+p_rms*cos_ab)/full_pag,-1,1)),
                      max_full_amplitude=float(total[:2].max()))
            b=b*(1.5/2.5)
            residual=float(np.sqrt(max(0.,p_rms**2+mr['scale_rms']**2-2*p_rms*mr['scale_rms']*cos_ab)))
            residual_cosine=float(np.clip((p_rms-mr['scale_rms']*cos_ab)/residual,-1,1)) if residual and p_rms else None
            residual_spatial=residual_maps(signals)
            if not np.isclose(np.sqrt((residual_spatial[1]**2).mean()),residual,rtol=.001,atol=2e-5):
                raise ValueError('Residual RMS disagrees with spatial reconstruction')
            mr.update(residual_rms=residual,residual_cosine=residual_cosine,
                      max_residual_amplitude=float(residual_spatial[:2].max()))
        records.append(dict(**mr, pairs=diffs, ratio=mr['pag_rms']/mr['scale_rms'],
                            spatial_correlation=corr, pag_larger_fraction=float((a>b).mean()),
                            max_amplitude=float(max(a.max(),b.max()))))
    # With the same seed, ordinary branches see identical inputs before the first update.
    with np.load(p/'cfg/step01.npz') as base, np.load(d/'step01.npz') as ctrl, np.load(p/'pag/step01.npz') as pag:
        for key in ('block','attn','heads'):
            if not np.array_equal(ctrl[key],base[key]) or not np.array_equal(ctrl[key],pag[key][:2]):
                raise ValueError('First shared-latent ordinary branch differs')
    scores={m: case['sources'][m]['dpg'] if m!='cfg45' else score['dpg'] for m in METHODS}
    if cfg6: scores={m: score6['dpg'] if m=='cfg6' else scores[m] for m in methods}
    return dict(steps=records, dpg=score['dpg'], scores=scores, reference='cfg45', seed=0,
                scale_change=[4.5,6.0 if cfg6 else 7.0], pag_scale=1.5, replay_peak=shared['peak_reserved_bytes'])


def triptych(root, cases, comparison, cfg6=False):
    methods=('cfg45','pag','cfg6') if cfg6 else METHODS
    titles={'cfg':'CFG 7','cfg45':'CFG 4,5','cfg6':'CFG 6','pag':'PAG 4,5   ·   p = 1,5'}
    try:
        regular=ImageFont.truetype('Arial.ttf',21); heavy=ImageFont.truetype('Arial Bold.ttf',25)
    except OSError:
        regular=ImageFont.truetype('DejaVuSans.ttf',21); heavy=ImageFont.truetype('DejaVuSans-Bold.ttf',25)
    size=320; leading=27
    width=1490
    canvas=Image.new('RGB',(width,100+len(cases)*370),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((16,12),'FLUX.2 [klein] 4B   ·   30 шагов   ·   seed 0',font=heavy,fill='#1d333b')
    for j,title in enumerate(titles[m] for m in methods):
        draw.text((495+j*332,62),title,font=heavy,fill='#1d333b')
    for j,c in enumerate(cases):
        top=100+j*370
        draw.line((0,top,width,top),fill='#b9ccce',width=2)
        draw.text((16,top+8),c['id'],font=heavy,fill='black')
        lines=['']
        for w in c['text'].split():
            nxt=(lines[-1]+' '+w).strip()
            if regular.getlength(nxt)>450:lines.append(w)
            else:lines[-1]=nxt
        if len(lines)*leading>315:raise ValueError('Prompt text overflow')
        for k,line in enumerate(lines):draw.text((16,top+54+k*leading),line,font=regular,fill='black')
        for k,m in enumerate(methods):
            x=495+k*332
            with Image.open(root/c['id']/m/'original.png') as im:
                canvas.paste(im.convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(x,top+6))
            score=comparison[c['id']]['scores'][m]
            if not cfg6:
                draw.text((x,top+333),f'DPG  {score:.2f}',font=regular,fill='#1d333b')
    canvas.save(root/('cfg45-pag-cfg6.jpg' if cfg6 else 'three-versions.jpg'),quality=92)

def generation_strip(root, cases):
    """Synchronized decoded estimates, and the actual final PNG, for both nominal-six arms."""
    size=190
    left=340
    gap=5
    header=112
    row_size=3*(size+gap)+24
    steps=(3,6,9,12,16,22)
    width=left+7*(size+gap)+10
    im=Image.new('RGB',(width,header+len(cases)*row_size),'white')
    d=ImageDraw.Draw(im)
    try:
        regular=ImageFont.truetype('Arial.ttf',20)
        bold=ImageFont.truetype('Arial Bold.ttf',24)
    except OSError:
        regular=ImageFont.truetype('DejaVuSans.ttf',20)
        bold=ImageFont.truetype('DejaVuSans-Bold.ttf',24)
    d.text((14,9),'FLUX.2 [klein] 4B · ход генерации',font=bold,fill='#142f37')
    d.text((14,44),'Шаги — декодированные оценки готового изображения. В последнем столбце — финальные PNG.',font=regular,fill='#344e55')
    for col,name in enumerate([f'Шаг {n}' for n in steps]+['Итог']):
        d.text((left+col*(size+gap),78),name,font=bold,fill='#254754')
    for i,case in enumerate(cases):
        top=header+i*row_size
        d.line((10,top-5,width-10,top-5),fill='#b9ccce',width=2)
        d.text((14,top+8),case['id'],font=regular,fill='#344e55')
        d.text((14,top+40),case['words'][0],font=regular,fill='#344e55')
        for row,(method,label) in enumerate([('cfg45','CFG 4,5'),('pag','CFG 4,5 + PAG 1,5'),('cfg6','CFG 6,0')]):
            y=top+row*(size+gap)
            d.text((14,y+size//2),label,font=bold,fill='#142f37')
            folder=root/case['id']/method
            for col,filename in enumerate([f'preview{n:02}.jpg' for n in steps]+['original.png']):
                with Image.open(folder/filename) as pic:
                    im.paste(pic.convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(left+col*(size+gap),y))
    im.save(root/'cfg45-pag-cfg6-steps.jpg',quality=92)
