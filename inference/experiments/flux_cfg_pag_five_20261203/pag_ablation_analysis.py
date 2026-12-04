"""Fixed-region color/attention readout and checks of the free-running component ablations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAT='COCOval2014000000010363'
SAW='16'
BOATS='partiprompts31'
METHODS=('cfg45','pag','cfg6')
LABELS={'cfg45':'CFG 4,5','cfg6':'CFG 6,0','pag':'Полный PAG','cfg_only':'CFG 4,5',
        'full':'Полный PAG','parallel':'Вдоль CFG','orthogonal':'Поперёк CFG',
        'parallel_matched':'Вдоль · равный RMS','orthogonal_matched':'Поперёк · равный RMS'}
ARMS=('cfg_only','full','parallel','orthogonal','parallel_matched','orthogonal_matched')
# Fixed across methods and time. Coordinates (x1,y1,x2,y2) on the 16×16 grid.
REGIONS={'lower':(11,7,14,9),'upper':(9,4,12,6)}
INK='#1d3236'
PAPER='#fafaf7'


def font(n,bold=False):
    for name in (('Arial Bold.ttf','DejaVuSans-Bold.ttf') if bold else ('Arial.ttf','DejaVuSans.ttf')):
        try:return ImageFont.truetype(name,n)
        except OSError:pass
    raise RuntimeError('A font with Cyrillic coverage is required')


def read(path):return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corr(x,y):
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])


def hue(rgb):
    # Circular mean hue weighted by pixel chroma. Dispersion is retained for interpretation.
    hsv=np.asarray(Image.fromarray(rgb).convert('HSV')).astype(float)
    angles=hsv[:,:,0]/255*2*np.pi
    w=(rgb.max(2).astype(float)-rgb.min(2))/255
    if not w.sum():return None,0.
    z=(w*np.exp(1j*angles)).sum()/w.sum()
    return float(np.rad2deg(np.angle(z))%360),float(abs(z))


def boats(root,out):
    side=180
    pic=Image.new('RGB',(140+4*193,80+3*235),PAPER);d=ImageDraw.Draw(pic)
    d.text((12,8),'Когда расходится цвет нижней правой лодки',font=font(25,True),fill=INK)
    d.text((12,43),'Под кадром — attention к yellow у нижней правой лодки (A) относительно верхней (B).',font=font(16),fill=INK)
    stats={}
    for mi,m in enumerate(METHODS):
        folder=root/BOATS/m
        rows=[]
        for t in range(1,31):
            with np.load(folder/f'step{t:02}.npz') as arrays:
                att=arrays['attn'].astype(float)[0,:,1].mean(0)
            with Image.open(folder/f'preview{t:02}.jpg') as f:frame=f.convert('RGB')
            rgb=np.asarray(frame);h,w=rgb.shape[:2]
            row={'step':t}
            for label,(x1,y1,x2,y2) in REGIONS.items():
                angle,concentration=hue(rgb[y1*h//16:y2*h//16,x1*w//16:x2*w//16])
                row[label]={'yellow_attention':float(att[y1:y2,x1:x2].mean()),
                            'hue_degrees':angle,'hue_concentration':concentration}
            row['attention_ratio']=row['lower']['yellow_attention']/row['upper']['yellow_attention']
            rows.append(row)
            if t not in (6,7,8,9):continue
            y=80+mi*235;x=142+(t-6)*193
            d.text((x,y),f'Шаг {t}',font=font(15),fill=INK)
            if t==6:d.text((12,y+94),LABELS[m],font=font(18,True),fill=INK)
            thumb=frame.resize((side,side),Image.Resampling.LANCZOS)
            td=ImageDraw.Draw(thumb)
            for letter,(x1,y1,x2,y2) in zip(('A','B'),REGIONS.values()):
                box=(x1*side//16,y1*side//16,x2*side//16-1,y2*side//16-1)
                td.rectangle(box,outline='black',width=3)
                td.rectangle((box[0]+1,box[1]+1,box[2]-1,box[3]-1),outline='white')
                td.text((box[2]-10,box[1]+1),letter,fill='white',font=font(10,True),stroke_width=1,stroke_fill='black')
            pic.paste(thumb,(x,y+21))
            d.text((x,y+204),f"A/B  {row['attention_ratio']:.2f}",font=font(17),fill=INK)
        stats[m]=rows
    pic.save(out/'boats-attention.jpg',quality=92)
    return dict(regions=REGIONS,methods=stats)


def heat(x,limit,side):
    palette=np.array([[19,34,52],[41,75,105],[33,139,133],[220,188,82],[255,245,203]])
    u=np.sqrt(np.clip(x/limit,0,1))*4
    rgb=np.stack([np.interp(u,np.arange(5),palette[:,j]) for j in range(3)],axis=-1).round().astype('u1')
    return Image.fromarray(rgb).resize((side,side),Image.Resampling.NEAREST)


def cat_chain(root,out):
    source=root/CAT/'pag'
    with np.load(root/'pag_geometry'/(CAT+'.npz')) as file: geom=file['moments'].astype('f8')
    data=[]; stats=[]
    blocks=(4,5,6,7)
    for t in range(4,10):
        orth=np.sqrt(geom[t-1,3].reshape(16,4,16,4).mean(axis=(1,3)))
        with np.load(source/f'step{t:02}.npz') as f:
            a=f['attn'].astype('f8')[0,6,:2]
            b=f['branch_l2'].astype('f8')[list(blocks)]
            base=f['block'].astype('f8')[0,list(blocks),0]
            direct=f['isolated'].astype('f8')
        norm=np.sqrt((base**2).mean(axis=(1,2)))
        rel=b/norm[:,None,None]
        data.append([a[0],a[1],*rel,orth])
        stats.append(dict(step=t,isolated_mask_vs_perp=[corr(x,orth) for x in direct],
                          branch_vs_perp=[corr(x,orth) for x in b],
                          branch_relative_rms=np.sqrt((rel**2).mean(axis=(1,2))).tolist(),
                          phrase_vs_perp=[corr(x,orth) for x in a]))
    arr=np.array(data);side=153
    lim=[arr[:,:2].max()]*2+[arr[:,2:6].max()]*4+[arr[:,6].max()]
    pic=Image.new('RGB',(70+8*(side+5),125+len(data)*(side+5)),PAPER);d=ImageDraw.Draw(pic)
    d.text((12,10),'Кот на машине · от внимания к словам до поправки PAG',font=font(27,True),fill=INK)
    d.text((12,49),'Слова — обычная условная ветвь s1. Блоки — RMS разности ветвей / RMS обычной ветви.',font=font(17),fill=INK)
    d.text((12,74),'Шкала цвета фиксирована по шагам и общая внутри каждой группы: слова, блоки, поперечная часть PAG.',font=font(16),fill=INK)
    for j,title in enumerate(['Кадр PAG','gray cat','roof','d4','s0','s1','s2','P поперёк CFG']):
        d.text((70+j*(side+5),102),title,font=font(17,True),fill=INK)
    for i,fields in enumerate(data):
        t=i+4;y=125+i*(side+5)
        d.text((8,y+65),f'Шаг {t}',font=font(15),fill=INK)
        with Image.open(source/f'preview{t:02}.jpg') as img:
            pic.paste(img.convert('RGB').resize((side,side),Image.Resampling.LANCZOS),(70,y))
        for j,field in enumerate(fields):pic.paste(heat(field,lim[j],side),(70+(j+1)*(side+5),y))
    pic.save(out/'cat-attention.jpg',quality=92)
    return dict(blocks=['d4','s0','s1','s2'],layers_with_mask=['d4','s1'],steps=stats)


def validate(root,case,base):
    refs=read(root/'pag_geometry'/(case+'.json'))
    natural=read(root/case/'pag/complete.json')
    cfg=read(root/case/'cfg45/complete.json')
    results={}
    for arm in ARMS:
        dest=base/case/arm; rec=read(dest/'run.json')
        e=rec['experiment']
        assert e['id']==case and e['mode']==arm and e['seed']==0 and e['pag_trajectory_sha256']==refs['state_sha256']
        assert e['settings']['guidance_scale']==4.5 and e['settings']['pag_scale']==1.5
        names={'original.png',*(f'preview{i:02}.jpg' for i in range(1,31))}
        assert set(rec['files'])==names and all(sha(dest/name)==rec['files'][name] for name in names)
        assert len(rec['steps'])==30 and rec['peak_bytes']<=28*2**30
        for i,s in enumerate(rec['steps']):
            x,y,z=[s[k] for k in ('pag_rms','parallel_rms','orthogonal_rms')]
            assert s['step']==i+1 and s['sigma']==natural['steps'][i]['sigma']==cfg['steps'][i]['sigma']
            assert math.isclose(x*x,y*y+z*z,rel_tol=1e-8)
            assert math.isclose(s['full_reference_rms'],natural['steps'][i]['pag_term_rms'],rel_tol=1e-6)
            target=s['full_reference_rms'] if arm.endswith('_matched') else {'cfg_only':0,'full':x,'parallel':y,'orthogonal':z}[arm]
            assert math.isclose(s['applied_rms'],target,rel_tol=1e-8,abs_tol=1e-12)
            if s['applied_rms']:assert abs(s['realized_rms']/s['applied_rms']-1)<.01
        if arm in ('full','cfg_only'):
            ref=root/case/('pag' if arm=='full' else 'cfg45')
            assert rec['control_verified']
            with Image.open(dest/'original.png') as im, Image.open(ref/'original.png') as other:
                assert im.convert('RGB').tobytes()==other.convert('RGB').tobytes()
            for n in range(1,31):
                with Image.open(dest/f'preview{n:02}.jpg') as im, Image.open(ref/f'preview{n:02}.jpg') as other:
                    assert im.tobytes()==other.tobytes()
        results[arm]=rec
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path);parser.add_argument('--attention-only',action='store_true')
    args=parser.parse_args();out=args.root/'pag_ablation';out.mkdir(exist_ok=True)
    evidence={'boats':boats(args.root,out),'cat':cat_chain(args.root,out)}
    (out/'attention-analysis.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    if not args.attention_only:
        for c in (CAT,SAW):validate(args.root,c,out)


if __name__=='__main__':main()
