"""Package the verified PAG-only trajectory and three aligned spatial RMS maps."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SCENES = {'partiprompts233':'Самолёты', '16':'Бензопила', 'COCOval2014000000010363':'Кот на машине',
          'partiprompts31':'Бумажные лодки', 'localized21':'Деревянная стена'}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read_case(root, case):
    pid=case['id']
    source=root/pid/'pag'
    folder=root/'pag_geometry'
    archive=folder/(pid+'.npz')
    meta=json.loads((folder/(pid+'.json')).read_text())
    old=json.loads((source/'complete.json').read_text())
    if not (meta['id']==old['id']==pid and meta['trajectory']==old['method']=='pag'
            and meta['projection']=='global' and meta['seed']==old['seed']==0
            and (meta['cfg_scale'],meta['pag_scale'])==(4.5,1.5)
            and meta['field_order']==['cc','pp','cp','oo']
            and meta['state_sha256']==digest(source/'latent-states.npy')
            and meta['png_sha256']==old['source_sha256']==case['sources']['pag']['sha256']==digest(source/'original.png')
            and meta['maps_sha256']==digest(archive) and old['pixel_equal']
            and len(meta['steps'])==len(old['steps'])==30):
        raise ValueError(f'PAG source mismatch for {pid}')
    with np.load(archive,allow_pickle=False) as data:
        raw=data['moments'].astype('f8')
    if raw.shape!=(30,4,64,64) or not np.isfinite(raw).all() or raw[:,[0,1,3]].min()<0:
        raise ValueError(f'Invalid spatial moments in {pid}')
    frames=[]
    for i,(row,original,fields) in enumerate(zip(meta['steps'],old['steps'],raw),1):
        cc,pp,cp,oo=fields
        c,p,o=np.sqrt([cc.mean(),pp.mean(),oo.mean()])
        alpha=cp.mean()/cc.mean() if c else 0
        cos=cp.mean()/(c*p) if c and p else None
        if not (i==row['step']==original['step'] and (cos is None)==(row['cosine'] is None)):
            raise ValueError(f'Trajectory order or direction mismatch: {pid} step {i}')
        if cos is not None:
            np.testing.assert_allclose(row['cosine'],cos,atol=2e-6)
        np.testing.assert_allclose([row['cfg'],row['pag'],row['perpendicular'],row['parallel'],row['alpha']],
                                   [c,p,o,alpha*c,alpha],rtol=3e-6,atol=2e-7)
        np.testing.assert_allclose(oo,pp-2*alpha*cp+alpha**2*cc,rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose([p,c],[original['pag_term_rms'],original['scale_term_rms']*(4.5/2.5)],
                                   rtol=2e-6,atol=2e-7)
        preview=source/f'preview{i:02}.jpg'
        with Image.open(preview) as im:
            if im.size!=(320,320) or im.format!='JPEG':raise ValueError(f'Invalid preview {preview}')
            im.verify()
        frames.append('data:image/jpeg;base64,'+base64.b64encode(preview.read_bytes()).decode('ascii'))
    return (dict(id=pid,name=SCENES[pid],prompt=case['text'],steps=meta['steps'],frames=frames),
            np.sqrt(raw[:,[0,1,3]]).astype('f4'))


def build(root):
    cases=json.loads((root/'manifest.json').read_text())
    if {c['id'] for c in cases}!=set(SCENES) or len(cases)!=len(SCENES):
        raise ValueError('Expected the five archived prompts')
    loaded=[read_case(root,c) for c in cases]
    limit=max(float(maps.max()) for _,maps in loaded) or 1.
    for info,maps in loaded:
        packed=np.rint(maps.astype('f8')/limit*65535).clip(0,65535).astype('<u2')
        info['maps']=base64.b64encode(packed.tobytes()).decode('ascii')
    payload=dict(mapMax=limit,cases=[info for info,_ in loaded])
    before,after=(HERE/'pag_geometry_view.html').read_text().split('<!--GEOMETRY-DATA-->')
    text=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    out=root/'pag-geometry.html';tmp=out.with_suffix('.html.tmp')
    tmp.write_text(before+'<script type="application/json" id="experiment">'+text+'</script>'+after)
    os.replace(tmp,out)
    print(out,out.stat().st_size,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    build(parser.parse_args().root)
