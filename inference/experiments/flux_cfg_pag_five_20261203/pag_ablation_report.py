"""Render the ablation outputs and both observational attention diagnostics."""
import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image,ImageDraw
from pag_ablation_analysis import ARMS, CAT, SAW, LABELS, PAPER, INK, font, read, validate

HERE=Path(__file__).resolve().parent


def image_url(path,thumb=False):
    if thumb:
        with Image.open(path) as im:
            im=im.convert('RGB');im.thumbnail((640,640),Image.Resampling.LANCZOS)
            fp=io.BytesIO();im.save(fp,'JPEG',quality=90);data=fp.getvalue()
    else:data=path.read_bytes()
    return 'data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii')


def sheet(base):
    side=260;gap=10;left=50;top=100
    out=Image.new('RGB',(left+6*(side+gap),top+2*(side+56)),PAPER)
    d=ImageDraw.Draw(out)
    d.text((12,8),'FLUX.2 [klein] 4B · раздельное включение компонент PAG',font=font(30,True),fill=INK)
    for i,arm in enumerate(ARMS):
        x=left+i*(side+gap)
        d.text((x,62),LABELS[arm],font=font(20,True),fill=INK)
    for j,(pid,name) in enumerate([(CAT,'Кот на машине'),(SAW,'Бензопила')]):
        y=top+j*(side+56);d.text((left,y),name,font=font(16),fill=INK)
        for i,arm in enumerate(ARMS):
            with Image.open(base/pid/arm/'original.png') as im:
                out.paste(im.convert('RGB').resize((side,side),Image.Resampling.LANCZOS),(left+i*(side+gap),y+25))
    out.save(base/'finals.jpg',quality=94)


def build(root):
    base=root/'pag_ablation'
    notes=read(HERE/'pag_ablation_findings.json')
    scenes=[]
    for pid,name in [(CAT,'Кот на машине'),(SAW,'Бензопила')]:
        raw=validate(root,pid,base);arms={}
        for arm in ARMS:
            dest=base/pid/arm
            r=raw[arm]
            arms[arm]=dict(name=LABELS[arm],final=image_url(dest/'original.png',True),
                           steps=[image_url(dest/f'preview{i:02}.jpg') for i in range(1,31)],
                           rms=[s['realized_rms'] for s in r['steps']])
        scenes.append(dict(id=pid,name=name,arms=arms,notes=notes[pid]))
    sheet(base)
    payload=dict(scenes=scenes,boats=image_url(base/'boats-attention.jpg'),
                 cat=image_url(base/'cat-attention.jpg'),sheet=image_url(base/'finals.jpg'),
                 discussion=notes['discussion'])
    data=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    before,after=(HERE/'pag_ablation_view.html').read_text().split('<!--DATA-->')
    out=base/'index.html';temp=out.with_suffix('.tmp')
    temp.write_text(before+'<script type="application/json" id="experiment">'+data+'</script>'+after)
    temp.replace(out)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    print(build(parser.parse_args().root))
