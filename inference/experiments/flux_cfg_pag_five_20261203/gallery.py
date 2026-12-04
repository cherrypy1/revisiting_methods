"""Assemble the five original CFG/PAG pairs and record auditable source metadata."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from flux_repr_pilot import write_json

HERE = Path(__file__).resolve().parent
CODE = Path('/home/assergievskii/inference_flux_repr')
SOURCE = Path('/home/assergievskii/inference_flux_individual/outputs/flux_dpg100_individual_20261005')
OUTPUT = CODE / 'outputs' / HERE.name
PROMPTS = CODE / 'experiments/sana_dpg100_20261001/prompts.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def wrap(text, font, width):
    lines = []
    for word in text.split():
        if not lines or font.getlength(lines[-1] + ' ' + word) > width:
            lines.append(word)
        else:
            lines[-1] += ' ' + word
    return lines

def main():
    font = lambda size, bold=False: ImageFont.truetype('DejaVuSans' + ('-Bold' if bold else '') + '.ttf', size)
    body, label, title = font(22), font(24, True), font(32, True)
    cases = json.loads((HERE/'cases.json').read_text())
    prompts = {p['id']:p['text'] for p in json.loads(PROMPTS.read_text())['prompts']}
    heights = []
    for case in cases:
        pid = case['id']
        case.update(text=prompts[pid], sources={})
        for method in ('cfg','pag'):
            src = SOURCE/method/'current'
            run = json.loads((src/'run.json').read_text())
            assert run['seed']==0 and run['prompt_manifest_sha256']==sha(PROMPTS)
            score = json.loads((src/'scores'/f'{pid}.json').read_text())
            assert score['id']==pid and all(w in case['text'] for w in case['words'])
            path = src/'images'/f'{pid}.png'
            case['sources'][method] = dict(path=str(path), sha256=sha(path), dpg=score['dpg'], settings=run['settings'], pipeline=run['pipeline'], model_path=run['model_path'])
        heights.append(max(366, 66+len(wrap(case['text'],body,608))*28,100+len(wrap(case['note'],body,290))*28))
    canvas=Image.new('RGB',(1690,108+sum(heights)),'white')
    d=ImageDraw.Draw(canvas)
    d.text((16,8),'FLUX.2 [klein] 4B   /   CFG and PAG',font=title,fill='#172c37')
    for x,s in [(16,'DPG prompt'),(644,'CFG   w=7'),(1008,'PAG   w=4.5, p=1.5'),(1373,'Observation')]:
        d.text((x,65),s,font=label,fill='#254754')
    y=108
    for case,h in zip(cases,heights):
        d.line((0,y,1690,y),fill='#b9ccce',width=2)
        d.text((16,y+12),case['id'],font=label,fill='black')
        d.multiline_text((16,y+55),'\n'.join(wrap(case['text'],body,608)),font=body,spacing=5,fill='black')
        scores=[]
        for i,m in enumerate(('cfg','pag')):
            s=case['sources'][m]
            with Image.open(s['path']) as im:
                canvas.paste(im.convert('RGB').resize((352,352),Image.Resampling.LANCZOS),(644+i*364,y+7))
            scores.append(f"{s['dpg']:.2f}")
        d.text((1373,y+14),'DPG  '+' / '.join(scores),font=label,fill='black')
        d.multiline_text((1373,y+63),'\n'.join(wrap(case['note'],body,290)),font=body,fill='black',spacing=5)
        y+=h
    OUTPUT.mkdir(parents=True,exist_ok=True)
    canvas.save(OUTPUT/'pairs.jpg',quality=92)
    write_json(OUTPUT/'manifest.json',cases)
if __name__=='__main__':main()
