"""Draw an exact step path from the E4 timing intervals and compare to the raw CTC paths."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .e4_maps import OUT as D, FONT
Q=D/'gap-review'
R=D/'alignment-v2'
def read(p):return json.loads(p.read_text())

def render():
    names=read(R/'map-ids.json')
    gaps=read(Q/'gaps.json')['gaps']
    targets={r['clip_id']:r for r in read(D/'sentence-ctc.json')['rows']}
    def font(size):return ImageFont.truetype(FONT,size)
    data=np.load(R/'review-maps.npz')
    for name in ('FINA_01554','AGRI_02259'):
        key=next(k for k in names if k.endswith(name))
        i=str(names.index(key))
        mel,scores=[data[i+k] for k in ('mel','scores')]
        ends=targets[key]['ctc_ends_samples']
        pauses=gaps[key]
        w=1272
        tile=Image.new('RGB',(1344,864),'#f1f5f8')
        draw=ImageDraw.Draw(tile)
        draw.text((36,17),name+'    /    E4 timing targets',font=font(27),fill='#132c46')
        draw.text((36,58),'Gold = phoneme target     Cyan = acoustic score     Shaded = pause with no position target',font=font(19),fill='#354f66')
        def col(t):return 36+round(t*w/ends[-1])
        def band(grid,y,h,base,scales):
            rgb=np.array(base)+np.clip(grid,0,1)[...,None]*np.array(scales)
            tile.paste(Image.fromarray(rgb.astype('uint8')).resize((w,h),Image.Resampling.NEAREST),(36,y))
        for y,label,adjust in [(127,'Before   /   Pauses assigned to sounds',False),(430,'After   /   Pauses left open',True)]:
            draw.text((36,y-33),label,font=font(21),fill='#193852')
            band(np.sqrt(scores),y,246,[9,26,43],[46,214,185])
            for a,b in pauses:
                draw.rectangle((col(a),y,col(b)-1,y+245),fill='#31485d' if adjust else '#233748')
            for j,(a,b) in enumerate(zip([0]+ends[:-1],ends,strict=True)):
                row=y+round((j+.5)*246/len(ends))
                supports=[(a,b)]
                if adjust:
                    for u,v in pauses:
                        supports=[(l,h) for lo,hi in supports for l,h in ((lo,min(u,hi)),(max(v,lo),hi)) if l<h]
                for lo,hi in supports:draw.line((col(lo),row,col(hi)-1,row),fill='#ffd469',width=3)
                if j<len(ends)-1 and (not adjust or not any(u<=b<=v for u,v in pauses)):
                    draw.line((col(b),row,col(b),y+round((j+1.5)*246/len(ends))),fill='#ffd469')
        band((mel[::-1]+1.55)/3.1,680,116,[9,26,43],[196,198,193])
        for a,b in pauses:
            for t in (a,b):draw.line((col(t),680,col(t),796),fill='#1c9897',width=2)
            draw.text((col(a),800),f'{a/24000:.2f}–{b/24000:.2f} s',fill='#145965',font=font(17))
        draw.text((36,832),'Time runs left to right. Original audio and codec frame positions are unchanged.',font=font(17),fill='#506277')
        tile.save(Q/(name+'.png'))
if __name__=='__main__':render()
