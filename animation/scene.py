"""Final 30-second Christmas profile scene. All clocks are in seconds."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy import ndimage

from carousel import DWELL,STOP,carousel,machine
from cast import HIDDEN_TURN,POWDER,draw_rider,returning,riding,sample,tracks
from helpers import courier,lower,upper
from scenery import BRANCH,CAROUSEL_BULBS,LIGHT,SNOW,TREE_BULBS,foreground_branches
from art import stamp
from base_art import BASE,RIDERS,body_size
from effects import draw_meteors


OUT=Path(__file__).resolve().parent/"renders"
OUT.mkdir(exist_ok=True)
FPS=30
SIZE=BASE.size


def left_fir():
    bounds=(0,695,97,823)
    arr=np.array(BASE.crop(bounds).convert("RGB"),dtype="float32")
    r,g,b=arr.transpose(2,0,1)
    yy,xx=np.mgrid[:arr.shape[0],:arr.shape[1]]
    limit=np.interp(yy+bounds[1],[695,702,710,719,731,742,751,762,775,787,800,816,823],
                    [0,25,26,48,62,72,66,79,84,70,78,77,59])
    core=(xx<limit+3)&((g<103)|((r-b>7)&(g<140)))&(yy>6)
    fill=ndimage.binary_closing(core,iterations=2)
    support=core.copy()
    for offset in range(1,10):support[:-offset]|=fill[offset:]
    active=(core|((xx<limit)&support&(r<213)&(g<174))) 
    active=ndimage.binary_fill_holes(active)
    return bounds,Image.fromarray(active.astype("uint8")*255).filter(ImageFilter.GaussianBlur(.48))


FIR_BOX,FIR=left_fir()


def render(time):
    time%=30
    lit=LIGHT.illuminate(time)
    draw_meteors(lit,time)
    frame=lit.copy()
    SNOW.draw(frame,time,0)
    carousel(frame,time)
    SNOW.draw(frame,time,1)
    positions=sorted(((a,sample(a,time)) for a in RIDERS),key=lambda v:v[1].y)
    tracks(frame,positions,time)
    POWDER.draw(frame,time)
    front=[]
    for actor,motion in positions:
        if motion.clock<12.83 or motion.clock>=29.15:
            draw_rider(frame,actor,motion)
        else:
            front.append((motion.y,"road",(actor,motion)))
    foreground_branches(frame,lit)
    frame.paste(lit.crop(FIR_BOX),FIR_BOX[:2],FIR)
    front.extend(((764,"upper",None),(921,"lower",None)))
    for _,kind,data in sorted(front,key=lambda v:v[0]):
        if kind=="road":draw_rider(frame,*data)
        elif kind=="upper":upper(frame,time)
        else:lower(frame,time)
    courier(frame,time)
    SNOW.draw(frame,time,2)
    return frame.convert("RGB")


def verify():
    mask=np.asarray(BRANCH,dtype="float32")/255
    for actor in RIDERS:
        t=HIDDEN_TURN-actor.offset
        m=sample(actor,t)
        for name,build in (("belly",riding),("on feet",returning)):
            layer=Image.new("RGBA",SIZE)
            image,ratio,rotation,bob=build(actor,m)
            stamp(layer,image,m.x,m.y+bob,body_size(m.y)*actor.size*ratio,rotation)
            alpha=np.asarray(layer.getchannel("A"),dtype="float32")/255
            visible=float(np.sum(alpha*(1-mask)))
            print(f"actor {actor.outfit} {name}: {visible:.2f} exposed pixels at the pose change",flush=True)
            assert visible<.5,(actor.outfit,name,visible)
        series=np.array([(m.x,m.y) for m in (sample(actor,i/60) for i in range(1801))])
        assert np.max(np.linalg.norm(np.diff(series,axis=0),axis=1))<3.5
        assert np.linalg.norm(series[0]-series[-1])<1.e-8
    angles=np.array([machine(t)[2] for t in np.arange(0,30,1/30)])
    still=np.abs(np.diff(angles))<1.e-9
    stops=np.where(still[1:]&~still[:-1])[0]
    assert len(stops)==1
    print("Single stop",STOP,"for",DWELL,"seconds; tree bulbs",len(TREE_BULBS),
          "carousel bulbs",len(CAROUSEL_BULBS),flush=True)
    assert render(0).tobytes()==render(30).tobytes()


def review():
    times=(0,6.9,7.17,11.5,13.25,15.4,17.2,22.75,27.77)
    for i,t in enumerate(times):
        render(t).save(OUT/f"full-{i}.jpg",quality=95)
    for number,start,span,box in ((3,26.85,2.0,(394,450,691,690)),
                                  (4,6.05,2.3,(18,606,378,942))):
        cx,cy=230,187 if number==3 else 212
        sheet=Image.new("RGB",(cx*4,cy*2))
        for i,t in enumerate(np.linspace(start,start+span,8)):
            crop=render(t).crop(box).resize((cx,cy),Image.Resampling.LANCZOS)
            sheet.paste(crop,((i%4)*cx,(i//4)*cy))
        sheet.save(OUT/f"fixed-{number}.jpg",quality=95)


def encode():
    cmd=["ffmpeg","-hide_banner","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1292x1218","-r","30","-i","-","-an","-c:v","libx264","-threads","4",
         "-preset","fast","-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"master.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        for i in range(900):
            process.stdin.write(render(i/FPS).tobytes())
            if i%150==0:print(f"Rendered {i/FPS:g}/30 s",flush=True)
        process.stdin.close()
        if process.wait():raise RuntimeError("Master encode failed")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--verify",action="store_true")
    p.add_argument("--review",action="store_true")
    args=p.parse_args()
    if args.verify:verify()
    elif args.review:review()
    else:encode()
