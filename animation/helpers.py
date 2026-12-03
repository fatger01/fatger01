from functools import lru_cache
from math import cos, exp, pi, radians, sin, tanh

import numpy as np
from PIL import Image,ImageChops,ImageDraw,ImageFilter,ImageOps

from cast import feet_in_motion,view
from motion import between
from art import IMAGES,stamp
from base_art import BASE,shadow


TAU=2*pi


class Arm:
    def __init__(self,outfit,side):
        image=IMAGES[outfit,side]
        upright=IMAGES["summit",outfit,2]
        if side=="right":upright=ImageOps.mirror(upright)
        self.sign=1 if side=="right" else -1
        self.width=image.width+48
        self.height=image.height
        def mapx(x):return x if self.sign==1 else image.width-1-x
        outline=[(114,88),(120,79),(133,67),(149,67),(149,112),(126,112),(117,106)]
        mask=Image.new("L",image.size)
        ImageDraw.Draw(mask).polygon([(mapx(x),y) for x,y in outline],fill=255)
        mask=mask.filter(ImageFilter.GaussianBlur(.48))
        white=image.getchannel("A")
        limb=image.copy();limb.putalpha(ImageChops.multiply(white,mask.filter(ImageFilter.MaxFilter(5))))
        # Preserve a single intact drawing from face to both planted feet.
        # The far wing rotates behind the near shoulder, exactly as on the model.
        self.body=Image.new("RGBA",(self.width,self.height))
        shoulder=np.flatnonzero(np.asarray(upright.getchannel("A"))[95]>160)
        side_edge=shoulder[-1] if self.sign==1 else shoulder[0]
        body_x=24+mapx(119)-int(side_edge)
        self.body.alpha_composite(upright,(body_x,0))
        self.limb=Image.new("RGBA",self.body.size);self.limb.alpha_composite(limb,(24,0))
        self.pivot=(24+mapx(115),95)
        self.tip=(24+mapx(139),77)

    @lru_cache(maxsize=250)
    def raster(self,quarter):
        angle=quarter/4*self.sign
        image=self.limb.rotate(angle,Image.Resampling.BICUBIC,center=self.pivot)
        image.alpha_composite(self.body)
        return image

    def fingertip(self,angle,x,y,height,tilt):
        a=radians(angle*self.sign)
        px,py=self.pivot
        p,q=self.tip[0]-px,self.tip[1]-py
        tx=px+cos(a)*p+sin(a)*q
        ty=py-sin(a)*p+cos(a)*q
        p=(tx-self.width/2)*height/self.height;q=(ty-self.height)*height/self.height
        b=radians(tilt)
        return np.array((x+cos(b)*p+sin(b)*q,y-sin(b)*p+cos(b)*q))


ARMS=(Arm(3,"right"),Arm(4,"left"))


def envelope(t,a,b,c,d):
    return between(t,a,b)*(1-between(t,c,d))


def spring(t,start,release,amplitude):
    if t<start:return 0.
    if t<release:return amplitude*between(t,start,release)
    u=t-release
    return amplitude*exp(-.73*u)*(cos(5.75*u)+.73/5.75*sin(5.75*u))*(1-between(u,5,6.5))


def painted_bauble():
    factor=4
    bounds=(343,652,381,695)
    image=BASE.crop(bounds)
    w,h=image.size
    mask=Image.new("L",(w*factor,h*factor))
    pen=ImageDraw.Draw(mask)
    def box(x,y,r,b):return ((x-bounds[0])*factor,(y-bounds[1])*factor,(r-bounds[0])*factor,(b-bounds[1])*factor)
    pen.ellipse(box(347.2,662,376,690.5),fill=255)
    pen.rounded_rectangle(box(357.5,656.9,364.7,665),radius=3*factor,fill=255)
    image.putalpha(mask.resize(image.size,Image.Resampling.LANCZOS))
    return image


BAUBLE=painted_bauble()


def draw_curve(frame,points,pigment,width):
    xx,yy=np.array(points).T
    x,y=int(xx.min())-3,int(yy.min())-3
    w=int(xx.max())-x+4;h=int(yy.max())-y+4
    pic=Image.new("RGBA",(w*3,h*3));pen=ImageDraw.Draw(pic)
    pen.line([((px-x)*3,(py-y)*3) for px,py in points],fill=pigment,width=round(width*3),joint="curve")
    frame.alpha_composite(pic.resize((w,h),Image.Resampling.LANCZOS),(x,y))


@lru_cache(maxsize=90)
def warm_bead(level):
    r=10;y,x=np.mgrid[-r:r+1,-r:r+1]
    d=x*x+y*y
    intensity=level/24
    core=np.exp(-(x/2.2)**2-((y-.4)/2.9)**2);halo=np.exp(-d/25.)
    alpha=np.clip((.67*halo*intensity+core*(.91+.18*intensity))*255,0,255)
    rgb=np.stack((170+90*intensity+24*core,72+95*intensity+78*core,
                  25+31*intensity+87*core),axis=-1)
    glass=Image.fromarray(np.uint8(np.clip(np.dstack((rgb,alpha)),0,255)),"RGBA")
    pen=ImageDraw.Draw(glass)
    pen.line((r-1,r-3,r+1,r-3),fill=(116,83,44,210),width=1)
    return glass


def upper(frame,time):
    touch=envelope(time,3.7,6.1,8.0,9.7)
    small=envelope(time,19.3,21.1,21.9,23.8)
    breath=sin(TAU*time/6)
    x=282.0+10*touch+5.4*small+.52*breath;y=764-.75*touch
    tilt=1.1-6.9*touch-4.0*small+.65*breath
    arm=-24+50*touch+39*small
    angle=-.105+spring(time,5.35,7.58,.36)+spring(time,20.65,21.72,.20)
    ox,oy=337.,662.
    bx,by=ox+32*sin(angle),oy+32*cos(angle)
    draw_curve(frame,[(ox,oy),(bx-.6,by-8)],(108,76,36,255),1.18)
    stamp(frame,BAUBLE,bx,by+11.4,26.5,angle*31)
    stamp(frame,ARMS[0].raster(round(arm*4)),x,y,120,tilt)


def lower(frame,time):
    reach=envelope(time,7.7,11.8,18.8,23.65)
    nod=sin(TAU*(time-12.5)/2.5)*envelope(time,12.5,13.35,16.6,17.55)
    x=600.-19*reach;y=923-4.0*reach
    tilt=-1.8+8.1*reach+1.75*nod
    angle=-44+78*reach+5*nod
    h=106.
    hand=ARMS[1].fingertip(angle,x,y,h,tilt)
    spool=np.array((476.,793.))
    control=(spool+hand)/2+np.array((-6.,37-14*reach))
    def cord(u):return (1-u)**2*spool+2*u*(1-u)*control+u*u*hand
    draw_curve(frame,[cord(u) for u in np.linspace(0,1,20)],(70,67,32,250),1.65)
    for j,u in enumerate(np.linspace(.1,.96,6)):
        t2=12.0+j*.23
        power=.22+(.58+.19*cos(TAU*time/5+.9*j))*envelope(time,t2,t2+.5,18.3+j*.07,19.6+j*.12)
        bx,by=cord(u)
        star=warm_bead(round(power*24))
        frame.alpha_composite(star,(round(bx-star.width/2),round(by+3-star.height/2)))
    shadow(frame,x,y,78,17,63)
    body=ARMS[1].raster(round(angle*4))
    move=envelope(time,7.65,8.25,10.9,11.8)+envelope(time,18.8,19.6,22.7,23.65)
    body=feet_in_motion(body,time*.8,move*.85)
    stamp(frame,body,x,y-.52*(1-cos(TAU*1.6*time))*move,h,tilt)


def courier(frame,time):
    a=TAU*time/30
    x=305+150*sin(a);y=1053+23*cos(a)
    facing=tanh(2.8*cos(a))/tanh(2.8)
    stride=time*.90; amount=.32+.68*abs(cos(a))
    tilt=1.35*amount*sin(TAU*stride);bounce=-.72*amount*(1-cos(2*TAU*stride))
    shadow(frame,x,y,107,24)
    stamp(frame,feet_in_motion(view(0,77*facing),stride,amount),x,y+bounce,122,tilt)
    stamp(frame,IMAGES["gift",],x+30*facing,y-22+bounce,47,tilt)
