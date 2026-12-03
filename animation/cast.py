from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, degrees, floor, pi, sin

import numpy as np
from PIL import Image,ImageOps

from base_art import RIDERS, body_size, shadow, source_components
from art import (IMAGES,PALETTES,gait,glide,premultiplied,register,resample,
                         smooth,stamp,tween,unpremultiply,wardrobe)
from motion import ROUTE,Motion,between,mix
from effects import PowderWake


TAU=2*pi


@dataclass(frozen=True)
class Style:
    amount:float
    start:float
    peak:float
    end:float
    drift:float
    bank:float
    wing:float
    feet:float
    spray:float
    stride:float


# Clock offset, accent window, carve, body bank, flipper, feet, powder, stride.
STYLES=[
    Style(.23,1.5,3.3,5.3, 8,  4.2, 1.0,.1,.34,1.02),
    Style(.12,2.2,4.5,6.8,19,  8.6, .5,.2,.97,.96),
    Style(-.46,3.,5.25,7.4,-5, -4.1,-.3,.2,.78,.92),
    Style(.27,2.3,4.25,6.4,-11,-4.7,.4,1.,.29,1.06),
    Style(-.13,1.9,3.85,6.3,-17,-6.7,.8,.3,.65,.96),
    Style(-.28,3.7,5.75,7.5,12,  6.1,-1.,.2,1.28,1.04),
    Style(.38,1.55,3.9,6.3,-14,-4.6,.3,.5,.23,1.00),
    Style(.08,2.2,4.7,7.35,11,  6.0,.6,.4,.67,.94),
]


def accent(q,start,peak,end):
    if q<=start or q>=end:return 0.
    return between(q,start,peak) if q<=peak else 1-between(q,peak,end)


def emphasis(style,t):
    return accent(t,style.start,style.peak,style.end)


def position(actor,raw):
    t=raw%30
    s=STYLES[actor.outfit]
    a=emphasis(s,t)
    clock=t+s.amount*a
    arc=float(ROUTE.distance(clock))
    parameter=float(ROUTE.parameter(arc))
    x,y=ROUTE.shape(parameter)
    dx,dy=ROUTE.derivative(parameter)
    norm=(dx*dx+dy*dy)**.5
    lane=actor.lane*mix(.64,1,smooth((y-270)/650))
    bend=s.drift*a
    if actor.outfit in (1,7):
        bend*=cos((t-s.peak)*1.03)
    return np.array((x+.30*lane-dy/norm*bend,y+lane+dx/norm*bend)),arc,clock


def sample(actor,time):
    raw=time+actor.offset
    xy,arc,clock=position(actor,raw)
    delta=(position(actor,raw+.003)[0]-position(actor,raw-.003)[0])/.006
    speed=float(np.linalg.norm(delta));v=delta/speed
    i=int(np.searchsorted(ROUTE.phase_times,clock,side="right"))-1
    start,end=ROUTE.phase_times[i:i+2]
    return Motion(*xy,tuple(v),speed,arc,clock,ROUTE.names[i],(clock-start)/(end-start))


HIDDEN_TURN=7.77


def pressure(actor,m):
    s=STYLES[actor.outfit]
    return .79+s.spray*emphasis(s,m.clock)


POWDER=PowderWake(RIDERS,sample,body_size,.78,HIDDEN_TURN,pressure)


# Original standing turntable. The supplied angles actually face screen-left.
# Use the very same front drawing on both sides of the central front-facing pose.
turns=list(source_components("walking-turn.webp",12,4))
launch_art=list(source_components("summit-turn.webp",15,5))
for outfit,(family,hue) in enumerate(PALETTES):
    for i in range(4):
        original=wardrobe(turns[family*4+i],family,hue)
        register(("roadview",outfit,-i),original)
        if i:register(("roadview",outfit,i),ImageOps.mirror(original))
    for i in range(5):
        image=wardrobe(launch_art[family*5+i],family,hue)
        register(("summit",outfit,i),image)
        if i in (1,2):register(("summit",outfit,-i),ImageOps.mirror(image))


def view(outfit,yaw):
    value=float(np.clip(yaw/26,-3,3))
    index=floor(value)
    if index==3:return IMAGES["roadview",outfit,3]
    return tween(("roadview",outfit,index),("roadview",outfit,index+1),value-index)


@lru_cache(maxsize=256)
def mesh(h,w):
    yy,xx=np.mgrid[:h,:w].astype("float32")
    return yy,xx,yy/h,xx/w


def feet_in_motion(image,stride,amount):
    if amount<.015:return image
    h,w=image.height,image.width
    yy,xx,v,u=mesh(h,w)
    lower=np.clip((v-.71)/.19,0,1)
    legs=(np.exp(-((u-.33)/.159)**2)-np.exp(-((u-.67)/.159)**2))*lower
    d=stride*TAU
    sx=w*.063*cos(d)*legs*amount
    sy=h*.044*sin(d)*legs*amount
    # Everything above the belly, including both eyes and the bill, is untouched.
    y0=int(h*.70)
    bottom=resample(premultiplied(image),yy[y0:]-sy[y0:],xx[y0:]-sx[y0:])
    result=image.copy()
    result.paste(unpremultiply(bottom),(0,y0))
    return result


def riding(actor,m):
    s=STYLES[actor.outfit]
    a=emphasis(s,m.clock)
    weight=a if actor.outfit not in (3,7) else a*(.58+.42*cos(3.4*(m.clock-s.peak)))
    speed=(1.04,.90,.78,1.20,.89,.98,1.09,.86)[actor.outfit]
    image=glide(actor.outfit,m.clock*speed+.14*actor.outfit)
    if weight>.014:
        h,w=image.height,image.width
        yy,xx,v,u=mesh(h,w)
        wing=np.exp(-((u-.47)/.19)**2-((v-.74)/.17)**2)*np.clip((u-.24)/.13,0,1)
        foot=np.exp(-((u-.87)/.14)**2-((v-.57)/.21)**2)
        shift=weight*(s.wing*h*.063*wing+s.feet*h*.118*foot)
        image=unpremultiply(resample(premultiplied(image),yy+shift,xx-weight*s.wing*w*.030*wing))
    dx,dy=m.tangent
    bank=np.clip(degrees(atan2(dy,-dx))*.74,-6,36)
    return image,.81,bank+s.bank*weight,-a*.7


def returning(actor,m):
    s=STYLES[actor.outfit]
    cycles=round(ROUTE.cycles*s.stride)
    stride=m.arc/ROUTE.length*cycles+actor.outfit*.13
    d=stride*TAU
    # The belly -> feet edit occurs only in the completely opaque tree interior.
    # After emerging, the face turns through four separately painted viewpoints.
    yaw=-77+154*between(m.clock,9.96,13.63)
    image=view(actor.outfit,yaw)
    amount=.88
    if m.clock>21.58:
        amount*=1-between(m.clock,21.58,22.15)
        frames=((21.58,("roadview",actor.outfit,3)),(21.87,("summit",actor.outfit,-2)),
                (22.23,("summit",actor.outfit,-1)),(22.55,(actor.outfit,"climb")))
        for (a,left),(b,right) in zip(frames,frames[1:]):
            if m.clock<=b:
                image=tween(left,right,between(m.clock,a,b))
                break
    image=feet_in_motion(image,stride,amount)
    return image,1,1.45*sin(d)*amount-2.1*between(m.clock,21.92,22.55),-.82*(1-cos(2*d))*amount


def pose(actor,m):
    if .99<=m.clock<HIDDEN_TURN:return riding(actor,m)
    if HIDDEN_TURN<=m.clock<22.55:return returning(actor,m)
    if 22.55<=m.clock<28.54:
        stride=m.arc/ROUTE.length*round(ROUTE.cycles*STYLES[actor.outfit].stride)+actor.outfit*.13
        amplitude=between(m.clock,22.55,22.97)*(1-between(m.clock,28.12,28.54))
        return (gait((actor.outfit,"climb"),stride,amplitude),1,
                -2.1+1.5*sin(TAU*stride)*amplitude,-.88*(1-cos(2*TAU*stride))*amplitude)
    q=m.clock if m.clock>=28.54 else m.clock+30
    key=lambda n:("summit",actor.outfit,n)
    frames=((28.54,(actor.outfit,"climb"),1.,-2.1),(28.98,key(-1),1.,0.),
            (29.28,key(0),1.,0.),(29.63,key(1),1.,0.),(29.97,key(2),1.,0.),
            (30.30,key(3),.90,0.),(30.72,key(4),.81,0.),(30.99,(actor.outfit,"belly"),.81,0.))
    for (t1,l,h1,al),(t2,r,h2,ar) in zip(frames,frames[1:]):
        if q<=t2:
            f=between(q,t1,t2)
            dx,dy=m.tangent
            bank=float(np.clip(degrees(atan2(dy,-dx))*.74,-6,36))
            return tween(l,r,f),mix(h1,h2,f),mix(al,ar,f)+bank*between(q,30.33,30.92),0
    raise ValueError(q)


def draw_rider(frame,actor,m):
    image,ratio,angle,bob=pose(actor,m)
    size=body_size(m.y)*actor.size
    footprint=mix(.78,1.23,min(1,max(0,(1-ratio)/.19)))
    shadow(frame,m.x,m.y,size*footprint,size*.19,75)
    floor_y=m.y+bob
    if HIDDEN_TURN<=m.clock<=28.54:
        # Register the painted bottom of the supporting foot to the snow.
        # The transparent padding, raised foot and body tilt vary by pose.
        alpha=np.asarray(image.getchannel("A"))
        start=int(image.height*.82)
        yy,xx=np.nonzero(alpha[start:]>90)
        if len(yy):
            a=angle*pi/180
            rel=(np.cos(a)*(yy+start+1-image.height)-np.sin(a)*(xx-image.width/2))*size/image.height
            floor_y=m.y-float(rel.max())+bob*.14
    stamp(frame,image,m.x,floor_y,size*ratio,angle)


def tracks(frame,positions,time):
    from PIL import ImageDraw
    layer=Image.new("RGBA",frame.size)
    draw=ImageDraw.Draw(layer)
    for actor,m in positions:
        if not .9<m.clock<HIDDEN_TURN+.7:continue
        line=[]
        for age in np.linspace(.83,.04,13):
            prev=sample(actor,time-age)
            if .72<prev.clock<HIDDEN_TURN:
                dx,dy=prev.tangent
                line.append((prev.x-dx*16,prev.y-dy*16+1))
        for j,(a,b) in enumerate(zip(line,line[1:])):
            opacity=round(8+23*(j+1)/len(line))
            draw.line((a,b),fill=(141,144,198,opacity),width=3)
            draw.line((a[0],a[1]+2,b[0],b[1]+2),fill=(251,239,254,opacity),width=2)
    frame.alpha_composite(layer)
