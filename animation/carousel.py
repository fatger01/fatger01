from math import cos, floor, pi, sin

import numpy as np
from PIL import ImageOps

from cast import feet_in_motion
from art import IMAGES, gait, register,stamp,turning_image,tween
from motion import COLUMN_FRONT,Mount,between,gold_pole,mix,travel_fraction
from base_art import shadow,source_components


TAU=2*pi
STOP=11.40
DWELL=6.00
STATION=.36
SEAT=TAU/3
ROLL=2*SEAT


def machine(time):
    shift=(time-STOP)/30
    lap=floor(shift)
    clock=(shift-lap)*30
    u=travel_fraction((clock-DWELL)/(30-DWELL),.145)
    return lap,clock,STATION+(lap+u)*ROLL


def mount(angle):
    depth=cos(angle)
    x=205+99*sin(angle)
    floor_y=503+17*depth
    height=85+12*depth
    y=floor_y-9+2.7*sin(2*angle+.46)
    return Mount(angle,depth,x,floor_y,y,height,x-4.1*depth,y-height*.425)


uprights=list(source_components("carousel-standing.webp",12,4))
for n in range(3):
    side,away,back,front=uprights[n*4:n*4+4]
    views=(side,away,back,ImageOps.mirror(away),ImageOps.mirror(side),
           ImageOps.mirror(side),front,side)
    for i,image in enumerate(views):register(("deckwalk",n+1,i),image)
    for station in range(3):
        theta=STATION+station*SEAT
        IMAGES["dockseat",n+1,station]=turning_image(("seat",n+1),theta)
        IMAGES["dockfeet",n+1,station]=turning_image(("deckwalk",n+1),theta)


def deckpoint(a):
    return np.array((205+111*sin(a),505+20*cos(a)))


def person_on_deck(frame,p,x,y,image,h,tilt=0,contact=0):
    if contact>.04:shadow(frame,x,y,h*.61,8,round(44*contact))
    stamp(frame,image,x,y,h,tilt)


def mounted(frame,p,m):
    stamp(frame,turning_image(("seat",p),m.angle),m.saddle_x,m.saddle_y,m.height*.70)


def horse(frame,m):
    gold_pole(frame,m.saddle_x,365+11.5*m.depth,m.floor+1)
    stamp(frame,turning_image(("deer",),m.angle),m.x,m.foot,m.height)


def rider(frame,p,stage):
    kind,data=stage
    if kind=="ride":
        mounted(frame,p,data)
    elif kind=="jump":
        m,station,f=data
        xy=np.array((m.saddle_x,m.saddle_y))*(1-f)+deckpoint(m.angle)*f
        xy[1]-=8.4*sin(pi*f)**2
        h=mix(m.height*.70,57+7*m.depth,f)
        image=tween(("dockseat",p,station),("dockfeet",p,station),f)
        person_on_deck(frame,p,*xy,image,h,2.2*sin(pi*f),f)
    else:
        a,t,walk=data
        xy=deckpoint(a);h=57+7*cos(a)
        cycle=t*1.28+p*.2
        foot=feet_in_motion(turning_image(("deckwalk",p),a),cycle,walk)
        person_on_deck(frame,p,xy[0],xy[1]-.62*walk*(1-cos(2*TAU*cycle)),foot,h,
                       1.2*sin(TAU*cycle)*walk,1)


def seat_change(p,lap,clock,angle,time):
    i=(p-1+lap)%3
    # The horses roll two thirds of a circle; each passenger then walks the
    # remaining third at the single shared stop, so every identity loops exactly.
    start=mount(angle+i*SEAT)
    end=mount(angle+((i+1)%3)*SEAT)
    offset=(.04,.25,.43)[p-1]
    t=clock-offset
    if t<.32:
        return start.depth+.012,("ride",start)
    if t<1.30:
        f=between(t,.32,1.30)
        return start.depth*(1+.08*f)+.014,("jump",(start,p-1,f))
    if t<4.16:
        v=(t-1.30)/(4.16-1.30)
        a=start.angle+SEAT*travel_fraction(v,.20)
        return 1.08*cos(a)+.014,("walk",(a,time,sin(pi*v)**.6))
    if t<5.15:
        f=1-between(t,4.16,5.15)
        return end.depth*(1+.08*f)+.014,("jump",(end,p%3,f))
    return end.depth+.012,("ride",end)


def carousel(frame,time):
    lap,clock,angle=machine(time)
    objects=[]
    for i in range(3):
        m=mount(angle+i*SEAT)
        objects.append((m.depth,"horse",m))
        z,stage=seat_change(i+1,lap,clock,angle,time)
        objects.append((z,"bird",(i+1,stage)))
    objects.append((-.25,"post",None))
    for _,kind,data in sorted(objects,key=lambda item:item[0]):
        if kind=="horse":horse(frame,data)
        elif kind=="bird":rider(frame,*data)
        else:frame.alpha_composite(*COLUMN_FRONT)
    # A fourth penguin at the rail watches the moving seats and takes a few steps.
    phase=TAU*(time-3)/30
    x=143+22*sin(phase);y=549-2*cos(phase)
    stride=.80*time; strength=.20+.54*abs(cos(phase))
    gesture=between(clock,.35,1.35)*(1-between(clock,3.4,4.5))
    shadow(frame,x,y,37,8,52)
    image=gait((8,"right"),stride,strength)
    stamp(frame,image,x,y-.66*strength*(1-cos(2*TAU*stride)),49,1.25*sin(TAU*stride)+4*gesture)
