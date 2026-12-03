"""Continuous tracks and the projected positions on the carousel."""
from bisect import bisect_right
from dataclasses import dataclass
from math import floor, pi, sin
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline, PchipInterpolator
from art import smooth
from base_art import COLUMN_FRONT

def mix(a,b,u):
    return a+(b-a)*u


def between(t,a,b):
    return smooth((t-a)/(b-a))


@dataclass(frozen=True)
class Motion:
    x: float
    y: float
    tangent: tuple
    speed: float
    arc: float
    clock: float
    phase: str
    progress: float


class Circuit:
    def __init__(self):
        # The position and the speed are both continuous through the join.
        keys=np.array([
            (0,1155,289),(.65,1120,282),(1.72,1065,323),(3.48,928,452),
            (5.65,686,578),(7.70,438,648),(8.98,278,677),(10.10,145,694),
            (10.67,112,710),(11.35,102,748),(12.27,120,814),(13.62,201,889),
            (15.35,361,930),(17.00,520,935),(18.60,685,918),(20.20,852,866),
            (21.59,990,806),(22.55,1069,775),(23.90,1102,692),(25.43,1137,588),
            (27.06,1181,476),(28.26,1207,381),(29.15,1199,315),
            (29.57,1187,290),(30,1155,289),
        ])
        parameters=np.r_[0,np.cumsum(np.linalg.norm(np.diff(keys[:,1:],axis=0),axis=1))]
        self.shape=CubicSpline(parameters,keys[:,1:],bc_type="periodic",axis=0)
        samples=np.linspace(0,parameters[-1],6145)
        xy=self.shape(samples)
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        self.length=arc[-1]
        distances=np.interp(parameters,samples,arc)
        self.parameter=PchipInterpolator(arc,samples)
        times=keys[:,0]
        self.distance=PchipInterpolator(np.r_[times[:-1]-30,times,times[1:]+30],
                                       np.r_[distances[:-1]-self.length,distances,distances[1:]+self.length])
        self.velocity=self.distance.derivative()
        self.derivative=self.shape.derivative()
        self.phase_times=[0,.65,10.10,11.35,22.55,29.15,30]
        self.names=["launch","slide","runout","walk","stairs","crest"]
        self.cycles=round(self.length/89)

    def sample(self,penguin,time):
        clock=(time+penguin.offset)%30
        arc=float(self.distance(clock))
        parameter=float(self.parameter(arc))
        x,y=self.shape(parameter)
        dx,dy=self.derivative(parameter)
        tangent_length=(dx*dx+dy*dy)**.5
        lane=penguin.lane*mix(.64,1,smooth((y-270)/650))
        i=bisect_right(self.phase_times,clock)-1
        start,end=self.phase_times[i:i+2]
        return Motion(x+.30*lane,y+lane,(dx/tangent_length,dy/tangent_length),
                      float(self.velocity(clock)),arc,clock,self.names[i],(clock-start)/(end-start))


ROUTE=Circuit()


def travel_fraction(u,ramp=.18):
    u=min(1,max(0,u))
    if u<ramp:
        return .5*(u-ramp/pi*sin(pi*u/ramp))/(1-ramp)
    if u>1-ramp:
        return 1-travel_fraction(1-u,ramp)
    return (u-.5*ramp)/(1-ramp)


@dataclass(frozen=True)
class Mount:
    angle: float
    depth: float
    x: float
    floor: float
    foot: float
    height: float
    saddle_x: float
    saddle_y: float


def gold_pole(frame,x,top,bottom):
    left=floor(x)-3
    start=floor(top)
    h=max(1,int(np.ceil(bottom))-start)
    xx=np.arange(left,left+7)+.5-x
    yy=np.arange(start,start+h)+.5
    cover=np.clip(2.45-abs(xx),0,1)
    edge=np.minimum(np.clip(yy-top+.5,0,1),np.clip(bottom-yy+.5,0,1))
    shade=np.exp(-((xx+.55)/.88)**2)
    pixels=np.empty((h,7,4),dtype="uint8")
    for i,(dark,bright) in enumerate(((140,255),(73,198),(28,87))):
        pixels[...,i]=dark+(bright-dark)*shade
    pixels[...,3]=255*edge[:,None]*cover
    frame.alpha_composite(Image.fromarray(pixels,"RGBA"),(left,start))

