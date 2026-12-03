from functools import lru_cache
from math import pi,sin
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TAU = 2*pi


METEORS = (
    (6.35, 1.03, (537.,21.), (771.,132.), 78., 1.0),
    (22.35, .88, (923.,18.), (760.,105.), 58., .77),
)


def draw_meteors(frame,time):
    for when,duration,start,end,length,brightness in METEORS:
        u=(time-when)/duration
        if not 0<u<1:
            continue
        scale=3
        start,end=np.array(start),np.array(end)
        line=end-start
        unit=line/np.linalg.norm(line)
        head=start+line*(u*.87+u*u*.13)
        trail=length*min(1,u/.22)
        tail=head-unit*trail
        x0=int(min(head[0],tail[0])-7); y0=int(min(head[1],tail[1])-7)
        x1=int(max(head[0],tail[0])+9); y1=int(max(head[1],tail[1])+9)
        dest=(x1-x0,y1-y0)
        glow=Image.new("RGBA",(dest[0]*scale,dest[1]*scale))
        draw=ImageDraw.Draw(glow)
        alpha=brightness*min(1,u/.16,(1-u)/.32)
        alpha=alpha*alpha*(3-2*alpha)
        for j in range(22):
            a=(head-unit*trail*(1-j/22)-[x0,y0])*scale
            b=(head-unit*trail*(1-(j+1)/22)-[x0,y0])*scale
            draw.line((tuple(a),tuple(b)),fill=(196+int(j*1.8),217+int(j*1.4),255,
                                               round(220*alpha*((j+1)/22)**1.3)),
                      width=max(1,round(scale*(.32+.88*j/21))))
        h=(head-[x0,y0])*scale
        rad=scale*1.65
        draw.ellipse((h[0]-rad,h[1]-rad,h[0]+rad,h[1]+rad),fill=(250,248,232,round(241*alpha)))
        soft=glow.filter(ImageFilter.GaussianBlur(scale*1.55))
        soft.alpha_composite(glow)
        frame.alpha_composite(soft.resize(dest,Image.Resampling.LANCZOS),(x0,y0))


@lru_cache(maxsize=320)
def puff_stamp(width,height,opacity,seed):
    y,x=np.ogrid[-1:1:complex(0,height),-1:1:complex(0,width)]
    density=np.exp(-3.3*(x*x+y*y))
    density+=.54*np.exp(-8*((x-.37)**2+(y+.16+.14*sin(seed))**2))
    density+=.39*np.exp(-9*((x+.38)**2+(y-.12)**2))
    cloud=Image.new("RGBA",(width,height),(233,222+seed%8,252,0))
    cloud.putalpha(Image.fromarray(np.minimum(255,density*opacity).astype("uint8")))
    return cloud


class PowderWake:
    def __init__(self, actors, sample, scale_at, slide_start, stand_time, pressure=None):
        rng=np.random.default_rng(713420)
        records=[]
        self.actors=actors
        self.sample=sample
        self.scale_at=scale_at
        self.slide_start=slide_start
        self.stand_time=stand_time
        for i,actor in enumerate(actors):
            for mist,rate in ((0,69),(1,17)):
                elapsed=slide_start+rng.uniform(.04,.17)
                while elapsed < stand_time-.10:
                    t=(elapsed-actor.offset)%30
                    m=sample(actor,t)
                    pressure_factor=pressure(actor,m) if pressure else 1.
                    speed=m.speed
                    scale=scale_at(m.y)*actor.size/98
                    # Snow starts at the rear contact patch, follows the old position
                    # on the slope and then settles under gravity.
                    dx,dy=m.tangent
                    nx,ny=-dy,dx
                    brake=max(0,1-(stand_time-elapsed)/1.8)
                    tail=(33+rng.uniform(-11,17))*scale
                    rim=rng.uniform(-1.8,2.3)*scale
                    px=m.x-dx*tail+nx*rim
                    py=m.y-dy*tail+ny*rim-6.5*scale
                    life=rng.uniform(.49,.95) if mist else rng.uniform(.41,.83)
                    lift=(rng.uniform(25,58) if mist else rng.uniform(39,99))*(1+brake*.52)*scale
                    kick=(.17*speed+rng.uniform(3,31))*(1+brake*.38)*pressure_factor**.42
                    lift*=pressure_factor**.40
                    vx=-dx*kick+nx*lift+rng.uniform(-7,12)*scale
                    vy=-dy*kick+ny*lift
                    radius=(rng.uniform(5,11) if mist else rng.uniform(.85,2.50))*scale
                    alpha=rng.uniform(34,66) if mist else rng.uniform(130,245)
                    records.append((t,life,px,py,vx,vy,radius,alpha,mist,int(rng.integers(0,6))))
                    elapsed+=rng.uniform(.73,1.27)/(rate*pressure_factor)
        self.data=np.array(records)

    def draw(self,frame,time):
        grains=Image.new("RGBA",frame.size)
        brush=ImageDraw.Draw(grains)
        age=(time-self.data[:,0])%30
        active=np.flatnonzero(age<self.data[:,1])
        for i in active:
            _,life,x,y,vx,vy,size,opacity,mist,seed=self.data[i]
            t=age[i]; progress=t/life
            lift=42 if mist else 92
            px=x+vx*t*(1-.20*progress)
            py=y+vy*t+lift*t*t
            fade=min(1,t/.055)*(1-progress)**1.35
            if mist:
                width=max(5,round(size*(1.8+3*progress)))
                height=max(4,round(size*(.73+1.32*progress)))
                sprite=puff_stamp(width,height,round(opacity*fade/2)*2,int(seed))
                frame.alpha_composite(sprite,(round(px-width/2),round(py-height/2)))
            else:
                radius=size*(1-.35*progress)
                a=round(opacity*fade)
                if a>9:
                    tail=(round(px-vx*.018),round(py-(vy+2*lift*t)*.018))
                    if radius>1.45:
                        brush.line((tail[0],tail[1]+2,round(px),round(py)+2),
                                   fill=(141,139,186,round(a*.47)),width=max(1,round(2*radius)))
                    brush.line((*tail,round(px),round(py)),fill=(255,244,253,a),width=max(1,round(2*radius)))
        frame.alpha_composite(grains)

