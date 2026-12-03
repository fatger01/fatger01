"""Foreground matte, practical Christmas lamps and three depth planes of snow."""
from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree

from base_art import BASE


TAU=2*pi


def branch_mask():
    # This tracing only supplies hard seeds. The photograph-like texture of the
    # actual needles and snow caps determines the intervening boundary pixels.
    guide=np.array([
        (294,436,443),(310,418,464),(329,405,480),(345,395,480),
        (357,392,496),(374,379,507),(385,395,490),(401,370,503),
        (415,355,500),(424,372,529),(437,369,535),(446,371,518),
        (461,348,526),(477,360,525),(488,340,525),(501,328,548),
        (513,344,546),(523,335,530),(537,318,517),(550,305,530),
        (562,316,515),(577,299,514),(587,315,504),(601,296,517),
        (609,307,513),(621,287,531),(631,288,545),(644,272,552),
        (652,290,555),(665,264,568),(673,267,569),(684,245,581),
        (697,225,579),(707,223,581),(717,240,595),(730,217,602),
        (746,195,615),(759,181,630),(772,203,608),(785,193,634),
        (801,177,642),(813,199,629),(830,165,638),(844,156,631),
        (858,172,618),(874,190,597),(883,227,586)
    ])
    left=list(zip(guide[:,1],guide[:,0]))
    right=list(zip(guide[::-1,2],guide[::-1,0]))
    rough=Image.new("L",BASE.size)
    ImageDraw.Draw(rough).polygon(left+right,fill=255)
    bounds=(125,265,676,909)
    coarse=np.array(rough.crop(bounds))>0
    signed=ndimage.distance_transform_edt(coarse)-ndimage.distance_transform_edt(~coarse)
    y,x=np.mgrid[:coarse.shape[0],:coarse.shape[1]]
    rgb=np.asarray(BASE.crop(bounds).convert("RGB"),dtype="float32")
    r,g,b=rgb.transpose(2,0,1)
    features=np.stack((r*.46+g*.38+b*.16,(r-b)*1.13,(g-b)*.93,x*.43,y*.48),axis=-1)
    uncertain=np.abs(signed)<17
    # Compare only with examples from the same side of the same nearby branch.
    fg=(signed>=17)&(signed<54)
    bg=(signed<=-17)&(signed>-54)
    def distances(samples):
        values=features[samples][::2]
        d,_=cKDTree(values).query(features[uncertain],k=6,workers=2)
        return d.mean(axis=1)
    f,bg_distance=distances(fg),distances(bg)
    score=(bg_distance-f)/(np.minimum(bg_distance,f)+8)+signed[uncertain]*.013
    index=np.full(coarse.shape,-1,dtype="int32")
    n=int(uncertain.sum()); index[uncertain]=np.arange(n)
    fg_cost=24+np.minimum(260,np.maximum(-score,0)*78)
    bg_cost=24+np.minimum(260,np.maximum(score,0)*78)
    # Exact s/t cut with strong connections within similarly coloured pixels.
    yy,xx=np.nonzero(uncertain)
    rows=[];cols=[];weights=[]
    for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
        ny,nx=yy+dy,xx+dx
        color=np.linalg.norm(features[ny,nx,:3]-features[yy,xx,:3],axis=1)
        edge=3.5+47*np.exp(-(color/20.)**2)
        near=index[ny,nx]
        is_free=near>=0
        rows.extend(index[yy[is_free],xx[is_free]]); cols.extend(near[is_free]); weights.extend(edge[is_free])
        outside=~is_free
        bg_cost+=np.where(outside & coarse[ny,nx],edge,0)
        fg_cost+=np.where(outside & ~coarse[ny,nx],edge,0)
    nodes=np.arange(n)
    rows.extend([n]*n);cols.extend(nodes);weights.extend(bg_cost)
    rows.extend(nodes);cols.extend([n+1]*n);weights.extend(fg_cost)
    graph=sparse.coo_matrix((np.round(weights).astype("int32"),(rows,cols)),shape=(n+2,n+2)).tocsr()
    flow=maximum_flow(graph,n,n+1)
    residual=(graph-flow.flow).tocsr()
    residual.data[residual.data<=0]=0
    residual.eliminate_zeros()
    reachable=breadth_first_order(residual,n,return_predecessors=False)
    on=np.zeros(n,dtype="bool");on[reachable[reachable<n]]=True
    result=coarse.copy();result[uncertain]=on
    # Track snow can be pink as well as blue. Along the exposed lower boughs
    # preserve snow that actually rests on needles, then clear unsupported
    # pale pixels connected to the open run on either side.
    warm=result&(((r-b)>50)|((g-b>5)&(r-b>22))) 
    support=ndimage.maximum_filter(warm,size=(3,5))
    under=support.copy()
    for shift in range(1,12):
        under[:-shift]|=support[shift:]
    rim=ndimage.distance_transform_edt(result)<11
    open_snow=(r>141)&(b>g+8)&(r-b<39)
    remain=(y+bounds[1]>519)&(y+bounds[1]<759)
    discard=ndimage.binary_propagation(~result,mask=(~result)|(open_snow&~under&rim&remain))
    result&=~discard
    # Subpixel antialiasing only at the final silhouette, not through empty air.
    local=Image.fromarray(result.astype("uint8")*255).filter(ImageFilter.GaussianBlur(.47))
    full=Image.new("L",BASE.size)
    full.paste(local,bounds[:2])
    return full


BRANCH=branch_mask()
BRANCH_BOX=BRANCH.getbbox()
BRANCH_CROP=BRANCH.crop(BRANCH_BOX)


def foreground_branches(frame,lit):
    frame.paste(lit.crop(BRANCH_BOX),BRANCH_BOX[:2],BRANCH_CROP)


def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def bulb_centers():
    # The little white cores, rather than highlights on the red glass ornaments.
    hints=[(423,323),(466,333),(410,349),(449,351),(399,376),(466,374),
           (412,391),(462,398),(490,407),(393,418),(443,416),(488,421),
           (396,433),(456,442),(474,441),(376,456),(511,476),
           (374,489),(433,512),(491,504),(409,535),(444,551),
           (404,565),(433,570),(461,582),(378,585),(338,603),
           (337,628),(366,629),(450,617),(477,623),(510,621),
           (309,648),(359,648),(455,674),(412,690),(379,703),
           (335,705),(278,714),(253,721),(356,735),(477,740),
           (498,757),(526,756),(542,758),(451,781),(363,793),
           (517,796),(433,807),(330,817),(549,814)]
    rgb=np.asarray(BASE.convert("RGB"),dtype="float32")
    r,g,b=rgb.transpose(2,0,1)
    hot=(r>244)&(g>160)&((g-b)>24)
    score=ndimage.gaussian_filter(hot.astype("float32"),1.8)*ndimage.gaussian_filter(g,1)
    out=[]
    for hx,hy in hints:
        radius=8; part=score[hy-radius:hy+radius+1,hx-radius:hx+radius+1]
        yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
        biased=part*np.exp(-(xx*xx+yy*yy)/(2*7**2))
        y,x=np.unravel_index(biased.argmax(),biased.shape)
        x,y=hx+x-radius,hy+y-radius
        if score[y,x]>52 and all((x-q[0])**2+(y-q[1])**2>47 for q in out):
            out.append((int(x),int(y)))
    # Smaller bulbs running around both tiers of the carousel canopy and apron.
    carousel=[]
    for x0,x1,y0,y1 in ((64,345,319,369),(67,342,510,528)):
        local=score[y0:y1,x0:x1]
        ys,xs=np.nonzero((local==ndimage.maximum_filter(local,7))&(local>71))
        for i in np.argsort(-local[ys,xs]):
            x,y=int(xs[i]+x0),int(ys[i]+y0)
            if all((x-q[0])**2+(y-q[1])**2>43 for q in carousel):
                carousel.append((x,y))
    return out,carousel


TREE_BULBS,CAROUSEL_BULBS=bulb_centers()
LANTERNS=[
    ((127,585),(10,14),(.3,4)),((402,878),(22,28),(2.1,3)),
    ((637,870),(15,20),(1.4,4)),((916,726),(19,22),(3.5,3)),
    ((1197,775),(19,24),(4.6,4)),((1140,1069),(38,48),(.8,3)),
]


class HolidayLight:
    def __init__(self):
        self.base=BASE
        rgb=np.asarray(BASE.convert("RGB"),dtype="float32")
        rng=np.random.default_rng(29912)
        self.regions=[]
        def add(bounds,sources):
            x0,y0,x1,y1=bounds
            self.regions.append((bounds,sources))
        for name,centers,radius,bounds in (("tree",TREE_BULBS,20,(223,288,625,846)),
                                           ("carousel",CAROUSEL_BULBS,12,(49,300,359,545))):
            sources=[]
            x0,y0,_,_=bounds
            for i,(x,y) in enumerate(centers):
                yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
                d=xx*xx+yy*yy
                sigma=3.5 if name=="tree" else 2.15
                core=np.exp(-d/(2*sigma*sigma)); glow=np.exp(-d/(2*(sigma*2.65)**2))
                patch=rgb[y-radius:y+radius+1,x-radius:x+radius+1]
                emitted=(np.maximum(patch-np.array([48,33,41]),0)*(.64*core+.37*glow)[...,None]*
                         np.array([.68,1.,1.13]))
                halo=np.array([28,16,3])[None,None,:]*glow[...,None]
                rect=(slice(y-radius-y0,y+radius+1-y0),slice(x-radius-x0,x+radius+1-x0))
                sources.append((name,rect,emitted.astype("float32"),halo.astype("float32"),
                                float(rng.uniform(0,TAU)),i%3,int(y)))
            add(bounds,sources)
        for (x,y),(w,h),(phase,beat) in LANTERNS:
            rx,ry=round(w*2.75),round(h*1.85)
            yy,xx=np.mgrid[-ry:ry+1,-rx:rx+1]
            patch=rgb[y-ry:y+ry+1,x-rx:x+rx+1]
            r,g,b=patch.transpose(2,0,1)
            warm=smooth((r-b-8)/108)*smooth((g-47)/128)
            glass=np.exp(-.72*((xx/w)**4+(yy/h)**4))*warm
            pool=np.exp(-1.5*((xx/(w*1.75))**2+((yy-h*.80)/(h*.58))**2))
            glow=np.exp(-1.23*((xx/(w*1.3))**2+(yy/(h*1.1))**2))
            attenuation=(np.maximum(patch-np.array([70,40,30]),0)*
                         (.39*glass+.105*glow+.095*pool)[...,None]*np.array([.65,1.,1.38]))
            halo=(glow*.48+pool*.72)[...,None]*np.array([23,13,2])
            rect=(slice(None),slice(None))
            add((x-rx,y-ry,x+rx+1,y+ry+1),[("lantern",rect,attenuation.astype("float32"),
                                                halo.astype("float32"),phase,beat,y)])

    def illuminate(self,time):
        frame=self.base.copy()
        stage=time*TAU/30
        for bounds,sources in self.regions:
            data=np.array(frame.crop(bounds).convert("RGB"),dtype="float32")
            for name,rect,emitted,halo,phase,channel,y in sources:
                if name=="tree":
                    strands=(1+cos(5*stage+channel*TAU/3+.004*(y-450)))/2
                    individual=(1+cos(7*stage+phase))/2
                    # A gentle chase also travels up from the helper's test lead.
                    wave=(1+cos(3*stage+(y-335)*.014))/2
                    power=.47*strands+.30*individual+.23*wave
                    power=float(smooth((power-.14)/.70))
                    dim=(1-power)*.96
                elif name=="carousel":
                    power=.5+.5*cos(6*stage+channel*1.1+phase*.32)
                    dim=(1-power)*.75
                else:
                    power=.51+.35*cos(channel*stage+phase)+.14*sin((channel+2)*stage+phase*1.7)
                    dim=(1-power)*.88
                data[rect]+=halo*(power*.95)-emitted*dim
            frame.paste(Image.fromarray(np.uint8(np.clip(data,0,255)),"RGB"),bounds[:2])
        return frame


LIGHT=HolidayLight()


class FallingSnow:
    def __init__(self):
        rng=np.random.default_rng(775170)
        self.planes=[]
        # Amber light should still read through the foreground flakes.
        for count,lo,hi,travel,opacity in ((106,.65,1.33,1,.61),(88,1.02,2.02,2,.71),(42,1.65,3.08,2,.79)):
            self.planes.append((rng.uniform(-15,1307,count),rng.uniform(-25,1243,count),
                                rng.uniform(lo,hi,count),rng.uniform(0,TAU,count),
                                rng.uniform(.46,1,count)*opacity,travel))

    def draw(self,frame,time,plane):
        x,y,size,phase,opacity,travel=self.planes[plane]
        clock=TAU*time/30
        xx=(x+14*np.sin(clock+phase)+(5+3*plane)*np.sin(2*clock+.5*phase)
            +plane*4*np.sin(3*clock+phase)+15)%1322-15
        yy=(y+(time/30)*travel*1268+25)%1268-25
        # Far and middle particles sit within the valley, in front of the sky and
        # behind the tree. The near layer covers the whole image with soft flakes.
        border=smooth((900-yy)/95) if plane==0 else np.ones_like(yy)
        light=(.82+.18*np.sin(2*clock+phase))*opacity*border
        for px,py,r,a in zip(xx,yy,size,light):
            if a<.025:continue
            stamp=snow_stamp(round(r*4),round(a*24),plane)
            frame.alpha_composite(stamp,(round(px-stamp.width/2),round(py-stamp.height/2)))


@lru_cache(maxsize=1024)
def snow_stamp(scale,opacity,plane):
    r=scale/4
    n=int(np.ceil(r*3+2))
    yy,xx=np.mgrid[-n:n+1,-n:n+1]
    glow=np.exp(-1.72*((xx/(r+.1))**2+(yy/(1.06*r))**2))
    if plane==2:
        glow=.77*glow+.23*np.exp(-.54*(xx*xx+yy*yy)/(r*r))
    layer=Image.new("RGBA",(n*2+1,n*2+1),(239,237,254,0))
    layer.putalpha(Image.fromarray(np.uint8(np.clip(glow*255*opacity/24,0,255))))
    return layer


SNOW=FallingSnow()
