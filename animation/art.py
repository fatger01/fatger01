"""Continuous pose interpolation and subpixel compositing of the painted characters."""
from functools import lru_cache
from math import cos, floor, pi, radians, sin

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from base_art import BELLY, CLIMB, WALK_LEFT, SOURCES, base_penguins, cut_plate_box, source_components


TAU = 2*pi
ART_HEIGHT = 164
GAIT_FRAMES = 48
IMAGES = {}
PALETTES = ((0,0), (1,0), (2,0), (1,45), (0,198), (0,246), (2,60), (1,-54))


def smooth(value):
    value = max(0, min(1, value))
    return value*value*(3-2*value)


def register(key, sprite):
    height = ART_HEIGHT-8
    scaled = sprite.resize((max(4, round(sprite.width*height/sprite.height)), height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (scaled.width+8, ART_HEIGHT))
    canvas.alpha_composite(scaled, (4,4))
    IMAGES[key] = canvas


def wardrobe(source, family, shift):
    if not shift:
        return source
    hsv = np.array(source.convert("HSV"))
    h, s = hsv[...,0], hsv[...,1]
    opaque = np.asarray(source.getchannel("A")) > 8
    row, col = np.mgrid[:source.height,:source.width]
    yy, xx = row/source.height, col/source.width
    if family == 0:
        cloth = ((h < 13) | (h > 237)) & (s > 76)
        beak = (h > 10) & (h < 28) & (s > 132) & (yy > .19) & (yy < .66) & opaque
        beak_labels, _ = ndimage.label(beak)
        if beak_labels.max():
            counts = np.bincount(beak_labels.ravel())
            bill = beak_labels == counts[1:].argmax()+1
            cloth &= ~ndimage.binary_dilation(bill, iterations=max(2, source.height//34))
    elif family == 1:
        cloth = (h > 40) & (h < 118) & (s > 47)
    else:
        cloth = (h > 16) & (h < 49) & (s > 94) & (yy < .36)
        cloth &= ~((yy > .24) & (xx < .23))
    cloth &= opaque
    h[cloth] = (h[cloth].astype("int16")+shift) % 256
    s[cloth] = np.minimum(208, s[cloth]*.78).astype("uint8")
    image = Image.fromarray(hsv, "HSV").convert("RGBA")
    image.putalpha(source.getchannel("A"))
    return image


turns = list(source_components("hill-poses.webp",9,3))
for outfit,(family,hue) in enumerate(PALETTES):
    poses = {
        "left":base_penguins[family*4+WALK_LEFT], "belly":base_penguins[family*4+BELLY],
        "climb":base_penguins[family*4+CLIMB], "front":turns[family*3],
        "crouch":turns[family*3+1], "back":turns[family*3+2],
    }
    for pose,source in poses.items():
        painted = wardrobe(source,family,hue)
        register((outfit,pose),painted)
        if pose in ("left","climb"):
            register((outfit,"right" if pose=="left" else "climb-left"),ImageOps.mirror(painted))

platform = list(source_components("visitors.webp",6,3))
for person in range(2):
    costume = person+8
    for i,name in enumerate(("left","front","crouch")):
        register((costume,name),platform[person*3+i])
    register((costume,"right"),ImageOps.mirror(platform[person*3]))

deer = list(source_components("reindeer.webp",8,4))
for i,source in enumerate(deer):
    register(("deer",i),source)
passengers = list(source_components("carousel-seated.webp",16,4))
for person in range(4):
    side, away_three_quarter, back, front = passengers[person*4:person*4+4]
    forward_three_quarter = SOURCES["seat",person]
    views = (side, away_three_quarter, back, ImageOps.mirror(away_three_quarter),
             ImageOps.mirror(side), ImageOps.mirror(forward_three_quarter), front, forward_three_quarter)
    for i,view in enumerate(views):
        register(("seat",person,i),view)
box_outline=[(224,274),(271,266),(307,263),(306,243),(316,226),(329,221),
             (350,227),(369,245),(385,245),(402,227),(425,216),(436,222),
             (445,244),(443,263),(466,266),(507,273),(508,302),(503,311),
             (503,358),(383,383),(226,354),(226,312),(221,307)]
register(("gift",),cut_plate_box([(410+x/3,790+y/3) for x,y in box_outline],.55)[0])


def premultiplied(image):
    rgba = np.asarray(image, dtype="float32").copy()
    rgba[...,:3] *= rgba[...,3:4]/255
    return rgba


def unpremultiply(rgba):
    rgba[...,:3] *= 255/np.maximum(rgba[...,3:4],1)
    return Image.fromarray(np.clip(rgba,0,255).astype("uint8"),"RGBA")


QUANTILES = np.array([.003,.10,.28,.50,.72,.90,.997])


def curve(weights):
    cumulative = np.cumsum(weights, dtype="float64")
    return np.interp(QUANTILES*cumulative[-1],cumulative,np.arange(len(weights)))


@lru_cache(maxsize=None)
def silhouette(key):
    image = premultiplied(IMAGES[key])
    alpha = image[...,3]
    y_knots = np.r_[0, curve(alpha.sum(axis=1)), len(alpha)-1]
    rows = np.flatnonzero(alpha.sum(axis=1) > 12)
    x_knots = np.stack([curve(alpha[i]) for i in rows])
    continuous = np.stack([np.interp(np.arange(len(alpha)),rows,x_knots[:,i]) for i in range(len(QUANTILES))],axis=1)
    return image,y_knots,continuous


def resample(array, yy, xx):
    return np.stack([ndimage.map_coordinates(array[...,ch],(yy,xx),order=1,
                                              mode="constant",cval=0,prefilter=False)
                     for ch in range(4)],axis=-1)


def aligned_colors(a, b, t):
    left, ya, xa = silhouette(a)
    right, yb, xb = silhouette(b)
    width = round(left.shape[1]*(1-t)+right.shape[1]*t)
    yy = np.arange(ART_HEIGHT)
    profile_y = ya*(1-t)+yb*t
    ay = np.interp(yy,profile_y,ya)
    by = np.interp(yy,profile_y,yb)
    ax = np.stack([np.interp(ay,yy,xa[:,i]) for i in range(len(QUANTILES))],axis=1)
    bx = np.stack([np.interp(by,yy,xb[:,i]) for i in range(len(QUANTILES))],axis=1)
    xx = np.arange(width)
    to_a = np.empty((ART_HEIGHT,width),dtype="float32")
    to_b = np.empty_like(to_a)
    for row in range(ART_HEIGHT):
        shared = np.r_[-1, ax[row]*(1-t)+bx[row]*t, width]
        to_a[row] = np.interp(xx,shared,np.r_[-1,ax[row],left.shape[1]])
        to_b[row] = np.interp(xx,shared,np.r_[-1,bx[row],right.shape[1]])
    colors_a = resample(left,np.broadcast_to(ay[:,None],to_a.shape),to_a)
    colors_b = resample(right,np.broadcast_to(by[:,None],to_b.shape),to_b)
    return colors_a, colors_b


def scalar_sample(field, y, x):
    return ndimage.map_coordinates(field,(y,x),order=1,mode="nearest",prefilter=False)


def optical_flow(source, target):
    # Iteratively align the eyes, bills, costume patterns and the mount's legs.
    # Silhouettes already coincide; these short-range vectors register the paint.
    v=u=None
    for divisor in (4,2,1):
        small=lambda value: ndimage.zoom(value,1/divisor,order=1,prefilter=False)
        a=small(ndimage.gaussian_filter(source,divisor*.38))
        b=small(ndimage.gaussian_filter(target,divisor*.38))
        yy,xx=np.mgrid[:a.shape[0],:a.shape[1]].astype("float32")
        if v is None:
            v=np.zeros_like(a)
            u=np.zeros_like(a)
        else:
            sy,sx=a.shape[0]/v.shape[0],a.shape[1]/v.shape[1]
            v=ndimage.zoom(v,(sy,sx),order=1,prefilter=False)*sy
            u=ndimage.zoom(u,(sy,sx),order=1,prefilter=False)*sx
        by,bx=np.gradient(b)
        for _ in range(5):
            qy,qx=yy+v,xx+u
            dy=scalar_sample(by,qy,qx)
            dx=scalar_sample(bx,qy,qx)
            error=a-scalar_sample(b,qy,qx)
            blur=lambda value: ndimage.gaussian_filter(value,2.7)
            gxx=blur(dx*dx)+3.6
            gyy=blur(dy*dy)+3.6
            gxy=blur(dx*dy)
            ex,ey=blur(dx*error),blur(dy*error)
            determinant=gxx*gyy-gxy*gxy
            u+=np.clip((gyy*ex-gxy*ey)/determinant,-2.6,2.6)
            v+=np.clip((gxx*ey-gxy*ex)/determinant,-2.6,2.6)
            u=ndimage.gaussian_filter(u,.72)
            v=ndimage.gaussian_filter(v,.72)
    return v,u


@lru_cache(maxsize=164)
def internal_motion(a,b):
    left,right=aligned_colors(a,b,.5)
    def luminosity(colors):
        return np.asarray(colors[...,0]*.28+colors[...,1]*.44+colors[...,2]*.16
                          +colors[...,3]*.12,dtype="float32")
    first,second=luminosity(left),luminosity(right)
    return optical_flow(first,second),optical_flow(second,first)


def transport(colors, flow, amount):
    vy,vx=flow
    h,w=colors.shape[:2]
    y,x=np.mgrid[:h,:w].astype("float32")
    rel=vy.shape[1]/w
    ny,nx=y,x*rel
    dv,du=scalar_sample(vy,ny,nx),scalar_sample(vx,ny,nx)
    y1,x1=ny-amount*dv,nx-amount*du
    dv,du=scalar_sample(vy,y1,x1),scalar_sample(vx,y1,x1)
    return resample(colors,y-amount*dv,x-amount*du/rel)


@lru_cache(maxsize=780)
def morph_image(a, b, position):
    if position == 0 or a == b:
        return IMAGES[a]
    if position == 64:
        return IMAGES[b]
    t=position/64
    left,right=aligned_colors(a,b,t)
    forward,backward=internal_motion(a,b)
    weight=smooth((t-.41)/.18)
    if weight<1:
        left=transport(left,forward,t)
    if weight>0:
        right=transport(right,backward,1-t)
    return unpremultiply(left*(1-weight)+right*weight)


def tween(a, b, amount):
    return morph_image(a,b,round(min(1,max(0,amount))*64))


def turning_image(prefix, angle):
    phase = (angle/TAU*8) % 8
    index = floor(phase)
    return tween((*prefix,index),(*prefix,(index+1)%8),phase-index)


@lru_cache(maxsize=None)
def gait_fields(key):
    source = IMAGES[key]
    hsv = np.asarray(source.convert("HSV"))
    pixels = np.asarray(source)
    height,width = pixels.shape[:2]
    yy,xx = np.mgrid[:height,:width].astype("float32")
    v,u = yy/height,xx/width
    orange = (v>.64)&(hsv[...,0]>7)&(hsv[...,0]<42)&(hsv[...,1]>97)&(pixels[...,3]>95)
    label,n = ndimage.label(ndimage.binary_closing(orange,iterations=1))
    counts = np.bincount(label.ravel())
    feet = [i for i in sorted(range(1,n+1),key=lambda i:counts[i],reverse=True)[:2] if counts[i]>22]
    centers = list(ndimage.center_of_mass(orange,label,feet)) if feet else []
    if len(centers)<2:
        centers = [(height*.89,width*.29),(height*.91,width*.68)]
    fields = []
    for y,x in sorted(centers,key=lambda point:point[1]):
        fields.append(np.exp(-.74*(((xx-x)/(.153*width))**2+((yy-y)/(.14*height))**2)) *
                      np.clip((v-.62)/.15,0,1))
    flippers = ((np.exp(-((u-.16)/.18)**2)-np.exp(-((u-.83)/.18)**2)) *
                np.exp(-((v-.66)/.145)**2))
    return premultiplied(source),yy,xx,fields[0]-fields[1],flippers


@lru_cache(maxsize=600)
def gait_image(key, tick):
    pixels,yy,xx,feet,flippers = gait_fields(key)
    height,width = pixels.shape[:2]
    theta = TAU*tick/GAIT_FRAMES
    dx = width*.062*cos(theta)*feet + width*.013*sin(theta)*flippers
    dy = -height*.050*sin(theta)*feet+height*.024*cos(theta)*flippers
    return unpremultiply(resample(pixels,yy-dy,xx-dx))


def gait(key, cycle, amount=1):
    wrapped = (cycle%1)*GAIT_FRAMES
    first = floor(wrapped)
    current = gait_image(key,first)
    following = gait_image(key,(first+1)%GAIT_FRAMES)
    image = Image.blend(current,following,wrapped-first)
    return image if amount>=.999 else Image.blend(IMAGES[key],image,max(0,amount))


@lru_cache(maxsize=160)
def scarf_frame(outfit, phase):
    key=(outfit,"belly")
    base=IMAGES[key]
    if PALETTES[outfit][0]==2:
        return base
    height,width = base.height,base.width
    yy,xx = np.mgrid[:height,:width].astype("float32")
    u,v=xx/width,yy/height
    tail=np.clip((u-.48)/.42,0,1)*np.clip((.68-v)/.28,0,1)
    wave=np.sin(TAU*phase/32-4*u)
    pixels=silhouette(key)[0]
    return unpremultiply(resample(pixels,yy-height*.038*tail*wave,xx+width*.012*tail*wave))


def glide(outfit, cycle):
    scaled=(cycle%1)*32
    i=floor(scaled)
    return Image.blend(scarf_frame(outfit,i),scarf_frame(outfit,(i+1)%32),scaled-i)


def stamp(frame, image, x, y, height, tilt=0, squeeze=1):
    scale_y = height/image.height
    scale_x = scale_y*squeeze
    angle = radians(tilt)
    c,s = cos(angle),sin(angle)
    half = image.width*scale_x/2
    corners = [(x+c*u+s*v,y-s*u+c*v) for u in (-half,half) for v in (-height,0)]
    xmin=max(0,floor(min(p[0] for p in corners))-2)
    ymin=max(0,floor(min(p[1] for p in corners))-2)
    xmax=min(frame.width,int(np.ceil(max(p[0] for p in corners)))+2)
    ymax=min(frame.height,int(np.ceil(max(p[1] for p in corners)))+2)
    if xmax<=xmin or ymax<=ymin:
        return
    affine=(c/scale_x,-s/scale_x,(c*(xmin-x)-s*(ymin-y))/scale_x+image.width/2,
            s/scale_y,c/scale_y,(s*(xmin-x)+c*(ymin-y))/scale_y+image.height)
    image=image.transform((xmax-xmin,ymax-ymin),Image.Transform.AFFINE,affine,Image.Resampling.BICUBIC)
    frame.alpha_composite(image,(xmin,ymin))
