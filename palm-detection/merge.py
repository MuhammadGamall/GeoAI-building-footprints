import json, rasterio, numpy as np
from rasterio.enums import Resampling
from PIL import Image, ImageDraw
from pyproj import Transformer
allb=[]
for c in [7,10,15,20]: allb+=json.load(open("full_%d.json"%c))
def over(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0: return False
    i=w*h; aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return i/(aa+bb-i)>=0.3 or i/min(aa,bb)>=0.6
cand=[b for b in allb if b[4]>=30 and (b[2]-b[0]+b[3]-b[1])/2>=3.0]
grid={}; keep=[]
for b in sorted(cand,key=lambda x:-x[4]):
    gx,gy=int((b[0]+b[2])/2//12),int((b[1]+b[3])/2//12)
    near=[k for i in (-1,0,1) for j in (-1,0,1) for k in grid.get((gx+i,gy+j),[])]
    if not any(over(b,k) for k in near):
        keep.append(b); grid.setdefault((gx,gy),[]).append(b)
json.dump(keep,open("sindh_b_merged.json","w"))
s=rasterio.open(r"oam\sindh_b.tif"); inv=~s.transform
tr=Transformer.from_crs(s.crs,4326,always_xy=True)
feats=[{"type":"Feature","properties":{"confidence":round(b[4],1)},"geometry":{"type":"Polygon","coordinates":[[list(tr.transform(x,y)) for x,y in [(b[0],b[1]),(b[2],b[1]),(b[2],b[3]),(b[0],b[3]),(b[0],b[1])]]]}} for b in keep]
json.dump({"type":"FeatureCollection","features":feats},open("sindh_b_palms_merged.geojson","w"))
W=3200; f=s.width/W; H=round(s.height/f)
im=Image.fromarray(s.read([1,2,3],out_shape=(3,H,W),resampling=Resampling.average).transpose(1,2,0)); d=ImageDraw.Draw(im)
for b in keep:
    x0,y0=inv*(b[0],b[3]); x1,y1=inv*(b[2],b[1]); d.rectangle([x0/f,y0/f,x1/f,y1/f],outline=(0,255,255),width=2)
im.save("sindh_b_merged_overview.jpg",quality=90)
def crop(cx,cy,name):
    from rasterio.windows import Window
    x0,y0=int(s.width*cx)-1000,int(s.height*cy)-1000
    c=Image.fromarray(s.read([1,2,3],window=Window(x0,y0,2000,2000)).transpose(1,2,0)); d=ImageDraw.Draw(c)
    for b in keep:
        a,b1=inv*(b[0],b[3]); e,g=inv*(b[2],b[1])
        if e>x0 and a<x0+2000 and g>y0 and b1<y0+2000: d.rectangle([a-x0,b1-y0,e-x0,g-y0],outline=(0,255,255),width=6)
    c.resize((1600,1600)).save(name,quality=92)
crop(.5,.5,"m_center.jpg"); crop(.35,.35,"m_nw.jpg"); crop(.68,.68,"m_se.jpg")
print("merged", len(keep))

