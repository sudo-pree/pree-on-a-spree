"""Cut sheet3.png into postbox.png, grad-cap.png (+ grad-cap-tassel.png) and stamp.png.
Regions: connected non-white areas after a dilation (merges fragments such as tassel strands). Identified by colour.
Cut-out: white flood-filled from the crop edges only, soft edge un-mixed from white, 1 px feather; enclosed pockets
are cleared only when they are large and paper-white (bright and colourless), so white details on objects stay."""
import numpy as np, cv2, json
def fill_holes(m):
    pd=np.pad(m.astype(np.uint8),1);msk=np.zeros((pd.shape[0]+2,pd.shape[1]+2),np.uint8);cv2.floodFill(pd,msk,(0,0),2)   # padded: a shape touching the crop edge cannot wall off the outside
    return (pd[1:-1,1:-1]!=2).astype(np.uint8)
from PIL import Image
O='public/art/objects/'
src=np.array(Image.open(O+'sheet3.png').convert('RGB')).astype(np.float32);H,W=src.shape[:2]
ink=(src.min(2)<232).astype(np.uint8);ink=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
n,lab,st,cen=cv2.connectedComponentsWithStats(cv2.dilate(ink,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))))
regs=sorted(range(1,n),key=lambda i:-st[i,4])[:3]
def cutout(crop,lo=200):
    mc=crop.min(2);sat=crop.max(2)-mc;light=(mc>=232).astype(np.uint8);k,lb,sts,_=cv2.connectedComponentsWithStats(light,connectivity=4)
    border=set(np.unique(np.concatenate([lb[0],lb[-1],lb[:,0],lb[:,-1]])))-{0}
    pockets=[j for j in range(1,k) if j not in border and sts[j,4]>=150 and mc[lb==j].mean()>=247 and sat[lb==j].mean()<6]
    R=np.isin(lb,list(border)+pockets)&(light==1)
    R=R|(cv2.dilate(R.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&(mc>=lo))
    a=np.ones(mc.shape,np.float32);v=np.clip((255-mc[R])/(255-lo),0,1);v[v<.07]=0;a[R]=v
    rgb=crop.copy();m=R&(a>0);rgb[m]=np.clip(255-(255-crop[m])/a[m][:,None],0,255)
    a=np.minimum(a,cv2.GaussianBlur(a,(3,3),.6));return np.dstack([rgb,a*255]).clip(0,255).astype(np.uint8),len(pockets)
info={}
for i in regs:
    x,y,w,h,_=st[i];p=8;x0,y0,x1,y1=max(0,x-p),max(0,y-p),min(W,x+w+p),min(H,y+h+p)
    crop=src[y0:y1,x0:x1].copy();crop[(lab[y0:y1,x0:x1]!=i)&(lab[y0:y1,x0:x1]!=0)]=255
    m=crop.min(2)<200;px=crop[m];r,g,b=px[:,0].mean(),px[:,1].mean(),px[:,2].mean()
    redness=(px[:,0]-px[:,1]).mean();dark=(px.max(1)<90).mean()
    info[i]=dict(box=[int(x0),int(y0),int(x1-x0),int(y1-y0)],rgb=[round(r),round(g),round(b)],redness=round(float(redness),1),dark=round(float(dark),2),crop=crop)
# identify: the cap is the darkest; of the other two, the post box is the reddest (pure red vs. wood brown: higher R-G)
cap=max(info,key=lambda i:info[i]['dark']);rest=[i for i in info if i!=cap];post=max(rest,key=lambda i:info[i]['redness']);stamp=[i for i in rest if i!=post][0]
names={post:'postbox',cap:'grad-cap',stamp:'stamp'};meta={}
for i,nm in names.items():
    d=info[i];print(nm,'box',d['box'],'mean rgb',d['rgb'],'R-G',d['redness'],'dark share',d['dark'])
    rgba,pk=cutout(d['crop']);d['org']=rgba;ys,xs=np.where(rgba[...,3]>8);rgba=rgba[ys.min():ys.max()+1,xs.min():xs.max()+1];d['rgba']=rgba
    meta[nm]={'size':[rgba.shape[1],rgba.shape[0]],'pocketsCleared':pk}
    if nm!='grad-cap':Image.fromarray(rgba).save(O+nm+'.png',optimize=True)
# ---- tassel: the gold cord + tassel, with a 2 px rim (its outline), split off the cap ----
c=info[cap]['rgba'].copy();rgb=c[...,:3].astype(int);A=c[...,3];R_,G_,B_=rgb[...,0],rgb[...,1],rgb[...,2]
gold=((R_>140)&(G_>90)&(B_<110)&(R_-B_>80)&(A>60)).astype(np.uint8)
gold=cv2.morphologyEx(gold,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
# the cord breaks into segments at each twist: join them, keep only the one chain (drops gold specks on the cap rim)
joined=cv2.morphologyEx(gold,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
nn,ll,ss,_=cv2.connectedComponentsWithStats(joined);chain=(ll==1+int(np.argmax(ss[1:,4])))
gold=(gold>0)&chain
# the tassel region: the gold plus its shadowed strands and outline (close big gaps, fill holes, then a 3 px rim)
reg=cv2.morphologyEx(gold.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
reg=fill_holes(reg)
rim=cv2.dilate(reg,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
# the cap's own silhouette without the tassel: the main body only, its holes (the cord's groove on top) filled
body=((A>128)&(rim==0)).astype(np.uint8);nn,ll,ss,_=cv2.connectedComponentsWithStats(body);body=(ll==1+int(np.argmax(ss[1:,4]))).astype(np.uint8)
bo=cv2.morphologyEx(body,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)));nn,ll,ss,_=cv2.connectedComponentsWithStats(bo);bo=(ll==1+int(np.argmax(ss[1:,4]))).astype(np.uint8)
body=(body&cv2.dilate(bo,np.ones((5,5),np.uint8))).astype(np.uint8)   # trims thin lines left hanging off the cap (the tassel's outline)
capsil=cv2.morphologyEx(body,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
capsil=fill_holes(capsil)
# where the cord lies on the cap: tassel pixels with cap felt on both sides (above+below or left+right, within 30 px)
def reach(m,dx,dy,n=30):
    acc=np.zeros_like(m,bool);sh=m.copy()
    for k in range(1,n+1):acc|=np.roll(m,(dy*k,dx*k),(0,1))
    return acc
bd=body>0;over=(rim>0)&((reach(bd,0,1)&reach(bd,0,-1))|(reach(bd,1,0)&reach(bd,-1,0)))
over=(fill_holes(over|bd)>0)&(rim>0)                                           # close pinholes inside the strip
capsil=(bd|over).astype(np.uint8)
tas=c.copy();tas[...,3]=np.where(rim>0,A,0)
# repaint the groove with real felt texture: copy each pixel from the nearest clean spot straight above or below the band
capimg=c.copy();Hc,Wc=A.shape;ok=(body>0)&(A>220);src_rgb=c[...,:3]
ys,xs=np.where(over);fill=np.zeros((len(ys),3),np.uint8);got=np.zeros(len(ys),bool)
# one coherent patch: the whole strip copied from a single offset (the smallest that lands every pixel on clean felt)
best=None
for d in range(8,60,2):
    for sgn in (-1,1):
        yy=np.clip(ys+sgn*d,0,Hc-1);v=ok[yy,xs]&~over[yy,xs];sc=v.mean()
        if best is None or sc>best[0]+1e-9:best=(sc,sgn*d)
        if sc>.995:break
    if best[0]>.995:break
yy=np.clip(ys+best[1],0,Hc-1);sel=ok[yy,xs]&~over[yy,xs];fill[sel]=src_rgb[yy[sel],xs[sel]];got|=sel
print('groove patch offset',best[1],'px, coverage',round(best[0],3))
bgr=cv2.cvtColor(c[...,:3],cv2.COLOR_RGB2BGR);tele=cv2.cvtColor(cv2.inpaint(bgr,over.astype(np.uint8),5,cv2.INPAINT_TELEA),cv2.COLOR_BGR2RGB)
fill[~got]=tele[ys[~got],xs[~got]]
capimg[ys,xs,:3]=fill
seam=(cv2.dilate(over.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~(cv2.erode(over.astype(np.uint8),np.ones((3,3),np.uint8))>0)
bl=cv2.GaussianBlur(capimg[...,:3],(3,3),.8);capimg[seam,:3]=bl[seam]               # soften the seam only
capimg[...,3]=np.where(rim>0,np.where(over,np.maximum(A,255*(capsil>0)).astype(np.uint8),0),A).astype(np.uint8)
capimg[...,3]=np.where(capsil>0,capimg[...,3],np.where(rim>0,0,capimg[...,3]))
keep=cv2.dilate(capsil,np.ones((5,5),np.uint8))>0;capimg[...,3]=np.where(keep,capimg[...,3],0).astype(np.uint8)   # drop the tassel's leftover fringe
capimg[...,3]=np.minimum(capimg[...,3],(cv2.GaussianBlur(capimg[...,3].astype(np.float32),(3,3),.6)+.5).astype(np.uint8)) # 1 px feather on the new edge
print('cord region px',int(reg.sum()),'| repainted on the cap',int(over.sum()),'| from texture',int(got.sum()))
# pivot: the cap's button. The cord's far end tucks under the button's rim; the button's top face is a lighter oval just left of it.
ys,xs=np.where(gold>0);top=ys<np.percentile(ys,40);ex=int(xs[top].min());ey=int(ys[top][np.argmin(xs[top])])
y0w,y1w,x0w,x1w=max(0,ey-45),ey+15,max(0,ex-90),ex
lum=rgb[y0w:y1w,x0w:x1w].sum(2).astype(np.float32);thr=np.percentile(lum,88)
face=((lum>=thr)&(gold[y0w:y1w,x0w:x1w]==0)).astype(np.uint8);face=cv2.morphologyEx(face,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
nf,lf,sf,cf=cv2.connectedComponentsWithStats(face);kf=1+int(np.argmax(sf[1:,4]))
fx,fy,fw,fh,_=sf[kf];piv_cap=[int(x0w+fx+fw/2),int(y0w+fy+fh/2+fh*.35)]   # the face sits on top of the button: its centre is a little lower
cap_org=[info[cap]['box'][0]+int(np.where(info[cap]['org'][...,3]>8)[1].min()),info[cap]['box'][1]+int(np.where(info[cap]['org'][...,3]>8)[0].min())]
print('cord end (cap px)',ex,ey,'| button face',[int(x0w+fx),int(y0w+fy),int(fw),int(fh)],'| pivot in sheet px',piv_cap[0]+cap_org[0],piv_cap[1]+cap_org[1])
Image.fromarray(capimg).save(O+'grad-cap.png',optimize=True)
ys,xs=np.where(tas[...,3]>8);tx0,ty0=int(xs.min()),int(ys.min());tasc=tas[ty0:ys.max()+1,tx0:xs.max()+1];Image.fromarray(tasc).save(O+'grad-cap-tassel.png',optimize=True)
meta['grad-cap']['size']=[capimg.shape[1],capimg.shape[0]]
meta['grad-cap-tassel']={'size':[tasc.shape[1],tasc.shape[0]],'offsetInCap':[tx0,ty0],'pivotInCap':piv_cap,'pivotFrac':[round((piv_cap[0]-tx0)/tasc.shape[1],4),round((piv_cap[1]-ty0)/tasc.shape[0],4)],
  'note':'stack the tassel over grad-cap.png at offsetInCap; rotate about pivotFrac (the button on top). The cord lies on the cap, so keep the swing small.'}
json.dump(meta,open(O+'sprites/sheet3.json','w'),indent=1);print(json.dumps(meta,indent=1))
