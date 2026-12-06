"""Cut the clipart sheets in public/media_raw into public/art/media (white flood-filled from the edges only, 1 px feather).
Scroll sheet -> rolled scroll (bare, with the parchment repainted under the ribbon), ribbon, seal; unrolled parchment -> top curl,
bottom curl and the framed sheet (for a 9-slice border-image). Curator sheet -> 10 hobby illustrations. Scrapbook sheet -> second
brain (linked notes) and playlists (records + cassette)."""
import numpy as np, cv2
from PIL import Image
RAW='public/media_raw/';OUT='public/art/media/'
def cutout(crop,lo=205):
    crop=crop.astype(np.float32);mc=crop.min(2);light=(mc>=236).astype(np.uint8);k,lb=cv2.connectedComponents(light,connectivity=4)
    border=list(set(np.unique(np.concatenate([lb[0],lb[-1],lb[:,0],lb[:,-1]])))-{0})
    pockets=[j for j in range(1,k) if j not in border and (lb==j).sum()>=60 and mc[lb==j].mean()>=245]   # enclosed paper-white gaps (e.g. inside the bow's loops)
    R=np.isin(lb,border+pockets)&(light==1)
    R=R|(cv2.dilate(R.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&(mc>=lo))
    a=np.ones(mc.shape,np.float32);v=np.clip((255-mc[R])/(255-lo),0,1);v[v<.08]=0;a[R]=v
    rgb=crop.copy();m=R&(a>0);rgb[m]=np.clip(255-(255-crop[m])/a[m][:,None],0,255)
    a=np.minimum(a,cv2.GaussianBlur(a,(3,3),.6));return np.dstack([rgb,a*255]).clip(0,255).astype(np.uint8)
def trim(a):
    ys,xs=np.where(a[...,3]>8);return a[ys.min():ys.max()+1,xs.min():xs.max()+1],(xs.min(),ys.min())
def save(a,name,maxw=900):
    im=Image.fromarray(a);k=min(1,maxw/im.width);im=im.resize((round(im.width*k),round(im.height*k)),Image.LANCZOS) if k<1 else im
    im.save(OUT+name+'.png',optimize=True);return im.size
def regions(src,dil,minarea,n):
    ink=(src.min(2)<236).astype(np.uint8);ink=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    k,l,st,c=cv2.connectedComponentsWithStats(cv2.dilate(ink,np.ones((dil,dil),np.uint8)))
    idx=sorted([i for i in range(1,k) if st[i,4]>minarea],key=lambda i:-st[i,4])[:n]
    return sorted([st[i][:4] for i in idx],key=lambda s:(round(s[1]/300),s[0])),l,idx
# ---------- scroll sheet ----------
src=np.array(Image.open(RAW+'Vintage_Parchment_Scrolls_with_Wax_Seal.png').convert('RGB'))
roll=cutout(src[296:690,24:922]);roll,_=trim(roll)
rgb=roll[...,:3].astype(int);r,g,b=rgb[...,0],rgb[...,1],rgb[...,2];al=roll[...,3]
H0,W0=al.shape;XX=np.mgrid[0:H0,0:W0][1]
red=((r>110)&(r>g+85)&(r>b+70)&(al>40)&(XX>W0*.27)&(XX<W0*.79)).astype(np.uint8)   # the bow's deep red (the parchment's orange shading is excluded); it sits mid-roll
red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
n,l,st,c=cv2.connectedComponentsWithStats(red);keep=np.isin(l,[i for i in range(1,n) if st[i,4]>400]).astype(np.uint8)
dark=((r+g+b)<330)&(al>120)                                                                  # the bow's thin ink outline only
ribbon_all=(keep>0)|(cv2.dilate(keep,np.ones((5,5),np.uint8)).astype(bool)&dark)
H,W=al.shape;Y,X=np.mgrid[0:H,0:W]
cx,cy=float((X*keep).sum()/keep.sum()),0
# the seal: the round blob near the knot (largest near-circular red region around the ribbon's centre)
sealc=(np.argmax(keep.sum(0)),);sx=int(W*.5);
ys,xs=np.where(keep[:, int(W*.4):int(W*.6)]);scx=int(W*.4)+int(np.median(xs));scy=int(np.median(ys))
seal=(np.hypot(X-scx,Y-scy)<min(H,W)*.17)&ribbon_all
rib=ribbon_all&~seal
def layer(m):
    a=roll.copy();a[...,3]=np.where(m,roll[...,3],0);return a
seal_l,so=trim(layer(seal));rib_l,ro=trim(layer(rib))
bare=roll   # closed state: the whole roll with its bow; on opening it cross-fades to the parchment's two curls, under the lifted ribbon and seal
print('rolled',save(bare,'scroll-rolled'),'ribbon',save(rib_l,'scroll-ribbon'),'seal',save(seal_l,'scroll-seal'))
import json;json.dump({'roll':[W,H],'ribbon_at':[int(ro[0]),int(ro[1]),int(rib_l.shape[1]),int(rib_l.shape[0])],'seal_at':[int(so[0]),int(so[1]),int(seal_l.shape[1]),int(seal_l.shape[0])]},open(OUT+'scroll-layers.json','w'))
par=cutout(src[50:840,1025:1760]);par,_=trim(par);PH=par.shape[0]
# curls: the top roll ends ~ where its lower outline is; the bottom roll starts at its upper outline
dark=(par[...,:3].min(2)<110)&(par[...,3]>200);rows=dark.sum(1)
top_end=int(np.argmax(rows[:PH//3]))+8;bot_start=PH//2+int(np.argmax(rows[PH//2:][:PH//3]))-8
# refine: bottom curl's upper outline is the first strong row in the last third
strong=[i for i in range(int(PH*.66),PH) if rows[i]>rows.max()*.45];bot_start=(strong[0]-6) if strong else bot_start
strong=[i for i in range(0,int(PH*.33)) if rows[i]>rows.max()*.45];top_end=(strong[-1]+6) if strong else top_end
print('top curl', save(par[:top_end],'parchment-curl-top'),'bottom curl',save(par[bot_start:],'parchment-curl-bottom'),'sheet',save(par[top_end-2:bot_start+2],'parchment-sheet'),'(rows',top_end,bot_start,PH,')')
# ---------- curator sheet: 10 hobby illustrations ----------
src=np.array(Image.open(RAW+'vintage_curator_hobbies.png').convert('RGB'))
names=['hobby-dinner-table','hobby-flowers','hobby-perfume','hobby-tea','hobby-embroidery','hobby-travel','hobby-fitness-badminton','hobby-books-writing','hobby-sapling','hobby-film']   # by what each shows, in region order
bx,l,idx=regions(src,9,3000,10)
for nm,(x,y,w,h) in zip(names,bx):
    p=6;c=cutout(src[max(0,y-p):y+h+p,max(0,x-p):x+w+p]);c,_=trim(c);print(nm,save(c,nm,520))
# ---------- scrapbook sheet ----------
src=np.array(Image.open(RAW+'Vintage_Scrapbook_Memories_and_Music.png').convert('RGB'))
bx,l,idx=regions(src,25,4000,2)
for nm,(x,y,w,h) in zip(['second-brain','playlists'],sorted(bx,key=lambda s:s[0])):
    p=6;c=cutout(src[max(0,y-p):y+h+p,max(0,x-p):x+w+p]);c,_=trim(c);print(nm,save(c,nm,620))
