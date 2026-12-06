"""public/media_raw (untouched) -> public/media.
Photos (me, events, food, flowers, craft corners): auto-orient, strip metadata (EXIF/GPS), max 1400 px, true colours with only a
gentle exposure / white-balance correction, WebP ~82. Also writes the sizes the page uses: collage/ (max 1000 px, gallery wall),
cards/ (max 640 px, Off the clock polaroids) and art/ (440 px tall... see ART_H) for the photos shown in the Paint & thread strip.
Paintings and sketches: auto-orient, crop to the artwork, even lighting, true colours, max 1400 px, WebP ~80.
HEIC: converted first with macOS sips (pillow-heif isn't installed)."""
import os, subprocess, glob, numpy as np, cv2, json, sys
from PIL import Image, ImageOps
RAW='public/media_raw';OUT='public/media';TMP=sys.argv[1] if len(sys.argv)>1 else '/tmp'
os.makedirs(OUT,exist_ok=True)
SKIP=('Devotional','Parchment','Scrapbook','curator')
ART=('oil_painting','sketch')
def load(path):
    if path.lower().endswith('.heic'):
        png=os.path.join(TMP,os.path.basename(path)[:-5]+'.png')
        if not os.path.exists(png):subprocess.run(['sips','-s','format','png',path,'--out',png],check=True,capture_output=True)
        im=Image.open(png)
    else:im=Image.open(path)
    im=ImageOps.exif_transpose(im).convert('RGB')        # auto-orient; a fresh RGB image carries no EXIF/GPS
    return im
def fit(im,M=1400):
    k=min(1,M/max(im.size));return im.resize((round(im.width*k),round(im.height*k)),Image.LANCZOS) if k<1 else im
def truecolor(im,seed=0):
    """true colours: only a gentle exposure and white-balance correction (no sepia, faded blacks, grain, vignette or desaturation)"""
    a=np.asarray(im).astype(np.float32)/255
    # white balance: nudge the channel means 35% toward grey (gray-world), gains capped at +-6%
    m=a.reshape(-1,3).mean(0);g=np.clip(1+(m.mean()/np.maximum(m,1e-4)-1)*.35,.94,1.06);a=a*g
    # exposure: a soft levels stretch (0.4th-99.7th percentile of luminance), half strength; a mild lift only for dark photos
    L=a@np.array([.299,.587,.114],np.float32);lo,hi=np.percentile(L,.4),np.percentile(L,99.7)
    a=a*.5+((a-lo)/max(hi-lo,.2))*.5
    mL=float(np.clip(a@np.array([.299,.587,.114],np.float32),0,1).mean())
    if mL<.38:a=np.clip(a,0,1)**(np.log(.42)/np.log(max(mL,.05))*.5+.5)
    return Image.fromarray((np.clip(a,0,1)*255+.5).astype(np.uint8))
def artwork(im,name):
    a=np.asarray(im).astype(np.float32);h,w=a.shape[:2]
    # crop to the artwork: drop near-uniform margins that differ from the artwork (page edge, table)
    g=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges=cv2.Canny(g.astype(np.uint8),40,120);cols=edges.mean(0);rows=edges.mean(1)
    def span(v,n):
        th=max(v.max()*.08,.5);idx=np.where(v>th)[0]
        if len(idx)==0:return 0,n
        lo,hi=idx[0],idx[-1];pad=int(n*.015);return max(0,lo-pad),min(n,hi+pad)
    x0,x1=span(cols,w);y0,y1=span(rows,h)
    if (x1-x0)>w*.5 and (y1-y0)>h*.5:a=a[y0:y1,x0:x1]
    sk='sketch' in name and 'lily' not in name
    if sk:                                                 # pen sketches on paper: even the lighting (paper -> clean white)
        L=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
        bg=cv2.GaussianBlur(cv2.dilate(L[...,0],np.ones((15,15),np.uint8)),(0,0),35)
        L[...,0]=np.clip(L[...,0]/(bg+1)*245,0,255)
        a=cv2.cvtColor(L.astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32)
    else:                                                  # paintings: only a gentle level stretch, colours untouched
        lo,hi=np.percentile(a,.5),np.percentile(a,99.6);a=np.clip((a-lo)/(hi-lo+1e-6)*255,0,255)
    return Image.fromarray(a.astype(np.uint8))
NAMES={'athletic_conference_of_singapore_international_schools_(acsis)_gold_medal':'acsis_gold_medal'}
ONLY=sys.argv[2].split(',') if len(sys.argv)>2 else None
manifest=[]
for i,path in enumerate(sorted(glob.glob(RAW+'/*'))):
    base=os.path.basename(path);stem,ext=os.path.splitext(base)
    if any(k in base for k in SKIP) or ext.lower()=='.mov':continue
    if ONLY and not any(o in base for o in ONLY):continue
    im=load(path);name=stem.lower().replace(' ','_')
    out=artwork(im,name) if any(k in name for k in ART) else truecolor(fit(im),i)
    name=NAMES.get(name,name);out=fit(out);dst=f'{OUT}/{name}.webp';out.save(dst,'WEBP',quality=82 if 'photo'==('artwork' if any(k in name for k in ART) else 'photo') else 80,method=6)
    manifest.append((base,dst,out.size,'artwork' if any(k in name for k in ART) else 'photo',os.path.getsize(dst)))
if not ONLY:json.dump(manifest,open(OUT+'/manifest.json','w'),indent=1)
# the sizes the page uses
CARD_CROP={'amazon_global_month_of_volunteering':(74, 0, 1399, 1325)}   # only trims the collage's empty white margin, so all three photos show
SUB={'collage':(1000,['acsis_gold_medal','chingay_2015','ghc_me','me_infrontof_imagine_rit_screen','school_badminton_team','wichacks']),
     'cards':(640,['amazon_global_month_of_volunteering','curated_corner_flowers_perfumes','food_5','me_post_trek_view_pic','me_with_my_lilies_in_vase'])}
for d,(M,names) in SUB.items():
    os.makedirs(f'{OUT}/{d}',exist_ok=True)
    for n in names:
        if os.path.exists(f'{OUT}/{n}.webp'):
            im=Image.open(f'{OUT}/{n}.webp')
            if d=='cards' and n in CARD_CROP:im=im.crop(CARD_CROP[n])   # the polaroid zooms in on the subject; the lightbox keeps the full photo
            fit(im,M).save(f'{OUT}/{d}/{n}.webp','WEBP',quality=82,method=6)
for m in manifest:print('%-60s -> %-45s %4dx%-4d %-8s %5.0f KB'%(m[0],m[1],m[2][0],m[2][1],m[3],m[4]/1024))
