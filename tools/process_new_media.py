"""Process the Dec 2026 additions with the same pipeline as process_media.py (its functions are reused as-is):
  media_raw/sketches/sketch_10..13.jpg (no crop; pencil sketch 11 only level-stretched) -> media/sketch_N.webp (max 1400) + media/art/sketch_N.webp (640 px tall, the Paint & thread strip)
  media_raw/wise/WISE_Graduation.PNG -> media/wise_graduation.webp (true colour, max 1400) + media/collage/wise_graduation.webp (1000)
The certificate on stage in the graduation photo is blurred. Auto-orient, metadata (EXIF/GPS) stripped (fresh RGB images), HEIC via macOS sips. Usage: python tools/process_new_media.py <tmpdir>"""
import sys, os
src = open(os.path.join(os.path.dirname(__file__), 'process_media.py')).read()
exec(src[:src.index("NAMES={")])                       # load(), fit(), truecolor(), artwork() and the constants, nothing else
from PIL import Image
def clean(im, flatten):
    """no crop at all (the full artwork stays visible); ink: even the paper lighting as before; pencil: only a gentle level stretch"""
    a = np.asarray(im).astype(np.float32)
    if flatten:
        L = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        bg = cv2.GaussianBlur(cv2.dilate(L[..., 0], np.ones((15, 15), np.uint8)), (0, 0), 35)
        L[..., 0] = np.clip(L[..., 0] / (bg + 1) * 245, 0, 255); a = cv2.cvtColor(L.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    else:
        lo, hi = np.percentile(a, .5), np.percentile(a, 99.6); a = np.clip((a - lo) / (hi - lo + 1e-6) * 255, 0, 255)
    return Image.fromarray(a.astype(np.uint8))
PENCIL = {11}
done = []
for n in (10, 11, 12, 13):
    name = f'sketch_{n}'; out = fit(clean(load(f'{RAW}/sketches/{name}.jpg'), n not in PENCIL))
    out.save(f'{OUT}/{name}.webp', 'WEBP', quality=80, method=6)
    a = out.resize((round(out.width * 640 / out.height), 640), Image.LANCZOS) if out.height > 640 else out
    a.save(f'{OUT}/art/{name}.webp', 'WEBP', quality=80, method=6); done.append((name, out.size, a.size))
from PIL import ImageDraw, ImageFilter
# the certificate folder held up on stage (logos, signatures, an ID photo, the name): blurred, as fractions of the photo's size
BLUR = {'wise_graduation': [(.394, .440), (.526, .502), (.656, .520), (.649, .704), (.502, .690), (.391, .610)]}
def blur_region(im, poly):
    m = Image.new('L', im.size, 0); ImageDraw.Draw(m).polygon([(x * im.width, y * im.height) for x, y in poly], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(4)); return Image.composite(im.filter(ImageFilter.GaussianBlur(im.width / 140)), im, m)
for i, (f, name) in enumerate((('wise/WISE_Graduation.PNG', 'wise_graduation'),)):   # wise_elite.heic is never used (other people's faces, no consent)
    out = truecolor(fit(load(f'{RAW}/{f}')), i)
    if name in BLUR: out = blur_region(out, BLUR[name])
    out.save(f'{OUT}/{name}.webp', 'WEBP', quality=82, method=6)
    c = fit(out, 1000); os.makedirs(f'{OUT}/collage', exist_ok=True); c.save(f'{OUT}/collage/{name}.webp', 'WEBP', quality=82, method=6); done.append((name, out.size, c.size))
for d in done: print(*d)
