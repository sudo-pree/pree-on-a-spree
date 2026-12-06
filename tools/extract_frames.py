#!/usr/bin/env python3
"""Offline frame pipeline for the puzzle-portfolio character (Part A).

Run once from the project root with the project venv:

    .venv/bin/python tools/extract_frames.py --select-only   # review: selected_<clip>.png + exact size, writes nothing to public/
    .venv/bin/python tools/extract_frames.py                 # export public/frames/ + manifest.json

Steps
  1. Inspect each clip and write tools/contact_<clip>.png (every 8th raw frame).
  2. Remove the baked-in watermarks, chroma-key the #00FF00 screen to alpha
     (HSV hard key + linear green-dominance alpha, guided-filter edge softening),
     alpha-proportional despill, protect the burgundy sweater and gold jewellery,
     and crop every frame of every clip to one shared bounding box.
  3. look.mp4 -> public/frames/look/center.webp plus 64 frames 00..63 resampled
     evenly around the measured 360-degree head trajectory (MediaPipe
     FaceLandmarker, the Tasks-API successor of Face Mesh).
  4. Reaction clips: detect where motion starts, keep first movement through the
     final held pose (clip end), drop excluded glitch frames, and sample that
     segment evenly down to ~48-60 frames -> public/frames/<clip>/000.webp..
  5. WebP with alpha, quality 82, 540 px tall by default; manifest.json + size report.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "public" / "clips"
FRAMES_DIR = ROOT / "public" / "frames"
TOOLS_DIR = ROOT / "tools"
MODEL_PATH = TOOLS_DIR / "models" / "face_landmarker.task"

CLIPS = ["look", "ds", "swe", "mle", "ops", "cheer", "smile"]
REACTIONS = ["ds", "swe", "mle", "ops", "cheer"]
# Output folder -> source clip, mapped by gesture (not filename):
#   swe = excited fists (mle.mp4), mle = adoring hand-on-cheek (swe.mp4)
SOURCE_CLIP = {"ds": "ds", "swe": "mle", "mle": "swe", "ops": "ops", "cheer": "cheer", "smile": "smile"}
REACTIONS = REACTIONS + ["smile"]        # smile = load-in clip (camera-facing smile); exported like a reaction
# Clips shot with different framing are similarity-warped (scale + shift, from face landmarks on their
# first frame) onto the reference clip's 960x960 frame before keying, so every clip shares one crop.
ALIGN_TO = {"smile": "look"}
ALIGN_LANDMARKS = [33, 133, 362, 263, 1, 152, 10, 234, 454, 61, 291]   # eye corners, nose, chin, forehead, cheeks, mouth
N_LOOK = 64
OUT_FPS = 24
WEBP_QUALITY = 82
DEFAULT_HEIGHT = 540
BBOX_PAD = 6  # px of transparent margin around the union bounding box

# Source frames never to use. ds.mp4 has an AI-render glitch (pupil turns into a
# white blob) at frames 56-58, 65-67 and 70-73; the whole 54-74 window is excluded.
EXCLUDE = {"ds": set(range(54, 75))}
# Source frames dropped after even sampling (keyed hand kept an olive tint).
# Keyed by source clip; cheer outputs 10, 20, 26, 28 of the approved selection.
DROP_AFTER_SAMPLING = {"cheer": {26, 46, 58, 62}}
REACTION_MIN, REACTION_MAX = 48, 60
MOTION_START_THRESH = 2.0  # mean abs grey-level change vs frame 0 (0-255 scale, 240px proxy)

CREAM = (0xFD, 0xFB, 0xF3)
INK = (0x14, 0x21, 0x19)


# --------------------------------------------------------------------------- io
def read_frames(clip: str):
    """Yield (index, timestamp_seconds, BGR frame); clips in ALIGN_TO come back aligned to the shared frame."""
    if clip not in ALIGN_TO:
        yield from _read_raw(clip)
        return
    sc, tx, ty, bg, (h, w) = align_params(clip)
    M_ = np.float32([[sc, 0, tx], [0, sc, ty]])
    for i, t, f in _read_raw(clip):
        f = remove_watermarks(f, region=(0.86, 0.995, 0.80, 0.99))      # its own mark position, before the warp
        yield i, t, cv2.warpAffine(f, M_, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


_ALIGN = {}


def align_params(clip):
    """Scale + shift mapping clip frame 0 onto ALIGN_TO[clip] frame 0 (least squares on face landmarks)."""
    if clip not in _ALIGN:
        ref = next(_read_raw(ALIGN_TO[clip]))[2]
        src = remove_watermarks(next(_read_raw(clip))[2], region=(0.86, 0.995, 0.80, 0.99))
        mp, lm = make_landmarker()

        def pts(img):
            L = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).face_landmarks[0]
            hh, ww = img.shape[:2]
            return np.array([[L[k].x * ww, L[k].y * hh] for k in ALIGN_LANDMARKS])
        a, b = pts(src), pts(ref)
        lm.close()
        am, bm = a.mean(0), b.mean(0)
        sc = float(np.sum((a - am) * (b - bm)) / np.sum((a - am) ** 2))
        tx, ty = (bm - sc * am).tolist()
        resid = float(np.sqrt(np.mean(np.sum((sc * a + [tx, ty] - b) ** 2, axis=1))))
        hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
        hard = (hsv[..., 0] >= 42) & (hsv[..., 0] <= 82) & (hsv[..., 1] >= 95) & (hsv[..., 2] >= 70)
        bg = tuple(int(v) for v in np.median(src[hard], axis=0))
        _ALIGN[clip] = (sc, tx, ty, bg, ref.shape[:2])
        print(f"[align] {clip}.mp4 {src.shape[1]}x{src.shape[0]} -> {ALIGN_TO[clip]} frame: scale {sc:.4f}, "
              f"shift ({tx:.1f}, {ty:.1f}), landmark residual {resid:.2f}px, screen BGR {bg}")
    return _ALIGN[clip]


def _read_raw(clip: str):
    cap = cv2.VideoCapture(str(CLIPS_DIR / f"{clip}.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {clip}.mp4")
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        yield i, t, frame
        i += 1
    cap.release()


def inspect(clip: str) -> dict:
    cap = cv2.VideoCapture(str(CLIPS_DIR / f"{clip}.mp4"))
    info = {
        "frames_reported": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 3),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


# ---------------------------------------------------------------- contact sheets
def sheet(tiles: list[Image.Image], tile: int, cols: int, bg=(40, 40, 40)) -> Image.Image:
    rows = math.ceil(len(tiles) / cols)
    th = tiles[0].height
    out = Image.new("RGB", (cols * tile, rows * th), bg)
    for k, im in enumerate(tiles):
        out.paste(im, ((k % cols) * tile, (k // cols) * th))
    return out


def label(im: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(text) + 6, 16], fill=(0, 0, 0))
    d.text((3, 2), text, fill=(255, 255, 255))
    return im


def contact_sheet(clip: str, every: int = 8, tile: int = 240, cols: int = 4) -> tuple[int, float]:
    tiles, n, last_t = [], 0, 0.0
    for i, t, f in read_frames(clip):
        n, last_t = i + 1, t
        if i % every:
            continue
        im = Image.fromarray(cv2.cvtColor(cv2.resize(f, (tile, tile), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        tiles.append(label(im, f"#{i:03d} {t:5.2f}s"))
    sheet(tiles, tile, cols).save(TOOLS_DIR / f"contact_{clip}.png", optimize=True)
    return n, last_t


# ------------------------------------------------------------------- watermarks
def remove_watermarks(bgr: np.ndarray, region=(0.915, 0.985, 0.82, 0.985)) -> np.ndarray:
    """Inpaint the white 'Dreamina AI' mark (bottom-right, partly on the sweater).

    The faint 'AI' badge (top-left) sits on pure green and is removed later by
    the small-island cleanup, so only the bottom-right mark needs work.
    """
    h, w = bgr.shape[:2]
    y0, y1, x0, x1 = int(h * region[0]), int(h * region[1]), int(w * region[2]), int(w * region[3])
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 150) & (hsv[..., 1] < 110)).astype(np.uint8) * 255
    if m.any():
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        bgr = bgr.copy()
        bgr[y0:y1, x0:x1] = cv2.inpaint(roi, m, 4, cv2.INPAINT_TELEA)
    return bgr


# ------------------------------------------------------------------------ keyer
def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 2, eps: float = 2e-3) -> np.ndarray:
    """He et al. guided filter (grey guide); edge-aware smoothing of the matte."""
    mI, mp_ = _box(guide, r), _box(src, r)
    cov = _box(guide * src, r) - mI * mp_
    var = _box(guide * guide, r) - mI * mI
    a = cov / (var + eps)
    b = mp_ - a * mI
    return _box(a, r) * guide + _box(b, r)


def key_frame(bgr: np.ndarray) -> np.ndarray:
    """Return a straight-alpha RGBA uint8 image with the green screen removed."""
    bgr = remove_watermarks(bgr)
    f = bgr.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # 1. hard HSV key around #00FF00 (OpenCV hue 60 = green)
    hard = (hh >= 42) & (hh <= 82) & (ss >= 95) & (vv >= 70)
    hard = cv2.morphologyEx(hard.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    # this frame's actual screen colour (BGR) - varies a little between clips
    S = np.median(f[hard], axis=0) if hard.sum() > 1000 else np.array([0.05, 1.0, 0.07], np.float32)
    gS = float(S[1] - max(S[0], S[2]))

    # 2. alpha linear in green dominance: screen -> 0, no excess green -> 1
    gdom = g - np.maximum(r, b)
    hi, lo = 0.90 * gS, 0.03
    alpha = np.clip((hi - gdom) / (hi - lo), 0.0, 1.0)
    alpha[hard] = 0.0

    # 3. protect burgundy sweater + gold jewellery away from the screen edge
    #    (red+green blends read as "gold" hue right at the border)
    red = ((hh <= 12) | (hh >= 165)) & (ss >= 60)
    gold = (hh > 12) & (hh <= 35) & (ss >= 50) & (vv >= 90) & (r > g)
    dist = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 3)
    protect = (red | gold) & (dist >= 3)
    alpha[protect] = 1.0

    # 4. keep the subject: drop specks and the top-left badge (small islands)
    solid = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    if n > 1:
        keep_ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2500]
        keep = cv2.dilate(np.isin(lab, keep_ids).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        alpha[~keep] = 0.0

    # 5. soften stepped hair edges: guided filter on the matte + ~1 px feather
    grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    alpha = np.clip(guided_filter(grey, alpha, 2, 2e-3), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    alpha[alpha < 0.03] = 0.0
    alpha[alpha > 0.97] = 1.0
    alpha[protect & (dist >= 4)] = 1.0

    # 6. alpha-proportional despill: remove (1 - a) * screen colour, un-premultiply
    a3 = alpha[..., None]
    F = (f - (1.0 - a3) * S[None, None, :]) / np.maximum(a3, 0.08)
    F = np.clip(np.where(a3 >= 0.999, f, F), 0.0, 1.0)
    Fb, Fg, Fr = F[..., 0], F[..., 1], F[..., 2]
    # residual spill: cap green at avg(R, B) (kills olive), floor it so
    # over-unmixing never turns dark hair edges magenta
    g_lo = 0.85 * np.minimum(Fr, Fb)
    g_hi = np.maximum(0.5 * (Fr + Fb), g_lo)
    gl = np.clip(Fg, g_lo, g_hi)
    # motion-blurred skin next to the screen (waving hand) keeps a yellow-olive
    # cast while still opaque; pull its green toward the skin ratio
    warm = (Fr > gl) & (gl > Fb)
    skin_cap = np.maximum(0.55 * Fr + 0.25 * Fb, Fb)
    gl = np.where((dist < 16) & warm & ~protect, np.minimum(gl, skin_cap), gl)
    Fg = np.where(protect, f[..., 1], gl)

    out = np.dstack([Fr, Fg, Fb, alpha])
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def alpha_bbox(rgba: np.ndarray):
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


# ----------------------------------------------------------------- head pose
def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not MODEL_PATH.exists():
        raise SystemExit(f"missing {MODEL_PATH} (download face_landmarker.task from MediaPipe)")
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return mp, vision.FaceLandmarker.create_from_options(opts)


# Face Mesh indices: 1 nose tip, 234/454 cheek extremes, 10 forehead, 152 chin
def head_offset(mp, lm_model, bgr):
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res = lm_model.detect(img)
    if not res.face_landmarks:
        return None
    L = res.face_landmarks[0]
    cx = (L[234].x + L[454].x) / 2
    cy = (L[10].y + L[152].y) / 2
    fw = abs(L[454].x - L[234].x)
    fh = abs(L[152].y - L[10].y)
    return float((L[1].x - cx) / fw), float((L[1].y - cy) / fh)  # yaw (+ right), pitch (+ down)


def face_geometry(mp, lm_model, bgr, box):
    """Face centre and size in the cropped output frame, as 0..1 fractions."""
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    L = lm_model.detect(img).face_landmarks[0]
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = box
    fx = lambda x: (x * W - x0) / (x1 - x0)
    fy = lambda y: (y * H - y0) / (y1 - y0)
    return {
        "cx": round(fx((L[234].x + L[454].x) / 2), 4),
        "cy": round(fy((L[10].y + L[152].y) / 2), 4),
        "w": round(abs(L[454].x - L[234].x) * W / (x1 - x0), 4),
        "h": round(abs(L[152].y - L[10].y) * H / (y1 - y0), 4),
        "eyes_y": round(fy((L[159].y + L[386].y) / 2), 4),
    }


# Straight-on test: head yaw/pitch from the pose matrix (degrees), iris position
# inside each eye (0.5 = centred), blink and smile from the blendshapes.
BLINK_MAX = 0.35


def frontal_metrics(mp, lm_model, bgr):
    res = lm_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    L = res.face_landmarks[0]
    R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
    bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
    ratio = lambda p, a, b, ax: (getattr(L[p], ax) - getattr(L[a], ax)) / (getattr(L[b], ax) - getattr(L[a], ax))
    return {
        "yaw": math.degrees(math.asin(-R[2, 0])),
        "pitch": math.degrees(math.atan2(R[2, 1], R[2, 2])),
        "iris_x": (ratio(468, 33, 133, "x") + ratio(473, 362, 263, "x")) / 2,
        "iris_y": (ratio(468, 159, 145, "y") + ratio(473, 386, 374, "y")) / 2,
        "blink_l": bs["eyeBlinkLeft"],
        "blink_r": bs["eyeBlinkRight"],
        "blink": max(bs["eyeBlinkLeft"], bs["eyeBlinkRight"]),
        "smile": (bs["mouthSmileLeft"] + bs["mouthSmileRight"]) / 2,
    }


EYES_OPEN = 0.2      # both eyeBlink scores below this = eyes clearly open (idle frames, swap-ins)
EYES_SHUT = 0.35     # any eyeBlink score above this = eyes closing/closed; swap-ins must be at or below it
_METRICS = {}


def clip_metrics(clip):
    """FaceLandmarker metrics (pose, iris, blink L/R, smile) for every frame of a clip; cached."""
    if clip not in _METRICS:
        mp, lm = make_landmarker()
        _METRICS[clip] = [frontal_metrics(mp, lm, f) for _, _, f in read_frames(clip)]
        lm.close()
    return _METRICS[clip]


def eyes_open(m) -> bool:
    return bool(m) and m["blink_l"] < EYES_OPEN and m["blink_r"] < EYES_OPEN


def not_shut(m) -> bool:
    return bool(m) and m["blink"] <= EYES_SHUT


def nearest_open(fm, j, lo, hi):
    """Nearest frame to j (within lo..hi) whose eyes are not closing (both blinks <= EYES_SHUT)."""
    for d in range(1, hi - lo + 1):
        for k in (j - d, j + d):
            if lo <= k <= hi and not_shut(fm[k]):
                return k
    return j


def frontal_score(m) -> float:
    """Lower = more frontal head and eyes. 5 deg of head turn ~ 3% iris offset ~ 1 point."""
    return (abs(m["yaw"]) / 5 + abs(m["pitch"]) / 5
            + abs(m["iris_x"] - 0.5) / 0.03 + abs(m["iris_y"] - 0.5) / 0.03)


def rounded(m):
    return {k: round(float(v), 3) for k, v in m.items()}


R_LOOP = 0.45        # normalised head radius that counts as "looking away" (plot shading)
R_START = 0.85       # sweep starts at the first frame of the full "up" (drops the centre->up lead-in)
R_GAZE_END = 0.6     # sweep ends at the last frame whose head+eyes gaze is still clearly away
IRIS_GAIN = 4.0      # weight of iris offset when combining head + eyes into a gaze direction
COMPASS = ["up", "upper-right", "right", "lower-right", "down", "lower-left", "left", "upper-left"]
PLATEAU_TOL = 1.5    # deg: a held pose at a compass angle anchors at the END of the hold


def median5(x: np.ndarray) -> np.ndarray:
    pad = np.pad(x, 2, mode="edge")
    return np.array([np.median(pad[i:i + 5]) for i in range(len(x))])


def select_look(look, box):
    """Return (center_frame, picks, info) for the 64-direction look set.

    Mapping is monotonic in time: smoothed per-frame head angles only locate the
    8 compass anchors; slots between anchors are filled by linear interpolation
    in TIME, so walking around the circle always plays the footage forwards
    (wrapping once, from the end of the sweep back to the start of the up-hold).
    """
    mp, lm = make_landmarker()
    offs = [head_offset(mp, lm, f) for _, _, f in look]
    fm = clip_metrics("look")
    ranked = sorted((frontal_score(m), i) for i, m in enumerate(fm) if m)
    center_idx = next(i for _, i in ranked if eyes_open(fm[i]))     # most frontal with both eyes clearly open
    center_candidates = [{"frame": i, "score": round(sc, 3), **rounded(fm[i]), "eyes_open": eyes_open(fm[i])}
                         for sc, i in ranked[:6]]
    face = face_geometry(mp, lm, look[center_idx][2], box)
    lm.close()
    if any(o is None for o in offs):
        raise SystemExit("face not found in some look frames")
    raw = np.array(offs)
    n = len(raw)

    # Normalise yaw and pitch about her NEUTRAL face (the centre frame), with a
    # separate range on each side: yaw swings ~10x more than pitch, and she turns
    # further right than left, so a symmetric range would skew every angle.
    neutral = raw[center_idx]
    lo, hi = np.percentile(raw, 2, axis=0), np.percentile(raw, 98, axis=0)
    vec = np.where(raw >= neutral, (raw - neutral) / (hi - neutral), (raw - neutral) / (neutral - lo))
    radius = np.hypot(vec[:, 0], vec[:, 1])
    angle = np.degrees(np.arctan2(-vec[:, 1], vec[:, 0])) % 360   # viewer space, CCW, 0 = right

    # Gaze = head + eyes. At the end of look.mp4 her eyes return to the camera
    # (frame ~106) while her head is still turned, so head radius alone would keep
    # the near-straight return frames in the sweep.
    iris = np.array([[m["iris_x"], m["iris_y"]] for m in fm])
    gaze = vec + IRIS_GAIN * (iris - iris[center_idx])
    gaze_r = np.hypot(gaze[:, 0], gaze[:, 1])
    # The sweep: first full "up" .. last frame still looking away. Excludes the
    # centre->up lead-in and the return-to-centre tail.
    L0 = int(np.where(radius >= R_START)[0][0])
    L1 = int(np.where(gaze_r >= R_GAZE_END)[0][-1])
    unwrapped = np.degrees(np.unwrap(np.radians(angle[L0:L1 + 1])))
    unwrapped += 360 * round((90 - unwrapped[0]) / 360)            # start near +90 (up)
    smooth = median5(unwrapped)
    sm = np.full(n, np.nan)
    sm[L0:L1 + 1] = smooth

    # Compass anchors in time order. Clockwise = decreasing angle: up 90, upper-right 45 ... upper-left -225
    anchors = []
    prev = L0 - 1
    for k, name in enumerate(COMPASS):
        t = 90 - 45 * k
        idx = [i for i in range(prev + 1, L1 + 1) if sm[i] <= t]
        if not idx:
            if k == len(COMPASS) - 1:      # head stops short of upper-left (her eyes do the rest): end of sweep
                anchors.append(L1)
                break
            raise SystemExit(f"sweep never reaches {name} ({t % 360} deg)")
        i = idx[0]
        if i > prev + 1 and abs(sm[i - 1] - t) < abs(sm[i] - t):
            i -= 1
        while i + 1 <= L1 and abs(sm[i + 1] - t) <= PLATEAU_TOL:    # held pose -> end of hold
            i += 1
        anchors.append(i)
        prev = i

    # Segments between consecutive anchors; the last one wraps: upper-left -> end of sweep,
    # then start of sweep -> up anchor (the only footage between upper-left and up).
    seg_frames = [list(range(anchors[k], anchors[k + 1] + 1)) for k in range(7)]
    seg_frames.append(list(range(anchors[7], L1 + 1)) + list(range(L0, anchors[0] + 1)))
    per = N_LOOK // 8
    slot_src = {}
    slot_seg = {}
    for k in range(8):
        fr = seg_frames[k]
        for j in range(per):
            target = (90 - 45 * k - j * 45 / per) % 360
            slot = int(round(target / (360 / N_LOOK))) % N_LOOK
            slot_src[slot] = fr[int(round(j / per * (len(fr) - 1)))]
            slot_seg[slot] = f"{COMPASS[k]} -> {COMPASS[(k + 1) % 8]}"

    # closed eyes in a tracking slot -> nearest open-eyed frame next to it in time (keeps time order)
    # Walk the circle in time order so a swap never steps back behind the previous slot.
    blink_swaps = []
    up_slot = N_LOOK // 4
    walk0 = [slot_src[(up_slot - s_) % N_LOOK] for s_ in range(N_LOOK)]
    wrap_at = next((s_ for s_ in range(1, N_LOOK) if walk0[s_] < walk0[s_ - 1]), None)   # from the ORIGINAL table
    prev = None
    for s_ in range(N_LOOK):
        k = (up_slot - s_) % N_LOOK
        if s_ == wrap_at:                                  # the single wrap (end of sweep -> start of up-hold)
            prev = None
        j = slot_src[k]
        if prev is not None and j < prev:                  # an earlier swap moved past this slot's frame
            j = slot_src[k] = prev
        if fm[j]["blink"] > EYES_SHUT:
            lo_ = prev if prev is not None else L0
            before = next((i for i in range(j - 1, lo_ - 1, -1) if not_shut(fm[i])), None)
            after = next((i for i in range(j + 1, L1 + 1) if not_shut(fm[i])), None)
            opts = [i for i in (before, after) if i is not None]
            j2 = min(opts, key=lambda i: (abs(i - j), i)) if opts else j
            blink_swaps.append({"slot": k, "from": j, "to": j2, "blink_from": round(fm[j]["blink"], 3),
                                "blink_to": round(fm[j2]["blink"], 3)})
            slot_src[k] = j = j2
        prev = j

    # verify: clockwise from the up slot, source frames never go back in time except one wrap
    up_slot = N_LOOK // 4
    walk = [slot_src[(up_slot - s) % N_LOOK] for s in range(N_LOOK)]
    wraps = sum(1 for a, b in zip(walk, walk[1:]) if b < a)
    assert wraps <= 1, f"look mapping not monotonic ({wraps} reversals)"

    picks = []
    for k in range(N_LOOK):
        j = slot_src[k]
        picks.append({
            "file": f"{k:02d}.webp",
            "target_deg": round(k * 360 / N_LOOK, 3),
            "angle_deg": round(float(sm[j] % 360) if not np.isnan(sm[j]) else float(angle[j]), 2),
            "source_frame": j,
            "t": round(look[j][1], 3),
            "segment": slot_seg[k],
            "blink": round(fm[j]["blink"], 3),
            "blink_l": round(fm[j]["blink_l"], 3),
            "blink_r": round(fm[j]["blink_r"], 3),
        })

    # Where does the measured (smoothed) angle run backwards (counter-clockwise) inside the sweep?
    reversals = []
    i = L0
    while i < L1:
        if sm[i + 1] > sm[i]:
            j = i
            while j < L1 and sm[j + 1] >= sm[j]:
                j += 1
            if sm[j] - sm[i] >= 3:
                reversals.append({"frames": [i, j], "t": [round(look[i][1], 2), round(look[j][1], 2)],
                                  "deg": round(float(sm[j] - sm[i]), 1)})
            i = j
        i += 1
    closed = [i for i in range(L0, L1 + 1) if fm[i]["blink"] >= BLINK_MAX]

    info = {
        "center": "center.webp",
        "center_source_frame": center_idx,
        "center_candidates": center_candidates,
        "blink_swaps": blink_swaps,
        "center_metrics": {**rounded(fm[center_idx]), "score": round(frontal_score(fm[center_idx]), 3)},
        "frame0_metrics": {**rounded(fm[0]), "score": round(frontal_score(fm[0]), 3)},
        "face": face,  # centre frame, fractions of the output frame (for tracking origin + effects)
        "count": N_LOOK,
        "angle_convention": "degrees, viewer space: 0=right, 90=up, 180=left, 270=down (counter-clockwise); "
                            "slot k shows target_deg = k * 5.625",
        "mapping": "time-monotonic: compass anchors from 5-frame-median angles, slots filled linearly in time",
        "sweep": [L0, L1],
        "anchors": {name: {"frame": a, "t": round(look[a][1], 3), "angle_deg": round(float(sm[a] % 360), 2)}
                    for name, a in zip(COMPASS, anchors)},
        "measured_reversals": reversals,
        "eyes_closed_frames_in_sweep": closed,
        "normalisation": {"neutral_frame": center_idx, "yaw_neutral": round(float(neutral[0]), 4),
                          "pitch_neutral": round(float(neutral[1]), 4),
                          "yaw_range": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
                          "pitch_range": [round(float(lo[1]), 4), round(float(hi[1]), 4)]},
        "frames": picks,
        "per_source_frame": [
            {"frame": i, "t": round(look[i][1], 3), "yaw": round(float(vec[i, 0]), 4),
             "pitch": round(float(vec[i, 1]), 4), "angle_deg": round(float(angle[i]), 2),
             "smoothed_deg": None if np.isnan(sm[i]) else round(float(sm[i] % 360), 2),
             "radius": round(float(radius[i]), 4), "gaze_radius": round(float(gaze_r[i]), 4),
             "blink": round(fm[i]["blink"], 3)}
            for i in range(n)
        ],
    }
    print(f"[look] sweep frames {L0}-{L1}; anchors " +
          ", ".join(f"{nm} #{a}" for nm, a in zip(COMPASS, anchors)))
    print(f"[look] 64 slots from {len(set(slot_src.values()))} distinct frames; clockwise walk wraps {wraps}x")
    print(f"[look] closed-eye slot swaps: " + (", ".join(f"slot {b['slot']} #{b['from']}->#{b['to']}" for b in blink_swaps) or "none"))
    print(f"[look] measured reversals: {reversals or 'none'}; eyes closed in sweep: {closed}")
    print(f"[look] center: frame #{center_idx} (score {frontal_score(fm[center_idx]):.2f}; "
          f"frame 0 scored {frontal_score(fm[0]):.2f})")
    plot_look_angles(look, angle, sm, radius, fm, anchors, picks, (L0, L1))
    with open(TOOLS_DIR / "look_slots.txt", "w") as fh:
        fh.write("slot  target   source  time    measured  segment\n")
        for k in [(N_LOOK // 4 - s) % N_LOOK for s in range(N_LOOK)]:
            p = picks[k]
            fh.write(f"{k:>4}  {p['target_deg']:>6.1f}  #{p['source_frame']:<5} {p['t']:>5.2f}s  "
                     f"{p['angle_deg']:>7.1f}  {p['segment']}{'  (eyes closed)' if p['blink'] >= BLINK_MAX else ''}\n")
    return center_idx, picks, info


def plot_look_angles(look, angle, sm, radius, fm, anchors, picks, sweep):
    """tools/look_angles.png: measured angle vs source frame, plus slot -> frame (old vs new)."""
    from PIL import ImageFont
    try:
        font = ImageFont.load_default(size=14)
        small = ImageFont.load_default(size=12)
    except TypeError:
        font = small = ImageFont.load_default()
    n = len(angle)
    W, H = 1500, 1110
    im = Image.new("RGB", (W, H), (253, 251, 243))
    d = ImageDraw.Draw(im)
    ink, grid, mute = (20, 33, 25), (220, 229, 213), (95, 110, 100)

    # ---- panel 1: angle vs frame
    x0, y0, pw, ph = 80, 60, 1380, 520
    X = lambda f: x0 + f / (n - 1) * pw
    Y = lambda a: y0 + ph - a / 360 * ph
    d.text((x0, 18), "look.mp4: head direction per source frame (0=right, 90=up, 180=left, 270=down)", font=font, fill=ink)
    for a in range(0, 361, 45):
        d.line([(x0, Y(a)), (x0 + pw, Y(a))], fill=grid)
        d.text((x0 - 40, Y(a) - 7), f"{a}", font=small, fill=mute)
    for f in range(0, n, 12):
        d.line([(X(f), y0), (X(f), y0 + ph)], fill=grid)
        d.text((X(f) - 18, y0 + ph + 6), f"#{f} {look[f][1]:.1f}s", font=small, fill=mute)
    d.rectangle([x0, y0, X(sweep[0]), y0 + ph], fill=(238, 238, 232))
    d.rectangle([X(sweep[1]), y0, x0 + pw, y0 + ph], fill=(238, 238, 232))
    d.text((x0 + 4, y0 + ph - 40), "excluded:\ncentre->up lead-in", font=small, fill=mute)
    d.text((X(sweep[1]) + 4, y0 + ph - 40), "excluded:\nreturn to centre", font=small, fill=mute)
    d.rectangle([X(sweep[0]), y0, X(sweep[1]), y0 + ph], outline=(134, 239, 172))
    for f in range(n):
        if fm[f]["blink"] >= BLINK_MAX:
            d.rectangle([X(f) - 3, y0 + ph - 10, X(f) + 3, y0 + ph], fill=(194, 65, 12))
    for f in range(n):  # raw measured angle; faded when near centre (direction meaningless)
        c = (71, 85, 76) if radius[f] >= R_LOOP else (190, 200, 190)
        d.ellipse([X(f) - 3, Y(angle[f]) - 3, X(f) + 3, Y(angle[f]) + 3], outline=c)
    for f in range(n - 1):  # smoothed
        if not np.isnan(sm[f]) and not np.isnan(sm[f + 1]):
            a1, a2 = sm[f] % 360, sm[f + 1] % 360
            if abs(a1 - a2) < 180:
                d.line([(X(f), Y(a1)), (X(f + 1), Y(a2))], fill=(21, 128, 61), width=3)
    for nm, a in zip(COMPASS, anchors):
        d.line([(X(a), y0), (X(a), y0 + ph)], fill=(217, 119, 6), width=1)
        d.text((X(a) + 3, y0 + 4 + 16 * (COMPASS.index(nm) % 2)), nm, font=small, fill=(133, 77, 14))
    d.text((x0, y0 + ph + 28), "o raw measured angle (grey = near centre)    green = 5-frame median    "
           "orange lines = compass anchors    red ticks = eyes closed    green box = sweep",
           font=small, fill=mute)

    # ---- panel 2: slot -> source frame, clockwise from up; old (red) vs new (green)
    x0, y0, pw, ph = 80, 690, 1380, 370
    old = None
    try:
        old = json.loads((FRAMES_DIR / "manifest.json").read_text())["look"]["frames"]
    except Exception:
        pass
    up = N_LOOK // 4
    order = [(up - s) % N_LOOK for s in range(N_LOOK)]
    XS = lambda s: x0 + s / (N_LOOK - 1) * pw
    YF = lambda f: y0 + ph - f / (n - 1) * ph
    d.text((x0, y0 - 34), "64-slot table walked clockwise from 'up': source frame per slot. Must rise (one wrap). "
           "red = old nearest-angle table, green = new time-monotonic table", font=font, fill=ink)
    for f in range(0, n, 20):
        d.line([(x0, YF(f)), (x0 + pw, YF(f))], fill=grid)
        d.text((x0 - 40, YF(f) - 7), f"#{f}", font=small, fill=mute)
    for s, slot in enumerate(order):
        if s % 8 == 0:
            d.line([(XS(s), y0), (XS(s), y0 + ph)], fill=grid)
            d.text((XS(s) + 2, y0 + ph + 6), f"{COMPASS[s // 8]} (slot {slot})", font=small, fill=mute)
    for series, col in ([[old[s]["source_frame"] for s in order], (194, 65, 12)] if old else [None, None],
                        [[picks[s]["source_frame"] for s in order], (21, 128, 61)]):
        if series is None:
            continue
        for s in range(N_LOOK):
            d.ellipse([XS(s) - 4, YF(series[s]) - 4, XS(s) + 4, YF(series[s]) + 4], fill=col)
            if s and series[s] >= series[s - 1]:
                d.line([(XS(s - 1), YF(series[s - 1])), (XS(s), YF(series[s]))], fill=col, width=2)
    im.save(TOOLS_DIR / "look_angles.png", optimize=True)


# ------------------------------------------------------------ reaction selection
def select_reaction(clip: str, frames) -> dict:
    """Motion start -> clip end (final held pose), minus exclusions, sampled evenly."""
    grey = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (240, 240), interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
            for _, _, f in frames]
    d0 = np.array([np.abs(x - grey[0]).mean() for x in grey])
    moving = np.where(d0 >= MOTION_START_THRESH)[0]
    first_move = int(moving[0]) if len(moving) else 0
    start = max(0, first_move - 1)  # one neutral lead-in frame so playback starts from rest
    end = len(frames) - 1           # final held pose runs to the end of every clip
    excl = EXCLUDE.get(clip, set())
    allowed = [i for i in range(start, end + 1) if i not in excl]
    n = int(np.clip(round(len(allowed) / 2), REACTION_MIN, REACTION_MAX))
    n = min(n, len(allowed))
    pos = np.linspace(0, len(allowed) - 1, n)
    src = [allowed[int(round(p))] for p in pos]
    dropped = sorted(DROP_AFTER_SAMPLING.get(clip, set()) & set(src))
    src = [j for j in src if j not in dropped]
    n = len(src)
    span = frames[end][1] - frames[start][1] + 1.0 / OUT_FPS
    return {
        "first_motion_frame": first_move,
        "segment": [start, end],
        "excluded": sorted(excl & set(range(start, end + 1))),
        "dropped_after_sampling": dropped,
        "source_frames": src,
        "count": n,
        "source_span_s": round(span, 3),
        "native_fps": round(n / span, 2),  # rate that reproduces the original speed
    }


# ----------------------------------------------------------------------- export
def encode_webp(rgba: np.ndarray, box, size) -> bytes:
    x0, y0, x1, y1 = box
    im = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=WEBP_QUALITY, method=4)  # method 6 is ~25x slower for ~7% smaller
    return buf.getvalue()


def cutout_on(rgba: np.ndarray, box, size, bg) -> Image.Image:
    x0, y0, x1, y1 = box
    cut = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA").resize(size, Image.LANCZOS)
    return Image.alpha_composite(Image.new("RGBA", size, bg + (255,)), cut).convert("RGB")


def idle_candidates_sheet(manifest, box, size):
    """tools/idle_candidates.png: top-6 center (= still pose) candidates with blink/smile scores, pick marked."""
    from PIL import ImageFont
    try:
        font, small = ImageFont.load_default(size=15), ImageFont.load_default(size=13)
    except TypeError:
        font = small = ImageFont.load_default()
    F = manifest["look"]["face"]
    cx, cy, fw = F["cx"] * size[0], F["cy"] * size[1], F["w"] * size[0]
    tw = 230
    rows = [("center.webp (load start + still/idle pose): most frontal, both eyes open (blink < %.2f)" % EYES_OPEN,
             [("look", c["frame"], c) for c in manifest["look"]["center_candidates"]],
             ("look", manifest["look"]["center_source_frame"]))]
    W = 6 * (tw + 10) + 10
    out = Image.new("RGB", (W, len(rows) * (tw + 150) + 20), (253, 251, 243))
    d = ImageDraw.Draw(out)
    frames_cache = {}
    for r, (title, cands, pick) in enumerate(rows):
        y0 = 10 + r * (tw + 150)
        d.text((10, y0), title, font=font, fill=INK)
        for k, (clip, i, c) in enumerate(cands):
            if clip not in frames_cache:
                frames_cache[clip] = {j: f for j, _, f in read_frames(clip)}
            full = cutout_on(key_frame(frames_cache[clip][i]), box, size, CREAM)
            face = full.crop((int(cx - fw * .9), int(cy - fw), int(cx + fw * .9), int(cy + fw * .8))).resize((tw, tw), Image.LANCZOS)
            x = 10 + k * (tw + 10)
            out.paste(face, (x, y0 + 26))
            picked = (clip, i) == tuple(pick)
            col = (21, 128, 61) if picked else ((194, 65, 12) if not c["eyes_open"] else (220, 229, 213))
            d.rectangle([x - 3, y0 + 23, x + tw + 2, y0 + 28 + tw], outline=col, width=5 if picked else 3)
            ty = y0 + 34 + tw
            d.text((x, ty), f"{clip}.mp4 #{i}" + ("   PICKED" if picked else ""), font=font, fill=(21, 128, 61) if picked else INK)
            d.text((x, ty + 20), f"blink L {c['blink_l']:.2f}  R {c['blink_r']:.2f}", font=small,
                   fill=(194, 65, 12) if not c["eyes_open"] else INK)
            d.text((x, ty + 38), f"smile {c['smile']:.2f}  frontal {c['score']:.2f}", font=small, fill=INK)
            d.text((x, ty + 56), "eyes open" if c["eyes_open"] else "rejected: eyes not open", font=small,
                   fill=(21, 128, 61) if c["eyes_open"] else (194, 65, 12))
    out.save(TOOLS_DIR / "idle_candidates.png", optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="output height (max 720)")
    ap.add_argument("--select-only", action="store_true",
                    help="write tools/selected_<clip>.png and report exact size; do not touch public/frames")
    ap.add_argument("--skip-contact", action="store_true")
    args = ap.parse_args()
    out_h = min(720, args.height)

    missing = [c for c in CLIPS if not (CLIPS_DIR / f"{c}.mp4").exists()]
    if missing:
        raise SystemExit(f"missing clips: {missing}")

    # 1. inspect + contact sheets
    for c in CLIPS:
        info = inspect(c)
        if not args.skip_contact:
            n, last_t = contact_sheet(c)
            info.update(frames_decoded=n, duration_s=round(last_t + 1 / max(info["fps"], 1), 3))
        print(f"[inspect] {c}: {info}")

    # 2. shared bounding box over every keyed frame of every clip
    box = None
    for c in CLIPS:
        for _, _, f in read_frames(c):
            box = union(box, alpha_bbox(key_frame(f)))
    H, W = next(read_frames(CLIPS[0]))[2].shape[:2]
    x0, y0, x1, y1 = box
    box = (int(max(0, x0 - BBOX_PAD)), int(max(0, y0 - BBOX_PAD)),
           int(min(W, x1 + BBOX_PAD)), int(min(H, y1 + BBOX_PAD)))
    bw, bh = box[2] - box[0], box[3] - box[1]
    oh = min(out_h, bh)
    ow = int(round(bw * oh / bh))
    size = (ow, oh)
    print(f"[bbox] source {box} ({bw}x{bh}) -> output {ow}x{oh}")

    outputs: dict[str, bytes] = {}  # relative path -> encoded webp
    manifest = {
        "version": 2,
        "width": ow,
        "height": oh,
        "source_box": {"x": box[0], "y": box[1], "w": bw, "h": bh, "src_w": W, "src_h": H},
        "fps": OUT_FPS,
        "look": {},
        "reactions": {},
    }

    # 3. look set (selection unchanged; re-keyed and re-encoded at the new size)
    look = list(read_frames("look"))
    center_idx, picks, manifest["look"] = select_look(look, box)
    keyed = {}
    for j in {center_idx, *[p["source_frame"] for p in picks]}:
        keyed[j] = key_frame(look[j][2])
    outputs["look/center.webp"] = encode_webp(keyed[center_idx], box, size)
    old_center = keyed.get(0)
    if old_center is None:
        old_center = key_frame(look[0][2])

    # Her still/idle pose IS the load-start frame (center.webp): idle, rest after cheer, eye contact, reduced motion.
    cm = manifest["look"]["center_metrics"]
    manifest["idle"] = {"still": "look/center.webp", "source_clip": "look.mp4", "source_frame": center_idx,
                        "blink": [cm["blink_l"], cm["blink_r"]], "eyes_open": cm["blink_l"] < EYES_OPEN and cm["blink_r"] < EYES_OPEN}
    print(f"[idle] still pose = look/center.webp (look.mp4 #{center_idx}), blink L {cm['blink_l']:.3f} R {cm['blink_r']:.3f}")
    for p in picks:
        outputs[f"look/{p['file']}"] = encode_webp(keyed[p["source_frame"]], box, size)
    samples = {"look_center": keyed[center_idx]}
    compare = [("old center: look #0", old_center), (f"center + still pose: look #{center_idx}", keyed[center_idx])]
    del keyed

    # 4. reactions
    tile_w = 180
    tile_h = int(round(tile_w * oh / ow))
    for c in REACTIONS:
        srcclip = SOURCE_CLIP[c]
        frames = list(read_frames(srcclip))
        sel = select_reaction(srcclip, frames)
        fmc = clip_metrics(srcclip)
        last = sel["source_frames"][-1]
        if fmc[last]["blink"] > EYES_SHUT:                     # held frame mid-blink -> nearest open-eyed earlier frame
            j2 = nearest_open(fmc, last, sel["segment"][0], last)
            src = [j for j in sel["source_frames"][:-1] if j < j2] + [j2]
            sel["held_frame_swap"] = {"from": last, "to": j2, "blink_from": round(fmc[last]["blink"], 3),
                                      "blink_to": round(fmc[j2]["blink"], 3)}
            sel["source_frames"], sel["count"] = src, len(src)
            print(f"[{c}] held frame #{last} blink {fmc[last]['blink']:.2f} -> #{j2} (blink {fmc[j2]['blink']:.2f})")
        sel["held_blink"] = [round(fmc[sel["source_frames"][-1]]["blink_l"], 3), round(fmc[sel["source_frames"][-1]]["blink_r"], 3)]
        if c == "smile":
            # frame she holds when the last piece locks: both eyes open, smiling, frontal; the page plays this clip
            # at its native speed during the flight, so prefer frames it reaches around the lock
            def rank(k, j):
                m = fmc[j]
                return frontal_score(m) + 5 * (1 - m["smile"]) + (0 if 14 <= k <= 28 else 3)   # ~1.2-2.3 s at its native ~12 fps
            ok = [(rank(k, j), k, j) for k, j in enumerate(sel["source_frames"]) if eyes_open(fmc[j]) and fmc[j]["smile"] >= 0.8]
            _, hk, hj = min(ok)
            m = fmc[hj]
            sel["hold"] = {"index": hk, "source_frame": hj, "blink": [round(m["blink_l"], 3), round(m["blink_r"], 3)],
                           "smile": round(m["smile"], 3), "frontal": round(frontal_score(m), 3)}
            print(f"[smile] hold frame {hk:03d}.webp (source #{hj}): blink L {m['blink_l']:.3f} R {m['blink_r']:.3f}, "
                  f"smile {m['smile']:.2f}, frontal {frontal_score(m):.2f}")
        sel = {"source_clip": f"{srcclip}.mp4", **sel}
        tiles = []
        for k, j in enumerate(sel["source_frames"]):
            rgba = key_frame(frames[j][2])
            outputs[f"{c}/{k:03d}.webp"] = encode_webp(rgba, box, size)
            tiles.append(label(cutout_on(rgba, box, (tile_w, tile_h), CREAM), f"{k:02d} <- #{j:03d}"))
            if c == "cheer" and k == len(sel["source_frames"]) // 3:
                samples[f"cheer_{k:03d}"] = rgba
            if c == "swe" and k == len(sel["source_frames"]) - 1:
                samples[f"swe_{k:03d}"] = rgba
        sheet(tiles, tile_w, 10, bg=(200, 200, 200)).save(TOOLS_DIR / f"selected_{c}.png", optimize=True)
        manifest["reactions"][c] = {**sel, "fps": OUT_FPS, "pattern": "{:03d}.webp"}
        nbytes = sum(len(v) for k, v in outputs.items() if k.startswith(c + "/"))
        print(f"[{c} <- {srcclip}.mp4] motion from #{sel['first_motion_frame']}, segment {sel['segment']}, "
              f"excluded {len(sel['excluded'])}, -> {sel['count']} frames "
              f"(span {sel['source_span_s']}s; {sel['count'] / OUT_FPS:.2f}s at 24 fps, "
              f"native {sel['native_fps']} fps), {nbytes / 1e6:.2f} MB")

    # review samples: cut-out over checkerboard, cream and ink
    samples_dir = TOOLS_DIR / "samples"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir()
    checker = Image.new("RGBA", size)
    cd = ImageDraw.Draw(checker)
    for yy in range(0, size[1], 16):
        for xx in range(0, size[0], 16):
            cd.rectangle([xx, yy, xx + 16, yy + 16],
                         fill=(200, 200, 200, 255) if (xx // 16 + yy // 16) % 2 else (255, 255, 255, 255))
    for name, rgba in samples.items():
        x0, y0, x1, y1 = box
        cut = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA").resize(size, Image.LANCZOS)
        pane = Image.new("RGB", (size[0] * 3, size[1]))
        for k, bg in enumerate([checker, Image.new("RGBA", size, CREAM + (255,)),
                                Image.new("RGBA", size, INK + (255,))]):
            pane.paste(Image.alpha_composite(bg, cut).convert("RGB"), (k * size[0], 0))
        pane.save(samples_dir / f"preview_{name}.png", optimize=True)

    # side-by-side: face close-up over a full-frame thumbnail, on cream
    tw = 380
    tiles = []
    for name, rgba in compare:
        full = cutout_on(rgba, box, size, CREAM)
        F = manifest["look"]["face"]
        cx, cy, fw = F["cx"] * size[0], F["cy"] * size[1], F["w"] * size[0]
        face = full.crop((int(cx - fw), int(cy - fw * 1.05), int(cx + fw), int(cy + fw * .95))).resize((tw, tw), Image.LANCZOS)
        t = Image.new("RGB", (tw, tw + 300), CREAM)
        t.paste(face, (0, 22)); t.paste(full.resize((300, 285), Image.LANCZOS), ((tw - 300) // 2, tw + 12))
        ImageDraw.Draw(t).text((6, 5), name, fill=INK)
        tiles.append(t)
    sheet(tiles, tw + 8, len(tiles), bg=(200, 200, 200)).save(samples_dir / "idle_frames.png", optimize=True)
    idle_candidates_sheet(manifest, box, size)

    total = sum(len(v) for v in outputs.values())
    look_bytes = sum(len(v) for k, v in outputs.items() if k.startswith("look/"))
    print(f"[size] {len(outputs)} webp files, {total / 1e6:.2f} MB total "
          f"(look {look_bytes / 1e6:.2f} MB, {total / len(outputs) / 1024:.1f} KB avg) at {ow}x{oh}")

    if args.select_only:
        print("[select-only] public/frames left untouched")
        return
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    for rel, data in outputs.items():
        p = FRAMES_DIR / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest["blink"] = {                                   # eyeBlinkLeft / eyeBlinkRight per source frame
        "note": "per clip, per source frame: [eyeBlinkLeft, eyeBlinkRight] from MediaPipe FaceLandmarker blendshapes",
        **{f"{c}.mp4": [[round(m["blink_l"], 3), round(m["blink_r"], 3)] if m else None for m in clip_metrics(c)]
           for c in CLIPS}}
    (FRAMES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=lambda o: o.item()))
    print(f"[export] wrote {len(outputs)} files + manifest.json to {FRAMES_DIR}")


if __name__ == "__main__":
    main()
