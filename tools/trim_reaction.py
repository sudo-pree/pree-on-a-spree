"""Shorten the swe reaction to a single "yay": play from the neutral start up to the first fist-pump peak, hold, play back
down to the nearest smiling, fists-lowered, eyes-open frame, and hold it. Keeps only the frames that sequence uses and
renumbers them; the manifest gets a `sequence` (play order) the page follows. Run after extract_frames.py.

Peak and hold frames come from tools/swe_frames_to_peak.png: the side-of-frame skin height (fists) first peaks at frame 36;
frame 27 is the nearest earlier frame with fists down, smile 0.84 and both blink scores < 0.2 (0.09 / 0.17)."""
import json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "public" / "frames" / "swe"
MAN = ROOT / "public" / "frames" / "manifest.json"
PEAK, SMILE, HOLD_PEAK = 36, 27, 4                     # frame indices in the full 55-frame export; peak hold = 4 frames @24 fps (~167 ms)
FWD = list(range(0, 27, 2)) + list(range(27, PEAK + 1))  # the slow head-tilt at 2x, the fist rise at full rate
REV = [34, 32, 30, 28, SMILE]                          # back down to the smile
m = json.loads(MAN.read_text()); r = m["reactions"]["swe"]
assert r["count"] == 55, "run on the full 55-frame swe export"
keep = sorted(set(FWD + REV))
new = {old: i for i, old in enumerate(keep)}
tmp = D.parent / "swe_tmp"; tmp.mkdir(exist_ok=True)
for old in keep: shutil.copy(D / f"{old:03d}.webp", tmp / f"{new[old]:03d}.webp")
shutil.rmtree(D); tmp.rename(D)
seq = [new[k] for k in FWD] + [new[PEAK]] * HOLD_PEAK + [new[k] for k in REV]
src = r["source_frames"]
r.update(count=len(keep), source_frames=[src[k] for k in keep], sequence=seq,
         sequence_note="one fist-pump: forward to the first peak (frame %d), hold ~%d ms, back down to a smiling frame (%d), held" % (PEAK, round(HOLD_PEAK * 1000 / 24), SMILE),
         held_frame=new[SMILE], held_blink=[0.093, 0.175], held_smile=0.838)
r.pop("held_frame_swap", None)
MAN.write_text(json.dumps(m, indent=1))
print("kept", len(keep), "frames; sequence", len(seq), "steps =", round(len(seq) / 24, 3), "s; held frame", new[SMILE])
