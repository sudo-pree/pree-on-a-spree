# Agent task: animated character + palette for the puzzle portfolio

I have an existing single-file portfolio at index.html (vanilla HTML/CSS/JS, no framework). Its hero is a 2x2 jigsaw puzzle (Data Science top-left, Software Eng. top-right, ML Eng. bottom-left, MLOps bottom-right) that assembles around an animated character, then shows "Pravallika = Puzzle". The character is currently a placeholder SVG (#av inside #char). Replace it with my real animated character and retheme the site to the palette below. Keep all existing behaviour and content unless told otherwise.

## Inputs
- public/character.png - base portrait on a flat green-screen (#00FF00) background
- public/clips/look.mp4 - her gaze glances through: center, up, upper-right, right, lower-right, down, lower-left, left, upper-left, up, center (directions from the viewer's side)
- public/clips/ds.mp4, swe.mp4, mle.mp4, ops.mp4, cheer.mp4 - 3-second reactions, each starting from the neutral pose

If any input is missing, stop and tell me which one before writing code.

## Part A - Offline frame pipeline (Python, run once)
Set up a virtual environment (.venv, Python 3.11) and install requirements.txt. Write tools/extract_frames.py using OpenCV, NumPy, Pillow and MediaPipe:
1. Inspect each video (frame count, fps, resolution) and save a contact sheet of every 8th frame to tools/contact_<clip>.png.
2. Chroma-key the green background to transparency: an HSV key around #00FF00 with a 1-2 px feathered edge, plus de-spill that neutralises leftover green on hair and skin edges. Protect the burgundy sweater, gold earrings and gold pendant necklace from the key. Crop every frame of every clip to one shared bounding box, so she never shifts position between clips.
3. look.mp4: save the neutral frame (closest to frame 0) as public/frames/look/center.webp. Measure head direction per frame with MediaPipe Face Mesh (nose tip relative to face center, giving yaw and pitch, then an angle with atan2). Resample 64 frames evenly around the 360-degree trajectory (about 5.6 degrees apart), picking for each target angle the frame whose measured angle is closest: public/frames/look/00.webp to 63.webp. Write public/frames/manifest.json with each frame's measured angle.
4. Each reaction clip: export frames at 24 fps to public/frames/<clip>/000.webp onwards, and record frame counts in the manifest.
5. WebP with alpha, quality 82, max 720 px tall. Report the total size and keep the whole set under about 12 MB.

Show me the contact sheets and three cut-out sample frames before starting Part B.

## Part B - Renderer in index.html
Hard constraints:
- Never play or seek the MP4s in the browser. Use only the pre-extracted WebP frames, drawn to a <canvas> that replaces #av inside #char.
- Draw exactly one frame per tick at 100% opacity. No alpha blending between frames (it causes double-face ghosting).
- No CSS 3D transforms (perspective, rotateX, rotateY) on the canvas or its containers.
- Preload look/ frames first, then reaction frames in the background. Until look/ is ready, or if any frame set fails to load, keep showing the existing SVG character.

Behaviour:
- Tracking: in a requestAnimationFrame loop, take the angle from her face center to the cursor (atan2), smooth it with a shortest-path circular lerp (factor about 0.22), and draw the nearest of the 64 frames. When the cursor is within about 12% of the viewport of her face, or before the pointer has moved, draw center.webp so she makes eye contact.
- Hovering or keyboard-focusing a piece plays its reaction once at 24 fps (ds = Data Science, swe = Software Eng., mle = ML Eng., ops = MLOps) and holds the last frame while the piece stays hovered. On leave, let the clip finish, then return to the nearest tracking frame.
- On load, keep the existing puzzle assembly: show center.webp while the pieces fly in, play cheer when the puzzle locks, then hand over to tracking. "Replay the puzzle" repeats this.
- On touch devices, tapping a piece plays its reaction, then scrolls to that section (as now).
- Keep the effects the site draws, layered above the canvas and positioned from her head: spinning stars for ds (#F59E0B), sparkles for swe (#FACC15), floating hearts for mle (#C2410C), and confetti in the four piece accent colors for cheer.
- prefers-reduced-motion: no tracking or playback. Show center.webp, and show a reaction's last frame as a still on hover.

## Part C - Retheme (light mode)
```css
:root {
  --bg-canvas:#FDFBF3; --bg-card:#F3F7EF; --bg-card-elevated:#FFFFFF; --border-subtle:#DCE5D5;
  --text-primary:#142119; --text-secondary:#47554C; --text-muted:#718076;
  --accent-action:#15803D; --accent-action-hover:#166534; --accent-action-soft:#DCFCE7;
  --accent-butter:#FACC15; --accent-butter-soft:#FEF9C3; --accent-butter-text:#854D0E;
}
```
- Page background --bg-canvas with a subtle sage dot grid (#CBD5C0 at 35% opacity). In the hero, behind the puzzle, add two soft blurred washes: butter rgba(253,224,71,0.25) top-left and sage rgba(134,239,172,0.22) bottom-right.
- Headings --text-primary, body --text-secondary. Buttons and links: --accent-action with white text, hover --accent-action-hover. Tech-stack tags: #E6F0E4 background with #166534 text.
- Cards: --bg-card-elevated with a 1px --border-subtle border. On hover, the border and offset shadow take that section's piece accent.
- Puzzle pieces (resting fill, then hover border and section accent):
  - Software Eng.: #FEF9C3, #D97706
  - Data Science: #ECFCCB, #4D7C0F
  - ML Eng.: #DCFCE7, #15803D
  - MLOps: #FFEDD5, #C2410C
  Piece labels in --text-primary. On hover a piece gets a 3px border in its accent and lifts slightly. Each section's top rule and puzzle icon use its piece accent.
- "How I build with AI": change from the dark band to a --bg-card band. Keep the terminal window dark (#142119), with butter #FACC15 for the typing cursor and the active step tab.
- Every text color and every white-on-accent button must pass WCAG AA contrast.

## Done when
- Her head follows the cursor smoothly in every direction, with no jumps, ghosting or lag.
- Each piece triggers its own reaction, and leaving returns smoothly to tracking.
- It works in Chrome, Safari, Firefox and on a phone.
- Lighthouse performance is 90 or higher on desktop.
