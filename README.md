# Pree on a spree

A single-page, vintage-magazine-style portfolio: an animated character, puzzle-piece sections for each role, postcards, a scrapbook corkboard and a sketchbook gallery. Plain HTML, CSS and JavaScript, with no framework and no build step.

**Live:** https://pree-on-a-spree.pages.dev

## Layout
```
index.html     the site (edit this one)
public/        the full asset library used while working on the site
deploy/        what Cloudflare Pages serves: index.html + only the assets the page uses
tools/         Python scripts that cut art and extract the character frames, plus notes (*.md)
```

## Preview locally
```
python3 -m http.server 8000
```
Then open http://localhost:8000.

## Update the live site
1. **Edit** `index.html` (and add any new assets under `public/`).
2. **Rebuild `deploy/`**: run `python3 tools/build_deploy.py` (it copies `index.html` to `deploy/index.html` and leaves out any link still marked `TODO`), and copy any new or changed asset to the same path under `deploy/public/`.
3. **Push**: `git add -A && git commit -m "…" && git push`. Cloudflare Pages deploys automatically (build command: none, output directory: `deploy`).

Never commit `.env`. The TMDB token stays in it and is used only by the local `tools/fetch_movies.py` script.
