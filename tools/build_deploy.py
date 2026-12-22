"""Rebuild deploy/index.html from index.html.

Links still waiting for a real URL (href="TODO-...") are kept in index.html and left out of deploy/.
Everything else is copied as-is. The build refuses to write if any project card still has
placeholder text in it ("[", "X%", "Y%" or "TODO" in what a visitor would read).
Usage (from the project root): python3 tools/build_deploy.py"""
import re, html, sys

src = open('index.html', encoding='utf-8').read()
link = re.compile(r'<a\b[^>]*\bhref="TODO[^"]*"[^>]*>.*?</a>', re.S)

def text(m): return html.unescape(re.sub(r'<[^>]+>', ' ', m))

bad = []
for card in re.findall(r'<article class="card[^"]*"[^>]*>.*?</article>', src, re.S):
    t = text(card)
    if re.search(r'\[|\bX%|\bY%|TODO', t):
        bad.append(re.search(r'id="([^"]+)"', card).group(1))
if bad:
    sys.exit(f'placeholder text in card(s): {", ".join(bad)}. deploy/ not written.')

links = link.findall(src)
out = link.sub('', src)
out = out.replace('<div class="plinks"></div>', '')               # no empty button row
open('deploy/index.html', 'w', encoding='utf-8').write(out)

print('deploy/index.html written.')
print(f'{len(links)} TODO link(s) left out:'); [print('  -', re.search(r'href="([^"]+)"', l).group(1)) for l in links]
