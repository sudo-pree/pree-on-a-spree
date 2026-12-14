"""Rebuild deploy/index.html from index.html.

Two kinds of not-yet-real content are kept in index.html (so they show up, highlighted, while editing) and left out of deploy/:
  * links still waiting for a real URL: href="TODO-..."
  * metrics not measured yet: a clause wrapped in <span class="ph">...</span>, or a whole bullet <li class="ph-li">...</li>
Everything else is copied as-is. Usage (from the project root): python3 tools/build_deploy.py"""
import re, html

src = open('index.html', encoding='utf-8').read()
link = re.compile(r'<a\b[^>]*\bhref="TODO[^"]*"[^>]*>.*?</a>', re.S)
li = re.compile(r'<li class="ph-li">.*?</li>', re.S)
span = re.compile(r'<span class="ph">.*?</span>', re.S)

def text(m): return html.unescape(re.sub(r'<[^>]+>', '', m)).strip()

links, bullets, clauses = link.findall(src), li.findall(src), span.findall(src)
out = link.sub('', src)
out = li.sub('', out)
out = span.sub('', out)
out = out.replace('<div class="plinks"></div>', '')               # no empty button row
out = re.sub(r'<ul class="pts"></ul>', '', out)                    # (a list emptied entirely)
open('deploy/index.html', 'w', encoding='utf-8').write(out)

print('deploy/index.html written.')
print(f'{len(links)} TODO link(s) left out:'); [print('  -', re.search(r'href="([^"]+)"', l).group(1)) for l in links]
print(f'{len(bullets)} placeholder bullet(s) left out:'); [print('  -', text(b)) for b in bullets]
print(f'{len(clauses)} placeholder clause(s) left out:'); [print('  -', text(c)) for c in clauses]
left = sorted(set(re.findall(r'\[[^\]\n<>]{1,120}\]', re.sub(r'<script[\s\S]*?</script>|<style[\s\S]*?</style>', '', out))))
print('bracketed placeholders still in deploy/:', left or 'none')
