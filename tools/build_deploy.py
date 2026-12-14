"""Rebuild deploy/index.html from index.html.

Two kinds of not-yet-real content are kept in index.html (so they show up, highlighted, while editing) and left out of deploy/:
  * links still waiting for a real URL: href="TODO-..."
  * metrics not measured yet: a clause wrapped in <span class="ph">...</span>, or a whole bullet <li class="ph-li">...</li>
  * optimization-ledger rows not filled in yet: <tr class="ph-row">...</tr> (a ledger left with no rows is dropped whole;
    the same goes for an incident log, <ul class="ilog">, left with no entries)
  * a line not written yet: <p class="... ph-p">...</p> (e.g. a "What I learned" still waiting for its text)
Everything else is copied as-is. Usage (from the project root): python3 tools/build_deploy.py"""
import re, html

src = open('index.html', encoding='utf-8').read()
link = re.compile(r'<a\b[^>]*\bhref="TODO[^"]*"[^>]*>.*?</a>', re.S)
li = re.compile(r'<li class="ph-li">.*?</li>', re.S)
span = re.compile(r'<span class="ph">.*?</span>', re.S)
row = re.compile(r'<tr class="ph-row">.*?</tr>', re.S)
empty_ledger = re.compile(r'<details class="ledger">(?:(?!</details>).)*?(?:<tbody></tbody>|<ul class="ilog"></ul>).*?</details>', re.S)
para = re.compile(r'<p class="[^"]*\bph-p\b[^"]*">.*?</p>', re.S)

def text(m): return html.unescape(re.sub(r'<[^>]+>', '', m)).strip()

links, bullets, clauses = link.findall(src), li.findall(src), span.findall(src)
out = link.sub('', src)
out = li.sub('', out)
out = span.sub('', out)
paras = para.findall(out)
out = para.sub('', out)
rows = row.findall(out)
out = row.sub('', out)
ledgers = len(empty_ledger.findall(out))
out = empty_ledger.sub('', out)
out = out.replace('<div class="plinks"></div>', '')               # no empty button row
out = re.sub(r'<ul class="pts"></ul>', '', out)                    # (a list emptied entirely)
open('deploy/index.html', 'w', encoding='utf-8').write(out)

print('deploy/index.html written.')
print(f'{len(links)} TODO link(s) left out:'); [print('  -', re.search(r'href="([^"]+)"', l).group(1)) for l in links]
print(f'{len(bullets)} placeholder bullet(s) left out:'); [print('  -', text(b)) for b in bullets]
print(f'{len(clauses)} placeholder clause(s) left out:'); [print('  -', text(c)) for c in clauses]
print(f'{len(paras)} unwritten line(s) left out:'); [print('  -', text(x)) for x in paras]
print(f'{len(rows)} unfilled ledger row(s) left out:'); [print('  -', ' · '.join(x for x in (text(c) for c in re.findall(r'<t[hd][^>]*>.*?</t[hd]>', r, re.S)[:2]))) for r in rows]
print(f'{ledgers} empty ledger(s) left out entirely.')
left = sorted(set(re.findall(r'\[[^\]\n<>]{1,120}\]', re.sub(r'<script[\s\S]*?</script>|<style[\s\S]*?</style>', '', out))))
print('bracketed placeholders still in deploy/:', left or 'none')
