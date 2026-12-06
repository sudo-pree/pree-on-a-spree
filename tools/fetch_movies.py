"""Local build step: look up each film on TMDB and save ONLY metadata (title, year, tmdb_id, poster_path) to public/data/movies.json.
The site loads posters straight from TMDB's image CDN; no image files are downloaded or stored here.
The API Read Access Token is read from .env (TMDB_TOKEN); it is never printed and never written anywhere else.
Usage: .venv/bin/python tools/fetch_movies.py"""
import json, os, sys, urllib.parse, urllib.request
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def token():
    for line in open(os.path.join(ROOT,'.env'),encoding='utf-8'):
        k,_,v=line.strip().partition('=')
        if k=='TMDB_TOKEN':return v.strip().strip('"\'')
    sys.exit('TMDB_TOKEN missing from .env')
TOK=token()
def api(path,**q):
    url='https://api.themoviedb.org/3'+path+'?'+urllib.parse.urlencode(q)
    req=urllib.request.Request(url,headers={'Authorization':'Bearer '+TOK,'Accept':'application/json'})
    with urllib.request.urlopen(req,timeout=20) as r:return json.load(r)
# group, title, year, original language (ISO 639-1) where it helps, optional display title
FILMS=[('south','777 Charlie',2022,'kn'),('south','Athadu',2005,'te'),('south','Eega',2012,'te'),('south','Baththa',2026,'ta'),('south','Oh! Baby',2019,'te'),
 ('south','Deiva Thirumagal',2011,'ta','Deiva Thirumagal (Nanna)'),('south','Saivam',2014,'ta'),('south','Chithha',2023,'ta'),('south','Meiyazhagan',2024,'ta'),
 ('hindi','Queen',2014,'hi'),('hindi','Stanley Ka Dabba',2011,'hi'),('hindi','Chillar Party',2011,'hi'),('hindi','English Vinglish',2012,'hi'),('hindi','Hindi Medium',2017,'hi'),
 ('hindi','Jab We Met',2007,'hi'),('hindi','Rockstar',2011,'hi'),('hindi','Barfi!',2012,'hi'),('hindi','Chhichhore',2019,'hi'),
 ('intl','An Education',2009,None),('intl','The Great Beauty',2013,None),('intl','Before Sunrise',1995,None),('intl','Mona Lisa Smile',2003,None),
 ('intl','Stealing Beauty',1996,None),('intl','The Age of Innocence',1993,None),('intl','The Talented Mr. Ripley',1999,None),('intl','Hidden Figures',2016,None)]
def pick(title,year,lang):
    """search by title + year; prefer the original language when given; returns (best, confidence note)"""
    res=[]
    for q in ({'query':title,'primary_release_year':year},{'query':title,'year':year},{'query':title}):
        res=api('/search/movie',include_adult='false',language='en-US',**q).get('results',[])
        if res:break
    if not res:return None,'NO MATCH'
    yr=lambda m:int((m.get('release_date') or '0')[:4] or 0)
    def score(m):
        s=0
        if yr(m)==year:s+=4
        elif abs(yr(m)-year)==1:s+=2
        if lang and m.get('original_language')==lang:s+=3
        t=title.lower().strip('!').replace('!','')
        if t in (m.get('title','').lower().replace('!',''),m.get('original_title','').lower().replace('!','')):s+=2
        return s+min(m.get('popularity',0),50)/100
    res.sort(key=score,reverse=True);best=res[0];note=''
    if yr(best)!=year:note+=f'year differs ({yr(best) or "?"}) '
    if lang and best.get('original_language')!=lang:note+=f'language {best.get("original_language")} '
    if len(res)>1 and score(res[1])>=score(best)-.5:note+=f'close alternative: {res[1].get("title")} ({yr(res[1]) or "?"}, id {res[1]["id"]}) '
    if not best.get('poster_path'):note+='no poster '
    return best,note.strip() or 'ok'
out=[];rows=[]
for g,title,year,lang,*disp in FILMS:
    best,note=pick(title,year,lang);show=disp[0] if disp else title
    if best is None:
        out.append({'group':g,'title':show,'year':year,'tmdb_id':None,'poster_path':None});rows.append((title,year,'—','—','—',note));continue
    out.append({'group':g,'title':show,'year':year,'tmdb_id':best['id'],'poster_path':best.get('poster_path')})
    rows.append((title,year,best['id'],best.get('original_title',''),(best.get('release_date') or '')[:10],note))
os.makedirs(os.path.join(ROOT,'public/data'),exist_ok=True)
json.dump(out,open(os.path.join(ROOT,'public/data/movies.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1)
w=[max(len(str(r[i])) for r in rows+[('Title','Year','TMDB id','Original title','Released','Check')]) for i in range(6)]
for r in [('Title','Year','TMDB id','Original title','Released','Check')]+rows:print(' | '.join(str(c).ljust(w[i]) for i,c in enumerate(r)))
