"""建立書店效應新字池：JMdict 詞條 × wordfreq 真實詞頻（兩者皆 CC BY-SA）。
輸出 data/disc_pool.json：[[詞, 讀音, zipf, 類別, 英文釋義], ...]"""
import sqlite3, gzip, shutil, json, re, os
from wordfreq import get_frequency_dict
import math
_FD = get_frequency_dict('ja', 'best')
def zipf_frequency(w, lang): f = _FD.get(w, 0); return math.log10(f) + 9 if f else 0
if not os.path.exists('/tmp/jm.sqlite'):
    shutil.copyfileobj(gzip.open('data/jm.sqlite.gz'), open('/tmp/jm.sqlite', 'wb'))
c = sqlite3.connect('/tmp/jm.sqlite')
NG = re.compile(r'\b(sex|sexual|rape|porn|genital|penis|vagina|erotic|obscene|prostitut\w*|semen|masturbat\w*|nude|naked|corpse|suicide|slur|derogatory|vulgar|breasts?|buttocks|anus|feces|urine|urinat\w*)\b', re.I)
K = re.compile(r'[一-鿿々]'); KATA = re.compile(r'^[゠-ヿー]+$')
yoji = set(json.load(open('data/yoji.json', encoding='utf-8'))) if os.path.exists('data/yoji.json') else set()
forms = {}
for f, i in c.execute("select f,id from f"):
    forms.setdefault(i, []).append(f)
out, seen = [], set()
rows = {i: (r, g) for i, r, g in c.execute("select id,r,g from e")}
for i, fs in forms.items():
    r, g = rows.get(i, ('', ''))
    reading = (r or '').split(';')[0].split('、')[0]
    best = None
    for f in fs:
        if f in seen or KATA.match(f): continue
        kan = bool(K.search(f)); mim = bool(re.match(r'^([ぁ-ん]{2})\1$', f))
        if not (kan or mim): continue
        z = zipf_frequency(f, 'ja')
        if best is None or z > best[1]: best = (f, z, kan, mim)
    if not best: continue
    f, z, kan, mim = best
    if not (2.6 <= z <= 4.7) or len(f) > 10: continue
    if NG.search(g or ''): continue   # 唔推介性、暴力等不宜字詞
    cat = '四字熟語' if f in yoji or (len(f) == 4 and all(K.match(x) for x in f) and z < 3.6) else '擬聲擬態' if mim else '慣用句' if re.search(r'[をがにで].+', f) and len(f) >= 4 else ''
    seen.add(f)
    out.append([f, reading, round(z, 2), cat, (g or '')[:60]])
out.sort(key=lambda x: -x[2])
json.dump(out, open('data/disc_pool.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print(len(out), out[:3], out[-3:])
from collections import Counter; print(Counter(x[3] for x in out))
