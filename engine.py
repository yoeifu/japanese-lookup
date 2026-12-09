"""日語分析引擎：分詞、辭書形、變形分析、重音（字典＋規則推算）。"""
import os
import re
import json as _json_mod
from functools import lru_cache

import math

import pyopenjtalk

try:
    from wordfreq import get_frequency_dict
    _FREQ = get_frequency_dict("ja", "best")
except Exception:
    _FREQ = {}


def freq_info(*forms):
    """wordfreq（CC BY-SA 4.0）嘅 Zipf 頻率 → 1 至 5 粒星。"""
    best = max((_FREQ.get(f, 0) for f in forms if f), default=0)
    if not best:
        return None
    z = round(math.log10(best * 1e9), 2)
    stars = 5 if z >= 5 else 4 if z >= 4 else 3 if z >= 3 else 2 if z >= 2 else 1
    return {"stars": stars, "zipf": z}

DATA = os.path.join(os.path.dirname(__file__), "data", "accents.txt")

# ---------- 假名工具 ----------
SMALL = set("ァィゥェォャュョヮぁぃぅぇぉゃゅょゎ")


def kata2hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def clean_pron(p: str) -> str:
    return p.replace("’", "").replace("'", "")


def morae(kana: str):
    out = []
    for c in kana:
        if c in SMALL and out:
            out[-1] += c
        else:
            out.append(c)
    return out


# ---------- 重音字典（Kanjium, CC BY-SA 4.0）----------
ACC = {}


def _load():
    if ACC or not os.path.exists(DATA):
        return
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            word, reading, acc = parts
            ACC.setdefault(word, []).append((reading or word, acc))


_load()

# 同音詞索引（讀音 → 詞）
BY_READING = {}
for _w, _lst in ACC.items():
    for _r, _a in _lst:
        _h = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in _r)
        BY_READING.setdefault((_w, _h), _a)

# 同音詞索引（JMdict）：每個讀音 → 詞條（同一詞條嘅不同寫法唔算同音詞）
try:
    HOMO = _json_mod.load(open(os.path.join(os.path.dirname(__file__), "data", "homo.json"), encoding="utf-8"))
except Exception:
    HOMO = {}


def _f(w):
    try:
        return _FREQ.get(w, 0) if _FREQ else 0
    except Exception:
        return 0


@lru_cache(maxsize=20000)
def _default_read(w):
    try:
        return kata2hira("".join(f["read"] for f in feats(w)))
    except Exception:
        return ""


def kanji_forms(lemma, reading_hira, limit=3):
    """假名寫的詞：列出可能的漢字寫法（按詞頻排序）。"""
    if not lemma or re.search(r"[一-鿿々]", lemma):
        return []
    out = []
    ents = HOMO.get(reading_hira, [])
    for e in ents:
        head = e["good"][0] if e["good"] else None
        if head and (len(ents) == 1 or _f(head) >= 1e-7) and head not in out:
            out.append(head)
    out.sort(key=lambda w: -_f(w))
    return out[:limit]


def script_usage(lemma, reading_hira):
    """日本人寫這個詞時多用假名定漢字（wordfreq 詞頻比較）。"""
    ents = HOMO.get(reading_hira, [])
    if not ents:
        return None
    is_kana = not re.search(r"[一-鿿々]", lemma)
    if is_kana:
        mine = max(ents, key=lambda e: max([_f(w) for w in e["good"]] + [0]))
    else:
        cand = [e for e in ents if lemma in e["all"]]
        if not cand:
            return None
        mine = cand[0]
    heads = [max(e["good"], key=_f) for e in ents if e["good"]]
    total = sum(_f(h) for h in heads)
    kanji = max(mine["good"], key=_f) if mine["good"] else None
    if not kanji or total <= 0:
        return None
    # 同讀音有其他常用詞時，假名寫法無法分辨，不計
    if _f(kanji) / total < 0.8:
        return None
    a, b = _f(kanji), _f(reading_hira)
    if a + b <= 0:
        return None
    kana_pct = round(b / (a + b) * 100)
    label = "多寫假名" if kana_pct >= 70 else "多寫漢字" if kana_pct <= 30 else "假名漢字皆常見"
    return {"label": label, "kana_pct": kana_pct, "kanji": kanji, "kana": reading_hira}


@lru_cache(maxsize=50000)
def orig_read(w):
    try:
        return kata2hira("".join(f["read"] for f in feats(w)))
    except Exception:
        return w


import sqlite3 as _sqlite3
_JM_GZ = os.path.join(os.path.dirname(__file__), "data", "jm.sqlite.gz")
_JM_PATH = "/tmp/jm.sqlite"


def _jm_ready():
    """GitHub 網頁上載限 25MB，所以詞典以 gzip 存放，首次使用時解壓到 /tmp。"""
    if not os.path.exists(_JM_PATH) and os.path.exists(_JM_GZ):
        import gzip, shutil
        with gzip.open(_JM_GZ, "rb") as a, open(_JM_PATH + ".part", "wb") as b:
            shutil.copyfileobj(a, b)
        os.replace(_JM_PATH + ".part", _JM_PATH)
    return os.path.exists(_JM_PATH)


@lru_cache(maxsize=20000)
def jm_lookup(form):
    """JMdict 詞義（英文），回傳 [(讀音, 解釋)]，最多 3 條。"""
    try:
        if not _jm_ready():
            return []
        con = _sqlite3.connect(f"file:{_JM_PATH}?mode=ro", uri=True)
        ids = [r[0] for r in con.execute("select id from f where f=?", (form,)).fetchall()]
        scored = []
        for i in ids[:30]:
            forms = [r[0] for r in con.execute("select f from f where id=?", (i,)).fetchall()]
            r, g = con.execute("select r, g from e where id=?", (i,)).fetchone()
            # 以該詞條最常用寫法的詞頻排序（例：もの → 物 排第一，不是終助詞もの）
            kan = [x for x in forms if re.search(r"[一-鿿々]", x)]
            score = max([_f(x) for x in kan] + [0]) if kan else _f(forms[0]) * 0.5
            scored.append((score, r, g))
        con.close()
        scored.sort(key=lambda x: -x[0])
        return [(r, g) for _, r, g in scored[:3]]
    except Exception:
        return []


def related_words(word, limit=3):
    """查不到的詞：找出包含它全部漢字（按次序）的常用辭典詞，例：前宙 → 前方宙返り（如有收錄）。"""
    ks = [c for c in word if re.match(r"[一-鿿々]", c)]
    if len(ks) < 2 or not _jm_ready():
        return []
    try:
        con = _sqlite3.connect(f"file:{_JM_PATH}?mode=ro", uri=True)
        pat = "%" + "%".join(ks) + "%"
        rows = [r[0] for r in con.execute("select distinct f from f where f like ? limit 200", (pat,)).fetchall()]
        if not rows:  # 退而求其次：包含第一個和最後一個漢字
            pat = "%" + ks[0] + "%" + ks[-1] + "%"
            rows = [r[0] for r in con.execute("select distinct f from f where f like ? limit 200", (pat,)).fetchall()]
        con.close()
    except Exception:
        return []
    rows = [w for w in rows if w != word and len(w) <= len(word) + 5]
    rows.sort(key=lambda w: -_f(w))
    return [w for w in rows if _f(w) > 0][:limit]


def homophones(word, reading_hira, limit=8):
    entries = HOMO.get(reading_hira, [])
    cands = []
    for e in entries:
        head = None
        for w in e["good"]:
            if (w, reading_hira) in BY_READING:
                head = w
                break
        cands.append((e, head))
    mine = [i for i, (e, _) in enumerate(cands) if word in e["all"]]
    if not mine and cands:
        # 用假名寫或者寫法唔喺詞典：當最常用嗰個詞條係本詞
        best = max(range(len(cands)), key=lambda i: max([_f(w) for w in cands[i][0]["good"]] + [0]))
        mine = [best]
    out = []
    for i, (e, head) in enumerate(cands):
        if i in mine or not head or head == word:
            continue
        if _f(head) < 3e-7 or _default_read(head) != reading_hira:
            continue
        accs = parse_acc(BY_READING[(head, reading_hira)])
        if accs:
            out.append({"word": head, "accents": [x["n"] for x in accs]})
    out.sort(key=lambda x: -_f(x["word"]))
    return out[:limit]


def parse_acc(acc: str):
    """'(副)0,(名)3' -> [{'n':0,'note':'副'}, {'n':3,'note':'名'}]"""
    out, note = [], ""
    for part in acc.split(","):
        m = re.match(r"^(?:\(([^)]*)\))?(\d+)$", part.strip())
        if not m:
            continue
        if m.group(1):
            note = m.group(1)
        out.append({"n": int(m.group(2)), "note": note})
    return out


def dict_accent(word: str, reading_hira: str | None):
    """回傳字典重音：[{reading, accents:[...]}]，優先讀音相符者。"""
    entries = ACC.get(word)
    if not entries and reading_hira:
        entries = ACC.get(reading_hira)  # 純假名詞
    if not entries and word and not re.search(r"[一-鿿々]", word):
        # 假名寫的詞（いまだ）：借用漢字寫法（未だ）的字典重音；各寫法重音一致才採用
        rd = reading_hira or kata2hira(word)
        got = []
        for kf in kanji_forms(word, rd):
            got += [e for e in ACC.get(kf, []) if e[0] == rd]
        if got and len({a for _, a in got}) == 1:
            entries = got[:1]
    if not entries:
        return []
    if reading_hira:
        hit = [e for e in entries if e[0] == reading_hira]
        if hit:
            entries = hit
    return [{"reading": r, "accents": parse_acc(a)} for r, a in entries]


# 平板名詞＋助詞組合：重音落在助詞上（JSUT 實測）
_PART_ACC = {"には": 1, "では": 1, "にも": 1, "でも": 1, "との": 1, "への": 1, "での": 1, "とは": 1, "とも": 1,
             "だった": 1, "だと": 1, "だが": 1, "だから": 1, "なので": 1, "まで": 1, "など": 1, "より": 1,
             "である": 2, "であり": 2, "であった": 2, "からの": 2, "からは": 2, "からも": 2}
_PART_KEYS = sorted(_PART_ACC, key=len, reverse=True)


def _shift_back(m, pos):
    while pos > 1 and m[pos - 1] in ("ー", "ん", "っ"):
        pos -= 1
    return pos

_I_ROW = set("いきしちにひびみりぎじぴえけせてねべめれげ")


def _is_compound_verb(lemma):
    return bool(lemma) and bool(re.match(r"^[一-龥]+[ぁ-ん]*[一-龥]+[ぁ-ん]+$", lemma))


def _verb_form_acc(lemma, lread, lacc, up):
    """起伏動詞（含平板複合動詞）活用形的重音（JSUT 實測規則）。"""
    lr = kata2hira(lread or "")
    nd = len(morae(lr))
    m = morae(up)
    nu = len(m)
    if not nu or lacc is None:
        return None
    a = lacc
    if a == 0 and _is_compound_verb(lemma) and nd >= 4:
        a = nd - 1  # 複合動詞：現代多讀中高
    if a == 0:
        return None
    if up == lr or (lr.endswith("う") and up == lr[:-1] + "ー"):
        return a
    if up.endswith(("だろー", "べきだ", "べき", "でしょー", "らしい", "みたい", "そーだ")):
        return None
    if up.endswith("ませんでした"):
        return nu - 4
    if up.endswith("ません"):
        return nu - 1
    for k, off in (("ましょー", 1), ("ました", 2), ("ます", 1)):
        if up.endswith(k):
            return nu - off
    for k in ("なかった", "なければ", "ない", "なくて", "なく"):
        if up.endswith(k):
            return nu - len(morae(k))
    if up.endswith(("れば", "けば", "せば", "てば", "ねば", "べば", "めば", "げば", "えば")):
        return nu - 2
    if up.endswith(("よー", "こー", "そー", "とー", "のー", "ぼー", "もー", "ろー", "ごー", "おー")):
        return _shift_back(m, nu - 1)
    if up.endswith(("て", "で", "た", "だ")):
        return _shift_back(m, nu - 2) if a == nd - 1 else a
    if m[-1] in _I_ROW:
        return _shift_back(m, nu - 1) if nu > 1 else 1
    return None


def _verb_phrase_acc(u, tail):
    """動詞＋後接成分的重音（JSUT 實測規則）。回傳 None＝不改。"""
    ents = (u.get("lemma_accent") or {}).get("entries") or []
    if not ents or not ents[0].get("accents"):
        return None
    lacc = ents[0]["accents"][0]["n"]
    up = u.get("pron") or ""
    lr = kata2hira(u.get("lemma_reading") or "")
    m = morae(up)
    nu = len(m)
    if not nu:
        return None
    if not tail:
        r = _verb_form_acc(u.get("lemma"), u.get("lemma_reading"), lacc, up)
        if r is not None:
            return r
    flat = lacc == 0
    dictform = up == lr or (lr.endswith("う") and up == lr[:-1] + "ー")
    if flat and not tail and up.endswith(("た", "だ", "て", "で", "ない", "なかった")) and not up.endswith(("ました", "ません")):
        return 0                               # 平板動詞た／て／ない形：平板（買った⓪）
    # 動詞＋文型（JSUT 實測＋教科書規則）
    if dictform and tail.startswith("らしい"):
        return nu + 2                          # 〜らし\い
    if tail.startswith(("なくては", "なくちゃ", "なきゃ", "ねば", "ざる")):
        return nu + 1 if flat else nu          # 平板：な\；起伏：な之前
    if not dictform and tail[:1] in ("て", "で") and not up.endswith(("て", "で")):
        if flat:
            return nu + 1 if tail[1:2] in ("は", "も") else None   # 平板て形＋は／も：て\
        r = _verb_form_acc(u.get("lemma"), u.get("lemma_reading"), lacc, up + tail[0])
        if r is not None:
            return r
    if not flat and not dictform and tail.startswith("ば"):
        return max(1, nu - 1)
    if flat:
        if dictform and tail.startswith(("が", "から", "けど", "けれど", "し")):
            return _shift_back(m, nu)          # 平板終止形＋接續助詞：語末
        if up.endswith(("て", "で")) and tail.startswith(("も", "は")):
            return nu                          # 平板て形＋も／は：て
        if tail.startswith("なければ"):
            return nu + 1                      # 平板＋なければ：な
        return None
    if tail.startswith(("なければ", "なきゃ", "なくては", "なくちゃ")):
        return nu                              # 起伏＋なければ：な之前一拍
    if tail.startswith(("たり", "だり")):
        return _shift_back(m, nu - 1) if nu > 1 else 1   # 起伏たり形
    if not dictform and up.endswith(("れる", "せる")):
        return nu - 1                          # 起伏被動／使役：れ／せ
    if not dictform and up.endswith(("れた", "せた")):
        return nu - 2
    if dictform and tail:
        return lacc                            # 起伏終止形＋助詞：保留辭典重音
    return None


try:
    AMBIG_WORDS = set(_json_mod.load(open(os.path.join(os.path.dirname(__file__), "data", "ambig.json"), encoding="utf-8")))
except Exception:
    AMBIG_WORDS = set()


# ---------- OpenJTalk ----------
@lru_cache(maxsize=4096)
def _norm_num(text: str) -> str:
    """數字前處理：千位分隔號、時刻 15:30。"""
    t = text
    for _ in range(3):
        t = re.sub(r"([0-9０-９])[,，、]([0-9０-９]{3})(?![0-9０-９])", r"\1\2", t)
    def hm(m):
        h, mi = m.group(1), m.group(2)
        return f"{h}時" + ("" if mi in ("00", "００") else f"{mi}分")
    t = re.sub(r"(?<![0-9０-９])([0-9０-９]{1,2})[:：]([0-9０-９]{2})(?![0-9０-９:：])", hm, t)
    return t


def frontend(text: str):
    fs = pyopenjtalk.run_frontend(_norm_num(text))
    for i, f in enumerate(fs):  # 助數詞音變修正
        if f["string"] == "件" and f["pron"] == "ゲン":
            f["pron"] = "ケン"
        if f["string"] == "泊" and f["pron"] == "パク" and i and fs[i - 1]["pron"].endswith("ヨン"):
            f["pron"] = "ハク"
    _apply_read_fix(fs)
    return tuple(tuple(sorted(f.items())) for f in fs)


# 讀音修正表（JSUT 5000 句實測 + 人手審核）：OpenJTalk 讀錯的詞
READ_FIX = {}
try:
    for _x in _json_mod.load(open(os.path.join(os.path.dirname(__file__), "data", "read_fix.json"), encoding="utf-8")):
        READ_FIX.setdefault(_x["s"], []).append(_x)
except Exception:
    pass


def _apply_read_fix(fs):
    for i, f in enumerate(fs):
        rules = READ_FIX.get(f["string"])
        if not rules or (len(f["string"]) == 1 and f.get("pos_group1") == "接尾"):
            continue
        nxt = fs[i + 1]["string"] if i + 1 < len(fs) else ""
        rd = kata2hira(f["read"])
        for r in rules:
            if r["bad"] == rd and (not r["next"] or r["next"] == nxt):
                k = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in r["fix"])
                f["read"] = f["pron"] = k
                f["mora_size"] = len(morae(r["fix"]))
                if f["acc"] > f["mora_size"]:
                    f["acc"] = 0
                break
    _fix_kata(fs)
    _fix_karai(fs)


# 「辛い」：講味道→からい；講感受→つらい（OpenJTalk 預設つらい）
_TASTE = ("カレー", "ラーメン", "料理", "味", "食べ", "食", "飲", "スープ", "ソース", "唐辛子", "胡椒", "コショウ", "わさび",
          "山葵", "キムチ", "麻婆", "激辛", "辛口", "中辛", "大辛", "舌", "スパイス", "香辛", "塩", "しょっぱ", "鍋", "酒",
          "調味", "ピリ", "タレ", "汁", "肉", "魚", "野菜", "メニュー", "店", "口に", "一口", "辛さ")
_FEEL = ("気持ち", "思い", "思っ", "別れ", "仕事", "生活", "人生", "経験", "立場", "状況", "悲し", "寂し", "苦し", "痛",
         "心", "胸", "眠", "朝起き", "会え", "失", "亡く", "我慢", "耐え", "練習", "勉強", "毎日", "過去")


def _fix_karai(fs):
    text = "".join(f["string"] for f in fs)
    if "辛" not in text:
        return
    taste = sum(text.count(w) for w in _TASTE)
    feel = sum(text.count(w) for w in _FEEL)
    for f in fs:
        st, rd = f["string"], f["read"]
        if st.startswith("辛") and not st.startswith(("辛抱", "辛勝", "辛苦", "辛酸", "辛辣", "辛口")):
            if rd.startswith("ツラ") and taste > feel:
                f["read"] = "カラ" + rd[2:]
                f["pron"] = "カラ" + f["pron"][2:]
            elif rd.startswith("カラ") and feel > taste:
                f["read"] = "ツラ" + rd[2:]
                f["pron"] = "ツラ" + f["pron"][2:]


# 「方」：OpenJTalk 預設讀「ほう」，以下情況改讀「かた」（指人）
_HON = ("いらっしゃ", "おられ", "おら", "なさ", "お見え", "見え", "お出", "来られ", "おいで", "お越し", "ご覧")
_HON_PREV = ("おっしゃる", "おっしゃっ", "なさる", "いらっしゃる")
_PERSON = ("係", "担当", "相手", "婦人", "客", "お客", "先生", "家族", "皆", "皆さん", "皆様", "社長", "部長", "課長",
           "女性", "男性", "年配", "近所", "地元", "一般", "受付", "店員", "医者", "専門家", "保護者", "ご家族", "お年寄り")


def _fix_kata(fs):
    for i, f in enumerate(fs):
        if f["string"] != "方" or f["read"] != "ホウ":
            continue
        whole = "".join(x["string"] for x in fs)
        if "より" in whole or "ほど" in whole:
            continue  # 比較句：保留「ほう」
        prev = fs[i - 1]["string"] if i else ""
        prev2 = fs[i - 2]["string"] if i > 1 else ""
        after = "".join(x["string"] for x in fs[i + 1:i + 5])
        nxt = fs[i + 1]["string"] if i + 1 < len(fs) else ""
        hon = any(after.lstrip("がはもにをの").startswith(h) for h in _HON)
        person = (prev == "の" and prev2 not in ("前者", "後者")
                  and (prev2 in _PERSON or prev2.endswith(("者", "員", "様", "さん"))))
        kata = prev == "あの" or prev in _HON_PREV or hon or (person and nxt != "が")
        if kata:
            f["read"] = f["pron"] = "カタ"
            f["mora_size"] = 2
            f["acc"] = 2


def feats(text: str):
    return [dict(f) for f in frontend(text)]


def ojt_alone(text: str):
    """把一段文字單獨讀出時的重音（只限讀成一個重音句）。"""
    fs = [f for f in feats(text) if f["mora_size"] > 0]
    if not fs:
        return None
    # 若中途斷開成多個重音句，就不當作單一重音
    if any(f["chain_flag"] == 0 for f in fs[1:]):
        return None
    pron = clean_pron("".join(f["pron"] for f in fs))
    k = kata2hira(pron)
    return {"n": fix_special(morae(k), fs[0]["acc"]), "kana": k, "morae": len(morae(pron))}


def ojt_phrases(text: str):
    """一段文字單獨讀出時，每個重音句的讀音同重音。"""
    segs = []
    for f in feats(text):
        if f["mora_size"] == 0:
            continue
        if f["chain_flag"] != 1 or not segs:
            segs.append({"kana": "", "n": f["acc"]})
        segs[-1]["kana"] += kata2hira(clean_pron(f["pron"]))
    for g in segs:
        g["n"] = fix_special(morae(g["kana"]), g["n"])
    return segs


def lemma_reading(orig: str, fallback_read: str) -> str:
    fs = [f for f in feats(orig) if f["mora_size"] > 0]
    if fs and "".join(f["string"] for f in fs) == orig:
        return kata2hira("".join(f["read"] for f in fs))
    return kata2hira(fallback_read)


# ---------- 詞類標籤 ----------
ROLE = {
    "させる": "使役", "せる": "使役", "さす": "使役", "す": "使役",
    "られる": "受身／可能／尊敬", "れる": "受身／可能／尊敬",
    "ない": "否定", "ぬ": "否定", "ん": "否定", "ず": "否定",
    "た": "過去／完了", "だ": "過去／斷定",
    "ます": "敬體", "です": "敬體",
    "たい": "希望", "たがる": "希望",
    "う": "意志／推量", "よう": "意志／推量", "まい": "否定推量",
    "らしい": "推量", "そうだ": "樣態／傳聞", "ようだ": "比況",
    "て": "て形", "で": "て形", "ば": "假定", "たら": "假定",
    "いる": "持續（〜ている）", "ある": "結果狀態（〜てある）", "おく": "預先（〜ておく）",
    "しまう": "完了／遺憾（〜てしまう）", "いく": "〜ていく", "くる": "〜てくる",
    "みる": "嘗試（〜てみる）", "始める": "開始〜（〜始める）", "出す": "開始〜／〜出來（〜出す）", "終わる": "〜完（〜終わる）", "終える": "〜完（〜終える）", "続ける": "繼續〜（〜続ける）", "過ぎる": "〜過頭（〜過ぎる）", "直す": "重新〜（〜直す）", "切る": "〜盡／完全〜（〜切る）", "合う": "互相〜（〜合う）", "込む": "〜進去／深入〜（〜込む）", "かける": "〜到一半／向人〜（〜かける）", "忘れる": "忘了〜（〜忘れる）", "もらう": "〜てもらう", "くれる": "〜てくれる",
    "あげる": "〜てあげる", "ちゃう": "〜てしまう（口語）", "じゃう": "〜でしまう（口語）",
    "する": "サ變動詞", "やすい": "容易〜", "にくい": "難以〜", "すぎる": "過於〜",
}

PROPER = {"人名": "人名", "地域": "地名", "組織": "組織名", "一般": "專有名詞"}


def is_noun_part(f):
    return f["pos"] in ("名詞", "接頭詞") and f["pos_group1"] not in ("非自立", "代名詞", "数") \
        or (f["pos"] == "名詞" and f["pos_group1"] == "数")


def attaches(prev_kind, f):
    """f 是否黏附在前一個詞（構成變形鏈／複合詞）。"""
    pos, g1 = f["pos"], f["pos_group1"]
    if prev_kind in ("verb", "adj"):
        if pos == "助動詞":
            return True
        if pos == "動詞" and g1 in ("接尾", "非自立"):
            return True
        if pos == "形容詞" and g1 in ("非自立", "接尾"):
            return True
        if pos == "助詞" and g1 == "接続助詞" and f["orig"] in ("て", "で", "ば"):
            return True
    if prev_kind == "noun":
        if pos == "名詞" and g1 == "接尾":
            return True
        if is_noun_part(f) and f["pos"] == "名詞" and f["chain_flag"] == 1:
            return True
        if pos == "動詞" and f["orig"] == "する":
            return "suru"
    if prev_kind == "prefix" and pos == "名詞":
        return True
    # 複合助詞：格助詞＋は／も（には、では、からは、までは、とは、へは、にも、からも…）當作一個助詞
    if prev_kind == "particle" and pos == "助詞" and g1 == "係助詞" and f["orig"] in ("は", "も"):
        return True
    if prev_kind == "nounverb":  # 勉強し + た
        return attaches("verb", f)
    return False


def kind_of(f):
    pos, g1 = f["pos"], f["pos_group1"]
    if pos == "動詞":
        return "verb"
    if pos == "形容詞":
        return "adj"
    if pos == "接頭詞":
        return "prefix"
    if pos == "名詞" and g1 not in ("非自立",):
        return "noun"
    if pos in ("助詞",):
        return "particle"
    if pos == "記号":
        return "symbol"
    return "other"



# ---------- 重音規則 ----------
VOWEL_END = set("あかさたなはまやらわがざだばぱぁゃおこそとのほもよろごぞどぼぽぉょうくすつぬふむゆるぐずづぶぷぅゅ")


def fix_special(m, n):
    """重音核唔可以落喺特殊拍（ん・っ・ー・雙母音嘅い），要向前移。"""
    while n and n > 1 and n <= len(m):
        x = m[n - 1]
        if x in ("ん", "ン", "っ", "ッ", "ー") or (x in ("い", "イ") and m[n - 2][-1] in VOWEL_END):
            n -= 1
        else:
            break
    return n


# 接尾詞規則（只用於辭典冇收錄嘅詞）
FLAT_SUFFIX = {"的": "てき", "表": "ひょう", "語": "ご", "製": "せい", "上": "じょう", "化": "か", "家": "か",
               "帳": "ちょう", "場": "じょう", "品": "ひん", "課": "か", "色": "いろ", "戦": "せん", "性": "せい",
               "病": "びょう", "系": "けい", "制": "せい", "選": "せん", "党": "とう", "用": "よう", "人": "にん",
               "票": "ひょう", "屋": "や", "所": "しょ", "書": "しょ", "塔": "とう", "流": "りゅう", "体": "たい",
               "法": "ほう", "線": "せん", "中": "ちゅう"}
MIDHIGH_SUFFIX = {"員": "いん", "者": "しゃ", "内": "ない", "外": "がい", "学": "がく", "下": "か", "力": "りょく",
                  "感": "かん", "期": "き", "面": "めん", "率": "りつ", "権": "けん", "省": "しょう", "視": "し",
                  "令": "れい", "物": "ぶつ", "費": "ひ", "詞": "し"}


try:
    YOJI = set(_json_mod.load(open(os.path.join(os.path.dirname(__file__), "data", "yoji.json"), encoding="utf-8")))
except Exception:
    YOJI = set()


def bika_rule(lemma, lread):
    """美化語「お／ご」＋名詞。辭典驗證：平板→0（84%）、頭高→2（75–90%）、中高→原位＋1（69%）、尾高→0（77%）。"""
    if len(lemma) < 2 or lemma[0] not in "おご御" or not lread or lread[0] not in "おご":
        return None
    x, xr = lemma[1:], lread[1:]
    for r, a in ACC.get(x, []):
        if kata2hira(r) != xr:
            continue
        accs = parse_acc(a)
        if not accs:
            continue
        n, L = accs[0]["n"], len(morae(xr))
        p = lread[0]
        if n == 0:
            return 0, f"{p}＋平板名詞＝平板"
        if n == 1:
            if L == 1:
                return 0, f"{p}＋一拍名詞＝平板"
            return 2, f"{p}＋頭高名詞＝第二拍"
        if n == L:
            return 0, f"{p}＋尾高名詞＝平板"
        if L <= 3:
            return 0, f"{p}＋三拍中高名詞＝平板"
        return n + 1, f"{p}＋名詞：保留原重音位置"
    return None


def suffix_rule(lemma, lread, pron_hira):
    """回傳 (n, 說明) 或 None。"""
    if len(lemma) < 3 and not (len(lemma) == 2 and len(morae(lread)) >= 4):
        return None
    # 後部是一個完整的詞（例如 〜体制），用複合名詞規則，不當作一字接尾詞
    # （四字熟語不適用：測試準確率只有約 46%，比 OpenJTalk 更差）
    for k in (() if lemma in YOJI else (3, 2)):
        if len(lemma) <= k:
            continue
        y = lemma[-k:]
        for yr, ya in ACC.get(y, []):
            yh = kata2hira(yr)
            ym = morae(yh)
            if not lread.endswith(yh) or len(ym) < 3:
                continue
            accs = parse_acc(ya)
            if not accs:
                continue
            yn = accs[0]["n"]
            front = len(morae(lread)) - len(ym)
            if front <= 0:
                continue
            if yn == 0 or yn == len(ym):
                return front + 1, f"複合名詞：後部「{y}」第一拍"
            return front + yn, f"複合名詞：保留「{y}」的重音位置"
    suf = lemma[-1]
    for table, kind in ((FLAT_SUFFIX, "flat"), (MIDHIGH_SUFFIX, "mid")):
        r = table.get(suf)
        if r and lread.endswith(r) and len(morae(lread)) > len(morae(r)):
            if kind == "flat":
                return 0, f"〜{suf}＝平板"
            front = len(morae(lread)) - len(morae(r))
            pm = morae(pron_hira) if len(morae(pron_hira)) == len(morae(lread)) else morae(lread)
            return fix_special(pm, front), f"〜{suf}：前部最後一拍"
    return None


ADJ_ENDS = ("くなかった", "くなければ", "くない", "くて", "かった", "ければ", "かろう", "く")


def adj_rule(lemma_n, lemma_pron, form_pron):
    """い形容詞變形重音（NHK）。回傳 (傳統讀法, 新式讀法或 None)。
    起伏式：傳統係重音核向前移一拍（う\まい→う\まく），新式保留原位（うま\く）。
    平板式：〜く 平板；〜くて／かった／ければ 喺語幹最後一拍降。"""
    lm, m = morae(lemma_pron), morae(form_pron)
    if lemma_n is None or len(lm) < 2 or lm[-1] != "い":
        return None
    stem = lm[:-1]
    if len(m) <= len(stem) or any(a != b and "ー" not in (a, b) for a, b in zip(m, stem)):
        return None
    tail = "".join(m[len(stem):])
    if tail not in ADJ_ENDS:
        return None
    if lemma_n == 0:
        if tail == "く":
            return (0, None)
        if tail in ("くて", "かった", "ければ"):
            return (fix_special(m, len(stem)), None)
        return None
    trad = fix_special(m, max(1, lemma_n - 1))
    new = fix_special(m, min(lemma_n, len(stem)))
    return (trad, new if new != trad else None)


def te_rule(lemma_n, form_pron):
    """起伏式動詞 て／た形：重音核喺て／た之前兩拍（2拍動詞就喺前一拍）。"""
    m = morae(form_pron)
    if not lemma_n or len(m) < 2 or m[-1] not in ("て", "で", "た", "だ"):
        return None
    n = max(1, min(lemma_n, len(m) - 2))
    return fix_special(m, n)


# ---------- 自他動詞（JMdict，CC BY-SA 4.0）----------
import json as _json
VERBS_FILE = os.path.join(os.path.dirname(__file__), "data", "verbs.json")
try:
    _V = _json.load(open(VERBS_FILE, encoding="utf-8"))
    TRANS, PAIRS = _V["trans"], _V["pairs"]
except Exception:
    TRANS, PAIRS = {}, {}
TRANS_LABEL = {"vt": "他動詞", "vi": "自動詞", "both": "自他兩用"}

# 詞類（改用學習者熟悉的叫法）
def friendly_pos(f, kind):
    pos, g1 = f["pos"], f["pos_group1"]
    if kind == "nounverb":
        return "動詞（名詞＋する）"
    if pos == "動詞":
        return "動詞"
    if pos == "形容詞":
        return "い形容詞"
    if pos == "名詞":
        return {"固有名詞": "專有名詞", "代名詞": "代名詞", "形容動詞語幹": "な形容詞", "数": "數詞",
                "サ變接続": "名詞（可加する）", "サ変接続": "名詞（可加する）", "副詞可能": "名詞／副詞",
                "接尾": "接尾詞", "非自立": "形式名詞"}.get(g1, "名詞")
    return {"副詞": "副詞", "連体詞": "連體詞", "接続詞": "接續詞", "感動詞": "感嘆詞", "助動詞": "助動詞",
            "接頭詞": "接頭詞", "助詞": "助詞", "記号": "符號"}.get(pos, pos)


# ---------- 複合文型（data/grammar.tsv，連 JLPT 級別）----------
GRAMMAR_FILE = os.path.join(os.path.dirname(__file__), "data", "grammar.tsv")
GRAMMAR_LEVEL, PATTERNS = {}, []
if os.path.exists(GRAMMAR_FILE):
    _seen = set()
    for line in open(GRAMMAR_FILE, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        canon, level, variants = line.rstrip("\n").split("\t")
        GRAMMAR_LEVEL.setdefault(canon, level)
        for v in variants.split("｜"):
            v = v.strip()
            if v and v not in _seen:
                _seen.add(v); PATTERNS.append((v, canon))
    PATTERNS.sort(key=lambda x: -len(x[0]))

def _pattern_start_ok(f, surf):
    if f["pos"] in ("助詞", "助動詞") or (f["pos"] == "名詞" and f["pos_group1"] in ("非自立", "副詞可能")):
        return True
    return len(surf) >= 3 and f["pos"] != "動詞"


def match_patterns(fs):
    """回傳 [(start, end_exclusive, canonical)]。"""
    out, i = [], 0
    while i < len(fs):
        hit = None
        if True:
            for surf, canon in PATTERNS:
                if not surf.startswith(fs[i]["string"]) or not _pattern_start_ok(fs[i], surf):
                    continue
                acc, j = "", i
                while j < len(fs) and len(acc) < len(surf):
                    acc += fs[j]["string"]; j += 1
                if acc == surf:
                    hit = (i, j, canon); break
        if hit:
            out.append(hit); i = hit[1]
        else:
            i += 1
    return out

# ---------- 主分析 ----------
# ---------- 固定說法、慣用句、諺語（JMdict）----------
try:
    EXPS = _json_mod.load(open(os.path.join(os.path.dirname(__file__), "data", "exp.json"), encoding="utf-8"))
except Exception:
    EXPS = []
EXP_BY_FIRST = {}
_FORMAL = {"こと", "もの", "ところ", "ため", "よう", "わけ", "はず", "つもり", "の", "とき", "うち", "まま", "ほう"}
for _e in EXPS:
    if _e["k"][0] in _FORMAL:
        continue
    EXP_BY_FIRST.setdefault(_e["k"][0], []).append(_e)
for _l in EXP_BY_FIRST.values():
    _l.sort(key=lambda e: -len(e["k"]))


def find_expressions(fs):
    """在句子中找出 JMdict 收錄的固定說法。容許中間插入最多兩個副詞（例：見分けが全然つかない）。"""
    keys = []
    for f in fs:
        if f["mora_size"] == 0 and f["pos"] == "記号":
            keys.append(None)
            continue
        o = f["orig"] if f["orig"] != "*" else f["string"]
        keys.append(orig_read(o))
    found, used = [], set()
    for i, k in enumerate(keys):
        if k is None or i in used:
            continue
        for e in EXP_BY_FIRST.get(k, []):
            ek, j, idx, gaps = e["k"], i, [], 0
            ok = True
            for n, want in enumerate(ek):
                while j < len(keys) and keys[j] != want and n > 0 and len(ek) >= 3 \
                        and fs[j]["pos"] in ("副詞", "連体詞") and gaps < 2:
                    j += 1
                    gaps += 1
                if j >= len(keys) or keys[j] != want:
                    ok = False
                    break
                idx.append(j)
                j += 1
            if ok and not used.intersection(idx):
                found.append((idx, e))
                used.update(range(idx[0], idx[-1] + 1))
                break
    return found


def _apply_force(fs, force):
    """依 AI 判斷強制改讀音：force = {詞: 讀音(平假名)}"""
    for w, r in (force or {}).items():
        oku = re.match(r".*?([ぁ-ゖ]*)$", w).group(1)
        stem = w[:len(w) - len(oku)] if oku else w
        r_stem = r[:len(r) - len(oku)] if oku and r.endswith(oku) else r
        old = orig_read(w)
        o_stem = old[:len(old) - len(oku)] if oku and old.endswith(oku) else old
        for f in fs:
            st = f["string"]
            rd = kata2hira(f["read"])
            if st == w:
                k = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in r)
                f["read"] = f["pron"] = k
                f["mora_size"] = len(morae(r))
            elif oku and st.startswith(stem) and rd.startswith(o_stem) and o_stem != r_stem:
                nr = r_stem + rd[len(o_stem):]
                k = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in nr)
                f["read"] = k
                f["pron"] = k
                f["mora_size"] = len(morae(nr))


def analyze(text: str, force=None):
    text = text.strip()
    fs = feats(text)
    # 單獨查一個詞時，句末會被斷錯（例：いまだ → いま＋だ）；在後面加「、」再斷一次，能合成一個詞就採用
    if 1 < len(fs) <= 3 and len(text) <= 8 and not re.search(r"[。、！？!?\s]", text):
        f2 = feats(text + "、")
        if len(f2) == 2 and f2[0]["string"] == text:
            fs = f2[:1]
    if force:
        _apply_force(fs, force)

    # 1. 重音句（chain_flag==1 接上前一個）
    phrase_id, pid = [], -1
    for i, f in enumerate(fs):
        if f["mora_size"] == 0:
            phrase_id.append(None)
            continue
        if f["chain_flag"] != 1 or pid < 0 or (i > 0 and phrase_id[i - 1] is None):
            pid += 1
        phrase_id.append(pid)
    phrases = {}
    for i, f in enumerate(fs):
        p = phrase_id[i]
        if p is None:
            continue
        ph = phrases.setdefault(p, {"id": p, "acc": f["acc"], "pron": "", "tokens": []})
        ph["pron"] += clean_pron(f["pron"])
        ph["tokens"].append(i)
    # 2. 查字單位
    units, cur, cur_kind = [], None, None
    for i, f in enumerate(fs):
        a = attaches(cur_kind, f) if cur else False
        if a:
            cur["tokens"].append(i)
            if a == "suru":
                cur_kind = "nounverb"
            elif cur_kind == "prefix":
                cur_kind = "noun"
            cur["kind"] = cur_kind
            continue
        cur_kind = kind_of(f)
        cur = {"tokens": [i], "kind": cur_kind}
        units.append(cur)

    # 2b. 複合文型：重新分組
    pats = match_patterns(fs)
    if pats:
        in_pat = {}
        for a, b, canon in pats:
            for i in range(a, b):
                in_pat[i] = (a, canon)
        owner = {}
        for ui, u in enumerate(units):
            for i in u["tokens"]:
                owner[i] = ui
        new_units, i = [], 0
        while i < len(fs):
            if i in in_pat:
                a, canon = in_pat[i]
                toks = [k for k in range(i, len(fs)) if in_pat.get(k, (None,))[0] == a]
                new_units.append({"tokens": toks, "kind": "grammar", "canon": canon})
                i = toks[-1] + 1
                continue
            ui = owner[i]
            toks = []
            while i < len(fs) and i not in in_pat and owner[i] == ui:
                toks.append(i); i += 1
            kind = units[ui]["kind"] if toks[0] == units[ui]["tokens"][0] else kind_of(fs[toks[0]])
            new_units.append({"tokens": toks, "kind": kind})
        units = new_units

    out_units = []
    for u in units:
        toks = [fs[i] for i in u["tokens"]]
        prev = fs[u["tokens"][0] - 1] if u["tokens"][0] > 0 else None
        out_units.append(build_unit(toks, u, phrase_id, prev))

    unit_of = {}
    for ui, u in enumerate(units):
        for i in u["tokens"]:
            unit_of[i] = ui

    # 3. 句子頂部重音：優先用辭典／規則，否則用推算（再修正特殊拍）
    phrase_list = []
    for p in sorted(phrases):
        ph = phrases[p]
        m = morae(kata2hira(ph["pron"]))
        acc, src = fix_special(m, ph["acc"]), "rule"
        toks = ph["tokens"]
        uis = []
        for i in toks:
            if unit_of.get(i) is not None and unit_of[i] not in uis:
                uis.append(unit_of[i])
        content = [ui for ui in uis if out_units[ui].get("kind") not in ("particle", "symbol", "grammar")
                   and not out_units[ui].get("pos", "").startswith("助動詞")]
        if len(content) == 1:
            ui = content[0]
            u, ut = out_units[ui], units[ui]["tokens"]
            whole = ut[0] == toks[0] and all(i in toks for i in ut)
            if whole and u.get("display_acc") is not None:
                acc, src = u["display_acc"], u.get("display_src", "rule")
                if acc == 0 and u.get("kind") in ("noun", "nounverb"):
                    tail = "".join(out_units[x]["surface"] for x in uis[uis.index(ui) + 1:])
                    for k in _PART_KEYS:
                        if tail.startswith(k):
                            acc = len(morae(u.get("pron", ""))) + _PART_ACC[k]
                            break
        if len(content) == 1 and out_units[content[0]].get("kind") == "verb":
            ui = content[0]
            if units[ui]["tokens"][0] == toks[0]:
                tail = "".join(out_units[x]["surface"] for x in uis[uis.index(ui) + 1:])
                va = _verb_phrase_acc(out_units[ui], tail)
                if va is not None and va <= len(m):
                    acc, src = va, "rule"
        # 起伏形容詞〜く＋なる：傳統讀法（た\かくなる）
        if len(content) == 2 and out_units[content[0]].get("kind") == "adj" \
                and out_units[content[0]]["surface"].endswith("く") \
                and out_units[content[1]].get("lemma") in ("なる", "成る"):
            la_ = (out_units[content[0]].get("lemma_accent") or {}).get("entries") or []
            if la_ and la_[0].get("accents") and la_[0]["accents"][0]["n"]:
                acc, src = max(1, la_[0]["accents"][0]["n"] - 1), "rule"
        kana_p = "".join(m)
        # 形容詞語幹＋さ：先查辭典（高さ 1、大きさ 0），查不到就用規則
        if len(content) == 2 and out_units[content[0]].get("kind") == "adj" \
                and out_units[content[1]]["surface"] == "さ":
            stem = out_units[content[0]]["surface"]
            d_ = dict_accent(stem + "さ", None)
            sm = len(morae(out_units[content[0]].get("pron", ""))) + 1
            if d_ and d_[0]["accents"]:
                n_ = d_[0]["accents"][0]["n"]
            else:
                la_ = (out_units[content[0]].get("lemma_accent") or {}).get("entries") or []
                ln_ = la_[0]["accents"][0]["n"] if la_ and la_[0].get("accents") else None
                n_ = None if ln_ is None else (0 if ln_ == 0 else max(1, ln_ - 1))
            if n_ is not None:
                acc, src = (n_ if n_ else 0), "dict" if d_ else "rule"
        # 樣態〜そうだ：重音在「そ」
        surfs = [out_units[x]["surface"] for x in uis]
        if any(x.startswith(("そう", "そお")) for x in surfs[1:]) and "そー" in kana_p \
                and out_units[uis[0]].get("kind") in ("adj", "verb"):
            acc, src = kana_p.rfind("そー") and (len(morae(kana_p[:kana_p.rfind("そー")])) + 1), "rule"
        # 〜すぎる：すぎ\る、す\ぎて
        elif "すぎ" in kana_p and out_units[uis[0]].get("kind") in ("adj", "verb") and len(uis) >= 1:
            i_ = kana_p.rfind("すぎ")
            pre = len(morae(kana_p[:i_]))
            rest = kana_p[i_:]
            if rest in ("すぎる", "すぎない", "すぎなかった"):
                acc, src = pre + 2, "rule"
            elif rest in ("すぎた", "すぎて", "すぎたら", "すぎても"):
                acc, src = pre + 1, "rule"
            elif rest.startswith("すぎま"):
                acc, src = pre + 3, "rule"
        item = {"id": p, "accent": acc, "morae": m, "src": src}
        if len(content) == 1 and out_units[content[0]].get("display_alt") is not None \
                and acc == out_units[content[0]].get("display_acc"):
            item["alt"] = {"accent": out_units[content[0]]["display_alt"], "note": "主讀法跟 NHK 辭典；日常會話常保留原本位置"}
        kana = "".join(m)
        surf_all = "".join(out_units[x]["surface"] for x in uis)
        # 文型固定重音
        if kana == "かかわらず":
            item["accent"], item["src"] = 3, "rule"
        elif kana.endswith("にも") and acc == 0:
            item["accent"], item["src"] = len(m), "rule"
        # 形式名詞こと／もの／とき：字典尾高，口語常讀頭高
        if surf_all in ("こと", "事", "もの", "物", "とき", "時") and len(m) == 2:
            item["accent"], item["src"] = 2, "dict"
            item["alt"] = {"accent": 1, "note": "口語常讀頭高" + ("（「とき」尤其常見）" if kana == "とき" else "")}
        # だけ／ばかり／くらい：新讀法保留前詞重音；舊讀法前詞變平板
        if content and any(surf_all.endswith(k) or k in surf_all for k in ("だけ", "ばかり", "くらい", "ぐらい")) and item["accent"]:
            item["alt"] = {"accent": 0, "note": "亦有較舊讀法：前面的詞變平板"}
        phrase_list.append(item)
    for idx, e in find_expressions(fs):
        info = {"form": e["f"], "reading": e["r"], "type": e["t"], "gloss": e["g"],
                "surface": "".join(fs[k]["string"] for k in range(idx[0], idx[-1] + 1))}
        for k in idx:
            ui = unit_of.get(k)
            if ui is not None and not out_units[ui].get("expression"):
                out_units[ui]["expression"] = info
    tokens = [{"s": f["string"], "p": phrase_id[i], "u": unit_of.get(i)} for i, f in enumerate(fs)]
    if force:
        for u in out_units:
            r_ = force.get(u.get("lemma")) or force.get(u.get("surface"))
            if r_:
                u["lemma_reading"] = r_
                d_ = [e for e in (dict_accent(u["lemma"], r_) or []) if e.get("reading") == r_]
                if d_:
                    u["lemma_accent"] = {"source": "dict", "entries": d_}
                u["forced"] = True
    return {"text": text, "phrases": phrase_list, "units": out_units, "tokens": tokens}


GRAMMAR = {"ついて": "について", "よって": "によって", "とって": "にとって", "対して": "に対して",
           "関して": "に関して", "おいて": "において", "よる": "による", "対する": "に対する",
           "関する": "に関する", "して": "として", "つれて": "につれて", "わたって": "にわたって"}


def build_unit(toks, u, phrase_id, prev=None):
    head = toks[0]
    surface = "".join(t["string"] for t in toks)
    kind = u["kind"]
    clickable = kind in ("verb", "adj", "noun", "nounverb", "prefix", "other", "particle") and head["mora_size"] > 0
    unit = {
        "surface": surface,
        "kind": kind,
        "pos": friendly_pos(head, kind),
        "phrase": phrase_id[u["tokens"][0]],
        "clickable": clickable,
        "pron": kata2hira(clean_pron("".join(t["pron"] for t in toks))),
    }
    if kind == "grammar":
        unit.update({"clickable": True, "lemma": "〜" + u["canon"], "lemma_reading": unit["pron"], "pos": "文型",
                     "jlpt": GRAMMAR_LEVEL.get(u["canon"])})
        return unit
    if not clickable:
        return unit
    if kind == "particle":
        unit.update({"lemma": surface, "lemma_reading": unit["pron"],
                     "pos": "助詞"})
        return unit
    if kind == "verb" and prev and prev["string"] in ("に", "と") and surface in GRAMMAR:
        g = GRAMMAR[surface]
        if (prev["string"] == "と") == (g == "として"):
            unit.update({"kind": "grammar", "lemma": g, "lemma_reading": g, "pos": "複合助詞"})
            return unit

    # 辭書形
    if kind == "nounverb":
        nouns = [t for t in toks if t["pos"] in ("名詞", "接頭詞")]
        lemma = "".join(t["string"] for t in nouns) + "する"
        lread = kata2hira("".join(t["read"] for t in nouns)) + "する"
    elif kind in ("noun", "prefix"):
        core = [t for t in toks if not (t["pos_group1"] == "接尾" and t["pos_group2"] == "人名")] or toks
        if len(core) < len(toks):
            unit["suffix"] = "".join(t["string"] for t in toks if t not in core)
        toks = core
        lemma = "".join(t["string"] for t in toks)
        lread = kata2hira("".join(t["read"] for t in toks))
    else:
        lemma = head["orig"] if head["orig"] != "*" else head["string"]
        lread = lemma_reading(lemma, head["read"])
        # 複合動詞（やり＋抜く → やり抜く）：字典有收錄就用整個複合詞作辭書形
        if kind == "verb" and len(toks) >= 2 and toks[0] is head and toks[1]["pos"] == "動詞" \
                and toks[1]["pos_group1"] in ("非自立", "接尾") and toks[1]["orig"] not in ("*", "いる", "ある", "おる", "しまう", "くる", "いく", "みる", "おく", "もらう", "くれる", "あげる", "やる", "ちゃう", "じゃう", "てる"):
            cand = head["string"] + toks[1]["orig"]
            if ACC.get(cand) or jm_lookup(cand):
                lemma = cand
                lread = kata2hira(head["read"]) + lemma_reading(toks[1]["orig"], toks[1]["read"])
    unit["lemma"] = lemma
    unit["lemma_reading"] = lread

    # 使用頻率
    fi = freq_info(lemma, head["string"] if kind in ("verb", "adj") else None)
    if fi:
        unit["freq"] = fi

    # 自動詞／他動詞＋對應
    vlemma = lemma[:-2] if kind == "nounverb" else lemma
    if kind in ("verb", "nounverb") and kind == "verb":
        t = TRANS.get(lemma)
        pr0 = PAIRS.get(lemma)
        if t == "both" and pr0:
            t = "vt" if pr0[1] == "vi" else "vi"
        if t:
            unit["pos"] = f"動詞（{TRANS_LABEL[t]}）"
        pr = PAIRS.get(lemma)
        if pr:
            pw, ptype = pr
            pd = dict_accent(pw, None)
            unit["pair"] = {"word": pw, "type": TRANS_LABEL.get(ptype, ptype),
                            "reading": pd[0]["reading"] if pd else "",
                            "accent": pd[0]["accents"][0]["n"] if pd and pd[0]["accents"] else None}

    # 專有名詞
    if head["pos_group1"] == "固有名詞":
        unit["proper"] = PROPER.get(head["pos_group2"], "專有名詞")

    # 辭書形重音（名詞＋する：用名詞部分查，重音同名詞，例：管轄する＝管轄 0）
    if kind == "nounverb" and not dict_accent(lemma, lread):
        dn = dict_accent(lemma[:-2], lread[:-2] if lread.endswith("する") else None)
        d = [{"reading": e["reading"] + "する", "accents": e["accents"]} for e in dn] if dn else None
    else:
        d = dict_accent(lemma, lread)
    if d:
        unit["lemma_accent"] = {"source": "dict", "entries": d}
    else:
        o = ojt_alone(lemma)
        if o:
            unit["lemma_accent"] = {"source": "rule", "entries": [
                {"reading": o["kana"], "accents": [{"n": o["n"], "note": ""}]}]}

    # 是否收錄於 JMdict；有的話把詞義交給 AI 作根據
    if lread and kind not in ("particle", "symbol", "grammar"):
        base, bread = (lemma[:-2], lread[:-2]) if kind == "nounverb" and lemma.endswith("する") else (lemma, lread)
        jm = jm_lookup(base) or (jm_lookup(surface) if surface != lemma else [])
        unit["in_dict"] = bool(jm)
    # 一字多讀：交由 AI 按句意判斷
    if kind not in ("particle", "symbol", "grammar"):
        for k_ in (surface, lemma):
            if k_ in AMBIG_WORDS:
                unit["ambig"] = k_
                break
        if jm:
            rd = [g for r, g in jm if r == bread] or [g for r, g in jm]
            unit["jm"] = rd[:3]

    # 假名詞的漢字寫法
    if kind in ("noun", "verb", "adj", "other") and lread:
        kf = kanji_forms(lemma, lread)
        if kf:
            unit["kanji_forms"] = kf

    if kind in ("noun", "verb", "adj", "other") and lread:
        su = script_usage(lemma, lread)
        if su:
            unit["script"] = su

    # 同音詞
    if kind in ("noun", "verb", "adj", "nounverb", "other", "prefix") and lread:
        hp = homophones(lemma, lread)
        if hp:
            unit["homophones"] = hp

    # 變形鏈
    if kind in ("verb", "adj", "nounverb") and len(toks) > 1:
        chain = []
        for t in toks:
            o = t["orig"] if t["orig"] != "*" else t["string"]
            role = "" if t is head else ROLE.get(o, t["pos"])
            if kind == "nounverb" and t["pos"] in ("名詞", "接頭詞"):
                continue
            chain.append({"surface": t["string"], "orig": o, "role": role, "cform": t["cform"]})
        unit["chain"] = chain
    if kind in ("verb", "adj", "nounverb") and surface != lemma:
        segs = ojt_phrases(surface)
        if segs:
            unit["form_accent"] = {"source": "rule", "surface": surface, "segments": segs}

    # 複合名詞
    if kind in ("noun", "prefix"):
        parts = [t for t in toks]
        if len(parts) == 1:
            parts_split = split_compound(head)
        else:
            parts_split = [{"surface": t["string"], "reading": kata2hira(t["read"])} for t in parts]
        if parts_split and len(parts_split) > 1:
            comp = []
            for p in parts_split:
                da = dict_accent(p["surface"], p["reading"])
                if da:
                    comp.append({**p, "source": "dict", "accents": da[0]["accents"]})
                else:
                    o = ojt_alone(p["surface"])
                    comp.append({**p, "source": "rule",
                                 "accents": [{"n": o["n"], "note": ""}] if o else []})
            unit["compound"] = comp
            if not d:
                o = ojt_alone(lemma)
                if o:
                    unit["lemma_accent"] = {"source": "rule", "entries": [
                        {"reading": o["kana"], "accents": [{"n": o["n"], "note": ""}]}]}
    if kind in ("noun", "prefix") and (not unit.get("lemma_accent") or unit["lemma_accent"]["source"] != "dict"):
        core_pron = kata2hira(clean_pron("".join(t["pron"] for t in toks)))
        r = bika_rule(lemma, lread) or suffix_rule(lemma, lread, core_pron)
        if r:
            accs = [{"n": r[0], "note": r[1]}]
            if len(r) > 2:
                accs.append({"n": r[2], "note": "亦常見"})
            unit["lemma_accent"] = {"source": "rule", "entries": [
                {"reading": lread, "accents": accs}]}
    la = unit.get("lemma_accent")
    if kind in ("noun", "prefix") and la and not unit.get("suffix"):
        unit["display_acc"] = la["entries"][0]["accents"][0]["n"]
        unit["display_src"] = la["source"]
    if kind == "adj" and la:
        fa = unit.get("form_accent")
        if fa and len(fa["segments"]) == 1:
            r = adj_rule(la["entries"][0]["accents"][0]["n"], la["entries"][0]["reading"], fa["segments"][0]["kana"])
            if r:
                kana_f = fa["segments"][0]["kana"]
                # JSUT 實測：〜かった／くて／ければ／くない 新式（保留原位）較常見；〜く 兩者相若，維持傳統
                fa["segments"][0]["n"] = r[0]
                if r[1] is not None:
                    fa["segments"][0]["alt"] = r[1]
                unit["display_acc"] = r[0]
                unit["display_alt"] = r[1]
    if kind == "verb" and unit.get("chain") and len(unit["chain"]) == 2 and la:
        ln = la["entries"][0]["accents"][0]["n"]
        fa = unit.get("form_accent")
        if fa and len(fa["segments"]) == 1:
            n = te_rule(ln, fa["segments"][0]["kana"])
            if n is not None:
                fa["segments"][0]["n"] = n
                unit["display_acc"] = n
    # 多段（例：なされて｜いる）：第一段是動詞て／た形時，用動詞活用規則（なす①→なされて②）
    if kind == "verb" and la and (fa := unit.get("form_accent")) and len(fa["segments"]) >= 2:
        k0 = fa["segments"][0]["kana"]
        if k0.endswith(("て", "で", "た", "だ")):
            n = _verb_form_acc(lemma, lread, la["entries"][0]["accents"][0]["n"], k0)
            if n is not None:
                fa["segments"][0]["n"] = n
    return unit


def split_compound(f):
    """把字典內單一條目的複合詞（如 東京大学）拆成兩個已知詞。"""
    s, read = f["string"], f["read"]
    if len(s) < 3 or not re.search(r"[一-鿿]", s):
        return None
    best = None
    for k in range(1, len(s)):
        a, b = s[:k], s[k:]
        fa, fb = [x for x in feats(a)], [x for x in feats(b)]
        if len(fa) != 1 or len(fb) != 1:
            continue
        if fa[0]["pos"] != "名詞" or fb[0]["pos"] != "名詞":
            continue
        if fa[0]["read"] + fb[0]["read"] != read:
            continue
        ra, rb = kata2hira(fa[0]["read"]), kata2hira(fb[0]["read"])
        score = (a in ACC) + (b in ACC)
        cand = (score, -abs(len(a) - len(b)))
        if best is None or cand > best[0]:
            best = (cand, [{"surface": a, "reading": ra}, {"surface": b, "reading": rb}])
    return best[1] if best else None


_KANJI = re.compile(r'[一-鿿々〆ヶ]')
def _split(s, p):
    a, b = 0, 0
    while a < len(s) and a < len(p) and s[a] == p[a] and not _KANJI.match(s[a]): a += 1
    while b < len(s) - a and b < len(p) - a and s[-1 - b] == p[-1 - b] and not _KANJI.match(s[-1 - b]): b += 1
    return a, b
def unit_ruby(u):
    """單一詞單位嘅振り仮名分段：[[字, 讀音或空字串], ...]"""
    s = u.get("surface", "")
    if not _KANJI.search(s):
        return [[s, ""]]
    lem, lr = u.get("lemma", ""), kata2hira(u.get("lemma_reading") or "")
    seg = None
    if lem and lr:
        a, b = _split(lem, lr)
        core, core_r, pre = lem[a:len(lem) - b], lr[a:len(lr) - b], lem[:a]
        if core and s.startswith(pre + core):
            seg = [[pre, ""], [core, core_r], [s[len(pre + core):], ""]]
    if not seg:
        p = kata2hira(u.get("pron") or "")
        if not p or "ー" in p:
            seg = [[s, ""]]
        else:
            a, b = _split(s, p)
            seg = [[s[:a], ""], [s[a:len(s) - b], p[a:len(p) - b]], [s[len(s) - b:], ""]]
    return [x for x in seg if x[0]]


def ruby(text: str):
    """振り仮名：回傳 [[字, 讀音或空字串], ...]，只為含漢字的部分加讀音。"""
    out = []
    try:
        r = analyze(text)
    except Exception:
        return [[text, ""]]
    for u in r.get("units", []):
        out += unit_ruby(u)
    return out
