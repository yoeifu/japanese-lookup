"""日語分析引擎：分詞、辭書形、變形分析、重音（字典＋規則推算）。"""
import os
import re
from functools import lru_cache

import pyopenjtalk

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
    if not entries:
        return []
    if reading_hira:
        hit = [e for e in entries if e[0] == reading_hira]
        if hit:
            entries = hit
    return [{"reading": r, "accents": parse_acc(a)} for r, a in entries]


# ---------- OpenJTalk ----------
@lru_cache(maxsize=4096)
def frontend(text: str):
    return tuple(tuple(sorted(f.items())) for f in pyopenjtalk.run_frontend(text))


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
    "みる": "嘗試（〜てみる）", "もらう": "〜てもらう", "くれる": "〜てくれる",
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


def suffix_rule(lemma, lread, pron_hira):
    """回傳 (n, 說明) 或 None。"""
    if len(lemma) < 3 and not (len(lemma) == 2 and len(morae(lread)) >= 4):
        return None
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


def te_rule(lemma_n, form_pron):
    """起伏式動詞 て／た形：重音核喺て／た之前兩拍（2拍動詞就喺前一拍）。"""
    m = morae(form_pron)
    if not lemma_n or len(m) < 2 or m[-1] not in ("て", "で", "た", "だ"):
        return None
    n = max(1, min(lemma_n, len(m) - 2))
    return fix_special(m, n)

# ---------- 主分析 ----------
def analyze(text: str):
    text = text.strip()
    fs = feats(text)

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
        content = [ui for ui in uis if out_units[ui].get("kind") not in ("particle", "symbol")
                   and not out_units[ui].get("pos", "").startswith("助動詞")]
        if len(content) == 1:
            ui = content[0]
            u, ut = out_units[ui], units[ui]["tokens"]
            whole = ut[0] == toks[0] and all(i in toks for i in ut)
            if whole and u.get("display_acc") is not None:
                acc, src = u["display_acc"], u.get("display_src", "rule")
        phrase_list.append({"id": p, "accent": acc, "morae": m, "src": src})
    tokens = [{"s": f["string"], "p": phrase_id[i], "u": unit_of.get(i)} for i, f in enumerate(fs)]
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
        "pos": head["pos"] + ("・" + head["pos_group1"] if head["pos_group1"] != "*" else ""),
        "phrase": phrase_id[u["tokens"][0]],
        "clickable": clickable,
        "pron": kata2hira(clean_pron("".join(t["pron"] for t in toks))),
    }
    if not clickable:
        return unit
    if kind == "particle":
        unit.update({"lemma": surface, "lemma_reading": unit["pron"],
                     "pos": "助詞" + ("・" + head["pos_group1"] if head["pos_group1"] != "*" else "")})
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
    unit["lemma"] = lemma
    unit["lemma_reading"] = lread

    # 專有名詞
    if head["pos_group1"] == "固有名詞":
        unit["proper"] = PROPER.get(head["pos_group2"], "專有名詞")

    # 辭書形重音
    d = dict_accent(lemma, lread)
    if d:
        unit["lemma_accent"] = {"source": "dict", "entries": d}
    else:
        o = ojt_alone(lemma)
        if o:
            unit["lemma_accent"] = {"source": "rule", "entries": [
                {"reading": o["kana"], "accents": [{"n": o["n"], "note": ""}]}]}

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
        r = suffix_rule(lemma, lread, core_pron)
        if r:
            unit["lemma_accent"] = {"source": "rule", "entries": [
                {"reading": lread, "accents": [{"n": r[0], "note": r[1]}]}]}
    la = unit.get("lemma_accent")
    if kind in ("noun", "prefix") and la and not unit.get("suffix"):
        unit["display_acc"] = la["entries"][0]["accents"][0]["n"]
        unit["display_src"] = la["source"]
    if kind == "verb" and unit.get("chain") and len(unit["chain"]) == 2 and la:
        ln = la["entries"][0]["accents"][0]["n"]
        fa = unit.get("form_accent")
        if fa and len(fa["segments"]) == 1:
            n = te_rule(ln, fa["segments"][0]["kana"])
            if n is not None:
                fa["segments"][0]["n"] = n
                unit["display_acc"] = n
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
