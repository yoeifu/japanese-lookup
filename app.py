"""日語查字工具伺服器（Hugging Face Space / 任何 Docker 主機）。"""
import json
import os
import re
from collections import OrderedDict

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import engine

ACCESS_TOKEN = os.environ.get("ACCESS_TOKEN", "")

# ---- AI 供應商（填邊個 key 就用邊個；可用 AI_PROVIDER 強制指定）----
ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
# 其他 OpenAI 格式服務（例如通義千問）
AI_BASE_URL = os.environ.get("AI_BASE_URL", "").rstrip("/")
AI_API_KEY = os.environ.get("AI_API_KEY", "")
AI_MODEL = os.environ.get("AI_MODEL", "")


def pick_provider():
    forced = os.environ.get("AI_PROVIDER", "").lower()
    if forced:
        return forced
    if DEEPSEEK_KEY:
        return "deepseek"
    if ANTHROPIC_KEY:
        return "anthropic"
    if AI_BASE_URL and AI_API_KEY:
        return "openai"
    return ""


PROVIDER = pick_provider()

# ---- 同步（Upstash Redis REST）----
UPSTASH_URL = os.environ.get("UPSTASH_REDIS_REST_URL", "").rstrip("/")
UPSTASH_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "")
SYNC_KEY = "jlookup:data"

# ---- 語音 ----
AZURE_KEY = os.environ.get("AZURE_SPEECH_KEY", "")
AZURE_REGION = os.environ.get("AZURE_SPEECH_REGION", "")
AZURE_VOICE = os.environ.get("AZURE_SPEECH_VOICE", "ja-JP-NanamiNeural")
_audio: OrderedDict = OrderedDict()
HERE = os.path.dirname(__file__)

app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
_cache: OrderedDict = OrderedDict()


def cache_get(key):
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]


def cache_put(key, val):
    _cache[key] = val
    if len(_cache) > 2000:
        _cache.popitem(last=False)


def check_token(req: Request):
    if ACCESS_TOKEN and req.headers.get("x-access-token") != ACCESS_TOKEN:
        raise HTTPException(401, "通行碼不正確")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-cache"})


@app.get("/api/analyze")
def analyze(text: str):
    text = text.strip()[:2000]
    if not text:
        return {"text": "", "phrases": [], "units": []}
    return engine.analyze(text)


SYSTEM = """你是日語老師。判斷詞義時，先理解整句的語氣、文體和寫作目的（例如廣告、評論、小說），再決定詞語在句中的褒貶和含義，學生是香港人，日語程度 JLPT N1，母語粵語，用繁體中文書面語回答。
只輸出一個 JSON 物件，不要任何其他文字、不要 Markdown。"""

WORD_PROMPT = """句子：{sentence}
要解釋的詞：「{surface}」（辭書形：{lemma}，讀音：{reading}，類別：{kind}）

輸出 JSON，欄位如下：
{{
  "context_zh": "這個詞在這句中的具體意思，繁體中文，一至兩句。必須根據整句及上下文判斷褒貶和語氣，不可直接套用詞典的一般語感",
  "register": "此詞本身的語體（不是本句的語體），只可填以下其中一個：「書面語」＝主要見於文章、公文、新聞或正式致辭，用於日常對話會顯得生硬（如 当該、基づく、取り扱う）；「口語」＝主要用於日常對話，寫進正式文章會顯得隨便（如 すごく、ちゃんと、やっぱり）；「通用」＝對話和文章都自然使用（如 ある、会社、情報）。無法明確歸入前兩者時，一律填「通用」",
  "nuance": "一般語感與本句語感的比較，繁體中文，一句。例如：『一般帶貶義，但本句用作讚賞，指有個性、不隨波逐流』；如兩者一致，寫『與一般語感相同』",
  "zh": "一般中文意思，多義用「；」分隔",
  "note": "用法、語感、近義詞分別或常見搭配，繁體中文，一至兩句；沒有就留空字串",
  "example": {{"ja": "一個自然的日文短例句", "zh": "例句中譯"}}
}}"""

GRAMMAR_PROMPT = """句子：{sentence}
要解釋的文型：「{lemma}」

請用淺白易明的中文解釋，假設讀者懂日語但不熟悉語言學術語。避免「格助詞」「連用形」「接續」等術語；如必須使用，要即時用一句白話解釋。多用「相當於中文的……」來說明。

輸出 JSON：
{{
  "context_zh": "這個文型在本句的意思，用白話說明，繁體中文，一至兩句",
  "zh": "相當於中文的哪些說法",
  "register": "此文型本身的語體（不是本句的語體），只可填以下其中一個：「書面語」＝主要見於文章、公文、新聞或正式致辭，用於日常對話會顯得生硬（如 〜に基づき、〜につき、〜において）；「口語」＝主要用於日常對話，寫進正式文章會顯得隨便（如 〜ちゃう、〜じゃん、〜って）；「通用」＝對話和文章都自然使用（如 〜ている、〜から、〜ために）。無法明確歸入前兩者時，一律填「通用」",
  "note": "前面要接甚麼詞（用例子說明，不用術語），以及和相似說法的分別，繁體中文，一至兩句",
  "example": {{"ja": "日文例句", "zh": "中譯"}}
}}"""

PARTICLE_PROMPT = """句子：{sentence}
要解釋的助詞：「{surface}」

請用淺白易明的中文解釋，假設讀者懂日語但不熟悉語言學術語。不要使用「格助詞」「連用修飾」「動作主體」等術語；直接說明它在句中把甚麼和甚麼連起來、意思是甚麼，多用「相當於中文的……」來說明。

輸出 JSON：
{{
  "context_zh": "用一至兩句白話說明這個助詞在本句的作用，例如『這裡的に表示「向」，即逼近核心』",
  "uses": ["這個助詞最常見的幾種用法，每項用一句白話中文加一個極短日文例子，最多四項；本句用到的那項前面加「▶」"],
  "zh": "本句這個用法相當於中文的甚麼字或說法",
  "note": "如本句容易和其他助詞混淆（例如に／で、は／が），用一兩句白話說明分別；沒有就留空字串",
  "example": {{"ja": "同一用法的簡短日文例句", "zh": "中譯"}}
}}"""

STRUCT_PROMPT = """請拆解以下日文句子的結構，幫助讀者看懂長句。用淺白中文，避免語言學術語（如必須用「主語」「述語」「修飾」這類基本詞可以，但不要用更專門的術語）。
日文：{sentence}

輸出 JSON：
{{
  "skeleton": "把句子刪去所有修飾成分後剩下的最簡骨幹（日文），例如『会社が売上を増やしている』",
  "skeleton_zh": "骨幹的中文意思",
  "parts": [
    {{"text": "句中原文片段（按句子順序，覆蓋整句，每段不要太長）", "role": "這一段的角色，只可用：主語、賓語、述語、修飾、補充、連接、時間地點、話題 其中之一", "note": "用一句白話說明這段在句中做甚麼，例如『修飾後面的「会社」，說明是哪間公司』"}}
  ],
  "tip": "閱讀這句的竅門，一至兩句，例如先找哪個動詞、哪個詞在修飾哪個詞"
}}"""

SENT_PROMPT = """把以下日文翻譯成自然的繁體中文書面語，並簡短說明句子結構重點。
日文：{sentence}

輸出 JSON：
{{"translation": "中文翻譯", "note": "一至三句結構或語感重點，繁體中文"}}"""


async def ask_claude(prompt: str):
    if os.environ.get("MOCK_AI"):  # 只供預覽截圖用
        if "其餘每個場合" in prompt:
            return {"items": [
                {"scene": "polite", "ja": "この件は来月に延期しませんか。", "diff": ["延期しませんか"]},
                {"scene": "casual", "ja": "これ、来月にしない？", "diff": ["これ", "来月にしない？"]},
                {"scene": "keigo", "ja": "本件につきましては、来月に改めてご相談させていただけないでしょうか。", "diff": ["本件につきましては", "ご相談させていただけないでしょうか"]},
                {"scene": "email", "ja": "本件につきまして、来月改めてご相談させていただけますと幸いです。", "diff": ["本件につきまして", "幸いです"]}],
                "summary": "越正式，主語越由「これ／この件」改為「本件」，動詞亦由普通形變為謙讓語及較長的請求句式。"}
        if "最自然的日文說法" in prompt:
            return {"ja": "この件、来月に回しませんか。", "note": "「回す」指把事情轉到之後處理，比「延期」輕鬆，適合同事之間。「〜ませんか」是有禮貌的提議。", "key": ["回す", "〜ませんか"]}
        if "拆解" in prompt:
            return {"skeleton": "会社が売上を増やしている", "skeleton_zh": "公司正在增加營業額",
                    "parts": [{"text": "毎年", "role": "時間地點", "note": "說明動作發生的頻率：每年"},
                              {"text": "売上を", "role": "賓語", "note": "「増やす」的對象：營業額"},
                              {"text": "増やしている", "role": "述語", "note": "句子的核心動作：正在增加"},
                              {"text": "会社", "role": "主語", "note": "被前面整段修飾，即「每年增加營業額的」公司"}],
                    "tip": "先找最後的名詞「会社」，前面整段都是修飾它的。"}
        if "翻譯" in prompt:
            return {"translation": "我會把秘密毫不保留地公開。舉例說，NTT DoCoMo 的「iD」是怎樣誕生的？",
                    "note": "「手の内を明かす」是慣用語，意思是公開自己的底牌或做法。"}
        if "文型" in prompt:
            return {"context_zh": "這裡表示「從……的角度來看」，即以世界各地的不良少年作為例子之首。",
                    "zh": "以……為首、包括……在內", "register": "書面語",
                    "note": "前面接名詞，例如「東京をはじめとする大都市」。比「など」更正式。",
                    "example": {"ja": "東京をはじめとする大都市", "zh": "以東京為首的大城市"}}
        if "食べる" in prompt:
            return {"context_zh": "在這句中指「（某人）沒能讓他吃」或「被逼吃卻沒吃成」，視乎前文；最常見是使役受身「被迫吃」的否定過去。",
                    "nuance": "與一般語感相同。", "register": "通用", "zh": "吃；謀生",
                    "note": "させられる＝使役受身，表示「被迫做」。",
                    "example": {"ja": "子供の頃、嫌いな野菜を食べさせられた。", "zh": "小時候被逼吃討厭的蔬菜。"}}
        return {"context_zh": "在這句中指「底牌、心中的打算」，即自己的做法和秘訣。", "nuance": "與一般語感相同。", "register": "通用",
                "zh": "手掌；勢力範圍；本領；心中打算", "note": "常用「手の内を明かす／読む」。",
                "example": {"ja": "相手の手の内を読む。", "zh": "看穿對方的底牌。"}}
    if not PROVIDER:
        raise HTTPException(500, "伺服器未設定 AI key（DEEPSEEK_API_KEY 或 ANTHROPIC_API_KEY）")
    async with httpx.AsyncClient(timeout=45) as client:
        if PROVIDER == "anthropic":
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": CLAUDE_MODEL, "max_tokens": 1500, "system": SYSTEM,
                      "messages": [{"role": "user", "content": prompt}]},
            )
        else:
            if PROVIDER == "deepseek":
                url, key, model = "https://api.deepseek.com/chat/completions", DEEPSEEK_KEY, DEEPSEEK_MODEL
                extra = {"thinking": {"type": "disabled"}}
            else:
                url, key, model = AI_BASE_URL + "/chat/completions", AI_API_KEY, AI_MODEL
                extra = {}
            r = await client.post(
                url,
                headers={"authorization": f"Bearer {key}", "content-type": "application/json"},
                json={"model": model, "max_tokens": 1500,
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": prompt}], **extra},
            )
    if r.status_code != 200:
        raise HTTPException(502, f"AI 服務錯誤 {r.status_code}: {r.text[:200]}")
    data = r.json()
    if PROVIDER == "anthropic":
        text = "".join(b.get("text", "") for b in data.get("content", []))
    else:
        text = data["choices"][0]["message"].get("content") or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0) if m else text)
    except Exception:
        return {"context_zh": text.strip()}


@app.post("/api/explain")
async def explain(req: Request):
    check_token(req)
    b = await req.json()
    sentence = (b.get("sentence") or "")[:600]
    kind = b.get("kind", "")
    key = ("w", sentence, b.get("surface"), b.get("lemma"))
    if (hit := cache_get(key)) is not None:
        return hit
    tpl = {"grammar": GRAMMAR_PROMPT, "particle": PARTICLE_PROMPT}.get(kind, WORD_PROMPT)
    if sentence.strip("。、！？!? 　") == (b.get("surface") or ""):
        tpl += "\n注意：用戶只提供了這個詞，沒有上下文。context_zh 請改為寫最常用的意思，並在 ja 列出主要義項（不用加「▶」）。"
    res = await ask_claude(tpl.format(sentence=sentence, surface=b.get("surface", ""),
                                      lemma=b.get("lemma", ""), reading=b.get("reading", ""),
                                      kind=b.get("pos", kind)))
    cache_put(key, res)
    return res


@app.post("/api/translate")
async def translate(req: Request):
    check_token(req)
    b = await req.json()
    sentence = (b.get("sentence") or "")[:1500]
    key = ("s", sentence)
    if (hit := cache_get(key)) is not None:
        return hit
    res = {}
    for _ in range(2):  # 有時 AI 回覆不完整，最多再試一次
        res = await ask_claude(SENT_PROMPT.format(sentence=sentence))
        t = res.get("translation") or res.get("zh") or res.get("翻譯") or ""
        if isinstance(t, str) and t.strip():
            res["translation"] = t.strip()
            cache_put(key, res)
            return res
    raise HTTPException(502, "AI 未能產生翻譯，請再試一次")


@app.post("/api/structure")
async def structure(req: Request):
    check_token(req)
    b = await req.json()
    sentence = (b.get("sentence") or "")[:800]
    key = ("st", sentence)
    if (hit := cache_get(key)) is not None:
        return hit
    res = await ask_claude(STRUCT_PROMPT.format(sentence=sentence))
    cache_put(key, res)
    return res


# ---------- 同步 ----------
async def redis(*cmd):
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(UPSTASH_URL, headers={"authorization": f"Bearer {UPSTASH_TOKEN}"}, json=list(cmd))
    if r.status_code != 200:
        raise HTTPException(502, f"同步資料庫錯誤 {r.status_code}")
    return r.json().get("result")


def _merge(a: dict, b: dict) -> dict:
    """合併兩份資料。清除紀錄以時間戳記為準，生字及紀錄以 (key, t) 合併。"""
    out = {}
    for k in ("hist_cleared", "reports_cleared", "words_deleted"):
        if k == "words_deleted":
            out[k] = {**(a.get(k) or {}), **(b.get(k) or {})}
        else:
            out[k] = max(a.get(k) or 0, b.get(k) or 0)

    def merge_list(name, keyf, cleared=0, limit=None):
        m = {}
        for it in (a.get(name) or []) + (b.get(name) or []):
            if not isinstance(it, dict) or (it.get("t") or 0) < cleared:
                continue
            key = keyf(it)
            if key not in m or (it.get("t") or 0) > (m[key].get("t") or 0):
                m[key] = it
        lst = sorted(m.values(), key=lambda x: -(x.get("t") or 0))
        return lst[:limit] if limit else lst

    out["hist"] = merge_list("hist", lambda x: x.get("text"), out["hist_cleared"], 300)
    out["reports"] = merge_list("reports", lambda x: (x.get("lemma"), x.get("sentence"), x.get("t")), out["reports_cleared"])
    words = merge_list("words", lambda x: (x.get("lemma"), x.get("sentence")))
    dele = out["words_deleted"]
    out["words"] = [w for w in words if (w.get("t") or 0) > dele.get(f'{w.get("lemma")}|{w.get("sentence")}', 0)]
    counts = {}
    for src in (a.get("counts") or {}, b.get("counts") or {}):
        for dev, c in src.items():
            d = counts.setdefault(dev, {})
            for lemma, n in (c or {}).items():
                d[lemma] = max(d.get(lemma, 0), n)
    out["counts"] = counts
    out["express"] = {**(a.get("express") or {}), **(b.get("express") or {})}
    return out


@app.get("/api/sync/status")
def sync_status():
    return {"enabled": bool(UPSTASH_URL and UPSTASH_TOKEN)}


@app.post("/api/sync")
async def sync(req: Request):
    check_token(req)
    if not (UPSTASH_URL and UPSTASH_TOKEN):
        raise HTTPException(400, "伺服器尚未設定同步")
    local = await req.json()
    raw = await redis("GET", SYNC_KEY)
    server = json.loads(raw) if raw else {}
    merged = _merge(server, local)
    await redis("SET", SYNC_KEY, json.dumps(merged, ensure_ascii=False))
    return merged


# ---------- 表達 ----------
SCENES = {
    "polite": "一般禮貌：用です・ます體，對陌生人、店員或初次見面的人",
    "casual": "朋友閒談：非常隨意的口語，對朋友或家人，可用縮略及語氣詞",
    "work": "職場同事：同事之間，有禮貌但不生硬，以です・ます為主",
    "keigo": "敬語：對上司或客人，正確使用尊敬語及謙讓語",
    "email": "商務電郵：書面、正式，可加入電郵常用的客套語",
}

EXPRESS_PROMPT = """把以下意思翻譯成在指定場合中最自然的日文說法。原文可能是中文、粵語、英文或其他語言。
原文：{text}
場合：{scene}

所有中文必須使用繁體中文書面語（不可使用粵語口語字）。
輸出 JSON：
{{
  "ja": "一句（或一小段）最自然的日文",
  "note": "一至兩句繁體中文書面語，說明關鍵用字或語氣為何適合此場合",
  "key": ["句中最值得留意的一至三個日文詞語或說法"]
}}"""

COMPARE_PROMPT = """原文：{text}
以下是「{base_scene}」場合的日文：{base_ja}

請為其餘每個場合各寫一句最自然的日文，並找出與上面那句不同的關鍵字眼。
場合：
{others}

所有中文必須使用繁體中文書面語。
輸出 JSON：
{{
  "items": [{{"scene": "場合代號", "ja": "日文", "diff": ["與基準句不同的關鍵日文字眼，一至三個，必須是 ja 中原樣出現的片段"]}}],
  "summary": "一句繁體中文書面語，總結不同場合在用字上的規律"
}}"""


@app.post("/api/express")
async def express(req: Request):
    check_token(req)
    b = await req.json()
    text, scene = (b.get("text") or "")[:500], b.get("scene")
    if scene not in SCENES:
        raise HTTPException(400, "場合不正確")
    key = ("ex", text, scene, b.get("retry", 0))
    if (hit := cache_get(key)) is not None:
        return hit
    prompt = EXPRESS_PROMPT.format(text=text, scene=SCENES[scene])
    if b.get("retry"):
        prompt += f"\n請提供另一種同樣自然、但用字不同的說法（避免：{b.get('avoid', '')}）。"
    res = await ask_claude(prompt)
    cache_put(key, res)
    return res


@app.post("/api/express/compare")
async def express_compare(req: Request):
    check_token(req)
    b = await req.json()
    text, scene, base = (b.get("text") or "")[:500], b.get("scene"), (b.get("base") or "")[:500]
    others = "\n".join(f"- {k}：{v}" for k, v in SCENES.items() if k != scene)
    key = ("cmp", text, scene, base)
    if (hit := cache_get(key)) is not None:
        return hit
    res = await ask_claude(COMPARE_PROMPT.format(text=text, base_scene=SCENES.get(scene, scene), base_ja=base, others=others))
    cache_put(key, res)
    return res


# ---------- 朗讀 ----------
@app.get("/api/tts/status")
def tts_status():
    return {"azure": bool(AZURE_KEY and AZURE_REGION)}


def _ojt_wav(text: str) -> bytes:
    import io, wave
    import numpy as np
    import pyopenjtalk
    x, sr = pyopenjtalk.tts(text)
    pcm = np.clip(x, -32768, 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    return buf.getvalue()


@app.get("/api/tts")
async def tts(text: str, engine: str = "azure", k: str = "", rate: str = "0%"):
    if ACCESS_TOKEN and k != ACCESS_TOKEN:
        raise HTTPException(401, "通行碼不正確")
    text = text.strip()[:400]
    if not text:
        raise HTTPException(400, "沒有文字")
    key = (engine, text, rate)
    if key in _audio:
        data, mime = _audio[key]
    elif engine == "ojt":
        data, mime = _ojt_wav(text), "audio/wav"
    else:
        if not (AZURE_KEY and AZURE_REGION):
            raise HTTPException(400, "伺服器尚未設定 Azure 語音")
        from xml.sax.saxutils import escape
        ssml = (f'<speak version="1.0" xml:lang="ja-JP"><voice name="{AZURE_VOICE}">'
                f'<prosody rate="{escape(rate)}">{escape(text)}</prosody></voice></speak>')
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(
                f"https://{AZURE_REGION}.tts.speech.microsoft.com/cognitiveservices/v1",
                headers={"Ocp-Apim-Subscription-Key": AZURE_KEY, "Content-Type": "application/ssml+xml",
                         "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3", "User-Agent": "jlookup"},
                content=ssml.encode("utf-8"))
        if r.status_code != 200:
            raise HTTPException(502, f"Azure 語音錯誤 {r.status_code}")
        data, mime = r.content, "audio/mpeg"
    _audio[key] = (data, mime)
    if len(_audio) > 300:
        _audio.popitem(last=False)
    return Response(data, media_type=mime, headers={"Cache-Control": "public, max-age=31536000"})


@app.get("/api/ping")
async def ping(req: Request):
    if UPSTASH_URL and UPSTASH_TOKEN:
        try:
            await redis("EXISTS", SYNC_KEY)
        except Exception:
            pass
    ok = not ACCESS_TOKEN or req.headers.get("x-access-token") == ACCESS_TOKEN
    return JSONResponse({"ok": ok, "ai": PROVIDER})
