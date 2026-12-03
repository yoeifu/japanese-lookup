"""日語查字工具伺服器（Hugging Face Space / 任何 Docker 主機）。"""
import json
import os
import re
from collections import OrderedDict

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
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
  "register": "此詞多用於哪種場合，只可填「書面語」「口語」或「通用」其中一個",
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
  "register": "此文型多用於哪種場合，只可填「書面語」「口語」或「通用」其中一個",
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
                json={"model": CLAUDE_MODEL, "max_tokens": 800, "system": SYSTEM,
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
                json={"model": model, "max_tokens": 800,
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
    res = await ask_claude(SENT_PROMPT.format(sentence=sentence))
    cache_put(key, res)
    return res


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


@app.get("/api/ping")
def ping(req: Request):
    ok = not ACCESS_TOKEN or req.headers.get("x-access-token") == ACCESS_TOKEN
    return JSONResponse({"ok": ok, "ai": PROVIDER})
