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


SYSTEM = """你是日語老師，學生是香港人，日語程度 JLPT N1，母語粵語，用繁體中文書面語回答。
只輸出一個 JSON 物件，不要任何其他文字、不要 Markdown。"""

WORD_PROMPT = """句子：{sentence}
要解釋的詞：「{surface}」（辭書形：{lemma}，讀音：{reading}，類別：{kind}）

輸出 JSON，欄位如下：
{{
  "context_zh": "這個詞在這句中的具體意思，繁體中文，一至兩句，要貼合語境",
  "ja": ["國語辭典風格的簡潔日文釋義，最多三個義項；本句用到的義項前面加「▶」"],
  "zh": "一般中文意思，多義用「；」分隔",
  "note": "用法、語感、近義詞分別或常見搭配，繁體中文，一至兩句；沒有就留空字串",
  "example": {{"ja": "一個自然的日文短例句", "zh": "例句中譯"}}
}}"""

GRAMMAR_PROMPT = """句子：{sentence}
要解釋的文法：「{lemma}」

輸出 JSON：
{{
  "context_zh": "這個文法在本句的作用和意思，繁體中文，一至兩句",
  "ja": ["簡潔日文說明"],
  "zh": "一般中文意思",
  "note": "接續方法及近似文法的分別，繁體中文",
  "example": {{"ja": "日文例句", "zh": "中譯"}}
}}"""

PARTICLE_PROMPT = """句子：{sentence}
要解釋的助詞：「{surface}」（{kind}）

輸出 JSON：
{{
  "context_zh": "這個助詞在本句的具體作用（例如表示對象、地點、手段、被動的動作主體等），並說明它連接了哪兩個成分，繁體中文，一至兩句",
  "ja": ["這個助詞的主要用法，最多四項；本句用到的用法前面加「▶」"],
  "zh": "本句這個用法大約對應的中文說法",
  "note": "容易混淆的助詞分別（例如 に／で、は／が），只講和本句相關的，繁體中文",
  "example": {{"ja": "同一用法的日文例句", "zh": "中譯"}}
}}"""

SENT_PROMPT = """把以下日文翻譯成自然的繁體中文書面語，並簡短說明句子結構重點。
日文：{sentence}

輸出 JSON：
{{"translation": "中文翻譯", "note": "一至三句結構或語感重點，繁體中文"}}"""


async def ask_claude(prompt: str):
    if os.environ.get("MOCK_AI"):  # 只供預覽截圖用
        if "翻譯" in prompt:
            return {"translation": "我會把秘密毫不保留地公開。舉例說，NTT DoCoMo 的「iD」是怎樣誕生的？",
                    "note": "「手の内を明かす」是慣用語，意思是公開自己的底牌或做法。"}
        if "食べる" in prompt:
            return {"context_zh": "在這句中指「（某人）沒能讓他吃」或「被逼吃卻沒吃成」，視乎前文；最常見是使役受身「被迫吃」的否定過去。",
                    "ja": ["▶食物を口に入れ、かんで飲み込む。", "生計を立てる。"], "zh": "吃；謀生",
                    "note": "させられる＝使役受身，表示「被迫做」。",
                    "example": {"ja": "子供の頃、嫌いな野菜を食べさせられた。", "zh": "小時候被逼吃討厭的蔬菜。"}}
        return {"context_zh": "在這句中指「底牌、心中的打算」，即自己的做法和秘訣。", "ja": ["てのひら。", "▶心の中で考えている計画。"],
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


@app.get("/api/ping")
def ping(req: Request):
    ok = not ACCESS_TOKEN or req.headers.get("x-access-token") == ACCESS_TOKEN
    return JSONResponse({"ok": ok, "ai": PROVIDER})
