import math
import hashlib
"""日語查字工具伺服器（Hugging Face Space / 任何 Docker 主機）。"""
import json
import time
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


@app.get("/admin")
async def admin_page():
    return FileResponse(os.path.join(HERE, "static", "admin.html"))


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-cache"})


@app.get("/api/analyze")
def analyze(text: str, force: str = ""):
    text = text.strip()[:2000]
    if not text:
        return {"text": "", "phrases": [], "units": []}
    fd = {}
    for kv in force.split("|"):
        if "=" in kv:
            k_, v_ = kv.split("=", 1)
            fd[k_] = v_
    return engine.analyze(text, fd or None)


SYSTEM = """你是日語老師。判斷詞義時，先理解整句的語氣、文體和寫作目的（例如廣告、評論、小說），再決定詞語在句中的褒貶和含義，學生是香港人，日語程度 JLPT N1，母語粵語，用繁體中文書面語回答。
只輸出一個 JSON 物件，不要任何其他文字、不要 Markdown。"""

WORD_PROMPT = """句子：{sentence}
要解釋的詞：「{surface}」（辭書形：{lemma}，讀音：{reading}。斷詞程式推測的類別：{kind}。這些資料由自動斷詞產生，可能有誤，一切以整句意思為準）

輸出 JSON，欄位如下：
{{
  "context_zh": "這個詞在這句中的具體意思，繁體中文，一至兩句。必須根據整句及上下文判斷褒貶和語氣，不可直接套用詞典的一般語感",
  "register": "此詞本身的語體（不是本句的語體），只可填以下其中一個：「書面語」＝主要見於文章、公文、新聞或正式致辭，用於日常對話會顯得生硬（如 当該、基づく、取り扱う）；「口語」＝主要用於日常對話，寫進正式文章會顯得隨便（如 すごく、ちゃんと、やっぱり）；「通用」＝對話和文章都自然使用（如 ある、会社、情報）。無法明確歸入前兩者時，一律填「通用」",
  "nuance": "一般語感與本句語感的比較，繁體中文，一句。例如：『一般帶貶義，但本句用作讚賞，指有個性、不隨波逐流』；如兩者一致，寫『與一般語感相同』",
  "zh": "一般中文意思，多義用「；」分隔",
  "senses": ["這個詞本身的主要義項（不限於本句），按常用程度排列，最多 4 個，每個是簡短的繁體中文，例如「東西；物品」「（形式名詞）事情、道理」"],
  "sense_used": "本句用的是 senses 中第幾個（由 1 開始的數字）；都不是就填 0",
  "note": "用法、語感、近義詞分別或常見搭配，繁體中文，一至兩句；沒有就留空字串",
  "syn": ["最多三個與此詞意思相近、而且在現代日語中更常用的日文詞（辭書形，不可與此詞相同），只在真的能互相替換時才列出；沒有就回傳空陣列"],
  "phrase": {{"ja": "如果此詞在本句中屬於一個固定說法、慣用句或常見搭配（例如「見分けがつかない」→ 填「見分けがつく」），填該說法的辭書形；否則留空字串", "reading": "該說法的平假名讀音", "zh": "該說法的中文意思"}},
  "example": {{"ja": "一個自然的日文短例句，必須真的用到「{lemma}」這個詞（可以是活用形或漢字寫法），不可改用近義詞", "zh": "例句中譯"}},
  "rare": "此詞是否古語、廢語或現代日語幾乎不用的極罕見詞，true 或 false",
  "maybe": "如果「{surface}」很可能是打錯字、漏字或斷詞錯誤（例如勉強用古語才解釋得通），填學習者最可能想查的現代日文詞；否則留空字串。不要用古語強行解釋"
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

# 背景前設：華人學日文常見的語感差異（整理自中日誤用研究），只作 AI 判斷參考
JA_FEEL_RULES = """1 助詞決定角色（中文靠語序）；2 は／が 的分工；3 地點的 に／で／を；4 經過路線用 を；5 来る・行く 的目的地用 に；6 心理動詞的助詞（が／を／に）；7 連體修飾不必加 の（中文「的」）；8 不用 て 形一直串連；9 時態：ル形／タ形 跟主句時間關係（来る前に 不是 来た前に）；10 ている 表示結果狀態；11 省略「私は」等人稱；12 用受身保持視點；13 授受 あげる／くれる／もらう；14 授受・受身・移動動詞表達說話人立場；15 感情・願望的人稱限制（〜たがる 等）；16 自他動詞、使役、可能的選擇；17 中日同形詞意思不同；18 同形詞詞性不同；19 搭配習慣不同（例：強い思い，不說 深い思い）；20 近義詞和多義詞的分辨；21 婉轉表達、不直接拒絕；22 句末表達（言いさし、〜けど 等）"""

STRUCT_PROMPT = """請幫讀者讀懂以下日文句子。讀者是以中文為母語的高級日語學習者。用淺白的繁體中文書面語，避免語言學術語（不要用「賓語」「述語」「修飾」這類詞）。
日文：{sentence}
{patterns}
以下是華人學日文常見的語感差異，作為你判斷的背景（不要在輸出中逐條列出）：
{rules}

輸出 JSON：
{{
  "summary": "一句話總結整句意思（繁體中文）",
  "core": "句子最核心的部分（日文原文片段）",
  "core_zh": "核心部分的中文意思",
  "feel": [{{"text": "句中值得學習的日文說法（原文片段）", "tag": "所屬類別，用簡短名稱，例如「視點與受身」「同形詞」「名詞化收句」", "note": "一至兩句：日本人為甚麼這樣說、這個說法的語感，特別是中文母語者不一定會想到的地方。直接講日文的道理，不用寫出錯誤的中文式日文"}}],
  "grammar": [{{"pattern": "文型（例：〜ため）", "level": "JLPT 級別，例如 N3；資料庫有提供級別就照用，否則按一般 JLPT 參考書判斷", "note": "在本句的意思和作用，一句", "example": "一個簡短的日文例句"}}],
  "particles": [{{"p": "助詞", "text": "句中包含這個助詞的片段", "note": "在本句的作用，用「相當於中文的……」等白話說明，一至兩句"}}],
  "tip": "一個可以套用到其他句子的閱讀竅門，一至兩句"
}}
feel 只寫真正值得學的 1 至 3 點，沒有就給空陣列；particles 只列重要的助詞，最多 5 個，同一個助詞只列一次。
助詞說明的特別要求：
- 以下組合一律當作一個助詞，p 填整個組合，不要拆開：までに、までは、からは、からも、には、にも、では、でも（助詞用法）、とは、とも、へは、への、との、での、からの、までの。
- 「には」「では」「とは」「からは」「までは」「へは」等「助詞＋は」：p 填整個組合（例如「には」），note 要說明加了「は」之後多了甚麼語感（例如把該部分提出來作話題、帶出對比、限定範圍），以及不加「は」時有何分別。
- 能力、知覺、擁有、需要等述語（できる、わかる、見える、聞こえる、ある〔擁有〕、要る、必要だ、難しい等），其主體常用「に」或「には」標示（例：私にはできない、消費者には見えない）；遇到時要說明這一點。"""

SENT_PROMPT = """把以下日文翻譯成自然的繁體中文書面語（必須用繁體字，不可用簡體字），並簡短說明句子結構重點。
日文：{sentence}

輸出 JSON：
{{"translation": "中文翻譯", "note": "一至三句結構或語感重點，繁體中文"}}"""


async def _ask_raw(prompt: str, strong: bool = False, max_tokens: int = 1500):
    if os.environ.get("MOCK_AI"):  # 只供預覽截圖用
        if "其餘每個場合" in prompt:
            return {"items": [
                {"scene": "polite", "ja": "この件は来月に延期しませんか。", "diff": ["延期しませんか"]},
                {"scene": "casual", "ja": "これ、来月にしない？", "diff": ["これ", "来月にしない？"]},
                {"scene": "keigo", "ja": "本件につきましては、来月に改めてご相談させていただけないでしょうか。", "diff": ["本件につきましては", "ご相談させていただけないでしょうか"]},
                {"scene": "email", "ja": "本件につきまして、来月改めてご相談させていただけますと幸いです。", "diff": ["本件につきまして", "幸いです"]}],
                "summary": "越正式，主語越由「これ／この件」改為「本件」，動詞亦由普通形變為謙讓語及較長的請求句式。"}
        if "要解釋的詞" in prompt:
            return {"context_zh": "指賣魚、蔬菜等食材的實體街市。", "register": "通用", "nuance": "與一般語感相同",
                    "zh": "街市；市場", "senses": ["街市、菜市場", "（經濟）市場、行情"], "sense_used": 1,
                    "note": "實體市場讀いちば，經濟用語讀しじょう。", "phrase": {"ja": "", "reading": "", "zh": ""},
                    "example": {"ja": "朝早く市場へ買い物に行く。", "zh": "一早去街市買東西。"}}
        if "比較以下兩個日文詞" in prompt:
            return {"same": "兩者都表示遇到意外情況時不知如何是好。",
                    "words": [{"word": "戸惑う", "reading": "とまどう", "core": "突如其來、一時不知如何應對", "register": "通用", "collo": ["対応に戸惑う", "戸惑いを隠せない"]},
                              {"word": "迷う", "reading": "まよう", "core": "在幾個選擇之間猶豫不決", "register": "通用", "collo": ["道に迷う", "判断に迷う"]}],
                    "rule": "重點在「突然、反應不及」用戸惑う；重點在「選擇、拿不定主意」用迷う。",
                    "pairs": [{"a": "急に英語で話しかけられて戸惑った。", "b": "どちらの服を買うか迷っている。", "a_zh": "突然被人用英語搭話，一時不知所措。", "b_zh": "正在猶豫買哪件衣服。"}],
                    "quiz": {"sentence": "初めての職場で、慣れないルールに＿＿＿。", "answer": 0, "zh": "在第一份工作，對不熟悉的規則感到無所適從。", "explain": "面對陌生環境、不知如何應對，用戸惑う。"}}
        if "請出兩類溫習內容" in prompt:
            return {"compare": [{"base": "戸惑う", "a": "戸惑う", "b": "うろたえる", "b_reading": "うろたえる", "b_zh": "驚慌失措", "sentence": "地震の揺れに＿＿＿、外へ飛び出した。", "zh": "被地震嚇得驚慌失措，衝了出去。", "answer": 1, "explain": "「うろたえる」帶有慌張、失去冷靜的動作；「戸惑う」只是不知如何應對，較平靜。"}], "extend": [
                {"base": "確認する", "kind": "場合說法", "question": "同事之間說「我先看看」，換成商務電郵請對方確認，應該怎樣寫？", "sentence": "ちょっと確認するね。",
                 "options": ["確認いたします", "ご確認いただけますでしょうか", "チェックしときます", "確認してね"], "answer": 1, "explain": "「確認いたします」是自己去確認（謙讓）；請對方確認要用「ご確認いただけますでしょうか」。"},
                {"base": "戸惑い", "kind": "近義分別", "question": "突然被問到沒有準備的問題，一時不知如何反應，最貼切的是？", "sentence": "",
                 "options": ["迷う", "戸惑う", "悩む", "困らせる"], "answer": 1, "explain": "「戸惑う」重點是突如其來、不知如何應對；「迷う」是在選擇之間猶豫；「悩む」是長時間苦惱。"},
                {"base": "やり遂げる", "kind": "常用搭配", "question": "「堅持到最後完成任務」最自然的說法是？", "sentence": "",
                 "options": ["任務をやり遂げる", "任務をやり終わる", "任務をやり出す", "任務をやり直す"], "answer": 0, "explain": "「やり遂げる」強調克服困難完成；「やり直す」是重做。"}],
              "discover": [
                {"word": "手応え", "reading": "てごたえ", "level": "N2", "meaning": "做完之後感覺到的把握", "distractors": ["事前的心理準備", "對結果的失望", "旁人的評價"], "example": "今回の面接は手応えがあった。", "example_zh": "今次面試覺得有把握。", "why": "與你查過的「やり遂げる」一樣，描述做事之後的感受。"},
                {"word": "途方に暮れる", "reading": "とほうにくれる", "level": "N1", "meaning": "走投無路、不知如何是好", "distractors": ["猶豫不決", "心情低落", "迷失方向"], "example": "道に迷って途方に暮れた。", "example_zh": "迷了路，不知如何是好。", "why": "比你查過的「戸惑い」程度更強。"},
                {"word": "一環", "reading": "いっかん", "level": "N1", "meaning": "（計劃的）一部分", "distractors": ["一次過、一口氣", "唯一的方法", "整體方針"], "example": "研修の一環として工場を見学した。", "example_zh": "作為培訓的一部分參觀了工廠。", "why": "與你查過的「一元的」一樣，常見於公司文件。"}],
              "own": [{"lemma": "戸惑う", "gloss": "不知所措、困惑", "distractors": ["猶豫不決", "長期苦惱", "驚慌逃走"], "ex": "新しいシステムの操作に戸惑う社員が多い。", "ex_word": "戸惑う", "ex_zh": "很多員工對新系統的操作感到無所適從。", "near": ["迷う", "悩む", "慌てる"], "ex_reading": "とまどう", "sound": ["戸締まる", "留まる", "惑う"]},
                      {"lemma": "通う", "gloss": "定期往返", "distractors": ["偶然經過", "搬家遷居", "短暫停留"], "ex": "週に三回ジムに通っている。", "ex_word": "通って", "ex_zh": "每星期去三次健身室。", "near": ["寄る", "訪れる", "戻る"]},
                      {"lemma": "東京", "gloss": "日本首都", "distractors": ["日本古都", "北海道首府", "九州大城市"]}]}
        if "日語讀音專家" in prompt:
            out = []
            if "辛い" in prompt: out.append({"word": "辛い", "reading": "からい", "confidence": "high", "reason": "主語是「カレー」，講味道，所以讀からい。"})
            if "市場" in prompt: out.append({"word": "市場", "reading": "いちば", "confidence": "high", "reason": "「魚を買いに」表示去實體街市買東西。"})
            if "今日" in prompt: out.append({"word": "今日", "reading": "きょう", "confidence": "high", "reason": "日常講「今天」。"})
            if "人気" in prompt: out.append({"word": "人気", "reading": "ひとけ", "confidence": "low", "reason": "「人気がない」可指沒人或不受歡迎，句中資訊不足。"})
            return {"results": out}
        if "最自然的日文說法" in prompt:
            return {"ja": "この件、来月に回しませんか。", "note": "「回す」指把事情轉到之後處理，比「延期」輕鬆，適合同事之間。「〜ませんか」是有禮貌的提議。", "key": ["回す", "〜ませんか"]}
        if "讀懂以下日文句子" in prompt:
            return {"summary": "這些產品因為在負責多個地區的工廠加工或集貨，所以在流通上難免會混在一起。",
                    "core": "混在が避けられない", "core_zh": "混在一起是避免不了的",
                    "feel": [{"text": "混在が避けられないもの", "tag": "名詞化收句", "note": "公文常用「〜もの」把整件事收成一個名詞作結，語氣客觀、不帶情緒。"},
                             {"text": "避けられない", "tag": "可能形表達「難免」", "note": "日文用「避ける」的可能形否定來表達「難免」，比直接說「混在する」更強調這是無法控制的結果。"}],
                    "grammar": [{"pattern": "〜ため", "note": "表示原因：因為被加工或集貨", "example": "雨のため、試合は中止になった。"},
                                {"pattern": "〜上", "note": "「從……方面來看」", "example": "法律上、問題はない。"}],
                    "particles": [{"p": "を", "text": "区域を管轄する", "note": "管轄的對象：區域"},
                                  {"p": "で", "text": "工場等で", "note": "動作發生的地方，相當於中文的「在」"},
                                  {"p": "が", "text": "混在が避けられない", "note": "避免不了的是「混在」，可能形前常用「が」"}],
                    "tip": "長句先找句末的「〜もの／〜こと」，再找「ため」這類表示原因的詞，就能把句子分成「原因 → 結果」兩半。"}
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
    async with httpx.AsyncClient(timeout=90 if strong else 45) as client:
        if PROVIDER == "anthropic":
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": CLAUDE_MODEL, "max_tokens": max(max_tokens, 1500), "system": SYSTEM,
                      "messages": [{"role": "user", "content": prompt}]},
            )
        else:
            if PROVIDER == "deepseek":
                url, key, model = "https://api.deepseek.com/chat/completions", DEEPSEEK_KEY, DEEPSEEK_MODEL
                extra = {"thinking": {"type": "enabled" if strong else "disabled"}}
            else:
                url, key, model = AI_BASE_URL + "/chat/completions", AI_API_KEY, AI_MODEL
                extra = {}
            r = await client.post(
                url,
                headers={"authorization": f"Bearer {key}", "content-type": "application/json"},
                json={"model": model, "max_tokens": 6000 if strong else max_tokens,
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


# ---------- 簡體 → 繁體（香港）保險 ----------
try:
    from opencc import OpenCC
    _CC = OpenCC("s2hk")
except Exception:
    _CC = None
_KANA = re.compile(r"[ぁ-ゖァ-ヺー]")
_JA_KEYS = {"ja", "pattern", "core", "text", "p", "reading", "word", "surface", "lemma", "form", "skeleton"}


def _trad_str(s: str) -> str:
    if not _CC or not s:
        return s
    out = []
    for part in re.split(r"(「[^」]*」|『[^』]*』)", s):
        if part.startswith(("「", "『")):
            out.append(part if _KANA.search(part) else _CC.convert(part))
        else:
            out.append("".join(c if _KANA.search(c) else _CC.convert(c)
                               for c in re.split(r"([，。；、！？：,.;!?\s（）()]+)", part)))
    return "".join(out)


def _trad(o, key=""):
    if isinstance(o, str):
        return o if key in _JA_KEYS else _trad_str(o)
    if isinstance(o, list):
        return [_trad(x, key) for x in o]
    if isinstance(o, dict):
        return {k: _trad(v, k) for k, v in o.items()}
    return o


async def ask_claude(prompt: str, strong: bool = False, max_tokens: int = 1500):
    return _trad(await _ask_raw(prompt, strong, max_tokens))


async def wiki_lookup(word: str):
    """日文 Wikipedia：查條目（會跟隨重定向），回傳 (標題, 摘要)。"""
    try:
        async with httpx.AsyncClient(timeout=6, headers={"user-agent": "J-Lookup/1.0 (personal Japanese study tool)"}) as c:
            r = await c.get("https://ja.wikipedia.org/w/api.php", params={
                "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "redirects": 1,
                "titles": word, "format": "json", "formatversion": 2})
            pages = r.json().get("query", {}).get("pages", [])
            if pages and not pages[0].get("missing") and pages[0].get("extract"):
                return pages[0]["title"], pages[0]["extract"][:400]
            # 條目名稱查不到：改用全文搜尋，找出提及這個詞的條目（例：前宙 → 宙返り）
            r = await c.get("https://ja.wikipedia.org/w/api.php", params={
                "action": "query", "list": "search", "srsearch": f'"{word}"', "srlimit": 3,
                "format": "json", "formatversion": 2})
            hits = r.json().get("query", {}).get("search", [])
            if hits:
                h = hits[0]
                snip = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
                r = await c.get("https://ja.wikipedia.org/w/api.php", params={
                    "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                    "titles": h["title"], "format": "json", "formatversion": 2})
                pg = r.json().get("query", {}).get("pages", [{}])[0]
                return h["title"], ("提及此詞的段落：" + snip + "\n條目簡介：" + (pg.get("extract") or "")[:300])[:500]
    except Exception:
        pass
    return None


async def get_fix(lemma: str):
    if not (UPSTASH_URL and UPSTASH_TOKEN) or not lemma:
        return ""
    try:
        return await redis("HGET", "jlookup:fixes", lemma) or ""
    except Exception:
        return ""


def _clean(x):
    return (x or "").replace("{", "").replace("}", "")


def _ex_uses(ex, lemma, surface, reading=""):
    """例句是否真的用到這個詞（容許活用形及漢字寫法）。"""
    forms = {lemma, surface}
    try:
        forms |= set(engine.kanji_forms(lemma, reading) or [])
    except Exception:
        pass
    rows = {"う": "わいうえおっ", "く": "かきくけこい", "ぐ": "がぎぐげごい", "す": "さしすせそ", "つ": "たちつてとっ", "ぬ": "なにぬねのん",
            "ぶ": "ばびぶべぼん", "む": "まみむめもん", "る": "らりるれろっ", "い": "かくけさ"}
    for f in forms:
        if not f:
            continue
        if f in ex:
            return True
        if len(f) >= 2 and f[-1] in rows:
            st = f[:-1]
            if len(st) >= 3 or (len(st) == 2 and (f[-1] == "る" or not all("\u3040" <= c <= "\u309f" for c in st))):
                if st in ex:
                    return True
            elif any(st + c in ex for c in rows[f[-1]]):
                return True
    return False


@app.post("/api/explain")
async def explain(req: Request):
    check_token(req)
    b = await req.json()
    sentence = (b.get("sentence") or "")[:600]
    kind = b.get("kind", "")
    surface, lemma = b.get("surface") or "", b.get("lemma") or ""
    key = ("w", sentence, surface, lemma, b.get("expression"))
    if (hit := cache_get(key)) is not None:
        return hit
    is_word = kind not in ("grammar", "particle")
    tpl = {"grammar": GRAMMAR_PROMPT, "particle": PARTICLE_PROMPT}.get(kind, WORD_PROMPT)
    alone = sentence.strip("。、！？!? 　") == surface
    trans = _clean(b.get("trans"))[:600]
    source, strong = "AI", False
    sugg = []
    if trans and not alone:
        tpl += "\n參考：整句已譯為「" + trans + "」。詞義必須與這個翻譯一致；如翻譯顯示此詞是略語、俗語或專門用語，按該意思解釋，不可按字面猜測。"
    if is_word:
        jm = [_clean(g) for g in (b.get("jm") or [])][:2]
        if jm:
            source = "辭典"
            tpl += "\n辭典（JMdict）英文釋義（可能包括同音或同寫法的其他詞條，請只取與本詞相關的）：" + "／".join(jm) + "。senses 請以此為根據。"
        elif b.get("in_dict") is False:
            w = await wiki_lookup(lemma) or (await wiki_lookup(surface) if surface != lemma else None)
            sugg = [x for x in engine.related_words(lemma)]
            if w and w[0] not in (lemma, surface):
                sugg.insert(0, w[0])
            if w:
                source = "Wikipedia"
                tpl += "\n此詞不在一般辭典。日文 Wikipedia 條目「" + _clean(w[0]) + "」摘要：" + _clean(w[1]) + "\n請以此為根據解釋；如資料只是順帶提及、與本句無關，就不要採用。"
            else:
                source, strong = "AI 推斷", True
                tpl += "\n注意：此詞不在一般辭典，也找不到 Wikipedia 條目，很可能是略語、俗語、新詞或專有名詞，斷詞結果亦可能有誤。請以整個詞作為一個單位理解，不要拆字猜意思；先考慮常見略語（例如 前宙＝前方宙返り）。如果不肯定，在 context_zh 明確寫出不肯定。另外輸出欄位 suggest：一個陣列，列出用戶可能在找的正式說法或全稱（日文），最多 2 個，不肯定就給空陣列。"
        fix = _clean(await get_fix(lemma))
        if fix:
            tpl += "\n用戶曾指出此詞的解釋有誤，意見如下：「" + fix[:300] + "」。請參考。"
        if b.get("expression"):
            tpl += "\n注意：辭典顯示此詞在本句屬於固定說法「" + _clean(b["expression"]) + "」，phrase 欄請填這個說法，zh 用繁體中文書面語解釋其意思。"
        if trans and not alone:
            tpl += '\n另外輸出 "consistent": true 或 false，表示你的解釋是否與整句翻譯一致。'
    if alone:
        tpl += "\n注意：用戶只提供了這個詞，沒有上下文。context_zh 請改為寫最常用的意思，並在 ja 列出主要義項（不用加「▶」）。"
    prompt = tpl.format(sentence=sentence, surface=surface, lemma=lemma,
                        reading=b.get("reading", ""), kind=b.get("pos", kind))
    res = await ask_claude(prompt, strong=strong)
    # 思考模式有時會把輸出額度用在思考上，結果內容空白；空白就改用一般模式再試
    if strong and not (res.get("context_zh") or res.get("zh") or res.get("senses")):
        res = await ask_claude(prompt, strong=False)
    # 自動核對：與整句翻譯矛盾就用較強模式重做一次
    if is_word and res.get("consistent") is False and not strong:
        res2 = await ask_claude(prompt + "\n上一次的解釋與整句翻譯矛盾，請重新仔細判斷。", strong=True)
        if res2.get("context_zh") or res2.get("senses"):
            res = res2
    if not (res.get("context_zh") or res.get("zh") or res.get("senses")):
        raise HTTPException(502, "AI 未能產生解釋，請再試一次")
    if is_word and kind not in ("grammar", "particle"):
        ex = (res.get("example") or {}).get("ja") or ""
        if ex and not _ex_uses(ex, lemma, surface, b.get("reading", "")):
            try:
                r2 = await ask_claude(f"只輸出 JSON：{{\"ja\":\"一個自然的日文短例句，必須用到「{lemma}」（可活用或用漢字寫法），意思是：{_clean(res.get('zh') or '')[:40]}\",\"zh\":\"繁體中文書面語翻譯\"}}")
                res["example"] = r2 if _ex_uses(r2.get("ja") or "", lemma, surface, b.get("reading", "")) else {"ja": "", "zh": ""}
            except Exception:
                res["example"] = {"ja": "", "zh": ""}
    if is_word:
        _syn = []
        for x in (res.get("syn") or []):
            x = _clean(x) if isinstance(x, str) else ""
            fi = engine.freq_info(x) if x else None
            if x and x not in (lemma, surface) and x not in _syn and fi and fi["stars"] >= 3:
                _syn.append(x)
        res["syn"] = _syn[:3]
    if is_word:
        res["source"] = "AI 推斷" if source == "AI" else source
        if b.get("in_dict") is False and not b.get("jm"):
            ai_s = [x for x in (res.get("suggest") or []) if isinstance(x, str) and x and x not in (lemma, surface)]
            out = []
            for x in sugg + ai_s:
                if x not in out:
                    out.append(x)
            res["suggest"] = [{"w": x, "src": "推測" if x in ai_s and x not in sugg else "辭典／Wikipedia"} for x in out[:4]]
    cache_put(key, res)
    return res


@app.post("/api/explain_report")
async def explain_report(req: Request):
    """「解釋有誤」：記錄用戶意見，之後同一個詞的解釋會參考。"""
    check_token(req)
    b = await req.json()
    lemma, note = (b.get("lemma") or "")[:60], (b.get("note") or "")[:300]
    if not lemma or not note:
        raise HTTPException(400, "缺少內容")
    for k in list(_cache.keys()):
        if isinstance(k, tuple) and len(k) > 3 and k[0] == "w" and k[3] == lemma:
            _cache.pop(k, None)
    saved = False
    if UPSTASH_URL and UPSTASH_TOKEN:
        try:
            await redis("HSET", "jlookup:fixes", lemma, note)
            saved = True
        except Exception:
            pass
    return {"ok": True, "saved": saved}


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
    try:
        pats = []
        for u in engine.analyze(sentence)["units"]:
            if u.get("kind") == "grammar" and u.get("lemma") not in [x[0] for x in pats]:
                pats.append((u.get("lemma"), u.get("jlpt") or ""))
        ptxt = ("文型資料庫在句中找到（括號內為 JLPT 級別）：" + "、".join(f"{a}（{j}）" if j else a for a, j in pats) + "。grammar 請包括這些並照用其級別，另可補充資料庫沒有的重要文型。") if pats else ""
    except Exception:
        ptxt = ""
    res = await ask_claude(STRUCT_PROMPT.format(sentence=sentence, patterns=_clean(ptxt), rules=JA_FEEL_RULES))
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

    def newest(name, tk):
        m_ = {}
        for src in (a.get(name) or {}, b.get(name) or {}):
            for k_, v_ in src.items():
                if k_ not in m_ or (v_ or {}).get(tk, 0) > (m_[k_] or {}).get(tk, 0):
                    m_[k_] = v_
        return m_
    out["seen"] = newest("seen", "t")
    out["srs"] = newest("srs", "last")
    out["known"] = {**(a.get("known") or {}), **(b.get("known") or {})}
    out["tags"] = newest("tags", "t")          # 收藏分類：{詞: {ids, t}}
    out["folders"] = newest("folders", "t")    # 分類本身：{id: {name, t, del}}
    sa, sb = a.get("streak") or {}, b.get("streak") or {}
    out["streak"] = sa if sa.get("n", 0) >= sb.get("n", 0) else sb
    return out


# ---------- 閱讀頁（文章）----------
ART_DIR = os.path.join(os.path.dirname(__file__), "data", "articles")
_ART_CACHE = {}

def _art_raw():
    out = []
    try:
        for fn in os.listdir(ART_DIR):
            if fn.endswith(".json"):
                out.append(json.load(open(os.path.join(ART_DIR, fn), encoding="utf-8")))
    except Exception:
        pass
    return sorted(out, key=lambda a: a.get("order", 99))

def _all_wz():
    m = {}
    for a in _art_raw():
        m.update(a.get("wz") or {})
    return m

def _split_sents(text):
    return [x for x in re.findall(r"[^。！？]+[。！？]?", text) if x.strip()]

@app.get("/api/articles")
def articles_list(req: Request):
    check_token(req)
    return [{"id": a["id"], "title": a["title"], "sub": a.get("sub", ""), "cat": a.get("cat", ""), "mins": a.get("mins", 3),
             "big": a.get("big", ""), "diff": a.get("diff") or 3} for a in _art_raw()]

def _warm_articles():
    try:
        for a in _art_raw():
            _build_art(a)
    except Exception:
        pass

@app.on_event("startup")
def _art_startup():
    import threading
    threading.Thread(target=_warm_articles, daemon=True).start()

@app.get("/api/article/{aid}")
def article_get(aid: str, req: Request):
    check_token(req)
    art = next((a for a in _art_raw() if a["id"] == aid), None)
    if not art:
        raise HTTPException(404, "找不到這篇文章")
    return _build_art(art)

def _build_art(art):
    aid = art["id"]
    if aid in _ART_CACHE:
        return _ART_CACHE[aid]
    paras, words, seen = [], [], set()
    for ptxt in art["paras"]:
        sents = []
        for st in _split_sents(ptxt):
            toks = []
            units = engine.analyze(st).get("units", [])
            # 引擎會把阿拉伯數字轉成漢數字，這裏逐字對回原文，令顯示的文字與原文一致
            A = "".join(u.get("surface", "") for u in units)
            os_, oe_ = [0] * len(A), [0] * len(A)
            i = a = 0
            NUMK = "〇一二三四五六七八九十百千"
            while a < len(A):
                if i < len(st) and re.match(r"[0-9０-９]", st[i]):
                    j = i
                    while j < len(st) and re.match(r"[0-9０-９,，]", st[j]):
                        j += 1
                    a2 = a
                    while a2 < len(A) and A[a2] in NUMK:
                        a2 += 1
                    if a2 == a:
                        a2 = a + 1
                    for k in range(a, a2):
                        os_[k], oe_[k] = i, j
                    i, a = j, a2
                else:
                    os_[a], oe_[a] = i, i + 1
                    i += 1; a += 1
            pos, prev_end = 0, 0
            for u in units:
                sf = u.get("surface", "")
                if not sf:
                    continue
                s0 = max(os_[pos], prev_end); e0 = oe_[pos + len(sf) - 1]; pos += len(sf)
                if e0 <= s0:
                    continue
                prev_end = e0
                txt = st[s0:e0]
                if txt != sf:   # 數字或全形／半形不同：顯示原文，不加振り仮名
                    nd = bool(re.search(r"[0-9０-９]", txt))
                    toks.append({"s": txt, "g": None, "l": "" if nd else u.get("lemma", ""), "c": bool(u.get("clickable")) and not nd, "h": False, "q": 5})
                    continue
                segs = engine.unit_ruby(u)
                fq = (u.get("freq") or {}).get("stars")
                has_k = any(r for _, r in segs)
                hard = bool(has_k and (fq is None or fq <= 2))
                toks.append({"s": sf, "g": segs if has_k else None, "l": u.get("lemma", ""), "c": bool(u.get("clickable")), "h": hard, "q": fq or 0})
                lem = u.get("lemma", "")
                if hard and u.get("clickable") and lem and u.get("in_dict") and len(lem) >= 2 and lem not in seen and not re.match(r"^[一二三四五六七八九十百千]", lem) and not lem.endswith("たち") and u.get("kind") not in ("particle", "symbol") and "固有" not in (u.get("pos") or "") and "專" not in (u.get("pos") or ""):
                    seen.add(lem)
                    words.append({"w": lem, "r": u.get("lemma_reading", ""), "n": u.get("display_acc"), "st": st})
            sents.append({"t": st, "k": toks})
        paras.append(sents)
    # 難度（1–5）：按內容計算 —— 生僻詞比例、平均句長、漢字密度
    kt = [t for p in paras for s_ in p for t in s_["k"] if t["g"]]
    hard_r = sum(1 for t in kt if t["h"]) / max(1, len(kt))
    plain = "".join(s_["t"] for p in paras for s_ in p)
    n_s = sum(len(p) for p in paras)
    avg_len = len(plain) / max(1, n_s)
    kan_r = len(re.findall(r"[\u4e00-\u9fff]", plain)) / max(1, len(plain))
    nz = lambda v, lo, hi: min(1, max(0, (v - lo) / (hi - lo)))
    score = .5 * nz(hard_r, .10, .40) + .3 * nz(avg_len, 25, 35) + .2 * nz(kan_r, .30, .40)
    diff = art.get("diff") or (1 + round(score * 4))
    print("ART_DIFF", aid, round(hard_r, 2), round(avg_len, 1), round(kan_r, 2), diff)
    out = {"id": art["id"], "title": art["title"], "sub": art.get("sub", ""), "cat": art.get("cat", ""), "diff": diff, "mins": art.get("mins", 3),
           "big": art.get("big", ""), "paras": paras, "zh": art.get("zh") or [], "wz": _all_wz(), "words": words[:10], "src": art.get("src", ""), "src_url": art.get("src_url", "")}
    out["title_k"] = [{"s": u.get("surface", ""), "g": (engine.unit_ruby(u) if any(r for _, r in engine.unit_ruby(u)) else None)} for u in engine.analyze(art["title"]).get("units", [])]
    _ART_CACHE[aid] = out
    return out


# ---------- 頭尾遊戲（あたまおしり）----------
import random as _rnd
_AT = {"idx": None, "pats": None}

def _at_hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)

def _at_stars(z):
    if not z:
        return 0
    zz = math.log10(z * 1e9)
    return 5 if zz >= 5 else 4 if zz >= 4 else 3 if zz >= 3 else 2 if zz >= 2 else 1

_AT_BAD = ("性的", "性欲", "性交", "性器", "性癖", "性行為", "性愛", "性病", "性感", "性風俗", "性犯罪", "性暴力", "性描写", "性教育", "性転換", "精液", "精子", "射精", "勃起", "売春", "買春", "淫", "猥褻", "猥談", "痴漢", "痴女", "強姦", "強制わいせつ", "姦", "レイプ", "エロ", "セックス", "ペニス", "ヴァギナ", "バギナ", "オナニー", "マスターベーション", "ポルノ", "アダルト", "ヌード", "ストリップ", "ソープ", "ラブホ", "ホモ", "レズ", "ゲイ", "ビッチ", "ファック", "フェラ", "コンドーム", "避妊", "風俗", "童貞", "処女", "乳首", "乳房", "陰茎", "陰部", "陰毛", "陰核", "陰嚢", "膣", "肛門", "変態", "ロリコン", "ロリータ", "ペド", "娼婦", "遊女", "不倫", "愛人", "夜這", "輪姦", "屈辱", "陵辱", "獣姦", "近親", "糞", "うんこ", "ウンコ", "ちんこ", "まんこ", "おっぱい", "オッパイ", "チンポ", "チンコ", "マンコ", "せっくす", "えろ", "いんらん")
_AT_BADG = re.compile(r"\b(sex|sexual|sexually|penis|vagina|genital|erotic|prostitut|rape|obscene|vulgar|porn|semen|nipple|masturbat|fetish|lewd|copulat|intercourse|brothel|incest|pedophil)", re.I)
def _at_bad(w):
    return any(b in w for b in _AT_BAD)

def _at_build():
    if _AT["idx"] is not None:
        return
    idx = {}
    for w, lst in engine.ACC.items():
        if re.search(r"[０-９0-9A-Za-zＡ-Ｚａ-ｚ・＝]", w) or _at_bad(w):
            continue
        for r, a in lst:
            r = _at_hira(r)
            if not re.fullmatch(r"[ぁ-んー]+", r):
                continue
            idx.setdefault(r, []).append((max(engine._f(w), engine._f(r)), w, a))
    # 補充：地名（都道府縣等）及常用外來語
    try:
        for w, r in json.load(open(os.path.join(os.path.dirname(__file__), "data", "atama_places.json"), encoding="utf-8")):
            if w == r:
                w = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in w)
            idx.setdefault(r, []).append((1e-5, w, None))
    except Exception:
        pass
    # 補充：JMdict 詞條（辭書形、含平假名書寫的常用詞，如おもてなし、つまらない）
    try:
        if engine._jm_ready():
            import sqlite3
            con = sqlite3.connect(f"file:{engine._JM_PATH}?mode=ro", uri=True)
            forms = {}
            for i, f in con.execute("select id, f from f"):
                forms.setdefault(i, []).append(f)
            for i, r, g in con.execute("select id, r, g from e"):
                r = _at_hira(r)
                if not re.fullmatch(r"[ぁ-んー]{3,10}", r) or r in idx:
                    continue
                fl = forms.get(i, [])
                if any(_at_bad(x) for x in fl) or _AT_BADG.search(g or ""):
                    continue
                zs = [(engine._f(x), x) for x in fl + [r]]
                z, w = max(zs)
                if z <= 0:
                    continue
                idx[r] = [(z, w, None)]
            con.close()
    except Exception:
        pass
    for w, z in engine._FREQ.items():
        if z >= 5e-6 and re.fullmatch(r"[ァ-ヶー]{3,9}", w) and not _at_bad(w):
            r = _at_hira(w)
            if re.fullmatch(r"[ぁ-んー]+", r) and r not in idx:
                idx[r] = [(z, w, None)]
    out = {}
    for r, l in idx.items():
        l.sort(key=lambda x: -x[0])
        out[r] = {"st": _at_stars(l[0][0]), "w": l[0][1], "a": l[0][2], "alts": [x[1] for x in l[1:3]]}
    pats = {}
    for r, v in out.items():
        m = engine.morae(r)
        if 3 <= len(m) <= 10 and v["st"] >= 2:
            if m[0] in "んーっ" or m[-1] in "ーっ":
                continue
            p = pats.setdefault((m[0], m[-1]), [0, 0])
            p[0] += 1
            if v["st"] >= 3:
                p[1] += 1
    _AT["idx"], _AT["pats"] = out, pats

def _at_pool(tier):
    _at_build()
    c = []
    for (f, l), (cnt, common) in sorted(_AT["pats"].items()):
        if tier == 1 and common >= 25:
            c.append((f, l, cnt))
        elif tier == 2 and 10 <= common <= 20:
            c.append((f, l, cnt))
        elif tier == 3 and 3 <= common <= 6 and cnt >= 6:
            c.append((f, l, cnt))
    return c

def _at_pick(seed, tier):
    pool = _at_pool(tier)
    f, l, cnt = _rnd.Random(seed).choice(pool)
    return {"f": f, "l": l, "cnt": cnt, "tier": tier}

def _at_matches(f, l):
    _at_build()
    out = []
    for r, v in _AT["idx"].items():
        m = engine.morae(r)
        if len(m) >= 3 and m[0] == f and m[-1] == l:
            out.append((r, v, len(m) - 2))
    return out

@app.get("/api/atama/daily")
def atama_daily(req: Request, d: str = ""):
    check_token(req)
    d = d if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d or "") else time.strftime("%Y-%m-%d")
    return {"date": d, "puzzles": [_at_pick("atama:" + d + ":" + str(t), t) for t in (1, 2, 3)]}

@app.get("/api/atama/practice")
def atama_practice(req: Request, tier: int = 1):
    check_token(req)
    tier = tier if tier in (1, 2, 3) else 1
    return _at_pick("p:" + str(_rnd.random()), tier)

@app.get("/api/atama/check")
def atama_check(req: Request, f: str, l: str, t: str):
    check_token(req)
    t = _at_hira(t.strip())
    if not re.fullmatch(r"[ぁ-んー]+", t):
        return {"ok": False, "why": "請用假名輸入"}
    _at_build()
    full = f + t + l
    v = _AT["idx"].get(full)
    if not v and t.startswith(f) and t.endswith(l):
        full = t
        v = _AT["idx"].get(full)
    if not v or v["st"] < 1:
        return {"ok": False, "why": "字典找不到這個詞（變形、人名不計）"}
    m = engine.morae(full)
    if len(m) < 3 or m[0] != f or m[-1] != l:
        return {"ok": False, "why": "頭尾不符"}
    return {"ok": True, "r": full, "w": v["w"], "a": v["a"], "st": v["st"], "pts": len(m) - 2}

@app.get("/api/atama/reveal")
def atama_reveal(req: Request, f: str, l: str):
    check_token(req)
    ms = [(r, v, n) for r, v, n in _at_matches(f, l) if v["st"] >= 3]
    ms.sort(key=lambda x: (-x[2], -x[1]["st"], x[0]))
    top = ms[:30]
    top.sort(key=lambda x: (x[2], -x[1]["st"], x[0]))
    return {"total": len(ms), "items": [{"r": r, "w": v["w"], "a": v["a"], "st": v["st"], "pts": n} for r, v, n in top]}



ZHS_PROMPT = """學生輸入了中文詞語或意思：「{q}」（可能是粵語、繁體或簡體中文）。
請列出最貼切的日文對應詞，最多 5 個，按貼切程度和常用程度排序；必須是現代日語中自然、常用的詞（辭書形），不要硬譯、不要中文式漢字詞（除非日語真的這樣用）。
只輸出 JSON：{{"items":[{{"ja":"日文詞（優先用日本人常用寫法）","reading":"平假名讀音","zh":"簡短中文意思或用法差異（繁體中文書面語）"}}]}}"""

def _zh_known(q):
    if q in engine.ACC:
        return True
    try:
        if engine._jm_ready():
            import sqlite3
            con = sqlite3.connect(f"file:{engine._JM_PATH}?mode=ro", uri=True)
            hit = con.execute("select 1 from f where f=? limit 1", (q,)).fetchone()
            con.close()
            return bool(hit)
    except Exception:
        pass
    return False

@app.get("/api/zhsearch")
async def zhsearch(req: Request, q: str):
    check_token(req)
    q = q.strip()[:20]
    if not q or re.search(r"[ぁ-んァ-ヶー]", q) or not re.search(r"[一-鿿]", q):
        return {"normal": True}
    if _zh_known(q):
        return {"normal": True}
    key = "zhs:" + q
    if (hit := cache_get(key)) is not None:
        return hit
    if os.environ.get("MOCK_AI"):
        res = {"items": [{"ja": "美味しい", "reading": "おいしい", "zh": "好吃；美味"}]}
    else:
        res = await ask_claude(ZHS_PROMPT.format(q=q))
    items = [x for x in (res.get("items") or []) if isinstance(x, dict) and x.get("ja")][:5]
    out = {"items": items}
    if items:
        cache_put(key, out)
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

# ---------- 報錯（集中存放，只在管理頁顯示）----------
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "") or os.environ.get("ACCESS_TOKEN", "")


@app.post("/api/report")
async def report(req: Request):
    check_token(req)
    b = await req.json()
    items = (b.get("items") or [])[:50]
    if not (UPSTASH_URL and UPSTASH_TOKEN):
        raise HTTPException(503, "未設定資料庫")
    for it in items:
        it = {k: (str(v)[:400] if v is not None else "") for k, v in it.items()}
        it["id"] = f'{it.get("t","")}-{it.get("lemma","")}'
        await redis("RPUSH", "jlookup:reports", json.dumps(it, ensure_ascii=False))
    return {"ok": True, "n": len(items)}


def check_admin(req: Request):
    k = req.headers.get("x-admin-token") or req.query_params.get("a") or ""
    if not ADMIN_TOKEN or k != ADMIN_TOKEN:
        raise HTTPException(401, "需要管理員通行碼")


@app.get("/api/admin/reports")
async def admin_reports(req: Request):
    check_admin(req)
    rows = await redis("LRANGE", "jlookup:reports", 0, -1) or []
    out = []
    for i, r in enumerate(rows):
        try:
            d = json.loads(r); d["_raw"] = r; out.append(d)
        except Exception:
            pass
    return {"items": out[::-1]}


@app.post("/api/admin/reports/resolve")
async def admin_resolve(req: Request):
    """把已處理的報錯移到 jlookup:reports_done。"""
    check_admin(req)
    b = await req.json()
    raw = b.get("raw")
    if raw:
        await redis("LREM", "jlookup:reports", 1, raw)
        await redis("RPUSH", "jlookup:reports_done", raw)
    return {"ok": True}


# ---------- 一字多讀：AI 按句意判斷 ----------
AMBIG = json.load(open(os.path.join(os.path.dirname(__file__), "data", "ambig.json"), encoding="utf-8"))

DISAMBIG_PROMPT = """你是日語讀音專家。請根據整句意思，判斷句中指定詞語的正確讀音。

句子：{sentence}
{context}
需要判斷的詞：
{items}

規則：
1. 每個詞只能從「候選讀音」中選一個，不可自創讀音。
2. 先理解整句意思，再參考「判斷準則」。
3. confidence：句意清楚、只有一個讀法說得通 → "high"；兩個讀法都講得通或資訊不足 → "low"。不確定時一律填 "low"。
4. reason 用繁體中文，一句話，說明根據句中哪些字詞判斷。

只輸出 JSON：{{"results":[{{"word":"詞","reading":"讀音","confidence":"high或low","reason":"理由"}}]}}"""


def _ambig_items(words):
    lines = []
    for w in words:
        a = AMBIG.get(w)
        if not a:
            continue
        c = "；".join(f"{r}（{m}）" for r, m in a["cands"].items())
        lines.append(f"- {w}\n  候選讀音：{c}\n  判斷準則：{a['hint']}")
    return "\n".join(lines)


async def disambig_core(sentence: str, words: list, context: str = ""):
    words = [w for w in dict.fromkeys(words) if w in AMBIG]
    if not words:
        return []
    key = "dis:" + sentence + "|" + ",".join(words)
    hit = cache_get(key)
    if hit is not None:
        return hit
    prompt = DISAMBIG_PROMPT.format(sentence=sentence, items=_ambig_items(words),
                                    context=f"上文：{context}\n" if context else "")
    res = await ask_claude(prompt)
    out = []
    for r in (res.get("results") or []):
        w = r.get("word"); rd = (r.get("reading") or "").strip()
        if w in AMBIG and rd in AMBIG[w]["cands"]:
            conf = "high" if r.get("confidence") == "high" else "low"
            out.append({"word": w, "reading": rd, "confidence": conf, "reason": r.get("reason", ""),
                        "cands": AMBIG[w]["cands"]})
    cache_put(key, out)
    return out


@app.post("/api/disambig")
async def disambig(req: Request):
    check_token(req)
    body = await req.json()
    return {"results": await disambig_core(body.get("sentence", ""), body.get("words", []), body.get("context", ""))}


@app.get("/api/admin/ambig_eval")
async def ambig_eval(req: Request, n: int = 0):
    """用 JSUT／田中語料實測 AI 判斷讀音的準確度（只限管理員）。"""
    import asyncio
    check_admin(req)
    t = json.load(open(os.path.join(os.path.dirname(__file__), "data", "ambig_test.json"), encoding="utf-8"))["test"]
    if n:
        t = t[:n]
    sem = asyncio.Semaphore(12)

    async def one(x):
        async with sem:
            try:
                r = await disambig_core(x["s"], [x["w"]])
                r = r[0] if r else {"reading": "", "confidence": "low", "reason": "無回應"}
            except Exception as e:
                r = {"reading": "", "confidence": "low", "reason": f"錯誤：{e}"}
            return {**x, "ai": r["reading"], "conf": r["confidence"], "reason": r["reason"]}

    res = await asyncio.gather(*[one(x) for x in t])
    def acc(rs):
        return {"n": len(rs), "correct": sum(r["ai"] == r["gold"] for r in rs),
                "pct": round(100 * sum(r["ai"] == r["gold"] for r in rs) / len(rs), 1) if rs else None}
    hi = [r for r in res if r["conf"] == "high"]
    per = {}
    for r in res:
        per.setdefault(r["word"] if "word" in r else r["w"], []).append(r)
    return {
        "overall": acc(res),
        "high_confidence": acc(hi),
        "flagged_low": len(res) - len(hi),
        "per_word": {w: {"all": acc(v), "high": acc([r for r in v if r["conf"] == "high"])} for w, v in per.items()},
        "wrong": [r for r in res if r["ai"] != r["gold"]],
    }


# ---------- 朗讀＋逐字時間（卡拉 OK 高亮用） ----------
_timed = OrderedDict()


def _azure_timed(text: str, rate: str):
    import azure.cognitiveservices.speech as speechsdk
    from xml.sax.saxutils import escape
    cfg = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    cfg.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Audio24Khz48KBitRateMonoMp3)
    syn = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
    marks = []

    def wb(evt):
        if str(evt.boundary_type).endswith("Word"):
            marks.append({"text": evt.text, "t": evt.audio_offset / 10000.0,
                          "d": evt.duration.total_seconds() * 1000.0})
    syn.synthesis_word_boundary.connect(wb)
    ssml = (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="ja-JP"><voice name="{AZURE_VOICE}">'
            f'<prosody rate="{escape(rate)}">{escape(text)}</prosody></voice></speak>')
    res = syn.speak_ssml_async(ssml).get()
    if res.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        raise RuntimeError("synthesis failed")
    # 把每個詞對回原文位置
    pos = 0
    for mk in marks:
        i = text.find(mk["text"], pos)
        if i >= 0:
            mk["s"], mk["e"] = i, i + len(mk["text"])
            pos = mk["e"]
    return res.audio_data, [m for m in marks if "s" in m]


@app.get("/api/tts_timed")
async def tts_timed(text: str, k: str = "", rate: str = "-10%"):
    import asyncio, base64
    if ACCESS_TOKEN and k != ACCESS_TOKEN:
        raise HTTPException(401, "通行碼不正確")
    text = text.strip()[:400]
    if not text:
        raise HTTPException(400, "沒有文字")
    key = (text, rate)
    if key not in _timed:
        if os.environ.get("MOCK_AI"):
            n = len(text); marks = [{"text": text[i], "t": i * 180.0, "d": 170.0, "s": i, "e": i + 1} for i in range(n)]
            _timed[key] = (b"", marks)
        else:
            if not (AZURE_KEY and AZURE_REGION):
                raise HTTPException(400, "伺服器尚未設定 Azure 語音")
            try:
                data, marks = await asyncio.to_thread(_azure_timed, text, rate)
            except Exception as e:
                raise HTTPException(502, f"Azure 語音錯誤：{e}")
            _timed[key] = (data, marks)
        if len(_timed) > 100:
            _timed.popitem(last=False)
    data, marks = _timed[key]
    return {"audio": base64.b64encode(data).decode(), "marks": marks}


# ---------- 溫習：延伸題＋新發現 ----------
REVIEW_PROMPT = """所有中文（題目、選項、解釋、例句翻譯、推薦原因）必須使用繁體中文書面語，不可使用粵語口語字（如 係、嘅、唔、咗、點、睇）。
學習者是以粵語為母語的日語學習者（推算詞彙程度：{level}）。以下是他最近查過的日文詞：
{words}

請出兩類溫習內容，只輸出 JSON。
A. extend（{n_ext} 題）：由上面的詞延伸，優先次序：①同一意思在不同場合的說法（商務／敬語／口語） ②近義詞的語感分別 ③常用搭配 ④成對或相反的詞。不要只出「同一個漢字」的詞。
  重要：正確答案不可以是上面列表中的詞本身（否則學習者憑記憶就能答對），要考的是延伸出來的新說法或分別；每題延伸自不同的詞，題目之間不可重複。每題是四選一的選擇題：
  {{"base":"延伸自哪個詞","kind":"場合說法／近義分別／常用搭配／相對詞","question":"繁體中文題目（具體情境）","sentence":"相關日文句子，可留空","options":["日文選項1","日文選項2","日文選項3","日文選項4"],"answer":正確選項的索引數字(0-3),"explain":"繁體中文解釋，一至兩句"}}
B. discover（{n_dis} 個）：書店效應——在書店隨手翻到、帶來啟發的新詞。
  重要：只可以從下面「候選詞」中挑選（全部是真實語料中常見、而且約在他程度邊緣的詞），不可自創候選以外的詞。挑「有趣、有用、會令人想收藏」的，最好與他查過的詞在主題、場合或語感上有聯繫；各詞之間要有變化。
  src 欄用以下其中一個標籤描述這個詞最常見的場合：新聞常用、商務、書面語、日常生活、文學、慣用句、四字熟語、擬聲擬態、網絡流行。level 欄照實標示（N1-N5，超出的寫「N1+」）。
  候選詞（詞｜讀音｜英文釋義）：
{cands}
  {{"word":"候選中的詞","src":"場合標籤","reading":"平假名讀音","level":"N1-N5","meaning":"繁體中文意思（十二字以內）","distractors":["三個容易混淆、但意思錯誤的繁體中文意思（同樣長度）"],"example":"自然的日文例句","example_zh":"例句中譯","why":"繁體中文，一句：為甚麼推薦這個詞（與他查過的哪些詞相關）"}}
C. own（只處理列表中前 {n_own} 個詞，每個一項）：為溫習準備三種題目的材料。
  {{"lemma":"列表中的詞","gloss":"這個詞的核心意思，繁體中文，十二字以內，不要整句解釋","distractors":["三個意思相近、容易混淆但錯誤的繁體中文意思，長度與 gloss 相若"],
    "ex":"一句全新、自然、有足夠上下文的日文例句（不要用他原本查詢的句子），句中要用到這個詞","ex_word":"這個詞在 ex 句中實際出現的寫法（可能是活用形）","ex_zh":"ex 的繁體中文翻譯",
    "near":["三個與這個詞意思或用法相近、但放在 ex 句中並不恰當的日文詞（辭書形）"],
    "ex_reading":"ex_word 的平假名讀音（照句中活用形）","sound":["三個發音與 ex_word 相近、容易聽錯的日文詞，寫成與 ex_word 相同的活用形，例如 通って → 買って、使って、通じて"]}}
D. compare（{n_cmp} 題）：近義詞比較題，目的是同時教一個新詞。從列表中揀一個詞作 a，再配一個他未必認識、意思相近但語感或用法不同的日文詞作 b（不可是列表中的詞）。寫一句只適合其中一個詞的日文句子，用「＿＿＿」代表空格。每題的 a 必須不同。
  {{"base":"列表中的詞","a":"同 base","b":"新的近義詞（辭書形）","b_reading":"b 的平假名讀音","b_zh":"b 的意思，繁體中文，十字以內","sentence":"含＿＿＿的日文句子","zh":"句子的繁體中文翻譯","answer":0 代表 a、1 代表 b,"explain":"繁體中文，一至兩句，說明兩詞的分別"}}
輸出格式：{{"extend":[...],"discover":[...],"own":[...],"compare":[...]}}"""

COMPARE_PROMPT2 = """所有中文必須使用繁體中文書面語，不可使用粵語口語字（如 係、嘅、唔、咗、點、睇）。
學習者是以粵語為母語、程度約 N1 的日語學習者。請比較以下兩個日文詞的分別：「{a}」和「{b}」。
如果兩者其實意思無關，same 寫「兩者意思不同」，其餘照樣填寫。
只輸出 JSON：
{{"same":"一句：兩者共通的意思",
 "words":[{{"word":"{a}","reading":"平假名","core":"核心語感，二十字以內","register":"書面／口語／通用／敬語","collo":["兩個常用搭配（日文）"]}},{{"word":"{b}", ...同上}}],
 "rule":"一句：甚麼時候用哪一個",
 "pairs":[{{"a":"用 {a} 的自然例句","b":"用 {b} 的自然例句","a_zh":"翻譯","b_zh":"翻譯"}}],
 "quiz":{{"sentence":"只適合其中一個詞的日文句子，空格用＿＿＿","answer":0 代表 {a}、1 代表 {b},"zh":"翻譯","explain":"一句解釋"}}}}"""


@app.post("/api/compare")
async def compare_words(req: Request):
    check_token(req)
    b = await req.json()
    a, c = (b.get("a") or "").strip()[:20], (b.get("b") or "").strip()[:20]
    if not a or not c:
        raise HTTPException(400, "需要兩個詞")
    key = ("cmpw", a, c)
    if (hit := cache_get(key)) is not None:
        return hit
    res = await ask_claude(COMPARE_PROMPT2.format(a=a, b=c), strong=True)
    for p in res.get("pairs") or []:
        for k in ("a", "b"):
            if p.get(k):
                p[k + "_ruby"] = engine.ruby(p[k])
    q = res.get("quiz") or {}
    if q.get("sentence"):
        q["ruby"] = engine.ruby(q["sentence"])
    cache_put(key, res)
    return res


# ---------- 書店效應新字池（JMdict × wordfreq 真實詞頻）----------
_POOL = None
def disc_pool():
    global _POOL
    if _POOL is None:
        try:
            _POOL = json.load(open(os.path.join(os.path.dirname(__file__), "data", "disc_pool.json"), encoding="utf-8"))
        except Exception:
            _POOL = []
    return _POOL

def zipf_of(w):
    fi = engine.freq_info(w)
    return fi["zipf"] if fi else None

LEVEL_LABEL = [(4.8, "約 N5"), (4.4, "約 N4"), (4.0, "約 N3"), (3.6, "約 N2"), (3.2, "約 N1"), (0, "N1 以上")]
def level_label(f):
    for t, lab in LEVEL_LABEL:
        if f >= t:
            return lab
    return "N1 以上"

def pick_candidates(frontier, exclude, recent, n=30):
    """在程度邊緣（比 frontier 稍深）揀候選：一半與最近查過的字共用漢字，一半隨機。"""
    import random
    lo, hi = frontier - 0.55, frontier + 0.1
    band = [x for x in disc_pool() if lo <= x[2] <= hi and x[0] not in exclude]
    if len(band) < n:
        band = [x for x in disc_pool() if frontier - 1.0 <= x[2] <= frontier + 0.3 and x[0] not in exclude]
    kan = set(ch for w in recent for ch in w if "\u4e00" <= ch <= "\u9fff")
    rel = [x for x in band if kan & set(x[0])]
    random.shuffle(rel); random.shuffle(band)
    out, seen = [], set()
    for x in rel[: n // 2] + band:
        if x[0] not in seen:
            out.append(x); seen.add(x[0])
        if len(out) >= n:
            break
    return out

@app.post("/api/review/extra")
async def review_extra(req: Request):
    check_token(req)
    b = await req.json()
    words = [w for w in (b.get("words") or []) if w.get("lemma")][:20]
    n_ext, n_dis, n_own, n_cmp = int(b.get("n_ext", 3)), int(b.get("n_dis", 3)), int(b.get("n_own", 0)), int(b.get("n_cmp", 0))
    if not words:
        return {"extend": [], "discover": []}
    wl = "\n".join(f"- {w['lemma']}（{w.get('reading','')}）{w.get('meaning','')[:30]}" for w in words)
    try:
        frontier = float(b.get("frontier", 3.8))
    except Exception:
        frontier = 3.8
    exclude = set((b.get("exclude") or [])[:3000]) | {w["lemma"] for w in words}
    cands = pick_candidates(frontier, exclude, [w["lemma"] for w in words]) if n_dis else []
    cl = "\n".join(f"  {x[0]}｜{x[1]}｜{x[4]}" for x in cands) or "  （無）"
    key = "rev3:" + time.strftime("%Y%m%d") + f":{n_ext}:{n_dis}:{n_own}:{n_cmp}:{round(frontier, 1)}:" + ",".join(w["lemma"] for w in words) + ":" + hashlib.md5("|".join(sorted(b.get("exclude") or [])).encode()).hexdigest()[:10]
    hit = cache_get(key)
    if hit is not None:
        return hit
    res = await ask_claude(REVIEW_PROMPT.format(level=level_label(frontier), words=wl, n_ext=n_ext, n_dis=n_dis, n_own=n_own, n_cmp=n_cmp, cands=cl), max_tokens=5000)
    if not isinstance(res, dict) or not any(res.get(k) for k in ("extend", "discover", "own", "compare")):
        raise HTTPException(502, "AI 輸出不完整（可能被截斷），請稍後再試")
    cmap = {x[0]: x for x in cands}
    ext = [x for x in (res.get("extend") or []) if isinstance(x.get("options"), list) and len(x["options"]) >= 2
           and isinstance(x.get("answer"), int) and 0 <= x["answer"] < len(x["options"])][:n_ext]
    dis = []
    for x in (res.get("discover") or [])[:n_dis]:
        w, r = x.get("word", ""), x.get("reading", "")
        if not w or (cmap and w not in cmap and not os.environ.get("MOCK_AI")):
            continue   # AI 不可自創候選以外的詞
        if w in cmap:
            r = r or cmap[w][1]; x["zipf"] = cmap[w][2]
        else:
            x["zipf"] = zipf_of(w)
        d = engine.dict_accent(w, r) or []
        d = [e for e in d if not r or e.get("reading") == r] or d
        x["acc"] = d[0]["accents"][0]["n"] if d and d[0].get("accents") else None
        x["reading"] = r or (d[0]["reading"] if d else "")
        dis.append(x)
    for x in ext:
        if x.get("sentence"):
            x["sentence_ruby"] = engine.ruby(x["sentence"])
    for x in dis:
        if x.get("example"):
            x["example_ruby"] = engine.ruby(x["example"])
    own = [x for x in (res.get("own") or []) if x.get("lemma") and x.get("gloss") and isinstance(x.get("distractors"), list)][:n_own]
    for x in own:
        if x.get("ex"):
            x["ex_ruby"] = engine.ruby(x["ex"])
    rb = {w["lemma"]: engine.ruby(w["sentence"]) for w in words[:n_own] if w.get("sentence") and len(w["sentence"]) <= 80 and w["sentence"] != w["lemma"]}
    zp = {w["lemma"]: zipf_of(w["lemma"]) for w in words}
    lem = {w["lemma"] for w in words}
    cmp_ = [x for x in (res.get("compare") or []) if x.get("a") and x.get("b") and x["b"] not in lem and "＿" in (x.get("sentence") or "") and x.get("answer") in (0, 1)][:n_cmp]
    out = {"compare": cmp_, "extend": ext, "discover": dis, "own": own, "ruby": rb, "zipf": zp, "level": level_label(frontier)}
    cache_put(key, out)
    return out

SAVED_SEARCH_PROMPT = """用戶在自己的日語收藏中搜尋：「{q}」。搜尋字詞可能是中文（書面語或粵語口語）、日文或英文，用詞未必與收藏的中文解釋相同。
請按「意思」判斷哪些收藏與搜尋相符或非常接近（同義、近義、同一概念均算），最多 8 個，最相關的排最前；沒有就回傳空陣列。
收藏（編號｜日文｜中文解釋）：
{items}
只輸出 JSON：{{"hits": [編號, ...]}}"""

@app.post("/api/saved_search")
async def saved_search(req: Request):
    check_token(req)
    b = await req.json()
    q = (b.get("q") or "").strip()[:60]
    items = [x for x in (b.get("items") or []) if isinstance(x.get("i"), int)][:400]
    if not q or not items:
        return {"hits": []}
    if os.environ.get("MOCK_AI"):
        return {"hits": [items[0]["i"]]}
    lst = "\n".join(f"{x['i']}｜{x.get('ja','')[:30]}｜{x.get('zh','')[:40]}" for x in items)
    res = await ask_claude(SAVED_SEARCH_PROMPT.format(q=q, items=lst))
    ok = {x["i"] for x in items}
    return {"hits": [h for h in (res.get("hits") or []) if isinstance(h, int) and h in ok][:8]}
