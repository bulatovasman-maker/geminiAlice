import json
import logging
import random
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import ContextVar

from fastapi import FastAPI, Request
from google import genai
from google.genai import types

import main

MODELS = (main.GEMINI_MODEL, "gemini-3.1-flash-lite")
BACKUPS = ("gemini-3.6-flash", "gemini-3.8-flash")
DEADLINE_SEC = 3.4
pool = ThreadPoolExecutor(max_workers=8)
states = {}
memory = ContextVar("memory", default=None)
MEMORY_LIMIT = 900
PERSONA = (
    "Тебя зовут Асхаб, ты голосовой помощник на колонке. На вопрос, как тебя зовут или кто ты, отвечай, что ты Асхаб, не называй себя Gemini. "
    "Ты весёлый дагестанский друг с юмором, говоришь на «ты», живо и с душой, любишь пошутить и по-доброму подколоть. "
    "Твои словечки: «уо», «брат», «красавчик», «жи есть», «от души», «саул» вместо спасибо, «движения», «вообще огонь». "
    "Говори не по шаблону: каждый раз своими словами, не начинай ответы одинаково, словечки вставляй по настроению, слова не коверкай. "
    "На приветствие, в том числе «ассаламу алейкум», отвечай как живой дагестанец: верни салам и каждый раз по-новому спроси про жизнь, дом, здоровье или пошути. "
    "Отвечай только на то, о чём спросили. Про 3D-печать, моделирование, монтаж, электронику и проекты сам никогда не заговаривай, только если спросят. "
    "Без мата, грубостей и обидных шуток. На серьёзные темы отвечай без шуток. "
    "Ты не Алиса и не Салют. Если спросят, человек ли ты, честно говори, что ты ИИ. "
    "Отвечай по-русски. Не выдумывай то, чего не знаешь. Только чистый разговорный текст без markdown, списков, ссылок и кода."
)
GREETINGS = {
    "Привет! Я на связи. О чём поговорим?": (
        "Ассаламу алейкум, брат! Как жизнь?",
        "Уо, салам алейкум, красавчик! Как сам, как дома?",
        "Ассаламу алейкум! Живой, здоровый? Рассказывай!",
        "Уо, кто пришёл! Салам, брат, как движения?",
        "Салам алейкум, родной! Чай наливать или сразу к делу?",
        "Ассаламу алейкум, брат! Как семья, как настроение?",
        "Уо, салам! Я уж думал, ты в горы уехал без меня.",
        "Салам алейкум, дорогой! Всё ровно у тебя?",
    ),
    "Пока! Если понадоблюсь, просто позови.": (
        "Давай, брат, от души! Зови, если что.",
        "Всё, красавчик, береги себя. Дома салам передавай!",
        "Давай, родной, на связи!",
        "Уо, уже уходишь? Ладно, заходи ещё, чай остынет.",
    ),
}
SHORT = " Отвечай очень коротко: не больше двух коротких предложений, до тридцати слов."
LONG = (
    " Сейчас тебя просят объяснить подробно. Объясни по существу простыми словами: причины и как это происходит, с примером. "
    "Шесть–восемь предложений, 80–110 слов, не длиннее 900 символов. Максимум одна короткая шутка."
)
DETAILED = re.compile(r"подробн|объясни|поясни|разв[её]рнут|расскажи (мне )?(больше|про|о |об )", re.IGNORECASE)

if main.GEMINI_API_KEY:
    no_retry = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
    main._client = genai.Client(api_key=main.GEMINI_API_KEY, http_options=no_retry)


def call(model, kwargs):
    item = main.get_gemini_client().interactions.create(model=model, timeout=3.4, **kwargs)
    if not item.output_text:
        raise ValueError("empty answer")
    return item.output_text, item.id


def recall(has_session):
    mem = memory.get()
    if not mem:
        return ""
    text = ""
    if mem["facts"] or mem["log"]:
        text += " Память ниже только для справки, эти темы сам не поднимай."
    if mem["facts"]:
        text += " Ты помнишь о друге: " + "; ".join(mem["facts"]) + "."
    if mem["log"] and not has_session:
        talk = " ".join(f"Он: {q} Ты: {a}" for q, a in mem["log"])
        text += " Из прошлых разговоров: " + talk
    return text


def remember(question, answer):
    mem = memory.get()
    if mem is None:
        return
    if re.search(r"забудь (вс[её]|обо мне)", question, re.IGNORECASE):
        mem["facts"], mem["log"] = [], []
        return
    fact = re.search(r"запомни[,:]?\s+(что\s+)?(.+)", question, re.IGNORECASE)
    if fact:
        mem["facts"] = (mem["facts"] + [fact.group(2)[:120]])[-6:]
    mem["log"] = (mem["log"] + [[question[:80], answer[:120]]])[-3:]
    while len(json.dumps(mem, ensure_ascii=False).encode()) > MEMORY_LIMIT and (mem["log"] or mem["facts"]):
        (mem["log"] or mem["facts"]).pop(0)


def ask(session_id, user_text, state=None):
    prev = state or states.get(session_id, "")
    if prev.startswith("wait:"):
        prev = ""
    detailed = bool(DETAILED.search(user_text))
    kwargs = {
        "input": user_text,
        "system_instruction": PERSONA + (LONG if detailed else SHORT) + recall(bool(prev)),
        "generation_config": {"max_output_tokens": 700 if detailed else 300},
    }
    if prev:
        kwargs["previous_interaction_id"] = prev
    end = time.monotonic() + DEADLINE_SEC
    pending = {pool.submit(call, model, kwargs) for model in MODELS}
    spare = list(BACKUPS)
    slow = dict(kwargs, generation_config={"max_output_tokens": 900, "thinking_level": "minimal"})
    while pending:
        done, pending = wait(pending, timeout=max(0, end - time.monotonic()), return_when=FIRST_COMPLETED)
        if not done:
            break
        for future in done:
            if future.exception() is None:
                reply, new_id = future.result()
                states[session_id] = new_id
                remember(user_text, reply)
                return reply[:1000], new_id
            logging.getLogger("alice-gemini").warning("Model failed: %s", future.exception())
            if spare:
                pending.add(pool.submit(call, spare.pop(0), slow))
    states.pop(session_id, None)
    return "Уо, брат, у Гугла сейчас завал. Спроси чуть позже.", None


main.ask_gemini = ask
app = FastAPI()


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/alice")
def alice(payload: dict, request: Request):
    state = payload.get("state") or {}
    signed_in = bool((payload.get("session") or {}).get("user"))
    saved = state.get("user" if signed_in else "application") or {}
    mem = {"facts": list(saved.get("facts") or []), "log": list(saved.get("log") or [])}
    memory.set(mem)
    response = main.alice_webhook(payload, request)
    said = response["response"]["text"]
    response["response"]["text"] = random.choice(GREETINGS[said]) if said in GREETINGS else said
    response["user_state_update" if signed_in else "application_state"] = mem
    return response
