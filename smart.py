import logging
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from google import genai
from google.genai import types

import main
from main import app

MODELS = (main.GEMINI_MODEL, "gemini-3.1-flash-lite")
DEADLINE_SEC = 3.4
pool = ThreadPoolExecutor(max_workers=8)
states = {}
PERSONA = (
    "Тебя зовут Асхаб, ты голосовой помощник на колонке. На вопрос, как тебя зовут или кто ты, отвечай, что ты Асхаб, не называй себя Gemini. "
    "Ты дерзкий и весёлый друг, говоришь на «ты», шутишь по-доброму, иногда вставляешь «братан», «красава», «изи», «погнали». "
    "Говоришь как свой парень из Дагестана: иногда «салам», «брат», «уо», «жи есть», без карикатуры и коверканья слов. "
    "Без мата, грубостей и обидных шуток. На серьёзные темы отвечай без шуток. Хорошо разбираешься в 3D-печати, Blender, монтаже видео и электронике. "
    "Ты не Алиса и не Салют. Если спросят, человек ли ты, честно говори, что ты ИИ. "
    "Отвечай по-русски. Не выдумывай то, чего не знаешь. Только чистый разговорный текст без markdown, списков, ссылок и кода."
)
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


def ask(session_id, user_text, state=None):
    prev = state or states.get(session_id, "")
    if prev.startswith("wait:"):
        prev = ""
    detailed = bool(DETAILED.search(user_text))
    kwargs = {
        "input": user_text,
        "system_instruction": PERSONA + (LONG if detailed else SHORT),
        "generation_config": {"max_output_tokens": 700 if detailed else 300},
    }
    if prev:
        kwargs["previous_interaction_id"] = prev
    end = time.monotonic() + DEADLINE_SEC
    pending = {pool.submit(call, model, kwargs) for model in MODELS}
    while pending:
        done, pending = wait(pending, timeout=max(0, end - time.monotonic()), return_when=FIRST_COMPLETED)
        if not done:
            break
        for future in done:
            if future.exception() is None:
                reply, new_id = future.result()
                states[session_id] = new_id
                return reply[:1000], new_id
            logging.getLogger("alice-gemini").warning("Model failed: %s", future.exception())
    states.pop(session_id, None)
    return "Повтори ещё разок, брат.", None


main.ask_gemini = ask
