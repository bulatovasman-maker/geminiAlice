import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from google import genai
from google.genai import types

import main
from main import app

MODELS = (main.GEMINI_MODEL, "gemini-3.1-flash-lite")
DEADLINE_SEC = 3.2
pool = ThreadPoolExecutor(max_workers=8)
states = {}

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
    kwargs = {"input": user_text, "system_instruction": main.SYSTEM_INSTRUCTION, "generation_config": {"max_output_tokens": 300}}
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
                return reply, new_id
            logging.getLogger("alice-gemini").warning("Model failed: %s", future.exception())
    states.pop(session_id, None)
    return "Ой, связь тупит. Повтори-ка, братан.", None


main.ask_gemini = ask
