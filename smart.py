import logging
import time

from google import genai
from google.genai import types

import main
from main import SYSTEM_INSTRUCTION, app, get_gemini_client

SMART_MODEL = "gemini-3.6-flash"
BUDGET_SEC = 2.4
WAIT_WORDS = {"ну что", "ну", "что там", "готово", "ну как", "ответ", "давай ответ"}
BUSY = ("in_progress", "queued")

fast_ask = main.ask_gemini
states = {}

if main.GEMINI_API_KEY:
    no_retry = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
    main._client = genai.Client(api_key=main.GEMINI_API_KEY, http_options=no_retry)


def ask(session_id, user_text, state=None):
    started = time.monotonic()
    state = state or states.get(session_id, "")
    done, pending = state, ""
    if state.startswith("wait:"):
        pending, done = state[5:].split("|", 1)
    asking = user_text.lower().strip(".,!? ") in WAIT_WORDS
    if not (asking and pending) and not user_text.lower().startswith("подумай"):
        reply, new_id = fast_ask(session_id, user_text, done or None)
        states[session_id] = new_id or ""
        return reply, new_id
    try:
        client = get_gemini_client()
        if asking and pending:
            item = client.interactions.get(id=pending, timeout=2)
        else:
            extra = {"previous_interaction_id": done} if done else {}
            item = client.interactions.create(model=SMART_MODEL, input=user_text, system_instruction=SYSTEM_INSTRUCTION, generation_config={"thinking_level": "medium", "max_output_tokens": 4000}, background=True, store=True, timeout=2.5, **extra)
    except Exception as exc:
        logging.getLogger("alice-gemini").exception("Smart model failed: %s", exc)
        if asking and pending:
            return "Ответ пока не получил. Спроси ещё раз: ну что?", state
        return fast_ask(session_id, user_text, done or None)
    while item.status in BUSY and time.monotonic() - started < BUDGET_SEC:
        time.sleep(0.4)
        try:
            item = client.interactions.get(id=item.id, timeout=1)
        except Exception:
            break
    if item.status in BUSY:
        states[session_id] = f"wait:{item.id}|{done}"
        return "Думаю. Через несколько секунд спроси: ну что?", states[session_id]
    if item.status == "completed" and item.output_text:
        states[session_id] = item.id
        return item.output_text, item.id
    states.pop(session_id, None)
    return fast_ask(session_id, user_text, done or None)


main.ask_gemini = ask
