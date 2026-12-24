from google import genai
from google.genai import types

import main
from main import app

fast_ask = main.ask_gemini
states = {}

if main.GEMINI_API_KEY:
    no_retry = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
    main._client = genai.Client(api_key=main.GEMINI_API_KEY, http_options=no_retry)


def ask(session_id, user_text, state=None):
    state = state or states.get(session_id, "")
    if state.startswith("wait:"):
        state = ""
    reply, new_id = fast_ask(session_id, user_text, state or None)
    states[session_id] = new_id or ""
    return reply, new_id


main.ask_gemini = ask
