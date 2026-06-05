import os
from dotenv import load_dotenv

load_dotenv()

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    print("Gemini init error:", e)
    genai = None
    GEMINI_AVAILABLE = False

SYSTEM_INSTRUCTIONS = """
You are a helpful chatbot in a cyberbullying detection app.

Rules:
- Be calm, polite, and supportive.
- Keep replies short (2–5 lines).
- If user message is abusive, do NOT encourage it.
- If threats/harassment appear, suggest reporting and staying safe.
- If user asks about the app, explain Detect / Report / Legal features briefly.
"""

def generate_reply(user_text: str, history: list, model: str = "gemini-1.5-flash"):
    text = (user_text or "").strip()
    if not text:
        return "Say something and I’ll help 🙂", history

    if not GEMINI_AVAILABLE:
        reply = "Chatbot is temporarily unavailable, but detection features still work."
        new_history = history + [
            {"role": "user", "parts": [{"text": text}]},
            {"role": "model", "parts": [{"text": reply}]},
        ]
        return reply, new_history[-20:]

    contents = []
    contents.append({
        "role": "user",
        "parts": [{"text": f"(System)\n{SYSTEM_INSTRUCTIONS}"}]
    })
    contents.extend(history[-10:])
    contents.append({
        "role": "user",
        "parts": [{"text": text}]
    })

    try:
        gemini_model = genai.GenerativeModel(model)
        resp = gemini_model.generate_content(contents)
        reply = (getattr(resp, "text", "") or "").strip()
        if not reply:
            reply = "I didn’t catch that—can you rephrase in one line?"
    except Exception as e:
        print("Gemini Error:", e)
        reply = "Sorry, chatbot is temporarily unavailable. Please try again."

    new_history = history + [
        {"role": "user", "parts": [{"text": text}]},
        {"role": "model", "parts": [{"text": reply}]},
    ]

    return reply, new_history[-20:]