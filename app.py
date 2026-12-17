
from flask import Flask, render_template, request, jsonify
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

# Connect to Groq API
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-20b"
MAX_TOKENS = 700
MAX_HISTORY_MESSAGES = 12

DEFAULT_INSTRUCTIONS = (
    "You are a helpful AI assistant. "
    "Give simple, clear and accurate answers."
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}

        user_message = str(data.get("message", "")).strip()
        history = data.get("history", [])
        instructions = str(
            data.get("instructions", DEFAULT_INSTRUCTIONS)
        ).strip()

        if not user_message:
            return jsonify({
                "reply": "Please enter a message."
            }), 400

        if len(user_message) > 4000:
            return jsonify({
                "reply": "Message is too long. Please keep it under 4000 characters."
            }), 400

        if not os.getenv("GROQ_API_KEY"):
            return jsonify({
                "reply": "API key is missing. Please configure GROQ_API_KEY."
            }), 500

        # Limit custom instructions
        instructions = instructions[:1000] or DEFAULT_INSTRUCTIONS

        # Validate and limit conversation history
        safe_history = []

        if isinstance(history, list):
            for item in history[-MAX_HISTORY_MESSAGES:]:
                if not isinstance(item, dict):
                    continue

                role = item.get("role")
                content = item.get("content")

                if role in ["user", "assistant"] and isinstance(content, str):
                    safe_history.append({
                        "role": role,
                        "content": content[:4000]
                    })

        messages = [
            {
                "role": "system",
                "content": instructions
            }
        ]

        messages.extend(safe_history)

        messages.append({
            "role": "user",
            "content": user_message
        })

        # Generate AI response
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=MAX_TOKENS
        )

        reply = response.choices[0].message.content

        if not reply:
            reply = "Sorry, I could not generate a response."

        usage = None

        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

        return jsonify({
            "reply": reply,
            "usage": usage
        })

    except Exception as e:
        app.logger.exception("Chat API error")

        return jsonify({
            "reply": "Something went wrong. Please try again later."
        }), 500


# Run application
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
