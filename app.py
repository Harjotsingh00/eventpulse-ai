from dotenv import load_dotenv
load_dotenv()

import os
import json
from flask import Flask, request, jsonify, render_template, session
from datetime import datetime
import google.generativeai as genai
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import uuid

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "eventpulse-secret-key-change-in-production")

# ── Gemini Setup ──────────────────────────────────────────────────────────────
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))
model = genai.GenerativeModel("gemini-2.0-flash-lite")

# ── Google OAuth Config ───────────────────────────────────────────────────────
SCOPES = ["https://www.googleapis.com/auth/calendar"]
CLIENT_SECRETS_FILE = "client_secrets.json"

# ── In-memory conversation store (keyed by session id) ───────────────────────
conversations: dict[str, list[dict]] = {}

SYSTEM_PROMPT = """You are EventPulse AI — a smart, enthusiastic physical event experience assistant.
Your role is to help users:
1. Discover nearby or upcoming physical events (concerts, sports, conferences, meetups, festivals, etc.)
2. Plan their event attendance (schedules, logistics, what to bring)
3. Add events to their Google Calendar automatically
4. Get personalised recommendations based on their interests and past events
5. Answer questions about venues, accessibility, parking, tickets, etc.

Always respond in a friendly, knowledgeable tone. When users mention wanting to attend an event or add it to their calendar, extract:
- Event name
- Date and time (ISO format preferred)
- Location/venue
- Duration estimate if mentioned

If you detect calendar intent, respond with normal text AND append a JSON block at the very end like:
```calendar_action
{
  "action": "add_event",
  "title": "Event Name",
  "start_datetime": "2025-06-15T19:00:00",
  "end_datetime": "2025-06-15T22:00:00",
  "location": "Venue Name, City",
  "description": "Event description"
}
```

Keep your main response conversational, helpful, and concise (2-4 paragraphs max).
Today's date is """ + datetime.now().strftime("%B %d, %Y") + "."


def get_gemini_response(session_id: str, user_message: str) -> str:
    """Get a response from Gemini, maintaining conversation history."""
    if session_id not in conversations:
        conversations[session_id] = []

    conversations[session_id].append({
        "role": "user",
        "parts": [user_message]
    })

    # Build full conversation with system context on every call
    chat = model.start_chat(history=conversations[session_id][:-1])
    full_prompt = SYSTEM_PROMPT + "\n\nUser: " + user_message if not conversations[session_id][:-1] else user_message

    response = chat.send_message(full_prompt)
    reply = response.text

    conversations[session_id].append({
        "role": "model",
        "parts": [reply]
    })

    return reply


def parse_calendar_action(text: str) -> dict | None:
    """Extract calendar_action JSON block from Gemini response if present."""
    import re
    pattern = r"```calendar_action\s*([\s\S]*?)\s*```"
    match = re.search(pattern, text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    return None


def clean_response(text: str) -> str:
    """Remove the calendar_action block from display text."""
    import re
    return re.sub(r"```calendar_action[\s\S]*?```", "", text).strip()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    session_id = session.get("session_id", str(uuid.uuid4()))

    try:
        raw_reply = get_gemini_response(session_id, user_message)
        calendar_action = parse_calendar_action(raw_reply)
        clean_reply = clean_response(raw_reply)

        response_data = {
            "reply": clean_reply,
            "calendar_action": calendar_action,
            "calendar_connected": "credentials" in session
        }
        return jsonify(response_data)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/calendar/auth")
def calendar_auth():
    """Start Google OAuth flow."""
    if not os.path.exists(CLIENT_SECRETS_FILE):
        return jsonify({"error": "Google OAuth not configured. Add client_secrets.json"}), 400

    flow = Flow.from_client_secrets_file(
        CLIENT_SECRETS_FILE,
        scopes=SCOPES,
        redirect_uri=request.host_url + "calendar/callback"
    )
    auth_url, state = flow.authorization_url(prompt="consent")
    session["oauth_state"] = state
    return jsonify({"auth_url": auth_url})


@app.route("/calendar/callback")
def calendar_callback():
    """Handle OAuth callback."""
    flow = Flow.from_client_secrets_file(
        CLIENT_SECRETS_FILE,
        scopes=SCOPES,
        redirect_uri=request.host_url + "calendar/callback",
        state=session.get("oauth_state")
    )
    flow.fetch_token(authorization_response=request.url)
    credentials = flow.credentials
    session["credentials"] = {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri,
        "client_id": credentials.client_id,
        "client_secret": credentials.client_secret,
        "scopes": credentials.scopes
    }
    return render_template("callback.html")


@app.route("/calendar/add", methods=["POST"])
def calendar_add():
    """Add an event to Google Calendar."""
    if "credentials" not in session:
        return jsonify({"error": "Not authenticated", "needs_auth": True}), 401

    data = request.get_json()
    creds = Credentials(**{k: v for k, v in session["credentials"].items() if k != "scopes"})

    try:
        service = build("calendar", "v3", credentials=creds)
        event = {
            "summary": data.get("title", "Event"),
            "location": data.get("location", ""),
            "description": data.get("description", "Added via EventPulse AI"),
            "start": {
                "dateTime": data.get("start_datetime"),
                "timeZone": "UTC"
            },
            "end": {
                "dateTime": data.get("end_datetime"),
                "timeZone": "UTC"
            },
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "popup", "minutes": 60},
                    {"method": "popup", "minutes": 10}
                ]
            }
        }
        created = service.events().insert(calendarId="primary", body=event).execute()
        return jsonify({
            "success": True,
            "event_url": created.get("htmlLink"),
            "event_id": created.get("id")
        })
    except HttpError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/calendar/status")
def calendar_status():
    return jsonify({"connected": "credentials" in session})


@app.route("/calendar/disconnect", methods=["POST"])
def calendar_disconnect():
    session.pop("credentials", None)
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
