"""City Agent web server.

Run: python app.py
"""

from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory

from agent import peek_tools, run_agent


app = Flask(__name__, static_folder=".", static_url_path="")

# Tracks last approval check per client to preserve deny-all behavior.
_pending_checks: dict[str, str] = {}


def _client_id() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


@app.get("/")
def index():
    return send_from_directory(".", "index.html")


@app.post("/api/check_tools")
def check_tools():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    history = payload.get("history") or []

    if not message:
        return jsonify({"error": "message is required"}), 400

    tools = peek_tools(message, history=history)

    if tools:
        _pending_checks[_client_id()] = message
        return jsonify({"needs_approval": True, "tools": tools})

    result = run_agent(message, history=history)
    return jsonify(
        {
            "needs_approval": False,
            "reply": result.get("reply", ""),
            "tool_calls": result.get("tool_calls", []),
        }
    )


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    history = payload.get("history") or []
    approved_tools = payload.get("approved_tools")

    if not message:
        return jsonify({"error": "message is required"}), 400

    # In normal mode, frontend sends [] but means allow all.
    # In approval mode, [] after /api/check_tools means deny all.
    cid = _client_id()
    pending_for_client = _pending_checks.get(cid)
    if approved_tools == [] and pending_for_client != message:
        approved_tools = None

    result = run_agent(message, history=history, approved_tools=approved_tools)
    _pending_checks.pop(cid, None)
    return jsonify(
        {
            "reply": result.get("reply", ""),
            "tool_calls": result.get("tool_calls", []),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)