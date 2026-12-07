"""
Student Academic Risk Prediction — Flask Frontend
==================================================

Web UI that presents an input form to the user, forwards the data to the
FastAPI backend, and renders the prediction result.

Run:
    python app.py
"""

from flask import Flask, render_template, request, redirect, url_for, flash
import requests
import os

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")

# FastAPI backend URL (change this if your backend runs elsewhere)
FASTAPI_BASE_URL = os.environ.get("FASTAPI_BASE_URL", "http://127.0.0.1:8000")


def _call_predict_api(payload: dict):
    """Send student data to the FastAPI backend and return the JSON response."""
    try:
        resp = requests.post(
            f"{FASTAPI_BASE_URL}/predict",
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to the prediction API. Is the FastAPI backend running on port 8000?"
    except requests.exceptions.RequestException as exc:
        return None, f"API request failed: {exc}"


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Collect form data
        payload = {
            "Study_Hours": float(request.form.get("Study_Hours", 0) or 0),
            "Attendance": float(request.form.get("Attendance", 0) or 0),
            "Assignment_Completion": float(request.form.get("Assignment_Completion", 0) or 0),
            "Previous_Score": float(request.form.get("Previous_Score", 0) or 0),
            "Sleep_Hours": float(request.form.get("Sleep_Hours", 0) or 0),
            "Internet_Access": request.form.get("Internet_Access", "Yes"),
            "Part_Time_Job": request.form.get("Part_Time_Job", "No"),
            "Commute_Minutes": float(request.form.get("Commute_Minutes", 0) or 0),
        }

        result, error = _call_predict_api(payload)

        if error:
            flash(error, "error")
            return render_template("index.html", form=payload)

        # Stash result in session-like via template context by rendering directly
        return render_template("result.html", result=result, form=payload)

    return render_template("index.html", form=None)


@app.route("/health")
def health():
    """Proxy health check to the backend."""
    try:
        resp = requests.get(f"{FASTAPI_BASE_URL}/health", timeout=5)
        return resp.json(), resp.status_code
    except Exception as exc:
        return {"status": "unhealthy", "detail": str(exc)}, 503


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
