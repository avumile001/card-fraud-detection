"""Step 16 (optional): write a short plain-English case note for the highest-scoring flagged transactions.
Uses Google Gemini if GEMINI_API_KEY is set, otherwise a fixed template. Only transaction details are sent,
never customer IDs."""
import csv
import json
import os
import time
import urllib.request

MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]
BASE = "https://generativelanguage.googleapis.com/v1beta/models"
KEY = os.environ.get("GEMINI_API_KEY")
TOP = 10  # keep the number of AI calls small

rows = list(csv.DictReader(open("data/predictions.csv", newline="", encoding="utf-8")))
flagged = sorted((r for r in rows if r["flagged"] == "1"), key=lambda r: -float(r["score"]))[:TOP]


def facts(r):
    return (f"amount R{float(r['amount']):,.0f} ({float(r['amount_ratio']):.1f}x the customer's usual spend), "
            f"hour {r['hour']}, channel {r['channel']}, country {r['country']}, "
            f"category {r['merchant_category']}, {r['recent_10min']} other transactions in the last 10 minutes, "
            f"model fraud score {float(r['score']):.2f}")


def template(r):
    return f"Flagged for review: {facts(r)}."


def ask_ai(r, model):
    prompt = ("You are helping a bank fraud analyst. Write ONE plain-English sentence (max 35 words) explaining "
              "why this card transaction was flagged, using only these facts and inventing nothing: " + facts(r))
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    request = urllib.request.Request(f"{BASE}/{model}:generateContent", data=json.dumps(body).encode(),
                                     headers={"x-goog-api-key": KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["candidates"][0]["content"]["parts"][0]["text"].strip()


def note(r):
    if KEY:
        for model in MODELS:
            try:
                return ask_ai(r, model), "AI"
            except Exception as error:
                print(f"{model} failed: {error}")
                time.sleep(3)
    return template(r), "template"


results = [(r["txn_id"], r["is_fraud"], *note(r)) for r in flagged]
os.makedirs("reports", exist_ok=True)
with open("reports/case_notes.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["txn_id", "was_really_fraud", "note", "written_by"])
    writer.writerows(results)
ai = sum(r[3] == "AI" for r in results)
print(f"Wrote {len(results)} case notes ({ai} by AI, {len(results) - ai} by template). See reports/case_notes.csv")