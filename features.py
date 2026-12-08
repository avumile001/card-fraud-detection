"""Step 4: turn transactions into features a model can learn from.
Every feature uses only information from BEFORE the transaction, so the model never sees the future."""
import csv
from collections import defaultdict, deque
from datetime import datetime

CATEGORIES = ["groceries", "fuel", "restaurants", "clothing",
              "electronics", "travel", "online_services", "cash_withdrawal"]
rows = list(csv.DictReader(open("data/transactions.csv", newline="", encoding="utf-8")))
rows.sort(key=lambda r: r["timestamp"])  # history must be built in time order

history = defaultdict(lambda: {"count": 0, "total": 0.0, "recent": deque()})
out = []
for r in rows:
    when = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S")
    amount = float(r["amount"])
    h = history[r["customer_id"]]
    while h["recent"] and (when - h["recent"][0]).total_seconds() > 600:
        h["recent"].popleft()                          # keep only the last 10 minutes
    has_history = h["count"] >= 3
    ratio = amount / (h["total"] / h["count"]) if has_history else 1.0
    row = {
        "txn_id": r["txn_id"], "customer_id": r["customer_id"], "timestamp": r["timestamp"],
        "merchant_category": r["merchant_category"], "channel": r["channel"], "country": r["country"],
        "amount": amount, "amount_ratio": round(ratio, 3), "has_history": int(has_history),
        "hour": when.hour, "is_night": int(when.hour < 6),
        "foreign": int(r["country"] != "ZA"), "online": int(r["channel"] == "online"),
        "atm": int(r["channel"] == "atm"), "recent_10min": len(h["recent"]),
        **{f"cat_{c}": int(r["merchant_category"] == c) for c in CATEGORIES},
        "is_fraud": int(r["is_fraud"]),
    }
    out.append(row)
    h["count"] += 1                                    # update history AFTER using it
    h["total"] += amount
    h["recent"].append(when)

with open("data/features.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=out[0].keys())
    writer.writeheader()
    writer.writerows(out)
print(f"Saved data/features.csv: {len(out)} rows, {len(out[0]) - 7} model features")