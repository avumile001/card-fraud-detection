"""Steps 1 and 3: create fake bank card transactions with a small share of fraud.
All data is generated. Fraud labels follow rules written in this script.
From 1 May (day 120) some fraud changes style, to test how the model copes with change."""
import random
from datetime import datetime, timedelta
from pathlib import Path
import csv

random.seed(7)  # same data on every run
OUT = Path("data")
OUT.mkdir(exist_ok=True)

N_CUSTOMERS, N_TXNS, FRAUD_RATE = 1000, 20000, 0.02
START, DAYS, SHIFT_DAY = datetime(2026, 1, 1), 180, 120
CATEGORIES = ["groceries", "fuel", "restaurants", "clothing",
              "electronics", "travel", "online_services", "cash_withdrawal"]
RISKY = ["electronics", "online_services", "travel"]

customers = [{"typical": random.uniform(150, 1500),            # usual spend in rand
              "favourites": random.sample(CATEGORIES, 3),
              "wake": random.randint(6, 9), "sleep": random.randint(19, 22)}
             for _ in range(N_CUSTOMERS)]


def random_time(c, night=False, day=None):
    day = random.randint(0, DAYS - 1) if day is None else day
    hour = random.randint(0, 5) if night else (
        random.randint(c["wake"], c["sleep"]) if random.random() < 0.9 else random.randint(0, 23))
    return (START + timedelta(days=day)).replace(
        hour=hour, minute=random.randint(0, 59), second=random.randint(0, 59))


def make_row(cid, when, amount, category, channel, country, fraud):
    return {"customer_id": 1000 + cid, "timestamp": when.strftime("%Y-%m-%d %H:%M:%S"),
            "amount": round(amount, 2), "merchant_category": category,
            "channel": "atm" if category == "cash_withdrawal" and channel != "online" else channel,
            "country": country, "is_fraud": int(fraud)}


rows = []
n_fraud = int(N_TXNS * FRAUD_RATE)

# Normal transactions (a few look odd on purpose, so the problem is not too easy)
for _ in range(N_TXNS - n_fraud):
    cid = random.randrange(N_CUSTOMERS)
    c = customers[cid]
    amount = c["typical"] * random.lognormvariate(0, 0.6)
    if random.random() < 0.03:
        amount *= random.uniform(3, 8)                          # big legitimate purchase
    category = random.choice(c["favourites"]) if random.random() < 0.8 else random.choice(CATEGORIES)
    channel = "online" if random.random() < 0.35 else "card_present"
    country = "ZA" if random.random() < 0.985 else random.choice(["GB", "US", "AE"])
    rows.append(make_row(cid, random_time(c, night=random.random() < 0.02),
                         amount, category, channel, country, False))

# Fraud. "Old style": night time, foreign, huge amounts, bursts.
# "New style" (60% of fraud from May): daytime, local, online, only moderately large.
while sum(r["is_fraud"] for r in rows) < n_fraud:
    cid = random.randrange(N_CUSTOMERS)
    c = customers[cid]
    day = random.randint(0, DAYS - 1)
    new_style = day >= SHIFT_DAY and random.random() < 0.6
    when = random_time(c, night=random.random() < (0.15 if new_style else 0.55), day=day)
    burst = random.randint(3, 5) if random.random() < (0.05 if new_style else 0.25) else 1
    for _ in range(burst):
        if new_style:
            amount = c["typical"] * random.uniform(1.5, 4)
            online_p, foreign_p = 0.9, 0.1
        else:
            kind = random.random()
            amount = (random.uniform(5, 50) if kind < 0.2
                      else c["typical"] * random.uniform(3, 10) if kind < 0.8
                      else c["typical"] * random.lognormvariate(0, 0.6))
            online_p, foreign_p = 0.7, 0.4
        rows.append(make_row(
            cid, when, amount,
            random.choice(RISKY) if random.random() < 0.5 else random.choice(CATEGORIES),
            "online" if random.random() < online_p else "card_present",
            random.choice(["GB", "US", "AE", "NG"]) if random.random() < foreign_p else "ZA", True))
        when += timedelta(minutes=random.randint(1, 4))
rows = rows[:N_TXNS] if len(rows) > N_TXNS else rows

rows.sort(key=lambda r: r["timestamp"])
for i, r in enumerate(rows):
    r["txn_id"] = 100000 + i
fields = ["txn_id", "customer_id", "timestamp", "amount", "merchant_category", "channel", "country", "is_fraud"]
with open(OUT / "transactions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

fraud = sum(r["is_fraud"] for r in rows)
print(f"Created {OUT / 'transactions.csv'}: {len(rows)} rows, {fraud} fraud ({fraud / len(rows):.1%})")