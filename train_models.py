"""Steps 5 to 11: split by time, set a baseline, train two models, choose a threshold, measure, save."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["amount", "amount_ratio", "has_history", "hour", "is_night", "foreign", "online", "atm",
            "recent_10min", "cat_groceries", "cat_fuel", "cat_restaurants", "cat_clothing",
            "cat_electronics", "cat_travel", "cat_online_services", "cat_cash_withdrawal"]
Path("reports").mkdir(exist_ok=True)
rows = list(csv.DictReader(open("data/features.csv", newline="", encoding="utf-8")))
X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
y = np.array([int(r["is_fraud"]) for r in rows])
when = np.array([r["timestamp"] for r in rows])

# Step 5: split by time. Train Jan-Mar, validate Apr (pick the threshold), test May-Jun (final score)
train, val, test = when < "2026-04-01", (when >= "2026-04-01") & (when < "2026-05-01"), when >= "2026-05-01"
print(f"Rows  train {train.sum()}  validation {val.sum()}  test {test.sum()}")
print(f"Fraud train {y[train].sum()}  validation {y[val].sum()}  test {y[test].sum()}\n")


def scores_at(flags, name):
    tn, fp, fn, tp = confusion_matrix(y[test], flags, labels=[0, 1]).ravel()
    return {"model": name, "precision": round(precision_score(y[test], flags, zero_division=0), 3),
            "recall": round(recall_score(y[test], flags), 3), "f1": round(f1_score(y[test], flags), 3),
            "caught": int(tp), "missed": int(fn), "false_alarms": int(fp), "correct_normal": int(tn)}


results = []
# Step 6: baseline rule
amount = X[:, FEATURES.index("amount")]
baseline_flags = (amount[test] > 5000).astype(int)
results.append({**scores_at(baseline_flags, "Baseline: amount over R5,000"), "threshold": 5000, "pr_auc": None})

# Steps 7-8: two models. class_weight handles the 2% fraud imbalance.
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                            random_state=7, n_jobs=1),
}
fitted = {}
for name, model in models.items():
    model.fit(X[train], y[train])
    # Step 10: pick the threshold on the validation month, never on the test months.
    # F2 counts recall more than precision: missing fraud costs more than a false alarm.
    p, r, t = precision_recall_curve(y[val], model.predict_proba(X[val])[:, 1])
    f2 = 5 * p[:-1] * r[:-1] / np.maximum(4 * p[:-1] + r[:-1], 1e-9)
    threshold = float(t[int(np.argmax(f2))])
    test_scores = model.predict_proba(X[test])[:, 1]
    # Step 9: measure on the test months
    results.append({**scores_at((test_scores >= threshold).astype(int), name), "threshold": round(threshold, 3),
                    "pr_auc": round(float(average_precision_score(y[test], test_scores)), 3)})
    fitted[name] = (model, threshold, test_scores)

print(f"{'Model':30}{'precision':>10}{'recall':>8}{'f1':>6}{'caught':>8}{'missed':>8}{'false alarms':>14}")
for r in results:
    print(f"{r['model']:30}{r['precision']:10.2f}{r['recall']:8.2f}{r['f1']:6.2f}{r['caught']:8}{r['missed']:8}{r['false_alarms']:14}")
print("\nPR-AUC (higher is better, 1.0 is perfect):",
      {r["model"]: r["pr_auc"] for r in results if r["pr_auc"] is not None})

# Step 11: save the Random forest's test predictions for the R analysis
model, threshold, test_scores = fitted["Random forest"]
test_rows = [r for r, keep in zip(rows, test) if keep]
with open("data/predictions.csv", "w", newline="", encoding="utf-8") as f:
    cols = ["txn_id", "customer_id", "timestamp", "merchant_category", "channel", "country",
            "amount", "amount_ratio", "hour", "recent_10min", "is_fraud"]
    writer = csv.writer(f)
    writer.writerow(cols + ["score", "flagged", "baseline_flag"])
    for r, s, b in zip(test_rows, test_scores, baseline_flags):
        writer.writerow([r[c] for c in cols] + [round(float(s), 4), int(s >= threshold), int(b)])
with open("reports/metrics.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
importance = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
with open("reports/feature_importance.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([("feature", "importance")] + [(n, round(float(v), 4)) for n, v in importance])
print("\nTop features:", ", ".join(f"{n} ({v:.2f})" for n, v in importance[:5]))
print("Saved data/predictions.csv, reports/metrics.json, reports/feature_importance.csv")