"""Step 2: look at the data before modelling. Shows how fraud changes month by month."""
import csv
from collections import defaultdict

rows = list(csv.DictReader(open("data/transactions.csv", newline="", encoding="utf-8")))
by_month = defaultdict(list)
for r in rows:
    by_month[r["timestamp"][:7]].append(r)


def share(rs, test):
    return f"{sum(test(r) for r in rs) / len(rs):4.0%}" if rs else "  - "


print(f"{'month':8}{'rows':>6}{'fraud':>7}{'rate':>7} | fraud rows: {'night':>6}{'foreign':>9}{'online':>8}{'avg R':>8}")
for month, rs in sorted(by_month.items()):
    fr = [r for r in rs if r["is_fraud"] == "1"]
    avg = sum(float(r["amount"]) for r in fr) / len(fr) if fr else 0
    print(f"{month:8}{len(rs):6}{len(fr):7}{len(fr) / len(rs):7.1%} |            "
          f"{share(fr, lambda r: int(r['timestamp'][11:13]) < 6):>6}"
          f"{share(fr, lambda r: r['country'] != 'ZA'):>9}"
          f"{share(fr, lambda r: r['channel'] == 'online'):>8}{avg:8.0f}")