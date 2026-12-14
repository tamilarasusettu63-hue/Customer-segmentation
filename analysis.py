import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

tx = pd.read_csv("transactions.csv", parse_dates=["order_date"])
today = pd.Timestamp("2026-06-30")

# 1. RFM table: Recency (days since last order), Frequency (orders), Monetary (total Rs)
rfm = tx.groupby("customer_id").agg(
    recency=("order_date", lambda s: (today - s.max()).days),
    frequency=("order_id", "count"),
    monetary=("amount_inr", "sum"),
)

# 2. Scores 1-5 (5 = best). Low recency is good, so its labels are reversed.
rfm["R"] = pd.qcut(rfm.recency.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm.frequency.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M"] = pd.qcut(rfm.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

# 3. Segment rules
def segment(r):
    if r.R >= 4 and r.F >= 4: return "Champions"
    if r.R >= 3 and r.F >= 3: return "Loyal"
    if r.R >= 4 and r.F <= 2: return "New / Promising"
    if r.R <= 2 and r.F >= 3: return "At Risk"
    if r.R <= 2 and r.F <= 2: return "Lost"
    return "Needs Attention"
rfm["segment"] = rfm.apply(segment, axis=1)
rfm.to_csv("rfm_segments.csv")

# 4. Segment summary
s = rfm.groupby("segment").agg(customers=("monetary", "count"), revenue=("monetary", "sum"),
                               avg_recency=("recency", "mean"), avg_orders=("frequency", "mean")).round(1)
s["pct_customers"] = (s.customers / s.customers.sum() * 100).round(1)
s["pct_revenue"] = (s.revenue / s.revenue.sum() * 100).round(1)
s = s.sort_values("revenue", ascending=False)
s.to_csv("segment_summary.csv")
print(s.to_string())

# 5. Charts
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
s.customers.plot.barh(ax=ax[0], color="#059669"); ax[0].set_title("Customers by segment"); ax[0].invert_yaxis()
s.revenue.plot.barh(ax=ax[1], color="#064e3b"); ax[1].set_title("Revenue (Rs) by segment"); ax[1].invert_yaxis()
for a in ax: a.set_ylabel(""); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("segments-chart.png", dpi=120)

# 6. Executive summary written from the real numbers
top = s.loc["Champions"]; risk = s.loc["At Risk"] if "At Risk" in s.index else None
total = s.revenue.sum()
md = f"""# Executive summary: customer segmentation

**Bottom line:** {int(top.customers)} Champions ({top.pct_customers}% of customers) bring in {top.pct_revenue}% of revenue (Rs {int(top.revenue):,} of Rs {int(total):,}). Protect them first, then win back the At Risk group.

## Segments
{s[['customers','pct_customers','revenue','pct_revenue','avg_recency','avg_orders']].to_markdown()}

![Segments](segments-chart.png)

## Business impact
- Champions: {int(top.customers)} customers, Rs {int(top.revenue):,} revenue.
"""
if risk is not None:
    md += f"- At Risk: {int(risk.customers)} customers who used to order often but have not ordered recently ({risk.avg_recency:.0f} days on average). They have already spent Rs {int(risk.revenue):,}, so winning them back is worth the effort.\n"
md += """
## Limitations and assumptions
- Sample data created for practice, not a real business.
- Scores are relative: each customer is ranked against the others, so a "5" is the best in this group, not a fixed standard.
- Segment rules are my own choices and can be changed.
- Only order date and amount are used. Returns, product type and cost are not included.

## Recommendations and next steps
1. Champions: reward them (early access, thank-you offer). Do not discount.
2. At Risk: send a win-back message with a reminder or a small offer.
3. New / Promising: encourage a second order within 30 days.
4. Lost: try one low-cost email, then stop spending on them.
5. Repeat this analysis every month and track whether customers move between segments.
"""
open("executive-summary.md", "w").write(md)
