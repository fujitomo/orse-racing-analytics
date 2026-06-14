"""高オッズ × 期待値の実データ分布を確認."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba.betting.ev import expected_value, market_implied_probability
from keiba.data.sed_loader import load_sed_csv

paths = [f"export/dataset/SED_{y}.csv" for y in range(2020, 2025)]
paths = [p for p in paths if Path(p).exists()]
df = pd.concat([load_sed_csv(p) for p in paths], ignore_index=True)

odds = pd.to_numeric(df["10時単勝オッズ"], errors="coerce")
df = df.assign(odds10=odds).dropna(subset=["odds10"])
df = df[df["odds10"] >= 1.0]

df["p_mkt"] = market_implied_probability(df["odds10"])
df["ev_mkt"] = expected_value(df["p_mkt"], df["odds10"])

win = pd.to_numeric(df["着順"], errors="coerce") == 1

print("=== 10時単勝オッズ帯別 (2020-2024 芝) ===")
for lo, hi, label in [(1, 3, "1-3"), (3, 10, "3-10"), (10, 30, "10-30"), (30, 999, "30+")]:
    sub = df[(df["odds10"] >= lo) & (df["odds10"] < hi)]
    wr = (pd.to_numeric(sub["着順"], errors="coerce") == 1).mean()
    print(f"  {label}倍: {len(sub):,}頭, 実勝率 {wr:.2%}, 市場EV {sub['ev_mkt'].mean():.3f}")

high = df["odds10"] >= 10
print(f"\n10倍以上: {high.sum():,}頭, 勝ち {int((win & high).sum()):,} ({(win & high).sum() / high.sum() * 100:.2f}%)")

print("\n=== ナッツ式: 高オッズで EV>1 になる条件 (例) ===")
for o in [5, 10, 20, 50]:
    p_need = 1.0 / o  # EV=1 の最低勝率
    p_mkt = 0.8 / o
    print(f"  オッズ{o:2.0f}倍: EV≥1.0 には勝率≥{p_need:.1%} (市場は{p_mkt:.1%}) → 差{p_need - p_mkt:.1%}pt必要")

print("\n=== 10時10倍以上で実際1着 (事後参考) ===")
winners = df[win & high].sort_values("odds10", ascending=False).head(10)
for _, r in winners.iterrows():
    # ex-post: 買って当たれば EV = オッズ倍
    print(
        f"  {r['年月日']} {r['場コード']}-{r['R']}R "
        f"{r['馬名'][:10]:10s} 10時{r['odds10']:.1f}倍 → 的中時EV={r['odds10']:.1f}"
    )
