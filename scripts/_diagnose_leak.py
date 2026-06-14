"""リーク原因診断: 各特徴量と win_flag の相関 + レース内分散."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from keiba.data.sed_loader import load_sed_csvs
from keiba.features.as_of import add_horse_running_stats
from keiba.features.sed_features import build_pre_race_features

paths = [
    Path(f"export/dataset/SED_{y}.csv") for y in range(2022, 2025)
]
paths = [p for p in paths if p.exists()]
df = load_sed_csvs(paths, turf_only=True)
df = build_pre_race_features(df)
df = add_horse_running_stats(df, win_threshold=1, place_threshold=3)
df["win_flag"] = (pd.to_numeric(df["着順"], errors="coerce") == 1).astype(int)

FEATURES = [
    "距離", "頭数", "斤量", "馬体重", "馬体重増減",
    "本賞金", "収得賞金", "馬番", "weight_diff_ratio",
    "past_starts", "past_wins", "past_places",
    "past_win_rate", "past_place_rate",
    "past_avg_finish", "past_best_finish",
    # 念のため他の数値カラムも全てチェック
    "10時単勝オッズ", "10時複勝オッズ", "確定単勝オッズ", "確定複勝オッズ下",
    "確定単勝人気順位",
]

print("=== 各特徴量と win_flag の相関 (Pearson) ===")
print(f"{'feature':25s} {'corr':>7s} {'判定':>10s}")
print("-" * 50)
for f in FEATURES:
    if f not in df.columns:
        continue
    x = pd.to_numeric(df[f], errors="coerce")
    valid = x.notna() & df["win_flag"].notna()
    if valid.sum() < 100:
        continue
    corr = np.corrcoef(x[valid], df.loc[valid, "win_flag"])[0, 1]
    judgement = "★★★リーク疑" if abs(corr) > 0.3 else ("★警戒" if abs(corr) > 0.1 else "")
    print(f"{f:25s} {corr:+7.3f} {judgement:>10s}")

print("\n=== 着順1着馬と非1着馬の差 (per-horse 値かチェック) ===")
for col in ["本賞金", "収得賞金"]:
    if col not in df.columns:
        continue
    vals = pd.to_numeric(df[col], errors="coerce")
    f = pd.to_numeric(df["着順"], errors="coerce")
    w_avg = vals[f == 1].mean()
    nw_avg = vals[f > 3].mean()
    print(f"  {col}: 1着平均={w_avg:.1f}, 4着以下平均={nw_avg:.1f}, 比={w_avg / max(nw_avg, 1):.1f}x")

# サンプル: 1着馬と非1着馬の 本賞金 比較
print("\n=== 着順別 本賞金 平均 (サンプルレース) ===")
sample_race = df.groupby("race_id").size()
sample_race = sample_race[sample_race >= 10].index[0]
sub = df[df["race_id"] == sample_race].sort_values("着順")
print(f"  race_id={sample_race}")
for _, r in sub.iterrows():
    print(f"    着順 {r['着順']:>3} 馬番 {r['馬番']:>2}  本賞金={r['本賞金']:>8} 馬名={str(r.get('馬名', ''))[:10]}")

# 全体: 着順1 と 着順2-9 の本賞金平均
print("\n=== 着順別 本賞金 平均 (全期間) ===")
prize = pd.to_numeric(df["本賞金"], errors="coerce")
finish = pd.to_numeric(df["着順"], errors="coerce")
for f_val in [1, 2, 3, 5, 8, 12]:
    mask = finish == f_val
    if mask.sum() > 0:
        print(f"  着順{f_val:>2}: 平均本賞金 {prize[mask].mean():>8.1f} (n={mask.sum():,})")
