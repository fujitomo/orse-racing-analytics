"""課題3: オッズ高×REQI高 の2次元層別分析 + 期待値(EV)検証.

REQI_analysis_report.md 6.3節 課題3 / 副目標3 の実データ検証。

Usage:
  python scripts/validate_reqi_odds_ev_grid.py
  python scripts/validate_reqi_odds_ev_grid.py --start-year 2022 --end-year 2024
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from horse_racing.analyzers.feature_calculator import FeatureCalculator

MIN_PRIOR_RACES = 6
TAKE_RATE_PLACE = 0.20  # JRA複勝控除率（参考）


def _load_sed_dataset(dataset_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    files = sorted(dataset_dir.glob("SED_*.csv"))
    years = range(start_year, end_year + 1)
    paths = [dataset_dir / f"SED_{y}.csv" for y in years if (dataset_dir / f"SED_{y}.csv").exists()]
    if not paths:
        raise FileNotFoundError(f"SED CSV not found in {dataset_dir}")

    dfs = [pd.read_csv(p, encoding="utf-8") for p in paths]
    df = pd.concat(dfs, ignore_index=True)

    # 芝のみ（芝ダ障害コード: 1=芝）
    turf_col = next((c for c in ["芝ダ障害コード", "芝ダコード", "コース"] if c in df.columns), None)
    if turf_col:
        codes = df[turf_col].astype(str).str.strip()
        df = df[codes.isin(["1", "芝", "芝芝"]) | codes.str.startswith("芝")].copy()

    df["年"] = pd.to_numeric(df["年"], errors="coerce")
    df["着順"] = pd.to_numeric(df["着順"], errors="coerce")
    df["年月日"] = pd.to_numeric(df["年月日"], errors="coerce")
    df = df.dropna(subset=["年", "着順", "馬名", "年月日"])
    return df


def _add_reqi_and_asof(df: pd.DataFrame) -> pd.DataFrame:
    calc = FeatureCalculator()
    out = calc.calculate_reqi(df)
    out = out.sort_values(["馬名", "年月日"]).copy()
    out["place_flag"] = (out["着順"] <= 3).astype(int)

    # 当該レースより前の実績のみ（リーケージ防止）
    g = out.groupby("馬名", sort=False)
    out["prior_race_count"] = g.cumcount()
    out["prior_place_rate"] = g["place_flag"].apply(lambda s: s.shift(1).expanding().mean()).reset_index(level=0, drop=True)
    out["max_reqi_asof"] = g["race_level"].apply(lambda s: s.shift(1).expanding().max()).reset_index(level=0, drop=True)

    def _adjust(row: pd.Series) -> float:
        base = row["max_reqi_asof"]
        pr = row["prior_place_rate"]
        if pd.isna(base):
            return np.nan
        if pd.isna(pr):
            return base
        if pr >= 0.5:
            factor = 1.0 + (pr - 0.5) * 0.4
        elif pr >= 0.3:
            factor = 1.0
        else:
            factor = 1.0 - (0.3 - pr) * 0.67
        factor = max(0.8, min(1.2, factor))
        return base * factor

    out["max_reqi_adj"] = out.apply(_adjust, axis=1)
    return out


def _fit_place_rate_model(train: pd.DataFrame) -> LinearRegression:
    sub = train.dropna(subset=["max_reqi_adj", "place_flag"])
    if len(sub) < 100:
        raise ValueError(f"training sample too small: {len(sub)}")
    x = sub["max_reqi_adj"].to_numpy().reshape(-1, 1)
    y = sub["place_flag"].to_numpy()
    model = LinearRegression()
    model.fit(x, y)
    return model


def _prepare_bet_frame(df: pd.DataFrame, model: LinearRegression) -> pd.DataFrame:
    sub = df.copy()
    sub = sub[sub["prior_race_count"] >= MIN_PRIOR_RACES].copy()

    odds_col = "確定複勝オッズ下"
    if odds_col not in sub.columns:
        raise KeyError(f"missing column: {odds_col}")

    sub[odds_col] = pd.to_numeric(sub[odds_col], errors="coerce")
    sub = sub.dropna(subset=[odds_col, "max_reqi_adj"])
    sub = sub[sub[odds_col] > 1.0]

    x = sub["max_reqi_adj"].to_numpy().reshape(-1, 1)
    sub["est_place_rate"] = np.clip(model.predict(x), 0.0, 1.0)
    sub["market_impl_place"] = (1.0 / sub[odds_col]).clip(0, 1)
    sub["ev_place"] = sub["est_place_rate"] * sub[odds_col]
    sub["value_score"] = sub["est_place_rate"] / sub["market_impl_place"]
    return sub


def _roi_metrics(bets: pd.DataFrame, stake: float = 100.0) -> dict:
    if len(bets) == 0:
        return {
            "n_bets": 0,
            "hit_rate": 0.0,
            "avg_payout": 0.0,
            "roi": 0.0,
            "avg_ev": 0.0,
            "avg_value_score": 0.0,
        }

    hits = bets["place_flag"] == 1
    investment = len(bets) * stake
    payout = (bets.loc[hits, "確定複勝オッズ下"] * stake).sum()
    return {
        "n_bets": int(len(bets)),
        "hit_rate": float(hits.mean()),
        "avg_payout": float(bets.loc[hits, "確定複勝オッズ下"].mean()) if hits.any() else 0.0,
        "roi": float(payout / investment),
        "avg_ev": float(bets["ev_place"].mean()),
        "avg_value_score": float(bets["value_score"].mean()),
    }


def _grid_analysis(
    train_entries: pd.DataFrame,
    test_entries: pd.DataFrame,
    model: LinearRegression,
) -> dict:
    train_b = _prepare_bet_frame(train_entries, model)
    test_b = _prepare_bet_frame(test_entries, model)

    odds_med = train_b["確定複勝オッズ下"].median()
    reqi_med = train_b["max_reqi_adj"].median()

    test_b["odds_tier"] = np.where(test_b["確定複勝オッズ下"] >= odds_med, "high", "low")
    test_b["reqi_tier"] = np.where(test_b["max_reqi_adj"] >= reqi_med, "high", "low")
    test_b["grid_cell"] = test_b["odds_tier"] + "_odds_x_" + test_b["reqi_tier"] + "_reqi"

    cells = {}
    for cell in ["low_odds_x_low_reqi", "low_odds_x_high_reqi", "high_odds_x_low_reqi", "high_odds_x_high_reqi"]:
        cells[cell] = _roi_metrics(test_b[test_b["grid_cell"] == cell])

    target = test_b[test_b["grid_cell"] == "high_odds_x_high_reqi"]
    cells["high_odds_x_high_reqi_ev_gt_1"] = _roi_metrics(target[target["ev_place"] > 1.0])
    cells["high_odds_x_high_reqi_value_gt_1"] = _roi_metrics(target[target["value_score"] > 1.0])
    cells["all_ev_gt_1"] = _roi_metrics(test_b[test_b["ev_place"] > 1.0])

    return {
        "thresholds": {"odds_median": float(odds_med), "reqi_median": float(reqi_med)},
        "train_entries": int(len(train_b)),
        "test_entries": int(len(test_b)),
        "cells": cells,
        "model": {
            "intercept": float(model.intercept_),
            "coef_max_reqi_adj": float(model.coef_[0]),
        },
    }


def run(dataset_dir: Path, test_years: list[int], data_start: int = 2010) -> dict:
    end_year = max(test_years)
    df = _load_sed_dataset(dataset_dir, data_start, end_year)
    df = _add_reqi_and_asof(df)

    yearly: dict[str, dict] = {}
    pooled_test_rows: list[pd.DataFrame] = []

    for test_year in test_years:
        train = df[df["年"] < test_year]
        test = df[df["年"] == test_year]
        if len(train) == 0 or len(test) == 0:
            continue

        model = _fit_place_rate_model(train)
        yearly[str(test_year)] = _grid_analysis(train, test, model)

        test_b = _prepare_bet_frame(test, model)
        test_b["test_year"] = test_year
        pooled_test_rows.append(test_b)

    pooled = {}
    if pooled_test_rows:
        all_test = pd.concat(pooled_test_rows, ignore_index=True)
        train_all = df[df["年"] < min(test_years)]
        model_all = _fit_place_rate_model(train_all)
        pooled = _grid_analysis(train_all, all_test, model_all)

    return {
        "method": "reqi_odds_ev_grid_v1",
        "min_prior_races": MIN_PRIOR_RACES,
        "test_years": test_years,
        "yearly": yearly,
        "pooled": pooled,
        "take_rate_reference": TAKE_RATE_PLACE,
    }


def _format_md(results: dict) -> str:
    lines = [
        "# オッズ高×REQI高 2次元層別分析（期待値検証）",
        "",
        f"- 実行日時: {results['timestamp']}",
        f"- テスト年: {results['test_years']}",
        f"- 最低過去出走数: {results['min_prior_races']}",
        "",
        "## 結論（率直）",
        "",
    ]

    pooled = results.get("pooled", {})
    if not pooled:
        lines.append("データ不足のため集計できませんでした。")
        return "\n".join(lines)

    target = pooled["cells"]["high_odds_x_high_reqi"]
    ev1 = pooled["cells"]["high_odds_x_high_reqi_ev_gt_1"]
    lines.extend([
        f"- **オッズ高×REQI高**（全テスト期間プール）: 的中率 {target['hit_rate']*100:.1f}%, 回収率 {target['roi']*100:.1f}%（n={target['n_bets']:,}）",
        f"- 同セル内 **EV>1.0** のみ: 的中率 {ev1['hit_rate']*100:.1f}%, 回収率 {ev1['roi']*100:.1f}%（n={ev1['n_bets']:,}）",
        f"- 全馬券 **EV>1.0**: 回収率 {pooled['cells']['all_ev_gt_1']['roi']*100:.1f}%（n={pooled['cells']['all_ev_gt_1']['n_bets']:,}）",
        "",
        "※回収率100%未満であれば、期待値フレームでも実証的な収益化には至っていない。",
        "",
        "## 2×2 層別（プール）",
        "",
        "| セル | 賭け数 | 的中率 | 回収率 | 平均EV | 平均妙味スコア |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    labels = {
        "low_odds_x_low_reqi": "オッズ低×REQI低",
        "low_odds_x_high_reqi": "オッズ低×REQI高",
        "high_odds_x_low_reqi": "オッズ高×REQI低",
        "high_odds_x_high_reqi": "オッズ高×REQI高",
    }
    for key, label in labels.items():
        c = pooled["cells"][key]
        lines.append(
            f"| {label} | {c['n_bets']:,} | {c['hit_rate']*100:.1f}% | {c['roi']*100:.1f}% | {c['avg_ev']:.3f} | {c['avg_value_score']:.3f} |"
        )

    lines.extend([
        "",
        "## 年別（オッズ高×REQI高）",
        "",
        "| 年 | 賭け数 | 的中率 | 回収率 | EV>1 回収率 | EV>1 n |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for year, yres in results.get("yearly", {}).items():
        t = yres["cells"]["high_odds_x_high_reqi"]
        e = yres["cells"]["high_odds_x_high_reqi_ev_gt_1"]
        lines.append(
            f"| {year} | {t['n_bets']:,} | {t['hit_rate']*100:.1f}% | {t['roi']*100:.1f}% | {e['roi']*100:.1f}% | {e['n_bets']:,} |"
        )

    lines.extend([
        "",
        "## 較正モデル（MaxREQI→複勝率）",
        "",
        f"- intercept: {pooled['model']['intercept']:.4f}",
        f"- coef(max_reqi_adj): {pooled['model']['coef_max_reqi_adj']:.4f}",
        f"- オッズ中央値（訓練）: {pooled['thresholds']['odds_median']:.2f}",
        f"- REQI中央値（訓練）: {pooled['thresholds']['reqi_median']:.2f}",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="export/dataset")
    p.add_argument("--start-year", type=int, default=2022)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--data-start", type=int, default=2010)
    p.add_argument("--output-dir", default="results")
    args = p.parse_args()

    test_years = list(range(args.start_year, args.end_year + 1))
    results = run(Path(args.dataset_dir), test_years, args.data_start)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    results["timestamp"] = ts

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"reqi_odds_ev_grid_{ts}.json"
    md_path = out_dir / f"reqi_odds_ev_grid_{ts}.md"

    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_format_md(results), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    pooled = results.get("pooled", {})
    if pooled:
        t = pooled["cells"]["high_odds_x_high_reqi"]
        e = pooled["cells"]["high_odds_x_high_reqi_ev_gt_1"]
        print(f"high×high: hit={t['hit_rate']*100:.1f}% roi={t['roi']*100:.1f}% n={t['n_bets']}")
        print(f"high×high EV>1: roi={e['roi']*100:.1f}% n={e['n_bets']}")


if __name__ == "__main__":
    main()
