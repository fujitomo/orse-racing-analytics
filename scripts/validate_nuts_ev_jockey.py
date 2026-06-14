"""ナッツ式 EV: 騎手話題性バイアス検証 (REQI 1.1.1 対応).

検証内容:
  A. 人気-長穴バイアス (暗黙勝率 vs 実勝率)
  B. 騎手 tier (前年リーディング) 別 ROI / EV≥1.0
  C. 残差 EV (騎手・調教師あり/なしモデル)

Usage:
  uv run python scripts/validate_nuts_ev_jockey.py --start-year 2022 --end-year 2024
  uv run python scripts/validate_nuts_ev_jockey.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from keiba.backtest import TopNByEvStrategy, run_backtest
from keiba.backtest.metrics import MetricsResult, compute_metrics
from keiba.betting.ev import rank_by_ev
from keiba.data.sed_loader import load_sed_csvs
from keiba.features.guard import assert_no_post_race_features
from keiba.features.jockey_stats import (
    add_prior_year_jockey_rank,
    exclude_jockey_trainer_features,
)
from keiba.features.pipeline import build_all_features, get_default_feature_cols
from keiba.models import walk_forward_split
from keiba.models.lightgbm_model import LightGBMConfig, LightGBMPlaceClassifier

console = Console()

TAKE_RATE = 0.20
BOOTSTRAP_N = 500
BOOTSTRAP_SEED = 42


@dataclass
class TierRoiResult:
    tier: str
    metrics: MetricsResult
    roi_ci_low: float
    roi_ci_high: float


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = build_all_features(df)
    out = add_prior_year_jockey_rank(out)
    out["win_flag"] = (pd.to_numeric(out["着順"], errors="coerce") == 1).astype(int)
    out["place_flag"] = (pd.to_numeric(out["着順"], errors="coerce") <= 3).astype(int)
    out["事前単勝オッズ"] = pd.to_numeric(out["10時単勝オッズ"], errors="coerce")
    out = out.dropna(subset=["事前単勝オッズ", "win_flag", "着順", "確定単勝オッズ", "騎手コード"])
    out = out[out["事前単勝オッズ"] >= 1.0]
    return out


def _resolve_train_years(df: pd.DataFrame, train_years: int) -> int:
    years = pd.to_numeric(df["年月日"].astype(str).str[:4], errors="coerce").dropna().astype(int)
    n_years = years.nunique()
    max_train = max(1, n_years - 1)
    if train_years > max_train:
        console.print(
            f"[yellow]train_years {train_years} → {max_train} "
            f"(利用 {n_years} 年)[/yellow]"
        )
        return max_train
    return train_years


def _walk_forward_dual(
    df: pd.DataFrame,
    numeric_full: list[str],
    cat_full: list[str],
    numeric_base: list[str],
    cat_base: list[str],
    train_years: int,
) -> pd.DataFrame:
    """full / baseline (騎手・調教師除外) の両方で walk-forward 予測."""
    rows: list[dict[str, object]] = []
    cfg = LightGBMConfig(n_estimators=150, learning_rate=0.05, verbose=-1)

    for split in walk_forward_split(df, initial_train_years=train_years):
        train_df = df.loc[split.train_idx]
        test_df = df.loc[split.test_idx]
        if len(train_df) < 500 or len(test_df) < 50:
            continue

        model_full = LightGBMPlaceClassifier(
            feature_cols=numeric_full, cat_cols=cat_full, config=cfg
        )
        model_base = LightGBMPlaceClassifier(
            feature_cols=numeric_base, cat_cols=cat_base, config=cfg
        )
        model_full.fit(train_df, target_col="win_flag")
        model_base.fit(train_df, target_col="win_flag")

        test = test_df.copy()
        test["p_full"] = model_full.predict_proba(test_df)
        test["p_baseline"] = model_base.predict_proba(test_df)
        test["p_residual"] = test["p_full"] - test["p_baseline"]
        test = rank_by_ev(test, probability_col="p_full", odds_col="事前単勝オッズ")

        for _, row in test.iterrows():
            rows.append(
                {
                    "race_id": row["race_id"],
                    "entry_id": row.get("entry_id", ""),
                    "ev": row["ev"],
                    "p_full": row["p_full"],
                    "p_baseline": row["p_baseline"],
                    "p_residual": row["p_residual"],
                    "事前単勝オッズ": row["事前単勝オッズ"],
                    "確定単勝オッズ": row["確定単勝オッズ"],
                    "着順": row["着順"],
                    "win_flag": row["win_flag"],
                    "jockey_tier": row.get("jockey_tier", "unknown"),
                    "jockey_prior_year_rank": row.get("jockey_prior_year_rank"),
                    "騎手コード": row.get("騎手コード", ""),
                    "test_year": split.test_year,
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_roi_ci(bet_log: pd.DataFrame, n_boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    if len(bet_log) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    stakes = bet_log["stake"].astype(float).to_numpy()
    payouts = bet_log["payout"].astype(float).to_numpy()
    n = len(bet_log)
    rois = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        s = stakes[idx].sum()
        rois[i] = payouts[idx].sum() / s if s > 0 else 0.0
    return float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))


def _metrics_top1_ev(pred_df: pd.DataFrame) -> tuple[MetricsResult, pd.DataFrame]:
    res = run_backtest(
        pred_df,
        strategy=TopNByEvStrategy(n=1, min_ev=1.0),
        odds_col="確定単勝オッズ",
        finish_col="着順",
        stake_per_bet=100.0,
    )
    return res.metrics, res.bet_log


def _tier_roi_results(pred_df: pd.DataFrame) -> list[TierRoiResult]:
    strategy = TopNByEvStrategy(n=1, min_ev=1.0)
    results: list[TierRoiResult] = []
    for tier in ["top", "mid", "other", "unknown"]:
        sub = pred_df[pred_df["jockey_tier"] == tier]
        if len(sub) == 0:
            continue
        res = run_backtest(
            sub,
            strategy=strategy,
            odds_col="確定単勝オッズ",
            finish_col="着順",
            stake_per_bet=100.0,
        )
        lo, hi = _bootstrap_roi_ci(res.bet_log)
        results.append(TierRoiResult(tier=tier, metrics=res.metrics, roi_ci_low=lo, roi_ci_high=hi))
    return results


def _favorite_longshot_table(df: pd.DataFrame) -> pd.DataFrame:
    """10時オッズ人気順位別: 暗黙勝率 vs 実勝率."""
    d = df.copy()
    d["事前人気順"] = d.groupby("race_id")["事前単勝オッズ"].rank(method="min", ascending=True)
    d["implied_p"] = (1.0 - TAKE_RATE) / d["事前単勝オッズ"].clip(lower=1.0)
    d["pop_bucket"] = d["事前人気順"].clip(upper=18).astype(int)

    agg = (
        d.groupby("pop_bucket", as_index=False)
        .agg(
            n=("win_flag", "count"),
            actual_win_rate=("win_flag", "mean"),
            mean_implied_p=("implied_p", "mean"),
            mean_odds=("事前単勝オッズ", "mean"),
        )
        .sort_values("pop_bucket")
    )

    def _flat_roi(g: pd.DataFrame) -> float:
        stake = len(g) * 100.0
        payout = (g.loc[g["win_flag"] == 1, "確定単勝オッズ"].astype(float) * 100.0).sum()
        return float(payout / stake) if stake > 0 else 0.0

    roi_map = d.groupby("pop_bucket").apply(_flat_roi, include_groups=False)
    agg["roi_flat_bet"] = agg["pop_bucket"].map(roi_map)
    agg["bias"] = agg["actual_win_rate"] - agg["mean_implied_p"]
    return agg


def _residual_ev_analysis(pred_df: pd.DataFrame) -> pd.DataFrame:
    """p_residual 符号 × jockey_tier 別の top1 EV>=1.0 ROI."""
    strategy = TopNByEvStrategy(n=1, min_ev=1.0)
    rows: list[dict[str, object]] = []
    thresholds = [
        ("p_full>p_base", pred_df["p_residual"] > 0.001),
        ("p_full<p_base", pred_df["p_residual"] < -0.001),
        ("p_full~=p_base", pred_df["p_residual"].abs() <= 0.001),
    ]
    for tier in ["top", "mid", "other"]:
        tier_df = pred_df[pred_df["jockey_tier"] == tier]
        for label, mask in thresholds:
            sub = tier_df[mask]
            if len(sub) == 0:
                rows.append(
                    {
                        "jockey_tier": tier,
                        "residual_sign": label,
                        "n_rows": 0,
                        "n_bets": 0,
                        "hit_rate": 0.0,
                        "roi": 0.0,
                    }
                )
                continue
            m = run_backtest(
                sub,
                strategy=strategy,
                odds_col="確定単勝オッズ",
                finish_col="着順",
                stake_per_bet=100.0,
            ).metrics
            rows.append(
                {
                    "jockey_tier": tier,
                    "residual_sign": label,
                    "n_rows": len(sub),
                    "n_bets": m.n_bets,
                    "hit_rate": m.hit_rate,
                    "roi": m.roi,
                }
            )
    return pd.DataFrame(rows)


def _calibration_by_tier(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Brier score (win) by jockey tier on all test rows."""
    rows: list[dict[str, object]] = []
    for tier in ["top", "mid", "other"]:
        sub = pred_df[pred_df["jockey_tier"] == tier]
        if len(sub) == 0:
            continue
        y = sub["win_flag"].astype(float).to_numpy()
        p = sub["p_full"].astype(float).clip(0, 1).to_numpy()
        brier = float(np.mean((p - y) ** 2))
        rows.append({"jockey_tier": tier, "n": len(sub), "brier": brier, "mean_p": float(p.mean())})
    return pd.DataFrame(rows)


def _print_tier_table(title: str, results: list[TierRoiResult]) -> None:
    table = Table(title=title, header_style="bold cyan")
    table.add_column("騎手tier")
    table.add_column("賭け数", justify="right")
    table.add_column("的中率", justify="right")
    table.add_column("ROI", justify="right")
    table.add_column("95%CI", justify="right")
    for r in results:
        m = r.metrics
        color = "green" if m.roi >= 1.0 else "red"
        table.add_row(
            r.tier,
            f"{m.n_bets:,}",
            f"{m.hit_rate:.1%}",
            f"[{color}]{m.roi:.3f}[/{color}]",
            f"[{r.roi_ci_low:.3f}, {r.roi_ci_high:.3f}]",
        )
    console.print(table)


def _save_charts(
    fl_table: pd.DataFrame,
    tier_results: list[TierRoiResult],
    out_dir: Path,
    ts: str,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    try:
        import japanize_matplotlib  # noqa: F401
    except ImportError:
        pass

    # A: favorite-longshot bias
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fl_table["pop_bucket"], fl_table["actual_win_rate"], "o-", label="実勝率")
    ax.plot(fl_table["pop_bucket"], fl_table["mean_implied_p"], "s--", label="暗黙勝率 (10時)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("事前人気順 (10時オッズ)")
    ax.set_ylabel("勝率")
    ax.set_title("人気-長穴バイアス: 実勝率 vs 暗黙勝率")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / f"jockey_bias_favorite_longshot_{ts}.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    paths.append(str(p1))

    # B: tier ROI
    if tier_results:
        fig, ax = plt.subplots(figsize=(6, 4))
        tiers = [r.tier for r in tier_results]
        rois = [r.metrics.roi for r in tier_results]
        errs_lo = [r.metrics.roi - r.roi_ci_low for r in tier_results]
        errs_hi = [r.roi_ci_high - r.metrics.roi for r in tier_results]
        x = np.arange(len(tiers))
        ax.bar(x, rois, yerr=[errs_lo, errs_hi], capsize=4, color=["#e74c3c", "#f39c12", "#3498db", "#95a5a6"][: len(tiers)])
        ax.axhline(1.0, color="green", linestyle="--", linewidth=0.8, label="損益分岐")
        ax.set_xticks(x)
        ax.set_xticklabels(tiers)
        ax.set_ylabel("ROI (top1 EV>=1.0)")
        ax.set_title("騎手tier別 ROI (前年リーディング)")
        ax.legend()
        fig.tight_layout()
        p2 = out_dir / f"jockey_bias_tier_roi_{ts}.png"
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        paths.append(str(p2))

    return paths


def _write_markdown_report(report: dict[str, object], path: Path) -> None:
    lines = [
        "# ナッツ式 EV: 騎手話題性バイアス検証",
        "",
        f"- **生成:** {report['generated_at']}",
        f"- **期間:** {report['years'][0]}–{report['years'][-1]} ({len(report['years'])}年)",
        f"- **行数:** {report['n_rows']:,}",
        f"- **train_years:** {report['train_years']}",
        "",
        "## 全体 (top1 EV>=1.0)",
        "",
        f"- ROI: **{report['overall_top1_ev']['roi']:.3f}**",
        f"- 賭け数: {report['overall_top1_ev']['n_bets']:,}",
        f"- 的中率: {report['overall_top1_ev']['hit_rate']:.1%}",
        "",
        "## A. 人気-長穴バイアス (1–10番人気)",
        "",
        "| 人気 | n | 実勝率 | 暗黙勝率 | bias | flat ROI |",
        "|------|---|--------|----------|------|----------|",
    ]
    for row in report["favorite_longshot"]:
        if row["pop_bucket"] > 10:
            continue
        lines.append(
            f"| {row['pop_bucket']} | {row['n']:,} | {row['actual_win_rate']:.1%} | "
            f"{row['mean_implied_p']:.1%} | {row['bias']:+.1%} | {row['roi_flat_bet']:.3f} |"
        )
    lines.extend(["", "## B. 騎手tier別 ROI (前年リーディング)", ""])
    lines.append("| tier | 賭け数 | 的中率 | ROI | 95%CI |")
    lines.append("|------|--------|--------|-----|-------|")
    for row in report["tier_roi"]:
        ci = row["roi_ci_95"]
        lines.append(
            f"| {row['tier']} | {row['n_bets']:,} | {row['hit_rate']:.1%} | "
            f"**{row['roi']:.3f}** | [{ci[0]:.3f}, {ci[1]:.3f}] |"
        )
    lines.extend(["", "## C. 残差 EV (p_full - p_baseline)", ""])
    if report["residual_ev"]:
        lines.append("| tier | 符号 | 行数 | 賭け数 | 的中率 | ROI |")
        lines.append("|------|------|------|--------|--------|-----|")
        for row in report["residual_ev"]:
            lines.append(
                f"| {row['jockey_tier']} | {row['residual_sign']} | {row.get('n_rows', 0):,} | "
                f"{row['n_bets']:,} | {row['hit_rate']:.1%} | {row['roi']:.3f} |"
            )
    lines.extend(["", "## 解釈メモ", "", str(report["interpretation_note"]), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    start_year: int,
    end_year: int,
    dataset_dir: Path,
    results_dir: Path,
    train_years: int,
) -> None:
    sed_files = [
        dataset_dir / f"SED_{y}.csv"
        for y in range(start_year, end_year + 1)
        if (dataset_dir / f"SED_{y}.csv").exists()
    ]
    if not sed_files:
        raise FileNotFoundError(f"SED CSV なし: {dataset_dir}")

    console.print(f"[bold]読み込み[/bold] {len(sed_files)} 年分...")
    df = _prepare_df(load_sed_csvs(sed_files, turf_only=True))
    train_years = _resolve_train_years(df, train_years)

    numeric_full, cat_full = get_default_feature_cols(df)
    numeric_base, cat_base = exclude_jockey_trainer_features(numeric_full, cat_full)
    assert_no_post_race_features(numeric_full + cat_full)
    assert_no_post_race_features(numeric_base + cat_base)

    console.print(
        f"  {len(df):,} 行 / full {len(numeric_full)}+{len(cat_full)} "
        f"/ baseline {len(numeric_base)}+{len(cat_base)}"
    )

    # ── A: 人気-長穴バイアス ──
    console.print("[bold]A: 人気-長穴バイアス (全行)[/bold]")
    fl_table = _favorite_longshot_table(df)
    fl_show = fl_table[fl_table["pop_bucket"] <= 10].copy()
    table_a = Table(title="人気順別 実勝率 vs 暗黙勝率 (10時)", header_style="bold")
    table_a.add_column("人気")
    table_a.add_column("n", justify="right")
    table_a.add_column("実勝率", justify="right")
    table_a.add_column("暗黙勝率", justify="right")
    table_a.add_column("bias", justify="right")
    table_a.add_column("flat ROI", justify="right")
    for _, row in fl_show.iterrows():
        table_a.add_row(
            str(int(row["pop_bucket"])),
            f"{int(row['n']):,}",
            f"{row['actual_win_rate']:.1%}",
            f"{row['mean_implied_p']:.1%}",
            f"{row['bias']:+.1%}",
            f"{row['roi_flat_bet']:.3f}",
        )
    console.print(table_a)

    # ── B/C: walk-forward dual model ──
    console.print("[bold]Walk-forward (full + baseline)...[/bold]")
    pred = _walk_forward_dual(df, numeric_full, cat_full, numeric_base, cat_base, train_years)

    overall_m, _ = _metrics_top1_ev(pred)
    console.print(f"  全体 top1 EV>=1.0: ROI {overall_m.roi:.3f} / n={overall_m.n_bets:,}")

    console.print("[bold]B: 騎手tier別 ROI (top1 EV>=1.0)[/bold]")
    tier_results = _tier_roi_results(pred)
    _print_tier_table("騎手話題性 proxy (前年リーディング)", tier_results)

    console.print("[bold]C: 残差 EV (p_full - p_baseline)[/bold]")
    residual_df = _residual_ev_analysis(pred)
    if len(residual_df) > 0:
        table_c = Table(header_style="bold")
        for col in ["jockey_tier", "residual_sign", "n_rows", "n_bets", "hit_rate", "roi"]:
            table_c.add_column(col)
        for _, row in residual_df.iterrows():
            table_c.add_row(
                str(row["jockey_tier"]),
                str(row["residual_sign"]),
                f"{int(row['n_rows']):,}",
                f"{int(row['n_bets']):,}",
                f"{row['hit_rate']:.1%}",
                f"{row['roi']:.3f}",
            )
        console.print(table_c)

    cal_df = _calibration_by_tier(pred)
    console.print("[dim]Brier (p_full):[/dim]")
    for _, row in cal_df.iterrows():
        console.print(f"  {row['jockey_tier']}: {row['brier']:.4f} (n={int(row['n']):,})")

    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    chart_paths = _save_charts(fl_table, tier_results, results_dir, ts)

    def _pack_tier(r: TierRoiResult) -> dict[str, object]:
        m = r.metrics
        return {
            "tier": r.tier,
            "n_bets": m.n_bets,
            "hit_rate": round(m.hit_rate, 4),
            "roi": round(m.roi, 4),
            "roi_ci_95": [round(r.roi_ci_low, 4), round(r.roi_ci_high, 4)],
            "profit": round(m.profit, 0),
        }

    report = {
        "generated_at": ts,
        "method": "nuts_ev_jockey_bias_v1",
        "years": list(range(start_year, end_year + 1)),
        "n_rows": len(df),
        "train_years": train_years,
        "take_rate_assumed": TAKE_RATE,
        "overall_top1_ev": {
            "n_bets": overall_m.n_bets,
            "roi": round(overall_m.roi, 4),
            "hit_rate": round(overall_m.hit_rate, 4),
        },
        "favorite_longshot": fl_table.to_dict(orient="records"),
        "tier_roi": [_pack_tier(r) for r in tier_results],
        "residual_ev": residual_df.to_dict(orient="records"),
        "calibration_brier": cal_df.to_dict(orient="records"),
        "charts": chart_paths,
        "interpretation_note": (
            "因果証明ではなく相関的示唆。騎手tierは前年リーディング順位のproxy。"
            "other tier で ROI>top tier なら話題性過剰人気の示唆。"
        ),
    }
    out_json = results_dir / f"nuts_ev_jockey_bias_{ts}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = results_dir / f"nuts_ev_jockey_bias_{ts}.md"
    _write_markdown_report(report, out_md)
    console.print(f"\n[green]保存:[/green] {out_json}")
    console.print(f"[green]保存:[/green] {out_md}")
    for p in chart_paths:
        console.print(f"  [dim]chart:[/dim] {p}")


def main() -> None:
    p = argparse.ArgumentParser(description="ナッツ式 EV: 騎手話題性バイアス検証")
    p.add_argument("--dataset-dir", default="export/dataset")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--start-year", type=int, default=2010)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--train-years", type=int, default=3)
    args = p.parse_args()
    run(args.start_year, args.end_year, Path(args.dataset_dir), Path(args.results_dir), args.train_years)


if __name__ == "__main__":
    main()
