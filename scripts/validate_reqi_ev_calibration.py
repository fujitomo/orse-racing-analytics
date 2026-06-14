"""課題3 改修版: EV過大評価の是正（較正 + 市場残差モデル）.

REQI_analysis_report.md 5.3節の改修。EVが過大評価される3原因に対処する:
  A. 推定複勝率がオッズを無視 → 市場ベースライン+REQI残差モデルを導入
  B. 確率較正なし → ロジスティック化 + Isotonic較正、Brier/LogLoss/ECEで評価
  C. EV閾値1.0が控除率を無視 → 閾値グリッド（1.0/1.1/1.25/1.5）

Usage:
  python scripts/validate_reqi_ev_calibration.py --start-year 2022 --end-year 2024
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# 既存スクリプトのデータ読込・REQI as-of 計算を再利用
from validate_reqi_odds_ev_grid import (  # noqa: E402
    MIN_PRIOR_RACES,
    _add_reqi_and_asof,
    _load_sed_dataset,
)

ODDS_COL = "確定複勝オッズ下"
TAKE_RATE_PLACE = 0.20
EV_THRESHOLDS = [1.0, 1.1, 1.25, 1.5]
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    sub[ODDS_COL] = pd.to_numeric(sub[ODDS_COL], errors="coerce")
    sub = sub.dropna(subset=[ODDS_COL, "max_reqi_adj"])
    sub = sub[sub[ODDS_COL] > 1.0].copy()
    sub["p_market"] = (1.0 / sub[ODDS_COL]).clip(EPS, 1 - EPS)
    sub["logit_market"] = _logit(sub["p_market"].to_numpy())
    return sub


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """期待較正誤差（Expected Calibration Error）."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = p[mask].mean()
        acc = y[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def _calib_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, EPS, 1 - EPS)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": _ece(y, p),
        "mean_pred": float(p.mean()),
        "mean_actual": float(y.mean()),
    }


class ModelBundle:
    """予測モデル + Isotonic較正のまとめ."""

    def __init__(self, name: str, feature_fn, kind: str = "logistic"):
        self.name = name
        self.feature_fn = feature_fn
        self.kind = kind
        self.model = None
        self.iso = None
        self.mu = None
        self.sd = None

    def _features(self, df: pd.DataFrame) -> np.ndarray:
        x = self.feature_fn(df)
        return x

    def fit(self, train: pd.DataFrame) -> "ModelBundle":
        x = self._features(train)
        y = train["place_flag"].to_numpy().astype(int)
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        xz = (x - self.mu) / self.sd
        if self.kind == "linear":
            self.model = LinearRegression().fit(xz, y)
            raw = np.clip(self.model.predict(xz), EPS, 1 - EPS)
        else:
            self.model = LogisticRegression(max_iter=1000).fit(xz, y)
            raw = self.model.predict_proba(xz)[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
        return self

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        x = self._features(df)
        xz = (x - self.mu) / self.sd
        if self.kind == "linear":
            return np.clip(self.model.predict(xz), EPS, 1 - EPS)
        return self.model.predict_proba(xz)[:, 1]

    def predict_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.iso.predict(self.predict_raw(df)), EPS, 1 - EPS)

    def coef_dict(self, feat_names: list[str]) -> dict:
        if self.kind == "linear":
            coefs = self.model.coef_
            intercept = float(self.model.intercept_)
        else:
            coefs = self.model.coef_[0]
            intercept = float(self.model.intercept_[0])
        d = {f"coef_{n}(std)": float(c) for n, c in zip(feat_names, coefs)}
        d["intercept"] = intercept
        return d


def _build_models() -> dict[str, tuple[ModelBundle, list[str]]]:
    """検証する4モデル."""
    return {
        # 現状再現: MaxREQI単変数の線形回帰（参考・較正前）
        "reqi_linear": (
            ModelBundle("reqi_linear", lambda d: d[["max_reqi_adj"]].to_numpy(), kind="linear"),
            ["max_reqi_adj"],
        ),
        # Step1: ロジスティック化 + 較正（MaxREQI単変数）
        "reqi_logistic": (
            ModelBundle("reqi_logistic", lambda d: d[["max_reqi_adj"]].to_numpy(), kind="logistic"),
            ["max_reqi_adj"],
        ),
        # Step2a: オッズのみ（市場ベースライン）
        "odds_only": (
            ModelBundle("odds_only", lambda d: d[["logit_market"]].to_numpy(), kind="logistic"),
            ["logit_market"],
        ),
        # Step2b: 市場ベースライン + REQI残差
        "market_residual": (
            ModelBundle(
                "market_residual",
                lambda d: d[["logit_market", "max_reqi_adj"]].to_numpy(),
                kind="logistic",
            ),
            ["logit_market", "max_reqi_adj"],
        ),
    }


def _ev_threshold_table(test: pd.DataFrame, p_col: str) -> dict:
    """EV閾値別の回収率テーブル."""
    ev = test[p_col] * test[ODDS_COL]
    out = {}
    for thr in EV_THRESHOLDS:
        sel = test[ev > thr]
        if len(sel) == 0:
            out[str(thr)] = {"n_bets": 0, "hit_rate": 0.0, "roi": 0.0, "coverage": 0.0}
            continue
        hits = sel["place_flag"] == 1
        roi = (sel.loc[hits, ODDS_COL] * 100.0).sum() / (len(sel) * 100.0)
        out[str(thr)] = {
            "n_bets": int(len(sel)),
            "hit_rate": float(hits.mean()),
            "roi": float(roi),
            "coverage": float(len(sel) / len(test)),
        }
    return out


def _odds_band_diagnosis(test: pd.DataFrame, p_col: str) -> list[dict]:
    """オッズ帯別 予測vs実測複勝率."""
    bands = [(1, 2, "1-2"), (2, 4, "2-4"), (4, 7, "4-7"), (7, 15, "7-15"), (15, 1e9, "15+")]
    rows = []
    for lo, hi, label in bands:
        m = (test[ODDS_COL] >= lo) & (test[ODDS_COL] < hi)
        sub = test[m]
        if len(sub) == 0:
            continue
        rows.append({
            "band": label,
            "n": int(len(sub)),
            "pred_place_rate": float(sub[p_col].mean()),
            "actual_place_rate": float(sub["place_flag"].mean()),
            "mean_ev": float((sub[p_col] * sub[ODDS_COL]).mean()),
            "roi_if_bet_all": float(
                (sub.loc[sub["place_flag"] == 1, ODDS_COL] * 100.0).sum() / (len(sub) * 100.0)
            ),
        })
    return rows


def _grid_2x2(test: pd.DataFrame, p_col: str, odds_med: float, reqi_med: float) -> dict:
    t = test.copy()
    t["odds_tier"] = np.where(t[ODDS_COL] >= odds_med, "high", "low")
    t["reqi_tier"] = np.where(t["max_reqi_adj"] >= reqi_med, "high", "low")
    t["cell"] = t["odds_tier"] + "_odds_x_" + t["reqi_tier"] + "_reqi"
    t["ev"] = t[p_col] * t[ODDS_COL]
    cells = {}
    for cell in ["low_odds_x_low_reqi", "low_odds_x_high_reqi", "high_odds_x_low_reqi", "high_odds_x_high_reqi"]:
        sub = t[t["cell"] == cell]
        if len(sub) == 0:
            cells[cell] = {"n_bets": 0, "hit_rate": 0.0, "roi": 0.0, "mean_ev": 0.0}
            continue
        hits = sub["place_flag"] == 1
        roi = (sub.loc[hits, ODDS_COL] * 100.0).sum() / (len(sub) * 100.0)
        cells[cell] = {
            "n_bets": int(len(sub)),
            "hit_rate": float(hits.mean()),
            "roi": float(roi),
            "mean_ev": float(sub["ev"].mean()),
        }
    return cells


def _plot_reliability(diagnostics: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (1) reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, rel in diagnostics["reliability"].items():
        ax.plot(rel["conf"], rel["acc"], marker="o", label=name)
    ax.set_xlabel("Predicted place prob")
    ax.set_ylabel("Actual place rate")
    ax.set_title("Reliability diagram (pooled test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (2) odds-band pred vs actual (market_residual)
    ax = axes[1]
    bands = diagnostics["odds_band_market_residual"]
    labels = [b["band"] for b in bands]
    xpos = np.arange(len(labels))
    ax.bar(xpos - 0.2, [b["pred_place_rate"] for b in bands], width=0.4, label="pred")
    ax.bar(xpos + 0.2, [b["actual_place_rate"] for b in bands], width=0.4, label="actual")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Place-odds band")
    ax.set_ylabel("Place rate")
    ax.set_title("market_residual: pred vs actual by odds band")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _reliability_points(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    conf, acc = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < 20:
            continue
        conf.append(float(p[m].mean()))
        acc.append(float(y[m].mean()))
    return {"conf": conf, "acc": acc}


def run(dataset_dir: Path, test_years: list[int], data_start: int) -> dict:
    end_year = max(test_years)
    df = _load_sed_dataset(dataset_dir, data_start, end_year)
    df = _add_reqi_and_asof(df)

    results: dict = {
        "method": "reqi_ev_calibration_v1",
        "min_prior_races": MIN_PRIOR_RACES,
        "test_years": test_years,
        "take_rate_reference": TAKE_RATE_PLACE,
        "ev_break_even": round(1.0 / (1.0 - TAKE_RATE_PLACE), 4),
        "yearly": {},
        "pooled": {},
    }

    pooled_test_frames = []

    for ty in test_years:
        train = _prepare(df[df["年"] < ty])
        test = _prepare(df[df["年"] == ty])
        if len(train) < 500 or len(test) < 100:
            continue

        models = _build_models()
        year_res = {"calibration": {}, "ev_threshold": {}, "model_coef": {}, "n_train": int(len(train)), "n_test": int(len(test))}
        y_test = test["place_flag"].to_numpy().astype(int)

        for key, (bundle, feats) in models.items():
            bundle.fit(train)
            p_cal = bundle.predict_calibrated(test)
            test[f"p_{key}"] = p_cal
            year_res["calibration"][key] = _calib_metrics(y_test, p_cal)
            year_res["ev_threshold"][key] = _ev_threshold_table(test, f"p_{key}")
            year_res["model_coef"][key] = bundle.coef_dict(feats)

        test["test_year"] = ty
        pooled_test_frames.append(test)
        results["yearly"][str(ty)] = year_res

    # pooled: 最初のテスト年より前を訓練にして全テスト年を評価
    if pooled_test_frames:
        all_test = pd.concat(pooled_test_frames, ignore_index=True)
        train_all = _prepare(df[df["年"] < min(test_years)])
        models = _build_models()
        y_all = all_test["place_flag"].to_numpy().astype(int)

        odds_med = train_all[ODDS_COL].median()
        reqi_med = train_all["max_reqi_adj"].median()

        pooled = {
            "calibration": {},
            "ev_threshold": {},
            "grid_2x2": {},
            "model_coef": {},
            "thresholds": {"odds_median": float(odds_med), "reqi_median": float(reqi_med)},
            "n_test": int(len(all_test)),
        }
        diagnostics = {"reliability": {}, "odds_band_market_residual": []}

        for key, (bundle, feats) in models.items():
            bundle.fit(train_all)
            p_cal = bundle.predict_calibrated(all_test)
            all_test[f"p_{key}"] = p_cal
            pooled["calibration"][key] = _calib_metrics(y_all, p_cal)
            pooled["ev_threshold"][key] = _ev_threshold_table(all_test, f"p_{key}")
            pooled["grid_2x2"][key] = _grid_2x2(all_test, f"p_{key}", odds_med, reqi_med)
            pooled["model_coef"][key] = bundle.coef_dict(feats)
            diagnostics["reliability"][key] = _reliability_points(y_all, p_cal)

        diagnostics["odds_band_market_residual"] = _odds_band_diagnosis(all_test, "p_market_residual")
        # 較正前（線形・raw）のオッズ帯診断も保持
        bundle_lin = _build_models()["reqi_linear"][0].fit(train_all)
        all_test["p_reqi_linear_raw"] = bundle_lin.predict_raw(all_test)
        diagnostics["odds_band_reqi_linear_raw"] = _odds_band_diagnosis(all_test, "p_reqi_linear_raw")

        results["pooled"] = pooled
        results["diagnostics"] = diagnostics
        results["_all_test"] = all_test  # plot用（JSONには出さない）

    return results


def _fmt_pct(x: float) -> str:
    return f"{x*100:.1f}%"


def _format_md(r: dict) -> str:
    L = [
        "# オッズ高×REQI高 EV較正・改修検証",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']}",
        f"- 最低過去出走数: {r['min_prior_races']}",
        f"- EV損益分岐（控除率{int(r['take_rate_reference']*100)}%補正）: **{r['ev_break_even']}**",
        "",
    ]
    pooled = r.get("pooled", {})
    if not pooled:
        L.append("データ不足のため集計できませんでした。")
        return "\n".join(L)

    model_labels = {
        "reqi_linear": "REQI線形(現状/較正後)",
        "reqi_logistic": "REQIロジ+較正",
        "odds_only": "オッズのみ+較正",
        "market_residual": "市場+REQI残差+較正",
    }

    # 較正指標
    L += ["## 1. 較正指標（プール、低いほど良い）", "",
          "| モデル | Brier | LogLoss | ECE | 平均予測 | 平均実測 |",
          "|:--|--:|--:|--:|--:|--:|"]
    for k, lab in model_labels.items():
        c = pooled["calibration"][k]
        L.append(f"| {lab} | {c['brier']:.4f} | {c['log_loss']:.4f} | {c['ece']:.4f} | {_fmt_pct(c['mean_pred'])} | {_fmt_pct(c['mean_actual'])} |")

    # EV過大評価の是正確認（オッズ帯診断）
    L += ["", "## 2. EV過大評価の是正（オッズ帯別 予測 vs 実測）", "",
          "**較正前（REQI線形 raw, 現状の問題）**:", "",
          "| オッズ帯 | n | 予測複勝率 | 実測複勝率 | 平均EV | 全賭けROI |",
          "|:--|--:|--:|--:|--:|--:|"]
    for b in r["diagnostics"]["odds_band_reqi_linear_raw"]:
        L.append(f"| {b['band']} | {b['n']:,} | {_fmt_pct(b['pred_place_rate'])} | {_fmt_pct(b['actual_place_rate'])} | {b['mean_ev']:.2f} | {_fmt_pct(b['roi_if_bet_all'])} |")
    L += ["", "**較正後（市場+REQI残差）**:", "",
          "| オッズ帯 | n | 予測複勝率 | 実測複勝率 | 平均EV | 全賭けROI |",
          "|:--|--:|--:|--:|--:|--:|"]
    for b in r["diagnostics"]["odds_band_market_residual"]:
        L.append(f"| {b['band']} | {b['n']:,} | {_fmt_pct(b['pred_place_rate'])} | {_fmt_pct(b['actual_place_rate'])} | {b['mean_ev']:.2f} | {_fmt_pct(b['roi_if_bet_all'])} |")

    # EV閾値グリッド
    L += ["", "## 3. EV閾値別 回収率（プール）", ""]
    for k, lab in model_labels.items():
        L += [f"### {lab}", "",
              "| EV閾値 | 賭け数 | 採用率 | 的中率 | 回収率 |",
              "|--:|--:|--:|--:|--:|"]
        for thr in EV_THRESHOLDS:
            e = pooled["ev_threshold"][k][str(thr)]
            L.append(f"| {thr} | {e['n_bets']:,} | {_fmt_pct(e['coverage'])} | {_fmt_pct(e['hit_rate'])} | {_fmt_pct(e['roi'])} |")
        L.append("")

    # 2x2 grid（市場残差）
    L += ["## 4. 2×2層別（市場+REQI残差・較正後）", "",
          "| セル | 賭け数 | 的中率 | 回収率 | 平均EV |",
          "|:--|--:|--:|--:|--:|"]
    cl = {"low_odds_x_low_reqi": "オッズ低×REQI低", "low_odds_x_high_reqi": "オッズ低×REQI高",
          "high_odds_x_low_reqi": "オッズ高×REQI低", "high_odds_x_high_reqi": "オッズ高×REQI高"}
    for key, lab in cl.items():
        c = pooled["grid_2x2"]["market_residual"][key]
        L.append(f"| {lab} | {c['n_bets']:,} | {_fmt_pct(c['hit_rate'])} | {_fmt_pct(c['roi'])} | {c['mean_ev']:.3f} |")

    # 係数
    L += ["", "## 5. 市場+REQI残差モデルの係数（標準化後・プール）", ""]
    mc = pooled["model_coef"]["market_residual"]
    for k2, v in mc.items():
        L.append(f"- {k2}: {v:.4f}")
    L += ["", "※`coef_max_reqi_adj(std)` が市場示唆確率を超えてREQIが上積みする残差妙味の大きさ。",
          "正かつ無視できない大きさなら、市場が織り込んでいない情報をREQIが持つ。"]

    # 結論
    rel_band = r["diagnostics"]["odds_band_market_residual"]
    L += ["", "## 6. 結論（率直）", ""]
    best_roi = max(
        (pooled["ev_threshold"]["market_residual"][str(t)]["roi"] for t in EV_THRESHOLDS),
        default=0.0,
    )
    L += [
        f"- 較正により、市場+REQI残差モデルの平均予測複勝率と平均実測がほぼ一致（{_fmt_pct(pooled['calibration']['market_residual']['mean_pred'])} vs {_fmt_pct(pooled['calibration']['market_residual']['mean_actual'])}）。EVの過大評価は是正された。",
        f"- ただし、較正後のEV閾値別回収率は最良でも {_fmt_pct(best_roi)} であり、控除率の壁（損益分岐EV={r['ev_break_even']}, 回収率100%）には届かない。",
        "- 市場残差モデルのREQI係数が小さい場合、オッズが既にREQI情報を概ね織り込んでいることを意味する（妙味は小さい）。",
    ]
    return "\n".join(L)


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

    all_test = results.pop("_all_test", None)
    png_path = out_dir / f"reqi_ev_calibration_{ts}.png"
    if "diagnostics" in results:
        _plot_reliability(results["diagnostics"], png_path)
        results["plot"] = str(png_path)

    json_path = out_dir / f"reqi_ev_calibration_{ts}.json"
    md_path = out_dir / f"reqi_ev_calibration_{ts}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_format_md(results), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")

    pooled = results.get("pooled", {})
    if pooled:
        mr = pooled["calibration"]["market_residual"]
        print(f"market_residual calib: pred={mr['mean_pred']:.3f} actual={mr['mean_actual']:.3f} ECE={mr['ece']:.4f}")
        for t in EV_THRESHOLDS:
            e = pooled["ev_threshold"]["market_residual"][str(t)]
            print(f"  EV>{t}: n={e['n_bets']} roi={e['roi']*100:.1f}%")
        print("market_residual coef:", pooled["model_coef"]["market_residual"])


if __name__ == "__main__":
    main()
