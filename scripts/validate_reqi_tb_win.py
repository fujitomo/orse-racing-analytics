"""課題4 拡張: 単勝EVでのTB補正REQI検証 + オッズ有無の比較.

5.5節（複勝）では控除率と低分散で妙味馬がほぼ出なかった。配当分散の大きい
単勝で、TB補正REQIが妙味（EV>1.0）を生むかを検証する。

同時に、ユーザ問「REQIはオッズを含めずに出した方がよいか」に答えるため、
  - オッズ抜き（純粋能力ランキング）
  - オッズ込み（市場に対する妙味）
の両系統を並べて評価する。

Usage:
  python scripts/validate_reqi_tb_win.py --start-year 2022 --end-year 2024
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate_reqi_odds_ev_grid import (  # noqa: E402
    MIN_PRIOR_RACES,
    _add_reqi_and_asof,
    _load_sed_dataset,
)
from validate_reqi_tb import add_tb_asof, compute_track_bias  # noqa: E402

WIN_ODDS = "確定単勝オッズ"
EV_THRESHOLDS = [1.0, 1.1, 1.25, 1.5, 2.0]
EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _prepare_win(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    sub[WIN_ODDS] = pd.to_numeric(sub[WIN_ODDS], errors="coerce")
    sub["fin"] = pd.to_numeric(sub["着順"], errors="coerce")
    sub = sub.dropna(subset=[WIN_ODDS, "max_reqi_adj", "fin"])
    sub = sub[sub[WIN_ODDS] > 1.0].copy()
    sub["win_flag"] = (sub["fin"] == 1).astype(int)
    sub["p_market"] = (1.0 / sub[WIN_ODDS]).clip(EPS, 1 - EPS)
    sub["logit_market"] = _logit(sub["p_market"].to_numpy())
    sub["tb_merit_asof"] = sub["tb_merit_asof"].fillna(0.0)
    return sub


def _ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e, n = 0.0, len(y)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(e)


def _fit_predict(train, test, feats):
    x_tr = train[feats].to_numpy()
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd[sd == 0] = 1.0
    y_tr = train["win_flag"].to_numpy().astype(int)
    m = LogisticRegression(max_iter=1000).fit((x_tr - mu) / sd, y_tr)
    raw_tr = m.predict_proba((x_tr - mu) / sd)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_tr, y_tr)
    raw_te = m.predict_proba((test[feats].to_numpy() - mu) / sd)[:, 1]
    p = np.clip(iso.predict(raw_te), EPS, 1 - EPS)
    coef = {f"coef_{n}": float(c) for n, c in zip(feats, m.coef_[0])}
    coef["intercept"] = float(m.intercept_[0])
    return p, coef


def _ev_table(test, p_col):
    ev = test[p_col] * test[WIN_ODDS]
    out = {}
    for thr in EV_THRESHOLDS:
        sel = test[ev > thr]
        if len(sel) == 0:
            out[str(thr)] = {"n_bets": 0, "hit_rate": 0.0, "roi": 0.0, "coverage": 0.0}
            continue
        win = sel["win_flag"] == 1
        roi = (sel.loc[win, WIN_ODDS] * 100.0).sum() / (len(sel) * 100.0)
        out[str(thr)] = {
            "n_bets": int(len(sel)),
            "hit_rate": float(win.mean()),
            "roi": float(roi),
            "coverage": float(len(sel) / len(test)),
        }
    return out


def run(dataset_dir: Path, test_years, data_start):
    df = _load_sed_dataset(dataset_dir, data_start, max(test_years))
    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)

    train_all = _prepare_win(df[df["年"] < min(test_years)])
    frames = [_prepare_win(df[df["年"] == ty]) for ty in test_years]
    all_test = pd.concat([f for f in frames if len(f) > 0], ignore_index=True)

    # オッズ抜き(純粋能力) と オッズ込み(妙味) の両系統
    models = {
        # --- オッズ抜き ---
        "reqi_only": ["max_reqi_adj"],
        "tb_only": ["tb_merit_asof"],
        "reqi_tb": ["max_reqi_adj", "tb_merit_asof"],
        # --- オッズ込み ---
        "odds_only": ["logit_market"],
        "odds_reqi": ["logit_market", "max_reqi_adj"],
        "odds_reqi_tb": ["logit_market", "max_reqi_adj", "tb_merit_asof"],
    }

    y = all_test["win_flag"].to_numpy().astype(int)
    pooled = {"calibration": {}, "ev_threshold": {}, "model_coef": {},
              "n_test": int(len(all_test)), "win_base_rate": float(y.mean())}
    for name, feats in models.items():
        p, coef = _fit_predict(train_all, all_test, feats)
        all_test[f"p_{name}"] = p
        pooled["calibration"][name] = {
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": _ece(y, p),
        }
        pooled["ev_threshold"][name] = _ev_table(all_test, f"p_{name}")
        pooled["model_coef"][name] = coef

    # 全賭けROI（ベースライン: 何も選抜しない単勝総流し）
    win = all_test["win_flag"] == 1
    base_roi = float((all_test.loc[win, WIN_ODDS] * 100.0).sum() / (len(all_test) * 100.0))

    # 純粋能力の相関（オッズ抜き）
    corr_reqi = float(np.corrcoef(all_test["max_reqi_adj"], all_test["win_flag"])[0, 1])
    corr_tb = float(np.corrcoef(all_test["tb_merit_asof"], all_test["win_flag"])[0, 1])

    return {
        "method": "reqi_tb_win_v1",
        "test_years": test_years,
        "min_prior_races": MIN_PRIOR_RACES,
        "base_roi_bet_all": base_roi,
        "corr_reqi_win": corr_reqi,
        "corr_tb_win": corr_tb,
        "pooled": pooled,
    }


def _pct(x):
    return f"{x*100:.1f}%"


def _format_md(r):
    p = r["pooled"]
    labels = {
        "reqi_only": "REQIのみ(オッズ抜)", "tb_only": "TBのみ(オッズ抜)", "reqi_tb": "REQI+TB(オッズ抜)",
        "odds_only": "オッズのみ", "odds_reqi": "オッズ+REQI", "odds_reqi_tb": "オッズ+REQI+TB",
    }
    L = [
        "# 単勝EVでのTB補正REQI検証（オッズ有無の比較）",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']} / 最低過去出走数: {r['min_prior_races']}",
        f"- 単勝勝率ベース: {_pct(p['win_base_rate'])} / 単勝総流しROI: {_pct(r['base_roi_bet_all'])}",
        "",
        "## 純粋能力（オッズ抜き）と単勝の相関",
        "",
        f"- max_reqi_adj × win_flag: **{r['corr_reqi_win']:.4f}**",
        f"- tb_merit_asof × win_flag: **{r['corr_tb_win']:.4f}**",
        "",
        "## 較正指標（Brier 低いほど良い）",
        "",
        "| モデル | Brier | LogLoss | ECE |",
        "|:--|--:|--:|--:|",
    ]
    for k, lab in labels.items():
        c = p["calibration"][k]
        L.append(f"| {lab} | {c['brier']:.5f} | {c['log_loss']:.5f} | {c['ece']:.4f} |")

    L += ["", "## EV閾値別 回収率（単勝）", ""]
    for k, lab in labels.items():
        L += [f"### {lab}", "",
              "| EV閾値 | 賭け数 | 採用率 | 的中率 | 回収率 |",
              "|--:|--:|--:|--:|--:|"]
        for thr in EV_THRESHOLDS:
            e = p["ev_threshold"][k][str(thr)]
            L.append(f"| {thr} | {e['n_bets']:,} | {_pct(e['coverage'])} | {_pct(e['hit_rate'])} | {_pct(e['roi'])} |")
        L.append("")

    L += ["## 主要モデルの係数（標準化後）", ""]
    for k in ["odds_reqi_tb"]:
        L.append(f"**{labels[k]}**:")
        for kk, vv in p["model_coef"][k].items():
            L.append(f"- {kk}: {vv:.5f}")

    # 結論
    best = {}
    for k in labels:
        rois = [p["ev_threshold"][k][str(t)]["roi"] for t in EV_THRESHOLDS
                if p["ev_threshold"][k][str(t)]["n_bets"] >= 30]
        best[k] = max(rois) if rois else 0.0
    L += [
        "",
        "## 結論（率直）",
        "",
        f"- 単勝総流しROI（無選抜）= {_pct(r['base_roi_bet_all'])}。これが基準線。",
        f"- オッズ+REQI+TB のEV選抜で n≥30 を満たす最良回収率 = {_pct(best['odds_reqi_tb'])}。",
        f"- オッズのみの最良 = {_pct(best['odds_only'])}。TB追加の上積み = {(best['odds_reqi_tb']-best['odds_only'])*100:+.1f}pt。",
        "- 回収率100%超なら妙味あり、未満なら控除率を越えられていない。",
    ]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="export/dataset")
    ap.add_argument("--start-year", type=int, default=2022)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--data-start", type=int, default=2010)
    ap.add_argument("--output-dir", default="results")
    a = ap.parse_args()

    tys = list(range(a.start_year, a.end_year + 1))
    res = run(Path(a.dataset_dir), tys, a.data_start)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    res["timestamp"] = ts
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"reqi_tb_win_{ts}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"reqi_tb_win_{ts}.md").write_text(_format_md(res), encoding="utf-8")
    print(f"Wrote results/reqi_tb_win_{ts}.json / .md")
    print("base bet-all ROI:", round(res["base_roi_bet_all"] * 100, 1), "%")
    print("corr reqi/tb vs win:", round(res["corr_reqi_win"], 4), round(res["corr_tb_win"], 4))
    pe = res["pooled"]["ev_threshold"]
    for k in ["odds_only", "odds_reqi_tb", "reqi_tb"]:
        line = " ".join(
            f"EV>{t}:n={pe[k][str(t)]['n_bets']},roi={pe[k][str(t)]['roi']*100:.0f}%"
            for t in EV_THRESHOLDS
        )
        print(f"  {k}: {line}")


if __name__ == "__main__":
    main()
