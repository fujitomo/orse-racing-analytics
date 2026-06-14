"""『競馬の教科書』の主張「芝オープンクラス限定」を検証.

5.3-5.6節は全芝レース（約90%が条件戦）で検証していた。本書は能力比較・TBが
効くのはオープンクラスだけと主張する。そこでレースのgrade_levelで絞り、
REQI/TBの残差価値・EV・回収率がクラスで改善するかを単勝・複勝で再検証する。

grade_level: G1=9,G2=4,G3=3,L=2,特別=1,条件戦=0
  - thr>=1: 特別以上（広めのオープン系）
  - thr>=3: 重賞（G3以上）

Usage:
  python scripts/validate_reqi_openclass.py --start-year 2022 --end-year 2024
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

EV_THRESHOLDS = [1.0, 1.1, 1.25, 1.5]
EPS = 1e-6
GRADE_THRESHOLDS = {"特別以上(>=1)": 1.0, "重賞G3以上(>=3)": 3.0}
TICKETS = {
    "place": {"odds": "確定複勝オッズ下", "flag": "place_flag"},
    "win": {"odds": "確定単勝オッズ", "flag": "win_flag"},
}


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _prepare(df, ticket):
    odds_col = TICKETS[ticket]["odds"]
    sub = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    sub[odds_col] = pd.to_numeric(sub[odds_col], errors="coerce")
    sub["fin"] = pd.to_numeric(sub["着順"], errors="coerce")
    sub = sub.dropna(subset=[odds_col, "max_reqi_adj", "fin"])
    sub = sub[sub[odds_col] > 1.0].copy()
    sub["place_flag"] = (sub["fin"] <= 3).astype(int)
    sub["win_flag"] = (sub["fin"] == 1).astype(int)
    sub["p_market"] = (1.0 / sub[odds_col]).clip(EPS, 1 - EPS)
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


def _fit_predict(train, test, feats, flag):
    x_tr = train[feats].to_numpy()
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd[sd == 0] = 1.0
    y_tr = train[flag].to_numpy().astype(int)
    if y_tr.sum() < 10 or (len(y_tr) - y_tr.sum()) < 10:
        return None, None
    m = LogisticRegression(max_iter=1000).fit((x_tr - mu) / sd, y_tr)
    raw_tr = m.predict_proba((x_tr - mu) / sd)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_tr, y_tr)
    raw_te = m.predict_proba((test[feats].to_numpy() - mu) / sd)[:, 1]
    p = np.clip(iso.predict(raw_te), EPS, 1 - EPS)
    coef = {f"coef_{n}": float(c) for n, c in zip(feats, m.coef_[0])}
    coef["intercept"] = float(m.intercept_[0])
    return p, coef


def _bootstrap_roi_ci(sel, odds_col, flag, n=1000, seed=42):
    if len(sel) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    pay = (sel[flag].to_numpy() * sel[odds_col].to_numpy())
    k = len(pay)
    arr = np.empty(n)
    for i in range(n):
        arr[i] = pay[rng.integers(0, k, k)].mean()
    return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))


def _ev_table(test, p_col, odds_col, flag, with_ci=False):
    ev = test[p_col] * test[odds_col]
    out = {}
    for thr in EV_THRESHOLDS:
        sel = test[ev > thr]
        if len(sel) == 0:
            out[str(thr)] = {"n_bets": 0, "hit_rate": 0.0, "roi": 0.0}
            continue
        hit = sel[flag] == 1
        roi = (sel.loc[hit, odds_col] * 100.0).sum() / (len(sel) * 100.0)
        rec = {"n_bets": int(len(sel)), "hit_rate": float(hit.mean()), "roi": float(roi)}
        if with_ci and thr == 1.0:
            lo, hi = _bootstrap_roi_ci(sel, odds_col, flag)
            rec["roi_ci95"] = [lo, hi]
        out[str(thr)] = rec
    return out


def _run_ticket(train, test, ticket):
    odds_col = TICKETS[ticket]["odds"]
    flag = TICKETS[ticket]["flag"]
    models = {
        "odds_only": ["logit_market"],
        "odds_reqi": ["logit_market", "max_reqi_adj"],
        "odds_reqi_tb": ["logit_market", "max_reqi_adj", "tb_merit_asof"],
    }
    y = test[flag].to_numpy().astype(int)
    hit_all = test[flag] == 1
    base_roi = float((test.loc[hit_all, odds_col] * 100.0).sum() / (len(test) * 100.0))
    res = {
        "n_train": int(len(train)), "n_test": int(len(test)),
        "base_rate": float(y.mean()), "base_roi_bet_all": base_roi,
        "calibration": {}, "model_coef": {}, "ev_threshold": {},
    }
    for name, feats in models.items():
        p, coef = _fit_predict(train, test, feats, flag)
        if p is None:
            continue
        test[f"p_{name}"] = p
        res["calibration"][name] = {
            "brier": float(brier_score_loss(y, p)),
            "ece": _ece(y, p),
        }
        res["model_coef"][name] = coef
        res["ev_threshold"][name] = _ev_table(test, f"p_{name}", odds_col, flag, with_ci=True)
    # 単勝は大穴分散が大きく総流しROIが理論上限を超えるため信頼不可の注記
    res["variance_warning"] = bool(base_roi > 1.2)
    return res


def run(dataset_dir, test_years, data_start):
    df = _load_sed_dataset(dataset_dir, data_start, max(test_years))
    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)
    df["grade_level"] = pd.to_numeric(df.get("grade_level", 0), errors="coerce").fillna(0)

    out = {"method": "reqi_openclass_v1", "test_years": test_years,
           "min_prior_races": MIN_PRIOR_RACES, "by_grade": {}}

    for gname, gthr in GRADE_THRESHOLDS.items():
        sub = df[df["grade_level"] >= gthr]
        train_raw = sub[sub["年"] < min(test_years)]
        test_raw = sub[sub["年"].isin(test_years)]
        out["by_grade"][gname] = {"grade_threshold": gthr, "tickets": {}}
        for ticket in TICKETS:
            tr = _prepare(train_raw, ticket)
            te = _prepare(test_raw, ticket)
            if len(tr) < 200 or len(te) < 100:
                out["by_grade"][gname]["tickets"][ticket] = {
                    "note": f"sample too small (train={len(tr)}, test={len(te)})"
                }
                continue
            tr_res = _run_ticket(tr, te, ticket)
            # 複勝のみ年別ロバストネス（odds_reqi_tb EV>1）
            if ticket == "place":
                yearly = {}
                for ty in test_years:
                    tr_y = _prepare(sub[sub["年"] < ty], ticket)
                    te_y = _prepare(sub[sub["年"] == ty], ticket)
                    if len(tr_y) < 200 or len(te_y) < 50:
                        continue
                    p, _ = _fit_predict(tr_y, te_y, ["logit_market", "max_reqi_adj", "tb_merit_asof"], "place_flag")
                    if p is None:
                        continue
                    te_y = te_y.copy()
                    te_y["p"] = p
                    sel = te_y[te_y["p"] * te_y["確定複勝オッズ下"] > 1.0]
                    hit = sel["place_flag"] == 1
                    r = float((sel.loc[hit, "確定複勝オッズ下"] * 100).sum() / (len(sel) * 100)) if len(sel) else float("nan")
                    yearly[str(ty)] = {"roi": r, "n_bets": int(len(sel))}
                tr_res["yearly_odds_reqi_tb_ev1"] = yearly
            out["by_grade"][gname]["tickets"][ticket] = tr_res
    return out


def _pct(x):
    return f"{x*100:.1f}%"


def _format_md(r):
    L = [
        "# 芝オープン/重賞限定での REQI/TB EV再検証",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']} / 最低過去出走数: {r['min_prior_races']}",
        "- 比較対象: 全芝レース(5.6節)では単勝/複勝とも EV>1.0 はほぼ皆無・収益化未達。",
        "",
    ]
    tlabel = {"place": "複勝", "win": "単勝"}
    mlabel = {"odds_only": "オッズのみ", "odds_reqi": "オッズ+REQI", "odds_reqi_tb": "オッズ+REQI+TB"}
    for gname, g in r["by_grade"].items():
        L += [f"## クラス: {gname}", ""]
        for ticket, tr in g["tickets"].items():
            L += [f"### {tlabel[ticket]}", ""]
            if "note" in tr:
                L += [f"- {tr['note']}", ""]
                continue
            warn = " ⚠️**総流しROIが理論上限超＝大穴分散/選択バイアスのアーティファクト。信頼不可**" if tr.get("variance_warning") else ""
            L += [
                f"- 訓練 {tr['n_train']:,} / テスト {tr['n_test']:,} / "
                f"基準率 {_pct(tr['base_rate'])} / 総流しROI {_pct(tr['base_roi_bet_all'])}{warn}",
                "",
                "| モデル | Brier | TB係数 | EV>1.0 n | EV>1.0 ROI | EV>1.0 CI95 | EV>1.25 ROI |",
                "|:--|--:|--:|--:|--:|--:|--:|",
            ]
            for m in mlabel:
                if m not in tr["calibration"]:
                    continue
                c = tr["calibration"][m]["brier"]
                tbc = tr["model_coef"][m].get("coef_tb_merit_asof", float("nan"))
                e1 = tr["ev_threshold"][m]["1.0"]
                e125 = tr["ev_threshold"][m]["1.25"]
                tbc_s = f"{tbc:.4f}" if tbc == tbc else "—"
                ci = e1.get("roi_ci95")
                ci_s = f"[{ci[0]*100:.0f}%, {ci[1]*100:.0f}%]" if ci else "—"
                L.append(
                    f"| {mlabel[m]} | {c:.5f} | {tbc_s} | "
                    f"{e1['n_bets']:,} | {_pct(e1['roi'])} | {ci_s} | "
                    f"{_pct(e125['roi'])} |"
                )
            L.append("")
            if "yearly_odds_reqi_tb_ev1" in tr and tr["yearly_odds_reqi_tb_ev1"]:
                ys = tr["yearly_odds_reqi_tb_ev1"]
                yline = " / ".join(f"{y}: {_pct(v['roi'])}(n={v['n_bets']})" for y, v in ys.items())
                L += [f"- 年別 odds+REQI+TB EV>1.0 ROI: {yline}", ""]

    # 結論用に最良ROIを抽出
    L += ["## 結論（率直）", ""]
    found = False
    for gname, g in r["by_grade"].items():
        for ticket, tr in g["tickets"].items():
            if "note" in tr:
                L.append(f"- {gname} / {_t(ticket)}: {tr['note']}")
                continue
            best = 0.0
            best_desc = ""
            for m in tr["ev_threshold"]:
                for thr, e in tr["ev_threshold"][m].items():
                    if e["n_bets"] >= 30 and e["roi"] > best:
                        best = e["roi"]
                        best_desc = f"{mlabel[m]} EV>{thr} (n={e['n_bets']})"
            mark = "✅100%超" if best >= 1.0 else "未達"
            if best >= 1.0:
                found = True
            L.append(f"- {gname} / {tlabel[ticket]}: 最良ROI(n≥30) = {_pct(best)} [{best_desc}] … {mark}")
    L += ["", ("- **クラス限定でも回収率100%超は確認されず**（市場効率の壁）。" if not found
               else "- **一部クラスで100%超の妙味候補が出現**（要追検証）。")]
    return "\n".join(L)


def _t(ticket):
    return {"place": "複勝", "win": "単勝"}[ticket]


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
    (out / f"reqi_openclass_{ts}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"reqi_openclass_{ts}.md").write_text(_format_md(res), encoding="utf-8")
    print(f"Wrote results/reqi_openclass_{ts}.json / .md")
    for gname, g in res["by_grade"].items():
        for ticket, tr in g["tickets"].items():
            if "note" in tr:
                print(f"  {gname}/{ticket}: {tr['note']}")
                continue
            line = []
            for m in ["odds_only", "odds_reqi_tb"]:
                if m in tr["ev_threshold"]:
                    e = tr["ev_threshold"][m]["1.0"]
                    line.append(f"{m} EV>1:n={e['n_bets']},roi={e['roi']*100:.0f}%")
            print(f"  {gname}/{ticket} base={tr['base_roi_bet_all']*100:.0f}% | " + " | ".join(line))


if __name__ == "__main__":
    main()
