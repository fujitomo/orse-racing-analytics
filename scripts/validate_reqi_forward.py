"""5.7節の前向き検証: 締切前（朝10時）オッズで購入判断し、確定オッズで払戻.

5.7節は確定オッズで判断・払戻していた（非現実的）。本検証は現実の馬券購入に
即し、購入判断（EV計算・市場ベースライン）を「10時複勝オッズ」で行い、払戻を
「確定複勝オッズ下」で評価する。芝オープン/重賞の複勝でEV>1の妙味が、締切前
オッズでも生き残るかを確かめる。

Usage:
  python scripts/validate_reqi_forward.py --start-year 2022 --end-year 2024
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate_reqi_odds_ev_grid import (  # noqa: E402
    MIN_PRIOR_RACES,
    _add_reqi_and_asof,
    _load_sed_dataset,
)
from validate_reqi_tb import add_tb_asof, compute_track_bias  # noqa: E402

MORNING = "10時複勝オッズ"   # 購入判断（締切前）
FINAL = "確定複勝オッズ下"     # 払戻
EV_THRESHOLDS = [1.0, 1.25, 1.5]
EPS = 1e-6
GRADES = {"特別以上(>=1)": 1.0, "重賞G3以上(>=3)": 3.0}


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _prepare(df):
    s = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    s[MORNING] = pd.to_numeric(s[MORNING], errors="coerce")
    s[FINAL] = pd.to_numeric(s[FINAL], errors="coerce")
    s["fin"] = pd.to_numeric(s["着順"], errors="coerce")
    s = s.dropna(subset=[MORNING, FINAL, "max_reqi_adj", "fin"])
    s = s[(s[MORNING] > 1.0) & (s[FINAL] > 1.0)].copy()
    s["place_flag"] = (s["fin"] <= 3).astype(int)
    s["logit_morning"] = _logit((1.0 / s[MORNING]).clip(EPS, 1 - EPS))
    s["tb_merit_asof"] = s["tb_merit_asof"].fillna(0.0)
    return s


def _fit(tr, te, feats):
    x = tr[feats].to_numpy()
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    y = tr["place_flag"].to_numpy().astype(int)
    m = LogisticRegression(max_iter=1000).fit((x - mu) / sd, y)
    raw = m.predict_proba((x - mu) / sd)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
    p = np.clip(iso.predict(m.predict_proba((te[feats].to_numpy() - mu) / sd)[:, 1]), EPS, 1 - EPS)
    return p


def _roi(sel, pay_col):
    if len(sel) == 0:
        return float("nan")
    hit = sel["place_flag"] == 1
    return float((sel.loc[hit, pay_col] * 100).sum() / (len(sel) * 100))


def _boot_ci(sel, pay_col, n=1000, seed=42):
    if len(sel) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    pay = (sel["place_flag"].to_numpy() * sel[pay_col].to_numpy())
    k = len(pay)
    arr = np.array([pay[rng.integers(0, k, k)].mean() for _ in range(n)])
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def _eval(tr, te, feats):
    te = te.copy()
    te["p"] = _fit(tr, te, feats)
    te["ev_morning"] = te["p"] * te[MORNING]
    out = {}
    for thr in EV_THRESHOLDS:
        sel = te[te["ev_morning"] > thr]
        out[str(thr)] = {
            "n_bets": int(len(sel)),
            "hit_rate": float((sel["place_flag"] == 1).mean()) if len(sel) else 0.0,
            "roi_pay_final": _roi(sel, FINAL),
            "roi_pay_morning": _roi(sel, MORNING),
            "roi_final_ci95": _boot_ci(sel, FINAL),
        }
    return out


def run(dataset_dir, test_years, data_start):
    df = _load_sed_dataset(dataset_dir, data_start, max(test_years))
    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)
    df["grade_level"] = pd.to_numeric(df.get("grade_level", 0), errors="coerce").fillna(0)

    models = {
        "odds_only": ["logit_morning"],
        "odds_reqi": ["logit_morning", "max_reqi_adj"],
        "odds_reqi_tb": ["logit_morning", "max_reqi_adj", "tb_merit_asof"],
    }
    res = {"method": "reqi_forward_v1", "test_years": test_years,
           "min_prior_races": MIN_PRIOR_RACES, "decision_odds": MORNING,
           "payout_odds": FINAL, "by_grade": {}}

    for gname, gthr in GRADES.items():
        sub = df[df["grade_level"] >= gthr]
        tr = _prepare(sub[sub["年"] < min(test_years)])
        te = _prepare(sub[sub["年"].isin(test_years)])
        g = {"n_train": int(len(tr)), "n_test": int(len(te)),
             "base_roi_final": _roi(te, FINAL), "models": {}, "yearly": {}}
        for name, feats in models.items():
            g["models"][name] = _eval(tr, te, feats)
        # 年別（odds_reqi_tb, EV>1.0, 払戻=確定）
        for ty in test_years:
            tr_y = _prepare(sub[sub["年"] < ty])
            te_y = _prepare(sub[sub["年"] == ty])
            if len(tr_y) < 200 or len(te_y) < 50:
                continue
            te_y = te_y.copy()
            te_y["p"] = _fit(tr_y, te_y, models["odds_reqi_tb"])
            sel = te_y[te_y["p"] * te_y[MORNING] > 1.0]
            g["yearly"][str(ty)] = {"roi_final": _roi(sel, FINAL), "n_bets": int(len(sel))}
        res["by_grade"][gname] = g
    return res


def _pct(x):
    return "—" if x != x else f"{x*100:.1f}%"


def _format_md(r):
    L = [
        "# 前向き検証: 締切前オッズで判断・確定オッズで払戻（複勝・クラス限定）",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']} / 最低過去出走数: {r['min_prior_races']}",
        f"- 購入判断オッズ: {r['decision_odds']}（朝10時・締切前） / 払戻: {r['payout_odds']}（確定）",
        "- 比較: 5.7節は判断・払戻とも確定オッズ（非現実的）で複勝116%だった。",
        "",
    ]
    ml = {"odds_only": "オッズのみ", "odds_reqi": "オッズ+REQI", "odds_reqi_tb": "オッズ+REQI+TB"}
    for gname, g in r["by_grade"].items():
        L += [f"## クラス: {gname}", "",
              f"- 訓練 {g['n_train']:,} / テスト {g['n_test']:,} / 総流しROI(確定払戻) {_pct(g['base_roi_final'])}",
              "",
              "| モデル | EV>1.0 賭数 | 的中率 | ROI(確定払戻) | ROI95%CI | ROI(朝払戻・参考) | EV>1.25 ROI(確定) |",
              "|:--|--:|--:|--:|--:|--:|--:|"]
        for k, lab in ml.items():
            e1 = g["models"][k]["1.0"]
            e125 = g["models"][k]["1.25"]
            ci = e1["roi_final_ci95"]
            ci_s = f"[{ci[0]*100:.0f}%, {ci[1]*100:.0f}%]" if ci[0] == ci[0] else "—"
            L.append(
                f"| {lab} | {e1['n_bets']:,} | {_pct(e1['hit_rate'])} | "
                f"{_pct(e1['roi_pay_final'])} | {ci_s} | {_pct(e1['roi_pay_morning'])} | {_pct(e125['roi_pay_final'])} |"
            )
        if g["yearly"]:
            yl = " / ".join(f"{y}: {_pct(v['roi_final'])}(n={v['n_bets']})" for y, v in g["yearly"].items())
            L += ["", f"- 年別 odds+REQI+TB EV>1.0 ROI(確定払戻): {yl}"]
        L.append("")

    # 結論
    g1 = r["by_grade"].get("特別以上(>=1)", {})
    L += ["## 結論（率直）", ""]
    if g1:
        e = g1["models"]["odds_reqi_tb"]["1.0"]
        ci = e["roi_final_ci95"]
        verdict = "100%超を維持" if (ci[0] == ci[0] and ci[0] > 1.0) else (
            "100%超だがCI下限が100%割れ＝有意でない" if e["roi_pay_final"] > 1.0 else "100%割れ＝消失")
        L += [
            f"- 特別以上・複勝 オッズ+REQI+TB EV>1.0: ROI(確定払戻) {_pct(e['roi_pay_final'])}, "
            f"CI95 [{ci[0]*100:.0f}%, {ci[1]*100:.0f}%] → **{verdict}**",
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
    (out / f"reqi_forward_{ts}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"reqi_forward_{ts}.md").write_text(_format_md(res), encoding="utf-8")
    print(f"Wrote results/reqi_forward_{ts}.json / .md")
    for gname, g in res["by_grade"].items():
        e = g["models"]["odds_reqi_tb"]["1.0"]
        ci = e["roi_final_ci95"]
        print(f"  {gname}: base={g['base_roi_final']*100:.0f}% | EV>1 ROI(確定)={e['roi_pay_final']*100:.1f}% "
              f"CI=[{ci[0]*100:.0f},{ci[1]*100:.0f}] n={e['n_bets']} | 朝払戻={e['roi_pay_morning']*100:.0f}%")
        print("    yearly:", {y: round(v['roi_final']*100, 1) for y, v in g["yearly"].items()})


if __name__ == "__main__":
    main()
