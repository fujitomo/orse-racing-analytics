"""課題4: トラックバイアス(TB)による REQI 補正と市場残差検定.

TB本『競馬の教科書 Track Bias』の核心（過去走をTBで補正して能力を測り直す）を
JRDBデータ（4角コース取り・コーナー順位・着順）で実装し、オッズに対する
残差価値があるかを 5.4節の較正/EVフレームで検定する。

Phase A: レース別TB指標 + パス補正merit
Phase B: TB分類の出現頻度が本書(C>B>A>D,E)と整合するか
Phase C: TB補正をas-ofで馬単位に集約（リーケージ防止）
Phase D: 市場残差モデルで TB項係数 / EV閾値別回収率

Usage:
  python scripts/validate_reqi_tb.py --start-year 2022 --end-year 2024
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

ODDS_COL = "確定複勝オッズ下"
TAKE_RATE = 0.20
EV_THRESHOLDS = [1.0, 1.1, 1.25, 1.5]
EPS = 1e-6
MIN_FIELD = 8


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def compute_track_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Phase A: レース別TB指標とパス補正meritを算出.

    - race_tb_inside: レース内 spearman(4角コース取り, 着順)。
      正 = 内(小path)が好走(小着順) → 内有利。
    - tb_merit: レース内で着順を4角コース取りで回帰した残差の符号反転
      （path が説明する以上に好走した分 = 純粋な能力寄与）。
    """
    d = df.copy()
    d["race_id"] = (
        d["場コード"].astype(str) + "_" + d["年月日"].astype(str) + "_" + d["R"].astype(str)
    )
    d["path4"] = pd.to_numeric(d["4角コース取り"], errors="coerce")
    d["fin"] = pd.to_numeric(d["着順"], errors="coerce")
    d["field"] = pd.to_numeric(d["頭数"], errors="coerce")

    valid = d["path4"].notna() & d["fin"].notna() & (d["field"] >= MIN_FIELD)
    g = d.groupby("race_id")

    # 平均・偏差（有効行のみで計算するためマスク後にtransform）
    dv = d[valid].copy()
    gv = dv.groupby("race_id")
    mean_p = gv["path4"].transform("mean")
    mean_f = gv["fin"].transform("mean")
    std_f = gv["fin"].transform("std")
    dp = dv["path4"] - mean_p
    df_ = dv["fin"] - mean_f

    # 単回帰 fin ~ path4 の残差（ベクトル化）
    pf = (dp * df_)
    pp = (dp * dp)
    sum_pf = dv.assign(pf=pf).groupby("race_id")["pf"].transform("sum")
    sum_pp = dv.assign(pp=pp).groupby("race_id")["pp"].transform("sum")
    slope = np.where(sum_pp > 0, sum_pf / sum_pp.replace(0, np.nan), 0.0)
    pred = mean_f + slope * dp
    resid = dv["fin"] - pred
    merit = np.where(std_f > 0, -resid / std_f, 0.0)  # 正 = path以上に好走

    # spearman: ランク相関
    rank_p = gv["path4"].rank()
    rank_f = gv["fin"].rank()
    mrp = gv["path4"].rank().groupby(dv["race_id"]).transform("mean")
    mrf = gv["fin"].rank().groupby(dv["race_id"]).transform("mean")
    drp = rank_p - mrp
    drf = rank_f - mrf
    s_pf = dv.assign(x=drp * drf).groupby("race_id")["x"].transform("sum")
    s_pp = dv.assign(x=drp * drp).groupby("race_id")["x"].transform("sum")
    s_ff = dv.assign(x=drf * drf).groupby("race_id")["x"].transform("sum")
    denom = np.sqrt(s_pp * s_ff)
    spearman = np.where(denom > 0, s_pf / denom.replace(0, np.nan), 0.0)

    dv["tb_merit"] = merit
    dv["race_tb_inside"] = spearman

    d = d.merge(
        dv[["tb_merit", "race_tb_inside"]],
        left_index=True, right_index=True, how="left",
    )
    return d


def classify_tb(df: pd.DataFrame) -> pd.DataFrame:
    """Phase B: レースを内/外有利・不良に分類."""
    one = df.drop_duplicates("race_id").copy()
    cond_bad = one["馬場状態"].astype(str).str.contains("重|不", na=False)
    tb = one["race_tb_inside"]

    def _cls(row):
        if row["_bad"]:
            return "E_不良"
        v = row["race_tb_inside"]
        if pd.isna(v):
            return "NA"
        if v >= 0.3:
            return "A_内有利"
        if v >= 0.1:
            return "B_やや内有利"
        if v > -0.1:
            return "C_フラット"
        if v > -0.3:
            return "D_やや外有利"
        return "D_外有利"

    one["_bad"] = cond_bad
    one["tb_class"] = one.apply(_cls, axis=1)
    return one


def add_tb_asof(df: pd.DataFrame) -> pd.DataFrame:
    """Phase C: 各馬の過去走のtb_meritをas-ofで集約（リーケージ防止）."""
    d = df.sort_values(["馬名", "年月日"]).copy()
    g = d.groupby("馬名", sort=False)
    d["tb_merit_asof"] = (
        g["tb_merit"].apply(lambda s: s.shift(1).expanding().mean()).reset_index(level=0, drop=True)
    )
    return d


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    sub[ODDS_COL] = pd.to_numeric(sub[ODDS_COL], errors="coerce")
    sub = sub.dropna(subset=[ODDS_COL, "max_reqi_adj"])
    sub = sub[sub[ODDS_COL] > 1.0].copy()
    sub["p_market"] = (1.0 / sub[ODDS_COL]).clip(EPS, 1 - EPS)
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
    y_tr = train["place_flag"].to_numpy().astype(int)
    m = LogisticRegression(max_iter=1000).fit((x_tr - mu) / sd, y_tr)
    raw_tr = m.predict_proba((x_tr - mu) / sd)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_tr, y_tr)
    x_te = (test[feats].to_numpy() - mu) / sd
    raw_te = m.predict_proba(x_te)[:, 1]
    p = np.clip(iso.predict(raw_te), EPS, 1 - EPS)
    coef = {f"coef_{n}": float(c) for n, c in zip(feats, m.coef_[0])}
    coef["intercept"] = float(m.intercept_[0])
    return p, coef


def _ev_table(test, p_col):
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


def run(dataset_dir: Path, test_years, data_start):
    end_year = max(test_years)
    df = _load_sed_dataset(dataset_dir, data_start, end_year)
    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)

    # Phase B: 出現頻度（全期間）
    cls = classify_tb(df)
    freq = cls["tb_class"].value_counts(normalize=True).to_dict()
    freq = {k: round(float(v), 4) for k, v in sorted(freq.items())}

    models = {
        "odds_only": ["logit_market"],
        "odds_reqi": ["logit_market", "max_reqi_adj"],
        "odds_reqi_tb": ["logit_market", "max_reqi_adj", "tb_merit_asof"],
    }

    train_all = _prepare(df[df["年"] < min(test_years)])
    test_frames = [_prepare(df[df["年"] == ty]) for ty in test_years]
    test_frames = [t for t in test_frames if len(t) > 0]
    all_test = pd.concat(test_frames, ignore_index=True)

    pooled = {"calibration": {}, "ev_threshold": {}, "model_coef": {}, "n_test": int(len(all_test))}
    y = all_test["place_flag"].to_numpy().astype(int)
    for name, feats in models.items():
        p, coef = _fit_predict(train_all, all_test, feats)
        all_test[f"p_{name}"] = p
        pooled["calibration"][name] = {
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": _ece(y, p),
            "mean_pred": float(p.mean()),
            "mean_actual": float(y.mean()),
        }
        pooled["ev_threshold"][name] = _ev_table(all_test, f"p_{name}")
        pooled["model_coef"][name] = coef

    # TB merit 自体の予測力（as-of, 全テスト馬での相関）
    tb_corr = float(
        np.corrcoef(all_test["tb_merit_asof"], all_test["place_flag"])[0, 1]
    )

    return {
        "method": "reqi_tb_v1",
        "min_prior_races": MIN_PRIOR_RACES,
        "test_years": test_years,
        "tb_class_frequency": freq,
        "tb_merit_asof_corr_placeflag": tb_corr,
        "pooled": pooled,
        "ev_break_even": round(1.0 / (1.0 - TAKE_RATE), 4),
    }


def _pct(x):
    return f"{x*100:.1f}%"


def _format_md(r):
    L = [
        "# トラックバイアス(TB)補正 REQI 検証",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']} / 最低過去出走数: {r['min_prior_races']}",
        f"- EV損益分岐（控除率{int(TAKE_RATE*100)}%）: {r['ev_break_even']}",
        "",
        "## Phase B: TB分類の出現頻度（本書: C>B>A>D,E）",
        "",
        "| 分類 | 割合 |",
        "|:--|--:|",
    ]
    order = ["A_内有利", "B_やや内有利", "C_フラット", "D_やや外有利", "D_外有利", "E_不良", "NA"]
    for k in order:
        if k in r["tb_class_frequency"]:
            L.append(f"| {k} | {_pct(r['tb_class_frequency'][k])} |")
    L += [
        "",
        f"- TB merit(as-of) と複勝フラグの相関: **{r['tb_merit_asof_corr_placeflag']:.4f}**",
        "",
        "## Phase D: 較正指標（プール）",
        "",
        "| モデル | Brier | LogLoss | ECE |",
        "|:--|--:|--:|--:|",
    ]
    labels = {"odds_only": "オッズのみ", "odds_reqi": "オッズ+REQI", "odds_reqi_tb": "オッズ+REQI+TB"}
    for k, lab in labels.items():
        c = r["pooled"]["calibration"][k]
        L.append(f"| {lab} | {c['brier']:.5f} | {c['log_loss']:.5f} | {c['ece']:.4f} |")

    L += ["", "## モデル係数（標準化後）", ""]
    mc = r["pooled"]["model_coef"]["odds_reqi_tb"]
    for k, v in mc.items():
        L.append(f"- {k}: {v:.5f}")
    L += [
        "",
        "※`coef_tb_merit_asof` が、オッズとREQIを与えた上でTBが追加する残差価値。",
        "REQIの残差係数(5.4節)は約0.0009だった。これより明確に大きければTBは新規情報を持つ。",
        "",
        "## EV閾値別 回収率（オッズ+REQI+TB）",
        "",
        "| EV閾値 | 賭け数 | 採用率 | 的中率 | 回収率 |",
        "|--:|--:|--:|--:|--:|",
    ]
    for thr in EV_THRESHOLDS:
        e = r["pooled"]["ev_threshold"]["odds_reqi_tb"][str(thr)]
        L.append(f"| {thr} | {e['n_bets']:,} | {_pct(e['coverage'])} | {_pct(e['hit_rate'])} | {_pct(e['roi'])} |")

    # 結論
    coef_tb = mc.get("coef_tb_merit_asof", 0.0)
    best_roi = max(e["roi"] for e in r["pooled"]["ev_threshold"]["odds_reqi_tb"].values())
    brier_reqi = r["pooled"]["calibration"]["odds_reqi"]["brier"]
    brier_tb = r["pooled"]["calibration"]["odds_reqi_tb"]["brier"]
    L += [
        "",
        "## 結論（率直）",
        "",
        f"- TB残差係数 = {coef_tb:.5f}（REQIの0.0009と比較）。",
        f"- Brier: オッズ+REQI {brier_reqi:.5f} → +TB {brier_tb:.5f}（改善 {brier_reqi - brier_tb:+.5f}）。",
        f"- EV閾値別の最良回収率 = {_pct(best_roi)}（損益分岐 EV={r['ev_break_even']} / 回収率100%）。",
    ]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="export/dataset")
    p.add_argument("--start-year", type=int, default=2022)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--data-start", type=int, default=2010)
    p.add_argument("--output-dir", default="results")
    args = p.parse_args()

    test_years = list(range(args.start_year, args.end_year + 1))
    res = run(Path(args.dataset_dir), test_years, args.data_start)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    res["timestamp"] = ts

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"reqi_tb_{ts}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"reqi_tb_{ts}.md").write_text(_format_md(res), encoding="utf-8")
    print(f"Wrote results/reqi_tb_{ts}.json / .md")
    print("TB class freq:", res["tb_class_frequency"])
    print("TB merit corr:", round(res["tb_merit_asof_corr_placeflag"], 4))
    mc = res["pooled"]["model_coef"]["odds_reqi_tb"]
    print("coef_tb_merit_asof:", round(mc.get("coef_tb_merit_asof", 0.0), 5))
    print("Brier reqi vs tb:",
          round(res["pooled"]["calibration"]["odds_reqi"]["brier"], 5),
          round(res["pooled"]["calibration"]["odds_reqi_tb"]["brier"], 5))
    for thr in EV_THRESHOLDS:
        e = res["pooled"]["ev_threshold"]["odds_reqi_tb"][str(thr)]
        print(f"  EV>{thr}: n={e['n_bets']} roi={e['roi']*100:.1f}%")


if __name__ == "__main__":
    main()
