"""5.8節: TYB締切直前オッズで購入判断し、確定オッズで払戻（複勝・クラス限定）.

validate_reqi_forward.py は SED の「10時複勝オッズ」を使用していた。
本スクリプトは export/TYB_*.zip の発走直前オッズ（JRDB TYB仕様 73/79バイト目）で
EV判断を行い、払戻は「確定複勝オッズ下」で評価する。

Usage:
  python scripts/validate_reqi_forward_tyb.py --start-year 2022 --end-year 2024
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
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

TYB_WIN = "TYB単勝オッズ"
TYB_PLACE = "TYB複勝オッズ"
MORNING = "10時複勝オッズ"
FINAL = "確定複勝オッズ下"
EV_THRESHOLDS = [1.0, 1.25, 1.5]
EPS = 1e-6
GRADES = {"特別以上(>=1)": 1.0, "重賞G3以上(>=3)": 3.0}
MERGE_KEYS = ["場コード", "年", "回", "日", "R", "馬番"]


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _tyb_float(chunk: bytes) -> float:
    s = chunk.decode("cp932", errors="replace").strip()
    return float(s) if s else np.nan


def parse_tyb_record(raw: bytes) -> dict | None:
    """JRDB TYB 固定長レコードをバイト位置で解析（cp932・仕様書1-based 73/79バイト目）."""
    line = raw.splitlines()[0] if b"\n" in raw or b"\r" in raw else raw
    line = line.rstrip(b"\r\n")
    if len(line) < 84:
        return None
    try:
        win = _tyb_float(line[72:78])
        place = _tyb_float(line[78:84])
        if not (win > 1.0 and place > 1.0):
            return None
        key = line[0:10].decode("cp932", errors="replace")
        return {
            "場コード": int(key[0:2]),
            "年": int(key[2:4]) + 2000,
            "回": int(key[4:5]),
            "日": int(key[5:6], 16),
            "R": int(key[6:8]),
            "馬番": int(key[8:10]),
            TYB_WIN: win,
            TYB_PLACE: place,
        }
    except (ValueError, TypeError):
        return None


def load_tyb_from_zips(export_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    rows: list[dict] = []
    for year in range(start_year, end_year + 1):
        zpath = export_dir / f"TYB_{year}.zip"
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                if not name.upper().startswith("TYB") or name.endswith("_t.txt"):
                    continue
                blob = zf.read(name)
                for raw in blob.splitlines():
                    rec = parse_tyb_record(raw)
                    if rec:
                        rows.append(rec)
    if not rows:
        raise FileNotFoundError(f"TYB records not found in {export_dir}/TYB_*.zip")
    tyb = pd.DataFrame(rows)
    for col in MERGE_KEYS:
        tyb[col] = pd.to_numeric(tyb[col], errors="coerce")
    tyb = tyb.dropna(subset=MERGE_KEYS)
    tyb[MERGE_KEYS] = tyb[MERGE_KEYS].astype(int)
    tyb = tyb.drop_duplicates(subset=MERGE_KEYS, keep="last")
    return tyb


def merge_tyb_odds(sed: pd.DataFrame, tyb: pd.DataFrame) -> pd.DataFrame:
    d = sed.copy()
    for col in MERGE_KEYS:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=MERGE_KEYS)
    d[MERGE_KEYS] = d[MERGE_KEYS].astype(int)
    merged = d.merge(tyb[MERGE_KEYS + [TYB_WIN, TYB_PLACE]], on=MERGE_KEYS, how="left")
    return merged


def _prepare(df, decision_col):
    s = df[df["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    s[decision_col] = pd.to_numeric(s[decision_col], errors="coerce")
    s[FINAL] = pd.to_numeric(s[FINAL], errors="coerce")
    s["fin"] = pd.to_numeric(s["着順"], errors="coerce")
    s = s.dropna(subset=[decision_col, FINAL, "max_reqi_adj", "fin"])
    s = s[(s[decision_col] > 1.0) & (s[FINAL] > 1.0)].copy()
    s["place_flag"] = (s["fin"] <= 3).astype(int)
    s["logit_decision"] = _logit((1.0 / s[decision_col]).clip(EPS, 1 - EPS))
    s["tb_merit_asof"] = s["tb_merit_asof"].fillna(0.0)
    return s


def _fit(tr, te, feats):
    x = tr[feats].to_numpy()
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    y = tr["place_flag"].to_numpy().astype(int)
    m = LogisticRegression(max_iter=1000).fit((x - mu) / sd, y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        m.predict_proba((x - mu) / sd)[:, 1], y
    )
    p = np.clip(
        iso.predict(m.predict_proba((te[feats].to_numpy() - mu) / sd)[:, 1]),
        EPS,
        1 - EPS,
    )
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
    pay = sel["place_flag"].to_numpy() * sel[pay_col].to_numpy()
    k = len(pay)
    arr = np.array([pay[rng.integers(0, k, k)].mean() for _ in range(n)])
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def _eval(tr, te, feats, decision_col):
    te = te.copy()
    te["p"] = _fit(tr, te, feats)
    te["ev_decision"] = te["p"] * te[decision_col]
    out = {}
    for thr in EV_THRESHOLDS:
        sel = te[te["ev_decision"] > thr]
        out[str(thr)] = {
            "n_bets": int(len(sel)),
            "hit_rate": float((sel["place_flag"] == 1).mean()) if len(sel) else 0.0,
            "roi_pay_final": _roi(sel, FINAL),
            "roi_pay_decision": _roi(sel, decision_col),
            "roi_final_ci95": _boot_ci(sel, FINAL),
        }
    return out


def run(export_dir, dataset_dir, test_years, data_start):
    df = _load_sed_dataset(dataset_dir, data_start, max(test_years))
    tyb = load_tyb_from_zips(export_dir, data_start, max(test_years))
    df = merge_tyb_odds(df, tyb)
    cov = float(df[TYB_PLACE].notna().mean())
    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)
    df["grade_level"] = pd.to_numeric(df.get("grade_level", 0), errors="coerce").fillna(0)

    models = {
        "odds_only": ["logit_decision"],
        "odds_reqi": ["logit_decision", "max_reqi_adj"],
        "odds_reqi_tb": ["logit_decision", "max_reqi_adj", "tb_merit_asof"],
    }
    res = {
        "method": "reqi_forward_tyb_v1",
        "test_years": test_years,
        "min_prior_races": MIN_PRIOR_RACES,
        "decision_odds": TYB_PLACE,
        "payout_odds": FINAL,
        "tyb_place_coverage_all": cov,
        "compare_morning_col": MORNING,
        "by_grade": {},
    }

    for gname, gthr in GRADES.items():
        sub = df[df["grade_level"] >= gthr]
        tr = _prepare(sub[sub["年"] < min(test_years)], TYB_PLACE)
        te = _prepare(sub[sub["年"].isin(test_years)], TYB_PLACE)
        g = {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "tyb_coverage_test": float(te[TYB_PLACE].notna().mean()) if len(te) else 0.0,
            "base_roi_final": _roi(te, FINAL),
            "models": {},
            "yearly": {},
            "compare_10am": {},
        }
        for name, feats in models.items():
            g["models"][name] = _eval(tr, te, feats, TYB_PLACE)
        # 10時オッズとの比較（同テスト母集団で再評価）
        te10 = _prepare(sub[sub["年"].isin(test_years)], MORNING)
        if len(tr) >= 200 and len(te10) >= 50:
            te10 = te10.copy()
            te10["p"] = _fit(
                _prepare(sub[sub["年"] < min(test_years)], MORNING),
                te10,
                models["odds_reqi_tb"],
            )
            sel10 = te10[te10["p"] * te10[MORNING] > 1.0]
            g["compare_10am"] = {
                "n_bets": int(len(sel10)),
                "roi_final": _roi(sel10, FINAL),
                "roi_final_ci95": _boot_ci(sel10, FINAL),
            }
        for ty in test_years:
            tr_y = _prepare(sub[sub["年"] < ty], TYB_PLACE)
            te_y = _prepare(sub[sub["年"] == ty], TYB_PLACE)
            if len(tr_y) < 200 or len(te_y) < 50:
                continue
            te_y = te_y.copy()
            te_y["p"] = _fit(tr_y, te_y, models["odds_reqi_tb"])
            sel = te_y[te_y["p"] * te_y[TYB_PLACE] > 1.0]
            g["yearly"][str(ty)] = {"roi_final": _roi(sel, FINAL), "n_bets": int(len(sel))}
        res["by_grade"][gname] = g
    return res


def _pct(x):
    return "—" if x != x else f"{x*100:.1f}%"


def _format_md(r):
    L = [
        "# 前向き検証: TYB締切直前オッズで判断・確定オッズで払戻（複勝・クラス限定）",
        "",
        f"- 実行日時: {r['timestamp']}",
        f"- テスト年: {r['test_years']} / 最低過去出走数: {r['min_prior_races']}",
        f"- 購入判断オッズ: {r['decision_odds']}（JRDB TYB・発走直前） / 払戻: {r['payout_odds']}（確定）",
        f"- TYB複勝被覆率（全芝）: {r['tyb_place_coverage_all']*100:.1f}%",
        f"- 比較: 10時複勝オッズ検証（reqi_forward）との対照を各クラスに記載",
        "",
    ]
    ml = {"odds_only": "オッズのみ", "odds_reqi": "オッズ+REQI", "odds_reqi_tb": "オッズ+REQI+TB"}
    for gname, g in r["by_grade"].items():
        L += [
            f"## クラス: {gname}",
            "",
            f"- 訓練 {g['n_train']:,} / テスト {g['n_test']:,} / TYB被覆(テスト) {g['tyb_coverage_test']*100:.1f}%",
            f"- 総流しROI(確定払戻) {_pct(g['base_roi_final'])}",
            "",
            "| モデル | EV>1.0 賭数 | 的中率 | ROI(確定払戻) | ROI95%CI | ROI(直前払戻・参考) | EV>1.25 ROI(確定) |",
            "|:--|--:|--:|--:|--:|--:|--:|",
        ]
        for k, lab in ml.items():
            e1 = g["models"][k]["1.0"]
            e125 = g["models"][k]["1.25"]
            ci = e1["roi_final_ci95"]
            ci_s = f"[{ci[0]*100:.0f}%, {ci[1]*100:.0f}%]" if ci[0] == ci[0] else "—"
            L.append(
                f"| {lab} | {e1['n_bets']:,} | {_pct(e1['hit_rate'])} | "
                f"{_pct(e1['roi_pay_final'])} | {ci_s} | {_pct(e1['roi_pay_decision'])} | "
                f"{_pct(e125['roi_pay_final'])} |"
            )
        if g.get("compare_10am"):
            c = g["compare_10am"]
            ci = c["roi_final_ci95"]
            L += [
                "",
                f"- 同母集団・10時複勝EV>1.0（odds+REQI+TB）: ROI(確定) {_pct(c['roi_final'])} "
                f"CI [{ci[0]*100:.0f}%, {ci[1]*100:.0f}%] n={c['n_bets']:,}",
            ]
        if g["yearly"]:
            yl = " / ".join(
                f"{y}: {_pct(v['roi_final'])}(n={v['n_bets']})" for y, v in g["yearly"].items()
            )
            L += ["", f"- 年別 odds+REQI+TB EV>1.0 ROI(確定払戻): {yl}"]
        L.append("")

    g3 = r["by_grade"].get("重賞G3以上(>=3)", {})
    L += ["## 結論（率直）", ""]
    if g3:
        e = g3["models"]["odds_reqi_tb"]["1.0"]
        ci = e["roi_final_ci95"]
        verdict = "100%超を維持" if (ci[0] == ci[0] and ci[0] > 1.0) else (
            "100%超だがCI下限が100%割れ＝有意でない" if e["roi_pay_final"] > 1.0 else "100%割れ＝消失"
        )
        L += [
            f"- 重賞G3+・複勝 オッズ+REQI+TB EV>1.0: ROI(確定払戻) {_pct(e['roi_pay_final'])}, "
            f"CI95 [{ci[0]*100:.0f}%, {ci[1]*100:.0f}%] → **{verdict}**",
        ]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default="export")
    ap.add_argument("--dataset-dir", default="export/dataset")
    ap.add_argument("--start-year", type=int, default=2022)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--data-start", type=int, default=2010)
    ap.add_argument("--output-dir", default="results")
    a = ap.parse_args()
    tys = list(range(a.start_year, a.end_year + 1))
    res = run(Path(a.export_dir), Path(a.dataset_dir), tys, a.data_start)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    res["timestamp"] = ts
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"reqi_forward_tyb_{ts}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / f"reqi_forward_tyb_{ts}.md").write_text(_format_md(res), encoding="utf-8")
    print(f"Wrote results/reqi_forward_tyb_{ts}.json / .md")
    print(f"  TYB coverage: {res['tyb_place_coverage_all']*100:.1f}%")
    for gname, g in res["by_grade"].items():
        e = g["models"]["odds_reqi_tb"]["1.0"]
        ci = e["roi_final_ci95"]
        print(
            f"  {gname}: base={g['base_roi_final']*100:.0f}% | "
            f"EV>1 ROI(確定)={e['roi_pay_final']*100:.1f}% "
            f"CI=[{ci[0]*100:.0f},{ci[1]*100:.0f}] n={e['n_bets']}"
        )
        print("    yearly:", {y: round(v["roi_final"] * 100, 1) for y, v in g["yearly"].items()})


if __name__ == "__main__":
    main()
