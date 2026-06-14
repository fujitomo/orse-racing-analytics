"""実投資用: データをダウンロードしたら即「複勝の買い目候補」を出力するツール.

5.9節までの検証で唯一生き残った収益化候補=「芝の重賞(G3以上)複勝、
オッズ+REQI+TBのEV>1.0選抜」を、当日の出走馬に対して適用する。

仕組み:
  1) 過去の確定データ(SED CSV)から各馬(血統登録番号)のas-of実績(REQI・複勝率・TB)を集計
  2) 過去のTYB(直前)複勝オッズで複勝的中モデルを学習(重賞/特別の2系統)
  3) 当日の出馬表(KYI)+番組(BAC)+直前オッズ(TYB)を読み、血統登録番号で実績を結合
  4) EV = 推定複勝率 × TYB複勝オッズ を計算し、EV>閾値の馬を買い目として出力

当日に必要なファイル(いずれも export/ に置く):
  - KYI_YYYY.zip … 出馬表(血統登録番号・馬番・馬名)。金土19時提供。当日の馬を特定する要。
  - TYB_YYYY.zip … 直前情報(複勝オッズ)。土日。
  - BAC_YYYY.zip … 番組(グレード・距離・レース名・発走時刻)。金土19時。
  ※ KYIが無い場合、過去日(結果確定済み)に限り SED を出馬表代わりに使ってテストできる。

実運用の流れ:
  - 週末にJRDBから当該日の KYI / TYB / BAC を取得し export/ に置く
  - `python scripts/daily_picks.py --date 20260620` を実行
  - results/picks_YYYYMMDD.md / .csv に買い目が出力される
  - モデルは models/daily_cache.joblib にキャッシュ(--retrain で再学習)

注意: これはバックテストに基づく候補であり、的中・収益を保証しない。投資は自己責任。

Usage:
  python scripts/daily_picks.py --date 20240106 --check    # 過去日: SED出馬表+実着順で答え合わせ
  python scripts/daily_picks.py --date 20260620            # 当日(KYI使用)
  python scripts/daily_picks.py --date 20260620 --retrain  # 再学習してから推奨
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from horse_racing.data.constants.features import GRADE_LEVEL_MAPPING  # noqa: E402

from validate_reqi_odds_ev_grid import _add_reqi_and_asof, _load_sed_dataset  # noqa: E402
from validate_reqi_tb import add_tb_asof, compute_track_bias  # noqa: E402

EPS = 1e-6
MIN_PRIOR_RACES = 6
BLOOD = "血統登録番号"
TYB_PLACE = "TYB複勝オッズ"
TYB_WIN = "TYB単勝オッズ"
FINAL_PLACE = "確定複勝オッズ下"
CACHE_PATH = ROOT / "models" / "daily_cache.joblib"
GRADE_GROUPS = {"重賞(G3以上)": 3.0, "特別以上": 1.0}
RACE_KEYS = ["場コード", "年", "回", "日", "R"]


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _norm_blood(x) -> str | None:
    s = re.sub(r"\D", "", str(x))
    return s.zfill(8) if s else None


# --------------------------------------------------------------------------- #
# 固定長パーサ (当日 KYI / BAC / TYB)
# --------------------------------------------------------------------------- #
def _dec(b: bytes) -> str:
    return b.decode("cp932", errors="replace").strip()


def _race_key6(b: bytes) -> dict:
    """先頭10バイト(場2 年2 回1 日1 R2 馬番2)を分解(TYB/BAC/KYI共通並び)."""
    s = b[0:10].decode("cp932", errors="replace")
    return {
        "場コード": int(s[0:2]),
        "年": int(s[2:4]) + 2000,
        "回": int(s[4:5]),
        "日": int(s[5:6], 16),
        "R": int(s[6:8]),
        "馬番": int(s[8:10]),
    }


def parse_kyi_record(raw: bytes) -> dict | None:
    """JRDB KYI(出馬表): 血統登録番号(11) 馬名(19,36byte=全角18)."""
    line = raw.rstrip(b"\r\n")
    if len(line) < 54:
        return None
    try:
        rec = _race_key6(line)
        rec[BLOOD] = _norm_blood(_dec(line[10:18]))
        rec["馬名"] = _dec(line[18:54])
        if rec[BLOOD] is None:
            return None
        return rec
    except (ValueError, TypeError):
        return None


def parse_tyb_record(raw: bytes) -> dict | None:
    """JRDB TYB: 単勝オッズ(73) 複勝オッズ(79)（馬名は無い=54byte目は騎手名）."""
    line = raw.rstrip(b"\r\n")
    if len(line) < 84:
        return None
    try:
        win_s = _dec(line[72:78])
        place_s = _dec(line[78:84])
        win = float(win_s) if win_s else np.nan
        place = float(place_s) if place_s else np.nan
        if not (place > 1.0):
            return None
        rec = _race_key6(line)
        rec[TYB_WIN] = win
        rec[TYB_PLACE] = place
        return rec
    except (ValueError, TypeError):
        return None


def parse_bac_record(raw: bytes) -> dict | None:
    """JRDB BAC(番組): 距離(21) 芝ダ(25) グレード(36) レース名(37) 発走時間(17)."""
    line = raw.rstrip(b"\r\n")
    if len(line) < 96:
        return None
    try:
        rec = {k: _race_key6(line)[k] for k in RACE_KEYS}  # BACはレース単位(馬番無視)
        rec["年月日"] = int(_dec(line[8:16]))
        rec["発走時間"] = _dec(line[16:20])
        rec["距離"] = pd.to_numeric(_dec(line[20:24]), errors="coerce")
        rec["芝ダコード"] = _dec(line[24:25])
        grade_raw = _dec(line[35:36])
        rec["グレードコード"] = int(grade_raw) if grade_raw.isdigit() else 0
        rec["レース名"] = _dec(line[36:86])
        return rec
    except (ValueError, TypeError):
        return None


def _iter_zip_records(zpath: Path, prefix: str):
    if not zpath.exists():
        return
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if not name.upper().startswith(prefix) or name.endswith("_t.txt"):
                continue
            for raw in zf.read(name).splitlines():
                yield raw


def _grade_level_from_code(code) -> float:
    try:
        c = int(code)
    except (ValueError, TypeError):
        return 0.0
    return GRADE_LEVEL_MAPPING.get(c, 0.0)


def _load_tyb_today(export_dir: Path, year: int) -> pd.DataFrame:
    rows = [r for raw in _iter_zip_records(export_dir / f"TYB_{year}.zip", "TYB")
            if (r := parse_tyb_record(raw))]
    if not rows:
        return pd.DataFrame(columns=RACE_KEYS + ["馬番", TYB_PLACE, TYB_WIN])
    df = pd.DataFrame(rows).drop_duplicates(RACE_KEYS + ["馬番"], keep="last")
    return df


def _load_bac_today(export_dir: Path, year: int, date: int) -> pd.DataFrame:
    rows = [r for raw in _iter_zip_records(export_dir / f"BAC_{year}.zip", "BAC")
            if (r := parse_bac_record(raw)) and r["年月日"] == date]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(RACE_KEYS, keep="last")


def load_today(export_dir: Path, dataset_dir: Path, date: int, source: str) -> tuple[pd.DataFrame, str]:
    """当日の出走馬テーブル(血統登録番号・馬名・TYB複勝オッズ・grade_level)を返す.

    source: 'kyi' なら KYI 出馬表、'sed' なら過去SEDを出馬表代わり、'auto' は KYI 優先。
    """
    year = date // 10000
    kyi_zip = export_dir / f"KYI_{year}.zip"
    use_kyi = source == "kyi" or (source == "auto" and kyi_zip.exists())

    tyb = _load_tyb_today(export_dir, year)

    if use_kyi:
        if not kyi_zip.exists():
            raise FileNotFoundError(f"KYIが見つかりません: {kyi_zip}")
        kyi_rows = [r for raw in _iter_zip_records(kyi_zip, "KYI") if (r := parse_kyi_record(raw))]
        kyi = pd.DataFrame(kyi_rows).drop_duplicates(RACE_KEYS + ["馬番"], keep="last")
        bac = _load_bac_today(export_dir, year, date)
        if len(bac) == 0:
            raise FileNotFoundError(f"BAC番組に {date} のレースがありません")
        # KYIには年月日が無いので、対象日のレースはBAC(年月日)で絞る
        kyi = kyi.merge(bac[RACE_KEYS + ["年月日", "発走時間", "距離", "芝ダコード",
                                         "グレードコード", "レース名"]], on=RACE_KEYS, how="inner")
        kyi = kyi[kyi["年月日"] == date].copy()
        df = kyi.merge(tyb[RACE_KEYS + ["馬番", TYB_PLACE, TYB_WIN]],
                       on=RACE_KEYS + ["馬番"], how="left")
        df = df[df["芝ダコード"].astype(str).str.startswith("1")].copy()
        df["grade_level"] = df["グレードコード"].apply(_grade_level_from_code)
        return df, "KYI出馬表"

    # --- SEDフォールバック(過去日テスト用) ---
    sed = _load_sed_dataset(dataset_dir, year, year)  # 芝のみ
    sed["年月日"] = pd.to_numeric(sed["年月日"], errors="coerce")
    day = sed[sed["年月日"] == date].copy()
    if len(day) == 0:
        raise FileNotFoundError(f"SEDに {date} のレースがありません(当日運用にはKYIが必要)")
    for k in RACE_KEYS + ["馬番"]:
        day[k] = pd.to_numeric(day[k], errors="coerce")
    day[BLOOD] = day[BLOOD].apply(_norm_blood)
    day["grade_level"] = day["グレード"].apply(_grade_level_from_code)
    day["レース名"] = day.get("レース名", "")
    day = day.merge(tyb[RACE_KEYS + ["馬番", TYB_PLACE, TYB_WIN]],
                    on=RACE_KEYS + ["馬番"], how="left")
    return day, "SED出馬表(過去日)"


# --------------------------------------------------------------------------- #
# 過去実績(as-of)テーブル + モデル学習
# --------------------------------------------------------------------------- #
def _adjust_reqi(max_reqi, place_rate):
    if pd.isna(max_reqi):
        return np.nan
    if pd.isna(place_rate):
        return max_reqi
    if place_rate >= 0.5:
        factor = 1.0 + (place_rate - 0.5) * 0.4
    elif place_rate >= 0.3:
        factor = 1.0
    else:
        factor = 1.0 - (0.3 - place_rate) * 0.67
    factor = max(0.8, min(1.2, factor))
    return max_reqi * factor


def build_asof_table(enriched: pd.DataFrame) -> pd.DataFrame:
    """各馬(血統登録番号)の全確定走を集約した最新as-of実績."""
    d = enriched.copy()
    d[BLOOD] = d[BLOOD].apply(_norm_blood)
    d = d.dropna(subset=[BLOOD])
    g = d.groupby(BLOOD)
    tab = g.agg(
        prior_race_count=("race_level", "size"),
        max_reqi_asof=("race_level", "max"),
        prior_place_rate=("place_flag", "mean"),
        tb_merit_asof=("tb_merit", "mean"),
        馬名=("馬名", "last"),
    ).reset_index()
    tab["max_reqi_adj"] = tab.apply(
        lambda r: _adjust_reqi(r["max_reqi_asof"], r["prior_place_rate"]), axis=1
    )
    tab["tb_merit_asof"] = tab["tb_merit_asof"].fillna(0.0)
    return tab


def _fit_one(train_df, feats):
    x = train_df[feats].to_numpy()
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.0
    y = train_df["place_flag"].to_numpy().astype(int)
    clf = LogisticRegression(max_iter=1000).fit((x - mu) / sd, y)
    raw = clf.predict_proba((x - mu) / sd)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
    return {"coef": clf.coef_[0], "intercept": clf.intercept_[0],
            "mu": mu, "sd": sd, "iso": iso, "feats": feats}


def _predict_one(model, df):
    x = df[model["feats"]].to_numpy()
    z = (x - model["mu"]) / model["sd"]
    lin = z @ model["coef"] + model["intercept"]
    raw = 1.0 / (1.0 + np.exp(-lin))
    return np.clip(model["iso"].predict(raw), EPS, 1 - EPS)


def build_cache(export_dir: Path, dataset_dir: Path, before_date: int, data_start: int):
    """過去データでas-of実績テーブルとTYB複勝モデルを構築."""
    from validate_reqi_forward_tyb import load_tyb_from_zips, merge_tyb_odds

    end_year = before_date // 10000
    df = _load_sed_dataset(dataset_dir, data_start, end_year)
    df["年月日"] = pd.to_numeric(df["年月日"], errors="coerce")
    df = df[df["年月日"] < before_date].copy()  # 当日より前のみ(リーケージ防止)

    df = _add_reqi_and_asof(df)
    df = compute_track_bias(df)
    df = add_tb_asof(df)
    df["grade_level"] = pd.to_numeric(df.get("grade_level", 0), errors="coerce").fillna(0)

    asof = build_asof_table(df)

    tyb = load_tyb_from_zips(export_dir, data_start, end_year)
    merged = merge_tyb_odds(df, tyb)
    merged[TYB_PLACE] = pd.to_numeric(merged[TYB_PLACE], errors="coerce")
    merged["fin"] = pd.to_numeric(merged["着順"], errors="coerce")
    tr = merged[merged["prior_race_count"] >= MIN_PRIOR_RACES].copy()
    tr = tr.dropna(subset=[TYB_PLACE, "max_reqi_adj", "fin"])
    tr = tr[tr[TYB_PLACE] > 1.0].copy()
    tr["place_flag"] = (tr["fin"] <= 3).astype(int)
    tr["logit_decision"] = _logit((1.0 / tr[TYB_PLACE]).clip(EPS, 1 - EPS))
    tr["tb_merit_asof"] = tr["tb_merit_asof"].fillna(0.0)

    feats = ["logit_decision", "max_reqi_adj", "tb_merit_asof"]
    models = {}
    for gname, gthr in GRADE_GROUPS.items():
        sub = tr[tr["grade_level"] >= gthr]
        if len(sub) >= 500:
            models[gname] = _fit_one(sub, feats)

    cache = {
        "asof": asof, "models": models, "feats": feats,
        "build_date": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "before_date": before_date, "n_train": int(len(tr)),
        "tyb_coverage": float(merged[TYB_PLACE].notna().mean()),
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if joblib is not None:
        joblib.dump(cache, CACHE_PATH)
    return cache


# --------------------------------------------------------------------------- #
# 推奨生成
# --------------------------------------------------------------------------- #
def make_picks(today: pd.DataFrame, cache: dict, ev_min: float, stake: int,
               check_df: pd.DataFrame | None):
    asof = cache["asof"].drop(columns=["馬名"], errors="ignore")  # 馬名はtoday側を使う
    t = today.copy()
    t[BLOOD] = t[BLOOD].apply(_norm_blood)
    t = t.merge(asof, on=BLOOD, how="left")
    t[TYB_PLACE] = pd.to_numeric(t[TYB_PLACE], errors="coerce")
    t = t[t[TYB_PLACE] > 1.0].copy()
    t["logit_decision"] = _logit((1.0 / t[TYB_PLACE]).clip(EPS, 1 - EPS))
    t["tb_merit_asof"] = t["tb_merit_asof"].fillna(0.0)
    t["has_history"] = t["prior_race_count"].fillna(0) >= MIN_PRIOR_RACES

    picks = []
    for gname, gthr in GRADE_GROUPS.items():
        model = cache["models"].get(gname)
        if model is None:
            continue
        grp = t[(t["grade_level"] >= gthr) & t["has_history"]].copy()
        grp = grp.dropna(subset=["max_reqi_adj"])
        if len(grp) == 0:
            continue
        grp["p_place"] = _predict_one(model, grp)
        grp["EV"] = grp["p_place"] * grp[TYB_PLACE]
        grp["対象クラス"] = gname
        picks.append(grp[grp["EV"] >= ev_min])

    if not picks:
        return pd.DataFrame()
    out = pd.concat(picks, ignore_index=True)
    out["_pri"] = out["対象クラス"].map({"重賞(G3以上)": 0, "特別以上": 1})
    out = out.sort_values(["馬番", "_pri"]).drop_duplicates(
        RACE_KEYS + ["馬番"], keep="first")
    out["stake"] = stake
    if check_df is not None:
        out = _attach_results(out, check_df, stake)
    sort_cols = [c for c in ["発走時間", "場コード", "R", "EV"] if c in out.columns]
    asc = [True, True, True, False][: len(sort_cols)]
    return out.sort_values(sort_cols, ascending=asc)


def _attach_results(out: pd.DataFrame, check_df: pd.DataFrame, stake: int):
    c = check_df.copy()
    for col in RACE_KEYS + ["馬番"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c["着順"] = pd.to_numeric(c["着順"], errors="coerce")
    c[FINAL_PLACE] = pd.to_numeric(c[FINAL_PLACE], errors="coerce")
    keys = RACE_KEYS + ["馬番"]
    for col in keys:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    merged = out.merge(c[keys + ["着順", FINAL_PLACE]], on=keys, how="left")
    merged["的中"] = (merged["着順"] <= 3).astype("Int64")
    merged["払戻"] = np.where(merged["着順"] <= 3, merged[FINAL_PLACE] * stake, 0.0)
    return merged


# --------------------------------------------------------------------------- #
# 出力
# --------------------------------------------------------------------------- #
def _venue_name(code):
    names = {1: "札幌", 2: "函館", 3: "福島", 4: "新潟", 5: "東京", 6: "中山",
             7: "中京", 8: "京都", 9: "阪神", 10: "小倉"}
    try:
        return names.get(int(code), str(code))
    except (ValueError, TypeError):
        return str(code)


def format_md(out, date, cache, ev_min, stake, checked, src_label):
    L = [
        f"# 複勝 買い目候補 — {date}",
        "",
        f"- 生成: {datetime.now().strftime('%Y-%m-%d %H:%M')} / モデル学習日: {cache.get('build_date','?')}",
        f"- 出馬表ソース: {src_label}",
        f"- 戦略: 芝・複勝・(オッズ+REQI+TB) EV≥{ev_min} / 1点 {stake}円",
        f"- 学習: {cache.get('n_train',0):,}件(過去TYB複勝オッズ) / TYB被覆 {cache.get('tyb_coverage',0)*100:.0f}%",
        "- 留意: バックテストに基づく候補。的中・収益は保証されない。投資は自己責任。",
        "",
    ]
    if len(out) == 0:
        L += ["## 本日の買い目候補: なし", "",
              "EV≥閾値を満たす馬がありませんでした（市場が効率的、または対象クラスの出走馬に過去6走以上の実績が不足）。"]
        return "\n".join(L)

    if checked and "払戻" in out.columns:
        n = len(out); hit = int(out["的中"].sum()); inv = n * stake
        ret = float(out["払戻"].sum())
        L += ["## 答え合わせ(過去日)", "",
              f"- 点数 {n} / 的中 {hit}（的中率 {hit/n*100:.1f}%）",
              f"- 投資 {inv:,}円 → 払戻 {ret:,.0f}円 / **回収率 {ret/inv*100:.1f}%**", ""]

    for gname in GRADE_GROUPS:
        sub = out[out["対象クラス"] == gname]
        if len(sub) == 0:
            continue
        L += [f"## {gname}（{len(sub)}点）", ""]
        head = "| 発走 | 場 | R | レース | 馬番 | 馬名 | 複勝ｵｯｽﾞ | 推定複勝率 | EV | 過去走 |"
        sep = "|:--|:--|--:|:--|--:|:--|--:|--:|--:|--:|"
        if checked and "的中" in sub.columns:
            head += " 着順 | 的中 | 払戻 |"
            sep += "--:|:--:|--:|"
        L += [head, sep]
        for _, r in sub.iterrows():
            tm = str(r.get("発走時間", "") or "").zfill(4)
            tt = f"{tm[:2]}:{tm[2:]}" if len(tm) == 4 and tm.isdigit() else "-"
            row = (f"| {tt} | {_venue_name(r['場コード'])} | {int(r['R'])} | "
                   f"{str(r.get('レース名','') or '')[:14]} | {int(r['馬番'])} | {r.get('馬名','')} | "
                   f"{r[TYB_PLACE]:.1f} | {r['p_place']*100:.1f}% | {r['EV']:.2f} | "
                   f"{int(r['prior_race_count'])} |")
            if checked and "的中" in sub.columns:
                fin = r.get("着順"); pay = r.get("払戻", 0) or 0
                fin_s = "—" if pd.isna(fin) else str(int(fin))
                mark = "○" if (pd.notna(fin) and fin <= 3) else "×"
                row += f" {fin_s} | {mark} | {pay:,.0f} |"
            L.append(row)
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="当日の複勝買い目候補を出力")
    ap.add_argument("--date", type=int, required=True, help="対象日 YYYYMMDD")
    ap.add_argument("--export-dir", default="export")
    ap.add_argument("--dataset-dir", default="export/dataset")
    ap.add_argument("--data-start", type=int, default=2010)
    ap.add_argument("--ev-min", type=float, default=1.0)
    ap.add_argument("--stake", type=int, default=100)
    ap.add_argument("--source", choices=["auto", "kyi", "sed"], default="auto",
                    help="出馬表ソース(auto=KYIあれば優先, sed=過去日テスト)")
    ap.add_argument("--retrain", action="store_true", help="モデルを再学習してキャッシュ更新")
    ap.add_argument("--check", action="store_true", help="過去日: 実着順で答え合わせ")
    ap.add_argument("--output-dir", default="results")
    a = ap.parse_args()

    export_dir = Path(a.export_dir)
    dataset_dir = Path(a.dataset_dir)

    cache = None
    if not a.retrain and CACHE_PATH.exists() and joblib is not None:
        cache = joblib.load(CACHE_PATH)
        if cache.get("before_date", 0) > a.date:
            print(f"⚠️ キャッシュ学習日({cache['before_date']})が対象日({a.date})より後。再学習します。")
            cache = None
        elif cache.get("asof") is not None and BLOOD not in cache["asof"].columns:
            print("⚠️ 旧キャッシュ(馬名キー)を検出。血統登録番号キーで再学習します。")
            cache = None
    if cache is None:
        print("モデル学習中（過去SED+TYB、初回は1-2分）...")
        cache = build_cache(export_dir, dataset_dir, a.date, a.data_start)

    today, src_label = load_today(export_dir, dataset_dir, a.date, a.source)
    check_df = None
    if a.check:
        try:
            sed = _load_sed_dataset(dataset_dir, a.date // 10000, a.date // 10000)
            sed["年月日"] = pd.to_numeric(sed["年月日"], errors="coerce")
            check_df = sed[sed["年月日"] == a.date].copy()
        except Exception as e:  # noqa: BLE001
            print(f"答え合わせ用SEDが見つかりません: {e}")

    out = make_picks(today, cache, a.ev_min, a.stake, check_df)
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = format_md(out, a.date, cache, a.ev_min, a.stake, a.check and check_df is not None, src_label)
    (out_dir / f"picks_{a.date}.md").write_text(md, encoding="utf-8")
    if len(out):
        cols = ["発走時間", "場コード", "R", "レース名", "馬番", "馬名", BLOOD, TYB_PLACE,
                "p_place", "EV", "prior_race_count", "対象クラス", "stake"]
        if a.check and "的中" in out.columns:
            cols += ["着順", "的中", "払戻"]
        out[[c for c in cols if c in out.columns]].to_csv(
            out_dir / f"picks_{a.date}.csv", index=False, encoding="utf-8-sig")

    print(f"\nWrote results/picks_{a.date}.md / .csv")
    print(f"  対象日 {a.date} / 出馬表 {src_label} / 出走(芝) {len(today)}頭 / 買い目 {len(out)}点")
    if len(out):
        for gname in GRADE_GROUPS:
            n = int((out["対象クラス"] == gname).sum())
            if n:
                print(f"   - {gname}: {n}点")
        if a.check and "払戻" in out.columns:
            inv = len(out) * a.stake
            print(f"  答え合わせ: 的中{int(out['的中'].sum())}/{len(out)} "
                  f"回収率 {out['払戻'].sum()/inv*100:.1f}%")


if __name__ == "__main__":
    main()
