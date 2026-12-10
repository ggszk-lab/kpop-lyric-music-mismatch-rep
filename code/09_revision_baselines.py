"""
Baselines and auxiliary statistics reported in Sections 4.2, 4.4 and 4.6.

  (1) Morpheme-boundary baseline: among the internal syllable boundaries of the
      eojeols with a within-eojeol break, the share that are boundaries between
      analyzer (MeCab-ko via KoNLPy) units, i.e. the between-morpheme share expected
      if cuts were placed uniformly over syllable boundaries; binomial test.
      REQUIRES NON-PUBLIC DATA (eojeol strings): skipped unless
      data/private/breaks_with_lyrics.csv and data/private/morphological_results.csv exist.
  (2) Chi-square test of the within-song position histogram against uniform,
      plus a per-song weighted version
  (3) Per-song statistics by era and track position
  (4) Mean silence vs. involvement, excluding the two songs without breaks
  (5) Spearman correlation of position and silence duration
  (6) Permutation p for Kruskal-Wallis
  (7) Number of within-eojeol silences shorter than 75 ms

Input : data/breaks.csv, data/song_metadata.csv
Output: results/revision_baselines.md

Usage: python code/09_revision_baselines.py
"""

import pathlib
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_baselines.md"
LEVEL = {"lyrics": 1, "lyrics_compose": 2, "lyrics_compose_arrange": 3}


def units(morph: str):
    return [re.sub(r"\(.*?\)", "", x).strip() for x in morph.split("+")]


def baseline_section(bl: pd.DataFrame, morph_csv: pathlib.Path):
    u = bl[bl.break_type == "unnatural"].reset_index(drop=True)
    mo = pd.read_csv(morph_csv, encoding="utf-8-sig")
    mo.columns = ["w", "morph", "noun"]
    assert (mo.w.values == u.full_word.values).all(), "morphological_results.csv must align row-wise with unnatural breaks"
    L = []
    rows = []
    for w, ms in zip(mo.w, mo.morph):
        us = units(ms)
        aligned = "".join(us) == w
        rows.append((w, len(w) - 1, len(us) - 1 if aligned else np.nan, aligned))
    df = pd.DataFrame(rows, columns=["w", "internal_b", "morph_b", "aligned"])
    a = df[df.aligned]
    base = a.morph_b.sum() / a.internal_b.sum()
    obs_k = int((u.morpheme_break_type[df.aligned] == "between").sum())
    obs_n = int(df.aligned.sum())
    bt = stats.binomtest(obs_k, obs_n, base)
    L += [
        "## (1) 形態素境界ベースライン",
        "",
        f"- 対象語節 159 のうち、KoNLPy 出力単位を連結すると表層形に一致する語節: {obs_n}"
        f"（残り {159 - obs_n} は縮約形〔예: 아낀다(VV+EC), 했(VV+EP)〕を含み音節境界に写像できない）",
        f"- その {obs_n} 語節の内部音節境界 {int(a.internal_b.sum())} 箇所のうち形態素境界: {int(a.morph_b.sum())}（**{base:.3f}**）",
        f"- 観測された between-morpheme の割合（同じ {obs_n} 語節）: {obs_k}/{obs_n} = **{obs_k/obs_n:.3f}**",
        f"- 二項検定（p0={base:.3f}）: p = {bt.pvalue:.3f} → 形態素境界への選好も忌避も検出されない",
        f"- 語節ごとの形態素境界割合の平均: {(a.morph_b / a.internal_b).mean():.3f}",
        "",
    ]
    return L


def main():
    b = pd.read_csv(ROOT / "data/breaks.csv")
    m = pd.read_csv(ROOT / "data/song_metadata.csv").set_index("song_id")
    u = b[b.break_type == "unnatural"].reset_index(drop=True)
    L = []

    # (1) morpheme-boundary baseline (needs non-public eojeol strings)
    priv_b = ROOT / "data/private/breaks_with_lyrics.csv"
    priv_m = ROOT / "data/private/morphological_results.csv"
    if priv_b.exists() and priv_m.exists():
        L += baseline_section(pd.read_csv(priv_b), priv_m)
    else:
        L += ["## (1) 形態素境界ベースライン", "", "- skipped: requires non-public eojeol strings (see docstring)", ""]
    # (2) position histogram
    pos = u.start_time_sec_reaper / u.song_id.map(m.song_duration_sec)
    h, _ = np.histogram(pos, bins=np.linspace(0, 1, 11))
    chi = stats.chisquare(h)
    w = 1 / u.song_id.map(u.groupby("song_id").size())
    hw, _ = np.histogram(pos, bins=np.linspace(0, 1, 11), weights=w)
    L += [
        "## (2) 曲内相対位置",
        "",
        f"- 10 分位ビンの度数: {h.tolist()}（一様期待 {len(u)/10:.1f}）",
        f"- 一様分布に対する χ²({len(h)-1}) = {chi.statistic:.2f}, p = {chi.pvalue:.3f} → 5% 水準で一様と区別できない",
        f"- 曲ごとに重み 1/n_song を付けた度数（曲数 16 に規格化）: {[round(float(x), 2) for x in hw]}",
        "",
    ]

    # (3) era / position per-song
    d = u.groupby("song_id").agg(n=("break_id", "size"), dur=("silence_duration_ms", "mean")).reindex(m.index)
    d["n"] = d["n"].fillna(0)
    d["era"] = m.era
    d["pos"] = m.position
    era = d.groupby("era").agg(n_mean=("n", "mean"), n_med=("n", "median"), dur_mean=("dur", "mean"), dur_med=("dur", "median")).loc[["early", "mid", "late"]]
    ps = d.groupby("pos").agg(n_mean=("n", "mean"), dur_mean=("dur", "mean"), dur_med=("dur", "median"))
    pooled = u.merge(m, left_on="song_id", right_index=True)
    bside_ex18 = pooled.query("position == 'coupling' and song_id != 18").silence_duration_ms.mean()
    L += ["## (3) 年代・トラック位置（曲ごとの統計。無音長は分断のある曲のみ）", "", era.round(3).to_markdown(), "", ps.round(3).to_markdown(), "",
          f"- 分断プール平均: B-side {pooled.query('position == \"coupling\"').silence_duration_ms.mean():.3f} s, title {pooled.query('position == \"title\"').silence_duration_ms.mean():.3f} s；song 18 を除く B-side: {bside_ex18:.3f} s", ""]

    # (4) duration rho excluding zero songs
    lv = m.woozi_role.map(LEVEL)
    dd = d.dropna(subset=["dur"])
    r4 = stats.spearmanr(lv[dd.index], dd.dur)
    # (5) pos-dur spearman
    r5 = stats.spearmanr(pos, u.silence_duration_ms)
    # (6) KW permutation
    x = lv.values; y = d.n.values
    H = stats.kruskal(*[y[x == k] for k in (1, 2, 3)]).statistic
    rng = np.random.default_rng(0); cnt = 0; nperm = 20000
    for _ in range(nperm):
        yp = rng.permutation(y)
        cnt += stats.kruskal(*[yp[x == k] for k in (1, 2, 3)]).statistic >= H - 1e-12
    # (7) sub-75 ms
    n75 = int((u.silence_duration_ms < 0.075).sum())
    L += [
        "## (4)–(7) 補助統計",
        "",
        f"- 平均無音長 × 関与レベル（分断ゼロの 2 曲を除く n=16）: Spearman ρ = {r4.statistic:.3f}, p = {r4.pvalue:.3f}",
        f"- 位置 × 無音長: Spearman ρ = {r5.statistic:.3f}, p = {r5.pvalue:.3f}（本文の Pearson r = −0.19 を置換）",
        f"- Kruskal–Wallis H = {H:.3f} の並べ替え p（{nperm} 回）= {(cnt + 1) / (nperm + 1):.3f}",
        f"- Praat 再測定で 75 ms 未満となった語節内分断: {n75} 件（最小 {u.silence_duration_ms.min()*1000:.0f} ms）",
        "",
    ]
    OUT.write_text("# Baselines and auxiliary statistics\n\nGenerated by `code/09_revision_baselines.py`\n\n" + "\n".join(L), encoding="utf-8")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
