"""
Silence durations of within-eojeol breaks (Section 4.6).

Input : data/breaks.csv, data/song_metadata.csv (song_duration_sec)
Output: results/silence_duration_by_song.csv, results/silence_duration_analysis.md,
        results/fig_silence_duration.png

Note: the column silence_duration_ms actually holds seconds (0.065-2.182 s);
this script multiplies by 1000. Silences of eojeol-boundary breaks were not
measured (Praat measurements were made for within-eojeol breaks only).

Usage: python code/05_silence_duration.py
"""

import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BREAKS_CSV = ROOT / "data/breaks.csv"
METADATA_CSV = ROOT / "data/song_metadata.csv"
OUT_CSV = ROOT / "results/silence_duration_by_song.csv"
OUT_REPORT = ROOT / "results/silence_duration_analysis.md"
OUT_FIG = ROOT / "results/fig_silence_duration.png"

_HIRAGINO_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
_FALLBACK_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def setup_font():
    for p in (_HIRAGINO_PATH, _FALLBACK_PATH):
        if os.path.exists(p):
            fm.fontManager.addfont(p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
            break
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.unicode_minus"] = False


def pct(s, q):
    return float(np.percentile(s, q))


def main():
    breaks = pd.read_csv(BREAKS_CSV)
    meta = pd.read_csv(METADATA_CSV)

    unnat = breaks[breaks["break_type"] == "unnatural"].copy()
    # カラム名は _ms だが実体は秒。ms に統一。
    unnat["silence_ms"] = unnat["silence_duration_ms"].astype(float) * 1000.0

    # 楽曲内相対位置（REAPER値 ÷ 楽曲長, 0.0〜1.0）
    dur = meta.set_index("song_id")["song_duration_sec"]
    unnat["position"] = unnat.apply(
        lambda r: r["start_time_sec_reaper"] / dur[r["song_id"]], axis=1
    )

    s = unnat["silence_ms"]

    # ── 全体統計 ───────────────────────────────────
    overall = {
        "n": int(len(s)),
        "min": s.min(), "p25": pct(s, 25), "median": s.median(),
        "mean": s.mean(), "p75": pct(s, 75), "p90": pct(s, 90), "max": s.max(),
    }

    # ── 形態素タイプ別（between=形態素間/弱, within=形態素内/強）─
    by_type = unnat.groupby("morpheme_break_type")["silence_ms"].agg(
        ["count", "median", "mean", "max"]
    )

    # ── 位置×長さ ────────────────────────────────
    r_pos = unnat[["position", "silence_ms"]].corr().iloc[0, 1]
    bins = [(0, 1 / 3, "前半"), (1 / 3, 2 / 3, "中盤"), (2 / 3, 1.01, "後半")]
    thirds = []
    for lo, hi, lab in bins:
        v = unnat.loc[(unnat["position"] >= lo) & (unnat["position"] < hi), "silence_ms"]
        thirds.append((lab, len(v), v.median(), v.mean()))

    # ── 楽曲別 ───────────────────────────────────
    per_song = (
        unnat.groupby("song_id")["silence_ms"]
        .agg(["count", "median", "mean", "max"])
        .rename(columns={"count": "unnatural_breaks"})
    )
    meta_cols = ["song_id", "title_ko", "title_en", "era", "position"]
    per_song = (
        meta[meta_cols]
        .merge(per_song.reset_index(), on="song_id", how="inner")
        .sort_values("median", ascending=False)
        .round(1)
    )

    # ── 最長の分断 top10 ──────────────────────────
    top = unnat.sort_values("silence_ms", ascending=False).head(10)[
        ["song_id", "break_id", "silence_ms", "position",
         "morpheme_break_type"]
    ].round({"silence_ms": 0, "position": 3})

    # ── 出力: CSV ────────────────────────────────
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    per_song.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # ── 出力: 図 ─────────────────────────────────
    setup_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.hist(s, bins=30, color="#4477aa", edgecolor="white")
    ax1.axvline(s.median(), color="#cc3311", ls="--", lw=1.2,
                label=f"中央値 {s.median():.0f}ms")
    ax1.set_xlabel("無音長 (ms)")
    ax1.set_ylabel("分断数")
    ax1.set_title("(a) 不自然分断の無音長分布")
    ax1.legend(fontsize=8)
    ax2.scatter(unnat["position"], s, s=14, alpha=0.6, color="#228833")
    ax2.set_xlabel("楽曲内相対位置 (0=冒頭, 1=末尾)")
    ax2.set_ylabel("無音長 (ms)")
    ax2.set_title(f"(b) 位置 × 無音長 (r={r_pos:.2f})")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)

    # ── 出力: レポート ────────────────────────────
    lines = []
    lines.append("# 無音長（切断の長さ）分析 \n")
    lines.append("生成: `code/05_silence_duration.py`")
    lines.append("対象: 不自然分断 159件（自然分断843件は無音未測定のため対象外）\n")
    lines.append("> 注: `silence_duration_ms` はカラム名に反し実体が秒。本分析は ms 換算。\n")

    lines.append("## 1. どの程度の長さか（全体分布）\n")
    lines.append("| 指標 | 値 (ms) |")
    lines.append("|---|---|")
    for k in ["n", "min", "p25", "median", "mean", "p75", "p90", "max"]:
        lines.append(f"| {k} | {overall[k]:.0f} |")
    lines.append("")
    lines.append(
        f"中央値 **{overall['median']:.0f}ms**・平均 {overall['mean']:.0f}ms。"
        f"最小 {overall['min']:.0f}ms 〜 最大 **{overall['max']:.0f}ms** と長い尾を持つ"
        f"（p90={overall['p90']:.0f}ms）。\n"
    )

    lines.append("## 2. 不自然さの強弱で長さは違うか（形態素タイプ別）\n")
    lines.append("| タイプ | n | 中央値(ms) | 平均(ms) | 最大(ms) |")
    lines.append("|---|---|---|---|---|")
    name = {"between": "形態素間（弱不自然）", "within": "形態素内（強不自然）"}
    for t, row in by_type.iterrows():
        lines.append(
            f"| {name.get(t, t)} | {int(row['count'])} | "
            f"{row['median']:.0f} | {row['mean']:.0f} | {row['max']:.0f} |"
        )
    lines.append("")
    lines.append(
        "→ 中央値はほぼ同等で、**無音長は不自然さの強弱（形態素間/内）を区別しない**。"
        "「強く不自然なら長く切る」という単純な対応は見られない。\n"
    )

    lines.append("## 3. どの位置で長く切れるか\n")
    lines.append(f"- 位置 × 無音長の相関 r = **{r_pos:.2f}**（弱い負）。\n")
    lines.append("| 区間 | n | 中央値(ms) | 平均(ms) |")
    lines.append("|---|---|---|---|")
    for lab, n, med, mean in thirds:
        lines.append(f"| {lab} | {n} | {med:.0f} | {mean:.0f} |")
    lines.append("")
    lines.append(
        "→ 中央値は全区間でほぼ一定。前半の平均だけ高いのは下記の外れ値（song18）に牽引されたもの。"
        "**「サビ」等のセクション単位の分析にはセクション・アノテーションが別途必要**"
        "（現データは0–1の連続位置のみ）。\n"
    )

    lines.append("## 4. 最長の分断 top10\n")
    lines.append("| song | break | 無音(ms) | 位置 | 型 |")
    lines.append("|---|---|---|---|---|")
    for _, r in top.iterrows():
        lines.append(
            f"| {int(r['song_id'])} | {int(r['break_id'])} | {r['silence_ms']:.0f} | "
            f"{r['position']:.3f} | "
            f"{r['morpheme_break_type']} |"
        )
    lines.append("")
    lines.append(
        "→ 1秒超の長い分断は **song18 に集中**。"
        "長い分断は全曲一様でなく特定曲の表現選択である可能性。\n"
    )

    lines.append("## 5. 限界\n")
    lines.append("- 自然分断は無音未測定 → **不自然 vs 自然の長さ比較は不可**。")
    lines.append("- セクション（サビ/Aメロ等）ラベルが無く、位置は連続値のみ。")
    lines.append("- N=159（16曲）の小標本。\n")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")

    # ── コンソール要約 ────────────────────────────
    print(f"保存: {OUT_CSV}")
    print(f"保存: {OUT_REPORT}")
    print(f"保存: {OUT_FIG}")
    print("\n--- 無音長(ms) 全体 ---")
    for k in ["n", "min", "median", "mean", "p90", "max"]:
        print(f"  {k:>6}: {overall[k]:.0f}")
    print(f"位置×長さ r={r_pos:.2f}")


if __name__ == "__main__":
    main()
