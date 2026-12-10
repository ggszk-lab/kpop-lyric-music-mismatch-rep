"""
Figure generation (Figure 1 and Figure 4 of the paper, plus supplementary plots).

Input : data/breaks.csv, data/song_metadata.csv
Output (figures/ by default; use --lang en for the paper's English labels):
  - fig01_unnatural_rate.png      Figure 1: within-eojeol break rate per song
  - fig02_morpheme_type.png       within- vs. between-morpheme share (supplementary)
  - fig04_break_position.png      Figure 4: break positions within songs
  - fig05_era_comparison.png      by era (supplementary)
  - fig06_position_comparison.png title track vs. B-side (supplementary)
Figure 3 is produced by 07_involvement_ordinal.py.

Usage: python code/04_generate_figures.py --lang en
"""

import argparse
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np


# ══════════════════════════════════════════════════════
# ラベル定義（言語別）
# ══════════════════════════════════════════════════════
LABELS = {
    "ja": {
        "fig01_xlabel":         "楽曲（不自然率の昇順）",
        "fig01_ylabel":         "不自然率 (%)",
        "fig01_threshold":      "20%",
        "fig02_within":         "形態素内分断\n（強不自然型）\n{:.1f}%",
        "fig02_between":        "形態素間分断\n（弱不自然型）\n{:.1f}%",
        "fig03_count_ylabel":   "不自然な分断回数（平均）",
        "fig03_silence_ylabel": "無音時間（平均, 秒）",
        "fig03_count_title":    "(a) 分断回数",
        "fig03_silence_title":  "(b) 無音時間",
        "fig04_xlabel":         "楽曲内相対位置",
        "fig04_ylabel":         "不自然な分断数",
        "fig05_count_ylabel":   "不自然な分断回数（平均）",
        "fig05_silence_ylabel": "無音時間（平均, 秒）",
        "fig05_count_title":    "(a) 分断回数",
        "fig05_silence_title":  "(b) 無音時間",
        "fig06_count_ylabel":   "不自然な分断回数（平均）",
        "fig06_silence_ylabel": "無音時間（平均, 秒）",
        "fig06_count_title":    "(a) 分断回数",
        "fig06_silence_title":  "(b) 無音時間",
        "ERA":  {"early": "初期", "mid": "中期", "late": "後期"},
        "POS":  {"title": "タイトル曲", "coupling": "カップリング曲"},
        "ROLE": {
            "lyrics":                 "作詞のみ",
            "lyrics_compose":         "作詞・作曲",
            "lyrics_compose_arrange": "作詞・作曲・編曲",
        },
        "ERA_ORDER":  ["初期", "中期", "後期"],
        "POS_ORDER":  ["タイトル曲", "カップリング曲"],
        "ROLE_ORDER": ["作詞のみ", "作詞・作曲", "作詞・作曲・編曲"],
        "ROLE_ROT":   15,
    },
    "en": {
        "fig01_xlabel":         "Song No. (Table 1), ascending by within-eojeol break rate",
        "fig01_ylabel":         "Within-eojeol break rate (%)",
        "fig01_threshold":      "20%",
        "fig02_within":         "Within-morpheme\n{:.1f}%",
        "fig02_between":        "Between-morpheme\n{:.1f}%",
        "fig03_count_ylabel":   "Mean number of within-eojeol breaks",
        "fig03_silence_ylabel": "Mean silence duration (s)",
        "fig03_count_title":    "(a) Number of breaks",
        "fig03_silence_title":  "(b) Silence duration",
        "fig04_xlabel":         "Relative position within song",
        "fig04_ylabel":         "Number of within-eojeol breaks",
        "fig05_count_ylabel":   "Mean number of within-eojeol breaks",
        "fig05_silence_ylabel": "Mean silence duration (s)",
        "fig05_count_title":    "(a) Number of breaks",
        "fig05_silence_title":  "(b) Silence duration",
        "fig06_count_ylabel":   "Mean number of within-eojeol breaks",
        "fig06_silence_ylabel": "Mean silence duration (s)",
        "fig06_count_title":    "(a) Number of breaks",
        "fig06_silence_title":  "(b) Silence duration",
        "ERA":  {"early": "Early", "mid": "Middle", "late": "Late"},
        "POS":  {"title": "Title track", "coupling": "B-side"},
        "ROLE": {
            "lyrics":                 "L",
            "lyrics_compose":         "L+M",
            "lyrics_compose_arrange": "L+M+A",
        },
        "ERA_ORDER":  ["Early", "Middle", "Late"],
        "POS_ORDER":  ["Title track", "B-side"],
        "ROLE_ORDER": ["L", "L+M", "L+M+A"],
        "ROLE_ROT":   0,
    },
}

DEFAULT_OUT = {
    "ja": "figures",
    "en": "figures",
}

ROOT = pathlib.Path(__file__).parents[1]
BAR_COLOR = "#4477AA"
BAR_COLOR2 = "#EE6677"
_SAVE_DPI = 300


# ══════════════════════════════════════════════════════
# フォント設定
# ══════════════════════════════════════════════════════
def setup_font(lang):
    if lang == "ja":
        _HIRAGINO_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
        _FALLBACK_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W0.ttc"
        font_path = _HIRAGINO_PATH if os.path.exists(_HIRAGINO_PATH) else _FALLBACK_PATH
        fm.fontManager.addfont(font_path)
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams["font.family"] = font_prop.get_name()
    else:
        # English: matplotlib default sans-serif
        plt.rcParams["font.family"] = "DejaVu Sans"

    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.titlesize"] = 10
    plt.rcParams["figure.dpi"] = 150


# ══════════════════════════════════════════════════════
# データ準備
# ══════════════════════════════════════════════════════
def prepare_data(L):
    breaks = pd.read_csv(ROOT / "data" / "breaks.csv")
    meta   = pd.read_csv(ROOT / "data" / "song_metadata.csv")

    unnat = breaks[breaks["break_type"] == "unnatural"].copy()

    # 不自然率テーブル
    total_cnt = breaks.groupby("song_id").size().rename("total")
    unnat_cnt = unnat.groupby("song_id").size().rename("unnatural")
    rate_df   = pd.concat([total_cnt, unnat_cnt], axis=1).fillna(0).reset_index()
    rate_df["unnatural"] = rate_df["unnatural"].astype(int)
    rate_df["rate"]      = rate_df["unnatural"] / rate_df["total"]
    rate_df = rate_df.merge(meta[["song_id", "title_ko", "era", "position",
                                  "woozi_role", "song_duration_sec"]], on="song_id")

    # 無音時間（秒）を付与
    # NOTE: カラム名は silence_duration_ms だが、実体は秒単位（min 0.065s〜max 2.182s）。
    # 旧版では誤って /1000 していたため y 軸が 0.0001 オーダーになっていた。修正済み。
    silence_avg = unnat.groupby("song_id")["silence_duration_ms"].mean()
    rate_df = rate_df.merge(silence_avg.rename("silence_avg_sec"), on="song_id", how="left")
    # 不自然分断ゼロの曲は 0 秒として算入（06_involvement_regression.py の回帰と同じ規約。
    # NaN のままだと群平均から黙って除外され、論文 Fig 2(b) が本文の回帰値とズレる）
    rate_df["silence_avg_sec"] = rate_df["silence_avg_sec"].fillna(0.0)

    # ラベル列（言語非依存の名前にしておく）
    rate_df["era_label"]  = rate_df["era"].map(L["ERA"])
    rate_df["pos_label"]  = rate_df["position"].map(L["POS"])
    rate_df["role_label"] = rate_df["woozi_role"].map(L["ROLE"])

    return breaks, meta, unnat, rate_df


# ══════════════════════════════════════════════════════
# 図1: 不自然率の楽曲別棒グラフ（18曲昇順）
# ══════════════════════════════════════════════════════
def fig01_unnatural_rate(L, fig_dir, rate_df):
    df = rate_df.sort_values("rate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 3.5))

    ax.bar(range(len(df)), df["rate"] * 100, color=BAR_COLOR, width=0.7)
    ax.axhline(20, color="red", linewidth=0.8, linestyle="--", label=L["fig01_threshold"])

    ax.set_xlabel(L["fig01_xlabel"], fontsize=9)
    ax.set_ylabel(L["fig01_ylabel"], fontsize=9)
    ax.set_xlim(-0.7, len(df) - 0.3)
    ax.set_ylim(0, 50)
    ax.set_xticks(range(len(df)))
    if L is LABELS["en"]:
        # 英語版: Table 1 の曲番号を x 軸に付ける
        ax.set_xticklabels([f"{int(s):02d}" for s in df["song_id"]], fontsize=7)
    else:
        ax.set_xticklabels([])
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_unnatural_rate.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig01 saved.")


# ══════════════════════════════════════════════════════
# 図2: 形態素間/内分断の円グラフ
# ══════════════════════════════════════════════════════
def fig02_morpheme_type(L, fig_dir, unnat):
    counts = unnat["morpheme_break_type"].value_counts()
    within  = counts.get("within", 0)
    between = counts.get("between", 0)
    total   = within + between

    labels = [
        L["fig02_within"].format(within / total * 100),
        L["fig02_between"].format(between / total * 100),
    ]
    sizes  = [within, between]
    colors = [BAR_COLOR, "#AABBCC"]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    wedges, _ = ax.pie(sizes, colors=colors, startangle=90,
                       wedgeprops={"linewidth": 0.5, "edgecolor": "white"})
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1, 0.5),
              fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_morpheme_type.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig02 saved.")


# ══════════════════════════════════════════════════════
# 図3: WOOZI関与度別の分断回数・無音時間（棒グラフ 2枚並べ）
# ══════════════════════════════════════════════════════
def fig03_woozi_involvement(L, fig_dir, rate_df):
    grp = rate_df.groupby("role_label").agg(
        count_avg=("unnatural", "mean"),
        silence_avg=("silence_avg_sec", "mean"),
    ).reindex(L["ROLE_ORDER"])

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))

    rot = L["ROLE_ROT"]
    ha = "right" if rot != 0 else "center"

    ax = axes[0]
    ax.bar(L["ROLE_ORDER"], grp["count_avg"], color=BAR_COLOR, width=0.5)
    ax.set_ylabel(L["fig03_count_ylabel"], fontsize=8)
    ax.tick_params(axis="x", labelsize=8, labelrotation=rot)
    if rot != 0:
        plt.setp(ax.get_xticklabels(), ha=ha)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig03_count_title"], fontsize=9)

    ax = axes[1]
    ax.bar(L["ROLE_ORDER"], grp["silence_avg"], color=BAR_COLOR, width=0.5)
    ax.set_ylabel(L["fig03_silence_ylabel"], fontsize=8)
    ax.tick_params(axis="x", labelsize=8, labelrotation=rot)
    if rot != 0:
        plt.setp(ax.get_xticklabels(), ha=ha)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig03_silence_title"], fontsize=9)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_woozi_involvement.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig03 saved.")


# ══════════════════════════════════════════════════════
# 図4: 分断発生位置のヒストグラム
# ══════════════════════════════════════════════════════
def fig04_break_position(L, fig_dir, unnat, meta):
    df = unnat.merge(meta[["song_id", "song_duration_sec"]], on="song_id")
    df["position_ratio"] = df["start_time_sec_reaper"] / df["song_duration_sec"]

    bins = np.arange(0, 1.1, 0.1)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(df["position_ratio"], bins=bins, color=BAR_COLOR, edgecolor="white",
            linewidth=0.5, rwidth=0.85)

    ax.set_xlabel(L["fig04_xlabel"], fontsize=9)
    ax.set_ylabel(L["fig04_ylabel"], fontsize=9)
    ax.set_xticks(bins)
    ax.set_xticklabels([f"{int(b * 100)}%" for b in bins], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_break_position.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig04 saved.")


# ══════════════════════════════════════════════════════
# 図5: 年代別比較（棒グラフ 2枚並べ）
# ══════════════════════════════════════════════════════
def fig05_era_comparison(L, fig_dir, rate_df):
    grp = rate_df.groupby("era_label").agg(
        count_avg=("unnatural", "mean"),
        silence_avg=("silence_avg_sec", "mean"),
    ).reindex(L["ERA_ORDER"])

    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))

    ax = axes[0]
    ax.bar(L["ERA_ORDER"], grp["count_avg"], color=BAR_COLOR, width=0.5)
    ax.set_ylabel(L["fig05_count_ylabel"], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig05_count_title"], fontsize=9)

    ax = axes[1]
    ax.bar(L["ERA_ORDER"], grp["silence_avg"], color=BAR_COLOR, width=0.5)
    ax.set_ylabel(L["fig05_silence_ylabel"], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig05_silence_title"], fontsize=9)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_era_comparison.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig05 saved.")


# ══════════════════════════════════════════════════════
# 図6: ポジション別比較（棒グラフ 2枚並べ）
# ══════════════════════════════════════════════════════
def fig06_position_comparison(L, fig_dir, rate_df):
    grp = rate_df.groupby("pos_label").agg(
        count_avg=("unnatural", "mean"),
        silence_avg=("silence_avg_sec", "mean"),
    ).reindex(L["POS_ORDER"])

    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))

    ax = axes[0]
    ax.bar(L["POS_ORDER"], grp["count_avg"], color=BAR_COLOR, width=0.4)
    ax.set_ylabel(L["fig06_count_ylabel"], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig06_count_title"], fontsize=9)

    ax = axes[1]
    ax.bar(L["POS_ORDER"], grp["silence_avg"], color=BAR_COLOR, width=0.4)
    ax.set_ylabel(L["fig06_silence_ylabel"], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(L["fig06_silence_title"], fontsize=9)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_position_comparison.png", dpi=_SAVE_DPI)
    plt.close(fig)
    print("fig06 saved.")


# ══════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Generate analysis figures (Japanese or English labels).")
    parser.add_argument("--lang", choices=["ja", "en"], default="ja",
                        help="Label language (default: ja)")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory. Defaults: "
                             f"{DEFAULT_OUT['ja']} for ja, {DEFAULT_OUT['en']} for en.")
    args = parser.parse_args()

    L = LABELS[args.lang]
    fig_dir = pathlib.Path(args.out_dir) if args.out_dir else ROOT / DEFAULT_OUT[args.lang]
    fig_dir.mkdir(parents=True, exist_ok=True)

    setup_font(args.lang)
    breaks, meta, unnat, rate_df = prepare_data(L)

    fig01_unnatural_rate(L, fig_dir, rate_df)
    fig02_morpheme_type(L, fig_dir, unnat)
    if args.lang == "en":
        # 英語版 fig03 は 07_involvement_ordinal.py（各曲の点＋群中央値）が正本（2026-09-25〜）
        print("fig03: skipped for en (generated by 07_involvement_ordinal.py).")
    else:
        fig03_woozi_involvement(L, fig_dir, rate_df)
    fig04_break_position(L, fig_dir, unnat, meta)
    fig05_era_comparison(L, fig_dir, rate_df)
    fig06_position_comparison(L, fig_dir, rate_df)
    print(f"\n[{args.lang}] 全6図を {fig_dir} に保存しました。")


if __name__ == "__main__":
    main()
