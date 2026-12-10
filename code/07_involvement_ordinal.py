"""
Association between WOOZI's production involvement and within-eojeol breaks
(Section 4.5, Figure 3).

Involvement (L < L+M < L+M+A) is treated as ordinal only. Association: Spearman's
rho (asymptotic p) and Kendall's tau-b, with a permutation test for rho
(100,000 permutations) because the end groups have n = 2. Group differences:
Kruskal-Wallis. Outcomes: within-eojeol breaks per song and mean silence per song
(songs without within-eojeol breaks scored as 0), plus the break rate for reference.

Input : data/breaks.csv, data/song_metadata.csv (woozi_role)
Output: results/involvement_ordinal_by_song.csv, results/involvement_ordinal.md,
        figures/fig03_woozi_involvement.png (change with --out-dir)

Note: the column silence_duration_ms holds seconds.

Usage: python code/07_involvement_ordinal.py [--out-dir DIR] [--seed 0]
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
BREAKS_CSV = ROOT / "data/breaks.csv"
METADATA_CSV = ROOT / "data/song_metadata.csv"
OUT_CSV = ROOT / "results/involvement_ordinal_by_song.csv"
OUT_REPORT = ROOT / "results/involvement_ordinal.md"
DEFAULT_FIG_DIR = ROOT / "figures"

LEVEL = {"lyrics": 1, "lyrics_compose": 2, "lyrics_compose_arrange": 3}
LEVEL_LABEL = {1: "L", 2: "L+M", 3: "L+M+A"}
N_PERM = 100_000


def build_table() -> pd.DataFrame:
    breaks = pd.read_csv(BREAKS_CSV)
    meta = pd.read_csv(METADATA_CSV)
    unnat = breaks[breaks["break_type"] == "unnatural"]

    df = meta[["song_id", "title_en", "woozi_role"]].copy()
    df["level"] = df["woozi_role"].map(LEVEL)
    df["level_label"] = df["level"].map(LEVEL_LABEL)
    df["n_within_eojeol"] = (
        df["song_id"].map(unnat.groupby("song_id").size()).fillna(0).astype(int)
    )
    df["n_all_breaks"] = df["song_id"].map(breaks.groupby("song_id").size()).astype(int)
    df["rate_within_eojeol"] = df["n_within_eojeol"] / df["n_all_breaks"]
    # 平均無音長（秒）。語節内分断のない楽曲（song 2, 5）は 0 秒として含める
    df["mean_silence_sec"] = (
        df["song_id"]
        .map(unnat.groupby("song_id")["silence_duration_ms"].mean())
        .fillna(0.0)
    )
    return df


def perm_p_spearman(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int) -> float:
    """rho の両側並べ替え p 値（|rho_perm| >= |rho_obs| の割合）。"""
    rng = np.random.default_rng(seed)
    obs = stats.spearmanr(x, y).statistic
    xr = stats.rankdata(x)
    yr = stats.rankdata(y)
    count = 0
    for _ in range(n_perm):
        r = np.corrcoef(xr, rng.permutation(yr))[0, 1]
        if abs(r) >= abs(obs) - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def associations(df: pd.DataFrame, ycol: str, seed: int) -> dict:
    x = df["level"].to_numpy()
    y = df[ycol].to_numpy()
    sp = stats.spearmanr(x, y)
    kt = stats.kendalltau(x, y)  # tau-b
    groups = [g[ycol].to_numpy() for _, g in df.groupby("level")]
    kw = stats.kruskal(*groups)
    return {
        "rho": sp.statistic,
        "rho_p": sp.pvalue,
        "rho_p_perm": perm_p_spearman(x, y, N_PERM, seed),
        "tau": kt.statistic,
        "tau_p": kt.pvalue,
        "kw_H": kw.statistic,
        "kw_p": kw.pvalue,
        "n": len(df),
    }


def loo_sensitivity(df: pd.DataFrame, ycol: str) -> dict:
    """leave-one-out: 1曲ずつ除いたときの Spearman rho と p の範囲。"""
    rhos, ps = [], []
    for sid in df["song_id"]:
        sub = df[df["song_id"] != sid]
        r = stats.spearmanr(sub["level"], sub[ycol])
        rhos.append(r.statistic)
        ps.append(r.pvalue)
    return {"rho_min": min(rhos), "rho_max": max(rhos), "p_min": min(ps), "p_max": max(ps),
            "n_sig": sum(p < 0.05 for p in ps)}


def group_stats(df: pd.DataFrame, ycol: str) -> pd.DataFrame:
    return df.groupby("level")[ycol].agg(
        n="size", median="median", mean="mean", min="min", max="max"
    )


def make_figure(df: pd.DataFrame, fig_dir: pathlib.Path, seed: int) -> pathlib.Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.titlesize"] = 10
    plt.rcParams["figure.dpi"] = 150
    rng = np.random.default_rng(seed)

    panels = [
        ("n_within_eojeol", "Within-eojeol breaks per song", "(a) Number of breaks"),
        ("mean_silence_sec", "Mean silence duration per song (s)", "(b) Silence duration"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, (ycol, ylabel, title) in zip(axes, panels):
        for lv in (1, 2, 3):
            sub = df[df["level"] == lv]
            jitter = rng.uniform(-0.12, 0.12, size=len(sub)) if len(sub) > 2 else np.zeros(len(sub))
            ax.scatter(lv + jitter, sub[ycol], s=22, color="#4C72B0", alpha=0.75, zorder=3,
                       edgecolor="white", linewidth=0.5)
            med = sub[ycol].median()
            ax.hlines(med, lv - 0.25, lv + 0.25, color="#C44E52", linewidth=2, zorder=4)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"{LEVEL_LABEL[lv]}\n(n={int((df['level'] == lv).sum())})" for lv in (1, 2, 3)],
                           fontsize=8)
        ax.set_xlim(0.5, 3.5)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    # 凡例（点＝各曲、横線＝群の中央値）
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", color="#4C72B0", markersize=5, label="individual song"),
        Line2D([], [], color="#C44E52", linewidth=2, label="group median"),
    ]
    axes[0].legend(handles=handles, fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig03_woozi_involvement.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fmt_assoc(name: str, a: dict) -> str:
    return (
        f"| {name} | {a['rho']:.3f} | {a['rho_p']:.4f} | {a['rho_p_perm']:.4f} | "
        f"{a['tau']:.3f} | {a['tau_p']:.4f} | H={a['kw_H']:.3f}, p={a['kw_p']:.4f} | {a['n']} |"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = build_table()
    df.to_csv(OUT_CSV, index=False)

    res = {
        "語節内分断数": associations(df, "n_within_eojeol", args.seed),
        "平均無音長（秒）": associations(df, "mean_silence_sec", args.seed),
        "語節内分断率 r_un（参考）": associations(df, "rate_within_eojeol", args.seed),
    }
    loo = {
        "語節内分断数": loo_sensitivity(df, "n_within_eojeol"),
        "平均無音長（秒）": loo_sensitivity(df, "mean_silence_sec"),
        "語節内分断率 r_un（参考）": loo_sensitivity(df, "rate_within_eojeol"),
    }
    fig_path = make_figure(df, args.out_dir, args.seed)

    lines = [
        "# WOOZI関与レベルと語節内分断の関連（順序尺度による再分析）",
        "",
        "生成: `code/07_involvement_ordinal.py`",
        "",
        "## 方法",
        "",
        "- 関与レベル L < L+M < L+M+A を順序尺度として扱う（等間隔の仮定を置かない）。曲数は 2 / 14 / 2。",
        "- 関連: Spearman rho（漸近 p）・並べ替え検定 p（100,000 回・両側）・Kendall tau-b。群間差: Kruskal-Wallis。",
        "- 平均無音長は語節内分断のない 2 曲（만세・SIMPLE）を 0 秒として含める（n=18）。",
        "",
        "## 結果",
        "",
        "| 目的変数 | rho | p (asymp.) | p (perm.) | tau-b | p | Kruskal-Wallis | n |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, a in res.items():
        lines.append(fmt_assoc(name, a))
    sig = [k for k, a in res.items() if a["rho_p"] < 0.05]
    lines += [
        "",
        "### leave-one-out 感度分析（1 曲ずつ除外したときの Spearman rho / p の範囲）",
        "",
        "| 目的変数 | rho 範囲 | p 範囲 | p<0.05 となる除外パターン数 / 18 |",
        "|---|---|---|---|",
    ]
    for name, l in loo.items():
        lines.append(f"| {name} | {l['rho_min']:.3f} – {l['rho_max']:.3f} | {l['p_min']:.4f} – {l['p_max']:.4f} | {l['n_sig']} |")
    lines += [
        "",
        "### 解釈",
        "",
        "- 原稿の主目的変数（語節内分断数）と無音長は 5% 水準で有意ではない。単調な正の傾向（rho > 0）はあるが、"
        "両端群が n=2 であり、「関与レベルと語節内分断の間に有意な関連がある」とは主張しない（OLS の p=0.0378 は撤回）。",
        (f"- 参考の分断率は rho の漸近 p が {res['語節内分断率 r_un（参考）']['rho_p']:.3f} と境界的だが、"
         f"1 曲を除くだけで p は {loo['語節内分断率 r_un（参考）']['p_min']:.3f}–{loo['語節内分断率 r_un（参考）']['p_max']:.3f} の範囲で動き、"
         "有意/非有意が入れ替わる。事後的に目的変数を率へ差し替えることはせず、原稿では「有意ではない単調傾向」として統一して報告する。"
         if sig else "- 参考の分断率も有意ではない。"),
        "",
        "## 群別の記述統計",
        "",
    ]
    for ycol, title in [("n_within_eojeol", "語節内分断数（曲ごと）"), ("mean_silence_sec", "平均無音長（秒・曲ごと）")]:
        gs = group_stats(df, ycol)
        lines += [f"### {title}", "", "| 関与レベル | n | 中央値 | 平均 | 最小 | 最大 |", "|---|---|---|---|---|---|"]
        for lv, row in gs.iterrows():
            lines.append(
                f"| {LEVEL_LABEL[lv]} | {int(row['n'])} | {row['median']:.2f} | {row['mean']:.2f} | "
                f"{row['min']:.2f} | {row['max']:.2f} |"
            )
        lines.append("")
    lines += [
        "## 楽曲別",
        "",
        "| song | 関与 | 語節内分断数 | 全分断数 | 率 | 平均無音長(s) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df.sort_values(["level", "song_id"]).iterrows():
        lines.append(
            f"| {int(r.song_id):02d} {r.title_en} | {r.level_label} | {int(r.n_within_eojeol)} | "
            f"{int(r.n_all_breaks)} | {r.rate_within_eojeol:.3f} | {r.mean_silence_sec:.3f} |"
        )
    lines += [
        "",
        f"図: `{fig_path.relative_to(ROOT)}`（各曲の点＋群の中央値）",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for name, a in res.items():
        print(f"{name}: rho={a['rho']:.3f} p={a['rho_p']:.4f} (perm {a['rho_p_perm']:.4f}) "
              f"tau={a['tau']:.3f} p={a['tau_p']:.4f} KW p={a['kw_p']:.4f}")
    print(f"written: {OUT_CSV}\nwritten: {OUT_REPORT}\nwritten: {fig_path}")


if __name__ == "__main__":
    main()
