"""
Figure 2: time-localized within-eojeol breaks in the opening of song 18.

CODE ONLY - this script cannot be run from the public data. It needs the
separated vocal stem (copyrighted audio) and the eojeol strings of the breaks
(lyric text), neither of which can be redistributed. It is included to document
how Figure 2 was drawn. All time coordinates come from the annotations in
data/breaks.csv (REAPER onset, Praat onset, silence duration); silences are not
re-detected here. Panel (b) shows the short-time peak level with the -20 dB
detection threshold.

Non-public inputs (paths as expected by the script):
  - data/private/24_우연_vocals.wav   Demucs vocal stem of song 18
  - data/private/breaks_with_lyrics.csv  breaks.csv plus lyrics_before,
    lyrics_after and full_word columns
  - data/private/morphological_results.csv  analyzer output per eojeol
Korean labels in the figure are romanized with romanize_ko.py (Revised
Romanization, syllable by syllable) and the song is given by its official
English title, as in the paper.
Output: figures/fig07_example_song18.png, results/example_song18_breaks.md

Usage: python code/08_example_figure.py [--song 18] [--t0 0] [--t1 20] [--zoom 3.4 6.8]
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import soundfile as sf

from romanize_ko import romanize

ROOT = pathlib.Path(__file__).resolve().parents[1]
BREAKS_CSV = ROOT / "data/private/breaks_with_lyrics.csv"
MORPH_CSV = ROOT / "data/private/morphological_results.csv"
VOCALS = {18: ROOT / "data/private/24_우연_vocals.wav"}
SONG_TITLE = {18: "Coincidence (song 18)"}
FIG_DIR = ROOT / "figures"
OUT_REPORT = ROOT / "results/example_song18_breaks.md"

RED = "#C44E52"
GREY = "#6F6F6F"
BLUE = "#4C72B0"


def setup_font():
    # 韓国語表示: Noto Sans CJK（Linux）/ AppleGothic（macOS）を探す
    for name in ["Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans CJK HK", "AppleGothic", "Baekmuk Dotum"]:
        if any(f.name == name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = ["DejaVu Sans", name]
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans", name]
            break
    plt.rcParams["font.size"] = 9
    plt.rcParams["figure.dpi"] = 150


def load_breaks(song: int, t0: float, t1: float) -> pd.DataFrame:
    b = pd.read_csv(BREAKS_CSV)
    b = b[(b.song_id == song)].copy()
    # 表示区間: 無音区間の開始が [t0, t1] にあるもの
    b["t_start"] = np.where(b.break_type == "unnatural", b.start_time_sec_praat, b.start_time_sec_reaper)
    b = b[(b.t_start >= t0) & (b.t_start <= t1)]
    m = pd.read_csv(MORPH_CSV, encoding="utf-8-sig")
    m.columns = ["full_word", "morph", "noun"]
    morph_map = m.drop_duplicates("full_word").set_index("full_word")["morph"]
    b["morph"] = b.full_word.map(morph_map)
    return b.sort_values("t_start")


def peak_db(pk: np.ndarray, sr: int, win_ms: float = 20.0, hop_ms: float = 5.0):
    """pk = 全チャンネルの絶対値の最大（サンプルピーク）。窓内の最大値を dBFS で返す。"""
    win = int(sr * win_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    n = 1 + max(0, (len(pk) - win) // hop)
    idx = np.arange(n) * hop
    peak = np.array([pk[i:i + win].max() for i in idx])
    return idx / sr + win_ms / 2000, 20 * np.log10(peak + 1e-9)


def mmss(t: float) -> str:
    m = int(t // 60)
    return f"{m}:{t - 60 * m:06.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", type=int, default=18)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=20.0)
    ap.add_argument("--zoom", type=float, nargs=2, default=(3.4, 6.8))
    args = ap.parse_args()
    setup_font()

    y, sr = sf.read(VOCALS[args.song])
    pk = np.abs(y).max(axis=1) if y.ndim == 2 else np.abs(y)
    if y.ndim == 2:
        y = y.mean(axis=1)
    t = np.arange(len(y)) / sr
    b = load_breaks(args.song, args.t0, args.t1)
    un = b[b.break_type == "unnatural"]
    nat = b[b.break_type == "natural"]

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 0.85, 1.15], hspace=0.6)
    ax_w = fig.add_subplot(gs[0])
    ax_d = fig.add_subplot(gs[1], sharex=ax_w)
    ax_z = fig.add_subplot(gs[2])

    # (a) waveform + annotations
    sel = (t >= args.t0) & (t <= args.t1)
    ax_w.plot(t[sel], y[sel], color=BLUE, linewidth=0.3, alpha=0.9)
    ymax = np.abs(y[sel]).max() * 1.05
    ax_w.set_ylim(-ymax, ymax * 2.9)
    for i, (_, r) in enumerate(un.iterrows()):
        s, e = r.t_start, r.t_start + r.silence_duration_ms
        ax_w.axvspan(s, e, color=RED, alpha=0.22, lw=0)
        ax_d.axvspan(s, e, color=RED, alpha=0.22, lw=0)
        label = romanize(f"{r.lyrics_before}|{r.lyrics_after}")
        sub = "within-m." if r.morpheme_break_type == "within" else "between-m."
        ytxt = ymax * (1.15, 1.7, 2.25, 1.15, 2.25)[i % 5]  # 隣り合うラベルが重ならない段組み
        ax_w.annotate(f"{label}\n{r.silence_duration_ms * 1000:.0f} ms, {sub}",
                      xy=((s + e) / 2, ymax * 1.0), xytext=((s + e) / 2, ytxt),
                      ha="center", va="bottom", fontsize=8, color=RED,
                      arrowprops=dict(arrowstyle="-", color=RED, lw=0.6, alpha=0.7))
    for _, r in nat.iterrows():
        ax_w.axvline(r.t_start, color=GREY, linestyle="--", linewidth=0.8, alpha=0.9)
        ax_d.axvline(r.t_start, color=GREY, linestyle="--", linewidth=0.8, alpha=0.9)
    ax_w.set_ylabel("Amplitude (vocal stem)")
    ax_w.set_title(f"(a) {SONG_TITLE[args.song]}: {mmss(args.t0)}–{mmss(args.t1)}", loc="left", fontsize=10, pad=6)
    ax_w.tick_params(labelbottom=False)
    ax_w.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax_w.legend(handles=[Patch(color=RED, alpha=0.3, label="within-eojeol break (annotated silence)"),
                         Line2D([], [], color=GREY, linestyle="--", lw=0.8, label="eojeol-boundary break")],
                fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)

    # (b) peak level
    tt, db = peak_db(pk, sr)
    sel2 = (tt >= args.t0) & (tt <= args.t1)
    ax_d.plot(tt[sel2], db[sel2], color="black", linewidth=0.6)
    ax_d.axhline(-20, color=RED, linestyle=":", linewidth=1)
    ax_d.text(args.t0 - 0.9, -19, "−20 dB threshold", ha="left", va="bottom", fontsize=8, color=RED)
    ax_d.set_ylim(-60, 0)
    ax_d.set_ylabel("Level (dBFS)")
    ax_d.set_xlabel("Time (s)")
    ax_d.set_title("(b) Short-time peak level (20 ms window)", loc="left", fontsize=10)
    ax_d.spines[["top", "right"]].set_visible(False)

    # (c) spectrogram zoom on the first within-eojeol break
    z0, z1 = args.zoom
    selz = (t >= z0) & (t <= z1)
    ax_z.specgram(y[selz], NFFT=2048, Fs=sr, noverlap=1536, cmap="magma", vmin=-110, vmax=-30,
                  xextent=(z0, z1))
    ax_z.set_ylim(0, 5000)
    ax_z.set_ylabel("Frequency (Hz)")
    ax_z.set_xlabel("Time (s)")
    first = un.iloc[0]
    s, e = first.t_start, first.t_start + first.silence_duration_ms
    for x in (s, e):
        ax_z.axvline(x, color="white", linestyle="--", linewidth=0.9)
    ax_z.annotate(romanize(f"{first.lyrics_before} |"), xy=(s, 4500), xytext=(s - 0.05, 4500), ha="right", va="center",
                  color="white", fontsize=8)
    ax_z.annotate(romanize(f"| {first.lyrics_after}"), xy=(e, 4500), xytext=(e + 0.05, 4500), ha="left", va="center",
                  color="white", fontsize=8)
    ax_z.text((s + e) / 2, 2500, f"silence {first.silence_duration_ms:.2f} s\n{mmss(s)}–{mmss(e)}",
              ha="center", va="center", color="white", fontsize=8)
    ax_z.set_title(romanize(f"(c) Zoom: {first.full_word} → {first.lyrics_before}|{first.lyrics_after} "
                            f"[{first.morph}]"), loc="left", fontsize=10)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"fig07_example_song{args.song}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # report
    lines = [
        f"# 具体例図の座標一覧 — song {args.song} ({args.t0:.0f}–{args.t1:.0f} s)",
        "",
        "生成: `code/08_example_figure.py`。座標は `data/breaks.csv` の値（再検出なし）。",
        "",
        "| break_id | type | start (mm:ss.ms) | start (s, Praat/REAPER) | silence (ms) | eojeol → cut | morpheme type | KoNLPy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in b.iterrows():
        if r.break_type == "unnatural":
            lines.append(
                f"| {int(r.break_id)} | within-eojeol | {mmss(r.t_start)} | {r.t_start:.3f} | "
                f"{r.silence_duration_ms * 1000:.0f} | {r.full_word} → {r.lyrics_before}\\|{r.lyrics_after} | "
                f"{r.morpheme_break_type} | {r.morph} |"
            )
        else:
            lines.append(f"| {int(r.break_id)} | eojeol-boundary | {mmss(r.t_start)} | {r.t_start:.3f} | – | – | – | – |")
    lines += ["", f"図: `{out.relative_to(ROOT)}`"]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out}\nwritten: {OUT_REPORT}")


if __name__ == "__main__":
    main()
