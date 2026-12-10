"""
Per-song within-eojeol break rate (Section 4.1, Figure 1).

Input : data/breaks.csv, data/song_metadata.csv
Output: results/unnatural_rate.csv

"unnatural" in break_type denotes a within-eojeol break and "natural" an
eojeol-boundary break. Rate = within-eojeol breaks / all annotated breaks.

Usage: python code/01_unnatural_rate.py
"""

import pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BREAKS_CSV = ROOT / "data/breaks.csv"
METADATA_CSV = ROOT / "data/song_metadata.csv"
OUTPUT_CSV = ROOT / "results/unnatural_rate.csv"


def main():
    breaks = pd.read_csv(BREAKS_CSV)
    metadata = pd.read_csv(METADATA_CSV)

    # 楽曲ごとの全分断数・不自然分断数を集計
    total = breaks.groupby("song_id").size().rename("total_breaks")
    unnatural = (
        breaks[breaks["break_type"] == "unnatural"]
        .groupby("song_id")
        .size()
        .rename("unnatural_breaks")
    )

    stats = pd.concat([total, unnatural], axis=1).fillna(0).astype(
        {"total_breaks": int, "unnatural_breaks": int}
    )
    stats["natural_breaks"] = stats["total_breaks"] - stats["unnatural_breaks"]
    stats["unnatural_rate"] = (
        stats["unnatural_breaks"] / stats["total_breaks"]
    ).round(4)

    # メタデータと結合（song_id, title_ko, title_en, era, position, woozi_role）
    meta_cols = ["song_id", "title_ko", "title_en", "era", "position", "woozi_role"]
    result = metadata[meta_cols].merge(stats.reset_index(), on="song_id")
    result = result.sort_values("song_id").reset_index(drop=True)

    # 出力
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"保存先: {OUTPUT_CSV}")

    # 表示
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(result.to_string(index=False))

    # サマリー統計
    print("\n--- サマリー ---")
    print(f"楽曲数: {len(result)}")
    print(f"全分断数合計: {result['total_breaks'].sum()}")
    print(f"不自然分断数合計: {result['unnatural_breaks'].sum()}")
    overall_rate = result["unnatural_breaks"].sum() / result["total_breaks"].sum()
    print(f"全体不自然率: {overall_rate:.4f} ({overall_rate*100:.1f}%)")
    print(f"不自然率 平均（楽曲単位）: {result['unnatural_rate'].mean():.4f}")
    print(f"不自然率ゼロの楽曲: {result[result['unnatural_rate'] == 0]['title_ko'].tolist()}")


if __name__ == "__main__":
    main()
