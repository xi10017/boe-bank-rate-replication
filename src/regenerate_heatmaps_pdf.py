"""
Regenerate rolling window heatmaps (PDF + PNG) from existing CSV matrices.

Output: results/.../matrices/pvalue_heatmap_{raw,fdr,bonferroni}.pdf|.png
Layout: time windows on y-axis, predictors on x-axis (no transpose).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from confs import (
    file_name,
    granger_causality_prefix,
    response_var,
    result_dir,
    rolling_window_folder_name,
)
from pvalue_heatmap_plot import save_pvalue_heatmap


def main() -> None:
    print("Regenerating rolling window heatmaps (windows × predictors)...")
    matrix_dir = (
        Path(result_dir)
        / granger_causality_prefix
        / response_var
        / rolling_window_folder_name
        / "matrices"
    )
    if not matrix_dir.exists():
        raise FileNotFoundError(f"Matrix directory not found: {matrix_dir}")

    for method in ("raw", "fdr", "bonferroni"):
        csv_file = matrix_dir / f"pvalue_matrix_{method}.csv"
        if not csv_file.exists():
            print(f"Warning: {csv_file} not found, skipping...")
            continue
        print(f"Loading {method} matrix...")
        matrix_df = pd.read_csv(csv_file, index_col=0)
        out = matrix_dir / f"pvalue_heatmap_{method.lower()}.pdf"
        save_pvalue_heatmap(
            matrix_df,
            method.upper(),
            out,
            response_var=response_var,
            data_file=file_name,
            cell_fontsize=11,
            label_fontsize=11,
        )
        print(f"✓ {method} heatmap saved to {out} and {out.with_suffix('.png')}")

    print(f"\n✓ All heatmaps regenerated.\nLocation: {matrix_dir}")


if __name__ == "__main__":
    main()
