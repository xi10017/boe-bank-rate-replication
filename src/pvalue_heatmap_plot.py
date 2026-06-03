"""Shared rolling-window p-value heatmap layout for publication."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap


def prepare_pvalue_matrix(matrix_df: pd.DataFrame) -> pd.DataFrame:
    """Return numeric matrix: rows = time windows, columns = predictor variables."""
    plot_df = matrix_df.drop("Proportion_Significant", errors="ignore").copy()
    for col in plot_df.columns:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    return plot_df


def save_pvalue_heatmap(
    matrix_df: pd.DataFrame,
    method: str,
    output_path: Path,
    *,
    response_var: str = "",
    data_file: str = "",
    cell_fontsize: float = 11,
    label_fontsize: float = 11,
    title_fontsize: float = 15,
) -> None:
    """
    Heatmap with predictor variables on the x-axis and time windows on the y-axis.
    CSV matrices are stored windows × variables; no transpose.
    """
    plot_df = prepare_pvalue_matrix(matrix_df)
    n_windows, n_vars = plot_df.shape

    fig_width = max(12, n_vars * 1.55)
    fig_height = max(14, n_windows * 0.48)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    colors = ["#2E86AB", "#C73E1D"]
    cmap = ListedColormap(colors)
    significance_mask = plot_df < 0.05

    im = ax.imshow(
        significance_mask.astype(int),
        cmap=cmap,
        aspect="auto",
        vmin=0,
        vmax=1,
        origin="upper",
    )

    ax.set_xticks(np.arange(-0.5, n_vars, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_windows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)

    ax.set_xticks(range(n_vars))
    ax.set_yticks(range(n_windows))
    ax.set_xticklabels(
        plot_df.columns,
        rotation=45,
        ha="right",
        fontsize=label_fontsize,
        fontweight="bold",
    )
    ax.set_yticklabels(plot_df.index, fontsize=label_fontsize - 1, fontweight="bold")

    terms_ever_significant = significance_mask.any(axis=0).sum()
    proportion_significant = terms_ever_significant / n_vars if n_vars else 0.0

    title = f"P-Value Heatmap — {method.upper()} Corrected"
    if response_var:
        title += f"\n{response_var}"
    if data_file:
        title += f" ({data_file})"
    title += (
        f"\nProportion Significant: {proportion_significant:.3f} "
        f"({terms_ever_significant}/{n_vars})"
    )
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=16)
    ax.set_xlabel("Predictor Variables", fontsize=label_fontsize + 1, fontweight="bold")
    ax.set_ylabel("Time Windows", fontsize=label_fontsize + 1, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
    cbar.set_ticks([0.25, 0.75])
    cbar.set_ticklabels(["Not Significant\n(p ≥ 0.05)", "Significant\n(p < 0.05)"])
    cbar.ax.tick_params(labelsize=label_fontsize - 1)

    for i in range(n_windows):
        for j in range(n_vars):
            value = plot_df.iloc[i, j]
            if np.isnan(value):
                continue
            text = f"{value:.3f}" if value < 1.0 else "1.000"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if significance_mask.iloc[i, j] else "black",
                fontsize=cell_fontsize,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        format="pdf",
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
        dpi=300,
    )
    png_path = output_path.with_suffix(".png")
    fig.savefig(
        png_path,
        format="png",
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
        dpi=300,
    )
    plt.close(fig)
