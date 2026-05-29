from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from .config import PALETTE, TEXT, LIGHT_BG


def set_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": LIGHT_BG,
        "axes.edgecolor": "#d8d0c5",
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def savefig(path, dpi=160, bbox_inches="tight", facecolor="white"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=dpi, bbox_inches=bbox_inches, facecolor=facecolor)

def format_compact_number(x):
    abs_x = abs(x)
    if abs_x >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    elif abs_x >= 1_000:
        return f"{x / 1_000:.1f}K"
    else:
        return f"{x:.0f}"

def add_bar_labels(ax, formatter=None, padding=3, fontsize=9):
    """
    Add labels to the bars in a bar chart.
    """
    if formatter is None:
        formatter = lambda x: f"{x:,.0f}"

    for container in ax.containers:
        labels = []
        for bar in container:
            value = bar.get_height()
            if pd.isna(value):
                labels.append("")
            else:
                labels.append(formatter(value))

        ax.bar_label(
            container,
            labels=labels,
            padding=padding,
            fontsize=fontsize
        )

def add_point_label(ax, x, y, text, dx=6, dy=6, fontsize=9):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=fontsize
    )

def palette_for(items: Iterable[str]) -> dict:
    return {item: PALETTE[i % len(PALETTE)] for i, item in enumerate(sorted(items))}
