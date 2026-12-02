"""Shared matplotlib styling for pilot figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.layout_engine import ConstrainedLayoutEngine  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NODE_NOTE = "norm node is identical to norm mean here because every degree is homogeneous"
PRIMARY_TEXT = "budget sumB (sigma + sigma_delta = const), norm mean (A = L1/k1, B = L2/k2)"


def style_axis(ax) -> None:
    """Recessive grid and spines on the light surface."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def new_figure(ncols: int, width: float = 4.0, height: float = 3.6, **kw):
    """Figure with a light surface and a row of axes."""
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), squeeze=False, **kw)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.ravel():
        style_axis(ax)
    return fig, axes[0]


def _layout(fig, pad: float) -> None:
    """tight_layout, unless the figure already uses constrained layout."""
    if not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        fig.tight_layout(pad=pad)


def save_manuscript_and_preview(
    fig, stem, caption: str, dpi: int = 150, pad: float = 1.08, pad_inches: float = 0.1
) -> None:
    """Save stem.pdf without any caption (for the manuscript), then stem.png with it.

    The PDF is written first, on a white page, so the caption text that the
    preview carries never reaches the file that LaTeX includes. It carries no
    creation date, so regenerating from the same data gives the same bytes.
    pad (tight_layout, in font sizes) and pad_inches (white margin around the
    tight bounding box) keep their matplotlib defaults unless a figure needs more.
    """
    _layout(fig, pad)
    fig.savefig(
        f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="white",
        metadata={"CreationDate": None},
    )
    save_with_caption(fig, f"{stem}.png", caption, dpi=dpi, pad=pad)


def panel_label(ax, label: str) -> None:
    """Panel letter above the top-left corner of an axis."""
    ax.set_title(label, loc="left", fontsize=8, color=INK, pad=3)


def save_with_caption(fig, path, caption: str, dpi: int = 150, pad: float = 1.08) -> None:
    """Attach the caption under the axes and save."""
    _layout(fig, pad)
    fig.text(0.01, -0.02, caption, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
