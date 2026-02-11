import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

matplotlib.use("Agg")

LENS_ORDER = ["orthodox", "skeptic", "reformer", "bridger", "empiricist"]


def _build_matrix(dissonance_pairs: list[dict]) -> np.ndarray:
    n = len(LENS_ORDER)
    matrix = np.zeros((n, n))
    for pair in dissonance_pairs:
        i = LENS_ORDER.index(pair["lens_a"]) if pair["lens_a"] in LENS_ORDER else -1
        j = LENS_ORDER.index(pair["lens_b"]) if pair["lens_b"] in LENS_ORDER else -1
        if i >= 0 and j >= 0:
            matrix[i][j] = pair["nli_contradiction"]
            matrix[j][i] = pair["nli_contradiction"]
    return matrix


def render_heatmap_plotly(dissonance_pairs: list[dict], concept: str = "") -> go.Figure:
    matrix = _build_matrix(dissonance_pairs)
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    display = np.where(mask, matrix, np.nan)

    fig = go.Figure(data=go.Heatmap(
        z=display,
        x=LENS_ORDER,
        y=LENS_ORDER,
        colorscale=[[0, "#3b82f6"], [0.5, "#eab308"], [1, "#ef4444"]],
        zmin=0, zmax=1,
        colorbar=dict(title="Contradiction"),
        hoverongaps=False,
    ))
    fig.update_layout(
        title=f"Dissonance Heatmap: {concept}" if concept else "Dissonance Heatmap",
        xaxis_title="Lens",
        yaxis_title="Lens",
        yaxis_autorange="reversed",
    )
    return fig


def export_heatmap_matplotlib(
    dissonance_pairs: list[dict], path: Path, concept: str = "", dpi: int = 300,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = _build_matrix(dissonance_pairs)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    mask = np.tril(np.ones_like(matrix, dtype=bool))
    masked = np.ma.array(matrix, mask=mask)

    im = ax.imshow(masked, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(LENS_ORDER)))
    ax.set_yticks(range(len(LENS_ORDER)))
    ax.set_xticklabels(LENS_ORDER, rotation=45, ha="right", fontfamily="serif")
    ax.set_yticklabels(LENS_ORDER, fontfamily="serif")

    for i in range(len(LENS_ORDER)):
        for j in range(i + 1, len(LENS_ORDER)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax, label="NLI Contradiction Probability")
    title = f"Dissonance Heatmap: {concept}" if concept else "Dissonance Heatmap"
    ax.set_title(title, fontfamily="serif", fontsize=14)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
