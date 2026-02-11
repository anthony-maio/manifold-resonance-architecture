import plotly.graph_objects as go
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.use("Agg")


def render_manifold_plotly(graph: nx.Graph) -> go.Figure:
    if graph.number_of_nodes() == 0:
        fig = go.Figure()
        fig.add_annotation(text="No concepts explored yet", showarrow=False)
        return fig

    pos = nx.spring_layout(graph, seed=42, k=2.0)

    edge_x, edge_y = [], []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.8, color="#888"),
        hoverinfo="none",
        mode="lines",
    )

    node_x = [pos[n][0] for n in graph.nodes()]
    node_y = [pos[n][1] for n in graph.nodes()]
    stress_scores = [
        graph.nodes[n].get("stress_score", 0.0) for n in graph.nodes()
    ]
    labels = list(graph.nodes())

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=labels,
        textposition="top center",
        textfont=dict(size=9),
        marker=dict(
            size=12,
            color=stress_scores,
            colorscale=[[0, "#3b82f6"], [0.5, "#eab308"], [1, "#ef4444"]],
            colorbar=dict(title="Stress"),
            cmin=0, cmax=1,
            line=dict(width=1, color="#333"),
        ),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title="Knowledge Manifold",
            showlegend=False,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="white",
        ),
    )
    return fig


def export_manifold_matplotlib(graph: nx.Graph, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return

    pos = nx.spring_layout(graph, seed=42, k=2.0)
    stress = [graph.nodes[n].get("stress_score", 0.0) for n in graph.nodes()]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_nodes(
        graph, pos, ax=ax,
        node_color=stress, cmap=plt.cm.RdYlBu_r,
        vmin=0, vmax=1, node_size=300,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=7, font_family="serif")

    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu_r, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Epistemic Stress")
    ax.set_title("Knowledge Manifold", fontfamily="serif", fontsize=14)
    ax.axis("off")

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
