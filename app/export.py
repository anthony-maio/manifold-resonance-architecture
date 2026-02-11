from pathlib import Path
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from app.views.manifold_view import export_manifold_matplotlib
from app.views.heatmap_view import export_heatmap_matplotlib


def export_all_figures(
    kg: KnowledgeGraph,
    dissonance_pairs: list[dict],
    concept: str,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    manifold_path = output_dir / "manifold.png"
    export_manifold_matplotlib(kg.graph, manifold_path)
    paths.append(manifold_path)

    heatmap_path = output_dir / f"heatmap_{concept.replace(' ', '_')}.png"
    export_heatmap_matplotlib(dissonance_pairs, heatmap_path, concept=concept)
    paths.append(heatmap_path)

    return paths
