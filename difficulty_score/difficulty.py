import argparse
import importlib
import csv
import math
import os
import random
import sys
from dataclasses import dataclass
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Tuple

import networkx as nx
from ogb.graphproppred import PygGraphPropPredDataset
from sklearn.model_selection import StratifiedKFold
from torch_geometric.utils import to_networkx

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CURBENCH_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "CurBench")
if CURBENCH_DIR not in sys.path:
    sys.path.insert(0, CURBENCH_DIR)

CURBENCH_GRAPH_MODULE = importlib.import_module("curbench.datasets.graph")
get_tudataset_dataset = CURBENCH_GRAPH_MODULE.get_tudataset_dataset

EPS = 1e-12
CSV_FIELDNAMES = [
    "graph_index",
    "label",
    "num_nodes",
    "num_edges",
    "triangles",
    "wedges",
    "graphlets3",
    "estimated_graphlets4_connected",
    "total_graphlets_est",
    "avg_clustering",
    "diameter_lcc",
    "tag_entropy_norm",
    "difficulty_raw_graphlet",
    "difficulty_raw_weighted",
    "difficulty_raw",
    "difficulty_0_1",
]

TU_DATASET_NAMES = {
    "mutag": "MUTAG",
    "nci1": "NCI1",
    "proteins": "PROTEINS",
    "dd": "DD",
    "ptc_mr": "PTC_MR",
}

OGBG_DATASET_NAMES = {
    "molhiv": "ogbg-molhiv",
}


@dataclass
class GraphRecord:
    g: nx.Graph
    label: int
    node_tags: List[int]


def _n_choose_k(n: int, k: int) -> int:
    if n < k:
        return 0
    return math.comb(n, k)


def count_triangles_and_wedges(graph: nx.Graph) -> Tuple[int, int]:
    triangles = sum(nx.triangles(graph).values()) // 3
    wedges = sum(math.comb(deg, 2) for _, deg in graph.degree() if deg >= 2) - 3 * triangles
    return int(triangles), int(wedges)


def safe_diameter(graph: nx.Graph) -> int:
    if graph.number_of_nodes() == 0:
        return 0
    if nx.is_connected(graph):
        return int(nx.diameter(graph))
    largest_component = max(nx.connected_components(graph), key=len)
    subgraph = graph.subgraph(largest_component)
    if subgraph.number_of_nodes() <= 1:
        return 0
    return int(nx.diameter(subgraph))


def normalized_tag_entropy(node_tags: List[int]) -> float:
    if not node_tags:
        return 0.0
    tag_counts = Counter(node_tags)
    total = float(len(node_tags))
    probs = [count / total for count in tag_counts.values()]
    entropy = -sum(p * math.log(p + EPS) for p in probs)
    max_entropy = math.log(len(tag_counts))
    if max_entropy == 0:
        return 0.0
    normalized = entropy / max_entropy
    return 0.0 if abs(normalized) < 1e-9 else normalized


def _extract_label(data: Any) -> int:
    label = getattr(data, "y", None)
    if label is None:
        raise ValueError("Dataset item is missing a label tensor.")
    return int(label.view(-1)[0].item())


def _extract_node_tags(data: Any) -> List[int]:
    features = getattr(data, "x", None)
    if features is None:
        return []

    features = features.detach().cpu()
    if features.ndim == 1:
        return [int(value) for value in features.tolist()]
    if features.size(1) == 1:
        return [int(value) for value in features.view(-1).tolist()]
    return [int(value) for value in features.argmax(dim=1).tolist()]


def _convert_data_to_record(data: Any) -> GraphRecord:
    graph = to_networkx(data, to_undirected=True)
    return GraphRecord(
        g=graph,
        label=_extract_label(data),
        node_tags=_extract_node_tags(data),
    )


def load_graph_records(dataset: str) -> Tuple[List[GraphRecord], Optional[List[int]]]:
    dataset_key = dataset.lower().replace("-", "_")

    if dataset_key in TU_DATASET_NAMES:
        pyg_dataset, _, _, _ = get_tudataset_dataset(TU_DATASET_NAMES[dataset_key])
        records = [_convert_data_to_record(pyg_dataset[idx]) for idx in range(len(pyg_dataset))]
        return records, None

    if dataset_key in OGBG_DATASET_NAMES:
        pyg_dataset = PygGraphPropPredDataset(name=OGBG_DATASET_NAMES[dataset_key], root="data/ogb")
        split_idx = pyg_dataset.get_idx_split()
        records = [_convert_data_to_record(pyg_dataset[idx]) for idx in range(len(pyg_dataset))]
        train_indices = [int(idx) for idx in split_idx["train"]]
        return records, train_indices

    raise ValueError(
        f"Unsupported dataset '{dataset}'. Supported datasets are: {', '.join(sorted(TU_DATASET_NAMES | OGBG_DATASET_NAMES))}"
    )


def estimate_connected_4_graphlets(graph: nx.Graph, samples: int, rng: random.Random) -> float:
    n = graph.number_of_nodes()
    total_4 = _n_choose_k(n, 4)
    if total_4 == 0:
        return 0.0

    if total_4 <= samples:
        connected = 0
        nodes = list(graph.nodes())
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    for l in range(k + 1, n):
                        sg = graph.subgraph([nodes[i], nodes[j], nodes[k], nodes[l]])
                        if nx.is_connected(sg):
                            connected += 1
        return float(connected)

    connected = 0
    nodes = list(graph.nodes())
    for _ in range(samples):
        sampled = rng.sample(nodes, 4)
        sg = graph.subgraph(sampled)
        if nx.is_connected(sg):
            connected += 1

    ratio = connected / float(samples)
    return ratio * float(total_4)


def _is_ogbg_dataset(dataset: str) -> bool:
    return dataset.lower().replace("-", "_") in OGBG_DATASET_NAMES


def build_difficulty_rows(
    records: List[GraphRecord],
    graphlet4_samples: int,
    seed: int,
    formula: Literal["graphlet", "weighted"],
    alpha_clustering: float,
    beta_diameter: float,
    gamma_tag_entropy: float,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    rows: List[Dict[str, Any]] = []

    for idx, record in enumerate(records):
        graph = record.g
        triangles, wedges = count_triangles_and_wedges(graph)
        graphlets3 = triangles + wedges
        est_graphlets4 = estimate_connected_4_graphlets(graph, graphlet4_samples, rng)
        total_graphlets_est = graphlets3 + est_graphlets4

        clustering = float(nx.average_clustering(graph)) if graph.number_of_nodes() > 0 else 0.0
        diameter = safe_diameter(graph)
        tag_entropy = normalized_tag_entropy(record.node_tags)

        graphlet_raw = math.log1p(total_graphlets_est)
        weighted_raw = graphlet_raw * (1.0 + alpha_clustering * clustering) + beta_diameter * math.log1p(diameter) + gamma_tag_entropy * tag_entropy

        raw_score = weighted_raw if formula == "weighted" else graphlet_raw

        rows.append(
            {
                "graph_index": idx,
                "label": record.label,
                "num_nodes": graph.number_of_nodes(),
                "num_edges": graph.number_of_edges(),
                "triangles": triangles,
                "wedges": wedges,
                "graphlets3": graphlets3,
                "estimated_graphlets4_connected": est_graphlets4,
                "total_graphlets_est": total_graphlets_est,
                "avg_clustering": clustering,
                "diameter_lcc": diameter,
                "tag_entropy_norm": tag_entropy,
                "difficulty_raw_graphlet": graphlet_raw,
                "difficulty_raw_weighted": weighted_raw,
                "difficulty_raw": raw_score,
            }
        )

    return rows


def normalize_difficulty(rows: List[Dict[str, Any]], fit_indices: Optional[List[int]] = None) -> None:
    if not rows:
        return

    if fit_indices is None:
        fit_rows = rows
    else:
        fit_rows = [rows[i] for i in fit_indices]
        if not fit_rows:
            raise ValueError("No fit rows provided for normalization.")

    min_raw = min(r["difficulty_raw"] for r in fit_rows)
    max_raw = max(r["difficulty_raw"] for r in fit_rows)
    denom = max_raw - min_raw

    for row in rows:
        if denom == 0:
            difficulty = 0.0
        else:
            difficulty = (row["difficulty_raw"] - min_raw) / denom
        row["difficulty_0_1"] = difficulty


def _find_ogbg_root(dataset: str) -> str:
    normalized_dataset = dataset.lower().replace('-', '_')
    candidates = [
        os.path.join('dataset', dataset),
        os.path.join('dataset', normalized_dataset),
        os.path.join('dataset', 'dataset', dataset),
        os.path.join('dataset', 'dataset', normalized_dataset),
    ]
    for path in candidates:
        if os.path.isdir(path) and os.path.isdir(os.path.join(path, 'raw')):
            return path
    raise FileNotFoundError(
        'OGBG dataset folder not found. Looked for: {}'.format(', '.join(candidates))
    )


def get_ogbg_scaffold_train_indices(dataset: str) -> List[int]:
    pyg_dataset = PygGraphPropPredDataset(name=OGBG_DATASET_NAMES[dataset.lower().replace('-', '_')], root="data/ogb")
    split_idx = pyg_dataset.get_idx_split()
    return [int(idx) for idx in split_idx["train"]]


def get_tu_fold_train_indices(labels: List[int], seed: int, fold_idx: int) -> List[int]:
    if fold_idx < 0 or fold_idx >= 10:
        raise ValueError("fold_idx must be in [0, 9] for TU datasets.")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    idx_list = []
    for idx in skf.split([0] * len(labels), labels):
        idx_list.append(idx)
    train_idx, _ = idx_list[fold_idx]
    return [int(i) for i in train_idx]

def write_csv(rows: List[Dict[str, Any]], output_csv: str) -> None:
    out_dir = os.path.dirname(output_csv)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute graphlet-based difficulty scores and export CSV")
    parser.add_argument("--dataset", type=str, default="PROTEINS", help="Dataset name (default: PROTEINS)")
    parser.add_argument("--output_csv", type=str, default="logs/PROTEINS_difficulty.csv", help="Output CSV path")
    parser.add_argument("--graphlet4_samples", type=int, default=2000, help="Random samples for 4-node graphlets")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for graphlet sampling")
    parser.add_argument("--formula", type=str, default="weighted", choices=["graphlet", "weighted"], help="Difficulty formula to normalize")
    parser.add_argument("--alpha_clustering", type=float, default=1.0, help="Weight for clustering term in weighted formula")
    parser.add_argument("--beta_diameter", type=float, default=0.15, help="Weight for diameter term in weighted formula")
    parser.add_argument("--gamma_tag_entropy", type=float, default=0.25, help="Weight for tag entropy term in weighted formula")
    parser.add_argument(
        "--normalization_scope",
        type=str,
        default="train",
        choices=["train", "global"],
        help="Normalization fit scope for difficulty_0_1. train=fit on train split only (leak-safe), global=fit on all graphs",
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=None,
        help="For TU datasets with normalization_scope=train, train fold index [0-9] used to fit min-max",
    )
    args = parser.parse_args()

    records, ogbg_train_indices = load_graph_records(args.dataset)

    rows = build_difficulty_rows(
        records=records,
        graphlet4_samples=args.graphlet4_samples,
        seed=args.seed,
        formula=args.formula,
        alpha_clustering=args.alpha_clustering,
        beta_diameter=args.beta_diameter,
        gamma_tag_entropy=args.gamma_tag_entropy,
    )

    if args.normalization_scope == "global":
        normalize_difficulty(rows, fit_indices=None)
        normalization_note = "global(all-graph)"
    else:
        if _is_ogbg_dataset(args.dataset):
            fit_indices = ogbg_train_indices
            normalization_note = f"train-only(ogbg scaffold train, n={len(fit_indices)})"
        else:
            if args.fold_idx is None:
                raise ValueError(
                    "For TU datasets with --normalization_scope train, provide --fold_idx [0-9] to avoid leakage."
                )
            labels = [record.label for record in records]
            fit_indices = get_tu_fold_train_indices(labels, seed=args.seed, fold_idx=args.fold_idx)
            normalization_note = f"train-only(TU fold {args.fold_idx}, n={len(fit_indices)})"

        normalize_difficulty(rows, fit_indices=fit_indices)

    write_csv(rows, args.output_csv)

    print(f"Saved difficulty CSV: {args.output_csv}")
    print(f"Formula: {args.formula}")
    print(f"Normalization: {normalization_note}")
    print(f"Graphs: {len(rows)}")
    if rows:
        avg_difficulty = sum(r["difficulty_0_1"] for r in rows) / len(rows)
        print(f"Average difficulty_0_1: {avg_difficulty:.6f}")
    else:
        print("Average difficulty_0_1: 0.000000")


if __name__ == "__main__":
    main()
