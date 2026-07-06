# Tag Entropy Difficulty

This repository contains a single difficulty method: normalized tag entropy for graph datasets.

## What It Measures

`tag_entropy_norm` is the Shannon entropy of the node tags in a graph, normalized by the maximum entropy for the distinct tags present in that graph.

If a graph has node tags $t_1, \dots, t_n$ with empirical probabilities $p_1, \dots, p_k$, the score is:

$$
H = -\sum_{i=1}^{k} p_i \log(p_i)
$$

$$
H_{norm} = \frac{H}{\log(k)}
$$

If a graph has no tags, or only one unique tag, `tag_entropy_norm` is set to `0`.

## How Node Tags Are Read

The script extracts node tags from graph features as follows:

- 1D features are treated as tag IDs directly.
- 2D features with one column are flattened and treated as tag IDs.
- Multi-column features use `argmax` across columns to produce one tag ID per node.

## Script

The implementation is in [difficulty_score/difficulty.py](difficulty_score/difficulty.py).

## Usage

Generate a CSV that includes `tag_entropy_norm`:

```bash
python difficulty_score/difficulty.py --dataset PROTEINS --output_csv CurBench/PROTEINS_difficulty.csv
```

## Output

The generated CSV includes `tag_entropy_norm` for each graph, which can be used directly as a difficulty column in curriculum experiments.