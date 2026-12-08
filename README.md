# Kothari-ML

Machine learning algorithms written from scratch in NumPy, with notebooks that
apply each one to a real question. Final project for CMOR 438 at Rice University.

**Status:** in progress.

## Goals

<!-- Write this yourself, in 3 to 5 sentences. -->

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone this
repository, and run this from the repository folder:

```
uv sync
```

## Run the tests

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Open the examples

```
uv run jupyter lab examples
```

## Package organization

| Subpackage | Contents |
|---|---|
| `kothari_ml.linear_models` | Linear regression, logistic regression |
| `kothari_ml.neural_networks` | Feed-forward neural network |
| `kothari_ml.neighbors` | K-nearest neighbors |
| `kothari_ml.trees` | Classification and regression trees |
| `kothari_ml.ensembles` | Random forest, gradient boosting |
| `kothari_ml.decomposition` | PCA |
| `kothari_ml.clustering` | K-means, DBSCAN |

## Notebook-to-algorithm map

| Notebook | Algorithms | Dataset | Status |
|---|---|---|---|
| 01 | Linear regression | Bike Sharing (daily) | Planned |
| 02 | Logistic regression, KNN, neural network | Credit card default | Planned |
| 03 | Classification tree, random forest | Credit card default | Planned |
| 04 | Regression tree, gradient boosting | Bike Sharing (hourly) | Planned |
| 05 | PCA, k-means | Wholesale customers | Planned |
| 06 | DBSCAN | USGS earthquakes | Planned |

## Data sources and licenses

See [data/README.md](data/README.md).

## Known limitations

To be written as each algorithm is finished.

## AI usage

See [AI_USAGE.md](AI_USAGE.md).
