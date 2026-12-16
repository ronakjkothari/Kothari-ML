# `kothari_ml`

Machine learning algorithms written from scratch with NumPy. scikit-learn is
used only in the tests, as an answer key.

## Shared conventions

- **Settings in the constructor, learning in `fit`.** Invalid settings raise
  `ValueError` immediately.
- **Fitted state ends in `_`.** For example `coef_`, `feature_importances_` or
  `cluster_centers_`. Calling `predict` or `transform` before `fit` raises
  `kothari_ml.NotFittedError`.
- **Validated inputs.** Features must be a 2D numeric array (a DataFrame works)
  with no NaN or infinite values, and new data must have the same number of
  columns as the training data.
- **Reproducible randomness.** Every random step takes `random_state`.
- **Classifiers return probabilities** from `predict_proba` with one column per
  class, in the order of `classes_`.

## Modules

| Module | What it holds | Key idea |
|---|---|---|
| `linear_models/` | `LinearRegression`, `LogisticRegression` | Weighted sums; minimize squared error or log loss |
| `neighbors/` | `KNeighborsClassifier`, `KNeighborsRegressor` | Predict from the closest training rows |
| `trees/` | `DecisionTreeClassifier`, `DecisionTreeRegressor` | Repeated yes/no splits that make groups purer |
| `ensembles/` | `RandomForestClassifier`, `GradientBoostingRegressor` | Average many randomized trees, or add small trees that fix residuals |
| `neural_networks/` | `MLPClassifier` | Layers of weighted sums and ReLU bends, trained by backpropagation |
| `decomposition/` | `PCA` | Directions of greatest variance from the SVD |
| `clustering/` | `KMeans`, `DBSCAN` | Groups around centers, or groups of dense points plus noise |
| `preprocessing.py` | `StandardScaler` | Mean 0 and standard deviation 1, learned from training rows only |
| `model_selection.py` | `train_test_split`, `k_fold_indices` | Reproducible, optionally stratified splits |
| `metrics.py` | Regression, classification and clustering scores | Includes ROC AUC by ranks and the silhouette score |
| `data.py` | `load_credit_default`, `prepare_features` | One loader and one cleaning recipe for every notebook |
| `_validation.py` | Input checks and `NotFittedError` | Shared by every model |
