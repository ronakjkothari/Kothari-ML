# Examples

Six notebooks, each answering one question about the same credit card portfolio.
They are meant to be read in order, since later notebooks build on earlier ones.

| Notebook | Question | Algorithms |
|---|---|---|
| `00_data_audit.ipynb` | What is in the data, and what can it answer? | None |
| `01_payment_forecasting.ipynb` | How much will a cardholder pay next month? | Linear regression, regression tree, gradient boosting |
| `02_default_linear_and_knn.ipynb` | Which cardholders are most likely to default? | Logistic regression, KNN |
| `03_default_nonlinear_models.ipynb` | Do nonlinear models catch risk the linear model misses? | Classification tree, random forest, neural network |
| `04_customer_segments_pca_kmeans.ipynb` | What kinds of cardholders does the bank have? | PCA, k-means |
| `05_unusual_accounts_dbscan.ipynb` | Which accounts behave unusually? | DBSCAN |

Every modeling notebook follows the same nine sections: the question, the data
and its fitness, exploration, the split and baseline, the math, the
implementation, results with uncertainty, failure analysis, and a conclusion.

All of them use seed 438 for every split and model, so rerunning a notebook
reproduces its numbers exactly.
