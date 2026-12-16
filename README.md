# Kothari-ML

Machine learning algorithms written from scratch in NumPy and applied to credit
card default risk. Final project for CMOR 438 at Rice University.

**Status:** complete. Ten algorithms in `src/kothari_ml`, 168 tests, and six
executed notebooks in `examples/`.

## Goals

I have been fascinated by risk for as long as I can remember, well before I
ever applied it to finance. It is one of the most misunderstood concepts out
there in my personal opinion. Some people use it as a tool and others see it as a weapon, and they are both right in their own way. A little risk can take you places you could never
reach on your own, while too much of it can make you fall farther and faster
than you ever expected. I have watched my own plans go exactly the way I wanted
them to, and I have watched them crash and burn, which is why I am always
conscious of what I am putting on the line whenever I make a decision.

Finance, the field I have chosen to pursue, turns risk into something far more
numeric. It drives everything from how a company is valued to whether a single
applicant gets approved. During my internship on Microsoft's FP&A team, I saw
firsthand that even a company many people consider low risk makes large,
deliberate bets, and that how those bets are managed matters just as much as the
bets themselves.

In my opinion, the most down-to-earth and measurable form of risk is consumer
lending. Many people depend on a credit card to support themselves and their
families, and the lender has to keep offering that service while still making
money when some cardholders simply do not pay. This project uses the Default of
Credit Card Clients dataset, which covers 30,000 cardholders in Taiwan, to
uncover the patterns that separate reliable borrowers from risky ones. My hope
is that those patterns can help a lender extend credit to more of the people
who deserve it while putting less of its capital behind high-risk accounts.

I built this with two readers in mind: a risk-management team within a bank's
lending division, and a startup trying to bring lending to a town that does not
have it yet. Both depend on knowing which questions to ask prospective
cardholders, and more information is always better. The notebooks work through
the questions I care about most:

- How much will a cardholder pay next month?
- Which cardholders are most likely to default?
- Do more flexible models catch risk that a simple linear model misses?
- What kinds of cardholders does a lender have, and how risky is each group?
- Which accounts behave unusually?

I wrote every algorithm in this package myself, using only NumPy. Building a model from the ground up and fixing bugs as they
come up builds trust, because I have lifted the hood and can see exactly how it
works and adjust the parts that do not work well. That is something I cannot do
with a library. scikit-learn appears only in the tests, where it serves as a
trusted answer key for my implementations. Building the models this way also
lets my knowledge grow in machine learning and in risk management at the same
time.

By the end of this project, I want to understand the card lending space far
better than I do today, including the different customer segments and the level
of risk attached to each one. Just as importantly, I want to be able to answer
those questions, along with the ones I have not thought of yet, using code that
I built myself.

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

## Open and run the examples

The notebooks are saved with their outputs, so they can be read directly on
GitHub. To run them yourself:

```
uv run jupyter lab examples
```

Then open a notebook and choose **Run > Run All Cells**. Every notebook loads
the data from `data/Credit_Card_Default.csv`, so no download is needed. To
execute all six from the command line, the same check CI runs:

```
uv run pytest --nbmake examples
```

The full set takes about four minutes on a laptop.

## Package organization

Every model follows the same pattern: settings go in the constructor, `fit`
learns from data and stores what it learned in attributes ending in `_`, and
`predict`, `predict_proba` or `transform` use those attributes. Inputs are
checked at every boundary, and using a model before `fit` raises
`NotFittedError`. Every random step takes a `random_state` seed.

| Module | Contents |
|---|---|
| `kothari_ml.linear_models` | `LinearRegression` (normal equation or gradient descent), `LogisticRegression` |
| `kothari_ml.neural_networks` | `MLPClassifier` (ReLU hidden layers, backpropagation, momentum) |
| `kothari_ml.neighbors` | `KNeighborsClassifier`, `KNeighborsRegressor` |
| `kothari_ml.trees` | `DecisionTreeClassifier` (Gini or entropy), `DecisionTreeRegressor` |
| `kothari_ml.ensembles` | `RandomForestClassifier`, `GradientBoostingRegressor` |
| `kothari_ml.decomposition` | `PCA` |
| `kothari_ml.clustering` | `KMeans` (k-means++), `DBSCAN` |
| `kothari_ml.preprocessing` | `StandardScaler` |
| `kothari_ml.model_selection` | `train_test_split` (optionally stratified), `k_fold_indices` |
| `kothari_ml.metrics` | Regression, classification and clustering metrics, including `roc_auc_score`, `roc_curve` and `silhouette_score` |
| `kothari_ml.data` | `load_credit_default` and `prepare_features`, the shared cleaning used by every notebook |

See [src/kothari_ml/README.md](src/kothari_ml/README.md) for a short guide to
each module. Every class's docstring states its objective and algorithm.

## Notebook-to-algorithm map

Every notebook uses the same credit card dataset and answers one question about it.

| Notebook | Question | Algorithms | Main finding |
|---|---|---|---|
| [00](examples/00_data_audit.ipynb) | What is in the data, and what can it answer? | None (data audit) | September repayment status is the strongest signal; 22% of cardholders default |
| [01](examples/01_payment_forecasting.ipynb) | How much will a cardholder pay next month? | Linear regression, regression tree, gradient boosting | Boosting explains about 90% of the variation in log payments, versus 74% for a straight line |
| [02](examples/02_default_linear_and_knn.ipynb) | Which cardholders are most likely to default? | Logistic regression, KNN | Test ROC AUC of 0.76 and 0.77; logistic regression flags young cardholders' good customers more often |
| [03](examples/03_default_nonlinear_models.ipynb) | Do nonlinear models catch risk the linear model misses? | Classification tree, random forest, neural network | The random forest reaches a test ROC AUC of 0.79, a real but modest gain |
| [04](examples/04_customer_segments_pca_kmeans.ipynb) | What kinds of cardholders does the bank have? | PCA, k-means | Four stable segments; one defaults at 57% without default ever being used to find it |
| [05](examples/05_unusual_accounts_dbscan.ipynb) | Which accounts behave unusually? | DBSCAN | 1.7% of accounts are flagged, and they default at more than twice the portfolio rate |

## Data sources and licenses

All notebooks use the **Default of Credit Card Clients** dataset (Yeh, 2009)
from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
released under the Creative Commons Attribution 4.0 license. A CSV copy is
included in `data/`, so the project runs without downloading anything.
[data/README.md](data/README.md) has the citation, the steps to rebuild the CSV
from the original Excel file, a checksum, the full data dictionary, and the
data-quality issues found.

## Known limitations

**Data**

- The data covers six months of 2005 from cardholders in Taiwan. The models
  describe this sample and should not be applied to today's borrowers without
  new data.
- The repayment codes -2 and 0 appear in most accounts but are not defined by
  the source, so the models treat them as plain numbers.
- There is no income, employment or other-debt information, which real credit
  models rely on heavily.

**Models**

- Everything is written for clarity first. The trees grow node by node in
  Python, KNN and DBSCAN compare every pair of points, and none of the models
  use parallel processing, so they are much slower than library versions on
  large data.
- `LogisticRegression` and `MLPClassifier` handle two classes (0 and 1) only.
  `GradientBoostingRegressor` supports squared error only, and there is no
  random forest regressor.
- `DBSCAN` has no `predict`, so scoring a new account means refitting.
- Tree tie-breaking can differ from scikit-learn when two splits are exactly
  equally good, so deep trees can differ slightly while scoring the same.

**Use**

- Sex, marital status and age are never model inputs; they are used only to
  audit error rates by group. The audits in notebooks 02 and 03 still find that
  logistic regression wrongly flags young cardholders more often, so any real
  use would need ongoing monitoring.
- Nothing in this project should be used to approve or deny a real person's
  credit.
