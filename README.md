# Kothari-ML

Machine learning algorithms written from scratch in NumPy and applied to credit
card default risk. Final project for CMOR 438 at Rice University.

**Status:** in progress.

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

Every notebook uses the same credit card dataset and answers one question about it.

| Notebook | Question | Algorithms | Status |
|---|---|---|---|
| 00 | What is in the data, and what can it answer? | None (data audit) | Planned |
| 01 | How much will a cardholder pay next month? | Linear regression, regression tree, gradient boosting | Planned |
| 02 | Which cardholders are most likely to default? | Logistic regression, KNN | Planned |
| 03 | Do nonlinear models catch risk the linear model misses? | Classification tree, random forest, neural network | Planned |
| 04 | What kinds of cardholders does the bank have? | PCA, k-means | Planned |
| 05 | Which accounts behave unusually? | DBSCAN | Planned |

## Data sources and licenses

See [data/README.md](data/README.md).

## Known limitations

To be written as each algorithm is finished.

## AI usage

See [AI_USAGE.md](AI_USAGE.md).
