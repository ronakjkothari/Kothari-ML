# Data

Every notebook in this project uses one dataset: **Default of Credit Card
Clients**, from the UCI Machine Learning Repository.

| | |
|---|---|
| File | `Credit_Card_Default.csv` |
| Source | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| License | [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Sharing and adapting are allowed with credit, given below |
| Retrieved | December 10, 2026 |
| Rows | 30,000 (one row per cardholder) |
| Columns | 25 (an ID, 23 features and the target) |
| Missing values | None |
| SHA-256 | `42b525962ffabf98e8b3298cc6d6652766dd7db26ad5221963284629979ddd57` |

## Citation

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H

The original study: Yeh, I. C., and Lien, C. H. (2009). The comparisons of data
mining techniques for the predictive accuracy of probability of default of
credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.

## How this file was made

UCI distributes the data as an Excel file, `default of credit card clients.xls`.
To rebuild `Credit_Card_Default.csv`:

1. Download the ZIP from the source link above and unzip it.
2. Open `default of credit card clients.xls` in Excel.
3. Delete the first row, which holds the generic labels `X1` to `X23` and `Y`.
   The second row, with the descriptive column names, becomes the header.
4. Save as **CSV UTF-8** to `data/Credit_Card_Default.csv`.

No values were changed. Because Excel wrote the file, it starts with a UTF-8
byte-order mark and uses Windows line endings, so read it with
`encoding="utf-8-sig"`. The repository's `.gitattributes` keeps the file's bytes
identical on every operating system.

To check that your copy matches, run this in PowerShell:

```
Get-FileHash data\Credit_Card_Default.csv
```

or this on macOS and Linux:

```
sha256sum data/Credit_Card_Default.csv
```

The result should match the SHA-256 above.

## What one row represents

One credit card holder in Taiwan, with six months of history from April to
September 2005 and whether that person defaulted on the following month's
payment. All money columns are in New Taiwan dollars (NT$).

## Data dictionary

| Column | Meaning | Values |
|---|---|---|
| `ID` | Row number | 1 to 30,000. Not a feature |
| `LIMIT_BAL` | Credit limit, including the cardholder's individual and family (supplementary) credit | NT$10,000 to NT$1,000,000 |
| `SEX` | Sex | 1 = male, 2 = female |
| `EDUCATION` | Highest education | 1 = graduate school, 2 = university, 3 = high school, 4 = other |
| `MARRIAGE` | Marital status | 1 = married, 2 = single, 3 = other |
| `AGE` | Age in years | 21 to 79 |
| `PAY_0` | Repayment status in September 2005 | -1 = paid on time, 1 to 8 = months late (the scale allows up to 9) |
| `PAY_2` to `PAY_6` | Repayment status in August (`PAY_2`) back through April 2005 (`PAY_6`) | Same as `PAY_0` |
| `BILL_AMT1` to `BILL_AMT6` | Bill statement amount in September (`BILL_AMT1`) back through April 2005 (`BILL_AMT6`) | NT$ |
| `PAY_AMT1` to `PAY_AMT6` | Amount paid in September (`PAY_AMT1`) back through April 2005 (`PAY_AMT6`) | NT$ |
| `default payment next month` | **Target.** Whether the cardholder defaulted on the next payment | 1 = yes, 0 = no |

There is no `PAY_1` column. The status columns jump from `PAY_0` to `PAY_2` in
the original file, and this project keeps the original names.

## Data-quality notes

These were found by inspecting the file. Each notebook states how it handles
the ones that affect its question.

| Issue | Count | What it means |
|---|---|---|
| Target imbalance | 6,636 defaults (22.1%) and 23,364 non-defaults (77.9%) | Accuracy alone is misleading. A model that never predicts default is already 77.9% accurate |
| Undocumented `EDUCATION` codes | 0 (14 rows), 5 (280 rows), 6 (51 rows) | Not described by the source. Likely unknown or other |
| Undocumented `MARRIAGE` code | 0 (54 rows) | Not described by the source. Likely unknown |
| Undocumented repayment codes | -2 and 0 appear in every `PAY_` column | The documentation only defines -1 and 1 to 9. These are commonly read as "no balance to pay" (-2) and "paid the minimum" (0), but the source does not confirm this |
| Negative bills | 1,930 cardholders have at least one negative `BILL_AMT` | Most likely a credit balance from overpaying |
| Duplicate records | 35 rows match another row in every column except `ID` | Could be different people with identical histories, or repeated records. Kept, because the source does not say which |

## Limitations and responsible use

- **Time and place.** The data covers six months of 2005 from cardholders in
  Taiwan. Lending rules and borrower behavior have changed since then, so the
  models describe this sample and should not be applied to today's borrowers
  without new data.
- **Protected attributes.** The data includes sex, age and marital status. In
  the United States, the Equal Credit Opportunity Act bars lenders from
  discriminating on these characteristics. This project uses them to check
  whether models perform differently across groups, and each notebook states
  whether they are used as model inputs.
- **Privacy.** The file contains no names or account numbers. `ID` is only a
  row number.
- **Decision support only.** Nothing in this project should be used to approve
  or deny a real person's credit.
