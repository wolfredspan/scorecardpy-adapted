# scorecardpy

This repository is an adapted version of the original [`ShichenXie/scorecardpy`](https://github.com/ShichenXie/scorecardpy) project by Shichen Xie. The original project is licensed under the MIT License; the original copyright and license text are preserved in `LICENSE`.

This is not the official upstream repository. The package import name remains `scorecardpy` for compatibility with existing code.

See `NOTICE.md` and `COPYRIGHT_REVIEW.md` for upstream credit and dataset attribution.

`scorecardpy` is a Python toolkit for credit scorecard modeling. It covers the common scorecard workflow: data preparation, train/test split, IV filtering, WOE binning, WOE transformation, logistic regression, scorecard generation, score calculation, model evaluation, PSI, and binning visualization.

This package is adapted for current Python data-analysis environments, including Python 3.12, pandas 2/3, NumPy 2, and scikit-learn 1.x.

## Environment

Run the package in a Python environment where the required data-analysis dependencies are installed. Python 3.13 and recent Python 3 versions are supported.

## Installation

Install from the source directory:

```powershell
python -m pip install --force-reinstall "C:\Coding project\scorecardpy"
```

Install from the source zip:

```powershell
python -m pip install --force-reinstall "C:\Coding project\scorecardpy-0.1.9.8.zip"
```

Check the installation:

```python
import scorecardpy as sc

print(sc.__version__)
print(sc.germancredit().shape)
```

## Main Functions

| Function | Purpose |
| --- | --- |
| `germancredit()` | Load the built-in German Credit sample data |
| `split_df()` | Split data into train/test or train/validation/test |
| `iv()` | Calculate information value |
| `var_filter()` | Filter variables by IV, missing rate, identical-value rate, and other rules |
| `woebin()` | Create WOE bins |
| `woebin_plot()` | Plot bin distributions and bad rates |
| `woebin_ply()` | Convert raw variables to WOE variables using bins |
| `woebin_adj()` | Interactively adjust binning breaks |
| `scorecard()` | Generate a scorecard from bins and a fitted model |
| `scorecard2()` | Fit a logistic model and generate a scorecard in one step |
| `scorecard_ply()` | Apply the scorecard and calculate scores |
| `perf_eva()` | Evaluate KS, AUC, Gini, lift, ROC, PR, and related plots |
| `perf_psi()` | Calculate PSI between score distributions |
| `one_hot()` | One-hot encode categorical variables |
| `vif()` | Calculate variance inflation factor |

## Target Variable

The target variable must be binary. By default, values matching `positive="bad|1"` are treated as bad samples and converted to `1`; the other class is converted to `0`.

For the built-in German Credit data:

```python
dat = sc.germancredit()
print(dat["creditability"].value_counts())
```

`bad` is converted to `1`, and `good` is converted to `0` during most modeling functions.

If your bad label is different, pass `positive` where the function supports it, for example:

```python
iv_table = sc.iv(df, y="target", positive="default|1|bad")
```

## Full Workflow Demo

This demo loads the sample data, splits it, filters variables, creates WOE bins, saves binning plots, trains a logistic regression model, evaluates model performance, creates a scorecard, calculates scores, and computes PSI.

```python
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scorecardpy as sc
from sklearn.linear_model import LogisticRegression


output_dir = Path("scorecardpy_demo_output")
output_dir.mkdir(exist_ok=True)


def save_current_fig(name):
    plt.tight_layout()
    plt.savefig(output_dir / name, dpi=160)
    plt.close()


# 1. Load data
dat = sc.germancredit()
print("raw data:", dat.shape)


# 2. Split train/test, stratified by target
dt_list = sc.split_df(dat, y="creditability", ratio=[0.7, 0.3], seed=2026)
train = dt_list["train"]
test = dt_list["test"]

print("train:", train.shape)
print("test:", test.shape)


# 3. Variable filtering on train only
train_sel = sc.var_filter(train, y="creditability")
x_cols = [c for c in train_sel.columns if c != "creditability"]
test_sel = test[["creditability"] + x_cols]

print("train selected:", train_sel.shape)
print("test selected:", test_sel.shape)


# 4. WOE binning on train only
bins = sc.woebin(train_sel, y="creditability", print_step=0)
print("number of binned variables:", len(bins))


# 5. Save WOE binning plots
bin_figs = sc.woebin_plot(bins)
for i, (var, fig) in enumerate(bin_figs.items()):
    if i >= 5:
        plt.close(fig)
        continue
    fig.suptitle(f"WOE binning: {var}")
    fig.tight_layout()
    fig.savefig(output_dir / f"woe_binning_{i + 1}_{var}.png", dpi=160)
    plt.close(fig)


# 6. Apply WOE transformation
train_woe = sc.woebin_ply(train_sel, bins, print_step=0)
test_woe = sc.woebin_ply(test_sel, bins, print_step=0)

y_train = train_woe["creditability"]
X_train = train_woe.loc[:, train_woe.columns != "creditability"]

y_test = test_woe["creditability"]
X_test = test_woe.loc[:, test_woe.columns != "creditability"]


# 7. Fit logistic regression
model = LogisticRegression(
    C=0.9,
    solver="saga",
    l1_ratio=1,
    max_iter=3000,
    random_state=2026,
)
model.fit(X_train, y_train)


# 8. Evaluate predicted default probability
pred_train = model.predict_proba(X_train)[:, 1]
pred_test = model.predict_proba(X_test)[:, 1]

perf_train = sc.perf_eva(
    y_train,
    pred_train,
    title="Train",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=False,
)

perf_test = sc.perf_eva(
    y_test,
    pred_test,
    title="Test",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=False,
)

print("train KS:", perf_train["KS"])
print("train AUC:", perf_train["AUC"])
print("train Gini:", perf_train["Gini"])
print("test KS:", perf_test["KS"])
print("test AUC:", perf_test["AUC"])
print("test Gini:", perf_test["Gini"])


# 9. Build scorecard
card = sc.scorecard(
    bins,
    model,
    X_train.columns,
    points0=600,
    odds0=1 / 19,
    pdo=50,
)

print("scorecard sections:", list(card.keys()))
print(card["basepoints"])


# 10. Apply scorecard
score_train = sc.scorecard_ply(train_sel, card, print_step=0)
score_test = sc.scorecard_ply(test_sel, card, print_step=0)

print(score_train.head())
print(score_test.head())


# 11. Score distribution plot
plt.figure(figsize=(10, 5))
plt.hist(score_train["score"], bins=30, alpha=0.6, label="Train")
plt.hist(score_test["score"], bins=30, alpha=0.6, label="Test")
plt.xlabel("Score")
plt.ylabel("Count")
plt.title("Score Distribution")
plt.legend()
save_current_fig("score_distribution_train_test.png")


# 12. Score distribution by target
train_score_with_y = pd.DataFrame(
    {
        "creditability": y_train.reset_index(drop=True),
        "score": score_train["score"].reset_index(drop=True),
    }
)

plt.figure(figsize=(10, 5))
plt.hist(
    train_score_with_y.loc[train_score_with_y["creditability"] == 0, "score"],
    bins=30,
    alpha=0.6,
    label="Good",
)
plt.hist(
    train_score_with_y.loc[train_score_with_y["creditability"] == 1, "score"],
    bins=30,
    alpha=0.6,
    label="Bad",
)
plt.xlabel("Score")
plt.ylabel("Count")
plt.title("Train Score Distribution by Creditability")
plt.legend()
save_current_fig("score_distribution_by_creditability.png")


# 13. PSI
psi_result = sc.perf_psi(
    score={
        "train": score_train,
        "test": score_test,
    },
    label={
        "train": y_train.reset_index(drop=True),
        "test": y_test.reset_index(drop=True),
    },
    return_distr_dat=True,
    show_plot=False,
)

print(psi_result["psi"])
print("plots saved to:", output_dir)
```

Run it with:

```powershell
python demo.py
```

## Missing Values and Special Values

Missing values are handled as a separate special bin by default.

If a variable contains `NaN`, `woebin()` automatically adds `"missing"` to the variable's special values unless you already specified it in `breaks_list` or `special_values`.

The resulting bin table will include a row like:

```text
bin = "missing"
```

That row has the same statistics as normal bins:

- `count`
- `count_distr`
- `good`
- `bad`
- `badprob`
- `woe`
- `bin_iv`
- `total_iv`

`woebin_plot()` does not drop this row. It plots `"missing"` as an x-axis bin with its own sample share and bad rate.

You can also manually define special values:

```python
special_values = {
    "age_in_years": ["missing"],
    "purpose": ["missing", "others"],
}

bins = sc.woebin(
    train,
    y="creditability",
    special_values=special_values,
)
```

To merge missing values with another category, use the `%,%` separator:

```python
breaks_list = {
    "purpose": ["car (new)", "radio/television", "others%,%missing"]
}

bins = sc.woebin(
    train,
    y="creditability",
    breaks_list=breaks_list,
)
```

## Manual Breaks

Use `breaks_list` when you need business-controlled bins.

Numeric variable example:

```python
breaks_list = {
    "age_in_years": [26, 35, 45, 60],
    "credit_amount": [1000, 3000, 5000, 8000],
}

bins = sc.woebin(train, y="creditability", breaks_list=breaks_list)
```

Categorical variable example:

```python
breaks_list = {
    "housing": ["rent", "own", "for free"],
    "purpose": [
        "car (new)%,%car (used)",
        "radio/television",
        "education%,%business%,%others",
    ],
}

bins = sc.woebin(train, y="creditability", breaks_list=breaks_list)
```

## WOE Transformation

After creating bins, convert raw variables to WOE variables:

```python
train_woe = sc.woebin_ply(train, bins)
```

The output keeps the target column and replaces selected variables with WOE columns. WOE column names usually end with `_woe`.

For new scoring data without a target column:

```python
new_woe = sc.woebin_ply(new_data, bins)
```

## Scorecard Parameters

`scorecard()` uses three common score scaling parameters:

- `points0`: base score at `odds0`
- `odds0`: base odds
- `pdo`: points to double the odds

Example:

```python
card = sc.scorecard(
    bins,
    model,
    X_train.columns,
    points0=600,
    odds0=1 / 19,
    pdo=50,
)
```

Score application:

```python
scores = sc.scorecard_ply(raw_data, card)
```

By default, `scorecard_ply()` returns only the total score:

```text
score
642
367
636
```

To keep component scores:

```python
scores_detail = sc.scorecard_ply(raw_data, card, only_total_score=False)
```

## Evaluation

Evaluate probability predictions:

```python
perf = sc.perf_eva(
    label=y_test,
    pred=pred_test,
    title="Test",
    plot_type=["ks", "roc", "lift", "pr"],
    show_plot=True,
)

print(perf["KS"])
print(perf["AUC"])
print(perf["Gini"])
```

Calculate PSI:

```python
psi = sc.perf_psi(
    score={
        "train": score_train,
        "test": score_test,
    },
    label={
        "train": y_train.reset_index(drop=True),
        "test": y_test.reset_index(drop=True),
    },
    return_distr_dat=True,
)

print(psi["psi"])
```

## Plotting Notes

In notebooks or Spyder, you can show plots directly:

```python
import matplotlib.pyplot as plt

figs = sc.woebin_plot(bins)
plt.show()
```

For scripts, saving plots is usually more reliable:

```python
figs = sc.woebin_plot(bins)
for var, fig in figs.items():
    fig.savefig(f"woe_{var}.png", dpi=160)
    plt.close(fig)
```

## Recommended Modeling Pattern

For a production-style workflow:

1. Split data first.
2. Run `var_filter()` on train only.
3. Build WOE bins on train only.
4. Apply the same bins to validation/test/OOT/new data.
5. Fit the model on train WOE data.
6. Evaluate on validation/test/OOT.
7. Generate the scorecard from train bins and the fitted model.
8. Monitor score distribution with PSI.

Avoid fitting bins on the full dataset before train/test split, because that leaks information from test data into training.

## Common Issues

### `creditability` or target column missing after split

Use the updated package. The pandas 3 compatibility fix keeps the target column after stratified `split_df()`.

### `woebin_plot()` raises `KeyError: 'variable'`

Use the updated package. The pandas 3 compatibility fix avoids losing the `variable` column after grouped calculations.

### LogisticRegression warning about `penalty`

In scikit-learn 1.8+, `penalty` is deprecated. Use `l1_ratio=1` with `solver="saga"`:

```python
model = LogisticRegression(
    solver="saga",
    l1_ratio=1,
    C=0.9,
    max_iter=3000,
)
```

## Build Package

Build wheel and source distribution:

```powershell
python -m build --sdist --wheel
```

Create a source zip:

```powershell
Set-Location 'C:\Coding project\scorecardpy'
Compress-Archive -Path '*.py','pyproject.toml','MANIFEST.in','README.md','data' -DestinationPath 'C:\Coding project\scorecardpy-0.1.9.8.zip' -Force
```
