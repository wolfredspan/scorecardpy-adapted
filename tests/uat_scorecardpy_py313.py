from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import pandas as pd
import scorecardpy as sc
from sklearn.linear_model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "uat_output_py313"
OUTPUT_DIR.mkdir(exist_ok=True)
for old_file in OUTPUT_DIR.glob("*"):
    if old_file.is_file():
        old_file.unlink()


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


print("scorecardpy:", sc.__version__, sc.__file__)

dat = sc.germancredit().copy()
dat.loc[dat.sample(frac=0.05, random_state=2026).index, "credit_amount"] = pd.NA
dat.loc[dat.sample(frac=0.04, random_state=2027).index, "purpose"] = pd.NA

parts = sc.split_df(dat, y="creditability", ratio=[0.7, 0.3], seed=2026)
train = parts["train"]
test = parts["test"]

train_sel = sc.var_filter(train, y="creditability")
x_cols = [c for c in train_sel.columns if c != "creditability"]
test_sel = test[["creditability"] + x_cols]

iv_table = sc.iv(train_sel, y="creditability")
bins = sc.woebin(train_sel, y="creditability", print_step=0, no_cores=1)

bins_df = pd.concat(bins, ignore_index=True)
missing_bins = bins_df[bins_df["bin"].astype(str).str.contains("missing", regex=False)]
assert not missing_bins.empty, "UAT expected missing bins after injected missing values"

figs = sc.woebin_plot(bins)
for idx, (var, fig) in enumerate(figs.items(), start=1):
    if idx <= 5:
        save_fig(fig, f"woe_{idx}_{var}.png")
    else:
        plt.close(fig)

train_woe = sc.woebin_ply(train_sel, bins, print_step=0)
test_woe = sc.woebin_ply(test_sel, bins, print_step=0)

y_train = train_woe["creditability"]
x_train = train_woe.loc[:, train_woe.columns != "creditability"]
y_test = test_woe["creditability"]
x_test = test_woe.loc[:, test_woe.columns != "creditability"]

model = LogisticRegression(C=0.9, solver="saga", l1_ratio=1, max_iter=3000, random_state=2026)
model.fit(x_train, y_train)

pred_train = model.predict_proba(x_train)[:, 1]
pred_test = model.predict_proba(x_test)[:, 1]

perf_train = sc.perf_eva(y_train, pred_train, title="Train", plot_type=["ks", "roc", "lift", "pr"], show_plot=False)
perf_test = sc.perf_eva(y_test, pred_test, title="Test", plot_type=["ks", "roc", "lift", "pr"], show_plot=False)

assert perf_train["AUC"] > 0.75
assert perf_test["AUC"] > 0.65

card = sc.scorecard(bins, model, x_train.columns, points0=600, odds0=1 / 19, pdo=50)
score_train = sc.scorecard_ply(train_sel, card, print_step=0)
score_test = sc.scorecard_ply(test_sel, card, print_step=0)

assert score_train["score"].notna().all()
assert score_test["score"].notna().all()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(score_train["score"], bins=30, alpha=0.6, label="Train")
ax.hist(score_test["score"], bins=30, alpha=0.6, label="Test")
ax.set_xlabel("Score")
ax.set_ylabel("Count")
ax.set_title("Score Distribution")
ax.legend()
save_fig(fig, "score_distribution_train_test.png")

psi = sc.perf_psi(
    score={"train": score_train, "test": score_test},
    label={"train": y_train.reset_index(drop=True), "test": y_test.reset_index(drop=True)},
    show_plot=True,
    return_distr_dat=True,
)
for fig in psi["pic"].values():
    save_fig(fig, "psi_score.png")

iv_table.to_csv(OUTPUT_DIR / "iv_table.csv", index=False, encoding="utf-8-sig")
score_train.to_csv(OUTPUT_DIR / "score_train.csv", index=False, encoding="utf-8-sig")
score_test.to_csv(OUTPUT_DIR / "score_test.csv", index=False, encoding="utf-8-sig")
pd.concat(card, ignore_index=True).to_csv(OUTPUT_DIR / "scorecard.csv", index=False, encoding="utf-8-sig")
psi["psi"].to_csv(OUTPUT_DIR / "psi.csv", index=False, encoding="utf-8-sig")

print("train_auc", perf_train["AUC"])
print("test_auc", perf_test["AUC"])
print("psi", psi["psi"].to_dict(orient="records"))
print("output_dir", OUTPUT_DIR)
