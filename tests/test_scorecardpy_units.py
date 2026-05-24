import warnings

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scorecardpy as sc
from sklearn.linear_model import LogisticRegression


def german_with_missing():
    dat = sc.germancredit().copy()
    dat.loc[dat.sample(frac=0.05, random_state=2026).index, "credit_amount"] = pd.NA
    dat.loc[dat.sample(frac=0.04, random_state=2027).index, "purpose"] = pd.NA
    return dat


def small_model_fixture():
    dat = german_with_missing()
    train = sc.split_df(dat, y="creditability", ratio=[0.7, 0.3], seed=2026)["train"]
    train_sel = sc.var_filter(train, y="creditability", iv_limit=0.02)
    bins = sc.woebin(train_sel, y="creditability", print_step=0, no_cores=1)
    train_woe = sc.woebin_ply(train_sel, bins, print_step=0)
    y_train = train_woe["creditability"]
    x_train = train_woe.loc[:, train_woe.columns != "creditability"]
    model = LogisticRegression(C=0.9, solver="saga", l1_ratio=1, max_iter=3000, random_state=2026)
    model.fit(x_train, y_train)
    return train_sel, bins, train_woe, y_train, x_train, model


def test_public_api_and_sample_data_load():
    assert sc.__version__ == "0.1.9.8"
    assert "germancredit" in sc.__all__
    dat = sc.germancredit()
    assert dat.shape == (1000, 21)
    assert dat["creditability"].value_counts().to_dict() == {"good": 700, "bad": 300}


def test_split_df_keeps_target_and_stratifies():
    dat = sc.germancredit()
    parts = sc.split_df(dat, y="creditability", ratio=[0.7, 0.3], seed=2026)
    assert list(parts) == ["train", "test"]
    assert parts["train"].shape == (700, 21)
    assert parts["test"].shape == (300, 21)
    assert "creditability" in parts["train"].columns
    assert parts["train"]["creditability"].value_counts().to_dict() == {"good": 490, "bad": 210}


def test_var_filter_iv_and_missing_bins():
    train_sel, bins, *_ = small_model_fixture()
    assert "creditability" in train_sel.columns
    assert len(bins) > 5
    bins_df = pd.concat(bins, ignore_index=True)
    missing_rows = bins_df[bins_df["bin"].astype(str).str.contains("missing", regex=False)]
    assert not missing_rows.empty
    assert {"count", "count_distr", "badprob", "woe", "bin_iv"}.issubset(missing_rows.columns)


def test_woebin_plot_returns_figures_with_missing_bins():
    _, bins, *_ = small_model_fixture()
    figs = sc.woebin_plot(bins)
    assert isinstance(figs, dict)
    assert len(figs) == len(bins)
    assert all(hasattr(fig, "savefig") for fig in figs.values())
    for fig in figs.values():
        plt.close(fig)


def test_woe_transform_model_scorecard_and_scores():
    train_sel, bins, train_woe, y_train, x_train, model = small_model_fixture()
    assert train_woe.shape[0] == train_sel.shape[0]
    assert all(col.endswith("_woe") for col in x_train.columns)

    card = sc.scorecard(bins, model, x_train.columns, points0=600, odds0=1 / 19, pdo=50)
    assert "basepoints" in card
    scores = sc.scorecard_ply(train_sel, card, print_step=0)
    assert list(scores.columns) == ["score"]
    assert scores["score"].notna().all()
    assert scores["score"].between(0, 1000).all()


def test_perf_eva_and_perf_psi_without_plot_errors():
    train_sel, bins, _, y_train, x_train, model = small_model_fixture()
    pred = model.predict_proba(x_train)[:, 1]
    perf = sc.perf_eva(y_train, pred, plot_type=["ks", "roc", "lift", "pr", "f1"], show_plot=False)
    assert set(["KS", "AUC", "Gini"]).issubset(perf)
    assert 0 <= perf["AUC"] <= 1

    card = sc.scorecard(bins, model, x_train.columns)
    score = sc.scorecard_ply(train_sel, card, print_step=0)
    psi = sc.perf_psi(
        score={"train": score, "test": score.copy()},
        label={"train": y_train.reset_index(drop=True), "test": y_train.reset_index(drop=True)},
        show_plot=False,
        return_distr_dat=True,
    )
    assert "psi" in psi and "dat" in psi
    assert psi["psi"].loc[0, "PSI"] >= 0


def test_one_hot_and_vif_helpers():
    dat = sc.germancredit().head(120).copy()
    dat.loc[0, "housing"] = pd.NA
    encoded = sc.one_hot(dat[["creditability", "housing", "credit_amount"]], cols_skip="creditability", replace_na="median")
    assert "creditability" in encoded.columns
    assert encoded.isna().sum().sum() == 0

    vif_df = sc.vif(sc.germancredit(), y="creditability", x=["age_in_years", "credit_amount"], merge_coef=False)
    assert {"variables", "vif"}.issubset(vif_df.columns)
    assert set(["const", "age_in_years", "credit_amount"]).issubset(set(vif_df["variables"]))


def test_breaks_list_string_is_literal_eval_not_code_execution():
    dat = sc.germancredit()[["creditability", "age_in_years"]]
    bins = sc.woebin(dat, y="creditability", breaks_list="{'age_in_years': [26, 35, 52]}", print_step=0)
    assert "age_in_years" in bins
    with pytest.raises((ValueError, SyntaxError)):
        sc.woebin(dat, y="creditability", breaks_list="__import__('os').system('echo unsafe')", print_step=0)
