"""Test suite for the world systems modeling project.

This test suite covers the dimensionality reduction, data imputation, and modeling stages of
the project. It does not cover the data cleaning stage, which was written in R.
"""


# Imports
import os
from pathlib import Path

import numpy as np
import pandas as pd

import wsmodel as ws


# ------------------------------
# Dimensionality reduction tests
# ------------------------------

# Create random adjacency matrix with 10 rows and 10 columns
adj_cols = list(range(10))
test_adj = pd.DataFrame(np.random.rand(10, 10), columns=adj_cols)

def test_no_lost_nodes():
    """Tests to ensure that dimensionality reduction returns a dataframe with every node preserved from the input."""
    _, dr_df = ws.dim_reduction(test_adj, 2)
    ind_out = dr_df.index.to_list()
    assert len(adj_cols) == len(ind_out)
    assert set(adj_cols) == set(ind_out)

def test_correct_dims():
    """Tests to ensure that dimensionality reduction returns a dataframe with the correct number of dimensions,
    and a list of explained variance ratios with one for each dimension."""
    evr, dr_df = ws.dim_reduction(test_adj, 3)
    col_out = dr_df.columns.to_list()
    assert len(evr) == 3
    assert len(col_out) == 3


# ---------------------
# Data imputation tests
# ---------------------

# Create random time series dataset
lr_imp_data = {"id": list(range(10))}
for i in range(10):
    year = f"196{i}"
    data = np.random.rand(10)
    lr_imp_data[year] = data
lr_imp_df = pd.DataFrame(lr_imp_data).set_index("id")

def test_data_lr_imputed():
    """Tests to ensure that rows with missing values have been filled."""
    global lr_imp_df

    # Replace 2 values in each row with NA
    for i in range(10):
        cols = np.random.choice(range(10), size=2, replace=False)
        for col in cols:
            lr_imp_df.iloc[i, col] = None

    assert lr_imp_df.isnull().sum().sum() > 0

    lr_imp_df = ws.regression_impute(lr_imp_df, 5)
    assert lr_imp_df.isnull().sum().sum() == 0

def test_minimum_n():
    """Tests to ensure that rows with less than n values do not have data imputed."""
    global lr_imp_df

    # Replace 6 values in each row with NA
    for i in range(10):
        cols = np.random.choice(range(10), size=6, replace=False)
        for col in cols:
            lr_imp_df.iloc[i, col] = None

    before_na = lr_imp_df.isnull().sum().sum()
    lr_imp_df = ws.regression_impute(lr_imp_df, 5) # Not enough data to impute
    assert lr_imp_df.isnull().sum().sum() == before_na

# Create random dataset with subregions and two missing values per variable
reg_imp_data = {"id": list(range(10)), "subregion_id": [0,0,0,0,0,1,1,1,1,1]}
for i in range(5):
    reg_imp_data[f"var{i}"] = np.random.rand(10)
reg_imp_df = pd.DataFrame(reg_imp_data).set_index("id")
for i in range(1, 6):
    rows = np.random.choice(range(10), size=2, replace=False)
    for row in rows:
        reg_imp_df.iloc[row, i] = None

def test_full_impute():
    """Tests to ensure that there are no missing values after imputation."""
    global reg_imp_df

    assert reg_imp_df.isnull().sum().sum() > 0

    reg_imp_df = ws.region_impute(reg_imp_df)
    assert reg_imp_df.isnull().sum().sum() == 0

def test_impute_integrity():
    """Tests to ensure that no existing values have been changed following imputation."""
    global reg_imp_df

    reg_imp_after = ws.region_impute(reg_imp_df)
    for j, col in enumerate(reg_imp_df):
        for i, val in enumerate(reg_imp_df[col]):
            if val is not None:
                assert np.isclose(val, reg_imp_after.iloc[i, j])


# --------------
# Modeling tests
# --------------

DATA_PATH = Path(os.path.abspath("__file__")).parent / "data"
data = pd.read_csv(DATA_PATH / "all_data.csv")
wsmodel = ws.WSModel(data)

def test_filter_data_quality():
    """Tests to ensure that low-quality data is filtered out."""
    len_before = len(wsmodel.data.index)
    wsmodel.filter_by_quality()
    assert len(wsmodel.data.index) < len_before

    assert (wsmodel.data["data_qual"] > wsmodel.model_data_quality).sum() == 0

def test_n_clusters():
    """Tests to ensure that the correct number of clusters were assigned and no clusters are missing."""
    wsmodel.run_model()
    wsmodel.assign_categories()
    clusters_list = wsmodel.data["cluster"].unique().tolist()
    assert len(clusters_list) == wsmodel.model_n
    assert set(clusters_list) == set(map(str, range(wsmodel.model_n)))

def test_all_countries_clustered():
    """Tests to ensure that all countries are assigned one cluster."""
    for c in wsmodel.data["cluster"]:
        assert c in wsmodel.clusters

def test_all_countries_categorized():
    """Tests to ensure that all countries are assigned one category."""
    for cat in wsmodel.data["category"]:
        assert cat in ["core", "periphery", "semi-periphery"]

def test_clusters_categorized_in_order():
    """Tests to ensure that all core categories have higher scores than semi-periphery, and all semi-periphery have higher
    scores than periphery."""
    clusters = [ws.Cluster(id, wsmodel.cols_using, wsmodel.data) for id in wsmodel.clusters]

    lowest_c = 999999
    highest_sp = 0
    lowest_sp = 999999
    highest_p = 0


    for cluster in clusters:
        if cluster.category == "core":
            if cluster.avg_score < lowest_c:
                lowest_c = cluster.avg_score
        elif cluster.category == "semi-periphery":
            if cluster.avg_score > highest_sp:
                highest_sp = cluster.avg_score
            if cluster.avg_score < lowest_sp:
                lowest_sp = cluster.avg_score
        else:
            if cluster.avg_score > highest_p:
                highest_p = cluster.avg_score

    assert lowest_c > highest_sp
    assert highest_sp >= lowest_sp
    assert lowest_sp > highest_p

def test_cluster_quantile_data():
    """Tests to ensure that all of the percentile data for clusters is valid percentile data."""
    clusters = [ws.Cluster(id, wsmodel.cols_using, wsmodel.data) for id in wsmodel.clusters]

    for cluster in clusters:
        qd = cluster.get_quantile_data()
        for val in qd["value"]:
            assert val >= 0 and val <= 1