"""All of the functions and classes used in the data pipeline and modeling stages.

This file includes functions to perform dimensionality reduction on graph data and multiple forms of data imputation,
as well as classes to construct the world systems model from the transformed data.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans


# ------------------------
# Dimensionality reduction
# ------------------------

def dim_reduction(adj: pd.DataFrame, n_dims: int) -> tuple[list[int], pd.DataFrame]:
    """Takes in an adjacency matrix and performs dimensionality reduction on it.
    
    Dimensionality reduction is performed by Principal Component Analysis. Transforms the returned dimensions to
    a scale from 0-1.
    
    Parameters
    ----------
    adj: DataFrame
        A DataFrame of an adjacency matrix representing a graph.

    n_dims: int
        The number of dimensions/components that should be returned.

    Returns
    -------
    list[int]:
        The explained variance ratio of each dimension, in order.

    DataFrame:
        The reduced dataset, with columns dim1, dim2, dim3, etc. representing each reduced dimension of the data.
    """

    # Fit PCA model to data
    pca = PCA(n_components=n_dims)
    pca_res = pca.fit_transform(adj)

    # Transform dimensions to 0-1 scale
    pca_res = MinMaxScaler().fit_transform(pca_res)

    # Format output
    columns = [f"dim{i + 1}" for i in range(n_dims)]
    pca_df = pd.DataFrame(pca_res, index=adj.index, columns=columns)
    pca_df.index.rename("id", inplace=True)

    return (pca.explained_variance_ratio_.tolist(), pca_df)


# ---------------
# Data imputation
# ---------------

def regression_impute(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Takes a dataframe with an "id" column and columns representing years and imputes missing data using linear regression.
    
    Parameters
    ----------
    df: DataFrame
        The DataFrame to impute values for. Should have an "id" column, every other column should represent a year of data.

    n: int
        The minimum number of values required in a row before attempting to impute the rest of the data..
    """
    
    # Transpose data
    df_t = df.transpose()
    df_t.index = df_t.index.rename("year").astype("int")
    df_t = df_t.reset_index()

    # Apply linear regression
    for id in df_t:
        if id != "year":
            na = df_t[id].isnull()
            if sum(~na) > n and sum(na) > 0: # Only predict if more than n values
                lm = LinearRegression(fit_intercept=True)
                lm.fit(df_t.loc[~na, ["year"]], df_t.loc[~na, [id]])
                df_t.loc[na, id] = lm.predict(df_t.loc[na, ["year"]])

    # Un-transpose data
    df_t = df_t.set_index("year")
    df_imp = df_t.transpose()
    return df_imp

def region_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Takes a dataframe with a column "subregion_id" representing each country's geographic region and imputes missing data.
    
    Imputes missing data based on the 25th percentile value of each variable for each country's geographic region.

    Parameters
    ----------
    df: DataFrame
        A dataframe with country data that contains a "subregion_id" column.

    Returns
    -------
    DataFrame:
        The same DataFrame as the input but with missing values imputed based on geographic region.
    """
    df_ = df.copy()
    for col in df_:
        if col != "subregion_id" and col != "name" and col != "iso3c" and not col.endswith("_miss"):
            df_[col] = df_[col].fillna(df_.groupby("subregion_id")[col].transform(lambda x: x.quantile(0.25)))

    return df_


# -------------------
# World systems model
# -------------------

class WSModel:
    """Class to represent the world systems model"""

    def __init__(self, data: pd.DataFrame):
        """Initialize the model with the dataset.
        
        Saves the dataset and sets up constants for the world systems model.

        Parameters
        ----------
        data: DataFrame
            The full, imputed dataset
        """

        # Model constants
        self.COLS = [
            "migration_dim1",
            "military_alliances_dim1",
            "trade_dim1",
            "un_voting_dim1",
            "gdp_per_capita",
            "gmi",
            "pct_urban",
            "avg_democracy_index",
            "education_level",
            "trade_disp",
            "government_spending",
            "income_inequality"
        ]
        self.DEFAULT_WEIGHTS = {
        #     "migration_dim1": 0, # 1
        #     "military_alliances_dim1": 1, # 1
        #     "trade_dim1": 3, # 2
        #     "un_voting_dim1": 1, # 2
        #     "gdp_per_capita": 3, # 3
        #     "gmi": 1, # 1
        #     "pct_urban": 1, # 1
        #     "avg_democracy_index": 0, # 2
        #     "education_level": 1, # 2
        #     "trade_disp": 4, # 1
        #     "government_spending": 2, # 2
        #     "income_inequality": 2 # 1
        # }
        # FINAL_COL_WEIGHTS = {
            "migration_dim1": 1,
            "military_alliances_dim1": 1,
            "trade_dim1": 2,
            "un_voting_dim1": 2,
            "gdp_per_capita": 4,
            "gmi": 0,
            "pct_urban": 1,
            "avg_democracy_index": 2,
            "education_level": 2,
            "trade_disp": 1,
            "government_spending": 2,
            "income_inequality": 2
        }
        self.DEFAULT_N = 15
        self.DEFAULT_QUANTILES = (0.5, 0.7)
        self.DEFAULT_QUALITY = 2.5
        self.SEED = 12
        # 1 represents a positive association with the periphery-core spectrum, -1 a negative association, and 0 no association
        self.COL_ORDER = {
            "migration_dim1": 0,
            "military_alliances_dim1": 0,
            "military_alliances_dim2": 0,
            "military_alliances_dim3": 0,
            "trade_dim1": 0,
            "un_voting_dim1": 0,
            "gdp_per_capita": 1,
            "gmi": 1,
            "pct_urban": 1,
            "avg_democracy_index": 1,
            "education_level": 1,
            "trade_disp": -1,
            "government_spending": 0,
            "income_inequality": -1
        }

        # Model parameters
        self.model_weights = self.DEFAULT_WEIGHTS.copy()
        self.model_n = self.DEFAULT_N
        self.model_quantiles = self.DEFAULT_QUANTILES
        self.model_data_quality = self.DEFAULT_QUALITY

        self.cols_using = list(filter(lambda col: self.model_weights[col] > 0, self.COLS))

        self.data = data

    # Helpers
    def human_name(self, col: str) -> str:
        """Helper function to translate variable names into human-readable names
        
        Parameters
        ----------
        col: str
            The name of the variable/dataframe column

        Returns
        -------
        str:
            The human-readable name of the variable
        """

        human_names = {
            "migration_dim1": "Migration network (1st dimension)",
            "military_alliances_dim1": "Military alliances network (1st dimension)",
            "trade_dim1": "Trade network (1st dimension)",
            "un_voting_dim1": "UN voting concordance (1st dimension)",
            "gdp_per_capita": "GDP per capita",
            "gmi": "Global militarization index",
            "pct_urban": "Urbanization",
            "avg_democracy_index": "IDEA democracy index",
            "education_level": "Level of education",
            "trade_disp": "Import-export disparity",
            "government_spending": "GDP spent on government",
            "income_inequality": "Income inequality"
        }
        return human_names[col]

    def var_name(self, name: str) -> str:
        """Helper function to translate human-readable names into variable names
        
        Parameters
        ----------
        name: str
            The human-readable name of the variable

        Returns
        -------
        str:
            The name of the variable/dataframe column
        """

        col_names = {
            "Migration network (1st dimension)": "migration_dim1",
            "Military alliances network (1st dimension)": "military_alliances_dim1",
            "Trade network (1st dimension)": "trade_dim1",
            "UN voting concordance (1st dimension)": "un_voting_dim1",
            "GDP per capita": "gdp_per_capita",
            "Global militarization index": "gmi",
            "Urbanization": "pct_urban",
            "IDEA democracy index": "avg_democracy_index",
            "Level of education": "education_level",
            "Import-export disparity": "trade_disp",
            "GDP spent on government": "government_spending",
            "Income inequality": "income_inequality"
        }
        return col_names[name]


    # Calculate data quality for each country
    def filter_by_quality(self):
        """Calculates the data quality score for each country and filters the data based on that quality threshold.
        
        The data quality score is the sum of all of the missing data scores (one for each variable).
        These scores are calculated in the imputation step and equal 0.5 if a variable is imputed using
        linear regression, and 1 if a variable is imputed by taking the 25th percentile of a varible for
        a given country's geographic region.
        """

        miss_col_map = {
            "migration_dim1": "mig_miss",
            "military_alliances_dim1": "ma_miss",
            "trade_dim1": "trade_miss",
            "un_voting_dim1": "un_miss",
            "gdp_per_capita": "gdppc_miss",
            "gmi": "gmi_miss",
            "pct_urban": "urb_miss",
            "avg_democracy_index": "democ_miss",
            "education_level": "edu_miss",
            "trade_disp": "td_miss",
            "government_spending": "gov_miss",
            "income_inequality": "inc_miss"
        }
        miss_cols = list(map(lambda col: miss_col_map[col], self.cols_using))
        self.data["data_qual"] = self.data[miss_cols].sum(axis=1)

        self.data = self.data[self.data["data_qual"] <= self.model_data_quality]

    
    def run_model(self):
        """Runs the k-means clustering model on the data.
        
        In the process of doing so, rescales all of the variables from 0-1 and multiplies them by each
        variable's weight to ensure that certain variables are prioritized in the clustering process.
        """
        
        df = self.data.select(self.cols_using)

        # Scale all data from 0-1
        ind = df.index
        mm_scaler = MinMaxScaler()
        df = pd.DataFrame(mm_scaler.fit_transform(df), index=ind, columns=self.cols_using)

        # Weight columns
        for col in self.cols_using:
            df[col] = df[col] * self.model_weights[col]

        # Apply model
        km = KMeans(n_clusters=self.model_n, random_state=self.SEED)
        km.fit(df)

        # Add columns to dataset
        df["cluster"] = km.labels_
        df["cluster"] = df["cluster"].astype(str)
        df["name"] = self.data["name"]
        df["iso3c"] = self.data["iso3c"]
        
        self.model_data = df.copy()
        self.clusters = sorted(df["cluster"].unique(), key=int)

    # Group clusters into categories
    def assign_categories(self, use_clusters=True):
        """Automatically assigns countries or clusters of countries into world systems categories.
        
        First, goes through and assigns each country a score, based on the model weights, where a higher score means
        that a country is closer to the "core" category and a lower score means that a country is closer to the 
        "periphery" category. Then takes the average score for each cluster, and given the percentile thresholds in
        self.model_quantiles, groups the cluster into core, semi-periphery, or periphery.

        Parameters
        ----------
        use_clusters: bool
            If False, ignores the clusters and groups countries entirely based on their individual scores. Default
            value True.
        """

        # Calculate score for each country
        df = self.model_data.copy()
        df["score"] = np.sum([self.model_weights[col] * self.COL_ORDER[col] * df[col] for col in self.cols_using], axis=0)
        df["score"] = MinMaxScaler().fit_transform(df[["score"]])

        # Calculate score thresholds
        low = df["score"].quantile(self.model_quantiles[0])
        high = df["score"].quantile(self.model_quantiles[1])

        # Average score in clusters
        cluster_avgs = df.groupby("cluster")["score"].mean()
        cluster_avgs.name = "cluster_avg_score"
        df = df.join(cluster_avgs, on="cluster")

        # Group countries
        if not use_clusters:
            df["category"] = pd.cut(df["score"], [-0.1, low, high, 1], labels=["periphery", "semi-periphery", "core"])
        else:
            df["category"] = pd.cut(df["cluster_avg_score"], [-0.1, low, high, 1], labels=["periphery", "semi-periphery", "core"])

        self.model_data = df
        self.data = self.data.join(self.model_data[["cluster", "score", "cluster_avg_score", "category"]])


    def reset_model_params(self, state):
        """Resets the model parameters.
        
        Resets the model parameters, including both the variables in this class, as well as the streamlit session
        state, which impacts the form controls on the front end interface.

        Parameters
        ----------
        state:
            The streamlit session state as given by st.session_state
        """

        # Reset model variables
        self.model_weights = self.DEFAULT_WEIGHTS.copy()
        self.model_n = self.DEFAULT_N
        self.model_quantiles = self.DEFAULT_QUANTILES
        self.model_data_quality = self.DEFAULT_QUALITY

        # Reset session state (resets form values)
        for col in self.COLS:
            state[col] = self.model_weights[col]
        state["n"] = self.model_n
        state["quantiles"] = self.model_quantiles
        state["data_quality"] = self.model_data_quality

    
    def params_to_json(self) -> str:
        """Outputs the model parameters as a JSON-formatted string.
        
        Returns
        -------
        str:
            The model parameters as a JSON-formatted string.
        """

        model_json = json.dumps({"n": self.model_n, "weights": self.model_weights,
                                 "low": self.model_quantiles[0], "high": self.model_quantiles[1],
                                 "data_quality_threshold": self.model_data_quality})

        return model_json


    def params_from_json(self, file, state):
        """Given a JSON file object and session state, updates the model parameters in the session state.

        If the file is not formatted correctly, will return an error, so should be enclosed in a try/except block.
        
        Parameters
        ----------
        file:
            A file object from st.file_uploader

        state:
            The streamlit session state as given by st.session_state
        """

        if file is not None:
            upload_data = json.load(file)
            state["n"] = upload_data["n"]
            for col in self.COLS:
                state[col] = upload_data["weights"][col]
            state["quantiles"] = (upload_data["low"], upload_data["high"])
            state["data_quality"] = upload_data["data_quality_threshold"]


    def names_in_category(self, category: str) -> list[str]:
        """Returns a list of country names in the given category.
        
        Parameters
        ----------
        category: str
            World systems category, one of "core", "semi-periphery", "periphery"

        Returns
        -------
        list[str]:
            A list of country names in the given category.
        """
        return self.data[self.data["category"] == category]["name"].to_list()


class Cluster:
    """Class to represent a cluster of countries in the world systems model."""

    def __init__(self, id: int, cols: list[str], full_data: pd.DataFrame):
        """Initializes the cluster based on the full dataset.

        Filters the full dataset for the individual cluster, calculates summary statistics, identifies category
        and list of countries.
        
        Parameters
        ----------
        id: int
            The id for the individual cluster.

        cols: list[str]
            The columns being used in the model.

        full_data: pd.DataFrame
            The full dataset with all clusters.
        """
        self.id = id

        self.full_data = full_data
        self.model_cols = cols
        
        self.data = full_data[full_data["cluster"] == id]
        self.summary = self.data.set_index("cluster").select(cols).agg(["median", "mean", "std"])

        self.category = self.data["category"].iloc[0]
        self.avg_score = self.data["cluster_avg_score"].iloc[0]
        self.countries = self.data["name"].to_list()


    # Get a dataframe that has individual variables converted to percentiles and shifted longways
    def get_quantile_data(self) -> pd.DataFrame:
        """Returns a dataframe with each variable converted to percentile ranks.
        
        Converts each variable to percentile ranks, filters the data to only include this cluster,
        and converts the data longways for use in a visualization.

        Returns
        -------
        DataFrame:
            The dataframe converted to percentile ranks and shifted longways.
        """
        df = self.full_data.copy()

        df = df.set_index("name")

        # Convert to percentiles
        for col in self.model_cols:
            df[col] = df[col].rank(pct=True)

        # Filter to selected cluster
        df = df[df["cluster"] == self.id]

        # Convert dataframe to long
        df = df[self.model_cols].add_prefix("value_")
        df = df.reset_index()
        df = pd.wide_to_long(df, "value", i="name", j="variable", sep="_", suffix=r"\w+")
        df = df.reset_index()

        return df