from pathlib import Path
import os

import streamlit as st
import plotly.express as px

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans


# Constants
DATA_PATH = Path(os.path.abspath("__file__")).parent / "data"
COLS = [
    "migration_dim1",
    "military_alliances_dim1",
    "military_alliances_dim2",
    "military_alliances_dim3",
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
DEFAULT_COLS = {
    "migration_dim1": 0,
    "military_alliances_dim1": 1,
    "military_alliances_dim2": 0,
    "military_alliances_dim3": 0,
    "trade_dim1": 3,
    "un_voting_dim1": 1,
    "gdp_per_capita": 3,
    "gmi": 1,
    "pct_urban": 1,
    "avg_democracy_index": 0,
    "education_level": 1,
    "trade_disp": 4,
    "government_spending": 2,
    "income_inequality": 2
}
DEFAULT_N = 12
SEED = 12

# Helpers
def col_name(col: str):
    col_names = {
        "migration_dim1": "Migration network (1st dimension)",
        "military_alliances_dim1": "Military alliances network (1st dimension)",
        "military_alliances_dim2": "Military alliances network (2nd dimension)",
        "military_alliances_dim3": "Military alliances network (3rd dimension)",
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
    return col_names[col]


# Streamlit page configuration
st.set_page_config(
    page_title="World Systems Theory Dashboard",
    layout="wide"
)


# Load base dataframe
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH / "all_data.csv", index_col="id")
    return df


# Run model and generate clusters
def run_model(data: pd.DataFrame, n: int, weights: dict[str, int]):

    cols = list(filter(lambda col: weights[col] > 0, weights.keys()))
    df = data.select(cols)

    # Scale all data from 0-1
    ind = df.index
    mm_scaler = MinMaxScaler()
    df = pd.DataFrame(mm_scaler.fit_transform(df), index=ind, columns=cols)

    # Weight columns
    for col in cols:
        df[col] = df[col] * weights[col]

    km = KMeans(n_clusters=n, random_state=SEED)
    km.fit(df)
    df["cluster"] = km.labels_
    df["cluster"] = df["cluster"].astype(str)
    df["name"] = data["name"]
    df["iso3c"] = data["iso3c"]
    
    return df

def create_map(data: pd.DataFrame):
    ws_map = px.choropleth(
        data,
        locations="iso3c",
        color="cluster",
        hover_name="name"
    )

    ws_map.update_layout(
        geo={
            "showframe": False,
            "showcoastlines": True,
            "projection_type": "natural earth",
            "bgcolor": 'rgba(0,0,0,0)'
        },
        height=550,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={
            "title": "Cluster",
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1
        }
    )

    return st.plotly_chart(ws_map)

def main():
    data = load_data()

    model_weights = DEFAULT_COLS.copy()
    model_n = DEFAULT_N
    
    # Form for setting model parameters
    with st.sidebar:
        with st.form("model_params"):
            st.header("Model Parameters")
            model_n = st.slider("Number of clusters", 3,  25, value=model_n)
            with st.expander("Model Weights"):
                st.write("Set weight to 0 to remove a variable from the model")
                for col in COLS:
                    model_weights[col] = st.number_input(f"{col_name(col)} weight", min_value=0, value=DEFAULT_COLS[col], step=1)

            st.form_submit_button("Re-run model")

    st.write(model_weights)

    model_data = run_model(data, model_n, model_weights)

    create_map(model_data)

    st.dataframe(model_data)


if __name__ == "__main__":
    main()