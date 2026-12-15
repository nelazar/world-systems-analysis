from pathlib import Path
import os

import streamlit as st
import plotly.express as px
import pandas as pd

from wsmodel import WSModel, Cluster


# Constants
DATA_PATH = Path(os.path.abspath("__file__")).parent / "data"


# Streamlit page configuration
st.set_page_config(
    page_title="World Systems Theory Dashboard",
    layout="wide"
)


# Render a map given a dataframe with clusters
def create_map(data: pd.DataFrame, n: int, categories=True):
    category_colors = {
        'core': '#2166ac',
        'semi-periphery': '#92c5de',
        'periphery': '#f4a582'
    }
    cluster_orders = list(map(lambda x: str(x), range(n)))
    ws_map = px.choropleth(
        data,
        locations="iso3c",
        color="category" if categories else "cluster",
        hover_name="name",
        hover_data={"category": True, "cluster": True, "iso3c": False},
        color_discrete_map=category_colors,
        category_orders={"category": ["core", "semi-periphery", "periphery"], "cluster": cluster_orders}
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
            "title": "Category" if categories else "Cluster",
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1
        }
    )

    return st.plotly_chart(ws_map)


# Render a boxplot by category
def create_cat_bp(data: pd.DataFrame, variable: str):
    fig_box = px.box(
        data,
        x = "category",
        y = variable,
        color = "category",
        hover_name = "name",
        title = f"{variable} by World Systems Category",
        points = "all"
    )

    fig_box.update_layout(
        showlegend = False,
        height = 400,
        xaxis_title = "Category",
        yaxis_title = variable
    )

    return st.plotly_chart(fig_box, width="stretch")


# Render a boxplot by variable
def create_var_bp(data: pd.DataFrame):
    fig_box = px.box(
        data,
        x = "variable",
        y = "value",
        color = "variable",
        hover_name = "name",
        title = f"Cluster percentile ranks by variable",
        points = "all"
    )

    fig_box.update_layout(
        showlegend = False,
        height = 400,
        xaxis_title = "Variable",
        yaxis_title = "Percentile"
    )

    return st.plotly_chart(fig_box, width="stretch")


# Render a scatterplot by category
def create_scatter(data: pd.DataFrame, x: str, y: str):
    fig_scatter = px.scatter(
        data,
        x,
        y,
        color = "category",
        hover_name = "name",
        title = f"{x} vs. {y}",
        size_max = 15
    )

    fig_scatter.update_layout(
        height = 400,
        xaxis_title = x,
        yaxis_title = y
    )

    st.plotly_chart(fig_scatter, width="stretch")


def main():

    data = pd.read_csv(DATA_PATH / "all_data.csv", index_col="id")

    ws_model = WSModel(data)

    def reset_model_params():
        ws_model.reset_model_params(st.session_state)

    display_cats = True
    use_clustering = True
    
    # Form for setting model parameters
    with st.sidebar:
        st.header("Model Parameters")

        with st.expander("Save/load parameters"):
            
            model_json = ws_model.params_to_json()
            st.download_button(
                "Save model parameters",
                model_json,
                file_name="ws_model_params.json",
                mime="application/json",
                width="stretch"
            )

            st.divider(gap="xxsmall")

            def on_upload(model_upload):
                try:
                    ws_model.params_from_json(model_upload, st.session_state)
                except:
                    st.error("Failed to load model parameters. Please make sure the file is the correct format.")
            model_upload = st.file_uploader("Upload model parameters", "application/json")
            st.button("Run with uploaded parameters", on_click=on_upload, args=[model_upload], width="stretch")
        
        
        with st.form("model_params"):
            ws_model.model_n = st.slider("Number of clusters", 3,  25, value=ws_model.model_n, key="n", bind="query-params")

            with st.expander("Model Weights"):
                st.write("Set weight to 0 to remove a variable from the model")
                for col in ws_model.COLS:
                    ws_model.model_weights[col] = st.number_input(
                        f"{ws_model.human_name(col)} weight",
                        min_value=0,
                        value=ws_model.model_weights[col],
                        step=1,
                        key=col,
                        bind="query-params"
                    )

            ws_model.model_quantiles = st.slider(
                "Quantiles for automatic category assignment",
                min_value=0,
                max_value=1,
                value=ws_model.model_quantiles,
                help="In the process of automatic categorization, each cluster or country is given a score representing "\
                    "the periphery-core spectrum. These quantile values set the score cutoffs for assignment into periphery, "\
                    "semi-periphery, and core.",
                key="quantiles",
                bind="query-params"
            )

            ws_model.model_data_quality = st.slider(
                "Data quality threshold",
                min_value=0,
                max_value=5.5,
                step=0.5,
                value=ws_model.model_data_quality,
                help="The quality of a country's data measures how much data was missing and imputed. This threshold "\
                    "sets the minimum quality threshold that a country must meet to be included in the model. Lower is "\
                    "better with a quality of zero indicating that a country had no data imputed.",
                key="qual_threshold",
                bind="query-params"
            )

            st.form_submit_button("Re-run model")

        st.button("Reset model parameters to default", on_click=reset_model_params, width="stretch")

        st.header("Options")
        def uc_callback():
            if use_clustering:
                st.session_state["display_cats"] = True
        use_clustering = st.checkbox(
            "Use clustering algorithm",
            value=use_clustering,
            help="If checked, applies a clustering algorithm to countries. If not, scores countries to assign them to categories.",
            on_change=uc_callback
        )
        display_cats = st.checkbox(
            "Show categories",
            value=display_cats,
            help="Display automatically assigned world-systems categories. Assignments may not be entirely accurate.",
            key="display_cats",
            disabled=(not use_clustering)
        )


    # Header
    st.title("World Systems Theory Dashboard")
    st.write("Visualizing Core, Semi-Periphery, and Periphery nations based on an adjustable clustering model.")

    st.divider(gap="small")

    # Run model and create map
    ws_model.filter_by_quality()

    ws_model.run_model()
    ws_model.assign_categories(use_clustering)

    c_col, sp_col, p_col = st.columns(3)
    with c_col:
        core_names = ws_model.names_in_category("core")
        st.metric("Core countries", len(core_names), help=", ".join(core_names))
    with sp_col:
        semi_names = ws_model.names_in_category("semi-periphery")
        st.metric("Semi-periphery countries", len(semi_names), help=", ".join(semi_names))
    with p_col:
        periph_names = ws_model.names_in_category("periphery")
        st.metric("Periphery countries", len(periph_names), help=", ".join(periph_names))

    st.divider(gap="small")

    st.header("World Systems Map")
    create_map(ws_model.data, ws_model.model_n, display_cats if use_clustering else True)

    st.subheader("Compare by")
    var_tab, cluster_tab = st.tabs(["Variable", "Cluster"])


    with var_tab:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Category Distribution by Variable")

            dist_var = st.selectbox("Select variable to visualize", ws_model.cols_using)
            create_cat_bp(ws_model.data, dist_var)

        with col2:
            st.subheader("Variable Comparison")

            comp_x = st.selectbox("X-axis", ws_model.cols_using)
            comp_y = st.selectbox("Y-axis", ws_model.cols_using)
            create_scatter(ws_model.data, comp_x, comp_y)


    with cluster_tab:
        if use_clustering:

            # Show cluster data
            st.header("Cluster characteristics")
            selected_cluster = st.selectbox("Select cluster", ws_model.clusters)

            cluster = Cluster(selected_cluster, ws_model.cols_using, ws_model.data)

            st.subheader(f"Cluster {selected_cluster}")
            st.write(f"**Category:** {cluster.category}")
            st.write(f"**Countries:** {", ".join(cluster.countries)}")

            var_data = cluster.get_quantile_data()
            create_var_bp(var_data)
            st.dataframe(cluster.summary, hide_index=False)

        else:
            st.write('Not using clustering algorithm. Please select "Use clustering algorithm" in the sidebar to see ' \
                     'data about clusters.')


    st.markdown("---")

    # Resource tabs
    st.header("Resources")
    theory_tab, methods_tab, sources_tab, dataset_tab = st.tabs(["Theory", "Methods", "Data Sources", "Full Dataset"])

    with theory_tab:
        st.subheader("About World Systems Theory")

    with methods_tab:
        st.subheader("Methods")

    with sources_tab:
        st.subheader("Data Sources")

    with dataset_tab:
        st.subheader("Full Dataset")
        st.dataframe(ws_model.data)



if __name__ == "__main__":
    main()