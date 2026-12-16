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
    category_colors = {
        'core': '#2166ac',
        'semi-periphery': '#92c5de',
        'periphery': '#f4a582'
    }
    fig_box = px.box(
        data,
        x = "category",
        y = variable,
        color = "category",
        hover_name = "name",
        title = f"{variable} by World Systems Category",
        points = "all",
        color_discrete_map=category_colors,
        category_orders={"category": ["core", "semi-periphery", "periphery"]}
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
    category_colors = {
        'core': '#2166ac',
        'semi-periphery': '#92c5de',
        'periphery': '#f4a582'
    }
    fig_scatter = px.scatter(
        data,
        x,
        y,
        color = "category",
        hover_name = "name",
        title = f"{x} vs. {y}",
        size_max = 15,
        color_discrete_map=category_colors,
        category_orders={"category": ["core", "semi-periphery", "periphery"]}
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
        st.subheader("Modeling World Systems Theory")
        theory = """
World Systems Theory is a theory of international relations that derives from the works of Marx and Lenin. While Marx's
Capital was more narrowly focused on national economies, it was Lenin who broadened Marxist theory to the international
system of capitalism. Lenin describes a dominant core which exploits the periphery in the international economy (Hobden
& Wyn Jones, 2023, p. 121). Immanuel Wallerstein built off of the ideas of Lenin, as well as other scholars in the Marxist
tradition, in developing his World Systems Theory (Nölke, 2014, p. 199). While this has not always been the case, the modern
world-system encompasses the entire globe, and forms a capitalist “world-economy.” This world-economy consists of many
different actors, particularly countries, bound together in an interstate system (Wallerstein, 2004). The states in this
system, according to Wallerstein, can be divided into three primary categories: the core and periphery, as described by
Lenin, as well as a semi-periphery that exists between the two (Nölke, 2014, p. 201).

Several attempts have been made to apply quantitative models to World Systems Theory. These models generally apply network
analysis, with variables representing interactions between nations, and either rank countries on a periphery-core spectrum,
or form clusters of countries which are manually interpreted as representing Wallerstein's categories. Models have used a
range of data, from trade flows exclusively (see Clark, 2010; Mahutga, 2006); to variables including trade, military
interventions, diplomatic relations, treaties, arms transfers, and political conflicts (see Kick & Davis, 2001; Snyder & Kick,
1979).

Unlike other models, this model does not attempt to rigorously derive truths about the structure of the world system based
solely on data. This model has three goals: to replicate a general perception of what the structure of the global world-system
is; to provide some educational insight as to how that structure is made up; and to include as many countries as possible. To
achieve this, it integrates elements of unsupervised modeling with human controlled (and adjustable) parameters. The variables
included in this model (Table 1) attempt to provide broad coverage of Wallerstein's theories about the characteristics of the
world-system. The clustering stage of this model identifies groups of similar countries and provides some educational value
(albeit not in a rigorous manner). The adjustable parameters allow for a user of this model to investigate how different
combinations of factors shape the world-system, and the data cleaning and transformation stages allow for nearly every country
to be represented.
"""
        sources = """
Clark, R. (2010). World-system mobility and economic growth, 1980-2000. Social Forces, 88(3), 1123-. Gale In Context: Opposing
Viewpoints. 

Hobden, S., & Wyn Jones, R. (2023). Marxist theories of international relations. In J. Baylis, S. Smith, & P. Owens (Eds.),
The globalization of world politics (9th edition, pp. 116–131). Oxford University Press. 

Kick, E. L., & Davis, B. L. (2001). World-System Structure and Change: An Analysis of Global Networks and Economic Growth
across Two Time Periods. American Behavioral Scientist, 44(10), 1561–1578. https://doi.org/10.1177/00027640121958050 

Mahutga, M. C. (2006). The persistence of structural inequality? A network analysis of international trade, 1965-2000. Social
Forces, 84(4), 1863-. Gale In Context: Opposing Viewpoints. 

Nölke, A. (2014). World-system theory. In Theories of International Relations (1st ed., pp. 198–213). Routledge. 

Snyder, D., & Kick, E. L. (1979). Structural Position in the World System and Economic Growth, 1955-1970: A Multiple-Network
Analysis of Transnational Interactions. American Journal of Sociology, 84(5), 1096–1126. 

Wallerstein, I. (2004). The Modern World-System as a Capitalist World-Economy: Production, Surplus-Value, and Polarization.
In I. Wallerstein, World-Systems Analysis (pp. 23–41). Duke University Press. https://doi.org/10.1215/9780822399018-002
"""
        st.write(theory)
        st.caption(sources)

    with methods_tab:
        st.subheader("Methods")
        methods = """
This system has two main parts:
#### Data cleaning and transforming
In the data cleaning and transforming steps, the data pipeline first takes in the raw datasets,
and standardizes their formats and variable names. Then, data that represents a graph or network
between countries is transformed using Principal Component Analysis (PCA) dimensionality reduction.
This takes the complex graph data and produces a single dimension of data that represents a large
portion of the variability of the entire dataset. Following the dimensionality reduction stage,
missing values for every single variable are imputed. This happens in one of two ways. If a variable
has time series data available (i.e. how that variable changes over time for each country), linear
regression is used to impute missing data for the year of interest (2019). For all remaining missing
values, they are filled by the 25th percentile value of each variable for each country's geographic
subregion (as defined by the UN). Finally, all variables are joined together to make the dataset for
modeling.

#### Modeling
In the modeling steps, data is first rescaled between 0-1, then variables are multiplied by manually
selected weights to emphasize some variables over others in the clustering model. A weight of zero
removes a variable from the model entirely. A k-means clustering model is fit to the dataset with a
manually selected number of clusters. This assigns each country to a cluster which contains similar
countries. From there, each country is assigned a score based on their proximity to the core. Some
variables in the model map neatly onto the core-periphery spectrum (e.g. GDP per capita is greater
in the core) and those variables are multiplied by the model weights and added together to produce a
score. Those scores are averaged across each cluster. Finally, manually selected percentile cutoffs
sort each cluster's score into periphery, semi-periphery, or core.
"""
        st.write(methods)

    with sources_tab:
        st.subheader("Data Sources")
        sources = """
Each variable, along with its source and the cleaning and transformation process performed on it, is
listed below.

#### International trade
Source: UN Comtrade (https://comtradeplus.un.org/TradeFlow)

Format: Each row represents the trade value between two countries over a year

Fields used:
- `reporterCode`: The ID of the first country
- `partnerCode`: The ID of the second country
- `flowCode`: 'M' for imports, 'X' for exports
- `primaryValue`: Trade value in USD

Cleaning and transformation: Field names standardized, unnecessary fields removed, dimensionality
reduction applied, missing values imputed by geographic region

#### Shared votes at the UN
Source: Diplometrics (https://korbel.du.edu/pardee/un-voting-incidence-and-coincidence/)

Format: Each row represents the percentage of votes at the UN General Assembly where two countries voted the same

Fields used:
- `countryA`: The name of the first country
- `countryB`: The name of the second country
- `unga_coincidence`: The percentage of shared votes

Cleaning and transformation: Field names standardized, country names changed to UN codes, unnecessary
fields removed, dimensionality reduction applied, missing values imputed by geographic region

#### Military alliances
Source: Correlates of War (https://correlatesofwar.org/data-sets/formal-alliances/)

Format: Each row represents an alliance between two countries (alliances between more than two countries are
spread out over multiple rows)

Fields used:
- `ccode1`: The Correlates of War code for the first country
- `ccode2`: The Correlates of War code for the second country
- `dyad_end_year`: Year alliance ended (only used alliances that hadn't ended as of this dataset)

Cleaning and transformation: Field names standardized, COW codes changed to UN codes, unnecessary fields removed,
old alliances filtered out, dimensionality reduction applied, missing values imputed by geographic region

#### Immigration
Source: UN (https://www.un.org/development/desa/pd/content/international-migrant-stock)

Format: Each row represents the migrant stock from an origin living in a destination

Fields used:
- `Location code of destination`: The UN code of the destination country
- `Location code of origin`: The UN code of the origin country
- `2020`: Migration stock in 2020

Cleaning and transformation: Field names standardized, unnecessary fields removed, dimensionality reduction applied,
missing values imputed by geographic region

#### Level of education
Source: UNESCO (https://databrowser.uis.unesco.org/browser/EDUCATION/UIS-SDG4Monitoring)

Format: Each row represents the percentage of people who had completed lower secondary education in each country

Fields used:
- `geoUnit`: ISO3c code for each country
- `year`: Year of the value
- `value`: Percentage of people completing education

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed,
data pivoted long to wide based on year, missing values imputed by time series linear regression then by geographic
region

#### Government spending
Source: World Bank (https://data.worldbank.org/indicator/GC.XPN.TOTL.GD.ZS)

Format: Each row represents the percentage of a country's GDP spent on their government

Fields used:
- `Country Code`: ISO3c code for each country
- `1960` to `2025`: Government spending percentage per year

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed,
missing values imputed by time series linear regression then by geographic region

#### Democracy index
Source: IDEA (https://www.idea.int/democracytracker/gsod-indices/)

Format: Each row represents the IDEA democracy indices for each country

Fields used:
- `iso3c`: ISO3c code for each country
- `year`: Year of data
- `representation_est`, `rights_est`, `rule_law_est`, `participation_est`: Each represent a different component of
democracy, averaged into one index

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, filtered to year of interest,
democracy indices averaged, unnecessary fields removed, missing values imputed by geographic region

#### Income inequality
Source: WID (https://wid.world/data/)

Format: Each row represents the wealth disparity in a given country

Fields used:
- `Country`: Name of each country
- `Year`: Year of data
- `Value`: Percentage of national income going to the top 10%

Cleaning and transformation: Field names standardized, country names converted to UN codes, unnecessary fields removed,
data pivoted long to wide based on year, missing values imputed by time series linear regression then by geographic region

#### GDP per capita
Source: World Bank (https://data.worldbank.org/indicator/NY.GDP.PCAP.CD)

Format: Each row represents the GDP per capita in a given country

Fields used:
- `Country Code`: ISO3c code for each country
- `1960` to `2025`: GDP per capita per year

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed,
missing values imputed by time series linear regression then by geographic region

#### Global militarization index
Source: BICC (https://gmi.bicc.de/ranking-table)

Format: Each row represents the GMI in a given country

Fields used:
- `bicc_code`: ISO3c code for each country
- `year`: Year of data
- `gmi`: Global militarization index

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed,
data pivoted wide to long based on year, missing values imputed by time series linear regression then by geographic region

#### Trade disparity
Source: UN Comtrade (https://comtradeplus.un.org/TradeFlow) (same as trade network)

Format: Each row represents the trade value between two countries over a year

Fields used:
- `reporterCode`: The ID of the first country
- `partnerCode`: The ID of the second country
- `flowCode`: 'M' for imports, 'X' for exports
- `primaryValue`: Trade value in USD

Cleaning and transformation: Calculated difference between each country's imports and exports, field names standardized,
unnecessary fields removed, missing values imputed by geographic region

#### Urbanization
Source: UN (https://population.un.org/dataportal/home?df=c0d021b4-92dd-4262-b5df-19c72ff1d48c)

Format: Each row represents the urbanization percentage in a given country

Fields used:
- `LocationId`: UN code for each country
- `Time`: Year of data
- `Value`: Urbanization percentage

Cleaning and transformation: Field names standardized, unnecessary fields removed, data pivoted wide to long based on year,
missing values imputed by time series linear regression then by geographic region
"""
        st.write(sources)

    with dataset_tab:
        st.subheader("Full Dataset")
        st.dataframe(ws_model.data)



if __name__ == "__main__":
    main()