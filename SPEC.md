## 1. What the system claims to do
This system models Immanuel Wallerstein's World Systems Theory. World Systems Theory states that every country falls into one of three categories. Core countries have strong economies, strong militaries, large amounts of capital, and import much of their resources and labor from other countries. They also have highly educated, post-industrial populations. Periphery countries are the opposite. They are weak in economy and military strength, and have their resources exploited by stronger nations. Semi-periphery countries exist in between the two, sharing elements of both. This project attempts to construct a quantitative model that sorts countries into these categories based solely on data about each country. 

This system has three main components: the data cleaning and transforming steps; the modeling steps; and the interactive dashboard.

### a. Data cleaning and transforming
In the data cleaning and transforming steps, the data pipeline first takes in the raw datasets, and standardizes their formats and variable names. Then, data that represents a graph or network between countries is transformed using Principal Component Analysis (PCA) dimensionality reduction. This takes the complex graph data and produces a single dimension of data that represents a large portion of the variability of the entire dataset. Following the dimensionality reduction stage, missing values for every single variable are imputed. This happens in one of two ways. If a variable has time series data available (i.e. how that variable changes over time for each country), linear regression is used to impute missing data for the year of interest (2019). For all remaining missing values, they are filled by the 25th percentile value of each variable for each country's geographic subregion (as defined by the UN). Finally, all variables are joined together to make the dataset for modeling.

### b. Modeling
In the modeling steps, data is first rescaled between 0-1, then variables are multiplied by manually selected weights to emphasize some variables over others in the clustering model. A weight of zero removes a variable from the model entirely. A k-means clustering model is fit to the dataset with a manually selected number of clusters. This assigns each country to a cluster which contains similar countries. From there, each country is assigned a score based on their proximity to the core. Some variables in the model map neatly onto the core-periphery spectrum (e.g. GDP per capita is greater in the core) and those variables are multiplied by the model weights and added together to produce a score. Those scores are averaged across each cluster. Finally, manually selected percentile cutoffs sort each cluster's score into periphery, semi-periphery, or core.

### c. Dashboard
Finally, the dashboard provides a means of interacting with the model and visualizing the results. In the dashboard, one can tweak the model weights, number of clusters, percentile cutoffs for each category, and set a minimum level of data quality (i.e. how little data for a country has to be imputed). The dashboard includes a map of the world where the categories are displayed, and one can also view the individual clusters on the map. There are also visualizations and statistics to characterize each cluster, as well as visualizations to compare variables between the categories. Finally, one can view the entire dataset and download it.

### d. Summary
In summary: this system inputs raw datasets that contain a range of variables describing countries. It transforms that data and applies a model that groups the countries into Wallerstein's World Systems Theory categories. As outputs, it produces a full dataset with all variables and categories, as well as an interactive dashboard. To be clear, the number of manual steps in the modeling stages of this system mean that this system does not derive a universally true structure to the world system. It is still subject to human biases and opinions. However, the clustering stage helps to alleviate the effect of human bias to a limited extent.

## 2. Data contract
Below is a list of every variable, its source, the fields used, and the cleaning and transformation steps applied. For each variable, I assume a different format depending on the source, and I assume that it contains missing values for a limited number of countries.

### a. International trade
Source: UN Comtrade (https://comtradeplus.un.org/TradeFlow)
Format: Each row represents the trade value between two countries over a year
Fields used:
- `reporterCode`: The ID of the first country
- `partnerCode`: The ID of the second country
- `flowCode`: 'M' for imports, 'X' for exports
- `primaryValue`: Trade value in USD

Cleaning and transformation: Field names standardized, unnecessary fields removed, dimensionality reduction applied, missing values imputed by geographic region

### b. Shared votes at the UN
Source: Diplometrics (https://korbel.du.edu/pardee/un-voting-incidence-and-coincidence/)
Format: Each row represents the percentage of votes at the UN General Assembly where two countries voted the same
Fields used:
- `countryA`: The name of the first country
- `countryB`: The name of the second country
- `unga_coincidence`: The percentage of shared votes

Cleaning and transformation: Field names standardized, country names changed to UN codes, unnecessary fields removed, dimensionality reduction applied, missing values imputed by geographic region

### c. Military alliances
Source: Correlates of War (https://correlatesofwar.org/data-sets/formal-alliances/)
Format: Each row represents an alliance between two countries (alliances between more than two countries are spread out over multiple rows)
Fields used:
- `ccode1`: The Correlates of War code for the first country
- `ccode2`: The Correlates of War code for the second country
- `dyad_end_year`: Year alliance ended (only used alliances that hadn't ended as of this dataset)

Cleaning and transformation: Field names standardized, COW codes changed to UN codes, unnecessary fields removed, old alliances filtered out, dimensionality reduction applied, missing values imputed by geographic region

### d. Immigration
Source: UN (https://www.un.org/development/desa/pd/content/international-migrant-stock)
Format: Each row represents the migrant stock from an origin living in a destination
Fields used:
- `Location code of destination`: The UN code of the destination country
- `Location code of origin`: The UN code of the origin country
- `2020`: Migration stock in 2020

Cleaning and transformation: Field names standardized, unnecessary fields removed, dimensionality reduction applied, missing values imputed by geographic region

### e. Level of education
Source: UNESCO (https://databrowser.uis.unesco.org/browser/EDUCATION/UIS-SDG4Monitoring)
Format: Each row represents the percentage of people who had completed lower secondary education in each country
Fields used:
- `geoUnit`: ISO3c code for each country
- `year`: Year of the value
- `value`: Percentage of people completing education

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed, data pivoted long to wide based on year, missing values imputed by time series linear regression then by geographic region

### f. Government spending
Source: World Bank (https://data.worldbank.org/indicator/GC.XPN.TOTL.GD.ZS)
Format: Each row represents the percentage of a country's GDP spent on their government
Fields used:
- `Country Code`: ISO3c code for each country
- `1960` to `2025`: Government spending percentage per year

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed, missing values imputed by time series linear regression then by geographic region

### g. Democracy index
Source: IDEA (https://www.idea.int/democracytracker/gsod-indices/)
Format: Each row represents the IDEA democracy indices for each country
Fields used:
- `iso3c`: ISO3c code for each country
- `year`: Year of data
- `representation_est`, `rights_est`, `rule_law_est`, `participation_est`: Each represent a different component of democracy, averaged into one index

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, filtered to year of interest, democracy indices averaged, unnecessary fields removed, missing values imputed by geographic region

### h. Income inequality
Source: WID (https://wid.world/data/)
Format: Each row represents the wealth disparity in a given country
Fields used:
- `Country`: Name of each country
- `Year`: Year of data
- `Value`: Percentage of national income going to the top 10%

Cleaning and transformation: Field names standardized, country names converted to UN codes, unnecessary fields removed, data pivoted long to wide based on year, missing values imputed by time series linear regression then by geographic region

### i. GDP per capita
Source: World Bank (https://data.worldbank.org/indicator/NY.GDP.PCAP.CD)
Format: Each row represents the GDP per capita in a given country
Fields used:
- `Country Code`: ISO3c code for each country
- `1960` to `2025`: GDP per capita per year

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed, missing values imputed by time series linear regression then by geographic region

### j. Global militarization index
Source: BICC (https://gmi.bicc.de/ranking-table)
Format: Each row represents the GMI in a given country
Fields used:
- `bicc_code`: ISO3c code for each country
- `year`: Year of data
- `gmi`: Global militarization index

Cleaning and transformation: Field names standardized, ISO codes converted to UN codes, unnecessary fields removed, data pivoted wide to long based on year, missing values imputed by time series linear regression then by geographic region

### k. Trade disparity
Source: UN Comtrade (https://comtradeplus.un.org/TradeFlow) (same as trade network)
Format: Each row represents the trade value between two countries over a year
Fields used:
- `reporterCode`: The ID of the first country
- `partnerCode`: The ID of the second country
- `flowCode`: 'M' for imports, 'X' for exports
- `primaryValue`: Trade value in USD

Cleaning and transformation: Calculated difference between each country's imports and exports, field names standardized, unnecessary fields removed, missing values imputed by geographic region

### l. Urbanization
Source: UN (https://population.un.org/dataportal/home?df=c0d021b4-92dd-4262-b5df-19c72ff1d48c)
Format: Each row represents the urbanization percentage in a given country
Fields used:
- `LocationId`: UN code for each country
- `Time`: Year of data
- `Value`: Urbanization percentage

Cleaning and transformation: Field names standardized, unnecessary fields removed, data pivoted wide to long based on year, missing values imputed by time series linear regression then by geographic region

## 3. Data structure and algorithm decision
This project is intended to be an improvement over a previous attempt to model the world system. One improvement is that this model uses many more variables to get a better picture of each country. However, the central improvement focuses on the fact that the previous model somewhat arbitrarily divided countries into the World Systems categories based purely on tertile values. In contrast, this model uses a clustering step to attempt to derive truths about the structure of countries within the World System. This model still makes arbitrary decisions about how to group the clusters into the categories, and how to weight the variables in the model. However, the huge benefit that a clustering algorithm brings is that, independently of human input, it identifies groups of countries in the data that are similar and/or have close relationships in the world system (e.g. they might have similiar urbanization and GDP levels, or have strong military alliances between themselves). This provides a level of genuine insight into the structure of the world system that setting arbitrary percentile thresholds for countries does not.

### 4. Falsification line
If data goes into the cleaning and transforming pipeline, and comes out with different values (besides missing values and graph data, which are imputed or transformed), then the pipeline is fabricating values and is broken.