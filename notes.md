## To-dos
- [ ] Impute missing data
- [ ] Use clustering algorithm to group countries
    - Test different combinations of variables
- [ ] Create initial visualizations
- [x] Check if changing year to 2019 changes analysis (2020 as outlier)
- [ ] Create interactive dashboard
- [ ] Write reports

## Re-think
- Integrate more traditional demographics and other variables (smaller model)
    - GDP per capita
    - Global militarization index
    - Global diplomacy index
    - Size of government compared to population
    - Urbanization
    - Trade disparity (imports vs exports)
- Apply graph clustering algorithms to graph data
    - Focusing on trade & most important relationships between countries
    - Use clusters as variable in other clustering or compare to other clusters
- Figure out how to sort countries based on Wallerstein's characteristics
    - Size of government
    - Global influence
    - Amount of capital
    - Level of democracy
- Eliminating clear outliers (Cuba, DPRK, small island nations/microstates?)

## Re-think to-dos
- [ ] Gather new data
    - GDP per capita
    - Global militarization index
    - Urbanization
    - Trade disparity
    - Democracy index
    - Income inequality
    - Government spending
- [ ] Rank every metric based on what it says about core/periphery
    - Better GDP per capita -> more core
    - More militarization -> more core
    - More urbanization -> more core
    - More imports than exports -> more core
    - More democracy -> more core
    - More income inequality -> more periphery
    - More government spending -> more core

# Submission notes
- In dashboard, create classes for countries and clusters, which enable analysis/sorting into Core, Periphery, Semi-periphery?

# Dashboard to-dos
- [x] Way to tweak model in real time
- [x] Automatic grouping of clusters into core, periphery, semi-periphery
    - Maybe finding each group's mean/median score (adjusted for if each variable is greater->more core or not)
    - Then comparing that mean/median and seeing if it's closer to the overall median, 95th percentile, or 5th percentile (to handle outliers) to sort into categories
    - Could apply this technique directly to countries as a comparison
- [x] Switch between clusters and categories
- [x] Switch between clustering algorithm and direct sorting
- [x] Option to remove outliers
- [x] View of each cluster's data (average values)
    - Box plot comparing each normalized variable in a given cluster
    - View a country's values compared to the rest of the cluster (how does this country fit?) - maybe even highlight on graph
- [ ] Explanation of methods
- [ ] Description of sources
- [ ] Explanation of WS theory
- [x] Download original dataset button
- [x] Distribution of variables by category
- [x] Save/load model weights
- [ ] Overall polishing
    - [x] Find Monaco, Liechtenstein
    - [x] Option to remove countries with limited data - slider to choose how many missing values are acceptable
    - [x] Slider to choose category cutoffs
    - [x] Remove other military alliance dimensions
- [ ] Find best default weights


# Stats report notes
- Verification appendix:
    - Simulate process with data that would be expected of core countries, periphery countries, semi-periphery
    - Domain knowledge
- Results:
    - Map with categories
    - Each cluster with countries, variables interpreting what that cluster is characterized by