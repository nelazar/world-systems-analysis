# World Systems Modeling Project
This project attempts to model Wallerstein's World Systems Theory. See SPEC.md for more details on World Systems theory and this project's methods.

## How to run
1. Pull repository
```
# Bash
git clone git@github.com:nelazar/world-systems-analysis.git
cd world-systems-analysis
```

2. (Optional, requires R) Install R packages
```
# R
install.packages(c("tidyverse", "here", "countrycode"))
```

3. Install Python packages
```
# Bash
python3 -m venv .venv
source .venv/bin/activate
pip install matplotlib pandas plotly pytest scikit-learn streamlit
```

4. (Optional, requires R) Manually run notebook for data cleaning: `cleaning.qmd`.

5. (Optional) Manually run notebooks for data transformation: `dimensionality-reduction.ipynb`, `imputation.ipynb`.

6. Run streamlit dashboard
```
# Bash
source .venv/bin/activate # If not already activated
streamlit run scripts/dashboard.py
```

7. Run tests
```
# Bash
source .venv/bin/activate # If not already activated
pytest scripts/tests.py
```