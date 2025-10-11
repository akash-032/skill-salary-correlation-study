# Skill–Salary Correlation Study

A comprehensive data analysis project that examines the relationship between technical skills, experience levels, job roles, and industry sectors with salary outcomes. This repository provides a complete reproducible pipeline for data preparation, statistical modeling, report generation, and an interactive visualization dashboard built with Dash.

## Project Overview

This project helps data professionals, hiring managers, and job seekers understand how different skills and factors influence compensation in the data science and technology fields. By analyzing real-world salary data, the project identifies which skills command higher salaries, how experience affects compensation, and which skill combinations are most valuable in the job market.

### Highlights
- **End-to-end pipeline**: raw data → processed features → multivariate model → figures/reports → dashboard
- **Actionable outputs**: model coefficients, top skill combinations, insights, recommendations, and publication-ready charts
- **Turnkey UX**: one-command starts for data prep, modeling, and dashboard (Windows friendly)
- **Flexible data handling**: works with included sample data or your own dataset

## Project Structure

```
skill-salary-correlation-study/
├── src/                      # Core project code
│   ├── data_preparation.py   # Data processing pipeline
│   └── model.py              # Statistical modeling and analysis
├── dashboard/                # Interactive visualization dashboard
│   ├── app.py                # Dash application UI components
│   ├── run_dashboard.py      # Dashboard launcher with data preparation
│   └── assets/               # Dashboard styling and static assets
├── data/                     # Data storage
│   ├── raw/                  # Input datasets (CSV format)
│   └── processed/            # Generated analysis outputs
├── reports/                  # Generated reports and visualizations
│   └── figures/              # Generated charts and plots
├── notebooks/                # Jupyter notebooks for exploration
└── tests/                    # Testing framework
```

### Key Components
- `src/data_preparation.py`: Processes raw data, extracts features, and generates analysis datasets
- `src/model.py`: Trains regression models, calculates coefficients, and generates insights and visualizations
- `dashboard/app.py`: Interactive Dash application with filters, charts, and data exploration tools
- `dashboard/run_dashboard.py`: Convenience launcher that prepares data if missing
- `notebooks/Skill_Salary_Correlation.ipynb`: Exploratory data analysis workflow
- `data/raw/`: Source datasets (CSV format) with sample data included
- `data/processed/`: Generated outputs (processed CSVs, model files, coefficients)
- `reports/`: Generated summaries, recommendations, and visualizations
- `requirements.txt`: Python dependencies
- `test_project.py`: End-to-end and component tests
- `start_project.bat`: Windows helper script to activate virtual environment and list commands

## Requirements
- Python 3.10+ recommended
- Windows, macOS, or Linux
- Required packages: pandas, numpy, scikit-learn, matplotlib, seaborn, dash, plotly

### Installation

```bash
# Create and activate virtual environment
python -m venv .venv

# Windows PowerShell
. .venv/Scripts/Activate.ps1
# Windows Command Prompt
.venv\Scripts\activate.bat
# macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Data Sources

### Included Sample Data
The project includes sample data files in the `data/raw/` directory:
- `ds_salaries.csv`: Primary dataset with salary and skill information
- `sample_ds_salaries.csv`: Smaller sample for quick testing

### Using Your Own Data
You can use your own dataset by placing CSV files in the `data/raw/` directory. The data preparation pipeline is designed to handle various data formats and will automatically process the following columns:

- **Required**: `salary_in_usd` or a combination of `salary` and `salary_currency`
- **Recommended**: 
  - `skills` columns (binary indicators for each skill)
  - `experience_years` or `experience_level` 
  - `job_title`, `industry`, `country`

If any recommended columns are missing, the pipeline will generate synthetic data or derive values from other fields.

### Automatic Data Acquisition
If no raw data file exists, the pipeline will:
1. Attempt to download from Kaggle (requires API token)
2. Fall back to a GitHub mirror if Kaggle is unavailable
3. Generate synthetic sample data as a last resort

### Kaggle API Setup (Optional)
To enable automatic downloads from Kaggle:
1. Create an API token from Kaggle → Account → API → Create New Token
2. Place the downloaded `kaggle.json` file at:
   - Windows: `%USERPROFILE%\.kaggle\kaggle.json`
   - macOS/Linux: `~/.kaggle/kaggle.json`
3. The data preparation script will automatically use these credentials when needed

## How to Run

The project follows a three-step workflow: data preparation, modeling, and visualization. Each step can be run independently or in sequence.

### 1) Data Preparation

This step processes raw data and generates analysis datasets:

**Outputs:**
- `data/processed/processed_salary_data.csv` - Main processed dataset
- `data/processed/skill_salary_analysis.csv` - Skill-specific salary analysis
- `data/processed/skill_combinations_analysis.csv` - Analysis of skill combinations

**Run with:**
```bash
python src/data_preparation.py
# or
python -m src.data_preparation
```

### 2) Model Training and Analysis

This step builds regression models and generates reports and visualizations:

**Outputs:**
- `data/processed/salary_prediction_model.joblib` - Trained model file
- `data/processed/model_coefficients.csv` - Model coefficients and impact values
- `reports/model_summary.txt` - Statistical summary of model performance
- `reports/top_5_insights.txt` - Key findings from the analysis
- `reports/data_driven_recommendations.txt` - Actionable recommendations
- `reports/figures/` - Generated charts and visualizations

**Run with:**
```bash
python src/model.py
# or
python -m src.model
```

### 3) Interactive Dashboard

The dashboard provides an interactive interface to explore the data and findings:

**Option A** (recommended - automatically runs data preparation if needed):
```bash
python dashboard/run_dashboard.py
```

**Option B** (assumes processed data already exists):
```bash
python dashboard/app.py
```

Once running, open `http://127.0.0.1:8050/` in your web browser.

**Dashboard Features:**
- Interactive filters for skills, job titles, industries, and countries
- Visualizations including:
  - Average salary by skill
  - Salary vs. experience trends
  - Skill-experience heatmap
  - Top skill combinations
  - Correlation matrix
- Responsive design for desktop and mobile viewing

### Exploratory Analysis Notebook (Optional)

For a more detailed exploration of the data:
```bash
jupyter notebook notebooks/Skill_Salary_Correlation.ipynb
```
Use for exploratory analysis and to inspect intermediate steps interactively.

## Testing
Quick run all tests:
```bash
python test_project.py
```
Tests cover:
- Data preparation outputs and required columns (`has_python`, `has_sql`, `has_aws`, `salary_usd`, `exp_bin`)
- Model training and metrics (prints R², RMSE, intercept and coefficients)
- Dashboard file presence and import
- Expected sample outputs in `data/processed/expected_*.csv`

## Expected Outputs (samples in repo)
- `data/processed/expected_processed_salary_data.csv`
- `data/processed/expected_skill_salary_analysis.csv`
- `data/processed/expected_skill_combinations_analysis.csv`
- `data/processed/expected_model_coefficients.csv`

Use these to validate your pipeline during development.

## Troubleshooting
- **Missing deps**: `pip install -r requirements.txt`
- **No data found**: run `python src/data_preparation.py` or place a CSV in `data/raw/`
- **Kaggle auth**: ensure `kaggle.json` is in the correct location and readable
- **Dashboard port in use**: change `port=8050` in `dashboard/app.py` or `run_dashboard.py`
- **Plots not generated**: ensure processed CSVs exist and `src/model.py` completed
- **Windows venv**: if `activate` fails in PowerShell, try `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## Contributing & Extending
- Add additional skill extraction rules in `src/data_preparation.py`
- Extend model feature engineering, regularization, or alternative models in `src/model.py`
- Customize dashboard layout/styles in `dashboard/app.py` and `dashboard/assets/style.css`

## License
For educational and portfolio use. Verify licenses of any external datasets before publishing or distribution.

