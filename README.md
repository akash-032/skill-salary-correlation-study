# Skill–Salary Correlation Study 

Theme: Data for Career Intelligence

Objective: Analyze real-world job and salary datasets to uncover how skills, experience, and education influence income levels across industries. Core question: Which skills deliver the highest return on investment in today’s job market?

## Project Structure

- `notebooks/Skill_Salary_Correlation.ipynb` — end-to-end analysis (cleaning → EDA → modeling → insights)
- `data/raw/` — put raw datasets here (CSV/XLSX from Kaggle, surveys, custom scrapes)
- `data/processed/` — cleaned/standardized dataset exports
- `reports/figures/` — generated graphs for publishing
- `src/` — helper scripts (optional)
- `requirements.txt` — Python dependencies
- `dashboard/` — Dash app for interactive visualization

## Dataset Options
Use any of the following (ensure columns: Job Title, Skills, Experience Level/Years, Salary, Industry/Country optional):
- Kaggle: “Data Science Salaries 2024”, “Stack Overflow Developer Survey 2024”, “LinkedIn Job Postings Dataset”
- Open sources: Glassdoor/AmbitionBox reports, AI-Jobs.net, Level.fyi
- Custom: 50–100 manually collected postings

## Quickstart

1) Create a Python env and install deps:
```bash
python -m venv .venv && . .venv/Scripts/activate
pip install -r requirements.txt
```

2) Place a dataset in `data/raw/` (CSV preferred). Example expected columns:
- `job_title`, `skills` (comma-separated), `experience_years` or `experience_level`, `salary`, `currency` (or infer), `industry`, `country`

3) Launch the notebook:
```bash
jupyter notebook notebooks/Skill_Salary_Correlation.ipynb
```

### Optional: Kaggle Download (Windows)
1) Generate `kaggle.json` from your Kaggle account (Account → API → Create New Token).
2) Put it at `%USERPROFILE%\.kaggle\kaggle.json`.
3) In the notebook, use the Kaggle section to run a download like:
```python
# Example
# kaggle_download("arnabchaki/data-science-salaries-2023", filename_hint="Data_Science_Salaries_2023.csv")
```
4) Set the dataset filename for analysis:
```powershell
$env:RAW_DATA_FILE="Data_Science_Salaries_2023.csv"
```

## Run the Interactive Dashboard (Dash)
1) Ensure processed CSVs exist by running the notebook to completion (generates files in `data/processed/`).
2) Install dependencies (see Quickstart) and then:
```bash
python dashboard/app.py
```
3) Open your browser to `http://localhost:8050`.

Filters available: Skill, Role, Industry, Country. Charts include:
- Average Salary by Skill (bar)
- Salary vs Experience (scatter with trend)
- Skill vs Experience Heatmap (mean salary)
- Top Paying Skill Clusters (bubble)

## Deliverables
- Project Summary (200–400 words)
- Graphs/Dashboards showing skill–salary correlations
- Notebook/Dataset link for transparency
- Top 5 Insights (“Which skills pay the most and why”)
- Tags: #CareerData #SkillAnalytics #SalaryInsights #DataScience

## License
For educational/portfolio use. Verify dataset licenses before publishing.

