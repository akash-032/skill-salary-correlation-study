# Skill-Salary Correlation Dashboard

This interactive dashboard visualizes the relationship between skills, experience, and salaries across different industries and job roles. It's part of the Skill-Salary Correlation Study project.

## Features

- **Interactive Filtering**: Filter data by skills, job titles, industries, and countries
- **Key Metrics**: View average salary, top paying skill, experience premium, and sample size
- **Visualizations**:
  - Average Salary by Skill chart
  - Salary vs Experience scatter plot with trend line
  - Skill vs Experience heatmap
  - Top Paying Skill Combinations bubble chart
- **Insights Section**: View top skills by salary, best skill combinations, and career recommendations

## Running the Dashboard

### Prerequisites

Ensure you have installed all the required dependencies from the project's `requirements.txt` file.

```bash
pip install -r ../requirements.txt
```

### Option 1: Using the run script

The simplest way to run the dashboard is using the provided script:

```bash
python run_dashboard.py
```

This script will:
1. Check if processed data exists
2. Run the data preparation script if needed
3. Start the dashboard server

### Option 2: Running directly

Alternatively, you can run the app directly:

```bash
python app.py
```

### Accessing the Dashboard

Once running, access the dashboard in your web browser at:

```
http://127.0.0.1:8050/
```

## Data Sources

The dashboard uses processed data from:

- `data/processed/processed_salary_data.csv`: Main dataset with salary and skill information
- `data/processed/skill_salary_analysis.csv`: Analysis of salary differences by skill
- `data/processed/skill_combinations_analysis.csv`: Analysis of skill combination impacts

If these files don't exist, the dashboard will generate sample data for demonstration purposes.

## Customization

- **Styling**: Modify `assets/style.css` to change the dashboard appearance
- **Layout**: Edit the layout components in `app.py` to add or modify sections
- **Charts**: Adjust chart parameters in the callback functions to change visualization styles

## Troubleshooting

- If you encounter a "Port already in use" error, change the port number in the `app.run_server()` call
- If data doesn't appear, check that the data preparation script ran successfully
- For other issues, check the console output for error messages