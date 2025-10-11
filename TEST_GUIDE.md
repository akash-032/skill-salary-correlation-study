# Test Guide for Skill-Salary Correlation Study

## Overview
This guide provides sample data and expected outputs to test your project functionality.

## Test Data

### Sample Dataset
- **File**: `data/raw/test_sample_ds_salaries.csv`
- **Size**: 20 records
- **Features**: Contains realistic data science salary data with various experience levels, job titles, and company sizes
- **Salary Range**: $55,000 - $200,000 USD

### Expected Outputs

#### 1. Processed Data (`data/processed/expected_processed_salary_data.csv`)
- **Features**: Original data + skill columns (has_python, has_sql, etc.) + experience bins
- **Skills**: 10 different technical skills with binary indicators
- **Experience Bins**: 0-2 years, 3-5 years, 6-10 years, 10+ years

#### 2. Skill-Salary Analysis (`data/processed/expected_skill_salary_analysis.csv`)
- **Top Skills by Salary Impact**:
  - Python: $118,750 average salary
  - SQL: $108,333 average salary  
  - AWS: $120,000 average salary
  - PowerBI: $165,000 average salary (highest value)

#### 3. Skill Combinations (`data/processed/expected_skill_combinations_analysis.csv`)
- **Top Combinations**:
  - Python + SQL: $115,000 average
  - Python + AWS: $120,000 average
  - SQL + AWS: $120,000 average

#### 4. Model Coefficients (`data/processed/expected_model_coefficients.csv`)
- **Highest Value Skills**:
  - PowerBI: +$25,000 salary impact
  - GCP: +$20,000 salary impact
  - R: +$15,000 salary impact
- **Experience Impact**:
  - 10+ years: +$50,000
  - 6-10 years: +$30,000
  - 3-5 years: +$15,000

## Running Tests

### Quick Test
```bash
python test_project.py
```

### Individual Component Tests

#### 1. Test Data Preparation Only
```python
from src.data_preparation import prepare_data
import pandas as pd

# Load test data
df = pd.read_csv("data/raw/test_sample_ds_salaries.csv")
cleaned_df, skill_salary_df, skill_combos_df = prepare_data(df)

print(f"Processed data shape: {cleaned_df.shape}")
print(f"Skill analysis shape: {skill_salary_df.shape}")
```

#### 2. Test Model Building Only
```python
from src.model import build_multivariate_model

# Use expected processed data
model_results = build_multivariate_model("data/processed/expected_processed_salary_data.csv")
print(f"Model R²: {model_results['r2']:.4f}")
print(f"Model RMSE: ${model_results['rmse']:.2f}")
```

#### 3. Test Dashboard
```bash
cd dashboard
python run_dashboard.py
```

## Expected Results

### Model Performance
- **R² Score**: Should be > 0.7 (good fit)
- **RMSE**: Should be < $20,000 (reasonable prediction error)
- **Top Skills**: PowerBI, GCP, R should have highest coefficients

### Data Processing
- **Skill Columns**: Should have 10+ binary skill indicators
- **Experience Bins**: Should map experience levels to 4 bins
- **Salary Range**: Should maintain original salary distribution

### Dashboard Features
- **Interactive Filters**: Experience level, job title, company size
- **Charts**: Salary by skill, experience correlation, skill combinations
- **Responsive Design**: Should work on different screen sizes

## Troubleshooting

### Common Issues

1. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **File Not Found Errors**
   - Ensure you're running from the project root directory
   - Check that all data files exist in the correct locations

3. **Import Errors**
   - Make sure the `src` directory is in your Python path
   - Check that all Python files have proper imports

4. **Model Performance Issues**
   - If R² is too low, check that skill columns are properly created
   - Ensure salary data is in USD and properly scaled

### Validation Checklist

- [ ] Test data loads without errors
- [ ] Data preparation creates skill columns
- [ ] Model builds successfully with R² > 0.5
- [ ] Dashboard starts without errors
- [ ] All expected output files are generated
- [ ] Charts and visualizations display correctly

## Success Criteria

Your project is working correctly if:
1. All tests in `test_project.py` pass
2. Model R² score is > 0.5
3. Dashboard loads and displays data
4. Skill-salary relationships make logical sense
5. Experience level impacts are positive and increasing

## Next Steps

Once tests pass:
1. Run with the full dataset (`ds_salaries.csv`)
2. Generate insights and recommendations
3. Deploy dashboard for interactive exploration
4. Create presentation materials from the analysis

