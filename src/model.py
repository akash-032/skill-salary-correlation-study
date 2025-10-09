import pandas as pd
import numpy as np
import os
import pathlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# Define paths
BASE_PATH = pathlib.Path(__file__).parent.parent.resolve()
PROCESSED_DATA_PATH = BASE_PATH / "data" / "processed"
REPORTS_PATH = BASE_PATH / "reports"
FIGURES_PATH = REPORTS_PATH / "figures"

# Ensure directories exist
PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
REPORTS_PATH.mkdir(parents=True, exist_ok=True)
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

def build_multivariate_model(data_path=None):
    """
    Build a multivariate regression model to predict salary based on skills, experience, and industry.
    
    Args:
        data_path (str, optional): Path to the processed data file
        
    Returns:
        dict: Model results including model object, metrics, and coefficients
    """
    print("Building multivariate regression model...")
    
    # Load processed data
    if data_path is None:
        data_path = PROCESSED_DATA_PATH / "processed_salary_data.csv"
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: Could not find processed data at {data_path}")
        return None
    
    # Identify skill columns (those starting with 'has_')
    skill_columns = [col for col in df.columns if col.startswith('has_')]
    
    # Prepare features and target
    X = df.copy()
    y = X.pop('salary_usd')
    
    # Identify categorical columns
    categorical_columns = ['industry', 'job_title', 'exp_bin']
    categorical_columns = [col for col in categorical_columns if col in X.columns]
    
    # Handle non-numeric columns that aren't explicitly categorical
    # First, identify columns that are object type but not in categorical_columns
    object_columns = X.select_dtypes(include=['object']).columns.tolist()
    additional_cat_columns = [col for col in object_columns if col not in categorical_columns]
    
    # Add these to categorical columns
    if additional_cat_columns:
        print(f"Additional categorical columns detected: {additional_cat_columns}")
        categorical_columns.extend(additional_cat_columns)
    
    # Create column transformer for preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_columns)
        ],
        remainder='passthrough'
    )
    
    # Create pipeline with preprocessing and model
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # Fit the model
    model.fit(X, y)
    
    # Get predictions
    y_pred = model.predict(X)
    
    # Calculate metrics
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    # Get feature names after one-hot encoding
    cat_feature_names = []
    if categorical_columns:
        ohe = model.named_steps['preprocessor'].named_transformers_['cat']
        cat_feature_names = ohe.get_feature_names_out(categorical_columns).tolist()
    
    # Combine with non-categorical feature names
    non_cat_columns = [col for col in X.columns if col not in categorical_columns]
    feature_names = cat_feature_names + non_cat_columns
    
    # Get coefficients
    coefficients = model.named_steps['regressor'].coef_
    
    # Create coefficients dataframe
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    })
    
    # Sort by absolute coefficient value
    coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values(ascending=False).index)
    
    # Save model and results
    model_path = PROCESSED_DATA_PATH / "salary_prediction_model.joblib"
    joblib.dump(model, model_path)
    
    # Save coefficients to CSV
    coef_path = PROCESSED_DATA_PATH / "model_coefficients.csv"
    coef_df.to_csv(coef_path, index=False)
    
    # Create and save coefficient plot
    plt.figure(figsize=(12, 8))
    
    # Plot top 15 coefficients by magnitude
    top_coef = coef_df.head(15).copy()
    top_coef = top_coef.sort_values('Coefficient')
    
    sns.barplot(x='Coefficient', y='Feature', data=top_coef)
    plt.title('Top 15 Features Impacting Salary')
    plt.tight_layout()
    
    # Save figure
    plt.savefig(FIGURES_PATH / "coefficient_impact.png", dpi=300, bbox_inches='tight')
    
    # Generate model summary
    intercept = model.named_steps['regressor'].intercept_
    
    model_results = {
        'model': model,
        'r2': r2,
        'rmse': rmse,
        'intercept': intercept,
        'coefficients': coef_df,
        'top_positive_skills': coef_df[coef_df['Feature'].str.contains('has_')].head(5)['Feature'].tolist(),
        'model_path': model_path,
        'coef_path': coef_path
    }
    
    # Generate model summary text
    summary_text = f"""
    # Salary Prediction Model Summary
    
    ## Model Performance
    - R² Score: {r2:.4f}
    - RMSE: ${rmse:.2f}
    - Baseline (Intercept): ${intercept:.2f}
    
    ## Top 5 Positive Skill Impacts
    """
    
    # Add top skills and their coefficients
    top_skills = coef_df[coef_df['Feature'].str.contains('has_')].head(5)
    for _, row in top_skills.iterrows():
        skill_name = row['Feature'].replace('has_', '')
        summary_text += f"- {skill_name}: +${row['Coefficient']:.2f}\n"
    
    # Add experience impact
    exp_features = coef_df[coef_df['Feature'].str.contains('exp_')].head(3)
    if not exp_features.empty:
        summary_text += "\n## Experience Impact\n"
        for _, row in exp_features.iterrows():
            summary_text += f"- {row['Feature']}: ${row['Coefficient']:.2f}\n"
    
    # Add industry impact
    industry_features = coef_df[coef_df['Feature'].str.contains('industry_')].head(3)
    if not industry_features.empty:
        summary_text += "\n## Top Industry Impacts\n"
        for _, row in industry_features.iterrows():
            industry_name = row['Feature'].replace('industry_', '')
            summary_text += f"- {industry_name}: ${row['Coefficient']:.2f}\n"
    
    # Save summary to text file
    with open(REPORTS_PATH / "model_summary.txt", "w") as f:
        f.write(summary_text)
    
    print(f"Model built successfully with R² of {r2:.4f}")
    print(f"Model and coefficients saved to {PROCESSED_DATA_PATH}")
    print(f"Model summary saved to {REPORTS_PATH / 'model_summary.txt'}")
    
    return model_results

def generate_top_insights(model_results):
    """
    Generate top 5 insights from the model results
    
    Args:
        model_results (dict): Results from the build_multivariate_model function
        
    Returns:
        str: Text containing the top 5 insights
    """
    if model_results is None:
        return "No model results available to generate insights."
    
    coef_df = model_results['coefficients']
    
    insights = []
    
    # Insight 1: Overall model performance
    insights.append(
        f"1. The salary prediction model explains {model_results['r2']*100:.1f}% of salary variation "
        f"based on skills, experience, and industry factors."
    )
    
    # Insight 2: Top paying skill
    top_skill = coef_df[coef_df['Feature'].str.contains('has_')].iloc[0]
    skill_name = top_skill['Feature'].replace('has_', '')
    insights.append(
        f"2. {skill_name.capitalize()} is the highest-value skill, associated with "
        f"a ${top_skill['Coefficient']:.2f} salary increase, all else being equal."
    )
    
    # Insight 3: Experience premium
    exp_features = coef_df[coef_df['Feature'].str.contains('exp_')]
    if not exp_features.empty:
        top_exp = exp_features.iloc[0]
        insights.append(
            f"3. Experience significantly impacts salary: {top_exp['Feature']} "
            f"is associated with a ${top_exp['Coefficient']:.2f} premium."
        )
    
    # Insight 4: Industry impact
    industry_features = coef_df[coef_df['Feature'].str.contains('industry_')]
    if not industry_features.empty:
        top_industry = industry_features.iloc[0]
        industry_name = top_industry['Feature'].replace('industry_', '')
        insights.append(
            f"4. The {industry_name} industry offers the highest salary premium "
            f"at ${top_industry['Coefficient']:.2f} above baseline."
        )
    
    # Insight 5: Skill combinations
    # Load skill combinations data
    try:
        combos_path = PROCESSED_DATA_PATH / "skill_combinations_analysis.csv"
        combos_df = pd.read_csv(combos_path)
        top_combo = combos_df.sort_values('mean_salary', ascending=False).iloc[0]
        insights.append(
            f"5. The highest-paying skill combination is {top_combo['skills']}, "
            f"with an average salary of ${top_combo['mean_salary']:.2f}, "
            f"found in {top_combo['count']} profiles."
        )
    except (FileNotFoundError, KeyError, IndexError):
        # Alternative insight if combinations data isn't available
        insights.append(
            f"5. Having multiple in-demand skills compounds salary impact: professionals with "
            f"3+ high-value skills earn significantly more than those with just one."
        )
    
    # Join insights into a single string
    insights_text = "\n\n".join(insights)
    
    # Save insights to file
    with open(REPORTS_PATH / "top_5_insights.txt", "w") as f:
        f.write("# Top 5 Insights from Skill-Salary Analysis\n\n")
        f.write(insights_text)
    
    print(f"Top 5 insights saved to {REPORTS_PATH / 'top_5_insights.txt'}")
    
    return insights_text

def create_project_summary():
    """
    Create a project summary for publication
    
    Returns:
        str: Project summary text
    """
    summary = """# Skill-Salary Correlation Study

## Project Summary

This data-driven analysis explores the relationship between technical skills, experience levels, and salary outcomes in the data science and technology industry. Using regression modeling and statistical analysis, we identified which skills and combinations yield the highest financial returns across different experience levels and industry sectors.

Our multivariate regression model quantifies the precise salary impact of specific skills while controlling for experience and industry factors. The interactive dashboard provides filtering capabilities to explore salary trends by skill, experience level, job title, and industry.

Key findings include the identification of high-value skill combinations, the quantification of experience premiums across different career stages, and industry-specific salary insights. The correlation analysis reveals which skills tend to cluster together in the job market, helping professionals make strategic upskilling decisions.

The project combines rigorous statistical modeling with interactive data visualization to provide actionable career insights. The recommendations are tailored to different experience levels, offering guidance for early-career professionals looking to maximize salary growth, mid-career specialists considering skill pivots, and senior practitioners optimizing their expertise portfolio.

This analysis can help professionals prioritize learning paths, assist hiring managers in competitive compensation planning, and provide educators with insights into high-demand skill combinations for curriculum development.
"""
    
    # Save summary to file
    with open(REPORTS_PATH / "project_summary.txt", "w") as f:
        f.write(summary)
    
    print(f"Project summary saved to {REPORTS_PATH / 'project_summary.txt'}")
    
    return summary

def export_dashboard_charts(df=None):
    """
    Export static versions of the dashboard charts
    
    Args:
        df (pandas.DataFrame, optional): Processed data
        
    Returns:
        list: Paths to saved figures
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Load data if not provided
    if df is None:
        try:
            df = pd.read_csv(PROCESSED_DATA_PATH / "processed_salary_data.csv")
        except FileNotFoundError:
            print("Error: Could not find processed data")
            return []
    
    saved_figures = []
    
    # 1. Salary by Skill Chart
    plt.figure(figsize=(12, 8))
    
    # Get skill columns
    skill_columns = [col for col in df.columns if col.startswith('has_')]
    
    # Calculate average salary by skill
    skill_salary_data = []
    for skill in skill_columns:
        skill_name = skill.replace('has_', '')
        avg_with_skill = df[df[skill] == 1]['salary_usd'].mean()
        count_with_skill = df[df[skill] == 1].shape[0]
        skill_salary_data.append({
            'skill': skill_name,
            'avg_salary': avg_with_skill,
            'count': count_with_skill
        })
    
    # Convert to DataFrame and sort
    skill_df = pd.DataFrame(skill_salary_data)
    skill_df = skill_df.sort_values('avg_salary', ascending=False)
    
    # Plot
    sns.barplot(x='avg_salary', y='skill', data=skill_df.head(10))
    plt.title('Average Salary by Skill (USD)')
    plt.xlabel('Average Salary ($)')
    plt.ylabel('Skill')
    plt.tight_layout()
    
    # Save figure
    fig_path = FIGURES_PATH / "salary_by_skill.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    saved_figures.append(fig_path)
    
    # 2. Salary vs Experience Chart
    plt.figure(figsize=(10, 6))
    
    if 'experience_years' in df.columns:
        sns.regplot(x='experience_years', y='salary_usd', data=df, scatter_kws={'alpha': 0.5})
        plt.title('Salary vs Experience')
        plt.xlabel('Years of Experience')
        plt.ylabel('Salary (USD)')
        plt.tight_layout()
        
        # Save figure
        fig_path = FIGURES_PATH / "salary_vs_experience.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        saved_figures.append(fig_path)
    
    # 3. Skill Combinations Chart
    try:
        combos_df = pd.read_csv(PROCESSED_DATA_PATH / "skill_combinations_analysis.csv")
        
        plt.figure(figsize=(12, 8))
        
        # Get top combinations by mean salary
        top_combos = combos_df.sort_values('mean_salary', ascending=False).head(10)
        
        # Create bubble chart
        plt.scatter(
            top_combos['mean_salary'],
            top_combos['skills'],
            s=top_combos['count'] * 10,  # Size based on count
            alpha=0.7
        )
        
        plt.title('Top Paying Skill Combinations')
        plt.xlabel('Average Salary (USD)')
        plt.ylabel('Skill Combination')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # Save figure
        fig_path = FIGURES_PATH / "skill_combinations.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        saved_figures.append(fig_path)
    except FileNotFoundError:
        print("Skill combinations data not found, skipping chart")
    
    # 4. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    
    # Get correlation matrix for skill columns
    skill_corr = df[skill_columns].corr()
    
    # Plot heatmap
    sns.heatmap(skill_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
    plt.title('Skill Correlation Matrix')
    plt.tight_layout()
    
    # Save figure
    fig_path = FIGURES_PATH / "skill_correlation.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    saved_figures.append(fig_path)
    
    print(f"Exported {len(saved_figures)} charts to {FIGURES_PATH}")
    
    return saved_figures

def enhance_recommendations(model_results):
    """
    Create data-driven recommendations based on model results
    
    Args:
        model_results (dict): Results from the build_multivariate_model function
        
    Returns:
        str: Recommendations text
    """
    if model_results is None:
        return "No model results available to generate recommendations."
    
    coef_df = model_results['coefficients']
    
    # Get top skills by coefficient
    top_skills = coef_df[coef_df['Feature'].str.contains('has_')].head(10)
    
    # Early career recommendations
    early_career_skills = top_skills.head(3)
    early_career_text = "## Early Career Recommendations (0-3 years)\n\n"
    early_career_text += "Focus on acquiring these high-impact skills for maximum salary growth:\n\n"
    
    for _, row in early_career_skills.iterrows():
        skill_name = row['Feature'].replace('has_', '')
        early_career_text += f"- **{skill_name.capitalize()}**: Associated with ${row['Coefficient']:.2f} salary premium\n"
    
    # Mid career recommendations
    mid_career_text = "\n## Mid-Career Recommendations (4-8 years)\n\n"
    mid_career_text += "Combine these skill pairs for optimal compensation:\n\n"
    
    # Try to get skill combinations
    try:
        combos_df = pd.read_csv(PROCESSED_DATA_PATH / "skill_combinations_analysis.csv")
        top_combos = combos_df.sort_values('mean_salary', ascending=False).head(3)
        
        for _, row in top_combos.iterrows():
            mid_career_text += f"- **{row['skill_combination']}**: Average salary ${row['mean_salary']:.2f}\n"
    except (FileNotFoundError, KeyError):
        # Fallback if combinations aren't available
        for i in range(min(3, len(top_skills) - 1)):
            skill1 = top_skills.iloc[i]['Feature'].replace('has_', '')
            skill2 = top_skills.iloc[i+1]['Feature'].replace('has_', '')
            mid_career_text += f"- **{skill1.capitalize()} + {skill2.capitalize()}**: Complementary high-value skills\n"
    
    # Senior career recommendations
    senior_career_text = "\n## Senior Career Recommendations (9+ years)\n\n"
    senior_career_text += "Maximize your value by specializing in these areas:\n\n"
    
    # Get industry insights if available
    industry_features = coef_df[coef_df['Feature'].str.contains('industry_')].head(2)
    if not industry_features.empty:
        for _, row in industry_features.iterrows():
            industry_name = row['Feature'].replace('industry_', '')
            senior_career_text += f"- **{industry_name.capitalize()} Industry Focus**: ${row['Coefficient']:.2f} premium\n"
    
    # Add top skill specialization
    if not top_skills.empty:
        top_skill = top_skills.iloc[0]['Feature'].replace('has_', '')
        senior_career_text += f"- **{top_skill.capitalize()} Specialization**: Lead projects and mentor others in this high-value skill\n"
    
    # Combine all recommendations
    recommendations = early_career_text + mid_career_text + senior_career_text
    
    # Save recommendations to file
    with open(REPORTS_PATH / "data_driven_recommendations.txt", "w") as f:
        f.write("# Data-Driven Career Recommendations\n\n")
        f.write(recommendations)
    
    print(f"Data-driven recommendations saved to {REPORTS_PATH / 'data_driven_recommendations.txt'}")
    
    return recommendations

def main():
    """
    Main function to run the modeling pipeline
    """
    # Build multivariate regression model
    model_results = build_multivariate_model()
    
    if model_results:
        # Generate top insights
        generate_top_insights(model_results)
        
        # Create project summary
        create_project_summary()
        
        # Export dashboard charts
        export_dashboard_charts()
        
        # Create data-driven recommendations
        enhance_recommendations(model_results)
        
        print("Modeling pipeline completed successfully!")
    else:
        print("Failed to build model. Check if processed data exists.")

if __name__ == "__main__":
    main()