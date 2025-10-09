import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import os
import pathlib
from sklearn.linear_model import LinearRegression

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[
    'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap',
    'https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap',
    'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css'
])
server = app.server

# App title
app.title = "Skill-Salary Correlation Dashboard"

# Define paths
BASE_PATH = pathlib.Path(__file__).parent.parent.resolve()
DATA_PATH = BASE_PATH / "data" / "processed"

# Load data (with sample data as fallback)
def load_data():
    try:
        # Try to load the processed data
        df = pd.read_csv(DATA_PATH / "processed_salary_data.csv")
        skill_salary_df = pd.read_csv(DATA_PATH / "skill_salary_analysis.csv")
        skill_combos_df = pd.read_csv(DATA_PATH / "skill_combinations_analysis.csv")
        
        return df, skill_salary_df, skill_combos_df
    
    except FileNotFoundError:
        # If files don't exist, create sample data
        print("Warning: Processed data files not found. Using sample data.")
        
        # Sample main dataset
        sample_data = {
            'job_title': ['Data Scientist', 'Software Engineer', 'Data Analyst', 'ML Engineer', 'Product Manager'] * 5,
            'experience_years': [3, 5, 2, 4, 7] * 5,
            'salary_usd': [120000, 140000, 85000, 130000, 150000] * 5,
            'industry': ['Technology', 'Finance', 'Healthcare', 'Technology', 'Retail'] * 5,
            'country': ['USA', 'USA', 'USA', 'USA', 'USA'] * 5,
            'exp_bin': ['3-5 years', '3-5 years', '0-2 years', '3-5 years', '6-10 years'] * 5
        }
        
        # Add skill columns
        skills = ['Python', 'SQL', 'JavaScript', 'Machine Learning', 'AWS']
        for skill in skills:
            skill_col = f'has_{skill.lower()}'
            sample_data[skill_col] = np.random.randint(0, 2, size=25)
        
        df = pd.DataFrame(sample_data)
        
        # Sample skill salary data
        skill_salary_data = []
        for skill in skills:
            skill_salary_data.append({
                'skill': skill,
                'mean_with_skill': np.random.randint(100000, 150000),
                'mean_without_skill': np.random.randint(80000, 100000),
                'salary_difference': np.random.randint(10000, 30000),
                'salary_difference_pct': np.random.randint(10, 30)
            })
        skill_salary_df = pd.DataFrame(skill_salary_data)
        
        # Sample skill combinations data
        skill_combos_data = []
        for i in range(10):
            skill1, skill2 = np.random.choice(skills, 2, replace=False)
            skill_combos_data.append({
                'skills': f"{skill1} + {skill2}",
                'mean_salary': np.random.randint(120000, 180000),
                'median_salary': np.random.randint(110000, 170000),
                'count': np.random.randint(5, 20)
            })
        skill_combos_df = pd.DataFrame(skill_combos_data)
        
        return df, skill_salary_df, skill_combos_df

# Load the data
df, skill_salary_df, skill_combos_df = load_data()

# Get unique values for filters
skills = [col.replace('has_', '').replace('_', ' ').title() for col in df.columns if col.startswith('has_')]
job_titles = sorted(df['job_title'].unique())
industries = sorted(df['industry'].unique())
countries = sorted(df['country'].unique())

# Initialize dashboard with data on load
# Pre-calculate some basic metrics for initial display
initial_avg_salary = f"${df['salary_usd'].mean():,.0f}"
initial_sample_size = str(len(df))

# Find initial top skill
initial_skill_cols = [col for col in df.columns if col.startswith('has_')]
initial_skill_means = {}
for col in initial_skill_cols:
    skill_name = col.replace('has_', '').replace('_', ' ').title()
    if df[col].sum() > 0:
        initial_skill_means[skill_name] = df[df[col] == 1]['salary_usd'].mean()
initial_top_skill = max(initial_skill_means.items(), key=lambda x: x[1])[0] if initial_skill_means else "Python"

# Calculate initial experience premium
initial_exp_premium = "N/A"
if 'experience_years' in df.columns and len(df) > 1:
    from sklearn.linear_model import LinearRegression
    X = df[['experience_years']]
    y = df['salary_usd']
    model = LinearRegression().fit(X, y)
    premium_per_year = model.coef_[0]
    avg_salary_value = df['salary_usd'].mean()
    initial_exp_premium = f"{premium_per_year / avg_salary_value * 100:.1f}% per year"

# Create initial skill salary chart data
import plotly.express as px
initial_skill_salary_data = []
for skill in skills[:10]:  # Top 10 skills
    skill_col = f'has_{skill.lower().replace(" ", "_")}'
    if skill_col in df.columns and df[skill_col].sum() > 0:
        with_skill = df[df[skill_col] == 1]['salary_usd'].mean()
        initial_skill_salary_data.append({
            'skill': skill,
            'mean_with_skill': with_skill,
            'count': df[skill_col].sum()
        })

initial_skill_salary_chart_df = pd.DataFrame(initial_skill_salary_data)
if len(initial_skill_salary_chart_df) > 0:
    initial_skill_salary_chart = px.bar(
        initial_skill_salary_chart_df.sort_values('mean_with_skill', ascending=False),
        x='skill',
        y='mean_with_skill',
        color='mean_with_skill',
        labels={'skill': 'Skill', 'mean_with_skill': 'Average Salary (USD)', 'count': 'Number of Professionals'},
        color_continuous_scale='Viridis',
        hover_data=['count'],
        title="Average Salary by Skill"
    )
    initial_skill_salary_chart.update_layout(
        xaxis_title='Skill',
        yaxis_title='Average Salary (USD)',
        xaxis={'categoryorder':'total descending'},
        height=350,
        title_x=0.5,
        title_font_size=16,
        autosize=True,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    initial_skill_salary_chart.update_yaxes(tickprefix="$", tickformat=",")
else:
    initial_skill_salary_chart = {"data": [], "layout": {"title": "No data available"}}

# Create initial experience chart
initial_experience_chart = {"data": [], "layout": {"title": "Click 'Apply Filters' to view data"}}
if 'experience_years' in df.columns and len(df) > 1:
    initial_experience_chart = px.scatter(
        df.sample(min(100, len(df))),  # Sample for performance
        x='experience_years',
        y='salary_usd',
        color='job_title' if len(df['job_title'].unique()) <= 10 else None,
        size='salary_usd',
        hover_name='job_title',
        trendline='ols',
        labels={'experience_years': 'Years of Experience', 'salary_usd': 'Salary (USD)', 'job_title': 'Job Title'},
        title="Salary Growth with Experience"
    )
    initial_experience_chart.update_layout(
        xaxis_title='Years of Experience',
        yaxis_title='Salary (USD)',
        height=350,
        title_x=0.5,
        title_font_size=16,
        autosize=True,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    initial_experience_chart.update_yaxes(tickprefix="$", tickformat=",")

# Define the app layout
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("Skill-Salary Correlation Dashboard", className="header-title"),
        html.P("Explore how different skills impact salary levels across industries and experience levels", 
               className="header-description")
    ], className="header"),
    
    # Filters section
    html.Div([
        html.Div([
            html.Label("Select Skills:"),
            dcc.Dropdown(
                id="skill-filter",
                options=[{"label": skill, "value": skill} for skill in skills],
                multi=True,
                placeholder="Select skills...",
                className="filter-dropdown"
            )
        ], className="filter-item"),
        
        html.Div([
            html.Label("Job Title:"),
            dcc.Dropdown(
                id="job-filter",
                options=[{"label": job, "value": job} for job in job_titles],
                multi=True,
                placeholder="Select job titles...",
                className="filter-dropdown"
            )
        ], className="filter-item"),
        
        html.Div([
            html.Label("Industry:"),
            dcc.Dropdown(
                id="industry-filter",
                options=[{"label": industry, "value": industry} for industry in industries],
                multi=True,
                placeholder="Select industries...",
                className="filter-dropdown"
            )
        ], className="filter-item"),
        
        html.Div([
            html.Label("Country:"),
            dcc.Dropdown(
                id="country-filter",
                options=[{"label": country, "value": country} for country in countries],
                multi=True,
                placeholder="Select countries...",
                className="filter-dropdown"
            )
        ], className="filter-item"),
        
        html.Button("Apply Filters", id="apply-filters", className="filter-button")
    ], className="filters-container"),
    
    # Key metrics section
    html.Div([
        html.Div([
            html.Div(className="metric-icon", children=html.I(className="fas fa-dollar-sign")),
            html.Div([
                html.H4("Average Salary"),
                html.Div(id="avg-salary", children=initial_avg_salary, className="metric-value"),
                html.P(id="salary-context", children=f"Based on {initial_sample_size} profiles", className="metric-context")
            ])
        ], className="metric-card metric-item"),
        
        html.Div([
            html.Div(className="metric-icon", children=html.I(className="fas fa-award")),
            html.Div([
                html.H4("Top Paying Skill"),
                html.Div(id="top-skill", children=initial_top_skill, className="metric-value"),
                html.P(id="skill-context", children="Highest average salary", className="metric-context")
            ])
        ], className="metric-card metric-item"),
        
        html.Div([
            html.Div(className="metric-icon", children=html.I(className="fas fa-chart-line")),
            html.Div([
                html.H4("Experience Premium"),
                html.Div(id="exp-premium", children=initial_exp_premium, className="metric-value"),
                html.P(id="exp-context", children="Senior vs Junior salary difference", className="metric-context")
            ])
        ], className="metric-card metric-item"),
        
        html.Div([
            html.Div(className="metric-icon", children=html.I(className="fas fa-users")),
            html.Div([
                html.H4("Sample Size"),
                html.Div(id="sample-size", children=initial_sample_size, className="metric-value"),
                html.P(id="sample-context", children="Number of data points", className="metric-context")
            ])
        ], className="metric-card metric-item")
    ], className="metrics-container"),
    
    # Main visualization section
    html.Div([
        # First row of charts
        html.Div([
            html.Div([
                html.H3("Average Salary by Skill (USD)"),
                dcc.Graph(id="salary-by-skill-chart", figure=initial_skill_salary_chart, config={'responsive': True, 'displayModeBar': False}),
                html.P(id="salary-insight", className="chart-insight")
            ], className="chart-container"),
            
            html.Div([
                html.H3("Salary vs Experience"),
                dcc.Graph(id="salary-experience-chart", figure=initial_experience_chart, config={'responsive': True, 'displayModeBar': False}),
                html.P(id="experience-insight", className="chart-insight")
            ], className="chart-container"),
        ], className="charts-row"),
        
        # Second row of charts
        html.Div([
            html.Div([
                html.H3("Skill vs Experience Heatmap"),
                dcc.Graph(id="skill-experience-heatmap", config={'responsive': True, 'displayModeBar': False}),
                html.P(id="heatmap-insight", className="chart-insight")
            ], className="chart-container"),
            
            html.Div([
                html.H3("Top Paying Skill Combinations"),
                dcc.Graph(id="skill-combinations-chart", config={'responsive': True, 'displayModeBar': False}),
                html.P(id="combinations-insight", className="chart-insight")
            ], className="chart-container"),
        ], className="charts-row"),
        
        # Third row - full width correlation heatmap
        html.Div([
            html.Div([
                html.H3("Skills Correlation Matrix"),
                dcc.Graph(id="correlation-heatmap", config={'responsive': True, 'displayModeBar': False}),
                html.P(id="correlation-insight", className="chart-insight")
            ], className="chart-container full-width")
        ], className="charts-row"),
        
        # Dynamic Insights Section
        html.Div([
            html.H3("Data-Driven Insights", className="insights-header"),
            html.Ul(id="dynamic-insights", className="insights-list")
        ], className="chart-container full-width")
    ], className="main-visualization-container"),
    
    # Insights section
    html.Div([
        html.H2("Key Insights"),
        html.Div([
            html.Div([
                html.H3("Top 5 Skills by Average Salary"),
                html.Ol(id="top-skills-list", children=[
                    html.Li("Skill 1 (+XX%)"),
                    html.Li("Skill 2 (+XX%)"),
                    html.Li("Skill 3 (+XX%)"),
                    html.Li("Skill 4 (+XX%)"),
                    html.Li("Skill 5 (+XX%)")
                ])
            ], className="insight-card"),
            
            html.Div([
                html.H3("Best Skill Combinations"),
                html.Ol(id="top-combos-list", children=[
                    html.Li("Combo 1 ($XXX,XXX)"),
                    html.Li("Combo 2 ($XXX,XXX)"),
                    html.Li("Combo 3 ($XXX,XXX)")
                ])
            ], className="insight-card"),
            
            html.Div([
                html.H3("Career Recommendations"),
                html.Ul(id="recommendations-list", children=[
                    html.Li("Early Career: Focus on X, Y, Z"),
                    html.Li("Mid-Career: Develop expertise in A, B, C"),
                    html.Li("Senior Level: Combine technical skills with leadership")
                ])
            ], className="insight-card")
        ], className="insights-container")
    ], className="insights-section"),
    
    # Footer
    html.Footer([
        html.P(["Skill-Salary Correlation Study | ", 
                html.A("Data Science Portfolio Project", href="#")]),
        html.P("Data sources: Kaggle, Stack Overflow Developer Survey, and other public datasets")
    ], className="footer")
], className="dashboard-container")

# Callback for updating all charts and metrics
@app.callback(
    [
        Output("avg-salary", "children"),
        Output("top-skill", "children"),
        Output("exp-premium", "children"),
        Output("sample-size", "children"),
        Output("salary-by-skill-chart", "figure"),
        Output("salary-experience-chart", "figure"),
        Output("skill-experience-heatmap", "figure"),
        Output("skill-combinations-chart", "figure"),
        Output("correlation-heatmap", "figure"),
        Output("top-skills-list", "children"),
        Output("top-combos-list", "children"),
        Output("recommendations-list", "children"),
        Output("salary-context", "children"),
        Output("skill-context", "children"),
        Output("experience-insight", "children"),
        Output("heatmap-insight", "children"),
        Output("combinations-insight", "children"),
        Output("correlation-insight", "children"),
        Output("dynamic-insights", "children")
    ],
    [Input("apply-filters", "n_clicks")],
    [
        State("skill-filter", "value"),
        State("job-filter", "value"),
        State("industry-filter", "value"),
        State("country-filter", "value")
    ]
)
def update_dashboard(n_clicks, selected_skills, selected_jobs, selected_industries, selected_countries):
    # Show all data initially when page loads (n_clicks is None) or when filters are applied
    # No filtering means show all data
    
    # Filter the dataframe based on selections
    filtered_df = df.copy()
    
    if selected_jobs and len(selected_jobs) > 0:
        filtered_df = filtered_df[filtered_df['job_title'].isin(selected_jobs)]
        
    if selected_industries and len(selected_industries) > 0:
        filtered_df = filtered_df[filtered_df['industry'].isin(selected_industries)]
        
    if selected_countries and len(selected_countries) > 0:
        filtered_df = filtered_df[filtered_df['country'].isin(selected_countries)]
    
    if selected_skills and len(selected_skills) > 0:
        # Filter for records that have at least one of the selected skills
        skill_mask = pd.Series(False, index=filtered_df.index)
        for skill in selected_skills:
            skill_col = f'has_{skill.lower().replace(" ", "_")}'
            if skill_col in filtered_df.columns:
                skill_mask = skill_mask | (filtered_df[skill_col] == 1)
        filtered_df = filtered_df[skill_mask]
    
    # If no data after filtering, return empty charts
    if filtered_df.empty:
        return (
            "$0",  # avg-salary
            "-",   # top-skill
            "0%",  # exp-premium
            "0",   # sample-size
            empty_chart("No data available for the selected filters"),  # salary-by-skill-chart
            empty_chart("No data available for the selected filters"),  # salary-experience-chart
            empty_chart("No data available for the selected filters"),  # skill-experience-heatmap
            empty_chart("No data available for the selected filters"),  # skill-combinations-chart
            empty_chart("No data available for the selected filters"),  # correlation-heatmap
            [html.Li("No data available")],  # top-skills-list
            [html.Li("No data available")],  # top-combos-list
            [html.Li("No data available")],  # recommendations-list
            "",  # salary-context
            "",  # skill-context
            "",  # experience-insight
            "",  # heatmap-insight
            "",  # combinations-insight
            "",  # correlation-insight
            [html.Li("No data available for the selected filters")]  # dynamic-insights
        )
    
    # Calculate metrics
    avg_salary = f"${filtered_df['salary_usd'].mean():,.0f}"
    
    # Find top skill (simplified for demo)
    skill_cols = [col for col in filtered_df.columns if col.startswith('has_')]
    skill_means = {}
    for col in skill_cols:
        skill_name = col.replace('has_', '').replace('_', ' ').title()
        if filtered_df[col].sum() > 0:  # Only consider skills that are present
            skill_means[skill_name] = filtered_df[filtered_df[col] == 1]['salary_usd'].mean()
    
    top_skill = max(skill_means.items(), key=lambda x: x[1])[0] if skill_means else "-"
    
    # Calculate experience premium (simplified)
    exp_premium = "N/A"
    premium_per_year = 0
    if 'experience_years' in filtered_df.columns and len(filtered_df) > 1:
        try:
            # Simple linear model to estimate premium per year
            X = filtered_df[['experience_years']]
            y = filtered_df['salary_usd']
            model = LinearRegression().fit(X, y)
            premium_per_year = model.coef_[0]
            avg_salary_value = filtered_df['salary_usd'].mean()
            exp_premium = f"{premium_per_year / avg_salary_value * 100:.1f}% per year"
        except Exception as e:
            exp_premium = "N/A"
            premium_per_year = 0
    
    sample_size = str(len(filtered_df))
    
    # Create charts
    # 1. Salary by Skill Chart
    skill_salary_data = []
    for skill in skills:
        skill_col = f'has_{skill.lower().replace(" ", "_")}'
        if skill_col in filtered_df.columns and filtered_df[skill_col].sum() > 0:
            with_skill = filtered_df[filtered_df[skill_col] == 1]['salary_usd'].mean()
            without_skill = filtered_df[filtered_df[skill_col] == 0]['salary_usd'].mean() if (filtered_df[skill_col] == 0).sum() > 0 else 0
            skill_salary_data.append({
                'skill': skill,
                'mean_with_skill': with_skill,
                'count': filtered_df[skill_col].sum()
            })
    
    skill_salary_chart_df = pd.DataFrame(skill_salary_data)
    if len(skill_salary_chart_df) > 0:
        skill_salary_chart = px.bar(
            skill_salary_chart_df.sort_values('mean_with_skill', ascending=False),
            x='skill',
            y='mean_with_skill',
            color='mean_with_skill',
            labels={'skill': 'Skill', 'mean_with_skill': 'Average Salary (USD)', 'count': 'Number of Professionals'},
            color_continuous_scale='Viridis',
            hover_data=['count'],
            title="Average Salary by Skill"
        )
        skill_salary_chart.update_layout(
            xaxis_title='Skill',
            yaxis_title='Average Salary (USD)',
            xaxis={'categoryorder':'total descending'},
            height=350,
            title_x=0.5,
            title_font_size=16,
            autosize=True,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        # Add currency formatting to y-axis
        skill_salary_chart.update_yaxes(tickprefix="$", tickformat=",")
    else:
        skill_salary_chart = empty_chart("Insufficient data for skill salary analysis")
    
    # 2. Salary vs Experience Chart
    if 'experience_years' in filtered_df.columns and len(filtered_df) > 1:
        salary_exp_chart = px.scatter(
            filtered_df,
            x='experience_years',
            y='salary_usd',
            color='job_title' if len(filtered_df['job_title'].unique()) <= 10 else None,
            size='salary_usd',
            hover_name='job_title',
            trendline='ols',
            labels={'experience_years': 'Years of Experience', 'salary_usd': 'Salary (USD)', 'job_title': 'Job Title'},
            title="Salary Growth with Experience"
        )
        salary_exp_chart.update_layout(
            xaxis_title='Years of Experience',
            yaxis_title='Salary (USD)',
            height=350,
            title_x=0.5,
            title_font_size=16,
            autosize=True,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        # Add currency formatting to y-axis
        salary_exp_chart.update_yaxes(tickprefix="$", tickformat=",")
    else:
        salary_exp_chart = empty_chart("Insufficient data for experience analysis")
    
    # 3. Skill vs Experience Heatmap
    heatmap_insight = "Analyzing skill values across experience levels..."
    
    if 'exp_bin' in filtered_df.columns:
        # Create experience bins if not already present
        exp_bins = filtered_df['exp_bin'].unique()
        
        # Initialize heatmap data
        heatmap_data = []
        
        # For each skill and experience bin, calculate mean salary
        for skill in skills[:5]:  # Limit to top 5 skills for readability
            skill_col = f'has_{skill.lower().replace(" ", "_")}'
            if skill_col in filtered_df.columns:
                for exp_bin in exp_bins:
                    # Filter data
                    filtered = filtered_df[(filtered_df[skill_col] == 1) & (filtered_df['exp_bin'] == exp_bin)]
                    
                    if len(filtered) > 0:
                        heatmap_data.append({
                            'Skill': skill,
                            'Experience': exp_bin,
                            'Mean Salary': filtered['salary_usd'].mean(),
                            'Count': len(filtered)
                        })
        
        # Convert to DataFrame
        heatmap_df = pd.DataFrame(heatmap_data)
        
        if len(heatmap_df) > 0:
            try:
                # Create pivot table for heatmap
                pivot_df = heatmap_df.pivot(index='Skill', columns='Experience', values='Mean Salary')
                
                # Create the heatmap
                heatmap_chart = px.imshow(
                    pivot_df,
                    color_continuous_scale='Viridis',
                    title="Skill Value by Experience Level",
                    labels=dict(x="Experience Level", y="Skill", color="Mean Salary")
                )
            except Exception as e:
                # Fallback to simple bar chart if pivot fails
                heatmap_chart = px.bar(
                    heatmap_df,
                    x='Experience',
                    y='Mean Salary',
                    color='Skill',
                    title="Skill Value by Experience Level",
                    barmode='group'
                )
            
            heatmap_chart.update_layout(
                xaxis_title='Experience Level',
                yaxis_title='Skill',
                height=350,
                title_x=0.5,
                title_font_size=16,
                autosize=True,
                margin=dict(l=40, r=40, t=40, b=40)
            )
            
            # Generate insight for heatmap
            heatmap_insight = ""
            if len(heatmap_df) > 0:
                top_skill_exp = heatmap_df.sort_values('Mean Salary', ascending=False).iloc[0]
                heatmap_insight = f"{top_skill_exp['Skill']} is most valuable at the {top_skill_exp['Experience']} experience level, commanding an average salary of ${int(top_skill_exp['Mean Salary']):,}."
            
        else:
            heatmap_chart = empty_chart("Insufficient data for heatmap analysis")
            heatmap_insight = "Not enough data to analyze skill value across experience levels."
    else:
        heatmap_chart = empty_chart("Experience bin data not available")
        heatmap_insight = "Experience level data is not available for analysis."
    
    # 4. Skill Combinations Chart
    # For demo purposes, we'll use the pre-calculated combinations or generate simple ones
    combinations_insight = "Analyzing skill combinations..."
    
    if len(skill_combos_df) > 0:
        combos_chart = px.scatter(
            skill_combos_df.head(10),
            x='count',
            y='mean_salary',
            size='count',
            color='mean_salary',
            hover_name='skills',
            text='skills',
            color_continuous_scale='Viridis',
            title="Top Paying Skill Combinations"
        )
        
        combos_chart.update_traces(
            textposition='top center',
            marker=dict(sizemode='area', sizeref=0.1)
        )
        
        combos_chart.update_layout(
            xaxis_title='Number of Professionals',
            yaxis_title='Mean Salary (USD)',
            height=350,
            title_x=0.5,
            title_font_size=16,
            autosize=True,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        
        # Add currency formatting to y-axis
        combos_chart.update_yaxes(tickprefix="$", tickformat=",")
        
        # Generate insight for combinations
        if len(skill_combos_df) > 0:
            top_combo = skill_combos_df.sort_values('mean_salary', ascending=False).iloc[0]
            combinations_insight = f"The combination of {top_combo['skills']} yields the highest average salary at ${int(top_combo['mean_salary']):,}, found in {int(top_combo['count'])} profiles."
        else:
            combinations_insight = "No significant skill combinations found in the dataset."
    else:
        combos_chart = empty_chart("Skill combination data not available")
        combinations_insight = "Skill combination data is not available for analysis."
    
    # Generate insights lists
    # Top skills list
    top_skills_items = []
    if len(skill_salary_chart_df) > 0:
        for i, row in skill_salary_chart_df.sort_values('mean_with_skill', ascending=False).head(5).iterrows():
            top_skills_items.append(html.Li(f"{row['skill']} (${row['mean_with_skill']:,.0f})"))
    else:
        top_skills_items = [html.Li("Data not available")]
    
    # Top combinations list
    top_combos_items = []
    if len(skill_combos_df) > 0:
        for i, row in skill_combos_df.sort_values('mean_salary', ascending=False).head(3).iterrows():
            top_combos_items.append(html.Li(f"{row['skills']} (${row['mean_salary']:,.0f})"))
    else:
        top_combos_items = [html.Li("Data not available")]
    
    # Recommendations
    # These would ideally be generated based on the analysis
    recommendations = [
        html.Li("Early Career: Focus on Python, SQL, and data visualization tools"),
        html.Li("Mid-Career: Develop expertise in machine learning, cloud platforms, and domain knowledge"),
        html.Li("Senior Level: Combine technical skills with leadership and project management")
    ]
    
    # Create correlation heatmap
    correlation_chart = empty_chart("Loading correlation analysis...")
    correlation_insight = "Analyzing skill correlations..."
    
    if len(filtered_df) > 5:
        # Get skill columns
        skill_cols = [col for col in filtered_df.columns if col.startswith('has_')]
        if len(skill_cols) > 1:
            # Calculate correlation matrix
            corr_matrix = filtered_df[skill_cols].corr()
            
            # Create heatmap
            correlation_chart = px.imshow(
                corr_matrix,
                x=[col.replace('has_', '').replace('_', ' ').title() for col in skill_cols],
                y=[col.replace('has_', '').replace('_', ' ').title() for col in skill_cols],
                color_continuous_scale='RdBu_r',
                zmin=-1, zmax=1,
                labels=dict(color="Correlation"),
                title="Skill Correlation Matrix"
            )
            
            correlation_chart.update_layout(
                height=450,
                xaxis_title="Skills",
                yaxis_title="Skills",
                title_x=0.5,
                title_font_size=16,
                autosize=True,
                margin=dict(l=40, r=40, t=40, b=40)
            )
            
            # Generate correlation insight
            # Find highest positive correlation (excluding self-correlations)
            np.fill_diagonal(corr_matrix.values, 0)  # Zero out diagonal
            if corr_matrix.size > 1:
                max_corr = corr_matrix.max().max()
                if max_corr > 0.3:  # Only if there's a meaningful correlation
                    max_idx = np.unravel_index(corr_matrix.values.argmax(), corr_matrix.shape)
                    skill1 = corr_matrix.index[max_idx[0]].replace('has_', '').replace('_', ' ').title()
                    skill2 = corr_matrix.columns[max_idx[1]].replace('has_', '').replace('_', ' ').title()
                    correlation_insight = f"{skill1} and {skill2} frequently appear together (correlation: {max_corr:.2f}), suggesting professionals often develop these complementary skills."
                else:
                    correlation_insight = "No strong correlations found between skills in this dataset."
            else:
                correlation_insight = "Need more skills to analyze correlations."
        else:
            correlation_chart = empty_chart("Need at least 2 skills for correlation analysis")
            correlation_insight = "Select at least two skills to see correlation patterns."
    else:
        correlation_chart = empty_chart("Need more data points for correlation analysis")
        correlation_insight = "Need more data points to analyze skill correlations."
    
    # Generate context for metrics
    salary_context = f"Based on {len(filtered_df)} profiles"
    skill_context = "Highest paying skill in dataset"
    
    # Generate experience insight using already calculated values
    if premium_per_year != 0 and 'experience_years' in filtered_df.columns:
        avg_salary_value = filtered_df['salary_usd'].mean()
        experience_insight = f"Each additional year of experience adds approximately ${int(premium_per_year):,} to annual salary, a {premium_per_year / avg_salary_value * 100:.1f}% increase per year."
    else:
        experience_insight = "Insufficient data to analyze experience impact on salary."
    
    # Generate dynamic insights section
    dynamic_insights = []
    
    # Insight 1: Top paying skill
    if len(skill_salary_chart_df) > 0:
        top_skill_row = skill_salary_chart_df.sort_values('mean_with_skill', ascending=False).iloc[0]
        dynamic_insights.append(
            html.Li(f"Professionals with {top_skill_row['skill']} earn an average of ${int(top_skill_row['mean_with_skill']):,}, making it the highest-paying skill in this dataset.")
        )
    
    # Insight 2: Skill combinations
    if len(skill_combos_df) > 0:
        top_combo = skill_combos_df.sort_values('mean_salary', ascending=False).iloc[0]
        dynamic_insights.append(
            html.Li(f"The combination of {top_combo['skills']} commands a premium salary of ${int(top_combo['mean_salary']):,}, {int((top_combo['mean_salary']/filtered_df['salary_usd'].mean() - 1) * 100)}% above average.")
        )
    
    # Insight 3: Experience impact
    if 'experience_years' in filtered_df.columns and len(filtered_df) > 1:
        dynamic_insights.append(
            html.Li(f"Each year of experience adds approximately ${int(premium_per_year):,} to annual salary, highlighting the value of career longevity.")
        )
    
    # If no insights could be generated
    if not dynamic_insights:
        dynamic_insights = [html.Li("Apply filters to generate data-driven insights")]
    
    return (
        avg_salary,
        top_skill,
        exp_premium,
        sample_size,
        skill_salary_chart,
        salary_exp_chart,
        heatmap_chart,
        combos_chart,
        correlation_chart,
        top_skills_items,
        top_combos_items,
        recommendations,
        salary_context,
        skill_context,
        experience_insight,
        heatmap_insight,
        combinations_insight,
        correlation_insight,
        dynamic_insights
    )

# Helper function for empty charts
def empty_chart(message):
    return {
        "data": [],
        "layout": {
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "annotations": [
                {
                    "text": message,
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 20}
                }
            ],
            "height": 350
        }
    }

# Add CSS for styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                font-family: 'Roboto', sans-serif;
                margin: 0;
                background-color: #f5f7fa;
                color: #333;
            }
            
            .dashboard-container {
                max-width: 1400px;
                margin: 0 auto;
                padding: 20px;
            }
            
            .header {
                background-color: #2c3e50;
                color: white;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                text-align: center;
            }
            
            .header-title {
                margin: 0;
                font-size: 2.2em;
            }
            
            .header-description {
                margin-top: 10px;
                font-weight: 300;
                font-size: 1.2em;
            }
            
            .filters-container {
                display: flex;
                flex-wrap: wrap;
                gap: 15px;
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                margin-bottom: 20px;
            }
            
            .filter-item {
                flex: 1;
                min-width: 200px;
            }
            
            .filter-dropdown {
                width: 100%;
            }
            
            .filter-button {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 4px;
                cursor: pointer;
                margin-top: 24px;
                font-weight: bold;
                transition: background-color 0.3s;
            }
            
            .filter-button:hover {
                background-color: #2980b9;
            }
            
            .metrics-container {
                display: flex;
                gap: 20px;
                margin-bottom: 20px;
                flex-wrap: wrap;
            }
            
            .metric-item {
                flex: 1;
                min-width: 200px;
            }
            
            .metric-card {
                background-color: #f7f9fb;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                display: flex;
                align-items: center;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            
            .metric-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 5px 15px rgba(0,0,0,0.15);
            }
            
            .metric-icon {
                font-size: 2.2em;
                color: #667eea;
                margin-right: 20px;
                width: 70px;
                height: 70px;
                display: flex;
                align-items: center;
                justify-content: center;
                background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
                border-radius: 50%;
                border: 2px solid rgba(102, 126, 234, 0.2);
                transition: all 0.3s ease;
            }
            
            .metric-value {
                font-size: 1.5em;
                font-weight: bold;
                color: #2c3e50;
                margin: 5px 0;
            }
            
            .metric-context {
                margin: 0;
                font-size: 0.85em;
                color: #95a5a6;
            }
            
            .main-visualization-container {
                margin-bottom: 20px;
            }
            
            .charts-row {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin-bottom: 20px;
            }
            
            .chart-container {
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                overflow: hidden;
                min-height: 400px;
            }
            
            .chart-container .js-plotly-plot {
                width: 100% !important;
                height: 100% !important;
            }
            
            .chart-container:hover {
                transform: translateY(-2px);
                box-shadow: 0 12px 35px rgba(0,0,0,0.12);
            }
            
            .full-width {
                grid-column: 1 / -1;
            }
            
            .chart-container h3 {
                margin-top: 0;
                margin-bottom: 20px;
                color: #2c3e50;
                font-size: 1.3em;
                font-weight: 600;
                border-bottom: 3px solid #667eea;
                padding-bottom: 12px;
                position: relative;
            }
            
            .chart-container h3::after {
                content: '';
                position: absolute;
                bottom: -3px;
                left: 0;
                width: 50px;
                height: 3px;
                background: linear-gradient(90deg, #667eea, #764ba2);
                border-radius: 2px;
            }
            
            .chart-insight {
                font-size: 0.9em;
                color: #5a6c7d;
                font-style: italic;
                margin-top: 15px;
                text-align: left;
                padding: 12px 15px;
                background: linear-gradient(135deg, #f8f9ff 0%, #e3f2fd 100%);
                border-left: 4px solid #667eea;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(102, 126, 234, 0.1);
                line-height: 1.4;
            }
            
            .insights-header {
                color: #2c3e50;
                margin-bottom: 15px;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
            }
            
            .insights-list {
                padding-left: 20px;
            }
            
            .insights-list li {
                margin-bottom: 10px;
                line-height: 1.5;
                color: #34495e;
            }
            
            .insights-section {
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                margin-bottom: 20px;
            }
            
            @media (max-width: 768px) {
                .dashboard-container {
                    margin: 10px;
                    padding: 15px;
                }
                
                .filter-item, .metric-item {
                    min-width: 100%;
                }
                
                .charts-row {
                    grid-template-columns: 1fr;
                }
                
                .header-title {
                    font-size: 2.2em;
                }
                
                .chart-container {
                    padding: 15px;
                }
                
                .metric-card {
                    padding: 20px;
                }
            }
            
            .insights-section h2 {
                color: #2c3e50;
                border-bottom: 1px solid #ecf0f1;
                padding-bottom: 10px;
            }
            
            .insights-container {
                display: flex;
                gap: 20px;
                flex-wrap: wrap;
            }
            
            .insight-card {
                flex: 1;
                min-width: 300px;
                background-color: #f8f9fa;
                padding: 15px;
                border-radius: 6px;
                border-left: 4px solid #3498db;
            }
            
            .insight-card h3 {
                margin-top: 0;
                color: #2c3e50;
                font-size: 1.1em;
            }
            
            .insight-card ol, .insight-card ul {
                padding-left: 20px;
                margin-bottom: 0;
            }
            
            .insight-card li {
                margin-bottom: 5px;
            }
            
            .footer {
                text-align: center;
                padding: 20px;
                color: #7f8c8d;
                font-size: 0.9em;
            }
            
            .footer a {
                color: #3498db;
                text-decoration: none;
            }
            
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Run the app
if __name__ == '__main__':
    app.run(debug=True, port=8050)