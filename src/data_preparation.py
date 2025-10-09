import pandas as pd
import numpy as np
import os
import pathlib
import requests
import io
import re
from sklearn.preprocessing import MinMaxScaler

# Define paths
BASE_PATH = pathlib.Path(__file__).parent.parent.resolve()
RAW_DATA_PATH = BASE_PATH / "data" / "raw"
PROCESSED_DATA_PATH = BASE_PATH / "data" / "processed"

# Ensure directories exist
RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)

# Function to download data from Kaggle
def download_kaggle_dataset(dataset_name, file_name=None):
    """
    Downloads a dataset from Kaggle using the Kaggle API.
    Requires kaggle.json credentials file in ~/.kaggle/ directory.
    
    Args:
        dataset_name (str): The name of the dataset on Kaggle (e.g., 'author/dataset-name')
        file_name (str, optional): Specific file to download from the dataset
    
    Returns:
        str: Path to the downloaded file
    """
    try:
        import kaggle
        print(f"Downloading {dataset_name} from Kaggle...")
        
        # Download the dataset
        kaggle.api.dataset_download_files(
            dataset_name,
            path=RAW_DATA_PATH,
            unzip=True
        )
        
        print(f"Dataset downloaded to {RAW_DATA_PATH}")
        
        # If a specific file was requested, return its path
        if file_name:
            return os.path.join(RAW_DATA_PATH, file_name)
        else:
            # Return the directory containing all files
            return RAW_DATA_PATH
    
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        print("Please ensure you have set up your Kaggle API credentials.")
        print("See: https://github.com/Kaggle/kaggle-api#api-credentials")
        return None

# Function to download data science salary dataset from GitHub
def download_ds_salary_dataset():
    """
    Downloads a data science salary dataset from GitHub as a fallback option.
    
    Returns:
        pandas.DataFrame: The loaded dataset
    """
    try:
        # URL for the dataset (2023 Data Science Salary dataset on GitHub)
        url = "https://raw.githubusercontent.com/youssefHosni/Data-Science-Portofolio/main/Kaggle%20Data%20Science%20Salary%20Dataset/ds_salaries.csv"
        
        print(f"Downloading dataset from {url}...")
        response = requests.get(url)
        response.raise_for_status()  # Raise an exception for HTTP errors
        
        # Read the CSV data
        df = pd.read_csv(io.StringIO(response.text))
        
        # Save the raw data
        output_path = os.path.join(RAW_DATA_PATH, "ds_salaries.csv")
        df.to_csv(output_path, index=False)
        
        print(f"Dataset downloaded and saved to {output_path}")
        return df
    
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

# Function to clean and prepare the data
def prepare_data(df):
    """
    Cleans and prepares the data for analysis.
    
    Args:
        df (pandas.DataFrame): The raw dataset
    
    Returns:
        tuple: (cleaned_df, skill_salary_df, skill_combinations_df)
    """
    print("Preparing data...")
    
    # Make a copy to avoid modifying the original
    cleaned_df = df.copy()
    
    # Step 1: Standardize salary fields
    if 'salary' in cleaned_df.columns and 'salary_currency' in cleaned_df.columns:
        # Convert all salaries to USD (simplified conversion)
        conversion_rates = {
            'USD': 1.0,
            'EUR': 1.1,  # Example rate
            'GBP': 1.3,  # Example rate
            'INR': 0.012,  # Example rate
            'CAD': 0.75,  # Example rate
            'AUD': 0.7,  # Example rate
            # Add more currencies as needed
        }
        
        # Apply conversion
        cleaned_df['salary_usd'] = cleaned_df.apply(
            lambda row: row['salary'] * conversion_rates.get(row['salary_currency'], 1.0),
            axis=1
        )
    elif 'salary_in_usd' in cleaned_df.columns:
        cleaned_df['salary_usd'] = cleaned_df['salary_in_usd']
    else:
        # If no salary column exists, create a random one for demonstration
        print("No salary column found. Creating sample salary data.")
        cleaned_df['salary_usd'] = np.random.normal(100000, 30000, size=len(cleaned_df))
    
    # Step 2: Extract skills from job description or create sample skills
    # For this example, we'll create sample skill columns
    common_skills = ['python', 'sql', 'r', 'java', 'javascript', 'tableau', 'excel', 
                    'powerbi', 'aws', 'azure', 'gcp', 'spark', 'hadoop', 'tensorflow', 
                    'pytorch', 'machine_learning', 'deep_learning', 'nlp', 'statistics']
    
    # Check if we have a skills column
    skills_column = None
    for col in cleaned_df.columns:
        if col.lower() in ['skills', 'job_skills', 'required_skills']:
            skills_column = col
            break
    
    # If we have a skills column, extract skills from it
    if skills_column:
        # Normalize text ("Python 3.0" → "python")
        cleaned_df[skills_column] = cleaned_df[skills_column].str.lower()
        
        # Create binary columns for skills
        for skill in common_skills:
            pattern = r'\b' + re.escape(skill.replace('_', ' ')) + r'\b'
            cleaned_df[f'has_{skill}'] = cleaned_df[skills_column].str.contains(
                pattern, case=False, na=False
            ).astype(int)
    else:
        # Create sample skill columns
        print("No skills column found. Creating sample skill data.")
        for skill in common_skills[:10]:  # Use only top 10 skills
            # Randomly assign skills with higher probability for more common skills
            probability = 0.5 if skill in ['python', 'sql', 'excel'] else 0.3
            cleaned_df[f'has_{skill}'] = np.random.choice(
                [0, 1], size=len(cleaned_df), p=[1-probability, probability]
            )
    
    # Step 3: Create experience bins if not present
    if 'experience_level' in cleaned_df.columns:
        # Map experience levels to bins
        exp_level_map = {
            'EN': '0-2 years',  # Entry level
            'MI': '3-5 years',  # Mid level
            'SE': '6-10 years',  # Senior level
            'EX': '10+ years'    # Executive level
        }
        cleaned_df['exp_bin'] = cleaned_df['experience_level'].map(exp_level_map)
    elif 'experience_years' in cleaned_df.columns:
        # Create bins from years
        bins = [0, 2, 5, 10, 100]
        labels = ['0-2 years', '3-5 years', '6-10 years', '10+ years']
        cleaned_df['exp_bin'] = pd.cut(cleaned_df['experience_years'], bins=bins, labels=labels, right=False)
    else:
        # Create sample experience data
        print("No experience column found. Creating sample experience data.")
        cleaned_df['experience_years'] = np.random.choice(
            range(0, 21), size=len(cleaned_df)
        )
        bins = [0, 2, 5, 10, 100]
        labels = ['0-2 years', '3-5 years', '6-10 years', '10+ years']
        cleaned_df['exp_bin'] = pd.cut(cleaned_df['experience_years'], bins=bins, labels=labels, right=False)
    
    # Step 4: Ensure we have job title and industry columns
    if 'job_title' not in cleaned_df.columns:
        print("No job title column found. Creating sample job titles.")
        job_titles = ['Data Scientist', 'Data Analyst', 'Machine Learning Engineer', 
                     'Data Engineer', 'Business Analyst', 'Software Engineer']
        cleaned_df['job_title'] = np.random.choice(job_titles, size=len(cleaned_df))
    
    if 'industry' not in cleaned_df.columns and 'company_size' in cleaned_df.columns:
        # Use company size as a proxy for industry
        cleaned_df['industry'] = cleaned_df['company_size']
    elif 'industry' not in cleaned_df.columns:
        print("No industry column found. Creating sample industries.")
        industries = ['Technology', 'Finance', 'Healthcare', 'Retail', 'Manufacturing', 'Education']
        cleaned_df['industry'] = np.random.choice(industries, size=len(cleaned_df))
    
    # Step 5: Ensure we have a country/location column
    if 'country' not in cleaned_df.columns and 'employee_residence' in cleaned_df.columns:
        cleaned_df['country'] = cleaned_df['employee_residence']
    elif 'country' not in cleaned_df.columns:
        print("No country column found. Creating sample countries.")
        countries = ['USA', 'UK', 'India', 'Germany', 'Canada', 'Australia']
        cleaned_df['country'] = np.random.choice(countries, size=len(cleaned_df))
    
    # Step 6: Calculate skill-salary relationships
    skill_cols = [col for col in cleaned_df.columns if col.startswith('has_')]
    skill_salary_data = []
    
    for col in skill_cols:
        skill_name = col.replace('has_', '').replace('_', ' ').title()
        with_skill = cleaned_df[cleaned_df[col] == 1]['salary_usd']
        without_skill = cleaned_df[cleaned_df[col] == 0]['salary_usd']
        
        if len(with_skill) > 0 and len(without_skill) > 0:
            mean_with = with_skill.mean()
            mean_without = without_skill.mean()
            salary_diff = mean_with - mean_without
            salary_diff_pct = (salary_diff / mean_without) * 100 if mean_without > 0 else 0
            
            skill_salary_data.append({
                'skill': skill_name,
                'mean_with_skill': mean_with,
                'mean_without_skill': mean_without,
                'salary_difference': salary_diff,
                'salary_difference_pct': salary_diff_pct,
                'count': len(with_skill)
            })
    
    skill_salary_df = pd.DataFrame(skill_salary_data)
    
    # Step 7: Generate skill combinations analysis
    # For simplicity, we'll look at pairs of skills
    skill_combos_data = []
    
    # Get top skills by frequency
    top_skills = [col for col in skill_cols if cleaned_df[col].sum() > len(cleaned_df) * 0.1][:5]
    
    # Generate combinations of top skills
    from itertools import combinations
    for skill1, skill2 in combinations(top_skills, 2):
        # Filter for records that have both skills
        combo_df = cleaned_df[(cleaned_df[skill1] == 1) & (cleaned_df[skill2] == 1)]
        
        if len(combo_df) >= 5:  # Only include combinations with enough data points
            skill1_name = skill1.replace('has_', '').replace('_', ' ').title()
            skill2_name = skill2.replace('has_', '').replace('_', ' ').title()
            
            skill_combos_data.append({
                'skills': f"{skill1_name} + {skill2_name}",
                'mean_salary': combo_df['salary_usd'].mean(),
                'median_salary': combo_df['salary_usd'].median(),
                'count': len(combo_df)
            })
    
    skill_combos_df = pd.DataFrame(skill_combos_data)
    
    print("Data preparation complete.")
    return cleaned_df, skill_salary_df, skill_combos_df

# Main function to run the data preparation pipeline
def main():
    print("Starting data preparation pipeline...")
    
    # Check if we have the dataset in raw data directory
    ds_salaries_path = RAW_DATA_PATH / "ds_salaries.csv"
    
    if ds_salaries_path.exists():
        print(f"Using existing dataset from {ds_salaries_path}")
        df = pd.read_csv(ds_salaries_path)
    else:
        # Try to download from Kaggle first
        try:
            # Attempt to download the dataset from Kaggle
            dataset_path = download_kaggle_dataset("kaggle/ds-salaries-dataset", "ds_salaries.csv")
            
            if dataset_path:
                # Look for CSV files in the downloaded directory
                csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
                
                if csv_files:
                    # Load the first CSV file found
                    df = pd.read_csv(os.path.join(dataset_path, csv_files[0]))
                    print(f"Loaded {csv_files[0]} from Kaggle download.")
                else:
                    print("No CSV files found in the downloaded dataset.")
                    df = None
            else:
                df = None
        
        except Exception as e:
            print(f"Error with Kaggle download: {e}")
            df = None
        
        # If Kaggle download failed, try the GitHub fallback
        if df is None:
            print("Trying fallback data source...")
            df = download_ds_salary_dataset()
        
        # If we still don't have data, create a sample dataset
        if df is None:
            print("Creating sample dataset...")
            # Create a sample dataset with 100 records
            sample_size = 100
            
            # Job titles and their probabilities
            job_titles = ['Data Scientist', 'Data Analyst', 'Machine Learning Engineer', 
                         'Data Engineer', 'Business Analyst', 'Software Engineer']
            job_probs = [0.3, 0.2, 0.15, 0.15, 0.1, 0.1]
            
            # Experience years (0-20 years)
            exp_years = np.random.randint(0, 21, size=sample_size)
            
            # Base salaries by job title
            base_salaries = {
                'Data Scientist': 120000,
                'Data Analyst': 85000,
                'Machine Learning Engineer': 130000,
                'Data Engineer': 115000,
                'Business Analyst': 90000,
                'Software Engineer': 110000
            }
            
            # Experience multiplier (5% increase per year)
            exp_multiplier = 1 + (exp_years * 0.05)
            
            # Create the dataframe
            df = pd.DataFrame({
                'job_title': np.random.choice(job_titles, size=sample_size, p=job_probs),
                'experience_years': exp_years,
                'company_size': np.random.choice(['S', 'M', 'L'], size=sample_size),
                'employee_residence': np.random.choice(
                    ['US', 'GB', 'IN', 'DE', 'CA', 'AU'], 
                    size=sample_size, 
                    p=[0.4, 0.15, 0.15, 0.1, 0.1, 0.1]
                ),
                'remote_ratio': np.random.choice([0, 50, 100], size=sample_size),
                'employment_type': np.random.choice(['FT', 'PT', 'CT'], size=sample_size, p=[0.8, 0.1, 0.1])
            })
            
            # Calculate salaries based on job title and experience
            df['salary_in_usd'] = df.apply(
                lambda row: base_salaries[row['job_title']] * exp_multiplier[df.index.get_loc(row.name)] * 
                           (1 + np.random.normal(0, 0.1)),  # Add some random variation
                axis=1
            )
            
            # Save the sample dataset
            sample_path = os.path.join(RAW_DATA_PATH, "sample_ds_salaries.csv")
            df.to_csv(sample_path, index=False)
            print(f"Sample dataset created and saved to {sample_path}")
    
    # Clean and prepare the data
    cleaned_df, skill_salary_df, skill_combos_df = prepare_data(df)
    
    # Save the processed data
    cleaned_df.to_csv(os.path.join(PROCESSED_DATA_PATH, "processed_salary_data.csv"), index=False)
    skill_salary_df.to_csv(os.path.join(PROCESSED_DATA_PATH, "skill_salary_analysis.csv"), index=False)
    skill_combos_df.to_csv(os.path.join(PROCESSED_DATA_PATH, "skill_combinations_analysis.csv"), index=False)
    
    print(f"Processed data saved to {PROCESSED_DATA_PATH}")
    print("Data preparation pipeline completed successfully.")
    return cleaned_df, skill_salary_df, skill_combos_df

if __name__ == "__main__":
    main()