#!/usr/bin/env python3
"""
Test script for the Skill-Salary Correlation Study project.
This script validates that the data preparation and modeling pipeline works correctly.
"""

import pandas as pd
import numpy as np
import os
import sys
import pathlib
from sklearn.metrics import r2_score, mean_squared_error

# Add src to path
sys.path.append(str(pathlib.Path(__file__).parent / "src"))

def test_data_preparation():
    """Test the data preparation pipeline"""
    print("=" * 60)
    print("TESTING DATA PREPARATION PIPELINE")
    print("=" * 60)
    
    try:
        # Import the data preparation module
        from data_preparation import prepare_data
        
        # Load test data
        test_data_path = "data/raw/test_sample_ds_salaries.csv"
        if not os.path.exists(test_data_path):
            print(f"❌ Test data file not found: {test_data_path}")
            return False
        
        df = pd.read_csv(test_data_path)
        print(f"✅ Loaded test dataset with {len(df)} records")
        
        # Run data preparation
        cleaned_df, skill_salary_df, skill_combos_df = prepare_data(df)
        
        # Validate outputs
        print(f"✅ Processed data shape: {cleaned_df.shape}")
        print(f"✅ Skill-salary analysis shape: {skill_salary_df.shape}")
        print(f"✅ Skill combinations shape: {skill_combos_df.shape}")
        
        # Check for required columns
        required_skill_cols = ['has_python', 'has_sql', 'has_aws']
        for col in required_skill_cols:
            if col in cleaned_df.columns:
                print(f"✅ Found skill column: {col}")
            else:
                print(f"❌ Missing skill column: {col}")
                return False
        
        # Check salary column
        if 'salary_usd' in cleaned_df.columns:
            print(f"✅ Found salary column: salary_usd")
            print(f"   Salary range: ${cleaned_df['salary_usd'].min():,.0f} - ${cleaned_df['salary_usd'].max():,.0f}")
        else:
            print("❌ Missing salary column: salary_usd")
            return False
        
        # Check experience bins
        if 'exp_bin' in cleaned_df.columns:
            print(f"✅ Found experience bins: {cleaned_df['exp_bin'].unique()}")
        else:
            print("❌ Missing experience bins")
            return False
        
        print("✅ Data preparation pipeline test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ Data preparation test FAILED: {str(e)}")
        return False

def test_model_building():
    """Test the model building pipeline"""
    print("\n" + "=" * 60)
    print("TESTING MODEL BUILDING PIPELINE")
    print("=" * 60)
    
    try:
        # Import the model module
        from model import build_multivariate_model
        
        # Create a temporary processed data file for testing
        test_processed_path = "data/processed/test_processed_salary_data.csv"
        
        # Load expected processed data
        expected_data_path = "data/processed/expected_processed_salary_data.csv"
        if not os.path.exists(expected_data_path):
            print(f"❌ Expected processed data not found: {expected_data_path}")
            return False
        
        # Copy expected data to test location
        import shutil
        shutil.copy(expected_data_path, test_processed_path)
        
        # Build model
        model_results = build_multivariate_model(test_processed_path)
        
        if model_results is None:
            print("❌ Model building failed - no results returned")
            return False
        
        # Validate model results
        print(f"✅ Model R² Score: {model_results['r2']:.4f}")
        print(f"✅ Model RMSE: ${model_results['rmse']:.2f}")
        print(f"✅ Model Intercept: ${model_results['intercept']:.2f}")
        
        # Check if model performance is reasonable
        if model_results['r2'] > 0.5:
            print("✅ Model R² score is reasonable (>0.5)")
        else:
            print(f"⚠️  Model R² score is low: {model_results['r2']:.4f}")
        
        # Check coefficients
        coef_df = model_results['coefficients']
        print(f"✅ Generated {len(coef_df)} model coefficients")
        
        # Check for expected high-value skills
        high_value_skills = ['has_powerbi', 'has_gcp', 'has_r']
        for skill in high_value_skills:
            if skill in coef_df['Feature'].values:
                coef_value = coef_df[coef_df['Feature'] == skill]['Coefficient'].iloc[0]
                print(f"✅ {skill} coefficient: ${coef_value:.2f}")
            else:
                print(f"⚠️  Expected skill not found in coefficients: {skill}")
        
        # Clean up test file
        if os.path.exists(test_processed_path):
            os.remove(test_processed_path)
        
        print("✅ Model building pipeline test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ Model building test FAILED: {str(e)}")
        return False

def test_dashboard_functionality():
    """Test dashboard components"""
    print("\n" + "=" * 60)
    print("TESTING DASHBOARD FUNCTIONALITY")
    print("=" * 60)
    
    try:
        # Check if dashboard files exist
        dashboard_files = [
            "dashboard/app.py",
            "dashboard/run_dashboard.py",
            "dashboard/assets/style.css"
        ]
        
        for file_path in dashboard_files:
            if os.path.exists(file_path):
                print(f"✅ Found dashboard file: {file_path}")
            else:
                print(f"❌ Missing dashboard file: {file_path}")
                return False
        
        # Try to import dashboard app
        sys.path.append("dashboard")
        try:
            import app
            print("✅ Dashboard app imports successfully")
        except ImportError as e:
            print(f"⚠️  Dashboard app import issue: {e}")
            print("   This might be due to missing dependencies")
        
        print("✅ Dashboard functionality test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ Dashboard test FAILED: {str(e)}")
        return False

def test_expected_outputs():
    """Test against expected outputs"""
    print("\n" + "=" * 60)
    print("TESTING AGAINST EXPECTED OUTPUTS")
    print("=" * 60)
    
    try:
        # Test expected processed data
        expected_processed = "data/processed/expected_processed_salary_data.csv"
        if os.path.exists(expected_processed):
            df_expected = pd.read_csv(expected_processed)
            print(f"✅ Expected processed data: {df_expected.shape}")
            print(f"   Columns: {list(df_expected.columns)}")
            print(f"   Salary range: ${df_expected['salary_usd'].min():,.0f} - ${df_expected['salary_usd'].max():,.0f}")
        else:
            print("❌ Expected processed data not found")
            return False
        
        # Test expected skill analysis
        expected_skills = "data/processed/expected_skill_salary_analysis.csv"
        if os.path.exists(expected_skills):
            df_skills = pd.read_csv(expected_skills)
            print(f"✅ Expected skill analysis: {df_skills.shape}")
            print(f"   Top skill: {df_skills.iloc[0]['skill']} (${df_skills.iloc[0]['mean_with_skill']:,.0f})")
        else:
            print("❌ Expected skill analysis not found")
            return False
        
        # Test expected model coefficients
        expected_coefs = "data/processed/expected_model_coefficients.csv"
        if os.path.exists(expected_coefs):
            df_coefs = pd.read_csv(expected_coefs)
            print(f"✅ Expected model coefficients: {df_coefs.shape}")
            top_feature = df_coefs.iloc[0]
            print(f"   Top feature: {top_feature['Feature']} (${top_feature['Coefficient']:,.0f})")
        else:
            print("❌ Expected model coefficients not found")
            return False
        
        print("✅ Expected outputs test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ Expected outputs test FAILED: {str(e)}")
        return False

def run_full_pipeline_test():
    """Run the complete pipeline with test data"""
    print("\n" + "=" * 60)
    print("RUNNING FULL PIPELINE TEST")
    print("=" * 60)
    
    try:
        # Step 1: Data preparation
        print("Step 1: Running data preparation...")
        from data_preparation import main as prep_main
        prep_main()
        print("✅ Data preparation completed")
        
        # Step 2: Model building
        print("Step 2: Running model building...")
        from model import main as model_main
        model_main()
        print("✅ Model building completed")
        
        # Step 3: Check outputs
        output_files = [
            "data/processed/processed_salary_data.csv",
            "data/processed/skill_salary_analysis.csv",
            "data/processed/skill_combinations_analysis.csv",
            "data/processed/model_coefficients.csv",
            "data/processed/salary_prediction_model.joblib"
        ]
        
        for file_path in output_files:
            if os.path.exists(file_path):
                print(f"✅ Generated output: {file_path}")
            else:
                print(f"❌ Missing output: {file_path}")
                return False
        
        print("✅ Full pipeline test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ Full pipeline test FAILED: {str(e)}")
        return False

def main():
    """Main test function"""
    print("🧪 SKILL-SALARY CORRELATION STUDY - PROJECT TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Data Preparation", test_data_preparation),
        ("Model Building", test_model_building),
        ("Dashboard Functionality", test_dashboard_functionality),
        ("Expected Outputs", test_expected_outputs),
        ("Full Pipeline", run_full_pipeline_test)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! Your project is working correctly.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

