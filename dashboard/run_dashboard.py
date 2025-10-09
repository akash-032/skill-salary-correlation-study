import os
import sys
import pathlib

# Add the project root to the path so we can import from src
BASE_PATH = pathlib.Path(__file__).parent.parent.resolve()
sys.path.append(str(BASE_PATH))

# Check if data preparation has been run
PROCESSED_DATA_PATH = BASE_PATH / "data" / "processed"
if not os.path.exists(PROCESSED_DATA_PATH) or not any(PROCESSED_DATA_PATH.iterdir()):
    print("No processed data found. Running data preparation script...")
    try:
        from src.data_preparation import main as prepare_data
        prepare_data()
    except Exception as e:
        print(f"Error preparing data: {e}")
        print("Continuing with sample data...")

# Run the dashboard
print("Starting the dashboard...")
print("Access the dashboard at http://127.0.0.1:8050/")

# Import and run the app
from dashboard.app import app

if __name__ == "__main__":
    app.run(debug=True, port=8050)