import pandas as pd
import glob
import os

# Define the pattern to match all your uploaded CSV files
# Assuming they are all in the same directory as this script
file_pattern = "results/all/score_*_*_*.xlsx"  # Adjust the pattern if your files are in a different location or have a different naming convention
file_paths = glob.glob(file_pattern)

all_data = []

for file in file_paths:
    try:
        df = pd.read_excel(file)
        all_data.append(df)
    except Exception as e:
        print(f"Error reading {file}: {e}")

if all_data:
    # Combine all files into a single DataFrame
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # 1. Skip rows that do not have a pred_answer value (drops the final summary rows)
    valid_df = combined_df.dropna(subset=['pred_answer']).copy()
    
    # 2. Ensure the 'is_correct' column is treated as numeric (0 or 1)
    valid_df['is_correct'] = pd.to_numeric(valid_df['is_correct'], errors='coerce')
    
    # 3. Calculate accuracy per model_version
    # Accuracy is the mean of 'is_correct' multiplied by 100 for percentage
    accuracy_results = valid_df.groupby('model_version')['is_correct'].mean() * 100
    
    # 4. Count the number of valid samples per model to ensure consistency
    sample_counts = valid_df.groupby('model_version')['is_correct'].count()
    
    # Format and print the results
    results_df = pd.DataFrame({
        'Accuracy (%)': accuracy_results.round(2),
        'Total Valid Samples': sample_counts
    })
    
    print("=== Model Accuracy Results ===")
    print(results_df.to_string())
    
else:
    print("No Excel files found matching the pattern. Please ensure the script is in the same directory as the data.")