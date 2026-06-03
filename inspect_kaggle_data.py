import pandas as pd

def inspect_data():
    file_path = 'Exercise Detection dataset.csv'
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"File '{file_path}' not found.")
        return

    print(f"Total number of rows: {len(df)}")
    
    print("\nColumn names:")
    cols = list(df.columns)
    print(cols)

    # Try to find the label column
    label_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in ['label', 'target', 'class', 'exercise'])]
    
    if label_cols:
        target_col = label_cols[0]
        # In case 'class' isn't actually the target (e.g. if it's 'exercise_class'), we can still just use the first match
    else:
        # Fallback to the last column
        target_col = df.columns[-1]
        
    print(f"\nInspecting unique values in guessed target column: '{target_col}'")
    
    unique_values = df[target_col].unique()
    print(f"Unique values in '{target_col}':")
    for val in unique_values:
        print(f"  - {val}")

if __name__ == "__main__":
    inspect_data()
