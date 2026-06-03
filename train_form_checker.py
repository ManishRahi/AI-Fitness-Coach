import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def main():
    file_path = 'wlu_angle_data.csv'
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)

    angle_columns = [
        'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle',
        'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle', 'Knee_Ground_Angle', 'Ankle_Ground_Angle'
    ]
    
    # Drop rows with missing values in the required columns
    df = df.dropna(subset=angle_columns + ['Label', 'Form_Label'])
    
    # Feature set (X) and Target variable (y)
    X = df[['Label'] + angle_columns]
    y = df['Form_Label']
    
    print("Setting up the pipeline with OneHotEncoder for 'Label'...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['Label'])
        ],
        remainder='passthrough' # Keep angle columns as they are
    )
    
    # Pipeline bundles preprocessing and modeling
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RandomForestClassifier...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy Score: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    model_filename = 'form_checker.pkl'
    joblib.dump(pipeline, model_filename)
    print(f"Model successfully saved as {model_filename}")

if __name__ == "__main__":
    main()
