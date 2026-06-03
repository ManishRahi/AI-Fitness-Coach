import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_model():
    file_path = 'Exercise Detection dataset.csv'
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    feature_columns = [
        'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle',
        'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle', 'Knee_Ground_Angle', 'Ankle_Ground_Angle'
    ]
    
    # Drop any potential NaN values to ensure smooth training
    df = df.dropna(subset=feature_columns + ['Label'])
    
    X = df[feature_columns]
    y = df['Label']
    
    print("Splitting data into training and testing sets...")
    # 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = clf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy Score: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    model_filename = 'exercise_classifier.pkl'
    joblib.dump(clf, model_filename)
    print(f"Model successfully saved as {model_filename}")

if __name__ == "__main__":
    train_model()
