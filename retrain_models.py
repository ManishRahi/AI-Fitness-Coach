import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib
import warnings

warnings.filterwarnings('ignore')

def clean_labels(df):
    if 'Label' in df.columns:
        df['Label'] = df['Label'].astype(str).str.lower().str.strip()
        # Replace dashes with spaces and standardise plurals for common exercises
        df['Label'] = df['Label'].str.replace('-', ' ')
        df['Label'] = df['Label'].str.replace('ups', 'up')
        df['Label'] = df['Label'].str.replace('jacks', 'jack')
        df['Label'] = df['Label'].str.replace('squats', 'squat')
        df['Label'] = df['Label'].str.replace('curls', 'curl')
        df['Label'] = df['Label'].str.replace('presses', 'press')
    return df

print("Loading datasets...")
df1 = pd.read_csv("Exercise Detection dataset.csv")
df2 = pd.read_csv("wlu_angle_data.csv")
df3 = pd.read_csv("extended_angle_data.csv")
df4 = pd.read_csv("additional_angle_data.csv")

print("Cleaning datasets...")
df1 = clean_labels(df1)
df2 = clean_labels(df2)
df3 = clean_labels(df3)
df4 = clean_labels(df4)

print("Combining datasets...")
feature_cols = [
    'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle',
    'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle', 
    'Knee_Ground_Angle', 'Ankle_Ground_Angle'
]

dfs = [df1, df2, df3, df4]
for df in dfs:
    if 'Form_Label' not in df.columns:
        df['Form_Label'] = pd.NA

master_df = pd.concat(dfs, ignore_index=True)
master_df = master_df.dropna(subset=feature_cols + ['Label'])

print("Unique exercises recognized:")
print(master_df['Label'].unique())

print("Training Master Classifier...")
X_clf = master_df[feature_cols]
y_clf = master_df['Label']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train_clf, y_train_clf)
y_pred_clf = clf.predict(X_test_clf)
clf_accuracy = accuracy_score(y_test_clf, y_pred_clf)
print(f"Classifier Accuracy: {clf_accuracy:.4f}")

joblib.dump(clf, "exercise_classifier.pkl")
print("Saved exercise_classifier.pkl")

print("Training Master Form Checker...")
form_df = master_df.dropna(subset=['Form_Label'])

X_form = form_df[feature_cols + ['Label']]
y_form = form_df['Form_Label']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', feature_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Label'])
    ])

form_checker_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

X_train_form, X_test_form, y_train_form, y_test_form = train_test_split(X_form, y_form, test_size=0.2, random_state=42)
form_checker_pipeline.fit(X_train_form, y_train_form)
y_pred_form = form_checker_pipeline.predict(X_test_form)
form_accuracy = accuracy_score(y_test_form, y_pred_form)
print(f"Form Checker Accuracy: {form_accuracy:.4f}")

joblib.dump(form_checker_pipeline, "form_checker.pkl")
print("Saved form_checker.pkl")

print("Retraining process completed successfully.")
