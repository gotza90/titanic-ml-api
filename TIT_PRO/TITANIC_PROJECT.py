import os
import pandas as pd
import joblib

# ===============================
# Paths
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "..", "data", "titanic_relationships.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "titanic_pipeline.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

# ===============================
# Load data
# ===============================
df = pd.read_csv(CSV_PATH, sep=";")
print("Initial shape:", df.shape)

# ===============================
# Drop useless columns
# ===============================
df = df.drop(["Name", "Ticket", "Cabin", "PassengerId"], axis=1)

# ===============================
# Handle missing target
# ===============================
df = df.dropna(subset=["Survived"])

# ===============================
# Handle missing values
# ===============================
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# ===============================
# Drop relationship columns
# ===============================
df = df.drop(
    ["Spouse", "Siblings", "Parents", "Children"],
    axis=1
)

print("Missing values after cleaning:")
print(df.isnull().sum())

# ===============================
# Features & Target
# ===============================
num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
cat_cols = ["Sex", "Embarked"]

X = df[num_cols + cat_cols]
y = df["Survived"]

# ===============================
# Train / Test split
# ===============================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Pipeline
# ===============================
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first"), cat_cols)
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=7,
            min_samples_split=10,
            random_state=42
        ))
    ]
)

# ===============================
# Train
# ===============================
pipeline.fit(X_train, y_train)

# ===============================
# Evaluation
# ===============================
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))
print("AUC Score:", roc_auc_score(y_test, y_proba))

# ===============================
# Save pipeline
# ===============================
joblib.dump(pipeline, MODEL_PATH)
print(f"Pipeline saved successfully at: {MODEL_PATH}")


