import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load anonymized dataset
df = pd.read_csv("student_data.csv")
X = df[["attendance", "avg_marks", "marks_trend", 
        "assignment_rate", "late_count"]]
y = df["needs_support"]

# Stratified 80:20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Train Random Forest with balanced class weights
model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# Evaluate performance
pred = model.predict(X_test)
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))

# Extract feature importance for teacher explainability
for name, score in sorted(zip(X.columns, model.feature_importances_),
                          key=lambda t: -t[1]):
    print(f"{name}: {round(score, 3)}")
