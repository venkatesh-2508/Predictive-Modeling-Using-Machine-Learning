# =========================================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# =========================================================
# Objective:
# Build a Machine Learning model to predict outcomes
# using supervised learning algorithms.
#
# Key Features:
# ✔ Data Preprocessing
# ✔ Train/Test Split
# ✔ Linear Regression / Decision Tree / Random Forest
# ✔ Model Evaluation
# ✔ Confusion Matrix
# ✔ Accuracy Score
# ✔ ROC Curve Visualization
#
# Expected Outcome:
# ✔ Gain experience in Supervised Learning
# ✔ Learn Model Training & Testing
# ✔ Learn Performance Evaluation
# =========================================================

# -------------------------
# IMPORT LIBRARIES
# -------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# Algorithms
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# =========================================================
# LOAD DATASET
# =========================================================

# Replace with your dataset file
df = pd.read_csv("/content/StudentsPerformance.csv")

print("\n========== DATASET PREVIEW ==========")
print(df.head())

# =========================================================
# DATA CLEANING
# =========================================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Fill Missing Numerical Values
num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# Fill Missing Categorical Values
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Remove Duplicates
df.drop_duplicates(inplace=True)

print("\nData Cleaning Completed Successfully!")

# =========================================================
# ENCODE CATEGORICAL DATA
# =========================================================

encoder = LabelEncoder()

for col in cat_cols:
    df[col] = encoder.fit_transform(df[col])

print("\nCategorical Data Encoded Successfully!")

# =========================================================
# DEFINE FEATURES & TARGET
# =========================================================

# Change target column name according to dataset
target_column = "test preparation course"

X = df.drop(target_column, axis=1)
y = df[target_column]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# =========================================================
# MODEL TRAINING
# =========================================================

# -------------------------
# DECISION TREE MODEL
# -------------------------

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

# Predictions
dt_predictions = dt_model.predict(X_test)

# =========================================================
# RANDOM FOREST MODEL
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Predictions
rf_predictions = rf_model.predict(X_test)

# =========================================================
# MODEL EVALUATION
# =========================================================

# -------------------------
# ACCURACY SCORES
# -------------------------

dt_accuracy = accuracy_score(y_test, dt_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\n========== MODEL ACCURACY ==========")

print(f"Decision Tree Accuracy: {dt_accuracy:.2f}")
print(f"Random Forest Accuracy: {rf_accuracy:.2f}")

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(y_test, rf_predictions))

# =========================================================
# ROC CURVE
# =========================================================

# Probability Predictions
rf_probabilities = rf_model.predict_proba(X_test)[:,1]

# ROC Metrics
fpr, tpr, thresholds = roc_curve(
    y_test,
    rf_probabilities
)

roc_auc = roc_auc_score(
    y_test,
    rf_probabilities
)

# Plot ROC Curve
plt.figure(figsize=(8,6))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")

plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.show()

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

# =========================================================
# SAVE MODEL RESULTS
# =========================================================

importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature Importance Saved!")

# =========================================================
# PROJECT COMPLETED
# =========================================================

print("""
=========================================================
PROJECT COMPLETED SUCCESSFULLY
=========================================================

Outcomes Achieved:
✔ Applied Supervised Learning Algorithms
✔ Trained Machine Learning Models
✔ Tested Model Accuracy
✔ Generated Confusion Matrix
✔ Visualized ROC Curve
✔ Evaluated Model Performance
✔ Learned Predictive Modeling Workflow

Files Generated:
✔ feature_importance.csv
=========================================================
""")