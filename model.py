import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def load_local_csv():
    """Prompts user for a local path and loads the CSV data locally."""
    print("--- Local Data Loader ---")
    filepath = input("Enter the name or path of your CSV file (e.g., UCI_Credit_Card.csv): ").strip()
    
    # Cleans quotes if you copied the path directly using Shift + Right Click
    filepath = filepath.replace('"', '').replace("'", "")
    
    if not os.path.exists(filepath):
        print(f"❌ Error: File '{filepath}' not found.")
        print("Make sure your CSV file is saved inside the exact same folder as this script.")
        return None
        
    df = pd.read_csv(filepath)
    print(f"\n✅ Successfully loaded dataset. Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print("\n--- Dataset Preview ---")
    print(df.head(2))
    print("\nColumns available in your file:")
    print(df.columns.tolist())
    return df

def preprocess_dynamic(df):
    """Dynamically handles data parsing based on user input strings."""
    print("\nLook at the columns printed above.")
    target_col = input("Enter the exact name of your TARGET column (e.g., default.payment.next.month): ").strip()
    
    if target_col not in df.columns:
        print(f"❌ Error: Column '{target_col}' not found in the dataset.")
        return None, None, None, None

    # Protect against single class split configurations 
    unique_classes = df[target_col].nunique()
    if unique_classes < 2:
        print(f"❌ Error: The target column '{target_col}' only contains {unique_classes} class. Classification requires at least 2 distinct groups.")
        return None, None, None, None

    cols_to_drop = [target_col]
    
    # Suggesting removal of identifying keys like 'ID' to ensure model fairness
    custom_drop = input("Enter any identifier columns to drop (like ID), separated by commas. Press Enter to skip: ")
    if custom_drop:
        cols_to_drop.extend([c.strip() for c in custom_drop.split(',') if c.strip() in df.columns])

    X = df.drop(columns=cols_to_drop)
    y = df[target_col]

    # Quick cleaning pipeline for real-world robustness
    X = X.fillna(X.median(numeric_only=True))  # Replace missing data values safely
    X = pd.get_dummies(X, drop_first=True)      # Convert categorical strings to numeric dummy metrics

    # 'stratify=y' fixes the zero-support splitting bug by maintaining uniform class balances
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Fits predictive models and prints precise performance evaluations."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    for name, model in models.items():
        print(f"\n================ Training {name} ================")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Display performance assessment metrics required by CodeAlpha
        print(classification_report(y_test, y_pred))
        
        proba = model.predict_proba(X_test_scaled)
        if proba.shape[1] > 1:
            y_proba = proba[:, 1]
            print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

if __name__ == "__main__":
    data = load_local_csv()
    if data is not None:
        result = preprocess_dynamic(data)
        if result[0] is not None:
            X_train, X_test, y_train, y_test = result
            train_and_evaluate(X_train, X_test, y_train, y_test)