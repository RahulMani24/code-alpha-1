import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_evaluate():
    print("Step 1: Loading Iris dataset...")
    # Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = [name.replace(" (cm)", "").replace(" ", "_") for name in iris.feature_names]
    target_names = list(iris.target_names)
    
    # Ensure directories exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Save raw dataset to CSV for reference
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = [target_names[i] for i in y]
    df.to_csv("data/iris.csv", index=False)
    print("Dataset saved to data/iris.csv successfully.")
    
    # Step 2: Split data
    print("Step 2: Splitting dataset (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Step 3: Scale features
    print("Step 3: Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    joblib.dump(scaler, "models/scaler.joblib")
    print("Scaler saved to models/scaler.joblib.")
    
    # Step 4: Train models and compare
    print("Step 4: Training and comparing models...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model_name = None
    best_accuracy = -1
    best_model = None
    model_reports = {}
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f" - {name} Accuracy: {acc:.4f}")
        
        # Classification report and confusion matrix
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        model_reports[name] = {
            "accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report
        }
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model
            
    print(f"\nBest Model: {best_model_name} with Accuracy {best_accuracy:.4f}")
    
    # Step 5: Save best model
    joblib.dump(best_model, "models/iris_model.joblib")
    print("Best model saved to models/iris_model.joblib.")
    
    # Step 6: Save metadata for the API server
    metadata = {
        "best_model": best_model_name,
        "accuracy": best_accuracy,
        "feature_names": feature_names,
        "target_names": target_names,
        "model_performance": model_reports[best_model_name]
    }
    
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print("Model training metadata saved to models/metadata.json.")
    
if __name__ == "__main__":
    train_and_evaluate()
