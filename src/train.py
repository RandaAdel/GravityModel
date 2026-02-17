import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from load_data import load_data

def train_and_evaluate():
    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Define models
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }

    best_model_name = None
    best_f1 = 0

    mlflow.set_experiment("Breast Cancer Classification")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            
            # Log params and metrics
            mlflow.log_param("model_name", name)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            
            # Log model
            mlflow.sklearn.log_model(model, name)
            
            # Track best model
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name

    print(f"\nBest Model: {best_model_name} with F1 Score: {best_f1:.4f}")

    # Save best model locally
    best_model = models[best_model_name]
    import os
    import joblib
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"Best model saved to models/best_model.pkl")

    # Register best model (conceptually, or by tag)
    with mlflow.start_run(run_name="Best_Model_Selection"):
        mlflow.log_param("best_model", best_model_name)
        mlflow.log_metric("best_f1_score", best_f1)
        mlflow.log_artifact("models/best_model.pkl")
        print(f"Best model '{best_model_name}' logged.")

if __name__ == "__main__":
    train_and_evaluate()
