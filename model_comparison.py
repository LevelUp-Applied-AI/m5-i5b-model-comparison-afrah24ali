"""
Module 5 Week B — Integration Task: Model Comparison & Decision Memo

Module 5 culminating deliverable. Compare 6 model configurations using
5-fold stratified cross-validation, produce PR curves and calibration
plots, log experiments, persist the best model, and demonstrate what
tree-based models capture that linear models cannot.

Complete the 9 functions below. See the integration guide for task-by-task
detail.
Run with:  python model_comparison.py
Tests:     pytest tests/ -v
"""

import os
from datetime import datetime
from pyexpat import model

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             make_scorer, precision_score, recall_score,
                             f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_preprocess(filepath="data/telecom_churn.csv", random_state=42):
    
    df =pd.read_csv(filepath)
    X=df[NUMERIC_FEATURES]
    y=df["churned"]
    X_train,X_test,y_train,y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state

    )
    return X_train,X_test,y_train,y_test

def define_models():

    models ={
        "Dummy":Pipeline([("scaler","passthrough"),
                          ("model",DummyClassifier(strategy="most_frequent"))
                          ]),
        "LR_default":Pipeline([("scaler",StandardScaler()),
                               ("model",LogisticRegression(max_iter=1000,random_state=42))
                               ]),
        "LR_balanced":Pipeline([("scaler",StandardScaler()),
                                ("model",LogisticRegression(class_weight="balanced",max_iter=1000,random_state=42))
                                ]),
        "DT_depth5":Pipeline([
            ("scaler","passthrough"),
            ("model",DecisionTreeClassifier(max_depth=5,random_state=42))
        ]),
        "RF_default":Pipeline([("scaler","passthrough"),
                               ("model",RandomForestClassifier(n_estimators=100,max_depth=10,random_state=42))
                               ]),
        "RF_balanced":Pipeline([("scaler","passthrough"),
                                ("model",RandomForestClassifier(n_estimators=100,max_depth=10,class_weight="balanced",random_state=42))
                                ])
    }
    assert "LR_default" in models
    assert "RF_default" in models
    print(models.keys())
    return models

def run_cv_comparison(models, X, y, n_splits=5, random_state=42):

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results = []

    for name, model in models.items():

        acc_list, prec_list, rec_list, f1_list, pr_list = [], [], [], [], []

        for train_idx, val_idx in skf.split(X, y):

            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            m = clone(model)
            m.fit(X_train, y_train)

            y_pred = m.predict(X_val)
            y_proba = m.predict_proba(X_val)[:, 1]

            acc_list.append(accuracy_score(y_val, y_pred))
            prec_list.append(precision_score(y_val, y_pred, zero_division=0))
            rec_list.append(recall_score(y_val, y_pred, zero_division=0))
            f1_list.append(f1_score(y_val, y_pred, zero_division=0))
            pr_list.append(average_precision_score(y_val, y_proba))

        results.append({
            "model": name,
            "accuracy_mean": np.mean(acc_list),
            "accuracy_std": np.std(acc_list),
            "precision_mean": np.mean(prec_list),
            "precision_std": np.std(prec_list),
            "recall_mean": np.mean(rec_list),
            "recall_std": np.std(rec_list),
            "f1_mean": np.mean(f1_list),
            "f1_std": np.std(f1_list),
            "pr_auc_mean": np.mean(pr_list),
            "pr_auc_std": np.std(pr_list),
        })

    return pd.DataFrame(results)

def save_comparison_table(results_df, output_path="results/comparison_table.csv"):
    results_df.to_csv(output_path,index=False)


def plot_pr_curves_top3(models, X_test, y_test, output_path="results/pr_curves.png"):
    
    scores =[]
    for name ,model in models.items():
        print("ACTUAL MODEL:", name, type(model))  
        y_proba = model.predict_proba(X_test)[:,1]
        pr_auc = average_precision_score(y_test,y_proba)
        scores.append((name,pr_auc,model))
        top3 = sorted(scores,key=lambda x:x[1],reverse=True)[:3]
        plt.figure(figsize=(8,6))
        for name,pr_auc,model in top3:
            PrecisionRecallDisplay.from_estimator(model,X_test,y_test,name=f"{name} (AUC={pr_auc:.3f})")
            plt.title("Top 3 precision-recall curves")
            plt.tight_layout()
            plt.savefig(output_path)
            plt.close()

def plot_calibration_top3(models, X_test, y_test, output_path="results/calibration.png"):
    
    scores = []
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)
        scores.append((name, pr_auc, model))
    top3 = sorted(scores, key=lambda x: x[1], reverse=True)[:3]

    plt.figure(figsize=(8, 6))
    for name, pr_auc, model in top3:
        CalibrationDisplay.from_estimator(model, X_test, y_test,name=name ,n_bins=10)
    plt.title("Calibration curves for top 3 models")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def save_best_model(best_model, output_path="results/best_model.joblib"):
   
    dump(best_model, output_path)


def log_experiment(results_df, output_path="results/experiment_log.csv"):
    timestamp = datetime.now().isoformat()
    log_df =pd.DataFrame({
        "model_name":results_df["model"],
        "accuracy":results_df["accuracy_mean"],
        "precision":results_df["precision_mean"],
        "recall":results_df["recall_mean"],
        "f1":results_df["f1_mean"],
        "pr_auc":results_df["pr_auc_mean"],
        "timestamp":timestamp
    })
    log_df.to_csv(output_path, index=False)


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test, y_test,
                                     feature_names, min_diff=0.15):
  
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    prob_diffs = np.abs(rf_proba - lr_proba)
    sample_idx = np.argmax(prob_diffs)
    if prob_diffs[sample_idx] < min_diff:
        return None
    feature_values = {feature: X_test.iloc[sample_idx][feature] for feature in feature_names}
    return {
        "sample_idx":  int(sample_idx),
        "feature_values": feature_values,
        "rf_proba": float(rf_proba[sample_idx]),
        "lr_proba": float(lr_proba[sample_idx]),
        "prob_diff": float(prob_diffs[sample_idx]),
        "true_label": int(y_test.iloc[sample_idx])
    }
    return results

def main():
    """Orchestrate all 9 integration tasks. Run with: python model_comparison.py"""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    result = load_and_preprocess()
    if not result:
        print("load_and_preprocess not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Data: {len(X_train)} train, {len(X_test)} test, "
          f"churn rate: {y_train.mean():.2%}")

    # Task 2: Define models
    models = define_models()
    if not models:
        print("define_models not implemented. Exiting.")
        return
    print(f"\n{len(models)} model configurations defined: {list(models.keys())}")

    # Task 3: Cross-validation comparison
    results_df = run_cv_comparison(models, X_train, y_train)
    if results_df is None:
        print("run_cv_comparison not implemented. Exiting.")
        return
    print("\n=== Model Comparison Table (5-fold CV) ===")
    print(results_df.to_string(index=False))

    # Task 4: Save comparison table
    save_comparison_table(results_df)

    # Fit all models on full training set for plots + persistence
    fitted_models = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    # Task 5: PR curves (top 3)
    plot_pr_curves_top3(fitted_models, X_test, y_test)

    # Task 6: Calibration plot (top 3)
    plot_calibration_top3(fitted_models, X_test, y_test)

    # Task 7: Save best model
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    print(f"\nBest model by PR-AUC: {best_name}")
    save_best_model(fitted_models[best_name])

    # Task 8: Experiment log
    log_experiment(results_df)

    # Task 9: Tree-vs-linear disagreement
    rf_pipeline = fitted_models["RF_default"]
    lr_pipeline = fitted_models["LR_default"]
    disagreement = find_tree_vs_linear_disagreement(
        rf_pipeline, lr_pipeline, X_test, y_test, NUMERIC_FEATURES
    )
    if disagreement:
        print(f"\n--- Tree-vs-linear disagreement (sample idx={disagreement['sample_idx']}) ---")
        print(f"  RF P(churn=1)={disagreement['rf_proba']:.3f}  "
              f"LR P(churn=1)={disagreement['lr_proba']:.3f}")
        print(f"  |diff| = {disagreement['prob_diff']:.3f}   "
              f"true label = {disagreement['true_label']}")

        # Save disagreement analysis to markdown
        md_lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {disagreement['sample_idx']}",
            f"- **True label:** {disagreement['true_label']}",
            f"- **RF predicted P(churn=1):** {disagreement['rf_proba']:.4f}",
            f"- **LR predicted P(churn=1):** {disagreement['lr_proba']:.4f}",
            f"- **Probability difference:** {disagreement['prob_diff']:.4f}",
            "",
            "## Feature Values",
            "",
        ]
        for feat, val in disagreement["feature_values"].items():
            md_lines.append(f"- **{feat}:** {val}")
        md_lines.extend([
            "",
            "## Structural Explanation",
            "",
            "<!-- Write 2-3 sentences explaining WHY these models disagree on this",
            "     sample. Point to a specific feature interaction, non-monotonic",
            "     relationship, or threshold effect the tree captured that the",
            "     linear model could not. -->",
            "",
        ])
        with open("results/tree_vs_linear_disagreement.md", "w") as f:
            f.write("\n".join(md_lines))
        print("  Saved to results/tree_vs_linear_disagreement.md")

    print("\n--- All results saved to results/ ---")
    print("Write your decision memo in the PR description (Task 10).")
    print("MODELS BEFORE CV:", models.keys())

if __name__ == "__main__":
    main()
