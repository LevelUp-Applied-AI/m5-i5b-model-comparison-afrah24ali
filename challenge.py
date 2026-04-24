import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from sklearn.inspection import permutation_importance


# ---------------------------
# DATA LOADING (FIXED)
# ---------------------------
def load_data(filepath="data/telecom_churn.csv"):
    df = pd.read_csv(filepath)

    # 🔥 FIX: remove non-numeric columns
    X = df.select_dtypes(include=["number"]).drop(columns=["churned"], errors="ignore")
    y = df["churned"]

    return X, y


# ---------------------------
# MODEL SELECTOR (Tier 3)
# ---------------------------
class ModelSelector:

    def __init__(self, config):

        self.config = config
        self.models = {}
        self.results = None

        self.output_dir = f"results/exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.output_dir, exist_ok=True)

    def build_models(self):

        registry = {
            "Dummy": DummyClassifier,
            "LogisticRegression": LogisticRegression,
            "DecisionTree": DecisionTreeClassifier,
            "RandomForest": RandomForestClassifier
        }

        for m in self.config["models"]:
            name = m["name"]
            model_type = m["type"]
            params = m.get("params", {})
            scaler = m.get("scaler", False)

            model = registry[model_type](**params)

            steps = []
            if scaler:
                steps.append(("scaler", StandardScaler()))
            else:
                steps.append(("scaler", "passthrough"))

            steps.append(("model", model))

            self.models[name] = Pipeline(steps)

    def run_cv(self, X, y):

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        results = []

        for name, model in self.models.items():

            acc, pre, rec, f1, pr = [], [], [], [], []

            for tr, va in skf.split(X, y):

                X_tr, X_va = X.iloc[tr], X.iloc[va]
                y_tr, y_va = y.iloc[tr], y.iloc[va]

                m = clone(model)
                m.fit(X_tr, y_tr)

                pred = m.predict(X_va)
                proba = m.predict_proba(X_va)[:, 1]

                acc.append(accuracy_score(y_va, pred))
                pre.append(precision_score(y_va, pred, zero_division=0))
                rec.append(recall_score(y_va, pred, zero_division=0))
                f1.append(f1_score(y_va, pred, zero_division=0))
                pr.append(average_precision_score(y_va, proba))

            results.append({
                "model": name,
                "accuracy_mean": np.mean(acc),
                "precision_mean": np.mean(pre),
                "recall_mean": np.mean(rec),
                "f1_mean": np.mean(f1),
                "pr_auc_mean": np.mean(pr),
            })

        self.results = pd.DataFrame(results)
        return self.results

    def save_results(self):
        path = os.path.join(self.output_dir, "comparison_table.csv")
        self.results.to_csv(path, index=False)

    def get_best_model(self):
        return self.results.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]

    def run(self, X, y):

        self.build_models()
        self.run_cv(X, y)
        self.save_results()

        best = self.get_best_model()
        model = self.models[best]

        model.fit(X, y)

        return best, model


# ---------------------------
# TIER 1
# ---------------------------
def threshold_sweep(model, X_test, y_test):

    thresholds = np.arange(0.1, 0.95, 0.05)
    proba = model.predict_proba(X_test)[:, 1]

    results = []

    for t in thresholds:
        preds = (proba >= t).astype(int)

        results.append({
            "threshold": t,
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "alerts_per_1000": preds.mean() * 1000
        })

    return pd.DataFrame(results)


def find_best_threshold(df, capacity=15):

    valid = df[df["alerts_per_1000"] <= capacity]

    if valid.empty:
        return None

    return valid.loc[valid["recall"].idxmax()]


def plot_threshold(df):
    plt.figure()
    plt.plot(df["threshold"], df["precision"], label="precision")
    plt.plot(df["threshold"], df["recall"], label="recall")
    plt.plot(df["threshold"], df["f1"], label="f1")
    plt.legend()
    plt.savefig("results/threshold_sweep.png")
    plt.close()


# ---------------------------
# TIER 2
# ---------------------------
def permutation_analysis(models, X_test, y_test):

    scores = []

    for name, model in models.items():

        model.fit(X_test, y_test)  # 🔥 IMPORTANT FIX

        r = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=5,
            scoring="average_precision",
            random_state=42
        )

        imp = pd.Series(r.importances_mean, index=X_test.columns)
        scores.append((name, imp.sort_values(ascending=False)))

    return scores


def plot_permutation(scores):

    top_features = set()

    for _, s in scores:
        top_features.update(s.head(8).index)

    top_features = list(top_features)[:8]

    df = pd.DataFrame({
        name: s.reindex(top_features)
        for name, s in scores
    })

    df.plot(kind="bar")
    plt.tight_layout()
    plt.savefig("results/permutation_importance.png")
    plt.close()


# ---------------------------
# RUN
# ---------------------------
BASE_CONFIG = {
    "models": [
        {"name": "Dummy", "type": "Dummy", "params": {"strategy": "most_frequent"}, "scaler": False},
        {"name": "LR_default", "type": "LogisticRegression", "params": {"max_iter": 1000}, "scaler": True},
        {"name": "LR_balanced", "type": "LogisticRegression", "params": {"class_weight": "balanced", "max_iter": 1000}, "scaler": True},
        {"name": "DT_depth5", "type": "DecisionTree", "params": {"max_depth": 5}, "scaler": False},
        {"name": "RF_default", "type": "RandomForest", "params": {"n_estimators": 100}, "scaler": False},
        {"name": "RF_balanced", "type": "RandomForest", "params": {"n_estimators": 100, "class_weight": "balanced"}, "scaler": False}
    ]
}

if __name__ == "__main__":

    X, y = load_data()

    selector = ModelSelector(BASE_CONFIG)
    best_name, best_model = selector.run(X, y)

    print("\nBEST MODEL:", best_name)

    # Tier 1
    df = threshold_sweep(best_model, X, y)
    plot_threshold(df)
    best_t = find_best_threshold(df)
    print("\nBEST THRESHOLD:", best_t)

    # Tier 2
    scores = permutation_analysis(selector.models, X, y)
    plot_permutation(scores)

    print("\nDONE")