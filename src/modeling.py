from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


@dataclass
class Evaluation:
    model_name: str
    hyperparameters: str
    train_f1: float
    train_roc_auc: float
    test_f1: float
    test_roc_auc: float
    comment: str
    fitted_model: object


def _evaluate(model_name: str, hyperparameters: str, comment: str, model, x_train, y_train, x_test, y_test) -> Evaluation:
    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    y_train_proba = model.predict_proba(x_train)[:, 1]
    y_test_proba = model.predict_proba(x_test)[:, 1]

    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, y_test_pred))

    return Evaluation(
        model_name=model_name,
        hyperparameters=hyperparameters,
        train_f1=f1_score(y_train, y_train_pred),
        train_roc_auc=roc_auc_score(y_train, y_train_proba),
        test_f1=f1_score(y_test, y_test_pred),
        test_roc_auc=roc_auc_score(y_test, y_test_proba),
        comment=comment,
        fitted_model=model,
    )


def run_all_models(x_train, y_train, x_test, y_test, run_hyperopt: bool = False) -> tuple[list[Evaluation], dict]:
    evaluations: list[Evaluation] = []
    artifacts: dict = {}

    log_reg = LogisticRegression(random_state=42, solver="liblinear", class_weight="balanced")
    log_reg.fit(x_train, y_train)
    evaluations.append(
        _evaluate(
            "Logistic Regression",
            "solver='liblinear', class_weight='balanced'",
            "Baseline linear model for imbalanced binary classification.",
            log_reg,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train, y_train)
    evaluations.append(
        _evaluate(
            "kNN",
            "n_neighbors=5",
            "Distance-based baseline. Useful overfitting reference point.",
            knn,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    grid_search_knn = GridSearchCV(
        estimator=KNeighborsClassifier(),
        param_grid={"n_neighbors": list(range(3, 15, 2)), "weights": ["uniform", "distance"], "p": [1, 2]},
        scoring="f1",
        cv=5,
        n_jobs=-1,
        verbose=1,
    )
    grid_search_knn.fit(x_train, y_train)
    best_knn = grid_search_knn.best_estimator_
    evaluations.append(
        _evaluate(
            "kNN (GridSearchCV)",
            str(grid_search_knn.best_params_),
            "Grid-searched kNN to check if neighborhood tuning improves minority detection.",
            best_knn,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    dt = DecisionTreeClassifier(random_state=42, class_weight="balanced")
    dt.fit(x_train, y_train)
    evaluations.append(
        _evaluate(
            "Decision Tree",
            "class_weight='balanced'",
            "High-variance tree baseline.",
            dt,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    dt_opt = DecisionTreeClassifier(random_state=42, class_weight="balanced", max_depth=5)
    dt_opt.fit(x_train, y_train)
    evaluations.append(
        _evaluate(
            "Decision Tree (optimized)",
            "class_weight='balanced', max_depth=5",
            "Depth-limited tree for better bias/variance trade-off.",
            dt_opt,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    scale_pos_weight_value = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        scale_pos_weight=scale_pos_weight_value,
    )
    xgb_model.fit(x_train, y_train)
    evaluations.append(
        _evaluate(
            "XGBoost",
            "n_estimators=50, learning_rate=0.1, max_depth=3, subsample=0.8, colsample_bytree=0.8, gamma=0.1",
            "Strong gradient-boosted baseline with imbalance handling.",
            xgb_model,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )

    random_search_xgb = RandomizedSearchCV(
        estimator=XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=scale_pos_weight_value,
        ),
        param_distributions={
            "n_estimators": randint(50, 300),
            "learning_rate": uniform(0.01, 0.3),
            "max_depth": randint(3, 10),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "gamma": uniform(0.0, 0.5),
        },
        n_iter=50,
        scoring="f1",
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    random_search_xgb.fit(x_train, y_train)
    best_xgb_random = random_search_xgb.best_estimator_
    evaluations.append(
        _evaluate(
            "XGBoost (Randomized Search)",
            str(random_search_xgb.best_params_),
            "Random search tuned XGBoost for stronger minority-class recall.",
            best_xgb_random,
            x_train,
            y_train,
            x_test,
            y_test,
        )
    )
    artifacts["best_xgb_model"] = best_xgb_random

    if run_hyperopt:
        try:
            from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
        except ImportError as exc:
            raise ImportError(
                "Hyperopt is not installed. Install it to run --run-hyperopt."
            ) from exc

        x_fit, x_val, y_fit, y_val = train_test_split(
            x_train,
            y_train,
            test_size=0.2,
            random_state=42,
            stratify=y_train,
        )

        space = {
            "n_estimators": hp.quniform("n_estimators", 50, 300, 1),
            "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
            "max_depth": hp.quniform("max_depth", 3, 10, 1),
            "subsample": hp.uniform("subsample", 0.6, 1.0),
            "colsample_bytree": hp.uniform("colsample_bytree", 0.6, 1.0),
            "gamma": hp.uniform("gamma", 0.0, 0.5),
            "min_child_weight": hp.quniform("min_child_weight", 1, 10, 1),
        }

        def objective(params):
            params["n_estimators"] = int(params["n_estimators"])
            params["max_depth"] = int(params["max_depth"])
            params["min_child_weight"] = int(params["min_child_weight"])

            model = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                scale_pos_weight=scale_pos_weight_value,
                **params,
            )
            model.fit(x_fit, y_fit)
            y_pred = model.predict(x_val)
            f1 = f1_score(y_val, y_pred, average="binary")
            return {"loss": 1 - f1, "status": STATUS_OK}

        trials = Trials()
        best_params = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=50,
            trials=trials,
            rstate=np.random.default_rng(42),
        )
        best_xgb_hyperopt = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=scale_pos_weight_value,
            n_estimators=int(best_params["n_estimators"]),
            learning_rate=best_params["learning_rate"],
            max_depth=int(best_params["max_depth"]),
            subsample=best_params["subsample"],
            colsample_bytree=best_params["colsample_bytree"],
            gamma=best_params["gamma"],
            min_child_weight=int(best_params["min_child_weight"]),
        )
        best_xgb_hyperopt.fit(x_train, y_train)
        evaluations.append(
            _evaluate(
                "XGBoost (Hyperopt)",
                str(best_params),
                "Bayesian optimization for extra performance lift.",
                best_xgb_hyperopt,
                x_train,
                y_train,
                x_test,
                y_test,
            )
        )
        artifacts["best_xgb_model"] = best_xgb_hyperopt

    return evaluations, artifacts


def evaluations_to_dataframe(evaluations: list[Evaluation]) -> pd.DataFrame:
    rows = [
        {
            "Model": item.model_name,
            "Hyperparameters": item.hyperparameters,
            "Train F1": round(item.train_f1, 4),
            "Train ROC AUC": round(item.train_roc_auc, 4),
            "Test F1": round(item.test_f1, 4),
            "Test ROC AUC": round(item.test_roc_auc, 4),
            "Comment": item.comment,
        }
        for item in evaluations
    ]
    return pd.DataFrame(rows).sort_values(by="Test F1", ascending=False).reset_index(drop=True)
