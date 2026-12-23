import argparse
import tempfile
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="quick run on a small sample")
smoke = parser.parse_args().smoke

folds, rounds, patience = (3, 300, 30) if smoke else (5, 5000, 150)
scratch = tempfile.TemporaryDirectory()
models = Path(scratch.name if smoke else "models")
models.mkdir(exist_ok=True)

numbers = [
    "age", "daily_screen_time_hours", "social_media_hours", "gaming_hours",
    "work_study_hours", "sleep_hours", "notifications_per_day",
    "app_opens_per_day", "weekend_screen_time",
]
categories = ["gender", "stress_level", "academic_work_impact"]


def features(df):
    X = df[numbers].copy()
    fun = df["social_media_hours"].fillna(0) + df["gaming_hours"].fillna(0)
    X["total_entertainment_hours"] = fun
    X["screen_vs_work_ratio"] = df["daily_screen_time_hours"] / (df["work_study_hours"] + 1)
    X["sleep_deficit"] = 8 - df["sleep_hours"]
    X["notif_per_open"] = df["notifications_per_day"] / (df["app_opens_per_day"] + 1)
    X["weekend_vs_daily"] = df["weekend_screen_time"] - df["daily_screen_time_hours"]
    X["entertainment_vs_work"] = fun / (df["work_study_hours"] + 1)
    X["missing_count"] = df[numbers + categories].isna().sum(axis=1)
    for c in categories:
        X[c] = df[c].fillna("Missing").astype("category")
    return X


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
if smoke:
    train = train.sample(20000, random_state=42).reset_index(drop=True)
    test = test.sample(5000, random_state=42).reset_index(drop=True)

X = features(train)
y = train["addicted_label"].values
X_test = features(test).astype({c: X[c].dtype for c in categories})


# each one loads the saved model if there is one, otherwise trains it

def lightgbm(path, tr, val):
    if path.exists():
        model = lgb.Booster(model_file=path)
    else:
        params = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 63,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
            "min_data_in_leaf": 50, "verbosity": -1, "num_threads": 12,
        }
        data = lgb.Dataset(X.iloc[tr], y[tr])
        check = lgb.Dataset(X.iloc[val], y[val], reference=data)
        model = lgb.train(params, data, rounds, valid_sets=[check],
                          callbacks=[lgb.early_stopping(patience, verbose=False)])
        model.save_model(path)
    return model.predict(X.iloc[val]), model.predict(X_test)


def xgboost(path, tr, val):
    check = xgb.DMatrix(X.iloc[val], y[val], enable_categorical=True)
    if path.exists():
        model = xgb.Booster(model_file=path)
    else:
        params = {
            "objective": "binary:logistic", "eval_metric": "auc", "eta": 0.03, "max_depth": 6,
            "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "nthread": 12,
        }
        data = xgb.DMatrix(X.iloc[tr], y[tr], enable_categorical=True)
        model = xgb.train(params, data, rounds, evals=[(check, "val")],
                          early_stopping_rounds=patience, verbose_eval=False)
        model = model[:model.best_iteration + 1]
        model.save_model(path)
    return model.predict(check), model.predict(xgb.DMatrix(X_test, enable_categorical=True))


def catboost(path, tr, val):
    model = cb.CatBoostClassifier(
        iterations=rounds, learning_rate=0.03, depth=8, eval_metric="AUC",
        cat_features=categories, early_stopping_rounds=patience, random_seed=42,
        thread_count=12, verbose=False, allow_writing_files=False,
    )
    if path.exists():
        model.load_model(path)
    else:
        model.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[val], y[val]))
        model.save_model(path)
    return model.predict_proba(X.iloc[val])[:, 1], model.predict_proba(X_test)[:, 1]


runs = [(lightgbm, "txt"), (xgboost, "ubj"), (catboost, "cbm")]
oof = np.zeros((len(X), 3))
pred = np.zeros((len(X_test), 3))

split = StratifiedKFold(folds, shuffle=True, random_state=42)
for fold, (tr, val) in enumerate(split.split(X, y), 1):
    for i, (run, ext) in enumerate(runs):
        name = run.__name__
        oof[val, i], fold_pred = run(models / f"fold-{fold}-{name}.{ext}", tr, val)
        pred[:, i] += fold_pred / folds
        print(f"fold {fold}  {name:<9} {roc_auc_score(y[val], oof[val, i]):.5f}", flush=True)

# try every blend in steps of 10%
blends = [(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]
auc, best = max((roc_auc_score(y, oof @ blend), blend) for blend in blends)
print(f"blend {best} (lightgbm, xgboost, catboost)  AUC {auc:.5f}")

output = "submission_smoke.csv" if smoke else "submission.csv"
pd.DataFrame({"id": test["id"], "addicted_label": pred @ best / 10}).to_csv(output, index=False)
print("saved", output)
