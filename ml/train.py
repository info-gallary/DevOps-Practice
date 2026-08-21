import os
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/iris_xgb_model.joblib"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "iris-xgboost")

PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": 42,
}


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run():
        model = XGBClassifier(**PARAMS)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        accuracy = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        mlflow.log_params(PARAMS)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1)
        mlflow.xgboost.log_model(model, artifact_path="model")

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        target_names = [str(name) for name in iris.target_names]
        joblib.dump({"model": model, "target_names": target_names}, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))

        print(f"accuracy={accuracy:.4f} f1_macro={f1:.4f} saved_to={MODEL_PATH}")


if __name__ == "__main__":
    main()
