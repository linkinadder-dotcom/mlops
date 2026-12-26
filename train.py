import os
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.compose import TransformedTargetRegressor

# ----------------------------- Конфигурация -----------------------------
DATA_PATH = "features/train_features.csv"
TARGET_COL = "price"

FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

PARAMS = {
    "model": "ridge",
    "alpha": 100,
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}")
    
    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    
    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")
    
    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    before = len(df)
    df = df.dropna()
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]
    
    q_low, q_high = df[TARGET_COL].quantile([0.01, 0.99])
    df = df[(df[TARGET_COL] >= q_low) & (df[TARGET_COL] <= q_high)]
    print(f"После чистки: {len(df)} (удалено {before - len(df)})")
    
    return df

# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return {"mae": mae, "mape": mape}

# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=params["random_state"])
    else:
        reg = LinearRegression()
    
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])
    
    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe

# ----------------------------- Обучение -----------------------------
def train():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    df = load_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"],
    )
    
    model = build_model(PARAMS)
    
    with mlflow.start_run(run_name=f"{PARAMS['model']}_alpha={PARAMS['alpha']}") as run:
        # Логируем параметры
        mlflow.log_params({
            "model": PARAMS["model"],
            "alpha": PARAMS["alpha"],
            "test_size": PARAMS["test_size"],
            "random_state": PARAMS["random_state"],
            "log_target": PARAMS["log_target"],
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
        })
        
        # Обучаем
        model.fit(X_train, y_train)
        
        # Предсказания и метрики
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        
        # Логируем коэффициенты
        fitted_pipe = model.regressor_ if PARAMS["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        if hasattr(reg, "coef_"):
            coefs = dict(zip(FEATURE_COLS, map(float, reg.coef_)))
            mlflow.log_dict(coefs, "coefficients.json")
        
        # Логируем модель и регистрируем в реестре
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        
        # Назначаем алиас champion
        client = mlflow.tracking.MlflowClient()
        version = model_info.registered_model_version
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_TAG,
            version=version,
        )
        
        print(f"Run ID: {run.info.run_id}")
        print(f"Model registered: {REGISTERED_MODEL_NAME} v{version}")
        print(f"Test MAE: {test_metrics['mae']:.2f}, MAPE: {test_metrics['mape']:.4f}")

if __name__ == "__main__":
    train()