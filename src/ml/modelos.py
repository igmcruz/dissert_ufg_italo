import numpy as np
import pandas as pd
import optuna
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Suprime logs do Optuna para nao poluir o console
optuna.logging.set_verbosity(optuna.logging.WARNING)

def calcular_vif(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Calcula o Fator de Inflacao de Variancia (VIF) para as features."""
    vif_data = pd.DataFrame()
    vif_data["feature"] = features
    vif_data["VIF"] = [
        variance_inflation_factor(df[features].values, i)
        for i in range(len(features))
    ]
    return vif_data

def selecionar_features_vif(df: pd.DataFrame, features: list, threshold: float = 5.0) -> list:
    """Filtra as features usando stepwise exclusion baseado no VIF."""
    cols = list(features)
    while True:
        vif = calcular_vif(df, cols)
        max_vif = vif["VIF"].max()
        if max_vif > threshold:
            col_max = vif.loc[vif["VIF"].idxmax(), "feature"]
            cols.remove(col_max)
        else:
            break
    return cols

def treinar_ols(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, features: list, threshold_vif: float = 5.0) -> np.ndarray:
    """Treina o modelo OLS baseline após filtragem VIF."""
    features_vif = selecionar_features_vif(X_train, features, threshold_vif)
    model = LinearRegression()
    model.fit(X_train[features_vif], y_train)
    # Retorna as coeficientes se necessario ou prediz
    preds = model.predict(X_test[features_vif])
    return preds, model, features_vif

def otimizar_xgb(X_train_sub: pd.DataFrame, y_train_sub: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, trials: int = 30, seed: int = 42) -> dict:
    """Otimiza hiperparametros do XGBoost usando Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'random_state': seed,
            'n_jobs': -1
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train_sub, y_train_sub)
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study.best_params

def otimizar_lgb(X_train_sub: pd.DataFrame, y_train_sub: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, trials: int = 30, seed: int = 42) -> dict:
    """Otimiza hiperparametros do LightGBM usando Optuna."""
    def objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'num_leaves': trial.suggest_int('num_leaves', 8, 64),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': seed,
            'n_jobs': -1,
            'verbose': -1
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train_sub, y_train_sub)
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study.best_params

def calcular_metricas(y_true: pd.Series, y_pred: np.ndarray, y_train_mean: float) -> dict:
    """Calcula MAE, RMSE e R2 out-of-sample (usando a media do treino como baseline)."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # R2 out-of-sample: 1 - MSE(modelo) / MSE(previsao pela media historica)
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((y_true - y_train_mean) ** 2)
    r2_oos = 1.0 - (num / den) if den != 0.0 else np.nan
    
    return {'MAE': float(mae), 'RMSE': float(rmse), 'R2_OOS': float(r2_oos)}
