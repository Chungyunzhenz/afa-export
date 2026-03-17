"""
=============================================================================
 模組名稱：xgboost_model
 檔案說明：使用 XGBoost 進行非線性回歸預測（價格/交易量）。
          預設超參數包含 500 棵樹、max_depth=6、learning_rate=0.05、
          正則化等。包含訓練（含 early stopping）、預測、評估、
          特徵重要性分析，以及從日資料準備訓練/測試集的工具函式。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# XGBoost 預設超參數
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "n_estimators": 500,            # 決策樹數量
    "max_depth": 6,                 # 樹的最大深度
    "learning_rate": 0.05,          # 學習率（步長）
    "subsample": 0.8,               # 每棵樹隨機取樣比例
    "colsample_bytree": 0.8,        # 每棵樹隨機使用的特徵比例
    "min_child_weight": 5,          # 葉節點最小樣本權重和
    "reg_alpha": 0.1,               # L1 正則化係數
    "reg_lambda": 1.0,              # L2 正則化係數
    "random_state": 42,             # 隨機種子，確保可重現性
    "n_jobs": -1,                   # 使用所有 CPU 核心
}


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series | pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series | pd.DataFrame] = None,
    params: Optional[dict] = None,
    early_stopping_rounds: int = 50,
) -> XGBRegressor:
    """
    訓練 XGBoost 迴歸模型。

    可選擇提供測試集以啟用 early stopping，避免過擬合。

    Parameters
    ----------
    X_train : pd.DataFrame
        訓練特徵矩陣
    y_train : pd.Series or pd.DataFrame
        訓練目標值
    X_test : pd.DataFrame, optional
        測試特徵矩陣（用於 early stopping 監控）
    y_test : pd.Series or pd.DataFrame, optional
        測試目標值
    params : dict, optional
        自訂超參數字典，會覆蓋 DEFAULT_PARAMS 中的對應項目
    early_stopping_rounds : int
        early stopping 容忍輪數（預設 50）

    Returns
    -------
    XGBRegressor
        已訓練的 XGBoost 迴歸模型
    """
    # 合併預設參數與自訂參數
    model_params = DEFAULT_PARAMS.copy()
    if params:
        model_params.update(params)

    model = XGBRegressor(**model_params)

    # 將目標值攤平為一維陣列
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else np.asarray(y_train).ravel()

    fit_params = {}
    if X_test is not None and y_test is not None:
        y_te = y_test.values.ravel() if hasattr(y_test, "values") else np.asarray(y_test).ravel()
        fit_params["eval_set"] = [(X_test, y_te)]

    model.fit(X_train, y_tr, **fit_params)
    logger.info("XGBoost 模型訓練完成 (train=%d, features=%d)", len(X_train), X_train.shape[1])
    return model


def predict_xgboost(
    model: XGBRegressor,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    使用已訓練的 XGBoost 模型進行預測。

    Parameters
    ----------
    model : XGBRegressor
        已訓練的 XGBoost 迴歸模型
    X : pd.DataFrame
        特徵矩陣

    Returns
    -------
    np.ndarray
        預測值陣列
    """
    return model.predict(X)


def evaluate_xgboost(
    model: XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series | pd.DataFrame,
) -> dict:
    """
    評估 XGBoost 模型在測試集上的預測準確度。

    Parameters
    ----------
    model : XGBRegressor
        已訓練的 XGBoost 迴歸模型
    X_test : pd.DataFrame
        測試特徵矩陣
    y_test : pd.Series or pd.DataFrame
        測試目標值

    Returns
    -------
    dict
        包含 mape（百分比）、rmse、mae、test_size
    """
    predicted = model.predict(X_test)
    actual = y_test.values.ravel() if hasattr(y_test, "values") else np.asarray(y_test).ravel()

    # 計算各項誤差指標（避免除以零）
    mape = np.mean(np.abs((actual - predicted) / np.where(actual == 0, 1, actual))) * 100
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mae = np.mean(np.abs(actual - predicted))

    logger.info("XGBoost 評估: MAPE=%.2f%%, RMSE=%.4f, MAE=%.4f", mape, rmse, mae)
    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "test_size": len(X_test),
    }


def get_feature_importance(
    model: XGBRegressor,
    feature_names: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """
    取得特徵重要性排名，找出對預測最有影響力的變數。

    Parameters
    ----------
    model : XGBRegressor
        已訓練的 XGBoost 迴歸模型
    feature_names : list[str]
        特徵名稱列表（須與訓練時順序一致）
    top_n : int
        取前 N 個最重要的特徵（預設 20）

    Returns
    -------
    pd.DataFrame
        包含 feature（特徵名稱）、importance（重要性分數），
        依重要性由高到低排序
    """
    importance = model.feature_importances_
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False).head(top_n)
    return fi.reset_index(drop=True)


def prepare_xgboost_from_daily(
    daily_df: pd.DataFrame,
    target: str = "avg_price",
    train_ratio: float = 0.7,
) -> dict:
    """
    從每日時間序列 DataFrame 準備 XGBoost 訓練/測試資料。

    當沒有預先切割好的 XGBoost CSV 時（例如文心蘭等作物），
    直接從 daily DataFrame 提取數值型特徵並按時間順序切割。

    Parameters
    ----------
    daily_df : pd.DataFrame
        每日時間序列 DataFrame（含所有特徵欄位）
    target : str
        目標欄位名稱（預設 "avg_price"）
    train_ratio : float
        訓練集佔全部資料的比例（預設 0.7）

    Returns
    -------
    dict
        包含 X_train, y_train, X_test, y_test 四個鍵
    """
    # 排除非特徵欄位，僅保留數值型欄位作為特徵
    exclude_cols = {"date", target, "is_trading_day"}
    feature_cols = [
        col for col in daily_df.columns
        if col not in exclude_cols
        and daily_df[col].dtype in [np.float64, np.int64, np.int32, float, int, np.bool_]
    ]

    # 移除目標值為空的列，並以中位數填補特徵缺失值
    subset = daily_df[feature_cols + [target]].dropna(subset=[target]).copy()

    for col in feature_cols:
        if subset[col].isna().any():
            subset[col] = subset[col].fillna(subset[col].median())

    subset = subset.reset_index(drop=True)

    X = subset[feature_cols]
    y = subset[target]

    # 依時間順序切分訓練/測試集（不打亂順序以保持時序）
    split_idx = int(len(X) * train_ratio)
    return {
        "X_train": X.iloc[:split_idx].reset_index(drop=True),
        "y_train": y.iloc[:split_idx].reset_index(drop=True),
        "X_test": X.iloc[split_idx:].reset_index(drop=True),
        "y_test": y.iloc[split_idx:].reset_index(drop=True),
    }


def tune_xgboost_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series | pd.DataFrame,
    n_splits: int = 5,
) -> dict:
    """
    使用 TimeSeriesSplit 交叉驗證評估預設參數的表現。

    以時間序列專用的交叉驗證策略，在不洩漏未來資訊的前提下
    評估模型在不同時間窗口的預測穩定性。

    Parameters
    ----------
    X_train : pd.DataFrame
        訓練特徵矩陣
    y_train : pd.Series or pd.DataFrame
        訓練目標值
    n_splits : int
        交叉驗證折數（預設 5）

    Returns
    -------
    dict
        包含 cv_mape_mean, cv_mape_std, cv_rmse_mean, cv_rmse_std, n_splits
    """
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else np.asarray(y_train).ravel()

    tscv = TimeSeriesSplit(n_splits=n_splits)
    mapes = []
    rmses = []

    # 逐折訓練並評估
    for train_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr_fold, y_val_fold = y_tr[train_idx], y_tr[val_idx]

        model = XGBRegressor(**DEFAULT_PARAMS)
        model.fit(X_tr, y_tr_fold, eval_set=[(X_val, y_val_fold)], verbose=False)

        pred = model.predict(X_val)
        fold_mape = np.mean(np.abs((y_val_fold - pred) / np.where(y_val_fold == 0, 1, y_val_fold))) * 100
        fold_rmse = np.sqrt(np.mean((y_val_fold - pred) ** 2))
        mapes.append(fold_mape)
        rmses.append(fold_rmse)

    logger.info("XGBoost CV: MAPE=%.2f±%.2f%%, RMSE=%.4f±%.4f",
                np.mean(mapes), np.std(mapes), np.mean(rmses), np.std(rmses))
    return {
        "cv_mape_mean": round(np.mean(mapes), 2),
        "cv_mape_std": round(np.std(mapes), 2),
        "cv_rmse_mean": round(np.mean(rmses), 4),
        "cv_rmse_std": round(np.std(rmses), 4),
        "n_splits": n_splits,
    }
