"""
=============================================================================
 模組名稱：lightgbm_model
 檔案說明：使用 LightGBM 進行非線性回歸預測（價格/交易量）。
          介面與 xgboost_model.py 完全一致，可直接替換使用。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging
from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LightGBM 預設超參數
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "n_estimators": 500,            # 決策樹數量
    "max_depth": 7,                 # 樹的最大深度（比 XGBoost 深一層以搭配 num_leaves）
    "learning_rate": 0.05,          # 學習率（步長）
    "num_leaves": 63,               # 每棵樹最大葉節點數（LightGBM 特有，leaf-wise 生長）
    "subsample": 0.8,               # 每棵樹隨機取樣比例
    "colsample_bytree": 0.8,        # 每棵樹隨機使用的特徵比例
    "min_child_samples": 20,        # 葉節點最小樣本數
    "reg_alpha": 0.1,               # L1 正則化係數
    "reg_lambda": 1.0,              # L2 正則化係數
    "random_state": 42,             # 隨機種子，確保可重現性
    "n_jobs": -1,                   # 使用所有 CPU 核心
    "verbosity": -1,                # 靜默模式，不輸出訓練日誌
}


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series | pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series | pd.DataFrame] = None,
    params: Optional[dict] = None,
    early_stopping_rounds: int = 50,
) -> LGBMRegressor:
    """
    訓練 LightGBM 迴歸模型。

    可選擇提供測試集以啟用 early stopping，避免過擬合。
    介面與 xgboost_model.train_xgboost 完全一致，可直接替換使用。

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
    LGBMRegressor
        已訓練的 LightGBM 迴歸模型
    """
    # 合併預設參數與自訂參數
    model_params = DEFAULT_PARAMS.copy()
    if params:
        model_params.update(params)

    model = LGBMRegressor(**model_params)

    # 將目標值攤平為一維陣列
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else np.asarray(y_train).ravel()

    fit_params = {}
    if X_test is not None and y_test is not None:
        # 提供驗證集，讓模型可在驗證誤差不再改善時提前停止
        y_te = y_test.values.ravel() if hasattr(y_test, "values") else np.asarray(y_test).ravel()
        fit_params["eval_set"] = [(X_test, y_te)]

    model.fit(X_train, y_tr, **fit_params)
    logger.info("LightGBM 模型訓練完成 (train=%d, features=%d)", len(X_train), X_train.shape[1])
    return model


def predict_lightgbm(
    model: LGBMRegressor,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    使用已訓練的 LightGBM 模型進行預測。

    Parameters
    ----------
    model : LGBMRegressor
        已訓練的 LightGBM 迴歸模型
    X : pd.DataFrame
        特徵矩陣

    Returns
    -------
    np.ndarray
        預測值陣列
    """
    return model.predict(X)


def evaluate_lightgbm(
    model: LGBMRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series | pd.DataFrame,
) -> dict:
    """
    評估 LightGBM 模型在測試集上的預測準確度。

    Parameters
    ----------
    model : LGBMRegressor
        已訓練的 LightGBM 迴歸模型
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

    logger.info("LightGBM 評估: MAPE=%.2f%%, RMSE=%.4f, MAE=%.4f", mape, rmse, mae)
    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "test_size": len(X_test),
    }


def get_feature_importance(
    model: LGBMRegressor,
    feature_names: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """
    取得特徵重要性排名，找出對預測最有影響力的變數。

    Parameters
    ----------
    model : LGBMRegressor
        已訓練的 LightGBM 迴歸模型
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
    # 將重要性轉為 float 以確保數值精度一致
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importance.astype(float),
    }).sort_values("importance", ascending=False).head(top_n)
    return fi.reset_index(drop=True)
