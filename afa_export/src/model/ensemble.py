"""
=============================================================================
 模組名稱：ensemble
 檔案說明：將 Prophet 與 XGBoost 的預測結果進行加權融合。
          預設權重 Prophet=0.4、XGBoost=0.6。
          提供網格搜尋最佳化權重（步長 0.05），以最小化 MAPE 或 RMSE。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def ensemble_predict(
    prophet_pred: pd.Series | np.ndarray,
    xgboost_pred: pd.Series | np.ndarray,
    weight_prophet: float = 0.4,
    weight_xgboost: float = 0.6,
) -> np.ndarray:
    """
    將 Prophet 與 XGBoost 的預測值進行加權融合。

    權重會自動正規化，確保總和為 1。

    Parameters
    ----------
    prophet_pred : pd.Series or np.ndarray
        Prophet 模型的預測值
    xgboost_pred : pd.Series or np.ndarray
        XGBoost 模型的預測值
    weight_prophet : float
        Prophet 的融合權重（預設 0.4）
    weight_xgboost : float
        XGBoost 的融合權重（預設 0.6）

    Returns
    -------
    np.ndarray
        加權融合後的集成預測值陣列
    """
    p = np.asarray(prophet_pred)
    x = np.asarray(xgboost_pred)

    # 正規化權重，使總和為 1
    total_weight = weight_prophet + weight_xgboost
    w_p = weight_prophet / total_weight
    w_x = weight_xgboost / total_weight

    result = w_p * p + w_x * x
    logger.info("集成預測: Prophet 權重=%.2f, XGBoost 權重=%.2f", w_p, w_x)
    return result


def optimize_weights(
    prophet_pred: np.ndarray,
    xgboost_pred: np.ndarray,
    actual: np.ndarray,
    metric: str = "mape",
) -> dict:
    """
    以網格搜尋找出最佳集成權重。

    在 0.0 ~ 1.0 之間以 0.05 步長逐一搜尋 Prophet 權重，
    XGBoost 權重 = 1 - Prophet 權重，選出使指定指標最小化的組合。

    Parameters
    ----------
    prophet_pred : np.ndarray
        Prophet 模型的預測值
    xgboost_pred : np.ndarray
        XGBoost 模型的預測值
    actual : np.ndarray
        實際觀測值
    metric : str
        最佳化目標指標，可為 "mape" 或 "rmse"（預設 "mape"）

    Returns
    -------
    dict
        包含 best_weight_prophet, best_weight_xgboost,
        best_mape, best_rmse, all_results（所有權重組合的結果 DataFrame）
    """
    p = np.asarray(prophet_pred)
    x = np.asarray(xgboost_pred)
    y = np.asarray(actual)

    best_score = float("inf")
    best_w = 0.5
    results = []

    # 網格搜尋：Prophet 權重從 0.00 到 1.00，步長 0.05
    for w_p_int in range(0, 21):  # 0.00, 0.05, ..., 1.00
        w_p = w_p_int / 20.0
        w_x = 1.0 - w_p
        pred = w_p * p + w_x * x

        # 計算當前權重組合的 MAPE 與 RMSE
        mape = np.mean(np.abs((y - pred) / np.where(y == 0, 1, y))) * 100
        rmse = np.sqrt(np.mean((y - pred) ** 2))

        score = mape if metric == "mape" else rmse
        results.append({
            "weight_prophet": round(w_p, 2),
            "weight_xgboost": round(w_x, 2),
            "mape": round(mape, 2),
            "rmse": round(rmse, 4),
        })

        # 更新最佳權重
        if score < best_score:
            best_score = score
            best_w = w_p

    # 以最佳權重重新計算最終指標
    best_w_x = 1.0 - best_w
    best_pred = best_w * p + best_w_x * x
    best_mape = np.mean(np.abs((y - best_pred) / np.where(y == 0, 1, y))) * 100
    best_rmse = np.sqrt(np.mean((y - best_pred) ** 2))

    logger.info("最佳集成權重: Prophet=%.2f, XGBoost=%.2f (%s=%.2f)",
                best_w, best_w_x, metric, best_score)
    return {
        "best_weight_prophet": round(best_w, 2),
        "best_weight_xgboost": round(best_w_x, 2),
        "best_mape": round(best_mape, 2),
        "best_rmse": round(best_rmse, 4),
        "all_results": pd.DataFrame(results),
    }


def evaluate_ensemble(
    ensemble_pred: np.ndarray,
    actual: np.ndarray,
) -> dict:
    """
    評估集成預測結果的準確度。

    Parameters
    ----------
    ensemble_pred : np.ndarray
        集成模型的預測值
    actual : np.ndarray
        實際觀測值

    Returns
    -------
    dict
        包含 mape（百分比）、rmse、mae
    """
    y = np.asarray(actual)
    p = np.asarray(ensemble_pred)

    # 計算各項誤差指標
    mape = np.mean(np.abs((y - p) / np.where(y == 0, 1, y))) * 100
    rmse = np.sqrt(np.mean((y - p) ** 2))
    mae = np.mean(np.abs(y - p))

    logger.info("集成評估: MAPE=%.2f%%, RMSE=%.4f, MAE=%.4f", mape, rmse, mae)
    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


# ---------------------------------------------------------------------------
# 多模型集成（支援 N 個模型）
# ---------------------------------------------------------------------------
def ensemble_predict_multi(
    predictions: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """
    將多個模型的預測值進行加權融合。

    Parameters
    ----------
    predictions : dict[str, np.ndarray]
        模型名稱 → 預測值陣列
    weights : dict[str, float] | None
        模型名稱 → 權重；若為 None 使用等權重

    Returns
    -------
    np.ndarray
        加權融合後的集成預測值
    """
    names = list(predictions.keys())
    preds = [np.asarray(predictions[n]) for n in names]

    if weights is None:
        w = np.ones(len(names)) / len(names)
    else:
        w = np.array([weights.get(n, 0.0) for n in names])
        w = w / w.sum()

    result = sum(w_i * p_i for w_i, p_i in zip(w, preds))
    logger.info("多模型集成: %s", {n: f"{wi:.2f}" for n, wi in zip(names, w)})
    return result


def optimize_weights_multi(
    predictions: dict[str, np.ndarray],
    actual: np.ndarray,
    metric: str = "mape",
) -> dict:
    """
    以 scipy 最佳化搜尋多模型的最佳集成權重。

    Parameters
    ----------
    predictions : dict[str, np.ndarray]
        模型名稱 → 預測值陣列
    actual : np.ndarray
        實際觀測值
    metric : str
        最佳化目標 "mape" 或 "rmse"

    Returns
    -------
    dict
        含 best_weights, best_mape, best_rmse
    """
    from scipy.optimize import minimize

    names = list(predictions.keys())
    preds = np.array([np.asarray(predictions[n]) for n in names])
    y = np.asarray(actual)
    n_models = len(names)

    def objective(w):
        """計算給定權重組合下的集成預測誤差（MAPE 或 RMSE）。"""
        blended = np.dot(w, preds)
        if metric == "mape":
            return np.mean(np.abs((y - blended) / np.where(y == 0, 1, y))) * 100
        else:
            return np.sqrt(np.mean((y - blended) ** 2))

    # 約束條件：所有權重總和必須等於 1
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    # 每個模型權重介於 0 ~ 1 之間
    bounds = [(0.0, 1.0)] * n_models
    # 初始值：等權重
    x0 = np.ones(n_models) / n_models

    # 使用 SLSQP（序列最小二乘規劃）求解約束最佳化問題
    result = minimize(objective, x0, method="SLSQP",
                      bounds=bounds, constraints=constraints)

    best_w = result.x
    best_weights = {n: round(float(w), 4) for n, w in zip(names, best_w)}

    # 以最佳權重重新計算最終指標
    blended = np.dot(best_w, preds)
    best_mape = float(np.mean(np.abs((y - blended) / np.where(y == 0, 1, y))) * 100)
    best_rmse = float(np.sqrt(np.mean((y - blended) ** 2)))

    logger.info("多模型最佳權重: %s (%s=%.2f)", best_weights, metric, result.fun)
    return {
        "best_weights": best_weights,
        "best_mape": round(best_mape, 2),
        "best_rmse": round(best_rmse, 4),
    }
