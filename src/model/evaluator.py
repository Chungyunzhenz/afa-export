"""
=============================================================================
 模組名稱：evaluator
 檔案說明：統一模型評估框架，整合回歸指標與分類指標。
          回歸：MAPE、RMSE、MAE、R²
          分類：Accuracy、Precision、Recall、F1、AUC-ROC（跌破成本線）

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.model.classification import compute_classification_metrics

logger = logging.getLogger(__name__)


def regression_metrics(y_actual: np.ndarray, y_predicted: np.ndarray) -> dict:
    """
    計算回歸指標：MAPE、RMSE、MAE、R²。

    Parameters
    ----------
    y_actual : np.ndarray
        實際值
    y_predicted : np.ndarray
        預測值

    Returns
    -------
    dict
        含 mape, rmse, mae, r2
    """
    actual = np.asarray(y_actual).ravel()
    predicted = np.asarray(y_predicted).ravel()

    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    r2 = float(r2_score(actual, predicted))

    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def full_evaluation(
    y_actual: np.ndarray,
    y_predicted: np.ndarray,
    model_name: str,
    cost_per_kg: float | None = None,
    n_train: int | None = None,
    n_test: int | None = None,
) -> dict:
    """
    完整評估：回歸指標 + 分類指標（若提供 cost_per_kg）。

    Parameters
    ----------
    y_actual : np.ndarray
        實際值
    y_predicted : np.ndarray
        預測值
    model_name : str
        模型名稱
    cost_per_kg : float | None
        每公斤成本（用於分類指標）
    n_train : int | None
        訓練資料筆數
    n_test : int | None
        測試資料筆數

    Returns
    -------
    dict
        含 model_name, regression, classification, n_train, n_test
    """
    reg = regression_metrics(y_actual, y_predicted)

    cls = None
    if cost_per_kg is not None:
        cls = compute_classification_metrics(y_actual, y_predicted, cost_per_kg)

    return {
        "model_name": model_name,
        "regression": reg,
        "classification": cls,
        "n_train": n_train,
        "n_test": n_test,
    }


def compare_models(evaluations: list[dict]) -> pd.DataFrame:
    """
    建立模型比較表。

    Parameters
    ----------
    evaluations : list[dict]
        各模型的 full_evaluation 結果

    Returns
    -------
    pd.DataFrame
        模型比較 DataFrame
    """
    rows = []
    for ev in evaluations:
        row = {
            "模型": ev["model_name"],
            "訓練筆數": ev.get("n_train", "N/A"),
            "測試筆數": ev.get("n_test", "N/A"),
            "MAPE%": ev["regression"]["mape"],
            "RMSE": ev["regression"]["rmse"],
            "MAE": ev["regression"]["mae"],
            "R²": ev["regression"]["r2"],
        }
        cls = ev.get("classification")
        if cls and cls.get("accuracy") is not None:
            row["Accuracy"] = cls["accuracy"]
            row["Precision"] = cls["precision"]
            row["Recall"] = cls["recall"]
            row["F1"] = cls["f1"]
            row["AUC"] = cls["auc_roc"]
        elif cls and cls.get("note"):
            row["Accuracy"] = "N/A"
            row["Precision"] = "N/A"
            row["Recall"] = "N/A"
            row["F1"] = "N/A"
            row["AUC"] = "N/A"
        rows.append(row)

    return pd.DataFrame(rows)
