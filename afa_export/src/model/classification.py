"""
=============================================================================
 模組名稱：classification
 檔案說明：將回歸預測結果轉換為「是否跌破成本線」的二元分類，
          並計算分類指標（Accuracy、Precision、Recall、F1、AUC-ROC）。

          分類定義：
            label = 1  → 價格低於成本/公斤（賠錢）
            label = 0  → 價格高於或等於成本/公斤（安全）

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def price_to_binary(prices: np.ndarray, cost_per_kg: float) -> np.ndarray:
    """
    將價格序列轉為二元標籤：1=跌破成本線（賠錢）, 0=安全。

    Parameters
    ----------
    prices : np.ndarray
        價格陣列
    cost_per_kg : float
        每公斤成本（損益平衡線）

    Returns
    -------
    np.ndarray
        二元標籤陣列
    """
    return (np.asarray(prices) < cost_per_kg).astype(int)


def compute_classification_metrics(
    y_actual: np.ndarray,
    y_predicted: np.ndarray,
    cost_per_kg: float,
) -> dict:
    """
    以成本線為基準，將回歸預測轉為分類並計算指標。

    Parameters
    ----------
    y_actual : np.ndarray
        實際價格陣列
    y_predicted : np.ndarray
        模型預測價格陣列
    cost_per_kg : float
        每公斤成本

    Returns
    -------
    dict
        含 accuracy, precision, recall, f1, auc_roc, confusion_matrix,
        cost_per_kg, positive_label_meaning
    """
    actual = np.asarray(y_actual)
    predicted = np.asarray(y_predicted)

    y_true = price_to_binary(actual, cost_per_kg)
    y_pred = price_to_binary(predicted, cost_per_kg)

    n_positive = int(y_true.sum())
    n_negative = int((1 - y_true).sum())

    # 若測試期間無跌破事件（無正類），分類指標無意義
    if n_positive == 0:
        logger.info(
            "分類評估 (成本線=%.2f): 測試期間無跌破事件，分類指標不適用",
            cost_per_kg,
        )
        return {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "auc_roc": "N/A",
            "confusion_matrix": None,
            "cost_per_kg": cost_per_kg,
            "positive_label_meaning": "跌破成本線（賠錢）",
            "n_positive_actual": n_positive,
            "n_negative_actual": n_negative,
            "note": "測試期間無跌破成本線事件，分類指標不適用",
        }

    # 若只有一個類別，AUC 無法計算
    unique_true = np.unique(y_true)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # AUC-ROC：用預測價格距離成本線的距離作為連續分數
    # 越低於成本線，分數越高（越可能是 positive=跌破）
    y_score = cost_per_kg - predicted  # 正值=預測低於成本線
    if len(unique_true) >= 2:
        auc = roc_auc_score(y_true, y_score)
    else:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    result = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auc_roc": round(auc, 4) if not np.isnan(auc) else "N/A",
        "confusion_matrix": cm.tolist(),
        "cost_per_kg": cost_per_kg,
        "positive_label_meaning": "跌破成本線（賠錢）",
        "n_positive_actual": n_positive,
        "n_negative_actual": n_negative,
    }

    logger.info(
        "分類評估 (成本線=%.2f): Acc=%.4f, Prec=%.4f, Rec=%.4f, F1=%.4f, AUC=%s",
        cost_per_kg, acc, prec, rec, f1, result["auc_roc"],
    )
    return result
