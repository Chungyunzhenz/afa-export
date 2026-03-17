"""
=============================================================================
 模組名稱：backtester
 檔案說明：滑動視窗回測模組。將時間序列切成多個重疊的訓練/測試視窗，
          逐一訓練模型並評估（MAPE/RMSE/MAE），用來檢驗模型在不同
          時間區段的預測穩定性與泛化能力。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations
import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def sliding_window_backtest(
    df: pd.DataFrame,
    train_fn: Callable,
    predict_fn: Callable,
    min_train_size: int = 365,
    test_size: int = 30,
    step_size: int = 30,
    target_col: str = "y",
) -> pd.DataFrame:
    """
    以滑動視窗方式進行歷史回測。

    從 min_train_size 開始，每次向後移動 step_size 筆資料，
    以當前窗口前方的資料訓練模型，並在後方 test_size 筆資料上
    進行預測與評估。

    Parameters
    ----------
    df : pd.DataFrame
        時間序列 DataFrame（需含 ds 和 target_col 欄位）
    train_fn : Callable
        訓練函式，簽名為 fn(train_df) -> model
    predict_fn : Callable
        預測函式，簽名為 fn(model, test_df) -> predictions
    min_train_size : int
        最小訓練集大小（預設 365，即至少需一年資料）
    test_size : int
        每個測試視窗的大小（預設 30 筆）
    step_size : int
        滑動步長（預設 30 筆）
    target_col : str
        目標欄位名稱（預設 "y"）

    Returns
    -------
    pd.DataFrame
        每個視窗的評估結果，包含 window, train_start, train_end,
        test_start, test_end, mape, rmse, mae, train_size, test_size_actual
    """
    results = []
    window_id = 0
    start = min_train_size

    # 逐一滑動視窗，直到資料不足以構成完整的測試區間
    while start + test_size <= len(df):
        train_df = df.iloc[:start].copy()
        test_df = df.iloc[start:start + test_size].copy()

        try:
            # 訓練模型並預測
            model = train_fn(train_df)
            predictions = predict_fn(model, test_df)
            actual = test_df[target_col].values

            # 對齊預測值與實際值長度
            pred_arr = np.asarray(predictions).ravel()[:len(actual)]

            # 計算各項誤差指標
            mape = np.mean(np.abs((actual - pred_arr) / np.where(actual == 0, 1, actual))) * 100
            rmse = np.sqrt(np.mean((actual - pred_arr) ** 2))
            mae = np.mean(np.abs(actual - pred_arr))

            results.append({
                "window": window_id,
                "train_start": train_df["ds"].iloc[0] if "ds" in train_df.columns else window_id,
                "train_end": train_df["ds"].iloc[-1] if "ds" in train_df.columns else window_id,
                "test_start": test_df["ds"].iloc[0] if "ds" in test_df.columns else window_id,
                "test_end": test_df["ds"].iloc[-1] if "ds" in test_df.columns else window_id,
                "mape": round(mape, 2),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "train_size": len(train_df),
                "test_size_actual": len(test_df),
            })
        except Exception as e:
            # 記錄失敗的視窗但不中斷整體回測流程
            logger.warning("窗口 %d 回測失敗: %s", window_id, e)
            results.append({
                "window": window_id,
                "train_start": None, "train_end": None,
                "test_start": None, "test_end": None,
                "mape": None, "rmse": None, "mae": None,
                "train_size": len(train_df), "test_size_actual": len(test_df),
            })

        window_id += 1
        start += step_size

    # 彙整所有視窗結果並記錄統計摘要
    result_df = pd.DataFrame(results)
    if not result_df.empty:
        valid = result_df.dropna(subset=["mape"])
        if not valid.empty:
            logger.info(
                "回測完成: %d 窗口, 平均 MAPE=%.2f%%, RMSE=%.4f",
                len(valid), valid["mape"].mean(), valid["rmse"].mean(),
            )
    return result_df


def summarize_backtest(results: pd.DataFrame) -> dict:
    """
    彙總回測結果，計算各指標的統計摘要。

    Parameters
    ----------
    results : pd.DataFrame
        sliding_window_backtest 的輸出 DataFrame

    Returns
    -------
    dict
        包含 n_windows（有效視窗數）、avg_mape、std_mape、
        min_mape、max_mape、avg_rmse、std_rmse、avg_mae
    """
    # 僅統計成功完成的視窗
    valid = results.dropna(subset=["mape"])
    if valid.empty:
        return {
            "n_windows": 0, "avg_mape": None, "std_mape": None,
            "min_mape": None, "max_mape": None,
            "avg_rmse": None, "std_rmse": None, "avg_mae": None,
        }

    return {
        "n_windows": len(valid),
        "avg_mape": round(valid["mape"].mean(), 2),
        "std_mape": round(valid["mape"].std(), 2),
        "min_mape": round(valid["mape"].min(), 2),
        "max_mape": round(valid["mape"].max(), 2),
        "avg_rmse": round(valid["rmse"].mean(), 4),
        "std_rmse": round(valid["rmse"].std(), 4),
        "avg_mae": round(valid["mae"].mean(), 4),
    }
