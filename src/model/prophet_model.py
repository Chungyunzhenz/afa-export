"""
=============================================================================
 模組名稱：prophet_model
 檔案說明：使用 Facebook Prophet 進行時間序列預測，支援年度/週季節性，
          可加入外部回歸變數。若 Prophet 不可用則備援使用 statsmodels
          的 Holt-Winters（ExponentialSmoothing）。
          包含訓練、評估（MAPE/RMSE/MAE）、預測函式。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 嘗試載入 Prophet；若失敗（例如 CmdStan 未安裝或版本不相容）則使用
# statsmodels ExponentialSmoothing 作為 fallback
# ---------------------------------------------------------------------------
_PROPHET_AVAILABLE = False
try:
    from prophet import Prophet

    # 快速煙霧測試 — Prophet 1.3 + Python 3.13 可能在此階段就失敗
    _test = Prophet.__init__  # noqa: F841
    _PROPHET_AVAILABLE = True
    logger.debug("Prophet backend available")
except Exception:
    logger.info("Prophet 無法載入，使用 statsmodels ExponentialSmoothing fallback")

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# Fallback: statsmodels Holt-Winters wrapper
# ============================================================

class _HoltWintersWrapper:
    """
    輕量 Holt-Winters 包裝，提供與 Prophet 類似的介面。

    當 Prophet 無法使用時，以此類別作為替代方案，
    支援加法趨勢與季節性的指數平滑模型。
    """

    def __init__(
        self,
        seasonal_periods: int = 365,
        trend: str = "add",
        seasonal: str = "add",
    ):
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.model_ = None
        self.fit_result_ = None
        self.train_ds_ = None
        self.train_y_ = None

    def fit(self, ds: np.ndarray, y: np.ndarray) -> "_HoltWintersWrapper":
        """
        訓練 Holt-Winters 模型。

        Parameters
        ----------
        ds : np.ndarray
            日期序列（用於紀錄，不直接參與模型訓練）
        y : np.ndarray
            目標值序列

        Returns
        -------
        _HoltWintersWrapper
            已訓練的模型自身（支援鏈式呼叫）
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                # 嘗試使用含季節性的完整模型
                self.model_ = ExponentialSmoothing(
                    y,
                    trend=self.trend,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods,
                    initialization_method="estimated",
                )
                self.fit_result_ = self.model_.fit(optimized=True)
            except Exception:
                # 若季節性模型失敗，降級為僅含趨勢的模型
                self.model_ = ExponentialSmoothing(
                    y,
                    trend=self.trend,
                    seasonal=None,
                    initialization_method="estimated",
                )
                self.fit_result_ = self.model_.fit(optimized=True)

        self.train_ds_ = ds
        self.train_y_ = y
        return self

    def predict(self, n_periods: int) -> np.ndarray:
        """
        向前預測指定期數。

        Parameters
        ----------
        n_periods : int
            預測期數

        Returns
        -------
        np.ndarray
            預測值陣列
        """
        if self.fit_result_ is None:
            raise RuntimeError("Model not fitted")
        return self.fit_result_.forecast(n_periods)

    def fitted_values(self) -> np.ndarray:
        """
        取得訓練期間的擬合值。

        Returns
        -------
        np.ndarray
            訓練期間的模型擬合值
        """
        if self.fit_result_ is None:
            raise RuntimeError("Model not fitted")
        return self.fit_result_.fittedvalues


# ============================================================
# Public API
# ============================================================

def train_prophet(
    df: pd.DataFrame,
    regressors: Optional[list[str]] = None,
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = False,
    changepoint_prior_scale: float = 0.05,
):
    """
    訓練時間序列模型。優先使用 Prophet；若不可用則自動切換至 Holt-Winters。

    Parameters
    ----------
    df : pd.DataFrame
        含 ds（日期）、y（目標值）欄位的 DataFrame
    regressors : list[str], optional
        額外回歸變數名稱列表（僅 Prophet 支援）
    yearly_seasonality : bool
        是否啟用年度季節性（預設 True）
    weekly_seasonality : bool
        是否啟用週季節性（預設 True）
    daily_seasonality : bool
        是否啟用日內季節性（預設 False）
    changepoint_prior_scale : float
        Prophet 變化點先驗尺度，控制趨勢靈活度（預設 0.05）

    Returns
    -------
    Prophet or _HoltWintersWrapper
        已訓練的模型（Prophet 或 Holt-Winters 備援模型）
    """
    pdf = df.copy()
    pdf["ds"] = pd.to_datetime(pdf["ds"])
    pdf = pdf.sort_values("ds").reset_index(drop=True)

    # 優先嘗試使用 Prophet 訓練
    if _PROPHET_AVAILABLE:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = Prophet(
                    yearly_seasonality=yearly_seasonality,
                    weekly_seasonality=weekly_seasonality,
                    daily_seasonality=daily_seasonality,
                    changepoint_prior_scale=changepoint_prior_scale,
                )
                # 加入外部回歸變數
                if regressors:
                    for reg in regressors:
                        if reg in pdf.columns:
                            model.add_regressor(reg)
                model.fit(pdf)
            logger.info("Prophet 模型訓練完成 (%d 筆)", len(pdf))
            return model
        except Exception as e:
            logger.warning("Prophet 訓練失敗 (%s)，切換至 Holt-Winters", e)

    # Fallback: 使用 Holt-Winters 指數平滑模型
    y = pdf["y"].values
    ds = pdf["ds"].values

    # 根據資料長度自動判斷合適的季節性週期
    n = len(y)
    if n >= 730:
        sp = 365        # 兩年以上資料 → 使用年季節性
    elif n >= 60:
        sp = 7          # 兩個月以上資料 → 使用週季節性
    else:
        sp = None        # 資料太短 → 不使用季節性

    hw = _HoltWintersWrapper(
        seasonal_periods=sp if sp else 7,
        seasonal="add" if sp and n >= 2 * sp else None,
    )
    hw.fit(ds, y)
    logger.info("Holt-Winters 模型訓練完成 (%d 筆, sp=%s)", n, sp)
    return hw


def predict_ts(
    model,
    df_or_periods,
    target_col: str = "y",
) -> np.ndarray:
    """
    使用已訓練的模型進行時間序列預測。

    根據模型類型（Prophet 或 Holt-Winters）自動選擇對應的預測方式。

    Parameters
    ----------
    model : Prophet or _HoltWintersWrapper
        train_prophet 回傳的已訓練模型
    df_or_periods : pd.DataFrame or int
        測試 DataFrame（需含 ds 欄位）或欲預測的期數（整數）
    target_col : str
        目標欄位名（用於對齊長度，預設 "y"）

    Returns
    -------
    np.ndarray
        預測值陣列
    """
    if isinstance(model, _HoltWintersWrapper):
        # Holt-Winters 僅需期數即可預測
        if isinstance(df_or_periods, int):
            return model.predict(df_or_periods)
        else:
            n = len(df_or_periods)
            return model.predict(n)
    else:
        # Prophet 預測路徑
        if isinstance(df_or_periods, int):
            future = model.make_future_dataframe(periods=df_or_periods, freq="D")
        else:
            future = df_or_periods[["ds"]].copy()
            # 將外部回歸變數填入 future DataFrame
            for reg in model.extra_regressors:
                if reg in df_or_periods.columns:
                    future[reg] = df_or_periods[reg].values
                else:
                    future[reg] = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = model.predict(future)
        return forecast["yhat"].values


def evaluate_prophet(
    model,
    df: pd.DataFrame,
    train_ratio: float = 0.7,
) -> dict:
    """
    評估時間序列模型的預測準確度（70/30 時間分割）。

    將資料依時間順序切分為訓練集與測試集，重新訓練模型後
    在測試集上計算 MAPE、RMSE、MAE 等指標。

    Parameters
    ----------
    model : Prophet or _HoltWintersWrapper
        train_prophet 回傳的模型（用於參數偵測，會重新訓練）
    df : pd.DataFrame
        完整資料集（需含 ds、y 欄位）
    train_ratio : float
        訓練集佔全部資料的比例（預設 0.7）

    Returns
    -------
    dict
        包含 mape, rmse, mae, train_size, test_size, model_type
    """
    pdf = df.copy()
    pdf["ds"] = pd.to_datetime(pdf["ds"])
    pdf = pdf.sort_values("ds").reset_index(drop=True)

    # 依時間順序切分訓練/測試集
    split_idx = int(len(pdf) * train_ratio)
    train_df = pdf.iloc[:split_idx].copy()
    test_df = pdf.iloc[split_idx:].copy()

    # 取得回歸變數列表（排除 ds 和 y 之外的所有欄位）
    reg_cols = [c for c in pdf.columns if c not in ("ds", "y")]

    # 用訓練集重新訓練模型
    eval_model = train_prophet(train_df, regressors=reg_cols)

    # 在測試集上進行預測
    if isinstance(eval_model, _HoltWintersWrapper):
        y_pred = eval_model.predict(len(test_df))
        model_type = "HoltWinters"
    else:
        # Prophet: 需要將測試集的回歸變數帶入
        future = test_df[["ds"]].copy()
        for reg in reg_cols:
            if reg in test_df.columns:
                future[reg] = test_df[reg].values
            else:
                future[reg] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = eval_model.predict(future)
        y_pred = forecast["yhat"].values
        model_type = "Prophet"

    # 計算評估指標
    y_actual = test_df["y"].values
    min_len = min(len(y_actual), len(y_pred))
    y_actual = y_actual[:min_len]
    y_pred = y_pred[:min_len]

    # 避免除以零：僅對非零實際值計算 MAPE
    mask = y_actual != 0
    mape = float(np.mean(np.abs((y_actual[mask] - y_pred[mask]) / y_actual[mask])) * 100)
    rmse = float(np.sqrt(np.mean((y_actual - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_actual - y_pred)))

    logger.info("%s 評估: MAPE=%.2f%%, RMSE=%.4f, MAE=%.4f", model_type, mape, rmse, mae)
    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "model_type": model_type,
    }
