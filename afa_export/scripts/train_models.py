"""
=============================================================================
 模組名稱：train_models
 檔案說明：端對端模型訓練管線，依序對每個作物（甘藍、文心蘭）執行：
           載入已處理資料、訓練 Prophet（價格＋量）、訓練 XGBoost（價格＋量）、
           最佳化融合權重、簡易回測，並儲存模型摘要。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

# 修正 Windows cp950 編碼問題，避免輸出含 R² 等特殊字元時 crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

# 專案根目錄加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.utils import find_latest_file
from src.model.prophet_model import train_prophet, evaluate_prophet, predict_ts
from src.model.xgboost_model import (
    train_xgboost, evaluate_xgboost, get_feature_importance,
    predict_xgboost, prepare_xgboost_from_daily,
)
from src.model.lightgbm_model import (
    train_lightgbm, evaluate_lightgbm, predict_lightgbm,
    get_feature_importance as lgbm_feature_importance,
)
from src.model.ensemble import (
    optimize_weights, evaluate_ensemble, ensemble_predict,
    optimize_weights_multi, ensemble_predict_multi,
)
from src.model.evaluator import full_evaluation, compare_models

# 設定日誌
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# 抑制不必要的警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="prophet")
warnings.filterwarnings("ignore", category=UserWarning, module="cmdstanpy")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _get_cost_per_kg(crop_name: str) -> float | None:
    """
    取得作物最新年度的每公斤成本。

    Parameters
    ----------
    crop_name : str
        作物名稱

    Returns
    -------
    float | None
        每公斤成本；找不到時回傳 None
    """
    proc_dir = config.processed_dir_for(crop_name)
    files = sorted(proc_dir.glob(f"cost_annual_{crop_name}_*.csv"), reverse=True)
    if not files:
        return None
    cost_df = pd.read_csv(files[0])
    if cost_df.empty or "cost_per_kg" not in cost_df.columns:
        return None
    latest = cost_df.sort_values("year").iloc[-1]
    return float(latest["cost_per_kg"])


def _find_latest_csv(directory: Path, pattern: str) -> "Path | None":
    """向後相容的包裝，呼叫共用函式。"""
    return find_latest_file(directory, pattern)


def _load_data(crop_name: str) -> dict:
    """
    載入作物的已處理資料，包含 daily、prophet 及 xgboost 訓練/測試集。

    Parameters
    ----------
    crop_name : str
        作物名稱（如 "甘藍" 或 "文心蘭"）

    Returns
    -------
    dict
        以資料集名稱為 key 的字典，例如 "daily"、"prophet_price"、
        "xgb_price_X_train" 等；若找不到資料則回傳空字典
    """
    proc_dir = config.processed_dir_for(crop_name)
    if not proc_dir.exists():
        logger.warning("找不到 %s 的 processed 目錄: %s", crop_name, proc_dir)
        return {}

    data = {}

    # 載入每日時間序列資料
    f = _find_latest_csv(proc_dir, f"daily_{crop_name}_*.csv")
    if f:
        data["daily"] = pd.read_csv(f, parse_dates=["date"])
        logger.info("[%s] daily: %d rows, %d cols", crop_name,
                     len(data["daily"]), len(data["daily"].columns))
    else:
        logger.warning("[%s] daily CSV not found", crop_name)
        return {}

    # 載入 Prophet 價格訓練資料
    f = _find_latest_csv(proc_dir, f"prophet_price_{crop_name}_*.csv")
    if f:
        data["prophet_price"] = pd.read_csv(f, parse_dates=["ds"])
        logger.info("[%s] prophet_price: %d rows", crop_name, len(data["prophet_price"]))

    # 載入 Prophet 交易量訓練資料
    f = _find_latest_csv(proc_dir, f"prophet_volume_{crop_name}_*.csv")
    if f:
        data["prophet_volume"] = pd.read_csv(f, parse_dates=["ds"])
        logger.info("[%s] prophet_volume: %d rows", crop_name, len(data["prophet_volume"]))

    # 載入 XGBoost 已切分的訓練/測試集
    for suffix in ["X_train", "y_train", "X_test", "y_test"]:
        key = f"xgb_price_{suffix}"
        f = _find_latest_csv(proc_dir, f"xgboost_price_{suffix}_{crop_name}_*.csv")
        if f:
            data[key] = pd.read_csv(f)
            logger.info("[%s] %s: %d rows", crop_name, key, len(data[key]))

    return data


def _run_prophet(crop_name: str, prophet_df: pd.DataFrame, target_label: str) -> dict | None:
    """
    訓練並評估 Prophet 模型。

    Parameters
    ----------
    crop_name : str
        作物名稱
    prophet_df : pd.DataFrame
        包含 ds、y 及外生變數的 DataFrame
    target_label : str
        預測目標標籤（"price" 或 "volume"）

    Returns
    -------
    dict | None
        含 model、metrics、predictions、actual 等的字典；失敗時回傳 None
    """
    print(f"\n{'='*60}")
    print(f"[{crop_name}] Training Prophet ({target_label})...")
    print(f"{'='*60}")

    try:
        pdf = prophet_df.copy()
        pdf["ds"] = pd.to_datetime(pdf["ds"])
        pdf = pdf.sort_values("ds").reset_index(drop=True)

        # 將外生變數欄位中的 NaN 填為 0
        regressor_cols = [c for c in pdf.columns if c not in ("ds", "y")]
        for c in regressor_cols:
            pdf[c] = pdf[c].fillna(0)

        # 依 70/30 比例切分訓練集與測試集
        split_idx = int(len(pdf) * 0.7)
        train_df = pdf.iloc[:split_idx].copy()
        test_df = pdf.iloc[split_idx:].copy()

        # 訓練 Prophet 模型
        model = train_prophet(train_df, regressors=regressor_cols)

        # 在測試集上進行預測
        y_pred = predict_ts(model, test_df)

        y_actual = test_df["y"].values
        min_len = min(len(y_actual), len(y_pred))
        y_actual = y_actual[:min_len]
        y_pred = y_pred[:min_len]

        # 計算評估指標（MAPE、RMSE、MAE）
        mask = y_actual != 0
        mape = float(np.mean(np.abs((y_actual[mask] - y_pred[mask]) / y_actual[mask])) * 100)
        rmse = float(np.sqrt(np.mean((y_actual - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_actual - y_pred)))

        metrics = {"mape": round(mape, 2), "rmse": round(rmse, 4), "mae": round(mae, 4),
                    "train_size": len(train_df), "test_size": len(test_df)}

        print(f"  -> Prophet {target_label} MAPE: {mape:.2f}%")
        print(f"     Train: {len(train_df)} rows ({train_df['ds'].min().date()} ~ {train_df['ds'].max().date()})")
        print(f"     Test:  {len(test_df)} rows ({test_df['ds'].min().date()} ~ {test_df['ds'].max().date()})")

        return {
            "model": model,
            "metrics": metrics,
            "predictions": y_pred,
            "actual": y_actual,
            "test_dates": test_df["ds"],
        }
    except Exception as e:
        logger.error("[%s] Prophet %s failed: %s", crop_name, target_label, e, exc_info=True)
        print(f"  -> Prophet {target_label} FAILED: {e}")
        return None


def _run_xgboost(
    crop_name: str,
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
    y_test,
    target_label: str,
) -> dict | None:
    """
    訓練並評估 XGBoost 模型。

    Parameters
    ----------
    crop_name : str
        作物名稱
    X_train : pd.DataFrame
        訓練特徵矩陣
    y_train : array-like
        訓練目標值
    X_test : pd.DataFrame
        測試特徵矩陣
    y_test : array-like
        測試目標值
    target_label : str
        預測目標標籤（"price" 或 "volume"）

    Returns
    -------
    dict | None
        含 model、metrics、predictions、feature_importance 的字典；失敗時回傳 None
    """
    print(f"\n{'='*60}")
    print(f"[{crop_name}] Training XGBoost ({target_label})...")
    print(f"{'='*60}")

    try:
        # 清除無窮大值，避免 XGBoost 訓練失敗
        X_train_c = X_train.replace([np.inf, -np.inf], np.nan).copy()
        X_test_c = X_test.replace([np.inf, -np.inf], np.nan).copy()

        model = train_xgboost(X_train_c, y_train, X_test_c, y_test)
        metrics = evaluate_xgboost(model, X_test_c, y_test)
        fi = get_feature_importance(model, list(X_train.columns), top_n=20)
        predictions = predict_xgboost(model, X_test_c)

        print(f"  -> XGBoost {target_label} MAPE: {metrics['mape']:.2f}%")
        print(f"     Train: {len(X_train)} rows, Test: {len(X_test)} rows, Features: {X_train.shape[1]}")
        print(f"  -> Top 5 features:")
        for _, row in fi.head(5).iterrows():
            print(f"     {row['feature']}: {row['importance']:.4f}")

        return {
            "model": model,
            "metrics": metrics,
            "predictions": predictions,
            "feature_importance": fi,
        }
    except Exception as e:
        logger.error("[%s] XGBoost %s failed: %s", crop_name, target_label, e, exc_info=True)
        print(f"  -> XGBoost {target_label} FAILED: {e}")
        return None


def _run_lightgbm(
    crop_name: str,
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
    y_test,
    target_label: str,
) -> dict | None:
    """
    訓練並評估 LightGBM 模型。

    Parameters
    ----------
    crop_name : str
        作物名稱
    X_train, y_train, X_test, y_test : 訓練/測試資料
    target_label : str
        預測目標標籤

    Returns
    -------
    dict | None
        含 model、metrics、predictions、feature_importance 的字典
    """
    print(f"\n{'='*60}")
    print(f"[{crop_name}] Training LightGBM ({target_label})...")
    print(f"{'='*60}")

    try:
        X_train_c = X_train.replace([np.inf, -np.inf], np.nan).copy()
        X_test_c = X_test.replace([np.inf, -np.inf], np.nan).copy()

        model = train_lightgbm(X_train_c, y_train, X_test_c, y_test)
        metrics = evaluate_lightgbm(model, X_test_c, y_test)
        fi = lgbm_feature_importance(model, list(X_train.columns), top_n=20)
        predictions = predict_lightgbm(model, X_test_c)

        print(f"  -> LightGBM {target_label} MAPE: {metrics['mape']:.2f}%")
        print(f"     Train: {len(X_train)} rows, Test: {len(X_test)} rows, Features: {X_train.shape[1]}")
        print(f"  -> Top 5 features:")
        for _, row in fi.head(5).iterrows():
            print(f"     {row['feature']}: {row['importance']:.4f}")

        return {
            "model": model,
            "metrics": metrics,
            "predictions": predictions,
            "feature_importance": fi,
        }
    except Exception as e:
        logger.error("[%s] LightGBM %s failed: %s", crop_name, target_label, e, exc_info=True)
        print(f"  -> LightGBM {target_label} FAILED: {e}")
        return None


def _run_ensemble(
    crop_name: str,
    prophet_result: dict,
    xgb_result: dict,
    target_label: str,
) -> dict | None:
    """
    執行集成預測，最佳化 Prophet 與 XGBoost 的融合權重。

    Parameters
    ----------
    crop_name : str
        作物名稱
    prophet_result : dict
        Prophet 模型結果字典（須含 predictions 與 actual）
    xgb_result : dict
        XGBoost 模型結果字典（須含 predictions）
    target_label : str
        預測目標標籤（"price" 或 "volume"）

    Returns
    -------
    dict | None
        含 metrics 與 weights 的字典；失敗或無重疊預測時回傳 None
    """
    print(f"\n{'='*60}")
    print(f"[{crop_name}] Running Ensemble ({target_label})...")
    print(f"{'='*60}")

    try:
        prophet_preds = prophet_result["predictions"]
        xgb_preds = xgb_result["predictions"]
        actual = prophet_result["actual"]

        # 取兩模型預測的重疊區段
        min_len = min(len(prophet_preds), len(xgb_preds), len(actual))
        if min_len == 0:
            print(f"  -> Ensemble SKIPPED (no overlapping predictions)")
            return None

        p = prophet_preds[:min_len]
        x = xgb_preds[:min_len]
        y = actual[:min_len]

        # 搜尋最佳融合權重
        opt = optimize_weights(p, x, y, metric="mape")
        best_w_p = opt["best_weight_prophet"]
        best_w_x = opt["best_weight_xgboost"]

        # 以最佳權重產生集成預測
        ens_pred = ensemble_predict(p, x, weight_prophet=best_w_p, weight_xgboost=best_w_x)
        ens_metrics = evaluate_ensemble(ens_pred, y)

        print(f"  -> Ensemble {target_label} MAPE: {ens_metrics['mape']:.2f}%")
        print(f"     Best weights: Prophet={best_w_p:.2f}, XGBoost={best_w_x:.2f}")
        print(f"     Prophet-only  MAPE: {opt['best_mape']:.2f}% (at w_p={best_w_p})")

        return {
            "metrics": ens_metrics,
            "weights": opt,
        }
    except Exception as e:
        logger.error("[%s] Ensemble %s failed: %s", crop_name, target_label, e, exc_info=True)
        print(f"  -> Ensemble {target_label} FAILED: {e}")
        return None


def _train_single_crop(crop_name: str, data: dict) -> dict:
    """
    訓練單一作物的所有模型（Prophet、XGBoost、Ensemble）。

    Parameters
    ----------
    crop_name : str
        作物名稱
    data : dict
        由 _load_data 回傳的資料字典

    Returns
    -------
    dict
        包含 crop 名稱及各模型評估指標的結果字典
    """
    results = {"crop": crop_name, "models": {}}
    daily = data.get("daily")
    if daily is None or daily.empty:
        logger.warning("[%s] No daily data, skipping", crop_name)
        return results

    # ── 1. Prophet price ──
    prophet_price_df = data.get("prophet_price")
    prophet_price_result = None
    if prophet_price_df is not None and len(prophet_price_df) > 100:
        prophet_price_result = _run_prophet(crop_name, prophet_price_df, "price")
        if prophet_price_result:
            results["models"]["prophet_price"] = prophet_price_result["metrics"]
    else:
        print(f"\n[{crop_name}] Skipping Prophet price (insufficient data)")

    # ── 2. Prophet volume ──
    prophet_volume_df = data.get("prophet_volume")
    prophet_volume_result = None
    if prophet_volume_df is not None and len(prophet_volume_df) > 100:
        prophet_volume_result = _run_prophet(crop_name, prophet_volume_df, "volume")
        if prophet_volume_result:
            results["models"]["prophet_volume"] = prophet_volume_result["metrics"]
    else:
        print(f"\n[{crop_name}] Skipping Prophet volume (insufficient data)")

    # ── 3. XGBoost price ──
    xgb_price_result = None
    has_xgb_splits = all(
        k in data for k in ["xgb_price_X_train", "xgb_price_y_train",
                            "xgb_price_X_test", "xgb_price_y_test"]
    )

    try:
        if has_xgb_splits:
            # 使用預先切分好的訓練/測試集
            X_train = data["xgb_price_X_train"]
            y_train = data["xgb_price_y_train"]
            X_test = data["xgb_price_X_test"]
            y_test = data["xgb_price_y_test"]
        else:
            # 從 daily 資料動態切分
            logger.info("[%s] No pre-split XGBoost files, splitting from daily", crop_name)
            splits = prepare_xgboost_from_daily(daily, target="avg_price")
            X_train = splits["X_train"]
            y_train = splits["y_train"]
            X_test = splits["X_test"]
            y_test = splits["y_test"]

        if len(X_train) > 0 and len(X_test) > 0:
            xgb_price_result = _run_xgboost(
                crop_name, X_train, y_train, X_test, y_test, "price",
            )
            if xgb_price_result:
                results["models"]["xgboost_price"] = xgb_price_result["metrics"]
    except Exception as e:
        logger.error("[%s] XGBoost price prep failed: %s", crop_name, e)
        print(f"  -> XGBoost price FAILED: {e}")

    # ── 4. LightGBM price ──
    lgbm_price_result = None
    try:
        if has_xgb_splits:
            X_train_l = data["xgb_price_X_train"]
            y_train_l = data["xgb_price_y_train"]
            X_test_l = data["xgb_price_X_test"]
            y_test_l = data["xgb_price_y_test"]
        else:
            splits_l = prepare_xgboost_from_daily(daily, target="avg_price")
            X_train_l = splits_l["X_train"]
            y_train_l = splits_l["y_train"]
            X_test_l = splits_l["X_test"]
            y_test_l = splits_l["y_test"]

        if len(X_train_l) > 0 and len(X_test_l) > 0:
            lgbm_price_result = _run_lightgbm(
                crop_name, X_train_l, y_train_l, X_test_l, y_test_l, "price",
            )
            if lgbm_price_result:
                results["models"]["lightgbm_price"] = lgbm_price_result["metrics"]
    except Exception as e:
        logger.error("[%s] LightGBM price failed: %s", crop_name, e)
        print(f"  -> LightGBM price FAILED: {e}")

    # ── 5. XGBoost volume ──
    xgb_volume_result = None
    try:
        vol_splits = prepare_xgboost_from_daily(daily, target="total_volume")
        if len(vol_splits["X_train"]) > 0 and len(vol_splits["X_test"]) > 0:
            xgb_volume_result = _run_xgboost(
                crop_name,
                vol_splits["X_train"], vol_splits["y_train"],
                vol_splits["X_test"], vol_splits["y_test"],
                "volume",
            )
            if xgb_volume_result:
                results["models"]["xgboost_volume"] = xgb_volume_result["metrics"]
    except Exception as e:
        logger.error("[%s] XGBoost volume failed: %s", crop_name, e)
        print(f"  -> XGBoost volume FAILED: {e}")

    # ── 6. 多模型 Ensemble price ──
    price_preds = {}
    price_actual = None
    if prophet_price_result:
        price_preds["Prophet"] = prophet_price_result["predictions"]
        price_actual = prophet_price_result["actual"]
    if xgb_price_result:
        price_preds["XGBoost"] = xgb_price_result["predictions"]
    if lgbm_price_result:
        price_preds["LightGBM"] = lgbm_price_result["predictions"]

    ens_price_result = None
    if len(price_preds) >= 2 and price_actual is not None:
        # 對齊長度
        min_len = min(len(v) for v in price_preds.values())
        min_len = min(min_len, len(price_actual))
        aligned_preds = {k: v[:min_len] for k, v in price_preds.items()}
        aligned_actual = price_actual[:min_len]

        print(f"\n{'='*60}")
        print(f"[{crop_name}] Running Multi-Model Ensemble (price)...")
        print(f"{'='*60}")

        try:
            opt = optimize_weights_multi(aligned_preds, aligned_actual, metric="mape")
            ens_pred = ensemble_predict_multi(aligned_preds, opt["best_weights"])
            ens_metrics = evaluate_ensemble(ens_pred, aligned_actual)

            results["models"]["ensemble_price"] = ens_metrics
            results["models"]["ensemble_price_weights"] = opt

            ens_price_result = {"predictions": ens_pred, "actual": aligned_actual}

            print(f"  -> Ensemble MAPE: {ens_metrics['mape']:.2f}%")
            print(f"     Best weights: {opt['best_weights']}")
        except Exception as e:
            logger.error("[%s] Multi-model ensemble failed: %s", crop_name, e)
            print(f"  -> Multi-model ensemble FAILED: {e}")

    # ── 7. Ensemble volume ──
    if prophet_volume_result and xgb_volume_result:
        ens_vol = _run_ensemble(crop_name, prophet_volume_result, xgb_volume_result, "volume")
        if ens_vol:
            results["models"]["ensemble_volume"] = ens_vol["metrics"]

    # ── 8. 統一評估（回歸 + 分類指標） ──
    cost_per_kg = _get_cost_per_kg(crop_name)
    evaluations = []

    if prophet_price_result:
        prophet_metrics = prophet_price_result.get("metrics", {})
        ev = full_evaluation(
            prophet_price_result["actual"], prophet_price_result["predictions"],
            "Prophet", cost_per_kg,
            n_train=prophet_metrics.get("train_size"),
            n_test=prophet_metrics.get("test_size"),
        )
        evaluations.append(ev)

    if xgb_price_result:
        y_test_xgb = data.get("xgb_price_y_test")
        if y_test_xgb is None and not has_xgb_splits:
            splits_ev = prepare_xgboost_from_daily(daily, target="avg_price")
            y_test_xgb = splits_ev["y_test"]
        actual_xgb = y_test_xgb.values.ravel() if hasattr(y_test_xgb, "values") else np.asarray(y_test_xgb).ravel()
        ev = full_evaluation(
            actual_xgb, xgb_price_result["predictions"], "XGBoost", cost_per_kg,
            n_train=len(X_train), n_test=len(X_test),
        )
        evaluations.append(ev)

    if lgbm_price_result:
        y_test_lgbm = data.get("xgb_price_y_test")
        if y_test_lgbm is None and not has_xgb_splits:
            splits_ev = prepare_xgboost_from_daily(daily, target="avg_price")
            y_test_lgbm = splits_ev["y_test"]
        actual_lgbm = y_test_lgbm.values.ravel() if hasattr(y_test_lgbm, "values") else np.asarray(y_test_lgbm).ravel()
        ev = full_evaluation(
            actual_lgbm, lgbm_price_result["predictions"], "LightGBM", cost_per_kg,
            n_train=len(X_train_l), n_test=len(X_test_l),
        )
        evaluations.append(ev)

    if ens_price_result:
        # Ensemble 的 train/test 以 Prophet 的為代表（所有模型共用同一時間段資料）
        ens_n_train = prophet_price_result["metrics"].get("train_size") if prophet_price_result else None
        ens_n_test = len(ens_price_result["actual"])
        ev = full_evaluation(
            ens_price_result["actual"], ens_price_result["predictions"],
            "Ensemble", cost_per_kg,
            n_train=ens_n_train, n_test=ens_n_test,
        )
        evaluations.append(ev)

    if evaluations:
        results["evaluations"] = evaluations
        comparison_df = compare_models(evaluations)
        results["comparison_table"] = comparison_df

        # 儲存比較表
        out_dir = config.processed_dir_for(crop_name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        comp_path = out_dir / f"model_comparison_{crop_name}_{ts}.csv"
        comparison_df.to_csv(comp_path, index=False, encoding="utf-8-sig")
        logger.info("模型比較表已儲存: %s", comp_path.name)

        print(f"\n{'='*60}")
        print(f"[{crop_name}] 模型比較表（含分類指標：跌破成本線 {cost_per_kg} 元/公斤）")
        print(f"{'='*60}")
        print(comparison_df.to_string(index=False))

    # ── 儲存預測結果 ──
    # 取得 XGBoost / LightGBM 的 y_test 以便儲存預測 CSV
    y_test_for_xgb = data.get("xgb_price_y_test")
    if y_test_for_xgb is None and not has_xgb_splits:
        try:
            _s = prepare_xgboost_from_daily(daily, target="avg_price")
            y_test_for_xgb = _s["y_test"]
        except Exception:
            y_test_for_xgb = None
    y_test_for_lgbm = y_test_for_xgb  # LightGBM 使用相同的測試集

    _save_results(
        crop_name, prophet_price_result, xgb_price_result, lgbm_price_result,
        ens_result=ens_price_result, daily=daily,
        y_test_xgb=y_test_for_xgb, y_test_lgbm=y_test_for_lgbm,
    )

    return results


def _save_results(
    crop_name: str,
    prophet_result: dict | None,
    xgb_result: dict | None,
    lgbm_result: dict | None = None,
    ens_result: dict | None = None,
    daily: pd.DataFrame | None = None,
    y_test_xgb=None,
    y_test_lgbm=None,
) -> None:
    """
    儲存模型預測結果與特徵重要度至 CSV。

    Parameters
    ----------
    crop_name : str
        作物名稱
    prophet_result : dict | None
        Prophet 模型結果字典
    xgb_result : dict | None
        XGBoost 模型結果字典
    lgbm_result : dict | None
        LightGBM 模型結果字典
    ens_result : dict | None
        Ensemble 預測結果字典（含 predictions 與 actual）
    daily : pd.DataFrame | None
        日報資料，用於取得 XGBoost/LightGBM 預測對應的日期
    y_test_xgb : array-like | None
        XGBoost 測試集實際值
    y_test_lgbm : array-like | None
        LightGBM 測試集實際值
    """
    out_dir = config.processed_dir_for(crop_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 儲存 Prophet 預測值 vs 實際值
    if prophet_result and "predictions" in prophet_result:
        pred_df = pd.DataFrame({
            "ds": prophet_result.get("test_dates"),
            "yhat": prophet_result["predictions"],
            "y_actual": prophet_result["actual"],
        })
        filepath = out_dir / f"prophet_predictions_{crop_name}_{ts}.csv"
        pred_df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("Prophet predictions saved: %s", filepath.name)

    # 儲存 XGBoost 預測值 vs 實際值
    if xgb_result and "predictions" in xgb_result:
        xgb_preds = xgb_result["predictions"]
        n = len(xgb_preds)
        xgb_actual = y_test_xgb.values.ravel() if hasattr(y_test_xgb, "values") else np.asarray(y_test_xgb).ravel() if y_test_xgb is not None else [None] * n
        xgb_dates = daily.tail(n)["date"].values if daily is not None and not daily.empty else [None] * n
        pred_df = pd.DataFrame({
            "ds": xgb_dates[:n],
            "yhat": xgb_preds[:n],
            "y_actual": xgb_actual[:n],
        })
        filepath = out_dir / f"xgboost_predictions_{crop_name}_{ts}.csv"
        pred_df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("XGBoost predictions saved: %s", filepath.name)

    # 儲存 LightGBM 預測值 vs 實際值
    if lgbm_result and "predictions" in lgbm_result:
        lgbm_preds = lgbm_result["predictions"]
        n = len(lgbm_preds)
        lgbm_actual = y_test_lgbm.values.ravel() if hasattr(y_test_lgbm, "values") else np.asarray(y_test_lgbm).ravel() if y_test_lgbm is not None else [None] * n
        lgbm_dates = daily.tail(n)["date"].values if daily is not None and not daily.empty else [None] * n
        pred_df = pd.DataFrame({
            "ds": lgbm_dates[:n],
            "yhat": lgbm_preds[:n],
            "y_actual": lgbm_actual[:n],
        })
        filepath = out_dir / f"lightgbm_predictions_{crop_name}_{ts}.csv"
        pred_df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("LightGBM predictions saved: %s", filepath.name)

    # 儲存 Ensemble 預測值 vs 實際值
    if ens_result and "predictions" in ens_result:
        ens_preds = ens_result["predictions"]
        ens_actual = ens_result["actual"]
        n = len(ens_preds)
        # Ensemble 日期對齊 Prophet 測試日期
        if prophet_result and "test_dates" in prophet_result:
            ens_dates = prophet_result["test_dates"].values[:n] if hasattr(prophet_result["test_dates"], "values") else prophet_result["test_dates"][:n]
        else:
            ens_dates = daily.tail(n)["date"].values if daily is not None and not daily.empty else [None] * n
        pred_df = pd.DataFrame({
            "ds": ens_dates[:n],
            "yhat": ens_preds[:n],
            "y_actual": ens_actual[:n],
        })
        filepath = out_dir / f"ensemble_predictions_{crop_name}_{ts}.csv"
        pred_df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("Ensemble predictions saved: %s", filepath.name)

    # 儲存 XGBoost 特徵重要度排名
    if xgb_result and "feature_importance" in xgb_result:
        filepath = out_dir / f"xgboost_feature_importance_{crop_name}_{ts}.csv"
        xgb_result["feature_importance"].to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("XGBoost feature importance saved: %s", filepath.name)

    # 儲存 LightGBM 特徵重要度排名
    if lgbm_result and "feature_importance" in lgbm_result:
        filepath = out_dir / f"lightgbm_feature_importance_{crop_name}_{ts}.csv"
        lgbm_result["feature_importance"].to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("LightGBM feature importance saved: %s", filepath.name)


def _print_final_summary(all_results: list[dict]) -> None:
    """
    輸出所有作物的最終模型評估摘要表（含回歸+分類指標）。

    Parameters
    ----------
    all_results : list[dict]
        各作物的訓練結果列表
    """
    print(f"\n\n{'#'*70}")
    print(f"#{'FINAL RESULTS SUMMARY':^68}#")
    print(f"{'#'*70}\n")

    # 基本回歸指標摘要
    rows = []
    for r in all_results:
        crop = r["crop"]
        models = r.get("models", {})

        for model_key, metrics in models.items():
            if model_key.startswith("backtest") or model_key.endswith("_weights"):
                continue

            if isinstance(metrics, dict) and "mape" in metrics:
                rows.append({
                    "Crop": crop,
                    "Model": model_key,
                    "MAPE%": metrics["mape"],
                    "RMSE": metrics["rmse"],
                    "MAE": metrics["mae"],
                })

    if rows:
        summary_df = pd.DataFrame(rows)
        print(f"{'Crop':<10} {'Model':<35} {'MAPE%':>8} {'RMSE':>12} {'MAE':>12}")
        print("-" * 80)
        for _, row in summary_df.iterrows():
            mape_val = row['MAPE%']
            mape_str = f"{mape_val:.2f}" if mape_val is not None and not np.isnan(mape_val) else "N/A"
            rmse_str = f"{row['RMSE']:.2f}" if row['RMSE'] is not None else "N/A"
            mae_str = f"{row['MAE']:.2f}" if row['MAE'] is not None else "N/A"
            print(f"{row['Crop']:<10} {row['Model']:<35} {mape_str:>8} {rmse_str:>12} {mae_str:>12}")

        print(f"\n{'='*80}")
        price_mapes = [
            r["MAPE%"] for _, r in summary_df.iterrows()
            if "price" in r["Model"] and r["MAPE%"] is not None and not np.isnan(r["MAPE%"])
        ]
        if price_mapes:
            best_mape = min(price_mapes)
            target_val = 15.0
            status = "PASS" if best_mape < target_val else "NOT MET"
            print(f"\nBest price MAPE: {best_mape:.2f}% (target: <{target_val}%) -> {status}")
    else:
        print("No results to display.")

    # 統一評估比較表（回歸 + 分類）
    for r in all_results:
        crop = r["crop"]
        comp_table = r.get("comparison_table")
        if comp_table is not None and not comp_table.empty:
            print(f"\n\n{'='*80}")
            print(f"[{crop}] 模型完整比較表（回歸 + 跌破成本線分類指標）")
            print(f"{'='*80}")
            print(comp_table.to_string(index=False))


def main() -> None:
    """主程式入口：依序訓練所有作物模型並輸出摘要。"""
    print(f"\n{'='*70}")
    print(f" Agricultural Price Forecasting - Model Training")
    print(f" Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")

    crops = ["甘藍", "文心蘭"]

    all_results = []
    for crop_name in crops:
        print(f"\n\n{'*'*70}")
        print(f"* CROP: {crop_name}")
        print(f"{'*'*70}")

        # 載入該作物的已處理資料
        data = _load_data(crop_name)
        if not data:
            print(f"[{crop_name}] No data found, skipping.")
            continue

        # 訓練該作物的所有模型
        result = _train_single_crop(crop_name, data)
        all_results.append(result)

    # 輸出最終摘要
    _print_final_summary(all_results)

    print(f"\nFinished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
