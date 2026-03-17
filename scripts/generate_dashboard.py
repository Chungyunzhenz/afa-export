"""
=============================================================================
 模組名稱：generate_dashboard
 檔案說明：產生靜態 HTML 儀表板（使用 Plotly.js CDN），整合甘藍與文心蘭的
           產量、價格、預警燈號、特徵重要度、成本分析等資訊，
           輸出至 output/dashboard.html，雙擊即可在瀏覽器開啟。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# === 專案路徑 ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.alerts import (
    ALERT_LABELS,
    INDICATOR_NAMES,
    AlertLevel,
    evaluate_daily_alerts,
    get_latest_alert_status,
)
from src.utils import load_latest_csv

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# === 特徵名稱中文對照表 ===
FEATURE_NAME_MAP = {
    "avg_price_lag_1": "前日均價",
    "avg_price_lag_2": "前2日均價",
    "avg_price_lag_3": "前3日均價",
    "avg_price_lag_7": "前7日均價",
    "avg_price_lag_14": "前14日均價",
    "avg_price_lag_30": "前30日均價",
    "mid_price": "中間價",
    "high_price": "最高價",
    "low_price": "最低價",
    "avg_price_rolling_mean_7": "7日均價均值",
    "avg_price_rolling_mean_14": "14日均價均值",
    "avg_price_rolling_mean_30": "30日均價均值",
    "avg_price_rolling_std_7": "7日均價波動",
    "avg_price_rolling_std_14": "14日均價波動",
    "avg_price_rolling_std_30": "30日均價波動",
    "total_volume": "交易量",
    "total_volume_rolling_mean_7": "7日交易量均值",
    "total_volume_rolling_mean_14": "14日交易量均值",
    "total_volume_rolling_mean_30": "30日交易量均值",
    "total_volume_rolling_std_14": "14日交易量波動",
    "total_volume_lag_7": "前7日交易量",
    "total_volume_lag_14": "前14日交易量",
    "day_of_year": "年中天數",
    "tap_avg_price": "產銷履歷均價",
    "price_pct_change_1d": "日價格變動率",
    "price_pct_change_7d": "週價格變動率",
    "price_pct_change_30d": "月價格變動率",
    "price_volatility_7d": "7日價格波動率",
    "volume_price_ratio": "量價比",
    "supply_index": "供給指數",
    "price_drop_pct": "價格跌幅",
    "area_growth_pct": "面積成長",
    "is_monday": "週一",
    "sin_day_of_year": "年週期(sin)",
    "cos_month": "月週期(cos)",
    "month": "月份",
    "total_harvest_area": "收穫面積",
}


# ─────────────────────────────────────────────
# Section B: 載入最新 CSV（使用 src.utils 共用函式）
# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
# Section C: 載入作物資料
# ─────────────────────────────────────────────
def load_crop_data(crop: str) -> dict[str, pd.DataFrame]:
    """
    載入單一作物所需的所有 CSV 資料，包含 daily、town、cost、prophet 預測、
    特徵重要度、ROI 模擬與利潤預測。

    Parameters
    ----------
    crop : str
        作物名稱

    Returns
    -------
    dict[str, pd.DataFrame]
        以資料集名稱為 key 的字典
    """
    d = config.processed_dir_for(crop)
    data = {
        "daily": load_latest_csv(d, f"daily_{crop}_"),
        "town": load_latest_csv(d, f"town_crop_annual_{crop}_"),
        "cost": load_latest_csv(d, f"cost_annual_{crop}_"),
        "prophet": load_latest_csv(d, f"prophet_predictions_{crop}_"),
        "xgboost_pred": load_latest_csv(d, f"xgboost_predictions_{crop}_"),
        "lightgbm_pred": load_latest_csv(d, f"lightgbm_predictions_{crop}_"),
        "ensemble_pred": load_latest_csv(d, f"ensemble_predictions_{crop}_"),
        "feature_imp": load_latest_csv(d, f"xgboost_feature_importance_{crop}_"),
        "roi_sim": load_latest_csv(d, f"cost_analysis_roi_sim_{crop}_"),
        "profit_fc": load_latest_csv(d, f"cost_analysis_profit_forecast_{crop}_"),
        "model_comparison": load_latest_csv(d, f"model_comparison_{crop}_"),
    }
    # 日期欄位轉換為 datetime
    if not data["daily"].empty and "date" in data["daily"].columns:
        data["daily"]["date"] = pd.to_datetime(data["daily"]["date"])
    if not data["prophet"].empty and "ds" in data["prophet"].columns:
        data["prophet"]["ds"] = pd.to_datetime(data["prophet"]["ds"])
    for key in ("xgboost_pred", "lightgbm_pred", "ensemble_pred"):
        if not data[key].empty and "ds" in data[key].columns:
            data[key]["ds"] = pd.to_datetime(data[key]["ds"])
    return data


# ─────────────────────────────────────────────
# Section D: 指標計算函式
# ─────────────────────────────────────────────
def compute_production_metrics(data: dict) -> dict:
    """
    計算月度產量預測報告所需指標（Card 1）。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    dict
        含 production_ton、yoy_pct、avg5_pct、latest_year
    """
    town = data["town"]
    if town.empty or "total_production" not in town.columns:
        return {"production_ton": "N/A", "yoy_pct": "N/A", "avg5_pct": "N/A", "latest_year": "N/A"}

    town = town.sort_values("year")
    latest = town.iloc[-1]
    production_kg = latest["total_production"]
    production_ton = production_kg / 1000
    latest_year = int(latest["year"])

    # 計算年增率 (YoY)
    if len(town) >= 2:
        prev = town.iloc[-2]["total_production"]
        yoy_pct = ((production_kg - prev) / prev) * 100 if prev else 0
    else:
        yoy_pct = 0

    # 與近 5 年均值的比較
    if len(town) >= 6:
        avg5 = town.iloc[-6:-1]["total_production"].mean()
        avg5_pct = ((production_kg - avg5) / avg5) * 100 if avg5 else 0
    elif len(town) >= 2:
        avg5 = town.iloc[:-1]["total_production"].mean()
        avg5_pct = ((production_kg - avg5) / avg5) * 100 if avg5 else 0
    else:
        avg5_pct = 0

    # 避免 -0.0% 顯示（變化量極小時歸零）
    if abs(yoy_pct) < 0.05:
        yoy_pct = 0.0
    if abs(avg5_pct) < 0.05:
        avg5_pct = 0.0

    return {
        "production_ton": f"{production_ton:,.0f}",
        "yoy_pct": f"{yoy_pct:+.1f}",
        "avg5_pct": f"{avg5_pct:+.1f}",
        "latest_year": latest_year,
    }


def compute_price_weekly(data: dict) -> list[dict]:
    """
    計算近 4 週週均價（Card 2），取最近 28 個交易日。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    list[dict]
        每週一筆，含 label 與 price
    """
    daily = data["daily"]
    if daily.empty or "avg_price" not in daily.columns:
        return []

    # 取最近 28 個交易日
    recent = daily[daily["is_trading_day"] == True].tail(28).copy()  # noqa: E712
    if recent.empty:
        recent = daily.tail(28).copy()

    # 按 ISO 週分組計算均價
    recent["iso_week"] = recent["date"].dt.isocalendar().week.astype(int)
    recent["iso_year"] = recent["date"].dt.isocalendar().year.astype(int)
    grouped = recent.groupby(["iso_year", "iso_week"]).agg(
        avg_price=("avg_price", "mean"),
        start_date=("date", "min"),
    ).reset_index().sort_values(["iso_year", "iso_week"])

    weeks = []
    for _, row in grouped.tail(4).iterrows():
        label = f"W{int(row['iso_week'])}"
        weeks.append({"label": label, "price": round(float(row["avg_price"]), 2)})
    return weeks


def compute_alert_status(data: dict) -> dict:
    """
    計算產銷失衡燈號（Card 3）。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    dict
        含 overall_alert、indicators 等的預警狀態字典
    """
    daily = data["daily"]
    if daily.empty:
        return get_latest_alert_status(pd.DataFrame())

    # 確認是否有預警指標欄位
    required = ["supply_index", "price_drop_pct", "area_growth_pct"]
    has_indicators = any(c in daily.columns for c in required)
    if not has_indicators:
        return get_latest_alert_status(pd.DataFrame())

    evaluated = evaluate_daily_alerts(daily)
    return get_latest_alert_status(evaluated)


def compute_feature_importance(data: dict) -> list[dict]:
    """
    計算 XGBoost Top 3 特徵名稱與重要度百分比（Card 4）。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    list[dict]
        每個元素含 feature（中文名）、raw（原始名）、pct（佔比）、importance
    """
    fi = data["feature_imp"]
    if fi.empty:
        return []

    fi = fi.sort_values("importance", ascending=False).head(3)
    total = fi["importance"].sum()
    result = []
    for _, row in fi.iterrows():
        feat = row["feature"]
        cn = FEATURE_NAME_MAP.get(feat, feat)
        pct = (row["importance"] / total * 100) if total > 0 else 0
        result.append({"feature": cn, "raw": feat, "pct": round(pct, 1), "importance": round(float(row["importance"]), 4)})
    return result


def compute_cost_summary(data: dict) -> dict:
    """
    計算成本分析摘要（Card 5），包含 ROI、利潤率、成本/公斤、損益平衡燈號。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    dict
        含 roi_pct、profit_margin_pct、cost_per_kg、breakeven_alert、recent_avg_price
    """
    roi = data["roi_sim"]
    pf = data["profit_fc"]
    cost = data["cost"]

    result = {
        "roi_pct": "N/A",
        "profit_margin_pct": "N/A",
        "cost_per_kg": "N/A",
        "breakeven_alert": "green",
        "recent_avg_price": "N/A",
    }

    # 取 1 公頃 ROI 模擬結果
    if not roi.empty:
        row1 = roi[roi["planned_area_ha"] == 1.0]
        if not row1.empty:
            result["roi_pct"] = f"{row1.iloc[0]['roi_pct']:.1f}"
            result["recent_avg_price"] = f"{row1.iloc[0]['recent_avg_price']:.2f}"

    # 取最新年度每公斤成本
    if not cost.empty:
        latest_cost = cost.sort_values("year").iloc[-1]
        result["cost_per_kg"] = f"{latest_cost['cost_per_kg']:.2f}"

    # 取最新歷史年度利潤率
    if not pf.empty:
        hist = pf[pf["type"] == "歷史"]
        if not hist.empty:
            result["profit_margin_pct"] = f"{hist.iloc[-1]['profit_margin_pct']:.1f}"

    # 損益平衡判斷：比較近 30 日均價與最新成本
    daily = data["daily"]
    if not cost.empty and not daily.empty and "avg_price" in daily.columns:
        latest_cost_kg = cost.sort_values("year").iloc[-1]["cost_per_kg"]
        recent_price = daily.tail(30)["avg_price"].mean()
        margin = recent_price - latest_cost_kg
        if margin < 0:
            result["breakeven_alert"] = "red"
        elif margin < latest_cost_kg * 0.2:
            result["breakeven_alert"] = "yellow"
        else:
            result["breakeven_alert"] = "green"

    return result


# ─────────────────────────────────────────────
# Section E: Plotly JSON 圖表產生器
# ─────────────────────────────────────────────
def generate_price_bars_json(weeks: list[dict], cost_per_kg: str) -> str:
    """
    產生近 4 週週均價長條圖的 Plotly JSON（Card 2）。

    Parameters
    ----------
    weeks : list[dict]
        週均價資料
    cost_per_kg : str
        每公斤成本（用於繪製成本線）

    Returns
    -------
    str
        Plotly JSON 字串；無資料時回傳 "null"
    """
    if not weeks:
        return "null"

    labels = [w["label"] for w in weeks]
    prices = [w["price"] for w in weeks]

    try:
        cost_line = float(cost_per_kg)
    except (ValueError, TypeError):
        cost_line = None

    # 依據是否低於成本線決定長條顏色
    colors = []
    for p in prices:
        if cost_line is not None and p < cost_line:
            colors.append("#D94040")  # 紅色: 低於成本
        else:
            colors.append("#7BAD6D")  # 綠色: 高於成本

    traces = [
        {
            "type": "bar",
            "x": labels,
            "y": prices,
            "marker": {"color": colors},
            "text": [f"{p:.1f}" for p in prices],
            "textposition": "outside",
            "name": "週均價",
        }
    ]

    # 加入成本線（虛線）
    if cost_line is not None:
        traces.append({
            "type": "scatter",
            "x": [labels[0], labels[-1]],
            "y": [cost_line, cost_line],
            "mode": "lines",
            "line": {"color": "#D94040", "width": 2, "dash": "dash"},
            "name": f"成本線 ({cost_line:.2f})",
        })

    # 為最高柱子上方的文字標籤預留 15% 空間，避免截斷
    max_price = max(prices) if prices else 0
    y_ceiling = max_price * 1.15

    layout = {
        "margin": {"t": 30, "b": 40, "l": 50, "r": 20},
        "yaxis": {"title": "元/公斤", "range": [0, y_ceiling]},
        "showlegend": True,
        "legend": {"orientation": "h", "y": -0.2},
        "height": 260,
    }

    # 成本線遠低於柱子高度時，加 annotation 標注讓使用者能看到
    if cost_line is not None and max_price > 0 and cost_line < max_price * 0.15:
        layout["annotations"] = [{
            "x": labels[-1],
            "y": cost_line,
            "xref": "x",
            "yref": "y",
            "text": f"▲ 成本線 {cost_line:.2f}",
            "showarrow": False,
            "font": {"size": 10, "color": "#D94040"},
            "xanchor": "right",
            "yanchor": "bottom",
        }]

    return json.dumps({"data": traces, "layout": layout}, ensure_ascii=False)


def generate_price_trend_json(data: dict) -> tuple[str, str]:
    """
    產生歷史價格走勢圖的 Plotly JSON（Card 6），含近 180 天實際價格與模型預測線。

    Parameters
    ----------
    data : dict
        作物資料字典

    Returns
    -------
    tuple[str, str]
        (Plotly JSON 字串, 未顯示模型提示 HTML)；無資料時回傳 ("null", "")
    """
    daily = data["daily"]
    prophet = data["prophet"]

    if daily.empty:
        return "null", ""

    # 取近 180 天實際價格
    recent = daily.tail(180).copy()
    dates_actual = recent["date"].dt.strftime("%Y-%m-%d").tolist()
    prices_actual = recent["avg_price"].round(2).tolist()

    traces = [
        {
            "type": "scatter",
            "x": dates_actual,
            "y": prices_actual,
            "mode": "lines",
            "name": "實際價格",
            "line": {"color": "#E8752A", "width": 2},
        }
    ]

    # 疊加模型預測線（與近 180 天重疊的部分）
    min_date = recent["date"].min()
    max_date = recent["date"].max()

    model_traces = [
        ("prophet",      "Prophet 預測",   "#2F5233"),
        ("xgboost_pred", "XGBoost 預測",   "#1976D2"),
        ("lightgbm_pred","LightGBM 預測",  "#7B1FA2"),
        ("ensemble_pred","Ensemble 預測",  "#D32F2F"),
    ]

    skipped_models = []

    for key, label, color in model_traces:
        df = data.get(key, pd.DataFrame())
        if df is not None and not df.empty and "ds" in df.columns and "yhat" in df.columns:
            mask = (df["ds"] >= min_date) & (df["ds"] <= max_date)
            overlap = df[mask].copy()
            if not overlap.empty:
                dates_pred = overlap["ds"].dt.strftime("%Y-%m-%d").tolist()
                yhat = overlap["yhat"].round(2).tolist()
                traces.append({
                    "type": "scatter",
                    "x": dates_pred,
                    "y": yhat,
                    "mode": "lines",
                    "name": label,
                    "line": {"color": color, "width": 2, "dash": "dot"},
                })
            else:
                # 模型有資料但不在 180 天視窗內
                date_range = f'{df["ds"].min().strftime("%Y-%m-%d")} ~ {df["ds"].max().strftime("%Y-%m-%d")}'
                skipped_models.append(f"{label}（測試期間 {date_range}，不在近 180 天內）")

    layout = {
        "margin": {"t": 30, "b": 60, "l": 50, "r": 20},
        "xaxis": {"title": "日期"},
        "yaxis": {"title": "元/公斤"},
        "showlegend": True,
        "legend": {"orientation": "h", "y": -0.18, "font": {"size": 12}},
        "height": 380,
    }

    # 產生未顯示模型提示 HTML
    skipped_html = ""
    if skipped_models:
        items = "；".join(skipped_models)
        skipped_html = (
            f'<p style="font-size:11px;color:#999;margin-top:6px">'
            f'※ 未顯示於圖表的模型：{items}</p>'
        )

    return json.dumps({"data": traces, "layout": layout}, ensure_ascii=False), skipped_html


# ─────────────────────────────────────────────
# Section F: HTML 輔助函式
# ─────────────────────────────────────────────
def _alert_color(level: str) -> str:
    """
    回傳燈號對應的 CSS 顏色代碼。

    Parameters
    ----------
    level : str | AlertLevel
        燈號等級

    Returns
    -------
    str
        CSS 顏色碼（如 "#7BAD6D"）
    """
    mapping = {
        "green": "#7BAD6D",
        "yellow": "#F5A623",
        "red": "#D94040",
        "unknown": "#999999",
    }
    if isinstance(level, AlertLevel):
        level = level.value
    return mapping.get(str(level).lower(), "#999999")


def _alert_label(level) -> str:
    """
    回傳燈號的中文標籤。

    Parameters
    ----------
    level : str | AlertLevel
        燈號等級

    Returns
    -------
    str
        中文標籤（如 "正常"、"注意"、"警戒"）
    """
    if isinstance(level, AlertLevel):
        return ALERT_LABELS.get(level, "未知")
    mapping = {"green": "正常", "yellow": "注意", "red": "警戒", "unknown": "資料不足"}
    return mapping.get(str(level).lower(), "未知")


def _extreme_value_note(value_str) -> str:
    """若數值超過 100%，回傳花卉產業特性說明小字；否則回傳空字串。"""
    try:
        val = float(value_str)
    except (ValueError, TypeError):
        return ""
    if val > 100:
        return '<div style="font-size:10px;color:#888;margin-top:2px">花卉類作物售價遠高於生產成本，屬產業特性</div>'
    return ""


def _build_feature_bars_html(features: list[dict]) -> str:
    """
    產生特徵重要度水平長條 HTML 片段。

    Parameters
    ----------
    features : list[dict]
        特徵重要度資料列表

    Returns
    -------
    str
        HTML 字串
    """
    if not features:
        return "<p>無資料</p>"
    html = ""
    for f in features:
        html += f"""
        <div style="margin-bottom:10px">
          <div style="display:flex;justify-content:space-between;margin-bottom:2px">
            <span style="font-size:14px;font-weight:600">{f['feature']}</span>
            <span style="font-size:14px;color:#666">{f['pct']:.1f}%</span>
          </div>
          <div style="background:#e0e0e0;border-radius:4px;height:18px;overflow:hidden">
            <div style="background:#E8752A;height:100%;width:{f['pct']}%;border-radius:4px;min-width:2px"></div>
          </div>
        </div>"""
    return html


def _build_alert_detail_html(alert_status: dict) -> str:
    """
    產生燈號指標明細 HTML 片段。

    Parameters
    ----------
    alert_status : dict
        預警狀態字典

    Returns
    -------
    str
        HTML 字串
    """
    indicators = alert_status.get("indicators", {})
    if not indicators:
        return "<p>無資料</p>"
    html = '<div style="margin-top:12px">'
    for key, info in indicators.items():
        name = INDICATOR_NAMES.get(key, key)
        val = info.get("value")
        alert = info.get("alert", AlertLevel.UNKNOWN)
        color = _alert_color(alert)
        if val is not None:
            if key in ("price_drop_pct", "area_growth_pct"):
                val_str = f"{val:.1%}"
            else:
                val_str = f"{val:.2f}"
        else:
            val_str = "N/A"
        html += f"""
        <div style="display:flex;align-items:center;margin-bottom:6px">
          <span style="display:inline-block;width:12px;height:12px;border-radius:50%;
                       background:{color};margin-right:8px;flex-shrink:0"></span>
          <span style="font-size:13px">{name}：{val_str}</span>
        </div>"""
    html += "</div>"
    return html


def _build_model_comparison_html(data: dict) -> str:
    """
    產生模型比較表 HTML（回歸 + 分類指標），以表格呈現各模型的 MAPE、R² 等數值。

    Parameters
    ----------
    data : dict
        作物資料字典，須含 "model_comparison" 鍵

    Returns
    -------
    str
        HTML 表格字串；若無比較資料則回傳提示訊息
    """
    mc = data.get("model_comparison")
    if mc is None or mc.empty:
        return '<p style="color:#888">尚未產生模型比較資料，請先執行 train_models.py</p>'

    cols = list(mc.columns)

    # --- 找出每個指標欄位的最佳/最差值 ---
    lower_better = {"MAPE%", "RMSE", "MAE"}          # 越低越好
    higher_better = {"R²", "Accuracy"}                 # 越高越好
    skip_highlight = {"Precision", "Recall", "F1", "AUC",
                      "模型", "訓練筆數", "測試筆數"}   # 不做標示

    best_vals: dict[str, float] = {}
    worst_vals: dict[str, float] = {}
    for c in cols:
        if c in skip_highlight:
            continue
        numeric = pd.to_numeric(mc[c], errors="coerce").dropna()
        if numeric.empty:
            continue
        if c in lower_better:
            best_vals[c] = numeric.min()
            worst_vals[c] = numeric.max()
        elif c in higher_better:
            best_vals[c] = numeric.max()
            worst_vals[c] = numeric.min()

    GREEN = "background-color:#d4edda"
    RED = "background-color:#f8d7da"

    # --- 建表 ---
    html = '<div style="overflow-x:auto"><table class="comparison-table"><thead><tr>'
    for c in cols:
        html += f'<th>{c}</th>'
    html += '</tr></thead><tbody>'

    for _, row in mc.iterrows():
        html += '<tr>'
        for c in cols:
            val = row[c]
            style = ""
            if isinstance(val, float) and c not in skip_highlight:
                if c in best_vals and val == best_vals[c]:
                    style = f' style="{GREEN}"'
                elif c in worst_vals and val == worst_vals[c]:
                    style = f' style="{RED}"'
                # R² 負值額外標紅
                if c == "R²" and val < 0:
                    style = f' style="{RED};font-weight:600"'

            if isinstance(val, float):
                if pd.isna(val):
                    html += f'<td{style}>N/A</td>'
                elif c == "MAPE%":
                    html += f'<td{style}>{val:.2f}%</td>'
                elif c == "R²":
                    html += f'<td{style}>{val:.4f}</td>'
                else:
                    html += f'<td{style}>{val:.4f}</td>'
            else:
                html += f'<td>{val}</td>'
        html += '</tr>'

    html += '</tbody></table></div>'

    # --- 推薦模型總結 ---
    if "MAPE%" in mc.columns and "R²" in mc.columns:
        mape_col = pd.to_numeric(mc["MAPE%"], errors="coerce")
        r2_col = pd.to_numeric(mc["R²"], errors="coerce")
        if not mape_col.dropna().empty:
            best_idx = mape_col.idxmin()
            best_model = mc.loc[best_idx, "模型"] if "模型" in mc.columns else f"模型{best_idx}"
            best_mape = mape_col.loc[best_idx]
            best_r2 = r2_col.loc[best_idx] if not pd.isna(r2_col.loc[best_idx]) else 0
            html += (
                f'<p style="font-size:12px;color:#2F5233;margin-top:8px;font-weight:600">'
                f'★ 推薦模型：{best_model}'
                f'（MAPE 最低 {best_mape:.2f}%，R² = {best_r2:.4f}）'
                f'</p>'
            )

    # --- Prophet 高誤差警告 ---
    if "模型" in mc.columns and "MAPE%" in mc.columns:
        for _, row in mc.iterrows():
            model_name = str(row.get("模型", ""))
            mape_val = pd.to_numeric(row.get("MAPE%"), errors="coerce") if row.get("MAPE%") is not None else None
            if "Prophet" in model_name and mape_val is not None and not pd.isna(mape_val) and mape_val > 30:
                html += (
                    f'<p style="font-size:11px;color:#B8860B;margin-top:4px">'
                    f'⚠ {model_name} MAPE 達 {mape_val:.2f}%，'
                    f'因模型對此作物價格模式適配度較低，該結果僅供參考'
                    f'</p>'
                )

    return html


def _build_calculation_details_html(data: dict, cost_summary: dict) -> str:
    """
    產生計算過程說明 HTML（可展開的 details 區塊），涵蓋 ROI、利潤率、
    成本/公斤、損益平衡、產銷失衡燈號及模型評估指標的計算公式與數值。

    Parameters
    ----------
    data : dict
        作物資料字典，須含 "cost"、"roi_sim"、"daily" 等鍵
    cost_summary : dict
        由 compute_cost_summary() 回傳的成本摘要字典

    Returns
    -------
    str
        含多個 <details> 展開區塊的 HTML 字串
    """
    cost = data["cost"]
    roi = data["roi_sim"]
    daily = data["daily"]

    # 取得數值來源
    cost_per_kg = "N/A"
    cost_total = "N/A"
    avg_production = "N/A"
    cost_year = "N/A"
    if not cost.empty:
        latest = cost.sort_values("year").iloc[-1]
        cost_per_kg = f"{latest['cost_per_kg']:.2f}"
        cost_total = f"{latest.get('cost_total', 'N/A'):,.0f}" if pd.notna(latest.get('cost_total')) else "N/A"
        avg_production = f"{latest.get('avg_production', 'N/A'):,.0f}" if pd.notna(latest.get('avg_production')) else "N/A"
        cost_year = str(int(latest["year"]))

    recent_price = "N/A"
    if not daily.empty and "avg_price" in daily.columns:
        recent_price = f"{daily.tail(30)['avg_price'].mean():.2f}"

    roi_detail = ""
    if not roi.empty:
        row1 = roi[roi["planned_area_ha"] == 1.0]
        if not row1.empty:
            r = row1.iloc[0]

            def _fmt(val):
                try:
                    return f"{float(val):,.0f}"
                except (ValueError, TypeError):
                    return str(val)

            prod_val = _fmt(r.get('expected_production_kg', r.get('expected_production', r.get('production', 'N/A'))))
            rev_val = _fmt(r.get('expected_revenue', r.get('revenue', 'N/A')))
            cost_val = _fmt(r.get('expected_cost', r.get('total_cost', 'N/A')))
            roi_detail = f"""
            <li>產量 = {prod_val} 公斤（平均單位面積產量 × 1 公頃）</li>
            <li>預期收入 = {rev_val} 元（產量 × 近30日均價 {recent_price} 元/公斤）</li>
            <li>預期成本 = {cost_val} 元（產量 × 成本/公斤 {cost_per_kg} 元/公斤）</li>
            <li>ROI = (預期收入 - 預期成本) / 預期成本 × 100% = {cost_summary['roi_pct']}%</li>
            """

    html = f"""
    <details class="calc-details">
      <summary>ROI（投資報酬率）計算過程</summary>
      <div class="calc-content">
        <code>ROI = (預期收入 - 預期成本) / 預期成本 × 100%</code>
        <ul>{roi_detail if roi_detail else '<li>無資料</li>'}</ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>利潤率計算過程</summary>
      <div class="calc-content">
        <code>利潤率 = (售價 - 成本) / 成本 × 100%</code>
        <ul>
          <li>近30日均價（售價）= {recent_price} 元/公斤</li>
          <li>成本/公斤 = {cost_per_kg} 元/公斤（{cost_year}年資料）</li>
          <li>利潤率 = {cost_summary['profit_margin_pct']}%</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>成本/公斤計算過程</summary>
      <div class="calc-content">
        <code>成本/公斤 = 生產成本總計 / 平均產量</code>
        <ul>
          <li>生產成本總計 = {cost_total} 元/公頃（{cost_year}年）</li>
          <li>平均產量 = {avg_production} 公斤/公頃</li>
          <li>成本/公斤 = {cost_per_kg} 元/公斤</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>損益平衡判定邏輯</summary>
      <div class="calc-content">
        <code>margin = 近30日均價 - 成本/公斤</code>
        <ul>
          <li>margin &lt; 0 → 紅燈（虧損）</li>
          <li>0 ≤ margin &lt; 成本×20% → 黃燈（注意）</li>
          <li>margin ≥ 成本×20% → 綠燈（正常）</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>產銷失衡燈號計算</summary>
      <div class="calc-content">
        <ul>
          <li><b>供給指數</b> = 當年產量 / 近5年平均產量（≤1.1 綠, ≤1.2 黃, &gt;1.2 紅）</li>
          <li><b>價格跌幅</b> = 近30日價格下跌百分比（≤10% 綠, ≤20% 黃, &gt;20% 紅）</li>
          <li><b>面積成長</b> = 種植面積年增率（≤10% 綠, ≤20% 黃, &gt;20% 紅）</li>
          <li>任一指標為紅 → 整體為紅；否則取最嚴重等級</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>模型評估指標說明</summary>
      <div class="calc-content">
        <ul>
          <li><b>MAPE</b> = mean(|actual - pred| / actual) × 100%（平均絕對百分比誤差）</li>
          <li><b>RMSE</b> = √(mean((actual - pred)²))（均方根誤差，元/公斤）</li>
          <li><b>MAE</b> = mean(|actual - pred|)（平均絕對誤差，元/公斤）</li>
          <li><b>R²</b> = 1 - SS_res/SS_tot（決定係數，越接近1越好）</li>
          <li><b>分類指標</b>：將「預測價格是否低於成本線 {cost_per_kg} 元/公斤」轉為二元分類</li>
          <li><b>Precision</b> = 預警準確率（發出「跌破成本線」警告時的準確度）</li>
          <li><b>Recall</b> = 風險捕捉率（實際跌破成本線時，模型抓到的比例）</li>
          <li><b>AUC</b> = ROC曲線下面積（整體判別能力，0.5=隨機，1.0=完美）</li>
        </ul>
      </div>
    </details>
    """
    return html


def _estimate_fetch_time(crop: str, data: dict) -> dict:
    """
    根據實際抓取邏輯估算各 API 抓取時間（秒）。

    fetch_historical.py 的抓取方式：
    - FarmTransData / TAPData：按季度分批，每季至少 1 次 API 請求
    - TownCropData：按年抓取，每年 1 次請求
    - CostData：按年抓取，每年 1 次請求
    - 每次請求間隔 1.5 秒 + 網路延遲

    有 CropCode 的作物（如甘藍 LA1）伺服器端篩選，每季回傳少量資料；
    無 CropCode 的作物（如文心蘭）需全量下載後客戶端篩選，耗時遠高。

    Parameters
    ----------
    crop : str
        作物名稱
    data : dict
        作物資料字典，須含 "daily" 鍵以推算涵蓋年數

    Returns
    -------
    dict
        含 farm_sec、tap_sec、town_sec、cost_sec、crop_total 等估算秒數，
        以及 has_tap、has_crop_code、n_years、n_quarters 等描述資訊
    """
    daily = data["daily"]
    # 計算涵蓋年數與季度數
    n_years = 10  # 預設 10 年
    if not daily.empty and "date" in daily.columns:
        min_y = daily["date"].min().year
        max_y = daily["date"].max().year
        n_years = max(1, max_y - min_y + 1)
    n_quarters = n_years * 4

    crop_info = config.CROPS.get(crop, {})
    has_crop_code = crop_info.get("crop_code") is not None

    if has_crop_code:
        # 有 CropCode → 伺服器篩選，但 MOA API 回應慢（含延遲、解析、重試、限流）
        # 實測每季約 490 秒（~8 分鐘），兩支 API×48 季 ≈ 13 小時
        sec_per_quarter = 490
        farm_sec = n_quarters * sec_per_quarter
        tap_sec = n_quarters * sec_per_quarter  # TAP 也有 CropCode
        farm_note = "有 CropCode 伺服器篩選"
        tap_note = "有 CropCode 伺服器篩選"
    else:
        # 無 CropCode → API 回傳全部農產品，每季數十萬筆需多頁下載
        # 實測約 16.5 分鐘/季（50-100 頁 × 每頁含網路延遲）
        sec_per_quarter_slow = int(16.5 * 60)  # 16.5 分鐘/季
        farm_sec = n_quarters * sec_per_quarter_slow
        tap_sec = 0  # 文心蘭無 TAP 資料
        farm_note = "無 CropCode，需全量下載後篩選"
        tap_note = ""

    has_tap = tap_sec > 0

    # TownCropData / CostData：按年抓取，資料量小，不受 CropCode 影響
    sec_per_year = 5
    town_sec = n_years * sec_per_year
    cost_sec = n_years * sec_per_year

    crop_total = farm_sec + tap_sec + town_sec + cost_sec
    return {
        "farm_sec": farm_sec,
        "tap_sec": tap_sec,
        "town_sec": town_sec,
        "cost_sec": cost_sec,
        "has_tap": has_tap,
        "has_crop_code": has_crop_code,
        "farm_note": farm_note,
        "tap_note": tap_note,
        "n_years": n_years,
        "n_quarters": n_quarters,
        "crop_total": crop_total,
    }


def _fmt_time(seconds: int) -> str:
    """
    將秒數格式化為易讀的中文時間字串。

    Parameters
    ----------
    seconds : int
        秒數

    Returns
    -------
    str
        格式化後的字串，如 "2 分 12 秒" 或 "11 小時 0 分"
    """
    if seconds < 60:
        return f"{seconds} 秒"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{m} 分 {s} 秒" if s else f"{m} 分鐘"
    h, remainder = divmod(seconds, 3600)
    m = remainder // 60
    return f"{h} 小時 {m} 分" if m else f"{h} 小時"


def _build_data_source_html(crop: str, data: dict, total_all_crops_time: int = 0) -> str:
    """
    產生資料來源與抓取耗時說明 HTML，包含總資料量摘要表及各 API 估計耗時。

    Parameters
    ----------
    crop : str
        作物名稱
    data : dict
        作物資料字典
    total_all_crops_time : int
        全部作物合計估計抓取時間（秒），為 0 時不顯示合計列

    Returns
    -------
    str
        含資料來源表格與耗時資訊的 HTML 字串
    """
    daily = data["daily"]
    daily_count = len(daily) if not daily.empty else 0

    est = _estimate_fetch_time(crop, data)

    # 總資料量摘要
    date_range = ""
    if not daily.empty and "date" in daily.columns:
        date_range = f"{daily['date'].min().strftime('%Y-%m-%d')} ~ {daily['date'].max().strftime('%Y-%m-%d')}"

    # 計算特徵數量（排除 date, avg_price, is_trading_day）
    n_features = 0
    if not daily.empty:
        exclude = {"date", "avg_price", "is_trading_day"}
        n_features = len([c for c in daily.columns if c not in exclude and daily[c].dtype in ['float64', 'int64', 'int32', 'bool']])

    # 估計 train/test 筆數（70/30 split）
    n_train_est = int(daily_count * 0.7)
    n_test_est = daily_count - n_train_est

    # TAPData 顯示
    tap_row = ""
    if est["has_tap"]:
        tap_row = f"""
      <tr>
        <td>TAPData</td>
        <td>產銷履歷交易資料（按季分批，{est['n_quarters']} 季，{est['tap_note']}）</td>
        <td>~2,000 筆</td>
        <td>~{_fmt_time(est['tap_sec'])}</td>
      </tr>"""
    else:
        tap_row = """
      <tr>
        <td>TAPData</td>
        <td>產銷履歷交易資料</td>
        <td>無此資料來源</td>
        <td>—</td>
      </tr>"""

    html = f"""
    <div style="background:#f7f7f7;padding:14px;border-radius:8px;margin-bottom:16px">
      <div style="font-weight:700;font-size:15px;margin-bottom:8px;color:#2F5233">總資料量摘要</div>
      <table class="verify-table">
        <tr><td>每日交易資料總筆數</td><td><b>{daily_count:,}</b> 筆</td></tr>
        <tr><td>資料日期範圍</td><td>{date_range}</td></tr>
        <tr><td>特徵數量</td><td>{n_features} 個</td></tr>
        <tr><td>訓練/測試切分比例</td><td>70% / 30%（按時間順序）</td></tr>
        <tr><td>估計訓練筆數</td><td>~{n_train_est:,} 筆</td></tr>
        <tr><td>估計測試筆數</td><td>~{n_test_est:,} 筆</td></tr>
      </table>
      <p style="font-size:11px;color:#999;margin-top:4px">
        ※ 各模型實際使用筆數請見上方「模型評估比較」表中的「訓練筆數」「測試筆數」欄位。
      </p>
    </div>

    <table class="verify-table">
      <tr>
        <th style="background:#2F5233;color:#fff;padding:8px">API 資料來源</th>
        <th style="background:#2F5233;color:#fff;padding:8px">說明</th>
        <th style="background:#2F5233;color:#fff;padding:8px">估計筆數</th>
        <th style="background:#2F5233;color:#fff;padding:8px">估計耗時</th>
      </tr>
      <tr>
        <td>FarmTransData</td>
        <td>全國批發市場每日交易行情（按季分批，{est['n_quarters']} 季，{est['farm_note']}）</td>
        <td>{daily_count:,} 筆</td>
        <td>~{_fmt_time(est['farm_sec'])}</td>
      </tr>{tap_row}
      <tr>
        <td>TownCropData</td>
        <td>鄉鎮作物面積與產量調查（按年，{est['n_years']} 年）</td>
        <td>~100 筆/年 × {est['n_years']} 年</td>
        <td>~{_fmt_time(est['town_sec'])}</td>
      </tr>
      <tr>
        <td>CostData (TransService)</td>
        <td>生產成本調查（按年，{est['n_years']} 年）</td>
        <td>~50 筆</td>
        <td>~{_fmt_time(est['cost_sec'])}</td>
      </tr>
      <tr style="font-weight:bold;background:#f7f7f7">
        <td colspan="3">{crop} 總計估計抓取時間</td>
        <td>~{_fmt_time(est['crop_total'])}</td>
      </tr>
    </table>
    <p style="font-size:11px;color:#999;margin-top:6px">
      ※ 抓取時間受網路速度影響。每次 API 請求間隔 {config.REQUEST_INTERVAL} 秒，每頁 10,000 筆，
      失敗時指數退避重試（最多 3 次）。無 CropCode 的作物（如文心蘭）需全量下載所有農產品交易紀錄後
      客戶端篩選，耗時遠高於有 CropCode 伺服器端篩選的作物。
    </p>
    """

    if total_all_crops_time > 0:
        html += f"""
    <div style="margin-top:12px;padding:12px 16px;background:#2F5233;border-radius:8px;
                color:#fff;font-size:14px;font-weight:700;display:flex;justify-content:space-between;align-items:center">
      <span>全部作物合計估計抓取時間</span>
      <span style="font-size:18px">~{_fmt_time(total_all_crops_time)}</span>
    </div>
    """

    return html


def _build_verification_html(data: dict) -> str:
    """
    產生驗證報告資料摘要 HTML（僅供 docx 報告使用，不再顯示於 HTML 儀表板）。

    包含資料驗證（筆數、日期範圍、價格範圍）、模型驗證方法說明、
    成本驗證、計算驗證等四個可展開區塊。

    Parameters
    ----------
    data : dict
        作物資料字典，須含 "daily"、"prophet"、"cost" 等鍵

    Returns
    -------
    str
        含多個 <details> 展開區塊的 HTML 字串
    """
    daily = data["daily"]
    prophet = data["prophet"]
    cost = data["cost"]

    daily_count = len(daily) if not daily.empty else 0
    date_range = ""
    if not daily.empty and "date" in daily.columns:
        date_range = f"{daily['date'].min().strftime('%Y-%m-%d')} ~ {daily['date'].max().strftime('%Y-%m-%d')}"

    price_range = ""
    if not daily.empty and "avg_price" in daily.columns:
        price_range = f"{daily['avg_price'].min():.2f} ~ {daily['avg_price'].max():.2f} 元/公斤"

    prophet_count = len(prophet) if not prophet.empty else 0
    cost_years = ""
    if not cost.empty and "year" in cost.columns:
        cost_years = f"{int(cost['year'].min())} ~ {int(cost['year'].max())}（{len(cost)} 年）"

    html = f"""
    <details class="calc-details" open>
      <summary>1. 資料驗證</summary>
      <div class="calc-content">
        <table class="verify-table">
          <tr><td>每日交易資料筆數</td><td>{daily_count} 筆</td></tr>
          <tr><td>日期範圍</td><td>{date_range}</td></tr>
          <tr><td>價格範圍</td><td>{price_range}</td></tr>
          <tr><td>Prophet 預測筆數</td><td>{prophet_count} 筆</td></tr>
          <tr><td>成本資料年份</td><td>{cost_years}</td></tr>
        </table>
      </div>
    </details>

    <details class="calc-details">
      <summary>2. 模型驗證方法</summary>
      <div class="calc-content">
        <ul>
          <li>時序切分：70% 訓練 / 30% 測試（按時間順序，不打亂）</li>
          <li>XGBoost/LightGBM：TimeSeriesSplit 交叉驗證（5-fold）</li>
          <li>Prophet：配適訓練集後，在測試集上預測並計算誤差</li>
          <li>Ensemble：在測試集上最佳化各模型權重</li>
          <li>分類評估：以成本線為閾值，計算 Precision/Recall/AUC</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>3. 成本驗證</summary>
      <div class="calc-content">
        <ul>
          <li>成本資料來源：農業部農糧署 OpenData API（TransService.aspx）</li>
          <li>涵蓋項目：種苗費、肥料費、農藥費、人工費、機械/包工費</li>
          <li>驗證方式：與農委會年度農業統計年報數字交叉比對</li>
        </ul>
      </div>
    </details>

    <details class="calc-details">
      <summary>4. 計算驗證</summary>
      <div class="calc-content">
        <ul>
          <li>所有指標公式已在「計算過程」區塊中列出</li>
          <li>可抽取任意日期的 CSV 原始資料手動驗算</li>
          <li>驗算路徑：data/processed/[作物]/ → CSV 原始數值 → 公式 → 最終數字</li>
        </ul>
      </div>
    </details>
    """
    return html



# _build_agri_review_html 已移除，農業專業角度審查結果僅顯示於 docx 報告中。



def _build_action_text(alert_status: dict) -> str:
    """
    根據整體燈號給出建議行動文字。

    Parameters
    ----------
    alert_status : dict
        預警狀態字典

    Returns
    -------
    str
        建議行動中文描述
    """
    overall = alert_status.get("overall_alert", AlertLevel.UNKNOWN)
    if isinstance(overall, str):
        overall_val = overall
    else:
        overall_val = overall.value

    actions = {
        "green": "市場穩定，可依計畫進行產銷調配。",
        "yellow": "留意市場變化，建議提前規劃銷售通路。",
        "red": "產銷失衡風險升高，建議立即調節出貨量或尋求外銷管道。",
        "unknown": "資料不足，無法評估。",
    }
    return actions.get(overall_val, actions["unknown"])


def generate_crop_tab_html(crop: str, data: dict, tab_id: str, total_all_crops_time: int = 0) -> str:
    """
    產生單一作物 Tab 的完整 HTML 內容，包含所有卡片與圖表。

    Parameters
    ----------
    crop : str
        作物名稱
    data : dict
        作物資料字典
    tab_id : str
        Tab 的 HTML ID
    total_all_crops_time : int
        全部作物合計估計抓取時間（秒）

    Returns
    -------
    str
        完整的 Tab HTML 字串
    """
    # 計算所有指標
    prod = compute_production_metrics(data)
    weeks = compute_price_weekly(data)
    alert_status = compute_alert_status(data)
    features = compute_feature_importance(data)
    cost_summary = compute_cost_summary(data)

    # 成本線
    cost_per_kg = cost_summary["cost_per_kg"]

    # Plotly JSON
    price_bars_json = generate_price_bars_json(weeks, cost_per_kg)
    price_trend_json, skipped_models_html = generate_price_trend_json(data)

    # 整體預警燈號
    overall_alert = alert_status.get("overall_alert", AlertLevel.UNKNOWN)
    overall_color = _alert_color(overall_alert)
    overall_label = _alert_label(overall_alert)

    # 損益平衡燈號
    be_color = _alert_color(cost_summary["breakeven_alert"])
    be_label = _alert_label(cost_summary["breakeven_alert"])

    # 組裝 HTML 子元件
    feature_bars = _build_feature_bars_html(features)
    alert_detail = _build_alert_detail_html(alert_status)
    action_text = _build_action_text(alert_status)
    model_comparison_html = _build_model_comparison_html(data)
    calculation_details_html = _build_calculation_details_html(data, cost_summary)
    data_source_html = _build_data_source_html(crop, data, total_all_crops_time)
    # 近 4 週均價文字
    if weeks and len(weeks) >= 4:
        last4 = weeks[-4:]
        avg_4w = sum(w["price"] for w in last4) / len(last4)
        price_4w_text = f'{avg_4w:.1f} 元/公斤'
    elif weeks:
        avg_4w = sum(w["price"] for w in weeks) / len(weeks)
        price_4w_text = f'{avg_4w:.1f} 元/公斤'
    else:
        price_4w_text = "N/A"

    chart_bar_id = f"chart-bar-{tab_id}"
    chart_trend_id = f"chart-trend-{tab_id}"

    return f"""
    <div class="tab-content" id="tab-{tab_id}" style="display:none">

      <!-- Row 1: 兩張橘色卡片 -->
      <div class="card-row">
        <div class="card">
          <div class="card-header orange">月度產量預測報告</div>
          <div class="card-body">
            <div class="big-number">{prod['production_ton']}</div>
            <div class="big-unit">公噸（{prod['latest_year']} 年）</div>
            <div class="metrics-row">
              <div class="metric">
                <span class="metric-label">較去年</span>
                <span class="metric-value">{prod['yoy_pct']}%</span>
              </div>
              <div class="metric">
                <span class="metric-label">較5年均值</span>
                <span class="metric-value">{prod['avg5_pct']}%</span>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header orange">價格走勢預警</div>
          <div class="card-body">
            <div style="font-size:14px;color:#666;margin-bottom:4px">近 4 週均價：{price_4w_text}</div>
            <div id="{chart_bar_id}" class="plotly-chart"></div>
          </div>
        </div>
      </div>

      <!-- Row 2: 三張深綠卡片 -->
      <div class="card-row triple">
        <div class="card">
          <div class="card-header green">產銷失衡燈號</div>
          <div class="card-body" style="text-align:center">
            <div style="margin:12px 0">
              <span class="alert-circle" style="background:{overall_color}"></span>
            </div>
            <div style="font-size:20px;font-weight:700;color:{overall_color}">{overall_label}</div>
            {alert_detail}
            <div style="margin-top:12px;padding:8px;background:#f7f7f7;border-radius:6px;font-size:12px;color:#555">
              {action_text}
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header green">預測因子解釋</div>
          <div class="card-body">
            <p style="font-size:12px;color:#888;margin-bottom:10px">XGBoost Top 3 特徵</p>
            {feature_bars}
          </div>
        </div>

        <div class="card">
          <div class="card-header green">成本分析摘要</div>
          <div class="card-body">
            <div class="cost-grid">
              <div class="cost-item">
                <div class="cost-label">投資報酬率</div>
                <div class="cost-value">{cost_summary['roi_pct']}%</div>
                {_extreme_value_note(cost_summary['roi_pct'])}
              </div>
              <div class="cost-item">
                <div class="cost-label">利潤率</div>
                <div class="cost-value">{cost_summary['profit_margin_pct']}%</div>
                {_extreme_value_note(cost_summary['profit_margin_pct'])}
              </div>
              <div class="cost-item">
                <div class="cost-label">成本/公斤</div>
                <div class="cost-value">{cost_summary['cost_per_kg']} 元/公斤</div>
              </div>
              <div class="cost-item">
                <div class="cost-label">損益平衡</div>
                <div class="cost-value">
                  <span class="alert-dot" style="background:{be_color}"></span>
                  {be_label}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 3: 歷史價格走勢 -->
      <div class="card-row">
        <div class="card full-width">
          <div class="card-header green">歷史價格走勢（近 180 天）</div>
          <div class="card-body">
            <div id="{chart_trend_id}" class="plotly-chart" style="height:380px"></div>
            {skipped_models_html}
          </div>
        </div>
      </div>

      <!-- Row 4: 模型比較表 -->
      <div class="card-row">
        <div class="card full-width">
          <div class="card-header orange">模型評估比較（回歸指標 + 跌破成本線分類指標）</div>
          <div class="card-body">
            <p style="font-size:12px;color:#888;margin-bottom:4px">
              分類定義：價格 &lt; 成本/公斤 → 跌破成本線（賠錢）；Recall = 風險捕捉率，Precision = 預警準確率
            </p>
            <p style="font-size:11px;color:#999;margin-top:0;margin-bottom:10px">
              ※ 若測試期間無跌破成本線事件（所有實際價格均高於成本），則 Precision/Recall/F1 為 0.0000，此為數學定義結果，不代表模型無預警能力。需搭配包含跌破事件的歷史期間進行回測驗證。
            </p>
            {model_comparison_html}
          </div>
        </div>
      </div>

      <!-- Row 5: 計算過程 -->
      <div class="card-row">
        <div class="card full-width">
          <div class="card-header green">計算過程說明</div>
          <div class="card-body">
            {calculation_details_html}
          </div>
        </div>
      </div>

      <!-- Row 6: 資料來源與抓取耗時 -->
      <div class="card-row">
        <div class="card full-width">
          <div class="card-header green">資料來源與抓取耗時</div>
          <div class="card-body">
            {data_source_html}
          </div>
        </div>
      </div>

    </div>

    <script>
    (function() {{
      var barData = {price_bars_json};
      var trendData = {price_trend_json};
      if (barData) {{
        Plotly.newPlot("{chart_bar_id}", barData.data, barData.layout, {{responsive:true, displayModeBar:false}});
      }}
      if (trendData) {{
        Plotly.newPlot("{chart_trend_id}", trendData.data, trendData.layout, {{responsive:true, displayModeBar:false}});
      }}
    }})();
    </script>
    """


def generate_html(crops: list[str]) -> str:
    """
    產生完整的 HTML 頁面，包含所有作物的 Tab 與圖表。

    Parameters
    ----------
    crops : list[str]
        要顯示的作物名稱列表

    Returns
    -------
    str
        完整的 HTML 字串
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 載入各作物資料
    crop_data = {}
    for crop in crops:
        proc_dir = config.processed_dir_for(crop)
        if proc_dir.exists():
            crop_data[crop] = load_crop_data(crop)
        else:
            print(f"  [跳過] {crop}: 資料目錄不存在")

    if not crop_data:
        return "<html><body><h1>無作物資料</h1></body></html>"

    # 產生 Tab 切換按鈕
    tab_buttons = ""
    for i, crop in enumerate(crop_data):
        active = "active" if i == 0 else ""
        tab_buttons += f'<button class="tab-btn {active}" onclick="switchTab(\'{crop}\')">{crop}</button>\n'

    # 計算全部作物合計估計抓取時間
    total_all_crops_time = 0
    for crop, data in crop_data.items():
        est = _estimate_fetch_time(crop, data)
        total_all_crops_time += est["crop_total"]

    # 產生各作物 Tab 內容
    tab_contents = ""
    for i, (crop, data) in enumerate(crop_data.items()):
        tab_contents += generate_crop_tab_html(crop, data, crop, total_all_crops_time)

    # 組裝完整 HTML
    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>農糧生產情勢預測系統</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft JhengHei", sans-serif;
       background:#f0f2f5; color:#333; }}

.header {{
  background: linear-gradient(135deg, #2F5233 0%, #3d6b42 100%);
  color:#fff; padding:20px 32px; display:flex; align-items:center; justify-content:space-between;
}}
.header h1 {{ font-size:22px; font-weight:700; }}
.header .subtitle {{ font-size:13px; opacity:0.8; }}

.tab-bar {{
  background:#fff; padding:0 32px; border-bottom:2px solid #e0e0e0;
  display:flex; gap:0;
}}
.tab-btn {{
  padding:12px 28px; border:none; background:transparent; cursor:pointer;
  font-size:15px; font-weight:600; color:#666; border-bottom:3px solid transparent;
  transition: all 0.2s;
}}
.tab-btn:hover {{ color:#2F5233; }}
.tab-btn.active {{ color:#2F5233; border-bottom-color:#E8752A; }}

.container {{ max-width:1200px; margin:0 auto; padding:20px 16px; }}

.card-row {{ display:flex; gap:16px; margin-bottom:16px; }}
.card-row.triple {{ }}
.card {{ flex:1; background:#fff; border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.08);
         overflow:hidden; }}
.card.full-width {{ flex:1; }}

.card-header {{
  padding:12px 18px; font-size:15px; font-weight:700; color:#fff;
}}
.card-header.orange {{ background:#E8752A; }}
.card-header.green {{ background:#2F5233; }}

.card-body {{ padding:18px; }}

.big-number {{ font-size:36px; font-weight:800; color:#2F5233; }}
.big-unit {{ font-size:13px; color:#888; margin-top:2px; }}

.metrics-row {{ display:flex; gap:24px; margin-top:16px; }}
.metric {{ }}
.metric-label {{ font-size:12px; color:#888; display:block; }}
.metric-value {{ font-size:18px; font-weight:700; color:#E8752A; }}

.alert-circle {{
  display:inline-block; width:50px; height:50px; border-radius:50%;
  box-shadow: 0 0 12px rgba(0,0,0,0.15);
}}
.alert-dot {{
  display:inline-block; width:14px; height:14px; border-radius:50%;
  vertical-align:middle; margin-right:4px;
}}

.cost-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.cost-item {{ }}
.cost-label {{ font-size:12px; color:#888; margin-bottom:2px; }}
.cost-value {{ font-size:18px; font-weight:700; color:#2F5233; }}

.plotly-chart {{ width:100%; min-height:240px; }}

.comparison-table {{
  width:100%; border-collapse:collapse; font-size:13px;
}}
.comparison-table th {{
  background:#2F5233; color:#fff; padding:8px 10px; text-align:center;
  font-weight:600; white-space:nowrap;
}}
.comparison-table td {{
  padding:7px 10px; text-align:center; border-bottom:1px solid #e0e0e0;
}}
.comparison-table tr:hover {{ background:#f5f5f5; }}
.comparison-table td:first-child {{ text-align:left; font-weight:600; }}

.calc-details {{
  margin-bottom:10px; border:1px solid #e0e0e0; border-radius:6px;
  overflow:hidden;
}}
.calc-details summary {{
  padding:10px 14px; cursor:pointer; font-weight:600; font-size:14px;
  background:#f7f7f7; color:#333;
}}
.calc-details summary:hover {{ background:#eee; }}
.calc-content {{
  padding:10px 14px; font-size:13px; line-height:1.7;
}}
.calc-content code {{
  display:block; background:#f0f0f0; padding:8px 12px; border-radius:4px;
  margin-bottom:8px; font-size:13px; color:#2F5233; font-weight:600;
}}
.calc-content ul {{ padding-left:20px; }}
.calc-content li {{ margin-bottom:3px; }}

.verify-table {{
  width:100%; border-collapse:collapse; font-size:13px;
}}
.verify-table td {{
  padding:6px 10px; border-bottom:1px solid #eee;
}}
.verify-table td:first-child {{
  font-weight:600; color:#555; width:40%;
}}

@media (max-width: 900px) {{
  .card-row {{ flex-direction:column; }}
  .card-row.triple {{ flex-direction:column; }}
}}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>農糧生產情勢預測系統</h1>
    <div class="subtitle">Agricultural Production Forecast Dashboard</div>
  </div>
  <div style="text-align:right">
    <div style="font-size:13px;opacity:0.8">更新時間</div>
    <div style="font-size:15px;font-weight:600">{now_str}</div>
  </div>
</div>

<div class="tab-bar">
  {tab_buttons}
</div>

<div class="container">
  {tab_contents}
</div>

<script>
function switchTab(crop) {{
  // 隱藏所有 tab-content
  document.querySelectorAll('.tab-content').forEach(function(el) {{
    el.style.display = 'none';
  }});
  // 取消所有 tab-btn active
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    btn.classList.remove('active');
  }});
  // 顯示選中的 tab
  var target = document.getElementById('tab-' + crop);
  if (target) {{
    target.style.display = 'block';
    // 觸發 Plotly resize 以正確顯示圖表
    target.querySelectorAll('.plotly-chart').forEach(function(chart) {{
      try {{ Plotly.Plots.resize(chart); }} catch(e) {{}}
    }});
  }}
  // 啟用對應按鈕
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    if (btn.textContent.trim() === crop) btn.classList.add('active');
  }});
}}

// 初始化：顯示第一個 tab
(function() {{
  var first = document.querySelector('.tab-content');
  if (first) {{
    first.style.display = 'block';
    first.querySelectorAll('.plotly-chart').forEach(function(chart) {{
      try {{ Plotly.Plots.resize(chart); }} catch(e) {{}}
    }});
  }}
}})();
</script>

</body>
</html>"""
    return html


# ─────────────────────────────────────────────
# Section G: 主程式
# ─────────────────────────────────────────────
def main() -> None:
    """主程式：載入所有作物資料並產生 dashboard.html。"""
    print("=" * 60)
    print("  農糧生產情勢預測系統 — 儀表板產生器")
    print("=" * 60)

    crops = ["甘藍", "文心蘭"]
    html = generate_html(crops)

    out_path = OUTPUT_DIR / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"\n  已產生: {out_path}")
    print(f"  檔案大小: {out_path.stat().st_size / 1024:.1f} KB")
    print(f"\n  請在瀏覽器中開啟 {out_path} 檢視儀表板。")


if __name__ == "__main__":
    main()
