"""
=============================================================================
 模組名稱：預警監控（Alert Monitoring Page）
 檔案說明：預警監控頁面，提供農產品價格與供需異常的即時監控功能。
          包含各指標時序圖（搭配綠／黃／紅門檻色帶）、警示等級歷史
          紀錄表格、整體燈號分布圓餅圖，以及最新警示狀態摘要。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# 確保專案根目錄在 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from app.dashboard import load_processed_data
from src.alerts import (
    ALERT_LABELS,
    INDICATOR_NAMES,
    AlertLevel,
    evaluate_daily_alerts,
)

# 燈號等級 → 圖表顯示顏色
_LEVEL_COLORS = {
    AlertLevel.GREEN: "#2ca02c",
    AlertLevel.YELLOW: "#ff7f0e",
    AlertLevel.RED: "#d62728",
    AlertLevel.UNKNOWN: "#7f7f7f",
}
# 燈號等級 → emoji 圖示（用於表格顯示）
_LEVEL_ICONS = {
    AlertLevel.GREEN: "🟢",
    AlertLevel.YELLOW: "🟡",
    AlertLevel.RED: "🔴",
    AlertLevel.UNKNOWN: "🔘",
}

# 頁面基本設定
st.set_page_config(page_title="預警監控", page_icon="⚠️", layout="wide")
st.title("⚠️ 預警監控")

# 載入資料並計算每日警示
daily_df, _ = load_processed_data("甘藍")

if daily_df.empty:
    st.error("找不到處理後的資料。")
    st.stop()

# 評估每日各指標的警示等級
daily_alerts = evaluate_daily_alerts(daily_df)

# --- 指標時序圖（含閾值色帶）---
# 針對每個預警指標繪製時序圖，背景以綠／黃／紅色帶標示安全、注意、警戒區域
st.subheader("指標時序圖")

thresholds = config.ALERT_THRESHOLDS

for indicator, name in INDICATOR_NAMES.items():
    # 檢查該指標欄位是否存在
    if indicator not in daily_alerts.columns:
        st.info(f"{name}：無資料")
        continue

    series = daily_alerts[indicator]
    if series.isna().all():
        st.info(f"{name}：資料不足")
        continue

    # 取得該指標的門檻值，並計算 Y 軸上界
    thresh = thresholds[indicator]
    y_max = max(series.max() * 1.2, thresh["yellow"] * 1.3)

    fig = go.Figure()

    # 背景色帶：綠色安全區域（0 到 green 門檻）
    fig.add_hrect(y0=0, y1=thresh["green"],
                  fillcolor="rgba(44, 160, 44, 0.1)", line_width=0)
    # 背景色帶：黃色注意區域（green 到 yellow 門檻）
    fig.add_hrect(y0=thresh["green"], y1=thresh["yellow"],
                  fillcolor="rgba(255, 127, 14, 0.1)", line_width=0)
    # 背景色帶：紅色警戒區域（yellow 門檻以上）
    fig.add_hrect(y0=thresh["yellow"], y1=y_max,
                  fillcolor="rgba(214, 39, 40, 0.1)", line_width=0)

    # 門檻虛線
    fig.add_hline(y=thresh["green"], line_dash="dash", line_color="orange",
                  annotation_text=f"注意 ({thresh['green']})")
    fig.add_hline(y=thresh["yellow"], line_dash="dash", line_color="red",
                  annotation_text=f"警戒 ({thresh['yellow']})")

    # 指標數值折線
    fig.add_trace(go.Scatter(
        x=daily_alerts["date"], y=series,
        name=name, line=dict(color="#636EFA", width=2),
        mode="lines+markers", marker=dict(size=4),
    ))

    fig.update_layout(
        title=name, yaxis_title=name,
        hovermode="x unified", height=320,
        yaxis_range=[0, y_max],
    )
    st.plotly_chart(fig, use_container_width=True)

# --- 燈號歷史表格 ---
# 以表格形式呈現各日期的各指標燈號等級與整體燈號
st.subheader("燈號歷史")

# 警示欄位名稱 → 中文顯示名稱對應
alert_col_map = {
    "supply_alert": "供給指數",
    "price_alert": "價格跌幅",
    "area_alert": "面積成長",
    "overall_alert": "整體",
}

display_cols = ["date"] + list(alert_col_map.keys())
available = [c for c in display_cols if c in daily_alerts.columns]

if available:
    table_df = daily_alerts[available].copy()
    # 依日期降冪排列，最新紀錄在最上方
    table_df = table_df.sort_values("date", ascending=False)

    # 將 AlertLevel 轉換為燈號圖示 + 文字標籤的顯示格式
    for col in alert_col_map:
        if col in table_df.columns:
            table_df[col] = table_df[col].apply(
                lambda lv: f"{_LEVEL_ICONS.get(lv, '')} {ALERT_LABELS.get(lv, str(lv))}"
            )

    # 重新命名欄位為中文
    table_df = table_df.rename(columns={"date": "日期", **alert_col_map})
    table_df["日期"] = pd.to_datetime(table_df["日期"]).dt.strftime("%Y-%m-%d")

    st.dataframe(table_df, use_container_width=True, hide_index=True)

# --- 燈號次數分布 ---
# 以圓餅圖呈現整體燈號在所有日期中的出現比例
st.subheader("整體燈號分布")

if "overall_alert" in daily_alerts.columns:
    counts = daily_alerts["overall_alert"].value_counts()

    # 將 AlertLevel 轉換為對應的文字標籤與顏色
    labels = [ALERT_LABELS.get(lv, str(lv)) for lv in counts.index]
    colors = [_LEVEL_COLORS.get(lv, "#7f7f7f") for lv in counts.index]

    fig_pie = go.Figure(data=[go.Pie(
        labels=labels,
        values=counts.values,
        marker=dict(colors=colors),
        textinfo="label+value+percent",
    )])
    fig_pie.update_layout(height=350)
    st.plotly_chart(fig_pie, use_container_width=True)
