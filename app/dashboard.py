"""
=============================================================================
 模組名稱：dashboard（主儀表板）
 檔案說明：Streamlit 主儀表板頁面，負責載入處理後的農產品資料，並以互動式
          介面呈現預警燈號橫幅（綠／黃／紅三色）、KPI 卡片（最新價格、
          交易量、市場數）以及價格與交易量雙軸圖表。資料載入設有快取機制
          （TTL 600 秒），避免重複讀取檔案。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 確保專案根目錄在 sys.path，以便匯入專案模組
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from src.alerts import (
    ALERT_LABELS,
    INDICATOR_NAMES,
    AlertLevel,
    evaluate_daily_alerts,
    get_latest_alert_status,
)

# === 燈號顏色對應（AlertLevel → emoji 圖示）===
ALERT_COLORS = {
    AlertLevel.GREEN: "🟢",
    AlertLevel.YELLOW: "🟡",
    AlertLevel.RED: "🔴",
    AlertLevel.UNKNOWN: "🔘",
}


# === 資料載入 ===

@st.cache_data(ttl=600)
def load_processed_data(crop: str = "甘藍") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    從 data/processed/ 載入指定作物最新的處理後資料。

    使用 Streamlit 快取（TTL 600 秒）減少重複 I/O。
    會依檔名排序取最新版本的 CSV 檔。

    Parameters
    ----------
    crop : str
        作物名稱，預設為「甘藍」。

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (daily_df, town_crop_annual_df)，分別為每日交易資料與
        鄉鎮年度農情調查資料。若找不到檔案則回傳空 DataFrame。
    """
    processed_dir = config.processed_dir_for(crop)

    # 找最新的 daily CSV（依檔名反向排序取第一筆）
    daily_files = sorted(processed_dir.glob(f"daily_{crop}_*.csv"), reverse=True) if processed_dir.exists() else []
    if daily_files:
        daily_df = pd.read_csv(daily_files[0], parse_dates=["date"])
    else:
        daily_df = pd.DataFrame()

    # 找最新的 town_crop_annual CSV
    town_files = sorted(processed_dir.glob(f"town_crop_annual_{crop}_*.csv"), reverse=True) if processed_dir.exists() else []
    if town_files:
        town_df = pd.read_csv(town_files[0])
    else:
        town_df = pd.DataFrame()

    return daily_df, town_df


# === 渲染元件 ===

def render_alert_banner(alert_status: dict) -> None:
    """
    渲染預警燈號橫幅，顯示整體警示等級與各項指標燈號。

    橫幅包含整體預警狀態標題，以及三欄式指標卡片，
    每個指標顯示數值與對應的燈號圖示。

    Parameters
    ----------
    alert_status : dict
        由 get_latest_alert_status() 回傳的警示狀態字典，
        包含 'overall_alert' 與 'indicators' 兩個鍵。

    Returns
    -------
    None
        直接透過 Streamlit 渲染至頁面。
    """
    # 取得整體預警等級及對應圖示與標籤
    overall = alert_status["overall_alert"]
    icon = ALERT_COLORS[overall]
    label = ALERT_LABELS[overall]

    st.markdown(f"### 預警狀態：{icon} {label}")

    # 以三欄方式逐一顯示各指標的燈號與數值
    cols = st.columns(3)
    for i, (indicator, info) in enumerate(alert_status["indicators"].items()):
        name = INDICATOR_NAMES[indicator]
        alert_icon = ALERT_COLORS[info["alert"]]

        # 依指標類型決定數值格式（百分比或小數）
        if info["value"] is not None:
            if indicator in ("price_drop_pct", "area_growth_pct"):
                val_str = f"{info['value']:.1%}"
            else:
                val_str = f"{info['value']:.2f}"
        else:
            val_str = "N/A"

        with cols[i]:
            st.metric(label=f"{alert_icon} {name}", value=val_str)
            if info["alert"] == AlertLevel.UNKNOWN:
                st.caption("需累積歷史資料")


def render_kpi_cards(df: pd.DataFrame) -> None:
    """
    渲染 KPI 卡片，顯示最新交易日的關鍵績效指標。

    包含：均價、最高價、交易量（公噸）、市場數。

    Parameters
    ----------
    df : pd.DataFrame
        每日交易資料 DataFrame，需包含 is_trading_day、avg_price、
        high_price、total_volume、market_count 等欄位。

    Returns
    -------
    None
        直接透過 Streamlit 渲染至頁面。
    """
    if df.empty:
        st.warning("無交易資料可顯示")
        return

    # 取最新交易日（is_trading_day == True 的最後一筆）
    trading_days = df[df["is_trading_day"] == True]  # noqa: E712
    if trading_days.empty:
        latest = df.iloc[-1]
    else:
        latest = trading_days.iloc[-1]

    # 以四欄排列顯示各 KPI 指標
    cols = st.columns(4)

    with cols[0]:
        val = latest.get("avg_price")
        st.metric("均價 (元/公斤)", f"{val:.2f}" if pd.notna(val) else "N/A")

    with cols[1]:
        val = latest.get("high_price")
        st.metric("最高價 (元/公斤)", f"{val:.1f}" if pd.notna(val) else "N/A")

    with cols[2]:
        val = latest.get("total_volume")
        if pd.notna(val):
            # 原始單位為公斤，除以 1000 轉換為公噸
            st.metric("交易量 (公噸)", f"{val / 1000:.1f}")
        else:
            st.metric("交易量 (公噸)", "N/A")

    with cols[3]:
        val = latest.get("market_count")
        st.metric("市場數", f"{int(val)}" if pd.notna(val) else "N/A")


def render_price_volume_chart(df: pd.DataFrame) -> None:
    """
    渲染價格與交易量雙軸圖表。

    左 Y 軸為均價折線，右 Y 軸為交易量長條圖（僅交易日顯示）。

    Parameters
    ----------
    df : pd.DataFrame
        每日交易資料 DataFrame，需包含 date、is_trading_day、
        total_volume、avg_price 等欄位。

    Returns
    -------
    None
        直接透過 Streamlit 渲染至頁面。
    """
    if df.empty:
        st.info("無資料可繪製圖表")
        return

    # 建立雙 Y 軸子圖
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # 交易量長條圖（只在交易日顯示，單位轉換為公噸）
    trading = df[df["is_trading_day"] == True]  # noqa: E712
    fig.add_trace(
        go.Bar(
            x=trading["date"],
            y=trading["total_volume"] / 1000,
            name="交易量 (公噸)",
            marker_color="rgba(55, 128, 191, 0.4)",
        ),
        secondary_y=True,
    )

    # 均價折線圖
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["avg_price"],
            name="均價 (元/公斤)",
            line=dict(color="#EF553B", width=2),
            mode="lines+markers",
            marker=dict(size=4),
        ),
        secondary_y=False,
    )

    # 圖表樣式設定
    fig.update_layout(
        title="價格與交易量趨勢",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
    )
    fig.update_xaxes(title_text="日期")
    fig.update_yaxes(title_text="均價 (元/公斤)", secondary_y=False)
    fig.update_yaxes(title_text="交易量 (公噸)", secondary_y=True)

    st.plotly_chart(fig, use_container_width=True)


# === 主程式 ===

def main() -> None:
    """
    Streamlit 主頁面入口，組合所有儀表板元件。

    流程：設定頁面 → 載入資料 → 顯示預警燈號 → 顯示 KPI 卡片
    → 顯示價格交易量圖表 → 預告預測功能。

    Returns
    -------
    None
    """
    st.set_page_config(
        page_title="農糧生產情勢預測系統",
        page_icon="🌾",
        layout="wide",
    )

    st.title("農糧生產情勢預測系統 — 甘藍（甘藍）")

    # 載入處理後的每日交易資料與鄉鎮年度資料
    daily_df, town_df = load_processed_data("甘藍")

    if daily_df.empty:
        st.error("找不到處理後的資料，請先執行資料抓取與清洗管線。")
        st.stop()

    # 顯示資料涵蓋的日期範圍
    min_date = daily_df["date"].min().strftime("%Y-%m-%d")
    max_date = daily_df["date"].max().strftime("%Y-%m-%d")
    st.caption(f"資料範圍：{min_date} ~ {max_date}")

    st.divider()

    # 計算並顯示預警燈號橫幅
    daily_with_alerts = evaluate_daily_alerts(daily_df)
    alert_status = get_latest_alert_status(daily_with_alerts)
    render_alert_banner(alert_status)

    st.divider()

    # 顯示最新交易日的 KPI 卡片
    render_kpi_cards(daily_df)

    st.divider()

    # 顯示價格與交易量雙軸圖表
    render_price_volume_chart(daily_df)

    # 預測功能開發中提示
    st.divider()
    st.info("⚠️ 預測功能（模型開發中，即將上線）")


if __name__ == "__main__":
    main()
