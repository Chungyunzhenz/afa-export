"""
=============================================================================
 模組名稱：config
 檔案說明：全域設定檔，定義 API 端點網址、作物名稱對照表（甘藍、蘿蔔、
          大白菜、文心蘭）、預設日期範圍、請求間隔、SSL 驗證開關、
          資料目錄路徑函式，以及三色燈號警示門檻值。

 專案：台灣農糧產銷情勢預測系統
=============================================================================
"""
from datetime import datetime, timedelta
from pathlib import Path

# === API 端點 ===
# 農產品交易行情資料
FARM_TRANS_API = "https://data.moa.gov.tw/Service/OpenData/FromM/FarmTransData.aspx"
# 鄉鎮作物種植面積調查資料
TOWN_CROP_API = "https://data.moa.gov.tw/Service/OpenData/FromM/TownCropData.aspx"
# 農產品產地價格資料
TAP_DATA_API = "https://data.moa.gov.tw/Service/OpenData/FromM/TAPData.aspx"
# 農產品生產成本資料
COST_DATA_API = "https://data.moa.gov.tw/Service/OpenData/TransService.aspx"
# 成本資料集識別碼
COST_DATA_UNIT_ID = "lowkVAjACbtM"

# === 作物對照表 ===
# 將統一作物名稱對應至交易行情名稱、調查名稱、作物代碼與成本名稱
CROPS = {
    "甘藍": {"transaction_name": "甘藍", "survey_name": "甘藍", "crop_code": "LA1", "cost_name": "裡作甘藍"},
    "蘿蔔": {"transaction_name": "蘿蔔", "survey_name": "蘿蔔", "crop_code": "LC1", "cost_name": "蘿蔔"},
    "大白菜": {"transaction_name": "包心白", "survey_name": "大白菜", "crop_code": "LA3", "cost_name": "裡作結球白菜"},
    "文心蘭": {"transaction_name": "文心蘭", "survey_name": "文心蘭", "crop_code": None, "cost_name": "文心蘭"},
}

# === 日期範圍 ===
# 預設抓取最近十年的歷史資料
DEFAULT_END_DATE = datetime.now()
DEFAULT_START_DATE = DEFAULT_END_DATE - timedelta(days=365 * 10)

# === Rate Limit ===
# 每次 API 請求之間的等待秒數，避免過於頻繁被擋
REQUEST_INTERVAL = 1.5  # 秒

# === SSL 驗證 ===
# data.moa.gov.tw 憑證缺少 Subject Key Identifier，需關閉驗證
VERIFY_SSL = False

# === 資料路徑 ===
# 專案根目錄
BASE_DIR = Path(__file__).parent
# 原始資料存放目錄
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
# 處理後資料存放目錄
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"


def raw_dir_for(crop: str) -> Path:
    """
    取得指定作物的原始資料目錄路徑。

    Parameters
    ----------
    crop : str
        作物名稱（如「甘藍」、「蘿蔔」）

    Returns
    -------
    Path
        該作物專屬的 raw 資料夾路徑
    """
    return RAW_DATA_DIR / crop


def processed_dir_for(crop: str) -> Path:
    """
    取得指定作物的處理後資料目錄路徑。

    Parameters
    ----------
    crop : str
        作物名稱（如「甘藍」、「蘿蔔」）

    Returns
    -------
    Path
        該作物專屬的 processed 資料夾路徑
    """
    return PROCESSED_DATA_DIR / crop

# === 預警閾值（三色燈號）===
# 各指標的綠燈與黃燈上限；超過黃燈上限即為紅燈
ALERT_THRESHOLDS = {
    "supply_index": {"green": 1.1, "yellow": 1.2},      # 當期產量 / 五年均量
    "price_drop_pct": {"green": 0.10, "yellow": 0.20},   # 較上月跌幅
    "area_growth_pct": {"green": 0.10, "yellow": 0.20},  # 較去年種植面積成長
}
