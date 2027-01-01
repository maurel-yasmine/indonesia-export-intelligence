"""Central configuration for Kemlu Analytic Engineer trade pipeline."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
LOGS_DIR = BASE_DIR / "logs"
SQL_DIR = BASE_DIR / "sql"
DB_PATH = BASE_DIR / "data" / "trade_analytics.db"
SCHEMA_PATH = SQL_DIR / "schema.sql"

# UN Comtrade Public Preview API (no paid key required; 1 period/req, max 500 rows/req)
COMTRADE_PREVIEW_URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
COMTRADE_HS_REF_URL = "https://comtradeapi.un.org/files/v1/app/reference/HS.json"
DATA_SOURCE_NAME = "UN Comtrade API (v1/preview/C/A/HS)"

# Reporter & Partner M49 codes (UN Comtrade standard)
REPORTER_NAME = "Indonesia"
REPORTER_CODE = "360"

PARTNERS = {
    "China": "156",
    "Jepang": "392",
    "India": "699",
    "Amerika Serikat": "842",
    "Korea Selatan": "410",
}

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]

FLOW_MAP = {
    "X": "Export",
    "M": "Import",
}

# 35 strategic Indonesian HS 4-digit commodities across diverse export sectors
# (Exceeds minimum requirement of 30 identical HS4 codes across all 5 partners)
HS4_SECTORS = {
    # Energy & Fuels
    "2701": "Energy & Minerals",
    "2711": "Energy & Minerals",
    # Downstream Metals & Minerals (Hilirisasi)
    "7202": "Metals & Downstream",
    "7501": "Metals & Downstream",
    "7219": "Metals & Downstream",
    "2603": "Metals & Downstream",
    "7403": "Metals & Downstream",
    "7601": "Metals & Downstream",
    # Agro, Palm & Oleochemicals
    "1511": "Agro & Oleochemicals",
    "1513": "Agro & Oleochemicals",
    "3823": "Agro & Oleochemicals",
    "4001": "Agro & Oleochemicals",
    "0901": "Agro & Oleochemicals",
    "1804": "Agro & Oleochemicals",
    # Fisheries & Food
    "0306": "Fisheries & Food",
    "1604": "Fisheries & Food",
    # Forestry, Pulp & Paper
    "4703": "Forestry & Paper",
    "4802": "Forestry & Paper",
    "4412": "Forestry & Paper",
    # Chemicals & Fertilizers
    "2905": "Chemicals",
    "3102": "Chemicals",
    # Automotive & Rubber Products
    "8703": "Automotive & Mobility",
    "8708": "Automotive & Mobility",
    "4011": "Automotive & Mobility",
    # Electronics & Electrical Equipment
    "8544": "Electronics & Machinery",
    "8517": "Electronics & Machinery",
    "8504": "Electronics & Machinery",
    "8471": "Electronics & Machinery",
    "8541": "Electronics & Machinery",
    # Consumer Goods, Textiles, Footwear & Jewellery
    "6403": "Footwear & Apparel",
    "6404": "Footwear & Apparel",
    "6109": "Footwear & Apparel",
    "6203": "Footwear & Apparel",
    "9403": "Furniture & Lifestyle",
    "7113": "Furniture & Lifestyle",
}

HS4_CODES = list(HS4_SECTORS.keys())

# Acquisition resilience parameters
REQUEST_DELAY_SEC = 2.3      # Respect UN Comtrade public preview rate limit (~1 req / 2 sec)
MAX_RETRIES = 4
RETRY_BACKOFF_BASE = 2.5     # Exponential backoff base (seconds)
REQUEST_TIMEOUT_SEC = 30
