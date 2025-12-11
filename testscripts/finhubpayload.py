# test_finnhub_news_payload.py

import os
from datetime import datetime, timedelta
from dotenv import load_dotenv
import requests

load_dotenv()

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"  # [web:3][web:4]


def test_market_news():
    params = {
        "category": "general",
        "token": FINNHUB_API_KEY,
    }
    url = f"{FINNHUB_BASE_URL}/news"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    print(f"[INFO] Got {len(data)} items from /news")
    for i, item in enumerate(data[:5], start=1):  # show first 5
        print(f"\n=== ITEM {i} ===")
        for k in sorted(item.keys()):
            print(f"{k}: {item[k]!r}")


def test_company_news(symbol: str):
    today = datetime.utcnow().date()
    from_date = (today - timedelta(days=3)).strftime("%Y-%m-%d")
    to_date = today.strftime("%Y-%m-%d")

    params = {
        "symbol": symbol,
        "from": from_date,
        "to": to_date,
        "token": FINNHUB_API_KEY,
    }
    url = f"{FINNHUB_BASE_URL}/company-news"  # [web:80]
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    print(f"[INFO] Got {len(data)} items from /company-news for {symbol}")
    for i, item in enumerate(data[:5], start=1):
        print(f"\n=== COMPANY ITEM {i} ===")
        for k in sorted(item.keys()):
            print(f"{k}: {item[k]!r}")


if __name__ == "__main__":
    if not FINNHUB_API_KEY:
        raise SystemExit("FINNHUB_API_KEY not set in .env")

    print("=== Testing /news (general) ===")
    test_market_news()

    print("\n\n=== Testing /company-news for AAPL ===")
    test_company_news("AAPL")
