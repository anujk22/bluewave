# config.py

FINNHUB_NEWS_CATEGORIES = ["general"]   # can add more categories later [web:1][web:3]
MAX_NEWS_PER_CATEGORY = 20             # per category per scan
MAX_NEWS_AGE_MINUTES = 960            # last 24 hours
ONLY_ENGLISH = True

# Small set of high-priority tickers for /company-news to keep Finnhub usage sane. [web:80][web:3]
COMPANY_NEWS_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "TSLA", "NVDA", "JPM", "XOM", "NFLX",
]
