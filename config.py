# config.py

# Finnhub news categories to scan. [web:3]
FINNHUB_NEWS_CATEGORIES = ["general"]

# How many items to pull per category per poll. [web:3]
MAX_NEWS_PER_CATEGORY = 50

# Max age of news to consider (minutes).
MAX_NEWS_AGE_MINUTES = 480  # last 8h

# Only keep English news if Finnhub provides lang. [web:3]
ONLY_ENGLISH = True

# Small set of tickers for /company-news (high-priority names). [web:80][web:3]
COMPANY_NEWS_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "TSLA", "NVDA", "JPM", "XOM", "NFLX",
]

# Poll interval in seconds.
POLL_INTERVAL_SECONDS = 60

# Max alerts per poll to avoid spam.
MAX_ALERTS_PER_POLL = 15
