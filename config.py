# config.py

# Finnhub general news categories to scan. [web:1][web:3]
FINNHUB_NEWS_CATEGORIES = ["general"]

# Maximum number of general news items per category per scan.
MAX_NEWS_PER_CATEGORY = 100

# Maximum age of news in minutes.
MAX_NEWS_AGE_MINUTES = 1440*5  # last 24 hours

# Only keep English news when Finnhub provides a language code.
ONLY_ENGLISH = True

# Subset of your Fortune 500 list you actually care about scanning with /company-news.
# Keep this modest (e.g., 20–50 names) to avoid hitting Finnhub rate limits. [web:80][web:3]
COMPANY_NEWS_TICKERS = [
    "SOUN", "BBAI", "CYN", "KITT", "MBOT",
    "GFAI", "GXAI", "GSIT", "AXTI", "AISP",
    "INOD", "CALX", "FIVN", "CLSK", "JAMF",
    "OOMA", "PD", "RAMP", "SPT", "SONO",
    "KN", "QBTS", "MQ", "SIMO", "RR",
    "RZLV", "EGAN", "YRD", "QUBT", "IREN",
    "AI", "PATH", "PLTR", "IONQ", "SMCI",
    "UPST", "VERI", "STEM", "NXT", "RUN",
    "CHPT", "INFA", "RXT", "TASK", "FRSH",
    "S", "CRWD", "DDOG", "DT", "NET",
    "MDB", "SNOW",
]

