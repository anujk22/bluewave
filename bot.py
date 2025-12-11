import os
import time
import asyncio
import logging
import audioop  # keep imported/used so discord.py audio expectations are satisfied. [web:78]

from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Tuple

import pathlib
import csv
import requests
from dotenv import load_dotenv

import discord
from discord.ext import commands

from transformers import BertTokenizer, BertForSequenceClassification, pipeline  # [web:120][web:152][web:153][web:125]
from bs4 import BeautifulSoup  # [web:172][web:174][web:178]
import re

import config


# --------------------------------------------------------
# Logging
# --------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("bluewave_news_bot")


# --------------------------------------------------------
# Ensure audioop is actually used
# --------------------------------------------------------
def _ensure_audioop_loaded(sample: bytes = b"\x00\x01\x02\x03"):
    try:
        audioop.bias(sample, 1, 0)
    except Exception:
        pass


_ensure_audioop_loaded()


# --------------------------------------------------------
# Load environment (.env next to this file)
# --------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
NEWS_CHANNEL_ID_STR = os.getenv("NEWS_CHANNEL_ID")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # unused for now

try:
    NEWS_CHANNEL_ID = int(NEWS_CHANNEL_ID_STR) if NEWS_CHANNEL_ID_STR else 0
except ValueError:
    NEWS_CHANNEL_ID = 0

if not DISCORD_TOKEN or not NEWS_CHANNEL_ID or not FINNHUB_API_KEY:
    raise RuntimeError(
        "DISCORD_TOKEN, NEWS_CHANNEL_ID, and FINNHUB_API_KEY must be set in .env"
    )

FINNHUB_BASE_URL = "https://finnhub.io/api/v1"  # [web:3][web:4]

# Max number of posts per !scan_news
MAX_POSTS_PER_SCAN = 10


# --------------------------------------------------------
# Ticker whitelist loading (Fortune 500 or your universe)
# --------------------------------------------------------
WHITELIST_PATH = BASE_DIR / "tickers_whitelist.txt"

TICKER_WHITELIST: set[str] = set()
if WHITELIST_PATH.exists():
    with WHITELIST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            TICKER_WHITELIST.add(line.upper())
    logger.info("Loaded %d whitelisted tickers from %s", len(TICKER_WHITELIST), WHITELIST_PATH)
else:
    logger.warning("tickers_whitelist.txt not found; whitelist is empty. No items will match.")


# --------------------------------------------------------
# Simple CSV logger for backtesting
# --------------------------------------------------------
SIGNALS_CSV_PATH = BASE_DIR / "news_signals.csv"

def log_signal_to_csv(
    ts_utc: datetime,
    headline: str,
    tickers: List[str],
    fin_label: str,
    fin_score: float,
    impact_label: str,
    source: str,
    url: str,
):
    """
    Append each posted alert to a CSV so you can later backtest it
    against price data using a separate script. [web:3][web:80]
    """
    file_exists = SIGNALS_CSV_PATH.exists()
    with SIGNALS_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp_utc", "headline", "tickers",
                "finbert_label", "finbert_score",
                "impact_label", "source", "url"
            ])
        writer.writerow([
            ts_utc.isoformat(),
            headline,
            ",".join(tickers),
            fin_label,
            f"{fin_score:.4f}",
            impact_label,
            source,
            url
        ])


# --------------------------------------------------------
# Discord bot setup
# --------------------------------------------------------
intents = discord.Intents.default()
intents.message_content = True  # needed for commands. [web:78]

bot = commands.Bot(command_prefix="!", intents=intents)


# --------------------------------------------------------
# Utility: normalize ticker symbols
# --------------------------------------------------------
def normalize_symbol(sym: str) -> str:
    """
    Normalize a symbol string to match whitelist formatting.
    Here we just uppercase and strip spaces; adjust if your whitelist uses special formats.
    """
    return sym.strip().upper()


# --------------------------------------------------------
# Ticker extraction – Finnhub 'related' + $TICKER/(TICKER) + company-news symbol + whitelist
# --------------------------------------------------------

# Strict text patterns: $TICKER and (TICKER)
DOLLAR_TICKER_PATTERN = re.compile(r"\$([A-Z0-9\.]{1,6})\b")
PAREN_TICKER_PATTERN = re.compile(r"\(([A-Z0-9\.]{1,6})\)")


def extract_tickers_from_related(item: Dict[str, Any]) -> List[str]:
    """
    Use Finnhub 'related' tickers, intersected with whitelist.
    Finnhub may include symbols with dots or numbers; allow 1–6 chars of [A-Z0-9.]. [web:1][web:3]
    """
    related = item.get("related")
    if not related:
        return []
    raw_tickers: List[str] = []
    for raw in str(related).split(","):
        t = normalize_symbol(raw)
        if not t:
            continue
        if not re.fullmatch(r"[A-Z0-9\.]{1,6}", t):
            continue
        raw_tickers.append(t)

    if not raw_tickers:
        return []

    if TICKER_WHITELIST:
        filtered = [t for t in raw_tickers if t in TICKER_WHITELIST]
    else:
        filtered = raw_tickers

    return sorted(set(filtered))


def extract_tickers_from_text_strict(text: str) -> List[str]:
    """
    Extract tickers from text using only strict patterns:
      - $TICKER
      - (TICKER)
    Then intersect with whitelist.
    This avoids treating common words like LOW, ALL, ONE as tickers. [web:151]
    """
    if not text:
        return []

    text_upper = text.upper()
    tickers: set[str] = set()

    # $TICKER
    for raw in DOLLAR_TICKER_PATTERN.findall(text_upper):
        t = normalize_symbol(raw.strip(".,:;!?\"'"))
        if not t:
            continue
        if TICKER_WHITELIST and t not in TICKER_WHITELIST:
            continue
        tickers.add(t)

    # (TICKER)
    for raw in PAREN_TICKER_PATTERN.findall(text_upper):
        t = normalize_symbol(raw.strip(".,:;!?\"'"))
        if not t:
            continue
        if TICKER_WHITELIST and t not in TICKER_WHITELIST:
            continue
        tickers.add(t)

    return sorted(tickers)


def extract_tickers_for_item(
    item: Dict[str, Any],
    full_text: str,
    primary_symbol: str | None = None,
) -> List[str]:
    """
    Combine:
      - Finnhub 'related' tickers
      - $TICKER / (TICKER) in full article text
      - primary_symbol (for /company-news calls)
    then intersect with whitelist. [web:1][web:3][web:80][web:151]
    """
    tickers: set[str] = set()

    # 1) Finnhub 'related'
    rel = extract_tickers_from_related(item)
    tickers.update(rel)

    # 2) $TICKER / (TICKER) in full article + headline/summary
    text_tickers = extract_tickers_from_text_strict(full_text)
    tickers.update(text_tickers)

    # 3) primary_symbol from /company-news
    if primary_symbol:
        sym = normalize_symbol(primary_symbol)
        if not TICKER_WHITELIST or sym in TICKER_WHITELIST:
            tickers.add(sym)

    return sorted(tickers)


# --------------------------------------------------------
# Finnhub helpers – market news + company news
# --------------------------------------------------------
def fetch_general_news(category: str, max_items: int) -> List[Dict[str, Any]]:
    params = {
        "category": category,
        "token": FINNHUB_API_KEY,
    }
    url = f"{FINNHUB_BASE_URL}/news"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []
    return data[:max_items]  # [web:1][web:3]


def fetch_company_news(symbol: str, from_date: str, to_date: str, max_items: int) -> List[Dict[str, Any]]:
    """
    Fetch company-specific news for a symbol between from_date and to_date (YYYY-MM-DD). [web:80][web:3]
    """
    params = {
        "symbol": symbol,
        "from": from_date,
        "to": to_date,
        "token": FINNHUB_API_KEY,
    }
    url = f"{FINNHUB_BASE_URL}/company-news"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []
    for item in data:
        item["_primary_symbol"] = symbol
    return data[:max_items]


def filter_recent_news(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    now = datetime.now(timezone.utc)
    max_age = timedelta(minutes=config.MAX_NEWS_AGE_MINUTES)

    filtered: List[Dict[str, Any]] = []
    for item in items:
        ts = item.get("datetime")
        if ts is None:
            continue
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        if now - dt > max_age:
            continue
        if config.ONLY_ENGLISH:
            lang = item.get("lang")
            if lang and lang.lower() != "en":
                continue
        filtered.append(item)
    return filtered


# --------------------------------------------------------
# Full article fetch + text extraction (best-effort)
# --------------------------------------------------------
PAYWALLED_DOMAINS = ("marketwatch.com", "cnbc.com")  # skip body fetch; use summary only


def fetch_article_text(url: str, max_chars: int = 20000) -> str:
    """
    Fetch the article HTML and extract visible text using BeautifulSoup. [web:172][web:174][web:178]
    For paywalled / blocked sites we just return "" so the bot falls back to Finnhub text.
    """
    if not url:
        return ""

    if any(domain in url for domain in PAYWALLED_DOMAINS):
        return ""

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        )
    }

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        logger.info("Could not fetch article body for %s: %s", url, e)
        return ""

    try:
        soup = BeautifulSoup(resp.text, "lxml")

        article_tag = soup.find("article")
        if article_tag:
            text = article_tag.get_text(separator=" ", strip=True)
        else:
            paragraphs = soup.find_all("p")
            if paragraphs:
                text = " ".join(p.get_text(separator=" ", strip=True) for p in paragraphs)
            else:
                body = soup.find("body")
                if body:
                    text = body.get_text(separator=" ", strip=True)
                else:
                    text = soup.get_text(separator=" ", strip=True)

        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > max_chars:
            text = text[:max_chars]
        return text
    except Exception as e:
        logger.info("Failed to parse article HTML %s: %s", url, e)
        return ""


# --------------------------------------------------------
# FinBERT sentiment (local, Hugging Face) on article/headline
# --------------------------------------------------------
FINBERT_MODEL_NAME = "yiyanghkust/finbert-tone"  # a FinBERT variant for financial sentiment [web:153][web:125]

logger.info("Loading FinBERT model for financial sentiment: %s", FINBERT_MODEL_NAME)
finbert_model = BertForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
finbert_tokenizer = BertTokenizer.from_pretrained(FINBERT_MODEL_NAME)
finbert_pipe = pipeline(
    "sentiment-analysis",
    model=finbert_model,
    tokenizer=finbert_tokenizer,
)


def analyze_sentiment_finbert(text: str) -> Tuple[str, float]:
    """
    Run FinBERT sentiment analysis on the given text.
    BERT models handle up to ~512 tokens; we truncate the article text accordingly. [web:169][web:177][web:179]
    Returns (label, score) where label in {positive, negative, neutral}. [web:120][web:152]
    """
    if not text:
        return "neutral", 0.0

    truncated = text[:4000]  # rough proxy to stay under token limits

    try:
        result = finbert_pipe(truncated)[0]
        label = result.get("label", "").lower()
        score = float(result.get("score", 0.0))
        return label, score
    except Exception as e:
        logger.exception("FinBERT sentiment failed: %s", e)
        return "neutral", 0.0


def sentiment_to_impact_and_range(label: str, score: float) -> Tuple[str, str]:
    """
    Map FinBERT label+score to a rough qualitative impact and % move range.
    Slightly loosened thresholds so you actually see some HIGH/MEDIUM signals. [web:129][web:150]
    """
    label = label.lower()

    if label == "positive":
        if score >= 0.8:
            return "high", "+2% to +5%"
        elif score >= 0.6:
            return "medium", "+1% to +3%"
        else:
            return "low", "0% to +1%"
    elif label == "negative":
        if score >= 0.8:
            return "high", "-5% to -2%"
        elif score >= 0.6:
            return "medium", "-3% to -1%"
        else:
            return "low", "-1% to 0%"
    else:
        return "low", "-0.5% to +0.5%"


# --------------------------------------------------------
# Message formatting
# --------------------------------------------------------
def format_discord_message(
    item: Dict[str, Any],
    tickers: List[str],
    finbert_label: str,
    finbert_score: float,
    impact_label: str,
    percent_range: str,
) -> Tuple[str, datetime, str, str]:
    headline = item.get("headline", "No headline")
    url = item.get("url", "")
    source = item.get("source", "Unknown")
    dt_ts = item.get("datetime")

    if dt_ts:
        dt_dt = datetime.fromtimestamp(dt_ts, tz=timezone.utc)
        dt_str = dt_dt.strftime("%Y-%m-%d %H:%M UTC")
    else:
        dt_dt = None
        dt_str = "Unknown time"

    ticker_str = ", ".join(tickers) if tickers else "None detected"

    finbert_label_clean = finbert_label.capitalize()
    finbert_score_str = f"{finbert_score:.2f}"
    impact_upper = impact_label.upper()

    tag_everyone = "@everyone " if impact_upper == "HIGH" else ""

    parts = [
        f"{tag_everyone}**{headline}**",
        f"Source: {source} | Time: {dt_str}",
    ]
    if url:
        parts.append(f"Link: {url}")
    parts.append(f"Tickers: `{ticker_str}`")
    parts.append(
        f"FinBERT sentiment: **{finbert_label_clean}** (score {finbert_score_str})"
    )
    parts.append(
        f"Impact (heuristic): **{impact_upper}** | Rough intraday range (NOT advice): **{percent_range}**"
    )
    parts.append("")
    parts.append(
        "These views are model-based heuristics only and are **not** financial advice."
    )

    return "\n".join(parts), dt_dt or datetime.now(timezone.utc), source, url


async def send_startup_message():
    channel = bot.get_channel(NEWS_CHANNEL_ID)
    if channel is None:
        logger.error("News channel ID %s not found; check NEWS_CHANNEL_ID.", NEWS_CHANNEL_ID)
        return

    msg = (
        "✅ Bluewave news tracker is **online**.\n"
        "Finnhub general news + company news + full-article FinBERT sentiment are enabled.\n"
        "Tickers come from Finnhub `related`, strict $TICKER/(TICKER) matches, and company-news symbols, "
        "all filtered by your Fortune 500 whitelist.\n"
        f"Each scan can post up to {MAX_POSTS_PER_SCAN} **HIGH/MEDIUM-impact** items and logs them to news_signals.csv."
    )
    await channel.send(msg)


# --------------------------------------------------------
# !scan_news command – general + company-news, multi-output
# --------------------------------------------------------
@bot.command(name="scan_news")
async def scan_news(ctx: commands.Context):
    await ctx.send(
        "🔍 Scanning Finnhub general + company news with full-article FinBERT sentiment. "
        f"Will post up to {MAX_POSTS_PER_SCAN} HIGH/MEDIUM-impact items for your whitelisted tickers. Please wait..."
    )

    all_items: List[Dict[str, Any]] = []

    # 1) General market news
    for category in config.FINNHUB_NEWS_CATEGORIES:
        try:
            items = fetch_general_news(category, config.MAX_NEWS_PER_CATEGORY)
            logger.info("Fetched %d general items for category %s", len(items), category)
            all_items.extend(items)
        except Exception as e:
            logger.exception("Error fetching general news for category %s: %s", category, e)
            await ctx.send(f"⚠️ Error fetching general news for `{category}`: {e}")
            continue
        time.sleep(0.3)

    # 2) Company-specific news for selected tickers
    today = datetime.now(timezone.utc).date()
    from_date = (today - timedelta(days=3)).strftime("%Y-%m-%d")  # last 3 days
    to_date = today.strftime("%Y-%m-%d")

    for sym in getattr(config, "COMPANY_NEWS_TICKERS", []):
        try:
            items = fetch_company_news(sym, from_date, to_date, max_items=5)
            logger.info("Fetched %d company-news items for %s", len(items), sym)
            all_items.extend(items)
        except Exception as e:
            logger.exception("Error fetching company news for %s: %s", sym, e)
            continue
        time.sleep(0.25)

    if not all_items:
        await ctx.send("No news items returned from Finnhub.")
        return

    recent_items = filter_recent_news(all_items)
    if not recent_items:
        await ctx.send(
            f"No recent news within the last {config.MAX_NEWS_AGE_MINUTES} minutes "
            "matched the current filters."
        )
        return

    # Build candidate list: (item, tickers, fin_label, fin_score, impact_label, percent_range)
    candidates: List[Tuple[Dict[str, Any], List[str], str, float, str, str]] = []

    for item in recent_items:
        url = item.get("url", "")

        article_text = fetch_article_text(url) if url else ""
        headline = item.get("headline", "") or ""
        summary = item.get("summary", "") or ""
        full_text_for_tickers = " ".join(
            part for part in [headline, summary, article_text] if part
        )

        primary_symbol = item.get("_primary_symbol")  # from company-news, if present
        tickers = extract_tickers_for_item(item, full_text_for_tickers, primary_symbol)
        if not tickers:
            continue  # no whitelisted ticker anywhere

        if article_text:
            text_for_sentiment = article_text
        else:
            text_for_sentiment = full_text_for_tickers

        fin_label, fin_score = analyze_sentiment_finbert(text_for_sentiment)
        impact_label, percent_range = sentiment_to_impact_and_range(fin_label, fin_score)

        candidates.append((item, tickers, fin_label, fin_score, impact_label, percent_range))

    if not candidates:
        await ctx.send(
            "✅ News scan complete. No articles referenced any of your whitelisted tickers "
            "in a way that looks like real symbols."
        )
        return

    # Sort candidates: HIGH before MEDIUM/LOW, then by score descending.
    impact_priority = {"high": 2, "medium": 1, "low": 0}

    def sort_key(cand):
        _item, _tickers, flabel, fscore, ilabel, _range = cand
        return (impact_priority.get(ilabel.lower(), 0), fscore)

    candidates.sort(key=sort_key, reverse=True)

    channel = bot.get_channel(NEWS_CHANNEL_ID) or ctx.channel

    posted = 0
    for item, tickers, fin_label, fin_score, impact_label, percent_range in candidates:
        if impact_label.lower() not in ("high", "medium"):
            continue  # now allow both HIGH and MEDIUM
        if posted >= MAX_POSTS_PER_SCAN:
            break

        message, ts_utc, source, url = format_discord_message(
            item, tickers, fin_label, fin_score, impact_label, percent_range
        )
        await channel.send(message)
        log_signal_to_csv(ts_utc, item.get("headline", "") or "", tickers,
                          fin_label, fin_score, impact_label, source, url)
        posted += 1
        await asyncio.sleep(0.2)

    if posted == 0:
        await ctx.send(
            "✅ News scan complete. No **HIGH/MEDIUM-impact** items for whitelisted tickers this run."
        )
    else:
        await ctx.send(
            f"✅ News scan complete. Posted {posted} HIGH/MEDIUM-impact items "
            f"and logged them to news_signals.csv."
        )


# --------------------------------------------------------
# Events
# --------------------------------------------------------
@bot.event
async def on_ready():
    logger.info("Logged in as %s (ID: %s)", bot.user, bot.user.id)
    await send_startup_message()


# --------------------------------------------------------
# Entry point
# --------------------------------------------------------
if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
