import os
import time
import asyncio
import logging
import audioop

from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Tuple, Optional

import pathlib
import csv
import re

import requests
from dotenv import load_dotenv

import discord
from discord.ext import commands, tasks

from transformers import BertTokenizer, BertForSequenceClassification, pipeline  # [web:239]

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
# Ensure audioop is referenced
# --------------------------------------------------------
def _ensure_audioop_loaded(sample: bytes = b"\x00\x01\x02\x03"):
    try:
        audioop.bias(sample, 1, 0)
    except Exception:
        pass


_ensure_audioop_loaded()


# --------------------------------------------------------
# Environment
# --------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
NEWS_CHANNEL_ID_STR = os.getenv("NEWS_CHANNEL_ID")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

try:
    NEWS_CHANNEL_ID = int(NEWS_CHANNEL_ID_STR) if NEWS_CHANNEL_ID_STR else 0
except ValueError:
    NEWS_CHANNEL_ID = 0

if not DISCORD_TOKEN or not NEWS_CHANNEL_ID or not FINNHUB_API_KEY:
    raise RuntimeError(
        "DISCORD_TOKEN, NEWS_CHANNEL_ID, and FINNHUB_API_KEY must be set in .env"
    )

FINNHUB_BASE_URL = "https://finnhub.io/api/v1"  # [web:3]


# --------------------------------------------------------
# Ticker whitelist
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
    logger.warning("tickers_whitelist.txt not found; whitelist is empty.")


# --------------------------------------------------------
# CSV logging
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
    file_exists = SIGNALS_CSV_PATH.exists()
    with SIGNALS_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp_utc", "headline", "tickers",
                "finbert_label", "finbert_score",
                "finbert_impact", "source", "url"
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
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)


# --------------------------------------------------------
# Utility
# --------------------------------------------------------
def normalize_symbol(sym: str) -> str:
    return sym.strip().upper()


DOLLAR_TICKER_PATTERN = re.compile(r"\$([A-Z0-9\.]{1,6})\b")
PAREN_TICKER_PATTERN = re.compile(r"\(([A-Z0-9\.]{1,6})\)")


def extract_tickers_from_related(item: Dict[str, Any]) -> List[str]:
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
    if not text:
        return []

    text_upper = text.upper()
    tickers: set[str] = set()

    for raw in DOLLAR_TICKER_PATTERN.findall(text_upper):
        t = normalize_symbol(raw.strip(".,:;!?\"'"))
        if not t:
            continue
        if TICKER_WHITELIST and t not in TICKER_WHITELIST:
            continue
        tickers.add(t)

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
    text: str,
    primary_symbol: Optional[str] = None,
) -> List[str]:
    tickers: set[str] = set()

    rel = extract_tickers_from_related(item)
    tickers.update(rel)

    text_tickers = extract_tickers_from_text_strict(text)
    tickers.update(text_tickers)

    if primary_symbol:
        sym = normalize_symbol(primary_symbol)
        if not TICKER_WHITELIST or sym in TICKER_WHITELIST:
            tickers.add(sym)

    return sorted(tickers)


# --------------------------------------------------------
# Finnhub helpers
# --------------------------------------------------------
def fetch_general_news(category: str, max_items: int) -> List[Dict[str, Any]]:
    params = {"category": category, "token": FINNHUB_API_KEY}
    url = f"{FINNHUB_BASE_URL}/news"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []
    return data[:max_items]  # [web:3]


def fetch_company_news(symbol: str, from_date: str, to_date: str, max_items: int) -> List[Dict[str, Any]]:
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
# Full-article fetch (best-effort)
# --------------------------------------------------------
PAYWALLED_DOMAINS = ("marketwatch.com", "cnbc.com")

def fetch_article_text(url: str, max_chars: int = 20000) -> str:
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
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
    except Exception:
        return ""

    try:
        from bs4 import BeautifulSoup  # [web:178]
    except ImportError:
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
    except Exception:
        return ""


# --------------------------------------------------------
# FinBERT
# --------------------------------------------------------
FINBERT_MODEL_NAME = "yiyanghkust/finbert-tone"  # [web:239]

logger.info("Loading FinBERT model for financial sentiment: %s", FINBERT_MODEL_NAME)
finbert_model = BertForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
finbert_tokenizer = BertTokenizer.from_pretrained(FINBERT_MODEL_NAME)
finbert_pipe = pipeline(
    "sentiment-analysis",
    model=finbert_model,
    tokenizer=finbert_tokenizer,
)


def analyze_sentiment_finbert(text: str) -> Tuple[str, float]:
    if not text:
        return "neutral", 0.0

    truncated = text[:4000]

    try:
        result = finbert_pipe(truncated)[0]
        label = result.get("label", "").lower()
        score = float(result.get("score", 0.0))
        return label, score
    except Exception as e:
        logger.exception("FinBERT sentiment failed: %s", e)
        return "neutral", 0.0


def finbert_impact(label: str, score: float) -> str:
    label = label.lower()
    if label in ("positive", "negative"):
        if score >= 0.95:
            return "high"
        elif score >= 0.80:
            return "medium"
        else:
            return "low"
    return "low"


def sentiment_to_range(label: str, score: float) -> str:
    label = label.lower()
    if label == "positive":
        if score >= 0.95:
            return "+1% to +3%"
        elif score >= 0.80:
            return "+0.5% to +2%"
        else:
            return "0% to +1%"
    elif label == "negative":
        if score >= 0.95:
            return "-3% to -1%"
        elif score >= 0.80:
            return "-2% to -0.5%"
        else:
            return "-1% to 0%"
    else:
        return "-0.5% to +0.5%"


# --------------------------------------------------------
# Embed formatting
# --------------------------------------------------------
def build_news_embed(
    item: Dict[str, Any],
    tickers: List[str],
    fin_label: str,
    fin_score: float,
    fin_impact: str,
    fin_range: str,
) -> Tuple[discord.Embed, Optional[str], datetime, str, str]:
    headline = item.get("headline", "No headline")
    url = item.get("url", "")
    source = item.get("source", "Unknown")
    dt_ts = item.get("datetime")

    if dt_ts:
        dt_dt = datetime.fromtimestamp(dt_ts, tz=timezone.utc)
    else:
        dt_dt = datetime.now(timezone.utc)

    ticker_str = ", ".join(tickers) if tickers else "None"

    fin_label_clean = fin_label.capitalize()
    fin_score_str = f"{fin_score:.2f}"
    fin_impact_upper = fin_impact.upper()

    impact_lower = fin_impact.lower()
    if impact_lower == "high":
        color = discord.Color.red()
        impact_emoji = "🚨"
        ping = "@everyone "
    elif impact_lower == "medium":
        color = discord.Color.orange()
        impact_emoji = "⚠️"
        ping = ""
    else:
        color = discord.Color.blue()
        impact_emoji = "ℹ️"
        ping = ""

    title_prefix = impact_emoji + " "
    embed = discord.Embed(
        title=title_prefix + headline,
        url=url or discord.Embed.Empty,
        color=color,
        timestamp=dt_dt,
    )

    embed.set_author(name=source)

    embed.add_field(name="Tickers", value=f"`{ticker_str}`", inline=False)
    embed.add_field(
        name="FinBERT sentiment",
        value=f"**{fin_label_clean}** (score {fin_score_str})",
        inline=True,
    )
    embed.add_field(
        name="Impact",
        value=f"**{fin_impact_upper}**",
        inline=True,
    )
    embed.add_field(
        name="Heuristic range",
        value=fin_range,
        inline=False,
    )

    summary = item.get("summary") or ""
    if summary:
        trimmed = summary.strip()
        if len(trimmed) > 250:
            trimmed = trimmed[:247] + "..."
        embed.add_field(name="Summary", value=trimmed, inline=False)

    if item.get("image"):
        embed.set_thumbnail(url=item["image"])

    ping_prefix = ping  # may be "@everyone " or ""
    return embed, ping_prefix, dt_dt, source, url


# --------------------------------------------------------
# Background news loop
# --------------------------------------------------------
seen_ids: set[int] = set()

@tasks.loop(seconds=config.POLL_INTERVAL_SECONDS)
async def news_loop():
    await bot.wait_until_ready()
    channel = bot.get_channel(NEWS_CHANNEL_ID)
    if channel is None:
        logger.error("News channel ID %s not found.", NEWS_CHANNEL_ID)
        return

    all_items: List[Dict[str, Any]] = []

    # General news
    for category in config.FINNHUB_NEWS_CATEGORIES:
        try:
            items = fetch_general_news(category, config.MAX_NEWS_PER_CATEGORY)
            all_items.extend(items)
        except Exception as e:
            logger.exception("Error fetching general news for %s: %s", category, e)
        time.sleep(0.3)

    # Company news
    today = datetime.now(timezone.utc).date()
    from_date = (today - timedelta(days=3)).strftime("%Y-%m-%d")
    to_date = today.strftime("%Y-%m-%d")

    for sym in getattr(config, "COMPANY_NEWS_TICKERS", []):
        try:
            items = fetch_company_news(sym, from_date, to_date, max_items=5)
            all_items.extend(items)
        except Exception as e:
            logger.exception("Error fetching company news for %s: %s", sym, e)
        time.sleep(0.25)

    if not all_items:
        return

    recent_items = filter_recent_news(all_items)
    if not recent_items:
        return

    candidates: List[Tuple[Dict[str, Any], List[str], str, float, str, str]] = []

    for item in recent_items:
        news_id = item.get("id")
        if news_id is None or news_id in seen_ids:
            continue
        seen_ids.add(news_id)

        headline = item.get("headline", "") or ""
        summary = item.get("summary", "") or ""
        base_text = " ".join(part for part in [headline, summary] if part)

        url = item.get("url", "")
        article_text = fetch_article_text(url) if url else ""
        full_text = " ".join(part for part in [headline, summary, article_text] if part)

        primary_symbol = item.get("_primary_symbol")
        tickers = extract_tickers_for_item(item, full_text, primary_symbol)
        if not tickers:
            continue

        fin_label, fin_score = analyze_sentiment_finbert(full_text)
        impact_label = finbert_impact(fin_label, fin_score)
        if impact_label not in ("medium", "high"):
            continue

        fin_range = sentiment_to_range(fin_label, fin_score)
        candidates.append((item, tickers, fin_label, fin_score, impact_label, fin_range))

    if not candidates:
        return

    impact_priority = {"high": 1, "medium": 0}

    def sort_key(c):
        _item, _tickers, flabel, fscore, ilabel, _range = c
        return (impact_priority.get(ilabel.lower(), 0), fscore)

    candidates.sort(key=sort_key, reverse=True)

    posted = 0
    for item, tickers, fin_label, fin_score, impact_label, fin_range in candidates:
        if posted >= config.MAX_ALERTS_PER_POLL:
            break

        embed, ping_prefix, ts_utc, source, url = build_news_embed(
            item, tickers, fin_label, fin_score, impact_label, fin_range
        )
        if ping_prefix:
            await channel.send(ping_prefix, embed=embed)
        else:
            await channel.send(embed=embed)

        log_signal_to_csv(
            ts_utc,
            item.get("headline", "") or "",
            tickers,
            fin_label,
            fin_score,
            impact_label,
            source,
            url,
        )
        posted += 1
        await asyncio.sleep(0.2)

    if len(seen_ids) > 5000:
        seen_ids.clear()


# --------------------------------------------------------
# Events
# --------------------------------------------------------
@bot.event
async def on_ready():
    logger.info("Logged in as %s (ID: %s)", bot.user, bot.user.id)
    channel = bot.get_channel(NEWS_CHANNEL_ID)
    if channel:
        await channel.send(
            f"✅ Finnhub + FinBERT news watcher online. Polling every {config.POLL_INTERVAL_SECONDS}s."
        )
    if not news_loop.is_running():
        news_loop.start()


# --------------------------------------------------------
# Entry
# --------------------------------------------------------
if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
