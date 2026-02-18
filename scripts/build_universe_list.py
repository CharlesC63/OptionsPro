"""
Build Broad Universe Metadata CSV

Downloads ticker metadata (sector, market cap, avg options volume) for
liquid US equities using yfinance. Outputs a CSV used by the dynamic
universe scanner during backtesting.

Ticker sources (combined, deduplicated):
  1. S&P 500 constituents from Wikipedia (programmatic)
  2. S&P 400 Mid-Cap constituents from Wikipedia (programmatic)
  3. Static list of popular optionable names (fallback + additions)

Usage:
    python scripts/build_universe_list.py
    python scripts/build_universe_list.py --output data/broad_universe_metadata.csv
    python scripts/build_universe_list.py --min-cap 5e9 --max-tickers 500
    python scripts/build_universe_list.py --static-only   # Skip Wikipedia fetch
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ~530 liquid optionable US equities (S&P 500 + liquid mid-caps + ETFs).
# The B3 scanner filters this to ~30-80 actionable tickers per day.
SP500_CORE = [
    # ── Hardcoded (Mag 5 + Index ETFs) ──
    "AAPL", "MSFT", "NVDA", "META", "GOOGL", "AMZN", "TSLA",
    "SPY", "QQQ", "IWM",

    # ── Technology (80+) ──
    "AMD", "AVGO", "CRM", "ADBE", "INTC", "ORCL", "CSCO", "IBM",
    "NOW", "SHOP", "SQ", "SNOW", "PLTR", "NET", "DDOG", "MDB",
    "PANW", "CRWD", "ZS", "FTNT", "ANET", "MRVL", "QCOM", "TXN",
    "MU", "LRCX", "KLAC", "ASML", "ARM", "SMCI", "DELL",
    "WDAY", "TEAM", "HUBS", "DOCU", "OKTA", "ZM", "TWLO",
    "CDNS", "SNPS", "ANSS", "NXPI", "ON", "SWKS", "MPWR",
    "ADI", "MCHP", "GFS", "HPQ", "HPE", "KEYS", "ZBRA",
    "EPAM", "GLOB", "GDDY", "MANH", "FICO", "MSCI", "IT",
    "ENPH", "SEDG", "FSLR", "RUN", "PAYC", "PCTY",
    "ESTC", "CFLT", "PATH", "IOT", "MNDY", "S", "RBRK",
    "APP", "TTD", "U", "DUOL", "RDDT",

    # ── Financials (70+) ──
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW",
    "V", "MA", "PYPL", "COF", "USB", "PNC", "TFC", "BK", "AIG",
    "MET", "PRU", "ALL", "TRV", "CB", "ICE", "CME", "SPGI",
    "FIS", "FISV", "GPN", "SYF", "DFS", "ALLY", "MTB", "FITB",
    "HBAN", "CFG", "RF", "KEY", "ZION", "CMA", "NTRS", "STT",
    "HOOD", "COIN", "SOFI", "AFRM", "MKTX", "NDAQ",
    "MCO", "MSCI", "FNF", "RKT", "TOST",
    "ACGL", "WRB", "RNR", "AJG", "MMC", "AON", "CINF",
    "L", "HIG", "GL", "EG", "RE",

    # ── Healthcare (65+) ──
    "UNH", "JNJ", "LLY", "PFE", "ABBV", "MRK", "TMO", "ABT",
    "BMY", "AMGN", "GILD", "ISRG", "MDT", "SYK", "DHR", "BSX",
    "CI", "HUM", "ELV", "CVS", "MRNA", "REGN", "VRTX", "BIIB",
    "ZTS", "IDXX", "DXCM", "ALGN", "HOLX", "IQV", "VEEV",
    "GEHC", "A", "BDX", "EW", "BAX", "RMD", "PODD",
    "ILMN", "SGEN", "EXAS", "HZNP", "JAZZ", "NBIX", "SIRI",
    "HCA", "CNC", "MOH", "INCY", "ALNY", "BMRN", "RARE",
    "SRPT", "IONS", "PCVX", "CRSP", "BEAM", "NTLA",
    "LEGN", "XENE", "SMMT",

    # ── Consumer Discretionary (55+) ──
    "HD", "LOW", "NKE", "SBUX", "MCD", "TGT", "COST", "WMT",
    "DIS", "NFLX", "BKNG", "CMG", "LULU", "ROST", "TJX", "DHI",
    "GM", "F", "RIVN", "LCID", "ABNB", "UBER", "LYFT", "DASH",
    "LEN", "PHM", "TOL", "NVR", "MTH", "KBH",
    "ORLY", "AZO", "AAP", "TSCO", "DECK", "BIRK",
    "GRMN", "POOL", "WSM", "RH", "ETSY", "W", "CHWY",
    "MAR", "HLT", "H", "WYNN", "LVS", "MGM", "CZR",
    "DKNG", "PENN",

    # ── Communication Services (25+) ──
    "GOOG", "T", "VZ", "TMUS", "CMCSA", "EA",
    "TTWO", "RBLX", "SNAP", "PINS",
    "WBD", "PARA", "LYV", "MTCH", "BMBL", "ZG",
    "IAC", "YELP", "ANGI", "ROKU", "SPOT", "BILI",
    "SE", "GRAB", "BIDU",

    # ── Energy (35+) ──
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO",
    "OXY", "HAL", "DVN", "FANG", "HES",
    "WMB", "KMI", "OKE", "ET", "TRGP", "LNG",
    "PXD", "APA", "CTRA", "MRO", "RRC", "AR", "EQT",
    "BKR", "FTI", "DINO", "PBF", "HLX", "CLR",
    "CHRD", "SM",

    # ── Industrials (55+) ──
    "CAT", "DE", "HON", "UNP", "UPS", "FDX", "BA", "RTX",
    "LMT", "GD", "NOC", "GE", "MMM", "EMR", "ETN", "ITW",
    "WM", "RSG",
    "CSX", "NSC", "PCAR", "TT", "AME", "ROK", "DOV",
    "SWK", "FAST", "ODFL", "JBHT", "XPO", "SAIA",
    "PWR", "GNRC", "TDG", "HWM", "HEI", "AXON",
    "GWW", "CTAS", "PAYX", "ADP", "VRSK", "BR",
    "URI", "WAB", "IR", "NDSN", "HUBB", "BLDR",
    "ACM", "J", "TTEK", "DY",

    # ── Materials (25+) ──
    "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "GOLD", "X",
    "CLF", "AA",
    "NUE", "STLD", "RS", "VMC", "MLM", "DOW", "DD",
    "PPG", "RPM", "CE", "EMN", "WRK", "PKG", "IP",
    "ALB", "RGLD",

    # ── Real Estate (20+) ──
    "AMT", "PLD", "CCI", "EQIX", "SPG", "O", "DLR", "PSA",
    "WELL", "AVB", "EQR", "MAA", "UDR", "ARE", "VICI",
    "INVH", "ESS", "CPT", "HST", "KIM", "REG",

    # ── Utilities (15+) ──
    "NEE", "SO", "DUK", "D", "AEP", "XEL", "SRE", "EXC",
    "ED", "ES", "WEC", "AES", "PEG", "FE", "PPL", "CMS",
    "CEG", "VST",

    # ── Consumer Staples (25+) ──
    "PG", "KO", "PEP", "PM", "MO", "CL", "MDLZ", "KHC",
    "GIS", "STZ", "TAP",
    "SYY", "ADM", "BG", "HSY", "MKC", "K", "CAG",
    "MNST", "KDP", "CPB", "SJM", "USFD", "CASY",

    # ── Popular ETFs (sector/thematic) ──
    "XLF", "XLK", "XLE", "XLV", "XLI", "XLP", "XLU", "XLB",
    "XLC", "XLRE", "XBI", "ARKK", "SMH", "SOXX", "GLD", "SLV",
    "TLT", "HYG", "EEM", "EFA", "DIA", "VTI", "KWEB",
    "XLE", "IBIT", "MSTR", "GDXJ", "FXI", "USO", "XOP",
]

# Additional popular optionable mid/large-caps not in the static list
ADDITIONAL_OPTIONS_NAMES = [
    # ── High options volume retail/meme names ──
    "MARA", "RIOT", "CLSK", "BITF", "HUT",  # crypto miners
    "SOFI", "UPST", "LC", "NU",  # fintech
    "CELH", "CAVA", "TXRH", "EAT", "DPZ", "YUM", "QSR",  # restaurants
    "AI", "BBAI", "BIGC", "ASAN",  # AI/SaaS
    "VST", "CEG", "TLN", "NRG", "OGE",  # power/AI datacenter
    "WOLF", "ACHR", "JOBY", "LILM",  # EV/air mobility
    "TGTX", "SAVA", "IREN",  # biotech/crypto
    "LI", "NIO", "XPEV",  # China EV
    "WBA", "DLTR", "DG", "FIVE",  # retail
    "CPNG", "MELI", "GLOB",  # international e-commerce
    "ZIM", "MATX", "DAL", "UAL", "AAL", "LUV", "ALK", "JBLU",  # transport
    "CLX", "CHD", "EL", "KVUE",  # consumer staples
    "TEVA", "VTRS", "OGN",  # pharma
    "LSCC", "CRUS", "SLAB", "RMBS", "FORM",  # semis
    "RNG", "FIVN", "NICE", "TNET",  # comms tech
    "CHTR", "LBRDK", "FOX", "FOXA", "NWSA",  # media
    "SNA", "SWK", "ALLE", "AOS", "RRX",  # industrials
    "FMC", "IFF", "CTVA", "CF", "MOS", "NTR",  # ag/chemicals
    "CBOE", "IBKR", "LPLA", "SEIC", "VIRT",  # financial infra
    "DVA", "THC", "AMED", "ACHC", "ENSG",  # healthcare services
    "GLPI", "STAG", "NNN", "SUI", "ELS",  # REITs
    "WFRD", "CHX", "NOV", "HP",  # oilfield services
    "BRO", "ERIE", "RLI", "AFG",  # specialty insurance
    "EXPE", "TRIP", "ABNB",  # travel
    "GDOT", "PAYO", "PSFE",  # payments
    "IONQ", "QBTS", "RGTI",  # quantum computing
    "LUNR", "RKLB", "RDW", "ASTS",  # space
    "OSCR", "CLVR", "HIMS", "DOCS",  # health tech
    "CRDO", "CAMT", "PLAB", "ACLS",  # semiconductor equipment
    "BOOT", "SKX", "ONON", "CROX",  # footwear/apparel
    "DKNG", "FLUT", "RSI",  # gambling
    "CCJ", "LEU", "UEC", "NXE",  # uranium
    "FSLR", "ARRY", "NOVA",  # solar
    "BLD", "BLDR", "MHO", "TMHC",  # homebuilders
]


def _read_html_with_headers(url: str) -> list:
    """Read HTML tables from URL with proper headers to avoid 403."""
    import io
    try:
        import requests
        resp = requests.get(url, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
        }, timeout=15)
        resp.raise_for_status()
        return pd.read_html(io.StringIO(resp.text))
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
        })
        with urllib.request.urlopen(req) as resp:
            html = resp.read().decode("utf-8")
        return pd.read_html(io.StringIO(html))


def fetch_sp500_tickers() -> list:
    """Fetch S&P 500 constituents from Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = _read_html_with_headers(url)
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Fetched {len(tickers)} S&P 500 tickers from Wikipedia")
        return tickers
    except Exception as e:
        logger.warning(f"Failed to fetch S&P 500 from Wikipedia: {e}")
        return []


def fetch_sp400_tickers() -> list:
    """Fetch S&P 400 Mid-Cap constituents from Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
        tables = _read_html_with_headers(url)
        df = tables[0]
        col = "Symbol" if "Symbol" in df.columns else "Ticker symbol"
        tickers = df[col].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Fetched {len(tickers)} S&P 400 Mid-Cap tickers from Wikipedia")
        return tickers
    except Exception as e:
        logger.warning(f"Failed to fetch S&P 400 from Wikipedia: {e}")
        return []


def deduplicate(tickers: list) -> list:
    """Remove duplicates while preserving order."""
    seen = set()
    result = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def fetch_metadata(tickers: list, min_cap: float) -> pd.DataFrame:
    """Fetch metadata for all tickers using yfinance."""
    records = []
    total = len(tickers)

    for i, ticker in enumerate(tickers):
        if (i + 1) % 50 == 0 or i == 0:
            logger.info(f"Processing {i + 1}/{total}...")

        try:
            info = yf.Ticker(ticker).info
            market_cap = info.get("marketCap", 0) or 0
            sector = info.get("sector", "Unknown") or "Unknown"
            price = info.get("currentPrice") or info.get("regularMarketPrice", 0) or 0
            avg_vol = info.get("averageVolume", 0) or 0

            # Estimate options volume from stock volume (rough proxy)
            # Real options volume would come from Polygon/ORATS
            avg_options_vol = avg_vol * 0.05  # ~5% of stock volume as proxy

            if market_cap < min_cap:
                continue

            records.append({
                "ticker": ticker,
                "sector": sector,
                "market_cap": int(market_cap),
                "price": round(price, 2),
                "avg_volume": int(avg_vol),
                "avg_options_volume": int(avg_options_vol),
            })
        except Exception as e:
            logger.debug(f"Failed to fetch {ticker}: {e}")
            continue

        # Rate limiting — yfinance is free but has soft limits
        if (i + 1) % 20 == 0:
            time.sleep(1)

    df = pd.DataFrame(records)
    logger.info(f"Fetched metadata for {len(df)} tickers (filtered from {total})")
    return df


def main():
    parser = argparse.ArgumentParser(description="Build broad universe metadata CSV")
    parser.add_argument(
        "--output", default="data/broad_universe_metadata.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--min-cap", type=float, default=2e9,
        help="Minimum market cap filter ($, default 2B)",
    )
    parser.add_argument(
        "--max-tickers", type=int, default=0,
        help="Max tickers to include (0 = all that pass filters)",
    )
    parser.add_argument(
        "--static-only", action="store_true",
        help="Skip Wikipedia fetch, use only the static SP500_CORE list",
    )
    args = parser.parse_args()

    # Build combined ticker list: Wikipedia S&P 500 + S&P 400 + static + additions
    all_tickers = list(SP500_CORE)
    all_tickers.extend(ADDITIONAL_OPTIONS_NAMES)

    if not args.static_only:
        sp500 = fetch_sp500_tickers()
        sp400 = fetch_sp400_tickers()
        all_tickers = sp500 + sp400 + all_tickers

    tickers = deduplicate(all_tickers)
    logger.info(f"Scanning {len(tickers)} candidate tickers (after dedup)...")

    df = fetch_metadata(tickers, min_cap=args.min_cap)

    if df.empty:
        logger.error("No tickers passed filters. Check network/yfinance access.")
        return

    # Sort by market cap descending
    df = df.sort_values("market_cap", ascending=False).reset_index(drop=True)

    if args.max_tickers > 0:
        df = df.head(args.max_tickers)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info(f"Saved {len(df)} tickers to {args.output}")
    logger.info(f"Sectors: {df['sector'].value_counts().to_dict()}")
    logger.info(f"Market cap range: ${df['market_cap'].min():,.0f} — ${df['market_cap'].max():,.0f}")


if __name__ == "__main__":
    main()
