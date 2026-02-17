"""
Build Broad Universe Metadata CSV

Downloads ticker metadata (sector, market cap, avg options volume) for
liquid US equities using yfinance. Outputs a CSV used by the dynamic
universe scanner during backtesting.

Usage:
    python scripts/build_universe_list.py
    python scripts/build_universe_list.py --output data/broad_universe_metadata.csv
    python scripts/build_universe_list.py --min-cap 5e9 --max-tickers 500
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
    args = parser.parse_args()

    tickers = deduplicate(SP500_CORE)
    logger.info(f"Scanning {len(tickers)} candidate tickers...")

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
