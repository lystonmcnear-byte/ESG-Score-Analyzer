"""
esg_data.py — ESG Dataset (40 Large-Cap Companies)
====================================================
ESG scores modeled on MSCI/Sustainalytics rating patterns.
Financial metrics approximate 2024 figures.

In production: replace with API calls to:
  - ESG Book API, Sustainalytics, or MSCI ESG
  - yfinance for financials: yf.Ticker("AAPL").sustainability
"""

import pandas as pd


def load_esg_data() -> pd.DataFrame:
    """
    Returns DataFrame with columns:
      ticker, company, sector,
      env_score, social_score, gov_score, esg_total,
      roe (%), pe_ratio, return_1y (%), market_cap_b ($B)
    """
    data = [
        # ticker, company, sector, E, S, G, ROE, P/E, 1yr ret, mcap
        ("MSFT", "Microsoft",           "Technology",     82, 79, 85, 38.5, 35.2,  24.3, 3100),
        ("AAPL", "Apple",               "Technology",     75, 72, 80, 147.3, 29.5,  12.1, 3050),
        ("NVDA", "NVIDIA",              "Technology",     70, 68, 76, 91.5, 65.3, 178.5, 2200),
        ("GOOGL","Alphabet",            "Technology",     78, 70, 72, 27.4, 24.1,  35.2, 2100),
        ("META", "Meta Platforms",      "Technology",     68, 58, 65, 33.4, 26.8,  68.4, 1350),
        ("CRM",  "Salesforce",          "Technology",     80, 81, 78, 9.5,  42.1,  14.2,  260),
        ("ADBE", "Adobe",               "Technology",     79, 77, 82, 35.8, 32.4, -12.5,  240),
        ("INTC", "Intel",               "Technology",     74, 71, 69, 3.5,  88.2, -38.2,  130),

        ("JPM",  "JPMorgan Chase",      "Financials",     65, 68, 74, 17.2, 12.1,  38.5,  580),
        ("V",    "Visa",                "Financials",     72, 74, 81, 46.5, 28.9,  18.2,  560),
        ("BAC",  "Bank of America",     "Financials",     63, 66, 70, 9.8,  13.5,  32.1,  310),
        ("GS",   "Goldman Sachs",       "Financials",     61, 60, 68, 12.5, 14.8,  42.3,  140),
        ("BLK",  "BlackRock",           "Financials",     76, 75, 83, 15.2, 21.5,  22.8,  120),
        ("WFC",  "Wells Fargo",         "Financials",     58, 55, 62, 11.2, 11.8,  35.6,  200),

        ("JNJ",  "Johnson & Johnson",   "Healthcare",     73, 76, 78, 25.4, 22.3,  -5.2,  390),
        ("UNH",  "UnitedHealth Group",  "Healthcare",     66, 64, 72, 25.9, 19.8,   8.5,  480),
        ("PFE",  "Pfizer",              "Healthcare",     71, 73, 74, 7.2,  42.5, -32.4,  160),
        ("LLY",  "Eli Lilly",           "Healthcare",     69, 71, 75, 55.3, 78.2,  62.3,  740),
        ("ABBV", "AbbVie",              "Healthcare",     64, 67, 70, 45.2, 15.6,  15.8,  310),
        ("MRK",  "Merck",               "Healthcare",     72, 74, 76, 9.8,  75.3,  18.2,  320),

        ("XOM",  "ExxonMobil",          "Energy",         38, 52, 64, 17.5, 13.8,  12.4,  490),
        ("CVX",  "Chevron",             "Energy",         41, 55, 66, 13.2, 14.2,   2.1,  280),
        ("COP",  "ConocoPhillips",      "Energy",         43, 54, 68, 18.5, 12.5,  -3.8,  135),
        ("SLB",  "Schlumberger",        "Energy",         48, 58, 65, 20.1, 15.2, -18.5,   65),
        ("NEE",  "NextEra Energy",      "Energy",         84, 72, 74, 11.8, 22.4,   8.9,  150),

        ("WMT",  "Walmart",             "Consumer",       62, 65, 73, 18.5, 28.5,  48.2,  560),
        ("PG",   "Procter & Gamble",    "Consumer",       74, 77, 80, 31.2, 26.1,   8.4,  380),
        ("KO",   "Coca-Cola",           "Consumer",       67, 70, 75, 42.5, 24.8,   3.2,  270),
        ("PEP",  "PepsiCo",             "Consumer",       71, 72, 76, 51.2, 22.9,  -8.5,  230),
        ("MCD",  "McDonald's",          "Consumer",       58, 61, 71, -95.2, 24.5,  -2.1,  185),
        ("NKE",  "Nike",                "Consumer",       70, 66, 72, 36.2, 27.8, -22.4,  115),
        ("AMZN", "Amazon",              "Consumer",       64, 60, 68, 20.3, 42.1,  42.8, 1950),
        ("TSLA", "Tesla",               "Consumer",       66, 48, 42, 23.5, 62.4, -28.2,  560),

        ("BA",   "Boeing",              "Industrials",    52, 48, 55, -25.4, 0.0, -32.5,  110),
        ("CAT",  "Caterpillar",         "Industrials",    59, 62, 71, 52.3, 16.8,  38.4,  165),
        ("UNP",  "Union Pacific",       "Industrials",    63, 64, 73, 42.1, 21.5,  10.2,  145),
        ("HON",  "Honeywell",           "Industrials",    68, 69, 77, 32.5, 22.1,   4.8,  135),
        ("GE",   "GE Aerospace",        "Industrials",    65, 66, 72, 28.4, 35.2,  85.3,  180),
        ("LMT",  "Lockheed Martin",     "Industrials",    56, 59, 74, 82.1, 17.2,   2.4,  110),
        ("DE",   "Deere & Co",          "Industrials",    61, 63, 72, 41.2, 12.5, -12.8,  105),
    ]

    df = pd.DataFrame(data, columns=[
        "ticker", "company", "sector",
        "env_score", "social_score", "gov_score",
        "roe", "pe_ratio", "return_1y", "market_cap_b"
    ])

    # Total ESG = weighted average (E: 40%, S: 30%, G: 30%)
    df["esg_total"] = (0.40 * df["env_score"] +
                       0.30 * df["social_score"] +
                       0.30 * df["gov_score"]).round(1)

    return df
