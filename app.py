# app.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import yfinance as yf
from openai import OpenAI
from typing import Dict, Any

# =========================
# 0. Streamlit & LLM config
# =========================

st.set_page_config(
    page_title="Research Analyst Agent",
    page_icon="📊",
    layout="wide",
)

# OpenAI-compatible local client (LM Studio / other local server)
# Change base_url/model if your local setup is different.
client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="not-needed",  # dummy – most local servers ignore this
)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call your local LLM via an OpenAI-compatible endpoint."""
    response = client.chat.completions.create(
        model="meta-llama-3.1-8b-instruct",  # <-- change to your local model name if needed
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content


# =========================
# 1. Data loading with yfinance
# =========================

@st.cache_data(show_spinner=False)
def load_price_data(ticker: str, years: int = 5) -> pd.DataFrame:
    """
    Load daily price data for a ticker using yfinance.
    Returns columns: ['date', 'close'].
    """
    period = f"{years}y" if years > 0 else "max"
    df = yf.download(ticker, period=period, interval="1d", progress=False)

    if df.empty:
        raise ValueError(f"No price data returned for {ticker}.")

    df = df.reset_index()
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError("Unexpected price data format from yfinance.")

    df = df.rename(columns={"Date": "date", "Close": "close"})
    return df[["date", "close"]].sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_fundamentals(ticker: str) -> pd.DataFrame:
    """
    Robust fundamentals loader using yfinance.
    Handles missing fields or naming variations gracefully.
    Returns DataFrame: fiscal_year, revenue, net_income, total_assets, total_equity
    """
    stock = yf.Ticker(ticker)

    fin = stock.financials
    bs = stock.balance_sheet

    if fin is None or fin.empty:
        raise ValueError(f"No financials available for {ticker}.")
    if bs is None or bs.empty:
        raise ValueError(f"No balance sheet available for {ticker}.")

    fin_t = fin.T
    bs_t = bs.T

    common_index = fin_t.index.intersection(bs_t.index)
    if common_index.empty:
        raise ValueError(f"Could not align income statement and balance sheet for {ticker}.")

    fin_t = fin_t.loc[common_index]
    bs_t = bs_t.loc[common_index]

    # Helper: try multiple possible column names and variants
    def pick_column(df, candidates):
        for base in candidates:
            variants = [
                base,
                base.replace(" ", ""),
                base.replace("_", " "),
                base.lower(),
                base.title(),
                base.replace("Stockholder", "Shareholder"),
                base.replace("Stockholders", "Shareholders"),
            ]
            for col in df.columns:
                if col in variants:
                    return df[col]
        return None

    df = pd.DataFrame(index=common_index)
    df["fiscal_year"] = df.index.year

    # Try different names for each field
    revenue = pick_column(fin_t, ["Total Revenue", "Revenue"])
    net_income = pick_column(fin_t, ["Net Income", "NetIncome"])
    total_assets = pick_column(bs_t, ["Total Assets"])
    total_equity = pick_column(
        bs_t,
        ["Total Stockholder Equity", "Total Shareholder Equity", "Total Equity"],
    )

    df["revenue"] = revenue
    df["net_income"] = net_income
    df["total_assets"] = total_assets
    df["total_equity"] = total_equity
    
    # 🔹 Ensure numeric types
    numeric_cols = ["revenue", "net_income", "total_assets", "total_equity"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep only rows where we at least have revenue and net income
    df = df.dropna(subset=["revenue", "net_income"], how="any")

    if df.empty:
        raise ValueError(f"Fundamentals for {ticker} exist but essential fields are missing.")

    df = df.sort_values("fiscal_year").reset_index(drop=True)
    return df





# =========================
# 2. Analysis tools
# =========================

def compute_ratios(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute basic financial ratios and trends.
    Adds:
      - revenue_growth
      - net_margin
      - roe
      - roa
    """
    df = fund_df.copy()

    # Growth rates
    df["revenue_growth"] = df["revenue"].pct_change()

    # Profitability
    df["net_margin"] = df["net_income"] / df["revenue"]

    # Returns
    df["roe"] = df["net_income"] / df["total_equity"]
    df["roa"] = df["net_income"] / df["total_assets"]

    return df


def summarize_latest_ratios(ratio_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Grab the most recent year’s ratios and some history stats.
    """
    latest = ratio_df.iloc[-1]

    def safe_float(x):
        try:
            return float(x)
        except Exception:
            return None

    summary = {
        "latest_year": int(latest["fiscal_year"]),
        "latest_revenue": safe_float(latest["revenue"]),
        "latest_net_income": safe_float(latest["net_income"]),
        "latest_revenue_growth": safe_float(latest["revenue_growth"]),
        "latest_net_margin": safe_float(latest["net_margin"]),
        "latest_roe": safe_float(latest["roe"]),
        "latest_roa": safe_float(latest["roa"]),
        "avg_revenue_growth_5y": safe_float(
            ratio_df["revenue_growth"].tail(5).mean(skipna=True)
        ),
        "avg_net_margin_5y": safe_float(
            ratio_df["net_margin"].tail(5).mean(skipna=True)
        ),
        "avg_roe_5y": safe_float(
            ratio_df["roe"].tail(5).mean(skipna=True)
        ),
    }

    return summary


# =========================
# 3. Charting tools
# =========================

def plot_revenue_and_income(ratio_df: pd.DataFrame, ticker: str):
    """Plot revenue and net income over time and return the matplotlib figure."""
    fig, ax = plt.subplots()
    ax.plot(ratio_df["fiscal_year"], ratio_df["revenue"], marker="o", label="Revenue")
    ax.plot(
        ratio_df["fiscal_year"],
        ratio_df["net_income"],
        marker="o",
        label="Net Income",
    )
    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Amount")
    ax.set_title(f"{ticker} Revenue & Net Income")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_price_history(price_df: pd.DataFrame, ticker: str):
    """Plot closing price history and return the matplotlib figure."""
    fig, ax = plt.subplots()
    ax.plot(price_df["date"], price_df["close"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.set_title(f"{ticker} Price History")
    fig.tight_layout()
    return fig


# =========================
# 4. LLM prompt builder
# =========================

def build_llm_prompt(
    ticker: str,
    ratios_df: pd.DataFrame,
    ratio_summary: Dict[str, Any],
    price_df: pd.DataFrame,
) -> str:
    """
    Build the user prompt describing the analysis we've done.
    All numeric formatting is done via a safe helper to avoid
    'unsupported format string passed to Series.format' errors.
    """
    def safe_num(x, digits=2):
        try:
            return f"{float(x):.{digits}f}"
        except Exception:
            return "N/A"

    lines = []
    lines.append(f"Ticker: {ticker}")
    lines.append("")

    # ---- Latest snapshot ----
    lines.append("Latest financial snapshot:")
    for k, v in ratio_summary.items():
        # Try to pretty-format numbers; leave others as-is
        if isinstance(v, (int, float, np.floating)):
            lines.append(f"- {k}: {safe_num(v, 4)}")
        else:
            lines.append(f"- {k}: {v}")
    lines.append("")

    # ---- Historical ratios ----
    lines.append("Historical ratios (last few years):")
    tail = ratios_df[
        [
            "fiscal_year",
            "revenue",
            "net_income",
            "revenue_growth",
            "net_margin",
            "roe",
            "roa",
        ]
    ].tail(5)
    # Let pandas handle this; no custom formatting here
    lines.append(tail.to_string(index=False))
    lines.append("")

    # ---- Price history summary ----
    lines.append("Price history summary:")
    lines.append(f"- Start date: {price_df['date'].min().date()}")
    lines.append(f"- End date: {price_df['date'].max().date()}")
    lines.append(f"- Min close: {safe_num(price_df['close'].min())}")
    lines.append(f"- Max close: {safe_num(price_df['close'].max())}")
    lines.append(f"- Last close: {safe_num(price_df['close'].iloc[-1])}")

    return "\n".join(lines)



def generate_investment_memo(
    ticker: str,
    ratio_summary: Dict[str, Any],
    ratios_df: pd.DataFrame,
    price_df: pd.DataFrame,
) -> str:
    """
    Use the LLM to generate a structured investment memo based on the analysis.
    """
    system_prompt = (
        "You are a professional equity research analyst. "
        "Write clear, concise, and well-structured investment memos for public equities. "
        "Avoid making definitive buy/sell recommendations; instead, discuss strengths, "
        "weaknesses, and overall lean (e.g., leaning positive/neutral/negative)."
    )

    user_prompt = (
        "Using the following analysis, write an investment memo with sections:\n"
        "1. Company & Business Overview (only what can be inferred from the numbers; "
        "if limited, explicitly say so)\n"
        "2. Historical Performance (revenue & net income trends)\n"
        "3. Financial Health & Profitability (margins, ROE, ROA)\n"
        "4. Price Behavior (high-level observations, no price targets)\n"
        "5. Overall Assessment (strengths, weaknesses, and overall lean)\n\n"
        "Analysis data:\n\n"
        f"{build_llm_prompt(ticker, ratios_df, ratio_summary, price_df)}\n\n"
        "Do not invent specific products, business segments, or strategic details "
        "that are not implied by the numbers. Focus on patterns and magnitude."
    )
    st.caption("⚠️ This memo is generated by an AI model based on public financial data and is not investment advice.")
    return call_llm(system_prompt, user_prompt)




# =========================
# 5. Streamlit UI
# =========================

def main():
    st.title("📊 Research Analyst Agent")
    st.caption("Agentic AI tool for fundamental + price analysis and memo generation (yfinance + local LLM).")

    st.sidebar.header("Configuration")

    ticker = st.sidebar.text_input(
        "Ticker symbol",
        value="AAPL",
        help="Any Yahoo Finance ticker (e.g., AAPL, MSFT, TSLA, ^GSPC).",
    ).upper()

    years = st.sidebar.slider(
        "Years of price history",
        min_value=1,
        max_value=10,
        value=5,
    )

    run_button = st.sidebar.button("Run Analysis 🚀")

    if not run_button:
        st.info("👈 Enter a ticker and click **Run Analysis 🚀** to fetch data from Yahoo Finance.")
        return

    try:
        with st.spinner(f"Fetching data for {ticker} from Yahoo Finance..."):
            price_df = load_price_data(ticker, years=years)
            fund_df = load_fundamentals(ticker)

        with st.spinner("Computing ratios and summaries..."):
            ratios_df = compute_ratios(fund_df)
            ratio_summary = summarize_latest_ratios(ratios_df)

        st.subheader(f"Overview for {ticker}")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Price History")
            fig_price = plot_price_history(price_df, ticker)
            st.pyplot(fig_price)
            st.markdown("Latest daily prices:")
            st.dataframe(price_df.tail(10), use_container_width=True)

        with col2:
            st.markdown("#### Revenue & Net Income (Annual)")
            fig_fin = plot_revenue_and_income(ratios_df, ticker)
            st.pyplot(fig_fin)
            st.markdown("Latest fundamentals (last 5 years):")
            st.dataframe(ratios_df.tail(5), use_container_width=True)

        st.markdown("---")
        st.markdown("### Ratio Summary")
        st.json(ratio_summary)

        with st.spinner("Generating investment memo with local LLM..."):
            memo_text = generate_investment_memo(
                ticker=ticker,
                ratio_summary=ratio_summary,
                ratios_df=ratios_df,
                price_df=price_df,
            )

        st.markdown("---")
        st.markdown("### 📝 Investment Memo")
        st.markdown(memo_text)

    except Exception as e:
        st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
