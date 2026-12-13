"""Streamlit app: analyse your own stock portfolio and run the walk-forward DRL agent on it.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data.data_preprocessing import compute_technical_indicators, load_market_csv
from portfolio import charts
from portfolio.analytics import Holding, holdings_table, portfolio_values, price_panel, return_correlations, risk_metrics
from portfolio.drl import nifty_signal, portfolio_feature_frame, run_portfolio_agent
from portfolio.lookup import search_tickers
from portfolio.market import NIFTY_TICKER, VIX_TICKER, download_history, download_many
from walkforward.folds import generate_folds

ROOT = Path(__file__).resolve().parent
WF_RESULTS = ROOT / "results" / "walk_forward"
SAMPLE_PORTFOLIO = [
    ("RELIANCE.NS", "Reliance Industries", 40, 2410.0),
    ("TCS.NS", "Tata Consultancy Services", 15, 3520.0),
    ("HDFCBANK.NS", "HDFC Bank", 60, 1480.0),
    ("INFY.NS", "Infosys", 30, 1460.0),
]
HOLDING_COLUMNS = ["Symbol", "Name", "Quantity", "Avg buy price"]

st.set_page_config(page_title="Portfolio lab · NIFTY DRL", layout="wide")
st.markdown('<style>section[data-testid="stSidebar"] {width: 400px !important;}</style>', unsafe_allow_html=True)


# ---------- helpers ----------


def inr(x: float, decimals: int = 0) -> str:
    """Formats a number with Indian digit grouping, e.g. ₹12,34,567."""
    if x is None or not np.isfinite(x):
        return "—"
    sign = "-" if x < 0 else ""
    whole, _, frac = f"{abs(x):.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{sign}₹{whole}" + (f".{frac}" if frac else "")


def pct(x: float, decimals: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{decimals}f}%"


def empty_holdings() -> pd.DataFrame:
    return pd.DataFrame(
        {"Symbol": pd.Series(dtype=str), "Name": pd.Series(dtype=str), "Quantity": pd.Series(dtype=float), "Avg buy price": pd.Series(dtype=float)}
    )


def set_holdings(df: pd.DataFrame) -> None:
    st.session_state.holdings_base = df.reset_index(drop=True)
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1


def parse_holdings(df: pd.DataFrame) -> list[Holding]:
    out: dict[str, Holding] = {}
    for _, r in df.iterrows():
        sym = str(r.get("Symbol") or "").strip().upper()
        qty = pd.to_numeric(r.get("Quantity"), errors="coerce")
        if not sym or pd.isna(qty) or qty <= 0:
            continue
        price = pd.to_numeric(r.get("Avg buy price"), errors="coerce")
        price = 0.0 if pd.isna(price) else float(price)
        if sym in out:  # merge duplicates with a quantity-weighted buy price
            h = out[sym]
            total = h.quantity + qty
            h.avg_price = (h.avg_price * h.quantity + price * qty) / total if total else 0.0
            h.quantity = total
        else:
            out[sym] = Holding(sym, float(qty), price, str(r.get("Name") or sym))
    return list(out.values())


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_search(query: str) -> list[dict]:
    return [m.__dict__ | {"display": m.display} for m in search_tickers(query)]


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading price history from Yahoo Finance…")
def cached_histories(symbols: tuple[str, ...], start: str):
    histories, missing = download_many(list(symbols), start)
    nifty = download_history(NIFTY_TICKER, start)
    vix = download_history(VIX_TICKER, start)
    return histories, missing, nifty, vix


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_nifty_features() -> tuple[pd.DataFrame, str]:
    """Recent NIFTY + VIX indicators: live download, falling back to the bundled CSVs."""
    start = (pd.Timestamp.today() - pd.DateOffset(years=3)).strftime("%Y-%m-%d")
    try:
        nifty = download_history(NIFTY_TICKER, start)
        vix = download_history(VIX_TICKER, start)
        if not nifty.empty and not vix.empty:
            raw = nifty[["High", "Low", "Adj Close"]].copy()
            raw["VIX"] = vix["Adj Close"].reindex(raw.index).ffill()
            return compute_technical_indicators(raw.dropna()), "Yahoo Finance"
    except Exception:
        pass
    return compute_technical_indicators(load_market_csv()), "bundled CSV"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_nifty_signal() -> tuple[dict | None, str]:
    feats, source = cached_nifty_features()
    return nifty_signal(feats), source


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items, strict=True):
        # Signed deltas ("+1.2 pts", "-4.0%") are coloured; anything else is a neutral note.
        signed = isinstance(delta, str) and delta[:1] in "+-"
        col.metric(label, value, delta, delta_color="normal" if signed else "off", delta_arrow="auto" if signed else "off")


# ---------- sidebar: build the portfolio ----------

if "holdings_base" not in st.session_state:
    set_holdings(empty_holdings())

with st.sidebar:
    st.header("Your portfolio")

    query = st.text_input("Search a company or ticker", placeholder="HDFC Bank")
    if query.strip():
        matches = cached_search(query.strip())
        if matches:
            choice = st.selectbox("Matches (NSE listed first)", range(len(matches)), format_func=lambda i: matches[i]["display"])
            c1, c2 = st.columns(2)
            qty = c1.number_input("Quantity", min_value=0.0, value=10.0, step=1.0)
            price = c2.number_input("Avg buy price (₹)", min_value=0.0, value=0.0, step=1.0, help="Optional, used for profit and loss")
            if st.button("Add to portfolio", type="primary", width="stretch"):
                m = matches[choice]
                current = st.session_state.get("holdings_current", st.session_state.holdings_base)
                row = pd.DataFrame([{"Symbol": m["symbol"], "Name": m["name"], "Quantity": qty, "Avg buy price": price}])
                set_holdings(pd.concat([current, row], ignore_index=True))
                st.rerun()
        else:
            st.caption("No matches. Try another spelling, or the exact Yahoo symbol such as TCS.NS.")

    st.caption("Holdings (edit cells, or select rows and delete them)")
    edited = st.data_editor(
        st.session_state.holdings_base,
        key=f"holdings_editor_{st.session_state.editor_version}",
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_order=["Symbol", "Quantity", "Avg buy price"],
        column_config={
            "Symbol": st.column_config.TextColumn(required=True),
            "Quantity": st.column_config.NumberColumn(min_value=0.0, format="%.0f"),
            "Avg buy price": st.column_config.NumberColumn("Buy price", min_value=0.0, format="₹%.0f"),
        },
    )
    st.session_state.holdings_current = edited

    c1, c2 = st.columns(2)
    if c1.button("Load sample", width="stretch"):
        set_holdings(pd.DataFrame(SAMPLE_PORTFOLIO, columns=HOLDING_COLUMNS))
        st.rerun()
    if c2.button("Clear", width="stretch"):
        set_holdings(empty_holdings())
        st.rerun()

    with st.expander("Import from CSV"):
        st.caption("Columns: Symbol, Quantity, and optionally Avg buy price and Name.")
        upload = st.file_uploader("Holdings CSV", type="csv", label_visibility="collapsed")
        if upload is not None and st.button("Import", width="stretch"):
            df = pd.read_csv(upload)
            df.columns = [c.strip() for c in df.columns]
            renames = {c: "Avg buy price" for c in df.columns if c.lower().replace("_", " ") in ("avg buy price", "avg price", "buy price")}
            df = df.rename(columns=renames)
            for col in HOLDING_COLUMNS:
                if col not in df.columns:
                    df[col] = "" if col in ("Symbol", "Name") else 0.0
            set_holdings(df[HOLDING_COLUMNS])
            st.rerun()

    start_date = st.date_input("History from", value=pd.Timestamp("2010-01-01"), min_value=pd.Timestamp("2000-01-01"))

holdings = parse_holdings(edited)

st.title("Portfolio lab")
st.caption("Research prototype: historical analysis and a reinforcement-learning backtest. Nothing here is investment advice.")

tab_analytics, tab_agent, tab_research = st.tabs(["Analytics", "DRL agent", "Research: NIFTY walk-forward"])

# ---------- load data ----------

histories = missing = nifty = vix = None
if holdings:
    symbols = tuple(sorted(h.symbol for h in holdings))
    histories, missing, nifty, vix = cached_histories(symbols, pd.Timestamp(start_date).strftime("%Y-%m-%d"))
    if missing:
        st.warning(f"No price data found for: {', '.join(missing)}. Check the symbols (NSE ends in .NS, BSE in .BO).")
    holdings = [h for h in holdings if h.symbol in histories]

# ---------- analytics tab ----------

with tab_analytics:
    if not holdings:
        st.subheader("Start with your holdings")
        st.write("Search for a company in the sidebar and add it with the quantity you hold, or load the sample portfolio to look around.")
    else:
        panel = price_panel(histories)
        values = portfolio_values(panel, holdings)
        bench = nifty["Adj Close"] if nifty is not None and not nifty.empty else None
        latest = pd.Series({s: df["Adj Close"].iloc[-1] for s, df in histories.items()})
        # P&L uses the unadjusted close, which is what a broker statement shows.
        latest_close = pd.Series({s: df["Close"].iloc[-1] if "Close" in df else df["Adj Close"].iloc[-1] for s, df in histories.items()})
        table = holdings_table(holdings, latest_close)
        m = risk_metrics(values, bench.reindex(values.index).ffill() if bench is not None else None)

        invested = table["Invested"].sum(min_count=1)
        pnl = table["P&L"].sum(min_count=1)
        metric_row(
            [
                ("Current value", inr(table["Value"].sum()), None),
                ("Invested", inr(invested), None),
                ("Profit and loss", inr(pnl), f"{pnl / invested * 100:+.1f}%" if invested and np.isfinite(invested) else None),
                ("Holdings", str(len(holdings)), None),
            ]
        )
        st.caption(
            f"Analysis period {values.index[0]:%d %b %Y} to {values.index[-1]:%d %b %Y}, applying today's quantities to past prices "
            "(starts when your most recently listed stock began trading). Prices are dividend and split adjusted."
        )
        metric_row(
            [
                ("CAGR", pct(m["cagr_pct"]), None),
                ("Volatility (ann.)", pct(m["annualized_vol_pct"]), None),
                ("Max drawdown", pct(-m["max_drawdown_pct"]), None),
                ("Sharpe", f"{m['annualized_sharpe']:.2f}", None),
                ("Sortino", f"{m['annualized_sortino']:.2f}", None),
                ("Beta to NIFTY", f"{m['beta']:.2f}" if "beta" in m else "—", None),
            ]
        )

        series = {"Your portfolio": values}
        if bench is not None:
            series["NIFTY 50"] = bench
        colors = {"Your portfolio": charts.AGENT, "NIFTY 50": charts.BENCH}
        st.subheader("Growth vs NIFTY 50")
        log_scale = st.toggle("Log scale", value=False)
        st.plotly_chart(charts.rebased_comparison(series, colors, log=log_scale), width="stretch")
        st.plotly_chart(charts.drawdowns({k: v.reindex(values.index).ffill() for k, v in series.items()}, colors), width="stretch")

        st.subheader("Holdings")
        c1, c2 = st.columns([3, 2])
        c1.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Avg buy price": st.column_config.NumberColumn(format="₹%.2f"),
                "Last price": st.column_config.NumberColumn(format="₹%.2f"),
                "Value": st.column_config.NumberColumn(format="₹%.0f"),
                "Invested": st.column_config.NumberColumn(format="₹%.0f"),
                "P&L": st.column_config.NumberColumn(format="₹%.0f"),
                "P&L %": st.column_config.NumberColumn(format="%.1f%%"),
                "Weight %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        c2.plotly_chart(charts.allocation_donut(table), width="stretch")

        if len(holdings) > 1:
            st.subheader("Correlation of daily returns")
            st.plotly_chart(charts.correlation_heatmap(return_correlations(panel[[h.symbol for h in holdings]])), width="stretch")

        per_stock = pd.DataFrame(
            {s: risk_metrics(panel[s], bench.reindex(panel.index).ffill() if bench is not None else None) for s in panel.columns}
        ).T
        st.subheader("Per-stock risk")
        st.dataframe(
            per_stock[
                ["cagr_pct", "annualized_vol_pct", "max_drawdown_pct", "annualized_sharpe", "cvar_pct"] + (["beta"] if "beta" in per_stock else [])
            ].rename(
                columns={
                    "cagr_pct": "CAGR %",
                    "annualized_vol_pct": "Volatility %",
                    "max_drawdown_pct": "Max drawdown %",
                    "annualized_sharpe": "Sharpe",
                    "cvar_pct": "CVaR 95% (daily) %",
                    "beta": "Beta",
                }
            ),
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(format="%.2f")
                for c in ["CAGR %", "Volatility %", "Max drawdown %", "Sharpe", "CVaR 95% (daily) %", "Beta"]
            },
        )

# ---------- DRL agent tab ----------

with tab_agent:
    st.write(
        "The agent treats your whole portfolio as one asset and learns how much to keep in it versus cash (earning 6.5% a year). "
        "It is trained on 3 years and tested on the next, unseen year, rolling forward one year at a time. "
        "The curve below joins only those unseen test years."
    )
    if not holdings:
        st.info("Add holdings in the sidebar first.")
    elif vix is None or vix.empty:
        st.error("India VIX could not be downloaded, and the agent needs it as an input. Try again later.")
    else:
        features = portfolio_feature_frame(histories, holdings, vix)
        all_folds = generate_folds(features.index)

        if not all_folds:
            st.warning(
                f"Your portfolio's common history ({features.index[0]:%b %Y} to {features.index[-1]:%b %Y}) is too short for one "
                "3-year train plus 1-year test fold. Pick an earlier 'History from' date, or remove recently listed stocks. "
                "Meanwhile, here is the market-level signal from the NIFTY model."
            )
            signal, source = cached_nifty_signal()
            if signal:
                metric_row([("NIFTY model: invested", f"{signal['risky']:.0%}", None), ("NIFTY model: cash", f"{signal['cash']:.0%}", None)])
                st.caption(f"Model {signal['model']} (trained {signal['trained_on']}), data to {signal['as_of']} from {source}.")
            else:
                st.caption("No saved NIFTY walk-forward models found. Run `python walk_forward.py` to create them.")
        else:
            c1, c2, c3 = st.columns(3)
            if len(all_folds) > 1:
                n_folds = c1.slider("Test years to run (most recent)", 1, len(all_folds), min(5, len(all_folds)))
            else:
                n_folds = 1
                c1.metric("Test years available", "1")
            timesteps = c2.select_slider("Training steps per fold", options=[2000, 5000, 10000, 20000, 30000], value=10000)
            seed = c3.number_input("Seed", value=42, step=1)
            est = n_folds * timesteps / 900
            st.caption(
                f"{len(all_folds)} folds possible from {all_folds[0].train_start.year}. "
                f"Estimated time: about {max(1, round(est / 60))} min on a laptop CPU."
            )

            run_key = (tuple((h.symbol, h.quantity) for h in holdings), str(start_date), n_folds, timesteps, int(seed))
            if st.button("Run DRL agent", type="primary"):
                bar = st.progress(0.0, text="Starting…")

                def on_progress(i: int, n: int, fold, stage: str) -> None:
                    frac = (i - 1 + (0.9 if stage == "testing" else 0.0)) / n
                    bar.progress(frac, text=f"Fold {i} of {n}: {stage} ({fold.label})")

                result = run_portfolio_agent(features, timesteps=timesteps, max_folds=n_folds, seed=int(seed), progress=on_progress)
                bar.progress(1.0, text="Done")
                st.session_state.drl = {"key": run_key, "result": result}

            saved = st.session_state.get("drl")
            if saved and saved["key"] == run_key:
                r = saved["result"]
                s = r.summary
                metric_row(
                    [
                        ("Suggested invested now", f"{r.next_weights[0]:.0%}", f"{r.next_weights[-1]:.0%} in cash"),
                        ("Agent CAGR", pct(s["agent"]["cagr_pct"]), f"{s['agent']['cagr_pct'] - s['buy_hold']['cagr_pct']:+.1f} pts vs holding"),
                        ("Agent max drawdown", pct(-s["agent"]["max_drawdown_pct"]), f"holding: {pct(-s['buy_hold']['max_drawdown_pct'])}"),
                        ("Agent Sharpe", f"{s['agent']['annualized_sharpe']:.2f}", f"holding: {s['buy_hold']['annualized_sharpe']:.2f}"),
                        ("Years agent beat holding", f"{s['period']['agent_beat_buy_hold_folds']} of {s['period']['n_folds']}", None),
                    ]
                )
                st.plotly_chart(charts.walk_forward_equity(r.equity, [f.test_start for f in r.folds], "Hold your portfolio"), width="stretch")
                st.plotly_chart(charts.exposure(r.equity, "portfolio"), width="stretch")
                st.subheader("Per test year")
                st.dataframe(
                    r.fold_metrics[
                        [
                            "fold",
                            "train_start",
                            "train_end",
                            "test_start",
                            "test_end",
                            "agent_cumulative_return_pct",
                            "buy_hold_cumulative_return_pct",
                            "agent_max_drawdown_pct",
                            "buy_hold_max_drawdown_pct",
                            "avg_risky_weight",
                        ]
                    ].rename(
                        columns={
                            "agent_cumulative_return_pct": "Agent return %",
                            "buy_hold_cumulative_return_pct": "Hold return %",
                            "agent_max_drawdown_pct": "Agent MDD %",
                            "buy_hold_max_drawdown_pct": "Hold MDD %",
                            "avg_risky_weight": "Avg invested",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        c: st.column_config.NumberColumn(format="%.2f")
                        for c in ["Agent return %", "Hold return %", "Agent MDD %", "Hold MDD %", "Avg invested"]
                    },
                )
                st.caption(
                    "Training uses a 0.1% transaction cost per unit of turnover. "
                    "The suggested exposure is the last fold's model applied to the latest data."
                )

# ---------- research tab ----------

with tab_research:
    summary_path = WF_RESULTS / "summary.json"
    if not summary_path.exists():
        st.info("No NIFTY walk-forward results yet. Run `python walk_forward.py` to create them.")
    else:
        payload = json.loads(summary_path.read_text())
        s = payload["summary"]
        st.write(
            f"PPO agent allocating between NIFTY 50 and cash, trained on 3 years and tested on the next year, "
            f"{s['period']['n_folds']} folds from {s['period']['start']} to {s['period']['end']}."
        )
        metric_row(
            [
                ("Agent CAGR", pct(s["agent"]["cagr_pct"]), f"NIFTY: {pct(s['buy_hold']['cagr_pct'])}"),
                ("Agent max drawdown", pct(-s["agent"]["max_drawdown_pct"]), f"NIFTY: {pct(-s['buy_hold']['max_drawdown_pct'])}"),
                ("Agent Sharpe", f"{s['agent']['annualized_sharpe']:.2f}", f"NIFTY: {s['buy_hold']['annualized_sharpe']:.2f}"),
                ("Years agent beat NIFTY", f"{s['period']['agent_beat_buy_hold_folds']} of {s['period']['n_folds']}", None),
            ]
        )
        equity = pd.read_csv(WF_RESULTS / "equity_curve.csv", index_col="Date", parse_dates=True)
        folds = pd.read_csv(WF_RESULTS / "fold_metrics.csv")
        st.plotly_chart(charts.walk_forward_equity(equity, list(pd.to_datetime(folds["test_start"])), "Buy and hold NIFTY 50"), width="stretch")
        st.plotly_chart(charts.exposure(equity, "NIFTY"), width="stretch")
        st.dataframe(folds, hide_index=True, width="stretch")

        signal, source = cached_nifty_signal()
        if signal:
            st.caption(
                f"Latest NIFTY model ({signal['model']}, trained {signal['trained_on']}) suggests {signal['risky']:.0%} NIFTY / "
                f"{signal['cash']:.0%} cash, using data to {signal['as_of']} ({source})."
            )
