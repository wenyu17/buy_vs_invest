"""
QQQ DCA Backtester — extensible framework

Features
- Strategy base class with pluggable contribution planners
- Three built‑ins:
    1) EqualDailyStrategy
    2) EqualWeeklyStrategy(weekday="Wed")
    3) DipBoostDailyStrategy(threshold=-0.01, boost=2.0, max_end_of_year_loan_ok=True)
- Yearly budget X per calendar year, enforced exactly
- Borrow‑from‑future logic for DipBoostDailyStrategy (bounded by remaining year budget)
- Fractional shares, adjusted‑close prices (total‑return friendly)
- Metrics: final value, total invested, gain, simple CAGR, money‑weighted return (XIRR)
- Clean API to add your own strategies

Nomenclature:
- DCA: dollar cost averaging, an investment strategy where you invest a fixed amount of money at regular intervals, regardless of asset prices
- Adj Close: adjusted close price, stock price adjusted for all corporate actions such as stock splits, dividends, rights offerings, and mergers or spin-offs

Note: For total return, use adjusted close. If you pass raw close, dividends are ignored.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, List

import pandas as pd
import numpy as np
from pyxirr import xirr

try:
    import yfinance as yf  # optional; used in fetch_prices()
except Exception:  # pragma: no cover
    yf = None

# -------------------------- Utilities --------------------------

WEEKDAY_MAP = {
    "Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4,
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4,
}


def fetch_prices(ticker: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Fetch daily prices (Adj Close) via yfinance. Returns DataFrame with 'adj_close'.
    If yfinance is not available, raises an error.
    """
    if yf is None:
        raise RuntimeError("yfinance is not installed in this environment. Install with `pip install yfinance`. ")
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker}.")
    # Prefer Adj Close; fall back to Close
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    out = df[[col]].rename(columns={col: "adj_close"})
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out


def ensure_price_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize input price frame to have DatetimeIndex (UTC‑naive) and 'adj_close' column."""
    if "adj_close" not in df.columns:
        # try common alternatives
        for alt in ["Adj Close", "adjClose", "adj_close", "close", "Close"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "adj_close"})
                break
    if "adj_close" not in df.columns:
        raise ValueError("Price DataFrame must contain an 'adj_close' (or 'Adj Close'/'Close') column.")
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out.index = out.index.tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out[["adj_close"]]


def years_in_index(idx: pd.DatetimeIndex) -> List[int]:
    return sorted(pd.Index(idx.year).unique())


def make_constant_budgets(idx: pd.DatetimeIndex, annual_budget: float) -> Dict[int, float]:
    """Map each calendar year present in idx -> same budget value."""
    return {y: float(annual_budget) for y in years_in_index(idx)}


def make_growing_budgets(idx: pd.DatetimeIndex, start_budget: float, annual_growth: float) -> Dict[int, float]:
    """Map each calendar year present in idx -> budget that grows at a fixed rate.

    Parameters
    ----------
    idx : pd.DatetimeIndex
        Index of trading days spanning one or more calendar years.
    start_budget : float
        Budget for the first calendar year in `idx`.
    annual_growth : float
        Fixed growth rate per year, expressed as a decimal (e.g., 0.03 for 3%).

    Returns
    -------
    Dict[int, float]
        Mapping from year -> budget for that year, where
        budget(year_k) = start_budget * (1 + annual_growth) ** k,
        and k is the number of years since the first year in `idx` (k=0 for first year).
    """
    years = years_in_index(idx)
    if not years:
        return {}
    y0 = years[0]
    growth = float(annual_growth)
    base = float(start_budget)
    out: Dict[int, float] = {}
    for y in years:
        k = y - y0
        out[y] = base * (1.0 + growth) ** k
    return out


# -------------------------- Strategy API --------------------------

class Strategy(ABC):
    name: str = "BaseStrategy"

    @abstractmethod
    def plan_contributions(
            self,
            prices: pd.DataFrame,
            budgets_by_year: Dict[int, float],
    ) -> pd.Series:
        """Return a Series of cash contributions (>=0) indexed by trading day.
        Sum must equal each year's budget. Implementors should only reference the
        provided `prices.index` (trading days).
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# ---------- Built‑in strategies ----------

class EqualDailyStrategy(Strategy):
    name = "EqualDaily"

    def plan_contributions(self, prices: pd.DataFrame, budgets_by_year: Dict[int, float]) -> pd.Series:
        idx = prices.index
        out = pd.Series(0.0, index=idx)
        for y in years_in_index(idx):
            mask = idx.year == y
            days = mask.sum() # tot num of days
            if days == 0:
                continue
            out.loc[mask] = budgets_by_year.get(y, 0.0) / days
        return out


class EqualWeeklyStrategy(Strategy):
    """Invest the yearly budget evenly across all occurrences of `weekday` in each year.
    weekday can be 'Wed' or integer 0=Mon..4=Fri.
    If a given year has fewer occurrences (holidays), amounts are re‑evened across actual
    trading days matching that weekday.
    """
    name = "EqualWeekly"

    def __init__(self, weekday: "int | str" = "Wed"):
        if isinstance(weekday, str):
            if weekday not in WEEKDAY_MAP:
                raise ValueError(f"Unknown weekday '{weekday}'. Use one of {list(WEEKDAY_MAP)}")
            weekday = WEEKDAY_MAP[weekday]
        if weekday not in range(5):
            raise ValueError("weekday must be 0..4 (Mon..Fri)")
        self.weekday = int(weekday)

    def plan_contributions(self, prices: pd.DataFrame, budgets_by_year: Dict[int, float]) -> pd.Series:
        idx = prices.index
        out = pd.Series(0.0, index=idx)
        for y in years_in_index(idx):
            mask = (idx.year == y) & (idx.dayofweek == self.weekday)
            days = mask.sum()
            if days == 0:
                continue
            out.loc[mask] = budgets_by_year.get(y, 0.0) / days
        return out


class EqualBiweeklyStrategy(Strategy):
    """
    Invest the yearly budget evenly across every-other occurrence of `weekday` in each year.

    By default, uses the first such weekday in each year as the starting point.
    Flip the starting week with `start_offset` (0 = first occurrence, 1 = second occurrence).
    Only actual trading days are considered. If a target weekday is a market holiday,
    we do NOT shift to the next day; that year will simply have fewer buy days.
    """
    name = "EqualBiweekly"

    def __init__(self, weekday: "int | str" = "Wed", start_offset: int = 0):
        if isinstance(weekday, str):
            if weekday not in WEEKDAY_MAP:
                raise ValueError(f"Unknown weekday '{weekday}'. Use one of {list(WEEKDAY_MAP)}")
            weekday = WEEKDAY_MAP[weekday]
        if weekday not in range(5):
            raise ValueError("weekday must be 0..4 (Mon..Fri)")
        if start_offset not in (0, 1):
            raise ValueError("start_offset must be 0 or 1")
        self.weekday = int(weekday)
        self.start_offset = int(start_offset)

    def plan_contributions(self, prices: pd.DataFrame, budgets_by_year: Dict[int, float]) -> pd.Series:
        idx = prices.index
        out = pd.Series(0.0, index=idx)

        # Work year-by-year to ensure each year's contributions sum to that year's budget
        for y in years_in_index(idx):
            mask = (idx.year == y) & (idx.dayofweek == self.weekday)
            # indices of all chosen weekdays in this year
            pos = pd.Series(mask).to_numpy().nonzero()[0]
            if pos.size == 0:
                continue
            # take every other occurrence (biweekly), starting from start_offset
            pos = pos[self.start_offset::2]
            if pos.size == 0:
                continue
            amt = budgets_by_year.get(y, 0.0) / float(pos.size)
            out.iloc[pos] = amt

        return out

class LumpSumFirstDayStrategy(Strategy):
    """Invest the entire year's budget on the **first trading day** of each calendar year.

    Notes
    -----
    - Uses the first index entry per year from `prices.index` (trading days only).
    - If a year's budget is 0, no contribution is made for that year.
    """
    name = "LumpSumFirstDay"

    def plan_contributions(self, prices: pd.DataFrame, budgets_by_year: Dict[int, float]) -> pd.Series:
        idx = prices.index
        out = pd.Series(0.0, index=idx)
        for y in years_in_index(idx):
            mask = (idx.year == y)
            if not mask.any():
                continue
            first_pos = np.flatnonzero(mask)[0]
            out.iloc[first_pos] = budgets_by_year.get(y, 0.0)
        return out


class DipBoostDailyStrategy(Strategy):
    """Equal daily contributions, but after a dip (prev day return <= threshold),
    borrow from future days of the same calendar year to boost today's amount.

    Parameters
    ---------
    threshold : float
        Trigger on previous trading day's percent change (e.g., -0.01 for -1%).
    boost : float
        Target multiplier for today's base contribution when triggered (e.g., 2.0 doubles today).
    max_end_of_year_loan_ok : bool
        If False, strictly prevent ending a year with any outstanding borrow.
        When True (default), logic already caps borrowing so year ends flat.
    """
    name = "DipBoostDaily"

    def __init__(self, threshold: float = -0.01, boost: float = 2.0, max_end_of_year_loan_ok: bool = True):
        assert boost >= 1.0
        self.threshold = float(threshold)
        self.boost = float(boost)
        self.strict_year_end = not bool(max_end_of_year_loan_ok)

    def plan_contributions(self, prices: pd.DataFrame, budgets_by_year: Dict[int, float]) -> pd.Series:
        idx = prices.index
        base = EqualDailyStrategy().plan_contributions(prices, budgets_by_year)
        out = pd.Series(0.0, index=idx)

        # Compute *previous day's* return on adj_close (align so today's decision uses yesterday's change)
        ret_prev = prices["adj_close"].pct_change().shift(1).fillna(0.0)

        # Precompute per‑year total base and cumulative sums to know remaining future budget
        years = years_in_index(idx)
        base_cum = base.groupby(idx.year).cumsum()  # cumulative within year
        base_sum = base.groupby(idx.year).transform("sum")
        # remaining future budget *after* today
        base_remaining_after = base_sum - base_cum

        loan_balance = 0.0  # how much of future base we've already pulled forward (must be repaid by reducing future days)
        last_year = None

        for dt in idx:
            y = dt.year
            if last_year is None:
                last_year = y
            if y != last_year:
                # New calendar year: reset loan balance (it should be 0 by construction)
                if abs(loan_balance) > 1e-8 and self.strict_year_end:
                    raise RuntimeError(f"Year {last_year} ended with outstanding loan balance {loan_balance:.2f}.")
                loan_balance = 0.0
                last_year = y

            base_today = float(base.loc[dt])
            actual = base_today

            # First, repay any existing loan from prior dip boosts (since today is a 'future' day relative to them)
            repay = min(actual, loan_balance)
            if repay > 0:
                actual -= repay
                loan_balance -= repay

            # Then, decide whether to boost today based on yesterday's return
            _val = ret_prev.loc[dt]
            prev_ret = float(_val.iloc[-1]) if isinstance(_val, pd.Series) else float(_val)
            if prev_ret <= self.threshold and base_today > 0:
                desired_extra = base_today * (self.boost - 1.0)
                # Can't borrow more than what's left in the year's remaining base after today
                remain = float(base_remaining_after.loc[dt])
                extra = min(desired_extra, max(0.0, remain))
                if extra > 0:
                    actual += extra
                    loan_balance += extra

            out.loc[dt] = actual

        # Safety: ensure each year's sum equals its budget (numerical drift only)
        def _fix_year(group: pd.Series) -> pd.Series:
            y = group.index[0].year
            target = budgets_by_year.get(y, 0.0)
            diff = target - group.sum()
            if abs(diff) > 1e-6 and len(group) > 0:
                group.iloc[-1] += diff  # nudge last day of the year to hit exact budget
            return group

        out = out.groupby(out.index.year, group_keys=False).apply(_fix_year)
        return out


# -------------------------- Backtester --------------------------

@dataclass
class BacktestResult:
    strategy_name: str
    total_invested: float
    final_value: float
    gain: float # Final portfolio value minus total_invested (absolute profit/loss)
    cagr: Optional[float] # Heuristic CAGR proxy using average invested capital; prefer XIRR for accuracy
    xirr: Optional[float] # Money-weighted annualized return computed from dated cash flows (XIRR)
    shares: float # Total shares accumulated at end of backtest (fractional shares allowed)
    contributions: pd.Series  # daily contributions
    equity_curve: pd.Series  # portfolio value over time


def run_backtest(
        prices: pd.DataFrame,
        strategy: Strategy,
        annual_budget: float | Dict[int, float],
) -> BacktestResult:
    """Execute backtest with given strategy and annual budget.

    Parameters
    ----------
    prices : DataFrame with 'adj_close' and DatetimeIndex of trading days
    strategy : Strategy
    annual_budget : float or dict(year->budget)
    """
    prices = ensure_price_df(prices)
    idx = prices.index

    budgets_by_year = (
        make_constant_budgets(idx, float(annual_budget))
        if not isinstance(annual_budget, dict)
        else {int(k): float(v) for k, v in annual_budget.items()}
    )

    contrib = strategy.plan_contributions(prices, budgets_by_year)

    # Simulate fractional share accumulation at adj_close (close‑to‑close)
    shares = 0.0
    equity_curve = []
    for dt, row in prices.iterrows():
        px = float(row["adj_close"].values[0])
        amt = float(contrib.loc[dt])
        if amt < -1e-12:
            raise ValueError(f"Negative contribution on {dt.date()} not supported: {amt}")
        shares += 0.0 if px <= 0 else (amt / px) # we use adj_close to compute shares, meaning 1) we buy at the day's adj_close price and 2) dividents are re-invested. These are simplified assumptions
        equity_curve.append(shares * px)

    equity_curve = pd.Series(equity_curve, index=idx, name="equity")
    total_invested = float(contrib.sum())
    final_value = float(equity_curve.iloc[-1])
    gain = final_value - total_invested

    # Simple CAGR using start/end values and length in years, on invested capital proxy
    years = (idx[-1] - idx[0]).days / 365.2422
    cagr = None
    if total_invested > 0 and years > 0:
        # Money flows occur over time; a crude proxy is to treat average invested capital as half of total
        # (as if invested linearly). This is only a heuristic; prefer XIRR below.
        avg_invested_proxy = total_invested / 2.0
        if avg_invested_proxy > 0:
            cagr = (final_value / avg_invested_proxy) ** (1 / years) - 1

    # XIRR using actual dated cash flows (investments negative, terminal liquidation positive)
    cf_dates = list(idx) + [idx[-1]]
    cf_vals = list(-contrib.values) + [final_value]
    irr = xirr(cf_dates, cf_vals)

    return BacktestResult(
        strategy_name=strategy.name,
        total_invested=total_invested,
        final_value=final_value,
        gain=gain,
        cagr=cagr,
        xirr=irr,
        shares=shares,
        contributions=contrib,
        equity_curve=equity_curve,
    )


# -------------------------- Example usage --------------------------
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="QQQ dollar‑cost averaging backtester")
    p.add_argument("--ticker", default="QQQ")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--annual_budget", type=float, default=12000.0)
    p.add_argument("--annual_growth", type=float, default=None,
                   help="Annual growth rate for budget (e.g., 0.03 for 3%). If set, yearly budgets grow from --annual_budget.")
    p.add_argument("--weekday", default="Wed", help="For EqualWeeklyStrategy: Mon/Tue/Wed/Thu/Fri or 0..4")
    p.add_argument("--threshold", type=float, default=-0.02, help="Dip trigger (prev day return <= threshold)")
    p.add_argument("--boost", type=float, default=2.0, help="Dip boost multiplier of base daily contribution")
    args = p.parse_args()

    prices = fetch_prices(args.ticker, args.start, args.end)

    # Determine constant vs growing budgets parameter for backtest
    if args.annual_growth is not None:
        budgets_param = make_growing_budgets(prices.index, start_budget=args.annual_budget,
                                             annual_growth=args.annual_growth)
    else:
        budgets_param = args.annual_budget

    strategies: List[Strategy] = [
        EqualDailyStrategy(),
        EqualWeeklyStrategy(args.weekday if args.weekday is not None else "Wed"),
        EqualBiweeklyStrategy(args.weekday if args.weekday is not None else "Wed"),
        LumpSumFirstDayStrategy(),
        DipBoostDailyStrategy(threshold=args.threshold, boost=args.boost),
    ]

    for strat in strategies:
        res = run_backtest(prices, strat, annual_budget=budgets_param)
        print("\n==>", strat.name)
        if isinstance(budgets_param, dict):
            first_year = min(budgets_param)
            last_year = max(budgets_param)
            print(
                f"Budget: growing from ${budgets_param[first_year]:,.0f} in {first_year} to ${budgets_param[last_year]:,.0f} in {last_year} (growth={args.annual_growth:.2%})")
        else:
            print(f"Budget: constant ${budgets_param:,.0f} per year")
        print(f"Invested: ${res.total_invested:,.0f}")
        print(f"Final   : ${res.final_value:,.0f}")
        print(f"Gain    : ${res.gain:,.0f}")
        if res.cagr is not None:
            print(f"CAGR(pseudo): {res.cagr:.2%}")
        if res.xirr is not None:
            print(f"XIRR       : {res.xirr:.2%}")
    print("\nTip: To add your own strategy, subclass Strategy and implement plan_contributions().")
