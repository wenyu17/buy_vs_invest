import pandas as pd
import pytest

from trading_strategy import fetch_prices, xirr, years_in_index


def test_fetch_prices():
    ticker = 'QQQ'
    start = '2025-01-01'
    end = '2025-01-10'
    prices = fetch_prices(ticker, start, end)
    print(prices.columns)
    prices = prices['adj_close']['QQQ']
    expected_prices = [508.90, 517.23, 523.17, 513.84,
                       513.93]  # from yahoo finance (https://finance.yahoo.com/quote/QQQ/history/)
    for a, b in zip(prices, expected_prices):
        assert a == pytest.approx(b, rel=1e-2)


def test_xirr():
    # example link: https://support.microsoft.com/en-us/office/xirr-function-de1242ec-6477-445b-b11b-a303ad9adc9d
    dates = ['01-01-2008',
             '03-01-2008',
             '10-30-2008',
             '02-15-2009',
             '04-01-2009',
             ]
    cf_vals = [-10000,
               2750,
               4250,
               3250,
               2750,
               ]
    cf_dates = pd.to_datetime(dates, format="%m-%d-%Y")

    xirr_val = xirr(cf_dates, cf_vals) * 100
    assert xirr_val == pytest.approx(37.34, rel=1e-1)

    print(f'xirr = {xirr_val}')


def test_years_in_index():
    dates = ['01-01-2010',
             '03-01-2008',
             '10-30-2008',
             '02-15-2009',
             '04-01-2009',
             ]
    cf_dates = pd.to_datetime(dates, format="%m-%d-%Y")

    vals = years_in_index(cf_dates)
    expected_years = [2008, 2009, 2010]
    assert vals == expected_years
