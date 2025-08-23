import numpy as np
import pytest

from utils import monthly_rate, amortization_schedule


def test_monthly_rate_known_value():
    # 12% nominal annual -> known monthly compounding rate
    r = monthly_rate(0.12)
    assert r == pytest.approx(0.009488792934583048, rel=1e-12, abs=1e-12)


def test_amortization_schedule_shapes_and_payment():
    loan = 100_000.0
    apr = 0.06
    term_years = 30
    n = term_years * 12
    interest_m, principal_m, balances, payment = amortization_schedule(
        loan, apr, term_years, n
    )

    # Shapes
    assert len(interest_m) == n
    assert len(principal_m) == n
    assert len(balances) == n

    # Payment formula check
    r = monthly_rate(apr)
    expected_payment = loan * (r / (1 - (1 + r) ** (-n)))
    assert payment == pytest.approx(expected_payment, rel=1e-12)

    # First month interest equals loan * r
    assert interest_m[0] == pytest.approx(loan * r, rel=1e-12)

    # Balances decrease and end near zero
    assert np.all(np.diff(balances) <= 1e-9)
    assert balances[-1] == pytest.approx(0.0, abs=1e-2)

    # Cash flow consistency: sum principal equals loan (up to rounding)
    assert np.sum(principal_m) == pytest.approx(loan, abs=1e-2)

