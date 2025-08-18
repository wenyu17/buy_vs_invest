from typing import Tuple

import numpy as np


# ------------------------------
# Utilities
# ------------------------------


def monthly_rate(annual_rate: float) -> float:
    """
    Convert annual rate to monthly rate
    :param annual_rate: float
    :return:
    """
    return (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0


def amortization_schedule(loan_amount: float, apr: float, term_years: int, months: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    r = monthly_rate(apr)
    n = term_years * 12
    if r == 0:
        payment = loan_amount / n
    else:
        payment = loan_amount * (r / (1 - (1 + r) ** (-n)))

    balance = loan_amount
    interest_paid = np.zeros(months)
    principal_paid = np.zeros(months)
    balances = np.zeros(months)

    for t in range(months):
        interest = balance * r
        principal = payment - interest
        if principal > balance:
            principal = balance
        interest_paid[t] = interest
        principal_paid[t] = principal
        balance -= principal
        balances[t] = balance

    return interest_paid, principal_paid, balances, payment


def effective_deductible_interest(interest_monthly, loan_amount, cap: float):
    """
    This function models the mortgage interest deduction (MID) cap
    :param interest_monthly: array of actual monthly interest paid on your mortgage.
    :param loan_amount: the original size of your loan (principal at origination)
    :param cap: float, maximum amount of loan principal eligible for the deduction (e.g. $750k)
    :return: the deductible portion of your interest stream
    """
    scale = min(1.0, cap / loan_amount) if loan_amount > 0 else 0.0
    return interest_monthly * scale


def effective_property_tax_deduction(property_tax_annual, cap):
    return min(property_tax_annual, cap)




