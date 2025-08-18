from dataclasses import dataclass
from typing import Optional


# ------------------------------
# Parameter Dataclasses
# ------------------------------

@dataclass
class CurrentHomeParams:
    # Your existing home (primary if you don't buy; rental if you do buy)
    monthly_cost: float = 4500.0                # your all-in monthly cost today
    expected_rent_monthly: float = 3800.0       # rent you can charge when you buy the new home
    vacancy_rate: float = 0.05                  # fraction of time vacant
    management_fee_rate: float = 0.00           # % of collected rent
    maint_pct_of_rent: float = 0.05             # routine maintenance as % of rent
    tax_on_positive_net_rate: float = 0.30      # tax rate applied to positive rental profit
    credit_tax_on_losses: bool = False          # if True, negative rental cashflow yields a tax benefit at same rate


@dataclass
class BuyParams:
    # New home purchase & loan
    home_price: float = 1_500_000.0
    down_payment_pct: float = 0.20
    mortgage_rate_annual: float = 0.0675
    mortgage_term_years: int = 30
    points_pct: float = 0.0
    closing_costs_buy_pct: float = 0.02

    # Ongoing costs for the NEW home
    property_tax_rate: float = 0.012
    prop13_assessed_growth_cap: float = 0.02 # CA Proposition 13 limits how quickly your home's assessed value can increase per year
    insurance_rate: float = 0.003
    hoa_monthly: float = 0.0
    maintenance_rate: float = 0.01

    # Value dynamics & sale (NEW home only)
    appreciation_rate_annual: float = 0.07
    sell_cost_pct: float = 0.05

    # Taxes (simplified; used for MID + SALT on NEW home)
    marginal_income_tax_rate: float = 0.35
    mortgage_interest_deduction_cap: float = 750_000.0
    property_tax_deduction_cap: float = 10_000.0

    # Capital gains (on NEW home sale)
    primary_residence: bool = True
    primary_residence_exclusion: float = 500_000.0 # U.S. Rule (Section 121 exclusion) If you sell a property that has
    # been your primary residence for at least 2 of the last 5 years, the IRS lets you exclude some of the capital gain
    # from taxes which is 500k for married couple
    ltcg_federal: float = 0.15
    ltcg_state: float = 0.093

    # Inflation
    inflation_rate_annual: float = 0.02
    sell_home_at_horizon: bool = False  # if False, keep the home at horizon (no sale); equity is included in net worth

    # Tax
    calc_unrealized_gain: bool = True # if true, assume you do not liquidate the portfolio at horizon



@dataclass
class InvestParams:
    # Market investing (for "don’t buy" option)
    invest_return_annual: float = 0.07
    invest_vol_annual: float = 0.15 # annual volatility (std) of return
    do_monte_carlo: bool = False
    mc_seed: Optional[int] = 42

    # Capital gains on portfolio (end-only simplified tax)
    ltcg_federal: float = 0.15 # long-term capital gain tax
    ltcg_state: float = 0.093

    # Behavior
    invest_surplus_when_cheaper: bool = True  # invest the monthly difference

    # Tax
    calc_unrealized_gain: bool = True # if true, assume you do not liquidate the portfolio at horizon


@dataclass
class HorizonParams:
    years: int = 10
