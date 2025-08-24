from typing import Dict, Any
import numpy as np
from scipy.optimize import brentq  # robust root finder


from parameters import CurrentHomeParams, BuyParams, InvestParams, HorizonParams
from utils import monthly_rate, amortization_schedule, effective_deductible_interest, effective_property_tax_deduction

# ------------------------------
# Core Comparison
# ------------------------------

def simulate_buy_new_vs_invest(current: CurrentHomeParams,
                               buy: BuyParams,
                               invest: InvestParams,
                               horizon: HorizonParams) -> Dict[str, Any]:
    months = horizon.years * 12

    # --- NEW home loan & upfront ---
    loan_amount = buy.home_price * (1.0 - buy.down_payment_pct)
    points_cost = loan_amount * buy.points_pct
    closing_costs_buy = buy.home_price * buy.closing_costs_buy_pct
    upfront_buy_cash = buy.home_price * buy.down_payment_pct + points_cost + closing_costs_buy

    # Amortization for NEW home
    interest_m, principal_m, balances, monthly_payment = amortization_schedule(
        loan_amount, buy.mortgage_rate_annual, buy.mortgage_term_years, months
    )

    # NEW home market & assessed values
    m_app = monthly_rate(buy.appreciation_rate_annual)
    assessed_growth_m = monthly_rate(min(buy.appreciation_rate_annual, buy.prop13_assessed_growth_cap))
    market_values = np.zeros(months + 1); market_values[0] = buy.home_price
    assessed_values = np.zeros(months + 1); assessed_values[0] = buy.home_price
    for t in range(1, months + 1):
        market_values[t]  = market_values[t-1]  * (1 + m_app)
        assessed_values[t]= assessed_values[t-1]* (1 + assessed_growth_m)

    # NEW home recurring costs
    property_tax_annual = assessed_values[:-1] * buy.property_tax_rate
    property_tax_m = property_tax_annual / 12.0
    insurance_m = (market_values[:-1] * buy.insurance_rate) / 12.0
    maintenance_m = (market_values[:-1] * buy.maintenance_rate) / 12.0
    hoa_m = np.full(months, buy.hoa_monthly)

    # Tax savings on NEW home (simplified)
    ded_int_m = effective_deductible_interest(interest_m, loan_amount, buy.mortgage_interest_deduction_cap)
    ded_ptax_a = np.array([effective_property_tax_deduction(property_tax_annual[t], buy.property_tax_deduction_cap)
                           for t in range(months)])
    ded_ptax_m = ded_ptax_a / 12.0
    tax_savings_m = buy.marginal_income_tax_rate * (ded_int_m + ded_ptax_m)

    # --- Monthly outflows for each option ---
    # Option A (BUY NEW): pay NEW home owner costs; current home becomes rental -> net rental (after tax) offsets (or adds to) cash flow
    new_home_owner_outflow = monthly_payment + property_tax_m + insurance_m + maintenance_m + hoa_m - tax_savings_m

    # Current home as rental (only in BUY option)
    eff_collected_rent = current.expected_rent_monthly * (1 - current.vacancy_rate)
    mgmt_fee = eff_collected_rent * current.management_fee_rate
    routine_maint = current.expected_rent_monthly * current.maint_pct_of_rent
    rental_net_before_tax = eff_collected_rent - mgmt_fee - routine_maint - current.monthly_cost
    if rental_net_before_tax >= 0:
        rental_net_after_tax = rental_net_before_tax * (1 - current.tax_on_positive_net_rate)
    else:
        rental_net_after_tax = (rental_net_before_tax * (1 - current.tax_on_positive_net_rate)
                                if current.credit_tax_on_losses else rental_net_before_tax)

    # Buy option monthly outflow = new home cost - rental net (since rental net is an inflow if positive)
    buy_option_outflow_m = new_home_owner_outflow - rental_net_after_tax

    # Option B (INVEST INSTEAD): you keep current home as primary; monthly housing cost is your current cost
    invest_option_outflow_m = np.full(months, current.monthly_cost)

    # --- Investment side-accounts and surplus investing rule ---
    r_m = monthly_rate(invest.invest_return_annual)
    if invest.do_monte_carlo:
        rng = np.random.default_rng(invest.mc_seed)
        sigma_m = invest.invest_vol_annual / (12.0**0.5)
        returns_m = r_m + rng.normal(0.0, sigma_m, size=months)
    else:
        returns_m = np.full(months, r_m)

    buy_side_value = 0.0; buy_basis = 0.0
    inv_side_value = upfront_buy_cash  # “don’t buy” invests the upfront cash you would have used
    inv_basis = upfront_buy_cash

    for t in range(months):
        diff = buy_option_outflow_m[t] - invest_option_outflow_m[t]  # >0 means buying costs more this month
        if invest.invest_surplus_when_cheaper:
            if diff > 0:
                # Invest option cheaper -> invest diff on INVEST side
                inv_side_value = inv_side_value * (1 + returns_m[t]) + diff
                inv_basis += diff
                buy_side_value = buy_side_value * (1 + returns_m[t])
            elif diff < 0:
                # Buy option cheaper -> invest surplus on BUY side
                buy_side_value = buy_side_value * (1 + returns_m[t]) + (-diff)
                buy_basis += (-diff)
                inv_side_value = inv_side_value * (1 + returns_m[t])
            else:
                buy_side_value = buy_side_value * (1 + returns_m[t])
                inv_side_value = inv_side_value * (1 + returns_m[t])
        else:
            buy_side_value = buy_side_value * (1 + returns_m[t])
            inv_side_value = inv_side_value * (1 + returns_m[t])

    # End taxes on portfolio gains (simplified)
    def after_cg(final_value, basis, fed, st):
        """a helper function to calculate final value after excluding tax
        :param final_value: the ending portfolio value after compounding
        :param basis: how much money you actually contributed (the cost basis)
        :param fed: federal long-term capital gains tax rates
        :param st: state long-term capital gains tax rates.
        :return:
        """
        gains = max(0.0, final_value - basis)
        return final_value - gains * (fed + st)

    if buy.calc_unrealized_gain:
        buy_side_after_tax = buy_side_value
    else:
        buy_side_after_tax = after_cg(buy_side_value, buy_basis, invest.ltcg_federal, invest.ltcg_state)

    if invest.calc_unrealized_gain:
        inv_side_after_tax = inv_side_value
    else:
        inv_side_after_tax = after_cg(inv_side_value, inv_basis, invest.ltcg_federal, invest.ltcg_state)


    # Sell the NEW home at horizon (Option A only)
    sale_price = market_values[-1]
    remaining_balance = balances[-1]

    if buy.sell_home_at_horizon:
        gross_proceeds = sale_price * (1 - buy.sell_cost_pct) - remaining_balance
        # Capital gains on NEW home (simplified)
        exclusion = buy.primary_residence_exclusion if buy.primary_residence else 0.0
        housing_gain = max(0.0, sale_price - buy.home_price)
        taxable_gain = max(0.0, housing_gain - exclusion)
        home_capgains_tax = taxable_gain * (buy.ltcg_federal + buy.ltcg_state)
        net_sale_proceeds = gross_proceeds - home_capgains_tax
        kept_home_equity = 0.0
    else:
        # Keep the home: no sale, no selling costs, no cap-gains tax; include equity in net worth
        net_sale_proceeds = 0.0
        kept_home_equity = max(0.0, sale_price - remaining_balance)

    # Ending net worth (nominal)
    buy_networth_nominal = net_sale_proceeds + kept_home_equity + buy_side_after_tax
    invest_networth_nominal = inv_side_after_tax

    # Real (inflation-adjusted)
    infl = (1 + buy.inflation_rate_annual) ** horizon.years
    buy_networth_real = buy_networth_nominal / infl
    invest_networth_real = invest_networth_nominal / infl

    return {
        "config": {
            "current_home": current.__dict__,
            "buy_params": buy.__dict__,
            "invest_params": invest.__dict__,
            "horizon_years": horizon.years,
        },
        "streams": {
            "buy_option_outflow_m": buy_option_outflow_m,
            "invest_option_outflow_m": invest_option_outflow_m,
            "new_home_interest_m": interest_m,
            "new_home_principal_m": principal_m,
            "new_home_balance_m": balances,
        },
        "buy_option": {
            "new_home_monthly_payment_PI": float(monthly_payment),  # placeholder
            "upfront_buy_cash": float(upfront_buy_cash),
            "rental_net_after_tax_monthly": float(rental_net_after_tax),
            "net_sale_proceeds_new_home": float(net_sale_proceeds),
            "kept_home_equity_if_not_sold": float(kept_home_equity),
            "sell_home_at_horizon": bool(buy.sell_home_at_horizon),
            "buy_side_invest_after_tax": float(buy_side_after_tax),
            "ending_net_worth_nominal": float(buy_networth_nominal),
            "ending_net_worth_real": float(buy_networth_real),
        },
        "invest_option": {
            "upfront_invested": float(upfront_buy_cash),
            "invest_side_after_tax": float(inv_side_after_tax),
            "ending_net_worth_nominal": float(invest_networth_nominal),
            "ending_net_worth_real": float(invest_networth_real),
        },
        "comparison": {
            "buy_minus_invest_nominal": float(buy_networth_nominal - invest_networth_nominal),
            "buy_minus_invest_real": float(buy_networth_real - invest_networth_real),
        },
    }

def break_even_invest_return(current,
                             buy,
                             invest,
                             horizon):
    """
    Find the annual investment return rate needed
    to break even with buying a home.
    """
    def f(r):
        # Use your existing simulation logic
        # Here we assume you already have a function that computes
        # buy_minus_invest_real given params
        invest.invest_return_annual = r
        return simulate_buy_new_vs_invest(current, buy, invest, horizon)['comparison']['buy_minus_invest_real']

    # Solve between 0% and, say, 20% annual return
    r_solution = brentq(f, -0.1, 0.40)
    return r_solution


# --------------- Quick example with your numbers ---------------

def quick_example() -> Dict[str, Any]:
    current = CurrentHomeParams(
        monthly_cost=4500.0,
        expected_rent_monthly=3800.0,
        vacancy_rate=0.05,
        management_fee_rate=0.00,
        maint_pct_of_rent=0.05,
        tax_on_positive_net_rate=0.30,
        credit_tax_on_losses=False,   # set True if you can use rental losses
    )

    buy = BuyParams(
        home_price=1_500_000,
        down_payment_pct=0.20,
        mortgage_rate_annual=0.0675,
        mortgage_term_years=30,
        points_pct=0.0,
        closing_costs_buy_pct=0.02,
        property_tax_rate=0.012,
        prop13_assessed_growth_cap=0.02,
        insurance_rate=0.003,
        hoa_monthly=0.0,
        maintenance_rate=0.01,
        appreciation_rate_annual=0.06,
        sell_cost_pct=0.05,
        marginal_income_tax_rate=0.35,
        mortgage_interest_deduction_cap=750_000.0,
        property_tax_deduction_cap=10_000.0,
        primary_residence=True,
        primary_residence_exclusion=500_000.0,
        ltcg_federal=0.15,
        ltcg_state=0.093,
        inflation_rate_annual=0.02,
    )

    invest = InvestParams(
        invest_return_annual=0.07,
        invest_vol_annual=0.15,
        do_monte_carlo=False,
        mc_seed=42,
        ltcg_federal=0.15,
        ltcg_state=0.093,
        invest_surplus_when_cheaper=True,
    )

    horizon = HorizonParams(years=10)

    return simulate_buy_new_vs_invest(current, buy, invest, horizon)


if __name__ == "__main__":
    res = quick_example()
    comp = res["comparison"]
    print("=== Buy-New vs Invest (Nominal $) ===")
    print(f"Buy - Invest (Nominal): ${comp['buy_minus_invest_nominal']:,.0f}")
    print(f"Buy - Invest (Real):    ${comp['buy_minus_invest_real']:,.0f}")