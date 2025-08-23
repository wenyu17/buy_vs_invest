import numbers

from bay_area_buy_vs_invest import quick_example


def test_quick_example_smoke():
    res = quick_example()
    assert isinstance(res, dict)
    assert "comparison" in res and isinstance(res["comparison"], dict)
    comp = res["comparison"]
    assert "buy_minus_invest_real" in comp
    assert isinstance(comp["buy_minus_invest_real"], numbers.Real)

