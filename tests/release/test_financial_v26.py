"""Reference values for the Financial agent (v2.6 checklist: decimal-exact arithmetic,
cashflow/valuation fixtures, as-of market data, forecast skill, assumptions, no trading
authority).

Every expected value below is derived independently (closed form or textbook definition),
not read off the implementation.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

EUR = lambda amount: {"amount": str(amount), "currency": "EUR"}  # noqa: E731
EFFECTIVE = lambda value: {"value": str(value), "convention": "effective"}  # noqa: E731
SOURCE = lambda moment: {"source_id": "demo", "retrieved_at": moment}  # noqa: E731


def observation(moment: str, value) -> dict:
    return {
        "instrument_id": "ABC.X", "field_name": "close", "value": str(value),
        "observed_at": moment, "source": SOURCE(moment), "currency": "EUR",
    }


@pytest.fixture(scope="module")
def agent():
    pytest.importorskip("numpy")
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("financial")
    created.perform_task({
        "request_id": "seed", "domain": "data", "operation": "ingest_observations",
        "parameters": {"observations": [
            observation("2024-01-01T00:00:00Z", 100),
            observation("2024-01-02T00:00:00Z", 101),
            observation("2024-01-03T00:00:00Z", 103),
        ]},
    })
    try:
        yield created
    finally:
        created.shutdown()


def call(agent, operation: str, **parameters) -> dict:
    domain, name = operation.split(".", 1)
    return agent.perform_task({
        "request_id": f"req-{name}", "domain": domain, "operation": name, "parameters": parameters
    })


def value_of(agent, operation: str, **parameters):
    result = call(agent, operation, **parameters)
    assert result["success"] is True, result["diagnostics"].get("message")
    return result["result"]


def amount_of(payload) -> Decimal:
    return Decimal(payload["amount"])


def test_present_value_matches_the_closed_form(agent) -> None:
    # 1000 / 1.05 over exactly one ACT/365F year. The agent works at its configured precision,
    # which is higher than this context's default, so the comparison allows for that.
    result = value_of(agent, "calculation.present_value", future=EUR(1000), rate=EFFECTIVE("0.05"),
                      start="2025-01-01", end="2026-01-01")
    assert abs(amount_of(result["present_value"]) - Decimal(1000) / Decimal("1.05")) < Decimal("1e-25")


def test_loan_payment_matches_the_annuity_formula(agent) -> None:
    # 300000 at 6% nominal compounded monthly over 360 periods: P*r/(1-(1+r)^-n), r = 0.005.
    result = value_of(agent, "calculation.loan_payment", principal=EUR(300000),
                      rate={"value": "0.06", "convention": "nominal", "periods_per_year": 12},
                      periods=360, periods_per_year=12)
    rate = Decimal("0.005")
    expected = Decimal(300000) * rate / (1 - (1 + rate) ** -360)
    assert abs(amount_of(result["payment"]) - expected) < Decimal("1e-20")


def test_an_amortization_schedule_repays_exactly_the_principal(agent) -> None:
    result = value_of(agent, "calculation.amortization_schedule", principal=EUR(1200),
                      rate=EFFECTIVE("0.12"), periods=12, periods_per_year=12)
    schedule = result["schedule"] if "schedule" in result else result[next(iter(result))]
    repaid = sum((amount_of(row["principal"]) for row in schedule), Decimal(0))
    assert repaid == Decimal(1200)
    assert amount_of(schedule[-1]["balance"]) == 0


def test_net_present_value_matches_discounting_each_flow(agent) -> None:
    flows = [{"on_date": "2024-01-01", "amount": EUR(-1000)}] + [
        {"on_date": f"{2025 + index}-01-01", "amount": EUR(500)} for index in range(3)
    ]
    result = value_of(agent, "calculation.net_present_value", flows=flows,
                      rate=EFFECTIVE("0.10"), valuation_date="2024-01-01")
    expected = Decimal(-1000)
    for days in (366, 731, 1096):  # 2024 is a leap year; the convention is ACT/365F
        expected += Decimal(500) * (Decimal("1.1") ** (-Decimal(days) / Decimal(365)))
    assert abs(amount_of(result["net_present_value"]) - expected) < Decimal("1e-25")


def test_xirr_inverts_the_discounting_it_reports(agent) -> None:
    flows = [{"on_date": "2024-01-01", "amount": EUR(-1000)}, {"on_date": "2025-01-01", "amount": EUR(1100)}]
    rate = value_of(agent, "calculation.xirr", flows=flows)["xirr"]
    # 366/365 years at the reported rate must return the 10% total.
    grown = (1 + Decimal(rate["value"])) ** (Decimal(366) / Decimal(365))
    assert abs(grown - Decimal("1.1")) < Decimal("1e-12")


@pytest.mark.parametrize("convention,expected", [
    ("act/365f", Decimal(365) / Decimal(365)),
    ("act/360", Decimal(365) / Decimal(360)),
    ("act/act-isda", Decimal(365) / Decimal(366)),
    ("30/360-us", Decimal(360) / Decimal(360)),
    ("30e/360", Decimal(359) / Decimal(360)),
])
def test_year_fractions_follow_their_conventions(agent, convention, expected) -> None:
    result = value_of(agent, "calculation.year_fraction", start="2024-01-01", end="2024-12-31",
                      convention=convention)
    assert abs(Decimal(result["year_fraction"]) - expected) < Decimal("1e-25")


def test_gordon_terminal_value_is_the_growing_perpetuity(agent) -> None:
    result = value_of(agent, "valuation.gordon_terminal_value", next_annual_cashflow=EUR(100),
                      discount_rate=EFFECTIVE("0.08"), annual_growth="0.03",
                      terminal_date="2025-01-01", valuation_date="2025-01-01")
    assert amount_of(result["terminal_value"]) == Decimal(100) / (Decimal("0.08") - Decimal("0.03"))


def test_value_at_risk_and_expected_shortfall_use_the_stated_method(agent) -> None:
    returns = [str(r) for r in (-0.10, -0.05, -0.02, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)]
    result = value_of(agent, "valuation.historical_var_es", returns=returns,
                      exposure=EUR(100), confidence="0.9")["risk"]
    # Losses sorted: -6 -5 -4 -3 -2 -1 0 2 5 10; nearest rank ceil(0.9*10) = 9 -> 5.
    assert amount_of(result["value_at_risk"]) == 5
    # Tail mass (1-0.9)*10 = 1 observation -> the worst loss.
    assert amount_of(result["expected_shortfall"]) == 10
    assert amount_of(result["expected_shortfall"]) >= amount_of(result["value_at_risk"])


def test_maximum_drawdown_is_measured_from_the_running_peak(agent) -> None:
    result = value_of(agent, "valuation.maximum_drawdown", returns=["0.1", "-0.2", "0.05"])["drawdown"]
    assert Decimal(result["maximum_drawdown"]) == Decimal("0.2")
    assert result["peak_index"] == 0 and result["trough_index"] == 1


def test_a_constant_return_series_has_no_volatility_and_no_sharpe_ratio(agent) -> None:
    result = value_of(agent, "portfolio.return_statistics", returns=["0.01"] * 5,
                      periods_per_year=252)["statistics"]
    assert Decimal(result["volatility"]) == 0
    assert result["sharpe_ratio"] is None  # not infinity, and not silently zero


def test_modified_dietz_weights_the_flow_by_its_time_in_the_period(agent) -> None:
    result = value_of(
        agent, "portfolio.modified_dietz_return",
        begin={"at": "2024-01-01T00:00:00Z", "value": EUR(100)},
        end={"at": "2024-12-31T00:00:00Z", "value": EUR(120)},
        flows=[{"at": "2024-07-01T00:00:00Z", "amount": EUR(10)}],
    )
    weight = Decimal(365 - 182) / Decimal(365)
    expected = Decimal(10) / (Decimal(100) + Decimal(10) * weight)
    assert abs(Decimal(result["modified_dietz_return"]) - expected) < Decimal("1e-20")


def test_the_real_rate_is_the_fisher_relation(agent) -> None:
    result = value_of(agent, "economics.real_effective_rate", nominal=EFFECTIVE("0.05"), inflation="0.02")
    expected = (Decimal("1.05") / Decimal("1.02")) - 1
    assert abs(Decimal(result["real_rate"]["value"]) - expected) < Decimal("1e-25")


def test_market_data_is_read_as_of_a_point_in_time(agent) -> None:
    known = value_of(agent, "data.latest_observation", instrument_id="ABC.X", field_name="close",
                     as_of="2024-01-02T12:00:00Z", max_age_seconds=172800)
    assert Decimal(known["observation"]["value"]) == 101  # not the later 103

    stale = call(agent, "data.latest_observation", instrument_id="ABC.X", field_name="close",
                 as_of="2024-02-01T00:00:00Z", max_age_seconds=3600)
    assert stale["success"] is False
    assert "freshness" in stale["diagnostics"]["message"]

    before_any = call(agent, "data.latest_observation", instrument_id="ABC.X", field_name="close",
                      as_of="2023-12-01T00:00:00Z", max_age_seconds=86400)
    assert before_any["success"] is False


def test_an_exchange_rate_is_never_inferred(agent) -> None:
    refused = call(agent, "data.convert", amount=EUR(100), to_currency="USD", as_of="2024-01-03T00:00:00Z")
    assert refused["success"] is False
    assert "FX" in refused["diagnostics"]["message"]


def test_a_forecast_states_what_it_is_and_a_backtest_reports_its_error(agent) -> None:
    forecast = value_of(agent, "intelligence.forecast", instrument_id="ABC.X", field_name="close",
                        from_time="2024-01-01T00:00:00Z", until_time="2024-01-04T00:00:00Z",
                        as_of="2024-01-03T00:00:00Z", horizon_steps=1)["forecast"]
    assert "not inferred" in forecast["interpretation"]

    backtest = value_of(agent, "intelligence.backtest", instrument_id="ABC.X", field_name="close",
                        from_time="2024-01-01T00:00:00Z", until_time="2024-01-04T00:00:00Z",
                        as_of="2024-01-03T00:00:00Z", min_training_points=2)["backtest"]
    # One origin: predict 101 for a value that turned out to be 103.
    assert backtest["evaluation_count"] == 1
    assert Decimal(backtest["mean_absolute_error"]) == 2


def test_a_rebalance_plan_is_value_differences_and_says_so(agent) -> None:
    holdings = [{
        "instrument": {"instrument_id": "ABC.X", "instrument_type": "equity", "currency": "EUR"},
        "quantity": "2", "cost_per_unit": EUR(100),
    }]
    result = call(agent, "portfolio.rebalance_amounts", holdings=holdings,
                  as_of="2024-01-03T00:00:00Z", max_age_seconds=86400, equal_weight=True)
    assert result["success"] is True
    assert any("nothing is traded" in warning for warning in result["warnings"])
    assert amount_of(result["result"]["allocation"]["value_deltas"]["ABC.X"]) == 0


def test_no_operation_can_trade(agent) -> None:
    mutating = {str(item["operation"]) for item in agent.available_operations() if item["mutating"]}
    assert mutating <= {"data.ingest_exchange_rates", "data.ingest_observations", "data.ingest_shared"}


def test_unsupported_and_malformed_requests_are_refused_with_the_reason(agent) -> None:
    unknown = call(agent, "portfolio.sell_everything", x=1)
    assert unknown["success"] is False and unknown["diagnostics"]["error_code"] == "FIN-1205"

    not_finite = call(agent, "calculation.present_value", future={"amount": "NaN", "currency": "EUR"},
                      rate=EFFECTIVE("0.05"), start="2025-01-01", end="2026-01-01")
    assert not_finite["success"] is False and "finite" in not_finite["diagnostics"]["message"]

    impossible = call(agent, "calculation.loan_payment", principal=EUR(1000),
                      rate=EFFECTIVE("-2"), periods=12, periods_per_year=12)
    assert impossible["success"] is False

    unknown_field = call(agent, "economics.reconcile_balance_sheet",
                         snapshot={"as_of": "2024-12-31", "currency": "EUR", "assets": EUR(1000)})
    assert unknown_field["success"] is False
    assert unknown_field["diagnostics"]["error_context"]["unknown"] == ["assets"]


def test_a_batch_reports_each_member_independently(agent) -> None:
    batch = agent.perform_task({"tasks": [
        {"request_id": "ok", "domain": "calculation", "operation": "year_fraction",
         "parameters": {"start": "2024-01-01", "end": "2024-12-31", "convention": "act/365f"}},
        {"request_id": "bad", "domain": "calculation", "operation": "year_fraction",
         "parameters": {"start": "2024-12-31", "end": "2024-01-01", "convention": "act/365f"}},
    ]})
    assert batch["status"] == "partial"
    assert batch["succeeded"] == 1
    assert [item["success"] for item in batch["results"]] == [True, False]
