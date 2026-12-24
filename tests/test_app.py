from __future__ import annotations

from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import analyzer
from tests.test_analyzer import _make_synthetic_ohlcv


def test_streamlit_app_renders_and_switches_ticker() -> None:
    sample_df = _make_synthetic_ohlcv(300)

    def fake_get_data(self, ticker: str, period: str = "2y", interval: str = "1d", raise_on_error: bool = False):
        return sample_df.copy()

    def fake_get_meta(self, ticker: str) -> analyzer.AssetMetadata:
        return analyzer.AssetMetadata(
            symbol=ticker,
            name=f"{ticker} Asset",
            currency="MXN" if ticker.endswith(".MX") else "USD",
            exchange="TEST",
            asset_type="CRYPTOCURRENCY" if ticker.endswith("-USD") else "EQUITY",
            sector="Technology",
            market_cap=1.5e12,
            fifty_two_week_high=150.0,
            fifty_two_week_low=80.0,
            is_crypto=ticker.endswith("-USD"),
        )

    def fake_get_fx_rate(self, from_currency: str, to_currency: str) -> float:
        if from_currency == "USD" and to_currency == "MXN":
            return 20.0
        return 1.0

    with (
        patch.object(analyzer.MarketAnalyzer, "get_data", fake_get_data),
        patch.object(analyzer.MarketAnalyzer, "get_metadata", fake_get_meta),
        patch.object(analyzer.MarketAnalyzer, "get_fx_rate", fake_get_fx_rate),
    ):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()

        assert not at.exception
        assert not at.error
        assert len(at.title) == 1
        assert len(at.metric) >= 15
        assert at.session_state["selected_ticker"] == "BTC-USD"

        # Verify USD and MXN dual currency display appears in metrics and captions
        metric_values = [m.value for m in at.metric]
        metric_deltas = [m.delta for m in at.metric if m.delta]
        assert any("USD" in v for v in metric_values)
        assert any("MXN" in d for d in metric_deltas)

        # Verify clicking another watchlist button (MXN-denominated IVVPESO.MX) updates session_state cleanly
        analyze_ivv = [b for b in at.button if b.key == "btn_IVVPESO.MX"]
        assert len(analyze_ivv) == 1
        analyze_ivv[0].click().run()
        assert not at.exception
        assert at.session_state["selected_ticker"] == "IVVPESO.MX"
