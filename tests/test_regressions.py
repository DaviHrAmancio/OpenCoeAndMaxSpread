from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.execution_guard import DuplicateExecutionError, ExecutionCounter
from core.financial_engine import FinancialEngine
from core.market_data import BrapiClient, MarketDataUnavailableError


class MonteCarloRegressionTests(unittest.TestCase):
    def setUp(self):
        ExecutionCounter.reset()

    def test_same_seed_same_inputs_are_bitwise_identical(self):
        args = dict(S0=55.71, mu=0.1415, sigma=0.30, T_days=180, n_sims=5000, seed=42)
        first = FinancialEngine.monte_carlo(**args)
        second = FinancialEngine.monte_carlo(**args)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(
            tuple(np.percentile(first[:, -1], [10, 50, 90])),
            tuple(np.percentile(second[:, -1], [10, 50, 90])),
        )

    def test_local_rng_does_not_consume_numpy_global_rng(self):
        np.random.seed(123)
        expected = np.random.standard_normal(5)
        np.random.seed(123)
        FinancialEngine.monte_carlo(55.71, 0.1415, 0.30, 20, 100, 42)
        observed = np.random.standard_normal(5)
        self.assertTrue(np.array_equal(expected, observed))

    def test_lagrange_reuses_same_paths_without_second_mc_call(self):
        event_id = "unit-pipeline-1"
        paths = FinancialEngine.monte_carlo(
            55.71, 0.1415, 0.30, 180, 5000, 42, execution_id=event_id
        )
        result = FinancialEngine.lagrange_from_mc_full(
            55.71, 0.1415, 0.30, 180, 5000, 42,
            paths=paths, execution_id=event_id,
        )
        self.assertIsNotNone(result)
        self.assertEqual(ExecutionCounter.count("monte_carlo", event_id), 1)

    def test_call_guard_accuses_second_mc_in_same_event(self):
        event_id = "duplicate-event"
        FinancialEngine.monte_carlo(10, 0.1, 0.2, 5, 10, 42, execution_id=event_id)
        with self.assertRaises(DuplicateExecutionError):
            FinancialEngine.monte_carlo(10, 0.1, 0.2, 5, 10, 42, execution_id=event_id)

    def test_coherence_is_price_scale_invariant_and_drift_centered(self):
        common = dict(mu=0.1415, sigma=0.22, du_total=252, n_sims=20000, seed=42)
        low = FinancialEngine.lagrange_from_mc_full(S0=15.86, **common)
        high = FinancialEngine.lagrange_from_mc_full(S0=55.71, **common)
        for key in ("p10_std_distance", "p90_std_distance"):
            self.assertAlmostEqual(low["coherence"][key], high["coherence"][key], places=4)
        self.assertTrue(low["coherence"]["overall_coherent"])
        self.assertTrue(high["coherence"]["overall_coherent"])
        self.assertGreater(
            low["coherence"]["raw_p90_std_distance"],
            low["coherence"]["p90_std_distance"],
        )


class MarketDataRegressionTests(unittest.TestCase):
    def setUp(self):
        BrapiClient.reset_cache()

    @staticmethod
    def _response(value: str, data: str = "03/08/2026"):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [{"data": data, "valor": value}]
        return response

    def test_cdi_and_ipca_cache_avoid_duplicate_http_calls(self):
        responses = [
            self._response("14.15"),
            self._response("0.32", "01/07/2026"),
            self._response("4.90", "01/07/2026"),
        ]
        client = BrapiClient()
        with patch("core.market_data.requests.get", side_effect=responses) as get:
            self.assertAlmostEqual(client.get_cdi_diario(), 0.1415, places=12)
            self.assertAlmostEqual(client.get_cdi_diario(), 0.1415, places=12)
            self.assertEqual(client.get_ipca_mensal(), (0.0032, 0.049))
            self.assertEqual(client.get_ipca_mensal(), (0.0032, 0.049))
        self.assertEqual(get.call_count, 3)

    def test_cdi_failure_raises_visible_error_instead_of_fallback(self):
        client = BrapiClient()
        with patch("core.market_data.requests.get", side_effect=OSError("offline")):
            with self.assertRaises(MarketDataUnavailableError) as ctx:
                client.get_cdi_diario()
        self.assertIn("Não foi possível obter CDI atual", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
