"""Verificação headless das correções críticas do COE/POF v3.1.

Uso normal (consulta BCB ao vivo):
    python tools/verify_v3_1_patch.py

Uso em ambiente sem rede, apenas para testar o pipeline com fixture explícita:
    python tools/verify_v3_1_patch.py --offline-fixture
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.execution_guard import ExecutionCounter
from core.financial_engine import FinancialEngine
from core.market_data import BrapiClient


def _mock_response(value: str, data: str) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = [{"data": data, "valor": value}]
    return response


def _load_market_data(offline_fixture: bool) -> tuple[float, tuple[float, float]]:
    BrapiClient.reset_cache()
    client = BrapiClient()
    if not offline_fixture:
        cdi = client.get_cdi_diario()
        ipca = client.get_ipca_mensal()
        # Segunda leitura deve ser cache hit, sem HTTP adicional.
        assert client.get_cdi_diario() == cdi
        assert client.get_ipca_mensal() == ipca
        return cdi, ipca

    fixture = [
        _mock_response("14.15", "03/08/2026"),
        _mock_response("0.32", "01/07/2026"),
        _mock_response("4.90", "01/07/2026"),
    ]
    print("[VERIFY MODE] fixture offline explícita; não é consulta ao vivo")
    with patch("core.market_data.requests.get", side_effect=fixture) as get:
        cdi = client.get_cdi_diario()
        ipca = client.get_ipca_mensal()
        assert client.get_cdi_diario() == cdi
        assert client.get_ipca_mensal() == ipca
        assert get.call_count == 3, f"HTTP duplicado: {get.call_count} chamadas"
    return cdi, ipca


def _fingerprint(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:16]


def _run_round(event_id: str, *, s0: float, mu: float, sigma: float,
               days: int, sims: int, seed: int):
    paths = FinancialEngine.monte_carlo(
        s0, mu, sigma, days, sims, seed, execution_id=event_id
    )
    lagrange = FinancialEngine.lagrange_from_mc_full(
        s0, mu, sigma, days, sims, seed,
        paths=paths, execution_id=event_id,
    )
    finals = paths[:, -1]
    percentiles = np.percentile(finals, [10, 50, 90])
    assert ExecutionCounter.count("monte_carlo", event_id) == 1
    return paths, percentiles, _fingerprint(finals), lagrange


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-fixture", action="store_true")
    args = parser.parse_args()

    print("=" * 72)
    print("COE/POF v3.1 — VERIFICAÇÃO DE REGRESSÃO")
    print("=" * 72)

    cdi, ipca = _load_market_data(args.offline_fixture)
    print(f"[MARKET VERIFIED] CDI={cdi*100:.2f}% a.a. | IPCA={ipca}")

    ExecutionCounter.reset()
    params = dict(s0=55.71, mu=cdi, sigma=0.25, days=180, sims=5000, seed=42)
    p1, q1, f1, lag1 = _run_round("verify-round-1", **params)
    p2, q2, f2, lag2 = _run_round("verify-round-2", **params)

    exact = np.array_equal(p1, p2)
    assert exact, "Mesma seed/inputs não geraram caminhos idênticos"
    assert np.array_equal(q1, q2), "Percentis divergiram com mesma seed/inputs"
    assert f1 == f2, "Fingerprints divergiram com mesma seed/inputs"

    print(
        f"[ROUND 1] P10=R${q1[0]:.8f} P50=R${q1[1]:.8f} "
        f"P90=R${q1[2]:.8f} fingerprint={f1}"
    )
    print(
        f"[ROUND 2] P10=R${q2[0]:.8f} P50=R${q2[1]:.8f} "
        f"P90=R${q2[2]:.8f} fingerprint={f2}"
    )
    print(f"[REPRO EXACT] {exact}")
    print(f"[MC CALL COUNT round-1] {ExecutionCounter.count('monte_carlo', 'verify-round-1')}")
    print(f"[MC CALL COUNT round-2] {ExecutionCounter.count('monte_carlo', 'verify-round-2')}")

    print("=" * 72)
    print("CURVA DE LAGRANGE — VALIDAÇÃO AUTOMÁTICA")
    print(lag1["percentiles"])
    print(lag1["coherence"])

    # O preço nominal não pode alterar a distância padronizada do mesmo GBM.
    low = FinancialEngine.lagrange_from_mc_full(
        S0=15.86, mu=cdi, sigma=0.25, du_total=180, n_sims=5000, seed=42
    )
    high = lag2
    for key in ("p10_std_distance", "p90_std_distance"):
        assert low["coherence"][key] == high["coherence"][key]
    print(f"[S0=15.86] {low['percentiles']} {low['coherence']}")
    print("[VERIFY RESULT] PASS")


if __name__ == "__main__":
    main()
