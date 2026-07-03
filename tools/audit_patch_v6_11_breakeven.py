"""Auditoria determinística do Patch v6.11 — break-even CDI/IPCA.

Este script não acessa internet. Ele valida a lógica central corrigida:
para comparar operação contra benchmark, o payoff intrínseco necessário deve
cobrir benchmark - retorno do caixa - prêmio líquido real.
"""
from datetime import date
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.app_state import AppState


def build_prio_straddle_case() -> AppState:
    s = AppState()
    s.caixa_total = 101_000.00
    s.pct_caixa = 0.98
    s.lote_opcoes = 100
    s.ticker = "PRIO3"
    s.spot = 68.40
    s.spot_inicio = 69.32
    s.data_base = date(2026, 5, 19)
    s.data_venc = date(2026, 8, 9)
    s.taxa_prefixada = 0.1440
    s.cdi_aa = 0.1440
    s.ipca_mensal = 0.0067
    s.legs = [
        {"tipo": "Put", "acao": "Compra", "strike": 69.32, "qty": 1, "premio": 3.82, "sigma": 0.3734},
        {"tipo": "Call", "acao": "Compra", "strike": 69.32, "qty": 1, "premio": 6.08, "sigma": 0.3734},
    ]
    return s


def main() -> None:
    s = build_prio_straddle_case()
    aloc = s.alocacao_derivativos_real()
    du = 58  # caso auditado no PDF exportado
    T = du / 252

    cdi_reais = s.caixa_total * ((1 + s.cdi_aa) ** T - 1)
    ipca_reais = s.caixa_total * ((1 + s.ipca_mensal) ** (du / 21) - 1)
    ret_caixa = aloc["caixa_ajustado"] * ((1 + s.taxa_prefixada) ** T - 1)
    premio_liq = aloc["premio_liquido_real"]

    alvo_cdi = cdi_reais - ret_caixa - premio_liq
    alvo_ipca = ipca_reais - ret_caixa - premio_liq

    be_cdi = s.benchmark_breakevens(alvo_cdi, s.spot_inicio)
    be_ipca = s.benchmark_breakevens(alvo_ipca, s.spot_inicio)
    zero_be = s.benchmark_breakevens(-premio_liq, s.spot_inicio)

    print("=== Auditoria Patch v6.11 — Benchmark Break-even ===")
    print(f"Estruturas executaveis        : {aloc['qtd_estruturas']}")
    print(f"Premio liquido real           : R$ {premio_liq:,.2f}")
    print(f"Retorno caixa                 : R$ {ret_caixa:,.2f}")
    print(f"CDI periodo                   : R$ {cdi_reais:,.2f}")
    print(f"IPCA periodo                  : R$ {ipca_reais:,.2f}")
    print(f"Alvo intrinseco CDI correto   : R$ {alvo_cdi:,.2f}")
    print(f"Alvo intrinseco IPCA correto  : R$ {alvo_ipca:,.2f}")
    print(f"BE financeiro da opcao        : {[round(x, 2) for x in zero_be]}")
    print(f"BE operacao = CDI             : {[round(x, 2) for x in be_cdi]}")
    print(f"BE operacao = IPCA            : {[round(x, 2) for x in be_ipca]}")

    # Validações simples do caso auditado.
    assert aloc["qtd_estruturas"] == 2
    assert np.isclose(premio_liq, -1980.0)
    assert alvo_cdi > -premio_liq, "CDI deve exigir payoff maior que o zero a zero da opção"
    assert be_cdi[0] < zero_be[0] and be_cdi[-1] > zero_be[-1], "BE CDI precisa ser mais largo que BE zero"
    assert be_ipca[0] > zero_be[0] and be_ipca[-1] < zero_be[-1], "BE IPCA pode ser mais estreito quando carrego supera IPCA antes do prêmio completo"
    print("OK — lógica de benchmark preserva prêmio, caixa e payoff intrínseco.")


if __name__ == "__main__":
    main()
