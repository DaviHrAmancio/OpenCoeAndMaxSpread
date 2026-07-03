"""Motor COE Mesa.

Este módulo concentra a lógica quantitativa de mesa sem mexer na engine Open COE.
A premissa é reaproveitar os mesmos mecanismos matemáticos já validados no sistema:
Black-Scholes, Monte Carlo GBM, EWMA/Lagrange e payoff bidirecional.

Uso operacional:
- Open COE: olhar uma operação aberta/CPF, caixa + derivativos + benchmarks.
- COE Mesa: olhar emissão, VNP, cap, spread-alvo e otimização de orçamento de derivativos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import norm

from core.financial_engine import FinancialEngine


@dataclass
class MesaParams:
    ticker: str = "PRIO3"
    spot: float = 69.32
    vol: float = 0.3734
    taxa_caixa: float = 0.144
    taxa_risco: float = 0.144
    prazo_du: int = 252
    volume_emissao: float = 100_000_000.0
    valor_cota: float = 1_000.0
    lote: int = 100
    spread_alvo_pct: float = 5.0       # percentual do volume da emissão
    vnp_pct: float = 100.0
    cap_ganho_pct: float = 20.0        # teto de retorno ao cliente sobre o capital
    cap_ativo: bool = True
    strike_mode: str = "ATM"           # ATM ou OTM
    put_pct_abaixo: float = 20.0
    call_pct_acima: float = 20.0
    pricing_mode: str = "BS"           # BS ou Manual
    preco_put_manual: float = 0.0
    preco_call_manual: float = 0.0
    max_alloc_pct: float = 65.0
    step_alloc_pct: float = 0.5
    n_sims: int = 10_000
    seed: int = 42


@dataclass
class MesaResult:
    params: MesaParams
    strikes: Tuple[float, float]
    preco_put: float
    preco_call: float
    custo_par: float
    spread_alvo_reais: float
    budget_derivativo_max: float
    vp_protecao: float
    vp_spread_alvo: float
    curva_alloc: List[Tuple[float, float, float, float, float, float]] = field(default_factory=list)
    # curva tuple: x_pct, spread_esperado_banco, custo_derivativo, retorno_cliente_esp, n_pares, rend_caixa
    otimo: Dict[str, float] = field(default_factory=dict)
    mc: Dict[str, np.ndarray | float] = field(default_factory=dict)
    sensibilidade: Dict[str, List[float]] = field(default_factory=dict)
    lagrange: Dict[str, np.ndarray | float] = field(default_factory=dict)
    backtest: Dict[str, np.ndarray | float] = field(default_factory=dict)
    alertas: List[str] = field(default_factory=list)


class MesaEngine:
    """Engine de otimização para COE Mesa."""

    @staticmethod
    def _safe(x: float, default: float) -> float:
        try:
            v = float(x)
            if math.isfinite(v):
                return v
        except Exception:
            pass
        return default

    @staticmethod
    def strikes(p: MesaParams) -> Tuple[float, float]:
        s = max(float(p.spot), 1e-9)
        if str(p.strike_mode).upper() == "OTM":
            kp = s * (1 - max(p.put_pct_abaixo, 0) / 100)
            kc = s * (1 + max(p.call_pct_acima, 0) / 100)
            return max(kp, 1e-9), max(kc, 1e-9)
        return s, s

    @staticmethod
    def expected_payoff_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
        return max(FinancialEngine.bs_price(S, K, T, r, sigma, "put"), 0.0) * math.exp(r * T)

    @staticmethod
    def expected_payoff_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
        return max(FinancialEngine.bs_price(S, K, T, r, sigma, "call"), 0.0) * math.exp(r * T)

    @staticmethod
    def _prices(p: MesaParams, kp: float, kc: float, T: float) -> Tuple[float, float]:
        if str(p.pricing_mode).lower().startswith("manual"):
            return max(float(p.preco_put_manual), 0.0), max(float(p.preco_call_manual), 0.0)
        pp = FinancialEngine.bs_price(p.spot, kp, T, p.taxa_risco, p.vol, "put")
        pc = FinancialEngine.bs_price(p.spot, kc, T, p.taxa_risco, p.vol, "call")
        return max(pp, 0.0), max(pc, 0.0)

    def calculate(self, p: MesaParams) -> MesaResult:
        p.spot = max(self._safe(p.spot, 1.0), 1e-9)
        p.vol = max(self._safe(p.vol, 0.20), 1e-6)
        p.taxa_caixa = max(self._safe(p.taxa_caixa, 0.0), -0.99)
        p.taxa_risco = max(self._safe(p.taxa_risco, p.taxa_caixa), -0.99)
        p.prazo_du = max(int(p.prazo_du), 1)
        p.volume_emissao = max(self._safe(p.volume_emissao, 1.0), 1.0)
        p.valor_cota = max(self._safe(p.valor_cota, 1.0), 1.0)
        p.lote = max(int(p.lote), 1)

        T = p.prazo_du / 252
        kp, kc = self.strikes(p)
        pp, pc = self._prices(p, kp, kc, T)
        custo_par = (pp + pc) * p.lote
        spread_alvo_reais = p.volume_emissao * max(p.spread_alvo_pct, 0.0) / 100
        vnp = max(p.vnp_pct, 0.0) / 100
        cap = max(p.cap_ganho_pct, 0.0) / 100

        # Orçamento estrutural: o caixa precisa recompor VNP e ainda deixar spread-alvo.
        vp_protecao = (vnp * p.volume_emissao) / ((1 + p.taxa_caixa) ** T)
        vp_spread_alvo = spread_alvo_reais / ((1 + p.taxa_caixa) ** T)
        budget_derivativo_max = p.volume_emissao - vp_protecao - vp_spread_alvo
        budget_derivativo_max = max(budget_derivativo_max, 0.0)

        r = MesaResult(
            params=p,
            strikes=(kp, kc),
            preco_put=pp,
            preco_call=pc,
            custo_par=custo_par,
            spread_alvo_reais=spread_alvo_reais,
            budget_derivativo_max=budget_derivativo_max,
            vp_protecao=vp_protecao,
            vp_spread_alvo=vp_spread_alvo,
        )

        if custo_par <= 0:
            r.alertas.append("Custo do par de opções zerado ou inválido. Revise preço/vol/strike.")
            return r
        if budget_derivativo_max <= 0:
            r.alertas.append("Sem orçamento estrutural para derivativos depois de VNP e spread-alvo.")
            return r

        ep_put_unit = self.expected_payoff_put(p.spot, kp, T, p.taxa_risco, p.vol)
        ep_call_unit = self.expected_payoff_call(p.spot, kc, T, p.taxa_risco, p.vol)
        ep_total_par = (ep_put_unit + ep_call_unit) * p.lote

        max_x = min(p.max_alloc_pct, budget_derivativo_max / p.volume_emissao * 100)
        xs = np.arange(max(p.step_alloc_pct, 0.1), max_x + 1e-9, max(p.step_alloc_pct, 0.1))
        curva: List[Tuple[float, float, float, float, float, float]] = []

        for xp in xs:
            vd_orcado = p.volume_emissao * xp / 100
            n_pares = math.floor(vd_orcado / custo_par)
            custo_real = n_pares * custo_par
            if n_pares <= 0 or custo_real > budget_derivativo_max:
                continue
            caixa = p.volume_emissao - custo_real
            rend_caixa = caixa * ((1 + p.taxa_caixa) ** T - 1)

            # Regra de proteção/spread: rendimento do caixa tem que cobrir prêmio real + spread-alvo.
            if rend_caixa < custo_real + spread_alvo_reais:
                continue

            ep_payoff_total = ep_total_par * n_pares
            retorno_bruto_esp = rend_caixa + ep_payoff_total - custo_real
            cap_total = cap * p.volume_emissao
            if p.cap_ativo:
                retorno_cliente_esp = min(retorno_bruto_esp, cap_total)
                spread_banco_esp = spread_alvo_reais + max(retorno_bruto_esp - cap_total, 0.0)
            else:
                retorno_cliente_esp = retorno_bruto_esp
                spread_banco_esp = spread_alvo_reais
            curva.append((xp, spread_banco_esp, custo_real, retorno_cliente_esp, float(n_pares), rend_caixa))

        r.curva_alloc = curva
        if not curva:
            r.alertas.append("Nenhuma alocação passou na regra caixa ≥ prêmio + spread-alvo.")
            return r

        idx = int(np.argmax([x[1] for x in curva]))
        xo, spread, custo, retcli, pares, rend = curva[idx]
        r.otimo = {
            "alloc_pct": xo,
            "spread_esperado_banco": spread,
            "custo_derivativo": custo,
            "retorno_cliente_esperado": retcli,
            "n_pares": pares,
            "rend_caixa": rend,
            "caixa_alocado": p.volume_emissao - custo,
            "ep_payoff_par": ep_total_par,
            "ep_payoff_total": ep_total_par * pares,
            "num_cotas": math.floor(p.volume_emissao / p.valor_cota),
            "cap_total": cap * p.volume_emissao,
        }
        r.mc = self.monte_carlo(p, r)
        r.sensibilidade = self.sensibilidade(p, r)
        r.lagrange = self.lagrange_surface(p, r)
        return r

    def monte_carlo(self, p: MesaParams, r: MesaResult) -> Dict[str, np.ndarray | float]:
        if not r.otimo:
            return {}
        rng = np.random.default_rng(int(p.seed))
        T = p.prazo_du / 252
        z = rng.normal(0, 1, int(max(p.n_sims, 100)))
        sf = p.spot * np.exp((p.taxa_risco - 0.5 * p.vol ** 2) * T + p.vol * math.sqrt(T) * z)
        kp, kc = r.strikes
        pares = int(r.otimo["n_pares"])
        payoff = (np.maximum(kp - sf, 0) + np.maximum(sf - kc, 0)) * p.lote * pares
        custo = float(r.otimo["custo_derivativo"])
        ret_total = float(r.otimo["rend_caixa"]) + payoff - custo
        cap_total = float(r.otimo["cap_total"])
        if p.cap_ativo:
            ret_cliente = np.minimum(ret_total, cap_total)
            spread_excedente = np.maximum(ret_total - cap_total, 0)
        else:
            ret_cliente = ret_total
            spread_excedente = np.zeros_like(ret_total)
        spread_banco = r.spread_alvo_reais + spread_excedente
        return {
            "sf": sf,
            "payoff": payoff,
            "retorno_total": ret_total,
            "retorno_cliente": ret_cliente,
            "spread_banco": spread_banco,
            "prob_put": float(np.mean(sf < kp)),
            "prob_call": float(np.mean(sf > kc)),
            "prob_cap": float(np.mean(ret_total > cap_total)) if p.cap_ativo else 0.0,
            "ret_cliente_medio": float(np.mean(ret_cliente)),
            "spread_medio": float(np.mean(spread_banco)),
            "var95": float(np.percentile(ret_cliente, 5)),
            "p95_spread": float(np.percentile(spread_banco, 95)),
        }

    def sensibilidade(self, p: MesaParams, base: MesaResult) -> Dict[str, List[float]]:
        vols = np.linspace(max(p.vol * 0.55, 0.01), p.vol * 1.55, 9)
        taxas = np.linspace(max(p.taxa_caixa - 0.04, -0.50), p.taxa_caixa + 0.04, 9)
        prazos = np.linspace(max(21, p.prazo_du * 0.5), p.prazo_du * 1.5, 9).astype(int)
        out_vol, out_taxa, out_prazo = [], [], []
        for v in vols:
            pp = MesaParams(**{**p.__dict__, "vol": float(v), "n_sims": 1000})
            out_vol.append(float(self.calculate_shallow(pp)))
        for tx in taxas:
            pp = MesaParams(**{**p.__dict__, "taxa_caixa": float(tx), "n_sims": 1000})
            out_taxa.append(float(self.calculate_shallow(pp)))
        for du in prazos:
            pp = MesaParams(**{**p.__dict__, "prazo_du": int(du), "n_sims": 1000})
            out_prazo.append(float(self.calculate_shallow(pp)))
        return {
            "vols": [float(x) for x in vols], "spread_vol": out_vol,
            "taxas": [float(x) for x in taxas], "spread_taxa": out_taxa,
            "prazos": [int(x) for x in prazos], "spread_prazo": out_prazo,
        }

    def calculate_shallow(self, p: MesaParams) -> float:
        # Evita recursão de sensibilidade chamando só fronteira essencial.
        p = MesaParams(**p.__dict__)
        p.n_sims = 1000
        T = p.prazo_du / 252
        kp, kc = self.strikes(p)
        pp, pc = self._prices(p, kp, kc, T)
        custo_par = (pp + pc) * p.lote
        if custo_par <= 0:
            return 0.0
        spread_alvo = p.volume_emissao * max(p.spread_alvo_pct, 0.0) / 100
        budget = p.volume_emissao - (p.vnp_pct/100*p.volume_emissao)/((1+p.taxa_caixa)**T) - spread_alvo/((1+p.taxa_caixa)**T)
        if budget <= 0:
            return 0.0
        ep = (self.expected_payoff_put(p.spot,kp,T,p.taxa_risco,p.vol)+self.expected_payoff_call(p.spot,kc,T,p.taxa_risco,p.vol))*p.lote
        best = 0.0
        max_x = min(p.max_alloc_pct, budget / p.volume_emissao * 100)
        for xp in np.arange(max(p.step_alloc_pct,0.1), max_x+1e-9, max(p.step_alloc_pct,0.1)):
            n = math.floor((p.volume_emissao*xp/100)/custo_par)
            custo = n*custo_par
            if n <= 0 or custo > budget: continue
            rend = (p.volume_emissao - custo) * ((1+p.taxa_caixa)**T - 1)
            if rend < custo + spread_alvo: continue
            ret = rend + ep*n - custo
            cap_total = p.cap_ganho_pct/100*p.volume_emissao
            obj = spread_alvo + max(ret-cap_total,0) if p.cap_ativo else spread_alvo
            best = max(best, obj)
        return best

    @staticmethod
    def lagrange_surface(p: MesaParams, r: MesaResult) -> Dict[str, np.ndarray | float]:
        if not r.curva_alloc:
            return {}
        xs = np.array([c[0] for c in r.curva_alloc], dtype=float)
        ys = np.array([c[1] for c in r.curva_alloc], dtype=float)
        if len(xs) < 3:
            lam = np.zeros_like(xs)
        else:
            lam = np.gradient(ys, xs)
        idx = int(np.argmax(ys))
        return {"xs": xs, "ys": ys, "lambda": lam, "lambda_otimo": float(lam[idx]), "x_otimo": float(xs[idx])}
