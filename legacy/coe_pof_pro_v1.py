"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║        COE / POF — GESTOR PROFISSIONAL DE ESTRUTURAS DE OPÇÕES  v3.1           ║
║        Yahoo Finance · Black-Scholes · Monte Carlo · Lagrange Auto · EWMA/JPM  ║
╚══════════════════════════════════════════════════════════════════════════════════╝

FLUXO:
  ① Configuração  → escolher Caixa (R$ e %) + Derivativo (ticker Yahoo Finance)
  ② Ativo         → buscar histórico Yahoo Finance, calcular vol EWMA / J.P.Morgan / HV
  ③ Curva de Vol  → Lagrange 3 nós AUTOMÁTICO via MC+LSM (10/50/90 percentis)
  ④ Estrutura     → montar pernas Call/Put, ver payoff
  ⑤ Monte Carlo   → simulação de caminhos (S0 = preço na data_inicio)
  ⑥ Análise BS    → prêmio + gregas (T = DU_total/252 desde a data_inicio)
  ⑦ Resumo Executivo → painel analítico com comparativo CDI/IPCA + break-even
  ⑧ LSM           → Longstaff-Schwartz por perna, S0 = preço data_inicio

CORREÇÕES v3.1:
  ✓ BS sempre usa T = DU_total/252 (data_inicio → data_vencimento)
  ✓ Monte Carlo e LSM usam S0 = preço do papel na data_inicio
  ✓ Lagrange automático via percentis 10/50/90 do MC+LSM
  ✓ LSM calcula payoff para CADA perna cadastrada
  ✓ Skew calculado automaticamente da superfície MC+LSM
  ✓ Excluir pernas/strikes individualmente (botão 🗑 Excluir Selecionado)
  ✓ Labels descritivos em TODOS os eixos de TODOS os gráficos
  ✓ DU total recalcula automaticamente ao mudar datas
  ✓ Resumo executivo analítico + comparativo CDI/IPCA + break-even
  ✓ Exportação PDF formatado (apresentável a cliente)
  ✓ Vetorização NumPy nas projeções MC/LSM

VARIÁVEIS GLOBAIS CENTRALIZADAS (usadas em TODAS as abas):
  TAXA_LIVRE_RISCO_DEFAULT  → 14.4% a.a. (CDI/DI padrão)
  Skew OTM/ITM default      → 0% (smile plano / conservador)
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTE GLOBAL — taxa livre de risco usada em TODAS as abas
# Alterar aqui propaga para BS, MC, LSM, Estrutura POF e Resumo
# ─────────────────────────────────────────────────────────────────────────────
TAXA_LIVRE_RISCO_GLOBAL: float = 0.144   # 14.4% a.a. (CDI/DI padrão B3)

import tkinter as tk
import customtkinter as ctk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec
import requests
from datetime import date, datetime, timedelta
import json, threading, warnings, textwrap, io, os, tempfile
warnings.filterwarnings("ignore")

# PDF export (reportlab — opcional; fallback para texto se não disponível)
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, HRFlowable,
                                     PageBreak, KeepTogether)
    from reportlab.platypus import Image as RLImage
    _REPORTLAB_OK = True
except ImportError:
    _REPORTLAB_OK = False

# ─────────────────────────────────────────────────────────────────────────────
# TEMA VISUAL
# ─────────────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

P = {
    "bg":       "#080B12",
    "panel":    "#0F1320",
    "card":     "#141828",
    "card2":    "#1A1F30",
    "border":   "#1E2540",
    "accent":   "#00C8F8",
    "accent2":  "#7C5CFC",
    "accent3":  "#F97316",
    "green":    "#22C55E",
    "red":      "#EF4444",
    "yellow":   "#F59E0B",
    "text":     "#E2E8F0",
    "muted":    "#64748B",
    "chart_bg": "#0A0D17",
    "success":  "#10B981",
    "warning":  "#FBBF24",
}

MPL_STYLE = {
    "figure.facecolor": P["chart_bg"], "axes.facecolor": P["panel"],
    "axes.edgecolor": P["border"], "axes.labelcolor": P["text"],
    "axes.titlecolor": P["accent"], "xtick.color": P["muted"],
    "ytick.color": P["muted"], "grid.color": P["border"],
    "grid.alpha": 0.45, "text.color": P["text"],
    "legend.facecolor": P["card"], "legend.edgecolor": P["border"],
}
plt.rcParams.update(MPL_STYLE)


# ─────────────────────────────────────────────────────────────────────────────
# MOTORES FINANCEIROS
# ─────────────────────────────────────────────────────────────────────────────
class FinancialEngine:

    # ── Black-Scholes ──────────────────────────────────────────────────────
    @staticmethod
    def bs_price(S, K, T, r, sigma, option_type="call"):
        if T <= 0 or sigma <= 0:
            return max(0, S - K) if option_type == "call" else max(0, K - S)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if option_type == "call":
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def greeks(S, K, T, r, sigma, option_type="call"):
        if T <= 0 or sigma <= 0:
            return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0, "rho": 0}
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        n_d1 = norm.pdf(d1)
        gamma = n_d1 / (S * sigma * np.sqrt(T))
        vega  = S * n_d1 * np.sqrt(T) / 100
        if option_type == "call":
            delta = norm.cdf(d1)
            theta = (-S * n_d1 * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
            rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            delta = norm.cdf(d1) - 1
            theta = (-S * n_d1 * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
            rho   = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
        return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho}

    @staticmethod
    def implied_vol(market_price, S, K, T, r, option_type="call"):
        try:
            return brentq(lambda v: FinancialEngine.bs_price(S, K, T, r, v, option_type) - market_price, 1e-6, 10.0)
        except Exception:
            return np.nan

    # ── Volatilidade EWMA (RiskMetrics) ───────────────────────────────────
    @staticmethod
    def ewma_vol(prices: np.ndarray, lam: float = 0.94, annualize: bool = True) -> float:
        """
        Volatilidade EWMA (método RiskMetrics / J.P.Morgan).
        λ = 0.94 para dados diários (padrão RiskMetrics).
        """
        if len(prices) < 2:
            return np.nan
        rets = np.diff(np.log(prices))
        var = rets[0] ** 2
        for r in rets[1:]:
            var = lam * var + (1 - lam) * r ** 2
        vol = np.sqrt(var)
        return vol * np.sqrt(252) if annualize else vol

    @staticmethod
    def ewma_series(prices: np.ndarray, lam: float = 0.94) -> np.ndarray:
        """Série temporal de vol EWMA anualizada (para gráfico)."""
        rets = np.diff(np.log(prices))
        vols = np.zeros(len(rets))
        vols[0] = rets[0] ** 2
        for i in range(1, len(rets)):
            vols[i] = lam * vols[i - 1] + (1 - lam) * rets[i] ** 2
        return np.sqrt(vols) * np.sqrt(252)

    @staticmethod
    def jpm_vol(prices: np.ndarray, decay: float = 0.94) -> dict:
        """
        Método J.P.Morgan de vol: EWMA com λ=0.94, retorna vol 1d, 10d, mensal, anual.
        A série diária EWMA é a base; escalas via √T (square-root-of-time).
        """
        vol_1d_daily = FinancialEngine.ewma_vol(prices, decay, annualize=False)
        return {
            "vol_1d_pct":    vol_1d_daily * 100,
            "vol_10d_pct":   vol_1d_daily * np.sqrt(10) * 100,
            "vol_21d_pct":   vol_1d_daily * np.sqrt(21) * 100,
            "vol_anual_pct": vol_1d_daily * np.sqrt(252) * 100,
        }

    # ── Volatilidade Histórica Clássica ────────────────────────────────────
    @staticmethod
    def hist_vol(prices: np.ndarray, window: int = 21) -> float:
        rets = np.diff(np.log(prices))
        if len(rets) < window:
            return np.std(rets) * np.sqrt(252)
        return np.std(rets[-window:]) * np.sqrt(252)



    # ── Interpolação de Lagrange (genérica) ───────────────────────────────
    @staticmethod
    def lagrange_interpolate(x_pts, y_pts, x_new):
        x_pts = np.array(x_pts, dtype=float)
        y_pts = np.array(y_pts, dtype=float)
        x_new = np.atleast_1d(np.array(x_new, dtype=float))
        result = np.zeros_like(x_new)
        n = len(x_pts)
        for i in range(n):
            L = np.ones_like(x_new)
            for j in range(n):
                if i != j:
                    L *= (x_new - x_pts[j]) / (x_pts[i] - x_pts[j])
            result += y_pts[i] * L
        return result

    # ── Lagrange 3 nós fixos (10, 50, 90 delta-proxy via moneyness) ───────
    @staticmethod
    def lagrange_3nodes(spot: float, vol_atm: float, skew_otm: float, skew_itm: float):
        """
        3 nós em moneyness: 0.85 (≈90% moneyness / deep put),
                            1.00 (ATM),
                            1.15 (≈110% moneyness / OTM call).
        spot: SEMPRE o preço na data_inicio (spot_inicio).
        Retorna função de interpolação e pontos dos nós.
        """
        if skew_otm == 0.0 and skew_itm == 0.0:
            print("⚠️ Lagrange: skews zerados — curva será plana. Execute MC primeiro.")

        nodes_m = np.array([0.85, 1.00, 1.15])
        nodes_k = nodes_m * spot
        nodes_v = np.array([
            vol_atm + skew_itm,   # ITM put: mais vol
            vol_atm,              # ATM
            vol_atm + skew_otm    # OTM call: mais vol
        ])
        return nodes_k, nodes_v

    # ── Monte Carlo ────────────────────────────────────────────────────────
    @staticmethod
    def monte_carlo(S0, mu, sigma, T_days, n_sims=10000, seed=42):
        np.random.seed(seed)
        dt = 1 / 252
        Z = np.random.standard_normal((n_sims, T_days))
        log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        paths = S0 * np.exp(np.cumsum(log_returns, axis=1))
        return np.hstack([np.full((n_sims, 1), S0), paths])

    # ── Busca preço histórico na data_inicio ──────────────────────────────
    @staticmethod
    def spot_at_date(prices_hist: list, data_inicio: date) -> float:
        """
        Retorna o preço de fechamento mais próximo à data_inicio.
        prices_hist: lista de dicts {"date": timestamp_unix, "close": float}
        Retorna o preço com menor distância temporal; fallback: primeiro preço.
        """
        if not prices_hist:
            return float("nan")
        target_ts = int(datetime.combine(data_inicio, datetime.min.time()).timestamp())
        best = min(prices_hist, key=lambda x: abs(x["date"] - target_ts))
        return float(best["close"])

    # ── Lagrange automático via percentis MC+LSM (COMPLETO) ───────────────
    @staticmethod
    def lagrange_auto_from_mc(S0: float, mu: float, sigma: float,
                               du_total: int, n_sims: int = 5000,
                               seed: int = 42) -> tuple:
        """
        Wrapper de compatibilidade — delega para lagrange_from_mc_full.
        Retorna (nodes_k, nodes_v) para uso legado.
        """
        result = FinancialEngine.lagrange_from_mc_full(S0, mu, sigma, du_total, n_sims, seed)
        if result is None:
            return (np.array([S0*0.85, S0, S0*1.15]),
                    np.array([sigma, sigma, sigma]))
        return result["nodes_k"], result["nodes_v"]

    @staticmethod
    def lagrange_from_mc_full(S0: float, mu: float, sigma: float,
                               du_total: int, n_sims: int = 5000,
                               seed: int = 42) -> dict:
        """
        GERAÇÃO AUTOMÁTICA COMPLETA DA CURVA DE LAGRANGE
        a partir da distribuição de preços finais do Monte Carlo.

        Retorna dict com:
          - nodes_k: array com strikes dos 3 nós (10Δ, ATM, 90Δ)
          - nodes_v: array com volatilidades dos 3 nós
          - all_k: 7 pontos da distribuição para curva suave
          - all_v: volatilidades interpoladas em cada ponto
          - skew_otm: skew calculado para OTM call
          - skew_itm: skew calculado para ITM put
          - percentiles: dicionário com P10, P50, P90
          - coherence: dict com validação de coerência
        """
        if du_total <= 0 or sigma <= 0 or S0 <= 0:
            return None

        # 1. Rodar Monte Carlo
        paths = FinancialEngine.monte_carlo(S0, mu, sigma, du_total, n_sims, seed)
        finals = paths[:, -1]
        log_returns = np.log(finals / S0)

        # 2. Extrair percentis da distribuição final
        p10 = float(np.percentile(finals, 10))
        p50 = float(np.percentile(finals, 50))
        p90 = float(np.percentile(finals, 90))

        # 3. Calcular parâmetros da distribuição
        T = du_total / 252
        std_log = np.std(log_returns)
        mean_log = np.mean(log_returns)

        # Assimetria dos retornos (skewness)
        skew_log = np.mean(((log_returns - mean_log) / std_log) ** 3) if std_log > 0 else 0

        # 4. Calcular distâncias em desvios-padrão
        dist_p10_std = abs(np.log(p10 / S0)) / (sigma * np.sqrt(T)) if sigma > 0 and T > 0 else 1.28
        dist_p90_std = abs(np.log(p90 / S0)) / (sigma * np.sqrt(T)) if sigma > 0 and T > 0 else 1.28

        # 5. Calcular volatilidade implícita em cada nó
        skew_factor = max(0.01, abs(skew_log) * 0.5)

        vol_p10 = sigma * (1 + skew_factor * dist_p10_std * 0.30)
        vol_p50 = sigma
        vol_p90 = sigma * (1 + skew_factor * dist_p90_std * 0.15)

        vol_p10 = np.clip(vol_p10, sigma * 0.8, sigma * 2.0)
        vol_p90 = np.clip(vol_p90, sigma * 0.7, sigma * 1.8)

        # 6. Gerar 7 pontos para curva suave (percentis 5,10,25,50,75,90,95)
        percentiles_list = [5, 10, 25, 50, 75, 90, 95]
        all_k = np.array([float(np.percentile(finals, p)) for p in percentiles_list])
        all_vols = np.zeros(len(percentiles_list))

        for i, (k, p) in enumerate(zip(all_k, percentiles_list)):
            if p <= 10:
                frac = (10 - p) / 10 if p >= 5 else 1.0
                all_vols[i] = vol_p10 * frac + sigma * (1 - frac)
            elif p <= 50:
                frac = (50 - p) / 40
                all_vols[i] = vol_p10 * frac + sigma * (1 - frac)
            elif p <= 90:
                frac = (p - 50) / 40
                all_vols[i] = vol_p90 * frac + sigma * (1 - frac)
            else:
                frac = min((p - 90) / 5, 1.0)
                all_vols[i] = vol_p90

        all_vols = np.clip(all_vols, sigma * 0.5, sigma * 2.0)

        # 7. Validação de coerência
        expected_dist = 1.28
        tolerance = 0.20

        coherence = {
            "p10_std_distance": round(dist_p10_std, 2),
            "p90_std_distance": round(dist_p90_std, 2),
            "expected_distance": expected_dist,
            "p10_coherent": abs(dist_p10_std - expected_dist) < tolerance,
            "p90_coherent": abs(dist_p90_std - expected_dist) < tolerance,
            "overall_coherent": (abs(dist_p10_std - expected_dist) < tolerance and
                                abs(dist_p90_std - expected_dist) < tolerance),
            "skewness": round(skew_log, 4),
        }

        return {
            "nodes_k": np.array([p10, p50, p90]),
            "nodes_v": np.array([vol_p10, vol_p50, vol_p90]),
            "all_k": all_k,
            "all_v": all_vols,
            "skew_otm": float(vol_p90 - sigma),
            "skew_itm": float(vol_p10 - sigma),
            "percentiles": {"P10": p10, "P50": p50, "P90": p90},
            "vol_atm": sigma,
            "distribution_skew": skew_log,
            "coherence": coherence,
        }

    # ── VPL / Prefixado ────────────────────────────────────────────────────
    @staticmethod
    def vpn_prefixado(caixa, taxa_anual, dias_uteis):
        T = dias_uteis / 252
        return caixa / (1 + taxa_anual) ** T

    @staticmethod
    def caixa_para_vpn_alvo(vpn_alvo, taxa_anual, dias_uteis):
        T = dias_uteis / 252
        return vpn_alvo * (1 + taxa_anual) ** T

    @staticmethod
    def du_between(d1: date, d2: date, feriados_b3: set = None) -> int:
        """
        Conta dias úteis entre d1 e d2 excluindo fins de semana e feriados B3.
        Se feriados_b3 for None, usa apenas fins de semana (fallback sem API).
        """
        if feriados_b3 is None:
            feriados_b3 = set()
        count = 0
        cur = d1
        while cur < d2:
            if cur.weekday() < 5 and cur not in feriados_b3:
                count += 1
            cur += timedelta(days=1)
        return count

    @staticmethod
    def fetch_feriados_b3(ano_ini: int, ano_fim: int) -> set:
        """
        Busca feriados B3 via API da ANBIMA/B3.
        Endpoint público: https://www.anbima.com.br/feriados/arqs/feriados_nacionais.json
        Fallback: lista estática dos feriados nacionais mais comuns.
        Retorna set de objetos date.
        """
        feriados = set()
        try:
            url = "https://brasilapi.com.br/api/feriados/v1/"
            for ano in range(ano_ini, ano_fim + 1):
                r = requests.get(f"{url}{ano}", timeout=8)
                r.raise_for_status()
                for item in r.json():
                    try:
                        feriados.add(datetime.strptime(item["date"], "%Y-%m-%d").date())
                    except Exception:
                        pass
        except Exception:
            # Feriados nacionais fixos de fallback (2025-2026)
            feriados_fixos = [
                "2025-01-01","2025-04-18","2025-04-21","2025-05-01",
                "2025-09-07","2025-10-12","2025-11-02","2025-11-15",
                "2025-11-20","2025-12-25",
                "2026-01-01","2026-04-03","2026-04-21","2026-05-01",
                "2026-09-07","2026-10-12","2026-11-02","2026-11-15",
                "2026-11-20","2026-12-25",
            ]
            for s in feriados_fixos:
                try:
                    feriados.add(datetime.strptime(s, "%Y-%m-%d").date())
                except Exception:
                    pass
        return feriados


# ─────────────────────────────────────────────────────────────────────────────
# CLIENTE Yahoo Finance  (substitui brapi — sem autenticação necessária)
# Tickers brasileiros: adicionar ".SA" automaticamente (ex: ABEV3 → ABEV3.SA)
# ─────────────────────────────────────────────────────────────────────────────
class BrapiClient:
    """
    Provider: Yahoo Finance (query1.finance.yahoo.com).
    A classe mantém o mesmo nome/interface para não alterar o restante do código.
    Tickers B3: sufixo .SA adicionado automaticamente quando não presente.
    CDI: buscado via API pública do Banco Central do Brasil (api.bcb.gov.br).
    """

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }

    # ── mapa de período brapi → dias para Yahoo range ──────────────────────
    _RANGE_MAP = {
        "3mo": 90, "6mo": 180, "1y": 365, "2y": 730, "5y": 1825,
    }

    @staticmethod
    def _yf_ticker(ticker: str) -> str:
        """Adiciona sufixo .SA para tickers B3 se necessário."""
        t = ticker.upper().strip()
        if "." not in t:
            t = t + ".SA"
        return t

    def get_quote(self, ticker: str, range_: str = "1y", interval: str = "1d"):
        """
        Retorna dict compatível com o formato brapi:
        { "results": [{ "regularMarketPrice": ..., "longName": ...,
                        "historicalDataPrice": [{"close": ..., "date": ...}, ...] }] }
        """
        yf_tick = self._yf_ticker(ticker)
        days    = self._RANGE_MAP.get(range_, 365)

        end_ts   = int(datetime.now().timestamp())
        start_ts = int((datetime.now() - timedelta(days=days)).timestamp())

        # ── 1. Histórico (chart endpoint) ──────────────────────────────────
        chart_url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_tick}"
            f"?interval={interval}&period1={start_ts}&period2={end_ts}"
            f"&events=history&includeAdjustedClose=true"
        )
        resp = requests.get(chart_url, headers=self.HEADERS, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        result_yf = data["chart"]["result"][0]
        meta       = result_yf.get("meta", {})
        timestamps = result_yf.get("timestamp", [])
        closes_raw = result_yf["indicators"]["quote"][0].get("close", [])

        # filtra NaN
        hist = []
        for ts, c in zip(timestamps, closes_raw):
            if c is not None and not (isinstance(c, float) and c != c):
                hist.append({"date": ts, "close": float(c)})

        # ── 2. Preço atual ─────────────────────────────────────────────────
        price = float(meta.get("regularMarketPrice", hist[-1]["close"] if hist else 0))
        name  = meta.get("longName") or meta.get("shortName") or ticker

        return {
            "results": [{
                "regularMarketPrice":  price,
                "longName":            name,
                "historicalDataPrice": hist,
            }]
        }

    # Timestamp da última atualização do CDI (exibido no header)
    _cdi_timestamp: str = ""

    def _parse_taxa_bcb(self, valor_bruto: float) -> float:
        """
        Converte valor bruto retornado pela API do BCB para decimal anual.

        Regras de detecção automática:
          • valor > 1.0  → está em % a.a. (ex: 14.50 → 0.1450)
          • valor > 0.005 e <= 1.0 → já está em decimal (ex: 0.1450 → usa direto)
          • valor <= 0.005 → provável taxa diária em decimal; anualizar via base 252
        """
        print(f"[BCB API raw] valor_bruto = {valor_bruto}")
        if valor_bruto > 1.0:
            # retornou 14.50 (percentual a.a.) → dividir por 100
            return valor_bruto / 100.0
        elif valor_bruto > 0.005:
            # retornou 0.1450 (decimal a.a.) → usar direto
            return valor_bruto
        else:
            # retornou valor diário muito pequeno (ex: 0.000537) → anualizar
            return (1 + valor_bruto) ** 252 - 1

    def get_cdi_diario(self) -> float:
        """
        Busca taxa CDI/Selic via API pública do Banco Central do Brasil.
        Tentativas em ordem:
          1. BCB SGS série 4389 (CDI anualizado % a.a.)
          2. BCB SGS série 4390 (CDI diário acumulado)
          3. BCB SGS série 432  (Selic % a.a.)
        Fallback: 14.50% a.a. (valor de mercado em 22/05/2026)
        """
        FALLBACK_CDI = 0.1450   # 14.50% a.a. — valor atual de mercado (mai/2026)

        tentativas = [
            # (série, descrição)
            ("4389", "CDI anualizado"),
            ("4390", "CDI diário acumulado"),
            ("432",  "Selic meta"),
        ]

        for serie, desc in tentativas:
            try:
                url = (
                    f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{serie}"
                    f"/dados/ultimos/1?formato=json"
                )
                r = requests.get(url, timeout=10, headers=self.HEADERS)
                r.raise_for_status()
                items = r.json()
                if items:
                    valor_bruto = float(items[0]["valor"])
                    taxa_aa = self._parse_taxa_bcb(valor_bruto)
                    # Validação: CDI brasileiro deve estar entre 1% e 30% a.a.
                    if 0.01 <= taxa_aa <= 0.30:
                        BrapiClient._cdi_timestamp = datetime.now().strftime("%d/%m %H:%M")
                        print(f"[CDI OK] série {serie} ({desc}): {taxa_aa*100:.2f}% a.a.")
                        return taxa_aa
                    else:
                        print(f"[CDI FORA DO RANGE] série {serie}: {taxa_aa*100:.4f}% — ignorado")
            except Exception as ex:
                print(f"[CDI ERRO] série {serie}: {ex}")

        # Fallback com aviso
        print(f"[CDI FALLBACK] usando valor de referência {FALLBACK_CDI*100:.2f}% a.a.")
        BrapiClient._cdi_timestamp = "⚠️ offline"
        return FALLBACK_CDI

    # Cache do IPCA mensal (evita chamadas repetidas)
    _ipca_mensal_cache: float = 0.0067   # 0.67% (IBGE, mai/2026 — fallback inicial)
    _ipca_aa_cache: float     = 0.0486   # ~4.86% a.a. projetado 2026

    def get_ipca_mensal(self) -> tuple:
        """
        Busca o último IPCA mensal fechado (IBGE) via BCB SGS.
        Tentativas em ordem:
          1. Série 433  (IPCA mensal %)  — último dado fechado
          2. Série 13522 (IPCA acumulado 12 meses %) — para projeção anual
        Retorna (ipca_mensal_decimal, ipca_aa_decimal).
        """
        FALLBACK_MENSAL = 0.0067   # 0.67% am (IBGE — último fechado mai/2026)
        FALLBACK_AA     = 0.0486   # ~4.86% a.a. projetado mercado 2026

        ipca_mensal = FALLBACK_MENSAL
        ipca_aa     = FALLBACK_AA

        # 1. Série 433 — IPCA mensal (último valor)
        try:
            url433 = (
                "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados/ultimos/1"
                "?formato=json"
            )
            r = requests.get(url433, timeout=10, headers=self.HEADERS)
            r.raise_for_status()
            items = r.json()
            if items:
                val = float(items[0]["valor"]) / 100   # série 433 retorna % (ex: 0.67 → 0.0067)
                if 0.0 <= val <= 0.05:   # 0% a 5% am é range válido para IPCA BR
                    ipca_mensal = val
                    print(f"[IPCA OK] série 433 (mensal): {val*100:.4f}% a.m.")
        except Exception as ex:
            print(f"[IPCA ERRO] série 433: {ex}")

        # 2. Série 13522 — IPCA acumulado 12 meses (para projeção anual)
        try:
            url13522 = (
                "https://api.bcb.gov.br/dados/serie/bcdata.sgs.13522/dados/ultimos/1"
                "?formato=json"
            )
            r2 = requests.get(url13522, timeout=10, headers=self.HEADERS)
            r2.raise_for_status()
            items2 = r2.json()
            if items2:
                val2 = float(items2[0]["valor"]) / 100   # retorna % (ex: 4.86 → 0.0486)
                if 0.0 <= val2 <= 0.30:
                    ipca_aa = val2
                    print(f"[IPCA OK] série 13522 (anual 12m): {val2*100:.2f}% a.a.")
        except Exception as ex:
            # Se série 13522 falhou, calcular do mensal
            ipca_aa = (1 + ipca_mensal) ** 12 - 1
            print(f"[IPCA FALLBACK anual] calculado do mensal: {ipca_aa*100:.2f}% a.a.")

        BrapiClient._ipca_mensal_cache = ipca_mensal
        BrapiClient._ipca_aa_cache     = ipca_aa
        return ipca_mensal, ipca_aa

    def get_ipca_projecao(self, du_periodo: int) -> float:
        """
        Retorna IPCA acumulado no período (decimal) usando dados reais do IBGE/BCB.

        Conversão correta:
          IPCA mensal (0.67% am) → taxa por dia útil → acumula por DU do período
          (1 + ipca_mensal)^(du_periodo/21) - 1

        Retorna taxa acumulada no período, ex: 0.0060 = 0.60%.
        """
        FALLBACK_MENSAL = 0.0067
        FALLBACK_AA     = 0.0486

        try:
            ipca_mensal, _ = self.get_ipca_mensal()
        except Exception:
            ipca_mensal = FALLBACK_MENSAL

        # Acumular usando convenção mensal (21 d.u./mês)
        meses_periodo = du_periodo / 21.0
        return (1 + ipca_mensal) ** meses_periodo - 1

    @staticmethod
    def cdi_diario_from_anual(taxa_aa: float) -> float:
        """Converte CDI anual (decimal) em taxa diária (252 d.u.)."""
        return (1 + taxa_aa) ** (1 / 252) - 1

    @staticmethod
    def cdi_mensal_from_anual(taxa_aa: float) -> float:
        """Converte CDI anual (decimal) em taxa mensal (21 d.u.)."""
        return (1 + taxa_aa) ** (21 / 252) - 1


# ─────────────────────────────────────────────────────────────────────────────
# ESTADO GLOBAL DA APLICAÇÃO
# ─────────────────────────────────────────────────────────────────────────────
class AppState:
    """Armazena toda configuração e dados entre abas."""

    # ── Constante global de taxa livre de risco (usada em TODAS as abas) ──
    # Referencia a constante global do módulo para garantir consistência
    TAXA_LIVRE_RISCO_DEFAULT: float = TAXA_LIVRE_RISCO_GLOBAL   # 14.4% a.a.

    def __init__(self):
        # Configuração
        self.caixa_total: float = 100_000.0
        self.pct_caixa: float   = 0.85
        self.ticker: str        = ""
        self.usar_derivativo: bool = False
        self.data_base: date    = date.today()
        self.data_hoje: date    = date.today()
        self.data_venc: date    = date.today() + timedelta(days=252)
        self.taxa_prefixada: float = self.TAXA_LIVRE_RISCO_DEFAULT

        # Dados do ativo (brapi)
        self.spot: float        = 0.0
        self.prices: np.ndarray = np.array([])
        self.prices_hist: list  = []    # lista raw {"date": ts, "close": float} para busca por data
        self.spot_inicio: float = 0.0   # preço do papel na data_base (data_inicio da operação)
        self.asset_info: dict   = {}
        self.vol_ewma: float    = 0.0
        self.vol_hv21: float    = 0.0
        self.jpm_vols: dict     = {}

        # CDI — default 14.50% a.a. (valor de mercado mai/2026)
        _CDI_DEFAULT = 0.1450
        self.cdi_aa: float      = _CDI_DEFAULT
        self.cdi_diario: float  = BrapiClient.cdi_diario_from_anual(_CDI_DEFAULT)
        self.cdi_mensal: float  = BrapiClient.cdi_mensal_from_anual(_CDI_DEFAULT)

        # IPCA — default 0.67% am / ~4.86% a.a. (IBGE mai/2026)
        self.ipca_mensal: float = 0.0067
        self.ipca_aa: float     = 0.0486

        # Pernas de opções
        self.legs: list         = []

        # Feriados B3 (calendário oficial)
        self.feriados_b3: set   = set()

        # Parâmetros Lagrange 3 nós
        # skew = 0 por padrão → smile plano (conservador)
        self.lag_vol_atm: float  = 0.25
        self.lag_skew_otm: float = 0.0   # 0% OTM = ATM (padrão conservador)
        self.lag_skew_itm: float = 0.0   # 0% ITM = ATM (padrão conservador)

        # Lagrange automático (gerado a partir do MC)
        self.lagrange_auto_ready: bool = False
        self.lagrange_auto_nodes_k: np.ndarray = None  # 3 nós K (P10, P50, P90)
        self.lagrange_auto_nodes_v: np.ndarray = None  # 3 nós V
        self.lagrange_auto_all_k: np.ndarray = None    # todos os pontos para curva suave
        self.lagrange_auto_all_v: np.ndarray = None    # vols em todos os pontos
        self.lagrange_skew_otm_auto: float = 0.0
        self.lagrange_skew_itm_auto: float = 0.0
        self.lagrange_fonte: str = "Nenhum (configure MC primeiro)"

        # Pontos LSM adicionais (refinamento por perna)
        self.lagrange_lsm_strikes: np.ndarray = None
        self.lagrange_lsm_vols: np.ndarray = None

        # Dados reais de opções do Yahoo Finance
        self.real_options_data: dict = None

        # Resumo executivo gerado
        self.resumo_texto: str  = ""

    @property
    def caixa_alocado(self) -> float:
        return self.caixa_total * self.pct_caixa

    @property
    def caixa_derivativo(self) -> float:
        return self.caixa_total * (1 - self.pct_caixa)

    @property
    def du(self) -> int:
        return FinancialEngine.du_between(self.data_base, self.data_venc, self.feriados_b3)

    def payoff(self, S_range: np.ndarray) -> np.ndarray:
        total = np.zeros_like(S_range)
        for leg in self.legs:
            K, qty, p = leg["strike"], leg["qty"], leg["premio"]
            sign = 1 if leg["acao"] == "Compra" else -1
            if leg["tipo"] == "Call":
                total += sign * qty * (np.maximum(S_range - K, 0) - p)
            else:
                total += sign * qty * (np.maximum(K - S_range, 0) - p)
        return total


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS DE UI
# ─────────────────────────────────────────────────────────────────────────────
def lbl(parent, text, size=12, weight="normal", color=None, **kw):
    return ctk.CTkLabel(parent, text=text,
                        font=ctk.CTkFont(size=size, weight=weight),
                        text_color=color or P["text"], **kw)

def h1(parent, text, **kw):
    return lbl(parent, text, size=15, weight="bold", color=P["accent"], **kw)

def h2(parent, text, **kw):
    return lbl(parent, text, size=12, weight="bold", color=P["text"], **kw)

def caption(parent, text, **kw):
    return lbl(parent, text, size=10, color=P["muted"], **kw)

def entry(parent, default="0", width=130, **kw):
    e = ctk.CTkEntry(parent, width=width, font=ctk.CTkFont(size=12),
                     fg_color=P["card2"], border_color=P["border"], **kw)
    e.insert(0, str(default))
    return e

def card(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=P["card"],
                        corner_radius=12, border_width=1,
                        border_color=P["border"], **kw)

def section(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=P["panel"],
                        corner_radius=8, border_width=1,
                        border_color=P["border"], **kw)

def btn(parent, text, command, color=None, hcolor=None, tcolor=None, **kw):
    return ctk.CTkButton(parent, text=text, command=command,
                         fg_color=color or P["accent2"],
                         hover_color=hcolor or P["accent"],
                         text_color=tcolor or P["text"],
                         font=ctk.CTkFont(size=12, weight="bold"),
                         corner_radius=8, **kw)

def btn_sm(parent, text, command, color=None, **kw):
    return ctk.CTkButton(parent, text=text, command=command,
                         fg_color=color or P["card2"],
                         hover_color=P["accent2"],
                         text_color=P["text"],
                         font=ctk.CTkFont(size=11),
                         corner_radius=6, height=28, **kw)

def divider(parent, **kw):
    return ctk.CTkFrame(parent, height=1, fg_color=P["border"], **kw)

def embed_chart(fig, parent):
    for w in parent.winfo_children():
        w.destroy()
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
    return canvas

def style_treeview():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Pro.Treeview",
                    background=P["card"], foreground=P["text"],
                    rowheight=26, fieldbackground=P["card"],
                    bordercolor=P["border"], font=("Helvetica", 10))
    style.configure("Pro.Treeview.Heading",
                    background=P["panel"], foreground=P["accent"],
                    font=("Helvetica", 10, "bold"), relief="flat")
    style.map("Pro.Treeview", background=[("selected", P["accent2"])])

def metric_card(parent, label: str, key: str, color: str, row: int, col: int):
    """Cria um card de métrica reutilizável. Retorna o label de valor."""
    f = card(parent)
    f.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
    f.columnconfigure(0, weight=1)
    caption(f, label).pack(pady=(10, 2), padx=12, anchor="w")
    val_lbl = lbl(f, "—", size=20, weight="bold", color=color)
    val_lbl.pack(pady=(0, 10), padx=12, anchor="w")
    return val_lbl


# ─────────────────────────────────────────────────────────────────────────────
# JANELA PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
class AppMain(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("COE | POF — Gestor Profissional de Estruturas  v3.1")
        self.geometry("1520x920")
        self.configure(fg_color=P["bg"])
        self.resizable(True, True)
        self.minsize(1200, 700)

        self.eng   = FinancialEngine()
        self.brapi = BrapiClient()
        self.app = AppState()
        style_treeview()

        self._build_header()
        self._build_tabs()

    # ── Header ─────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = ctk.CTkFrame(self, fg_color=P["panel"], corner_radius=0, height=56)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        # Logo / título
        left = ctk.CTkFrame(hdr, fg_color="transparent")
        left.pack(side="left", padx=20, pady=8)
        lbl(left, "◈  COE / POF", size=18, weight="bold", color=P["accent"]).pack(side="left")
        lbl(left, "  GESTOR DE ESTRUTURAS DE OPÇÕES", size=13, color=P["muted"]).pack(side="left", pady=2)

        # Status e info
        right = ctk.CTkFrame(hdr, fg_color="transparent")
        right.pack(side="right", padx=20)

        self._lbl_status = lbl(right, "● Aguardando configuração", size=11, color=P["yellow"])
        self._lbl_status.pack(side="right", padx=8)

        self._lbl_ticker_hdr = lbl(right, "", size=12, weight="bold", color=P["accent"])
        self._lbl_ticker_hdr.pack(side="right", padx=8)

        self._lbl_cdi_hdr = lbl(right, "CDI: —", size=11, color=P["muted"])
        self._lbl_cdi_hdr.pack(side="right", padx=8)

        lbl(right, "B3 · Yahoo Finance · BS · MC · EWMA · Lagrange", size=10, color=P["muted"]).pack(side="right", padx=8)

    # ── Tabs ───────────────────────────────────────────────────────────────
    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(
            self, fg_color=P["bg"],
            segmented_button_fg_color=P["panel"],
            segmented_button_selected_color=P["accent2"],
            segmented_button_selected_hover_color=P["accent"],
            segmented_button_unselected_color=P["panel"],
            segmented_button_unselected_hover_color=P["card2"],
            text_color=P["text"],
            text_color_disabled=P["muted"],
        )
        self.tabs.pack(fill="both", expand=True, padx=10, pady=(4, 8))

        TABS = [
            ("⚙️  Configuração",     self._build_tab_config),
            ("📡  Ativo & Volatilidade", self._build_tab_ativo),
            ("📈  Curva de Vol",     self._build_tab_vol),
            ("📊  Estrutura POF",    self._build_tab_estrutura),
            ("🎲  Monte Carlo",      self._build_tab_mc),
            ("🔬  Análise BS",       self._build_tab_bs),
            ("📋  Resumo Executivo", self._build_tab_resumo),
            ("🧮  LSM",              self._build_tab_lsm),
        ]
        for name, builder in TABS:
            self.tabs.add(name)
            builder(self.tabs.tab(name))

    # ══════════════════════════════════════════════════════════════════════
    # ABA 1 — CONFIGURAÇÃO
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_config(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(2, weight=1)

        # ─ Título
        h1(parent, "⚙️  Configuração Inicial da Operação").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 4))
        caption(parent, "Configure o caixa, o papel e as datas antes de usar as demais abas.").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 8))

        # ─ Bloco Caixa (dentro de scroll)
        scroll_caixa = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll_caixa.grid(row=2, column=0, sticky="nsew", padx=(8, 4), pady=4)
        scroll_caixa.columnconfigure(0, weight=1)

        box_caixa = card(scroll_caixa)
        box_caixa.pack(fill="x", expand=True, padx=0, pady=0)
        box_caixa.columnconfigure((0, 1), weight=1)

        h2(box_caixa, "💰  Gestão de Caixa").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 8))
        divider(box_caixa).grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 12))

        campos_caixa = [
            ("Caixa Total Disponível (R$)", "cfg_caixa_total", "10100"),
            ("% Alocado em Prefixado (caixa)", "cfg_pct_caixa", "98"),
            ("Taxa Livre Risco / Prefixada (% a.a.)",     "cfg_taxa",       "14.4"),
            ("Retorno Alvo CDI (% do CDI)",  "cfg_pct_cdi",    "100"),
        ]
        for i, (lb, attr, default) in enumerate(campos_caixa):
            caption(box_caixa, lb).grid(row=2+i*2, column=0, columnspan=2,
                                         sticky="w", padx=16, pady=(8, 0))
            e = entry(box_caixa, default, 200)
            e.grid(row=3+i*2, column=0, columnspan=2, padx=16, pady=(0, 4), sticky="w")
            setattr(self, attr, e)

        # ── Datas: Data Início, Data Hoje (análise), Data Fechamento/Vencimento
        today_str = str(date.today())
        caption(box_caixa, "Data Início Operação (AAAA-MM-DD)").grid(
            row=10, column=0, sticky="w", padx=16, pady=(8, 0))
        self.cfg_data_base = entry(box_caixa, today_str, 140)
        self.cfg_data_base.grid(row=11, column=0, padx=16, pady=(0, 4), sticky="w")

        caption(box_caixa, "Data Presente / Análise (AAAA-MM-DD)").grid(
            row=10, column=1, sticky="w", padx=16, pady=(8, 0))
        self.cfg_data_hoje = entry(box_caixa, today_str, 140)
        self.cfg_data_hoje.grid(row=11, column=1, padx=16, pady=(0, 4), sticky="w")

        caption(box_caixa, "Data Vencimento / Fechamento (AAAA-MM-DD)").grid(
            row=12, column=0, sticky="w", padx=16, pady=(8, 0))
        self.cfg_data_venc = entry(box_caixa, "2027-01-27", 140)
        self.cfg_data_venc.grid(row=13, column=0, padx=16, pady=(0, 4), sticky="w")

        divider(box_caixa).grid(row=14, column=0, columnspan=2, sticky="ew", padx=16, pady=12)

        # Preview alocação
        self._cfg_preview_frame = section(box_caixa)
        self._cfg_preview_frame.grid(row=15, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 16))
        self._cfg_preview_frame.columnconfigure((0, 1), weight=1)

        caption(self._cfg_preview_frame, "PRÉVIA DE ALOCAÇÃO").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self._cfg_lbl_prefixado = lbl(self._cfg_preview_frame, "Prefixado: R$ —", size=12,
                                       weight="bold", color=P["green"])
        self._cfg_lbl_prefixado.grid(row=1, column=0, sticky="w", padx=12, pady=2)

        self._cfg_lbl_deriv = lbl(self._cfg_preview_frame, "Derivativo: R$ —", size=12,
                                   weight="bold", color=P["accent"])
        self._cfg_lbl_deriv.grid(row=1, column=1, sticky="w", padx=12, pady=2)

        self._cfg_lbl_retorno = lbl(self._cfg_preview_frame, "VPL: —", size=11, color=P["yellow"])
        self._cfg_lbl_retorno.grid(row=2, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 10))

        # ─ Bloco Derivativo (dentro de scroll)
        scroll_deriv = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll_deriv.grid(row=2, column=1, sticky="nsew", padx=(4, 8), pady=4)
        scroll_deriv.columnconfigure(0, weight=1)

        box_deriv = card(scroll_deriv)
        box_deriv.pack(fill="x", expand=True)
        box_deriv.columnconfigure(0, weight=1)

        h2(box_deriv, "📡  Derivativo (Papel)").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 8))
        divider(box_deriv).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        # Toggle derivativo
        self.cfg_usar_deriv_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(box_deriv, text="Usar Derivativo nesta estrutura",
                      variable=self.cfg_usar_deriv_var,
                      font=ctk.CTkFont(size=12),
                      fg_color=P["border"], progress_color=P["accent2"],
                      command=self._toggle_derivativo).grid(
            row=2, column=0, sticky="w", padx=16, pady=(0, 12))

        self._deriv_frame = ctk.CTkFrame(box_deriv, fg_color="transparent")
        self._deriv_frame.grid(row=3, column=0, sticky="nsew", padx=0)
        self._deriv_frame.columnconfigure(0, weight=1)

        caption(self._deriv_frame, "Ticker do Ativo (ex: PETR4, VALE3, BBAS3)").grid(
            row=0, column=0, sticky="w", padx=16, pady=(8, 0))

        ticker_row = ctk.CTkFrame(self._deriv_frame, fg_color="transparent")
        ticker_row.grid(row=1, column=0, sticky="w", padx=16)
        self.cfg_ticker = entry(ticker_row, "ABEV3", 160)
        self.cfg_ticker.pack(side="left", padx=(0, 8))
        btn_sm(ticker_row, "🔍  Buscar", self._buscar_ativo_config, P["accent2"]).pack(side="left")

        caption(self._deriv_frame, "Período histórico para vol").grid(
            row=2, column=0, sticky="w", padx=16, pady=(12, 0))
        self.cfg_range_var = ctk.StringVar(value="1y")
        ctk.CTkOptionMenu(self._deriv_frame, variable=self.cfg_range_var,
                          values=["3mo", "6mo", "1y", "2y", "5y"],
                          fg_color=P["card2"], button_color=P["accent2"],
                          width=140).grid(row=3, column=0, sticky="w", padx=16, pady=(0, 8))

        caption(self._deriv_frame, "λ EWMA (padrão RiskMetrics = 0.94)").grid(
            row=4, column=0, sticky="w", padx=16, pady=(8, 0))
        self.cfg_lambda = entry(self._deriv_frame, "0.94", 100)
        self.cfg_lambda.grid(row=5, column=0, sticky="w", padx=16, pady=(0, 4))

        # Status ativo
        self._cfg_ativo_status = section(self._deriv_frame)
        self._cfg_ativo_status.grid(row=6, column=0, sticky="ew", padx=16, pady=12)
        self._cfg_ativo_status.columnconfigure((0, 1), weight=1)

        caption(self._cfg_ativo_status, "ATIVO CARREGADO").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self._cfg_lbl_nome    = lbl(self._cfg_ativo_status, "—", size=11, color=P["text"])
        self._cfg_lbl_nome.grid(row=1, column=0, columnspan=2, sticky="w", padx=12)

        self._cfg_lbl_spot    = lbl(self._cfg_ativo_status, "Spot: —", size=14,
                                     weight="bold", color=P["accent"])
        self._cfg_lbl_spot.grid(row=2, column=0, sticky="w", padx=12, pady=2)

        self._cfg_lbl_vol_ew  = lbl(self._cfg_ativo_status, "Vol EWMA: —", size=11, color=P["yellow"])
        self._cfg_lbl_vol_ew.grid(row=3, column=0, sticky="w", padx=12)

        self._cfg_lbl_vol_hv  = lbl(self._cfg_ativo_status, "Vol HV21: —", size=11, color=P["accent2"])
        self._cfg_lbl_vol_hv.grid(row=3, column=1, sticky="w", padx=4)

        self._cfg_lbl_cdi     = lbl(self._cfg_ativo_status, "CDI: —", size=11, color=P["green"])
        self._cfg_lbl_cdi.grid(row=4, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 10))

        # Botão confirmar
        divider(box_deriv).grid(row=10, column=0, sticky="ew", padx=16, pady=8)
        btn(box_deriv, "✅  Confirmar Configuração e Ir para Ativo",
            self._confirmar_config, P["success"], P["green"], "#000").grid(
            row=11, column=0, padx=16, pady=(0, 16), sticky="ew")

        # Bind auto-preview
        self.cfg_caixa_total.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_pct_caixa.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_taxa.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_base.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_hoje.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_venc.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self._atualizar_preview()

        # CDI assíncrono
        threading.Thread(target=self._load_cdi, daemon=True).start()
        # Feriados B3 assíncronos
        threading.Thread(target=self._load_feriados_b3, daemon=True).start()

    def _toggle_derivativo(self):
        pass  # Estado guardado via var booleana

    def _load_feriados_b3(self):
        """Carrega calendário B3 (feriados nacionais) via BrasilAPI."""
        try:
            hoje = date.today()
            feriados = FinancialEngine.fetch_feriados_b3(hoje.year, hoje.year + 1)
            self.app.feriados_b3 = feriados
            self.after(0, lambda: self._atualizar_preview())
        except Exception:
            pass  # sem feriados → usa apenas fim de semana

    def _load_cdi(self):
        try:
            cdi = self.brapi.get_cdi_diario()
            self.app.cdi_aa     = cdi
            self.app.cdi_diario = BrapiClient.cdi_diario_from_anual(cdi)
            self.app.cdi_mensal = BrapiClient.cdi_mensal_from_anual(cdi)
            cdi_d = self.app.cdi_diario * 100
            cdi_m = self.app.cdi_mensal * 100
            cdi_a = cdi * 100

            # Alerta se CDI fora da faixa normal brasileira (1%-20%)
            ts = BrapiClient._cdi_timestamp or datetime.now().strftime("%d/%m %H:%M")
            if cdi_a < 1.0:
                alerta = f"🔴 CDI ANORMAL: {cdi_a:.4f}% — verifique API BCB"
                hdr_txt = f"🔴 CDI {cdi_a:.4f}% a.a. (ANORMAL)"
                hdr_color = P["red"]
            elif cdi_a > 20.0:
                alerta = f"🟡 CDI alto: {cdi_a:.2f}% a.a. — confirmar"
                hdr_txt = f"🟡 CDI {cdi_a:.2f}% a.a. (atualizado: {ts})"
                hdr_color = P["yellow"]
            else:
                alerta = f"CDI D+0: {cdi_d:.6f}% a.d. | {cdi_m:.4f}% a.m. | {cdi_a:.2f}% a.a."
                hdr_txt = f"CDI {cdi_a:.2f}% a.a. (atualizado: {ts})"
                hdr_color = P["green"]

            # Carregar IPCA em paralelo (não bloquear)
            try:
                ipca_m, ipca_a = self.brapi.get_ipca_mensal()
                self.app.ipca_mensal = ipca_m
                self.app.ipca_aa     = ipca_a
            except Exception:
                pass

            self.after(0, lambda: [
                self._cfg_lbl_cdi.configure(text=alerta, text_color=hdr_color),
                self._lbl_cdi_hdr.configure(text=hdr_txt, text_color=hdr_color),
            ])
        except Exception as ex:
            # Fallback: exibe 14.50% com aviso
            cdi_a_fallback = 14.50
            self.after(0, lambda: [
                self._cfg_lbl_cdi.configure(
                    text=f"⚠️ CDI offline — usando valor de referência {cdi_a_fallback:.2f}% a.a.",
                    text_color=P["yellow"]),
                self._lbl_cdi_hdr.configure(
                    text=f"⚠️ CDI {cdi_a_fallback:.2f}% a.a. (offline)",
                    text_color=P["yellow"]),
            ])

    def _atualizar_preview(self):
        try:
            total = float(self.cfg_caixa_total.get().replace(",", "."))
            pct   = float(self.cfg_pct_caixa.get().replace(",", ".")) / 100
            taxa  = float(self.cfg_taxa.get().replace(",", ".")) / 100
            d1    = datetime.strptime(self.cfg_data_base.get(), "%Y-%m-%d").date()
            d2    = datetime.strptime(self.cfg_data_venc.get(), "%Y-%m-%d").date()
            # Fix 7: usa feriados B3 para cálculo correto de DU
            du    = FinancialEngine.du_between(d1, d2, self.app.feriados_b3)
            pref  = total * pct
            deriv = total * (1 - pct)
            vpn   = FinancialEngine.vpn_prefixado(pref, taxa, du)
            ret_brut = pref * (1 + taxa) ** (du / 252) - pref

            # Salva no estado global
            self.app.data_base      = d1
            self.app.data_venc      = d2
            self.app.taxa_prefixada = taxa
            try:
                d_hj = datetime.strptime(self.cfg_data_hoje.get(), "%Y-%m-%d").date()
                self.app.data_hoje = d_hj
            except Exception:
                pass

            self._cfg_lbl_prefixado.configure(
                text=f"Prefixado: R$ {pref:,.2f}  ({pct*100:.1f}%)")
            self._cfg_lbl_deriv.configure(
                text=f"Derivativo: R$ {deriv:,.2f}  ({(1-pct)*100:.1f}%)")
            self._cfg_lbl_retorno.configure(
                text=f"VPL prefixado: R$ {vpn:,.2f}  |  Rend. bruto: R$ {ret_brut:,.2f}  |  DU: {du}")

            # Propaga DU e taxa para todas as abas em tempo real
            self._propagar_config_para_abas(du, taxa)
        except Exception:
            pass

    def _propagar_config_para_abas(self, du: int, taxa: float):
        """Propaga DU calculado e taxa para campos das abas em tempo real."""
        r_pct = taxa * 100
        try:
            self.mc_days.delete(0, "end"); self.mc_days.insert(0, str(du))
            self.mc_mu.delete(0, "end");   self.mc_mu.insert(0, f"{r_pct:.2f}")
        except Exception: pass
        try:
            self.an_r.delete(0, "end");  self.an_r.insert(0, f"{r_pct:.2f}")
            self.an_du.delete(0, "end"); self.an_du.insert(0, str(du))
        except Exception: pass
        try:
            self.est_r.delete(0, "end"); self.est_r.insert(0, f"{r_pct:.2f}")
        except Exception: pass
        try:
            self.lsm_r.delete(0, "end");        self.lsm_r.insert(0, f"{r_pct:.2f}")
            self.lsm_du_total.delete(0, "end"); self.lsm_du_total.insert(0, str(du))
            self.lsm_data_ini.delete(0, "end"); self.lsm_data_ini.insert(0, str(self.app.data_base))
            self.lsm_data_hoje.delete(0, "end"); self.lsm_data_hoje.insert(0, str(self.app.data_hoje))
            self.lsm_data_fim.delete(0, "end"); self.lsm_data_fim.insert(0, str(self.app.data_venc))
        except Exception: pass

    def _buscar_ativo_config(self):
        ticker = self.cfg_ticker.get().strip().upper()
        if not ticker:
            return
        rng = self.cfg_range_var.get()
        self._lbl_status.configure(text="● Buscando...", text_color=P["yellow"])

        def task():
            try:
                data   = self.brapi.get_quote(ticker, range_=rng)
                result = data.get("results", [{}])[0]
                hist   = result.get("historicalDataPrice", [])
                price  = float(result.get("regularMarketPrice", 0) or 0)
                nome   = result.get("longName", ticker)

                prices = np.array([h["close"] for h in hist if h.get("close")], dtype=float)
                lam    = float(self.cfg_lambda.get())
                vol_ew = FinancialEngine.ewma_vol(prices, lam) if len(prices) > 5 else 0
                vol_hv = FinancialEngine.hist_vol(prices, 21) if len(prices) > 21 else vol_ew
                jpm    = FinancialEngine.jpm_vol(prices, lam) if len(prices) > 5 else {}

                self.app.spot    = price
                self.app.prices  = prices
                self.app.ticker  = ticker
                self.app.asset_info = result
                self.app.vol_ewma   = vol_ew
                self.app.vol_hv21   = vol_hv
                self.app.jpm_vols   = jpm
                self.app.lag_vol_atm = vol_ew

                self.after(0, lambda: self._update_cfg_ativo(nome, price, vol_ew, vol_hv))
            except Exception as ex:
                _msg = str(ex)
                self.after(0, lambda m=_msg: [
                    messagebox.showerror("Erro Yahoo Finance", m),
                    self._lbl_status.configure(text="● Erro", text_color=P["red"])
                ])

        threading.Thread(target=task, daemon=True).start()

    def _update_cfg_ativo(self, nome, price, vol_ew, vol_hv):
        self._cfg_lbl_nome.configure(text=nome[:40])
        self._cfg_lbl_spot.configure(text=f"Spot: R$ {price:,.2f}")
        self._cfg_lbl_vol_ew.configure(text=f"Vol EWMA: {vol_ew*100:.1f}%")
        self._cfg_lbl_vol_hv.configure(text=f"Vol HV21: {vol_hv*100:.1f}%")
        self._lbl_ticker_hdr.configure(text=f"📌 {self.app.ticker}  R${price:.2f}")
        self._lbl_status.configure(text="● Ativo carregado", text_color=P["green"])
        self._propagar_dados_ativo()

    def _confirmar_config(self):
        try:
            total = float(self.cfg_caixa_total.get().replace(",", "."))
            pct   = float(self.cfg_pct_caixa.get().replace(",", ".")) / 100
            taxa  = float(self.cfg_taxa.get().replace(",", ".")) / 100
            d1    = datetime.strptime(self.cfg_data_base.get(), "%Y-%m-%d").date()
            d_hj  = datetime.strptime(self.cfg_data_hoje.get(), "%Y-%m-%d").date()
            d2    = datetime.strptime(self.cfg_data_venc.get(), "%Y-%m-%d").date()
            pct_cdi = float(self.cfg_pct_cdi.get().replace(",", ".")) / 100

            self.app.caixa_total     = total
            self.app.pct_caixa       = pct
            self.app.taxa_prefixada  = taxa
            self.app.data_base       = d1
            self.app.data_hoje       = d_hj
            self.app.data_venc       = d2
            self.app.usar_derivativo = self.cfg_usar_deriv_var.get()

            self._lbl_status.configure(text="● Configuração OK", text_color=P["success"])
            messagebox.showinfo("✅ Configuração salva",
                f"Caixa total: R$ {total:,.2f}\n"
                f"Prefixado: R$ {total*pct:,.2f} ({pct*100:.1f}%)\n"
                f"Derivativo: R$ {total*(1-pct):,.2f} ({(1-pct)*100:.1f}%)\n"
                f"Taxa: {taxa*100:.2f}% a.a.\n"
                f"DU: {self.app.du}\n"
                f"Ticker: {self.app.ticker or '(sem derivativo)'}\n"
                f"CDI alvo: {pct_cdi*100:.0f}% do CDI")

            # Atualizar CDI/IPCA ao confirmar configuração
            threading.Thread(target=self._load_cdi, daemon=True).start()

            self.tabs.set("📡  Ativo & Volatilidade")
        except Exception as ex:
            messagebox.showerror("Erro configuração", str(ex))


    # ══════════════════════════════════════════════════════════════════════
    # PROPAGAÇÃO AUTOMÁTICA DE DADOS DO ATIVO PARA TODAS AS ABAS
    # ══════════════════════════════════════════════════════════════════════
    def _propagar_dados_ativo(self):
        """
        Após buscar o ativo, propaga Spot, Vol EWMA, Vol HV21, DU e taxa
        automaticamente para todas as abas que precisam desses dados.
        IMPORTANTE: MC e LSM usam spot_inicio (preço na data_inicio da operação).
        BS, Estrutura POF: usa spot_inicio também para calcular T=DU_total/252.
        """
        s = self.app
        if s.spot <= 0:
            return

        du  = s.du
        vol = s.vol_ewma
        spot_atual  = s.spot
        spot_ini    = s.spot_inicio if s.spot_inicio > 0 else s.spot
        taxa = s.taxa_prefixada
        r_pct = taxa * 100

        # ── Curva de Vol: preenche ATM e Spot (usa spot atual = referência de mercado)
        try:
            self.vol_atm.delete(0, "end")
            self.vol_atm.insert(0, f"{vol*100:.2f}")
            self.vol_spot.delete(0, "end")
            self.vol_spot.insert(0, f"{spot_atual:.2f}")
        except Exception:
            pass

        # ── Estrutura POF: spot_inicio para BS; taxa propagada
        try:
            self.est_spot.delete(0, "end")
            self.est_spot.insert(0, f"{spot_ini:.2f}")
            self.est_r.delete(0, "end")
            self.est_r.insert(0, f"{r_pct:.2f}")
            self.est_strike.delete(0, "end")
            self.est_strike.insert(0, f"{spot_ini:.2f}")
            self.est_sigma.delete(0, "end")
            self.est_sigma.insert(0, f"{vol*100:.2f}")
            self._est_auto_calc_bs()
        except Exception:
            pass

        # ── Monte Carlo: S0 = preço na data_inicio
        try:
            self.mc_s0.delete(0, "end")
            self.mc_s0.insert(0, f"{spot_ini:.2f}")
            self.mc_sigma.delete(0, "end")
            self.mc_sigma.insert(0, f"{vol*100:.2f}")
            self.mc_mu.delete(0, "end")
            self.mc_mu.insert(0, f"{r_pct:.2f}")
            self.mc_days.delete(0, "end")
            self.mc_days.insert(0, str(du))
        except Exception:
            pass

        # ── Análise BS: usa spot_inicio e DU_total
        try:
            self.an_s.delete(0, "end")
            self.an_s.insert(0, f"{spot_ini:.2f}")
            self.an_sig.delete(0, "end")
            self.an_sig.insert(0, f"{vol*100:.2f}")
            self.an_r.delete(0, "end")
            self.an_r.insert(0, f"{r_pct:.2f}")
            self.an_du.delete(0, "end")
            self.an_du.insert(0, str(du))
            self.an_k.delete(0, "end")
            self.an_k.insert(0, f"{spot_ini:.2f}")
        except Exception:
            pass

        # ── LSM: S0 = preço na data_inicio
        try:
            self.lsm_s0.delete(0, "end")
            self.lsm_s0.insert(0, f"{spot_ini:.2f}")
            self.lsm_vol.delete(0, "end")
            self.lsm_vol.insert(0, f"{vol*100:.2f}")
            self.lsm_r.delete(0, "end")
            self.lsm_r.insert(0, f"{r_pct:.2f}")
            self.lsm_du_total.delete(0, "end")
            self.lsm_du_total.insert(0, str(du))
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════════════════
    # ABA 2 — ATIVO & VOLATILIDADE
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_ativo(self, parent):
        parent.columnconfigure(0, weight=1, minsize=300)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        # ─ Painel esquerdo
        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=300)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "📡  Dados do Ativo").grid(row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        caption(left, "Ticker").grid(row=2, column=0, sticky="w", padx=16, pady=(4, 0))
        t_row = ctk.CTkFrame(left, fg_color="transparent")
        t_row.grid(row=3, column=0, sticky="w", padx=16)
        self.ativo_ticker = entry(t_row, self.app.ticker or "ABEV3", 140)
        self.ativo_ticker.pack(side="left", padx=(0, 6))
        btn_sm(t_row, "🔍", self._fetch_ativo, P["accent2"]).pack(side="left")

        caption(left, "Período").grid(row=4, column=0, sticky="w", padx=16, pady=(10, 0))
        self.ativo_range_var = ctk.StringVar(value="1y")
        ctk.CTkOptionMenu(left, variable=self.ativo_range_var,
                          values=["3mo", "6mo", "1y", "2y", "5y"],
                          fg_color=P["card2"], button_color=P["accent2"],
                          width=160).grid(row=5, column=0, sticky="w", padx=16, pady=(0, 8))

        caption(left, "λ EWMA").grid(row=6, column=0, sticky="w", padx=16, pady=(8, 0))
        self.ativo_lambda = entry(left, "0.94", 100)
        self.ativo_lambda.grid(row=7, column=0, sticky="w", padx=16)

        btn(left, "▶  Analisar Volatilidade", self._fetch_ativo).grid(
            row=8, column=0, padx=16, pady=12, sticky="ew")

        # Cards de resultado
        res = section(left)
        res.grid(row=9, column=0, sticky="ew", padx=16, pady=(0, 8))
        res.columnconfigure((0, 1), weight=1)

        caption(res, "MÉTRICAS DE VOL").grid(row=0, column=0, columnspan=2,
                                               sticky="w", padx=12, pady=(10, 4))
        self._vol_cards = {}
        vol_metrics = [
            ("Vol EWMA (a.a.)",   "ewma_aa",  P["yellow"]),
            ("Vol HV-21d (a.a.)", "hv21",     P["accent2"]),
            ("Vol J.P.M 1d",      "jpm_1d",   P["accent"]),
            ("Vol J.P.M 10d",     "jpm_10d",  P["accent"]),
            ("Vol J.P.M Mensal",  "jpm_21d",  P["green"]),
            ("Spot Atual",        "spot_val", P["text"]),
        ]
        for i, (name, key, color) in enumerate(vol_metrics):
            r, c = divmod(i, 2)
            f = ctk.CTkFrame(res, fg_color=P["card2"], corner_radius=6)
            f.grid(row=r+1, column=c, sticky="nsew", padx=5, pady=4)
            caption(f, name).pack(padx=8, pady=(6, 0), anchor="w")
            vl = lbl(f, "—", size=13, weight="bold", color=color)
            vl.pack(padx=8, pady=(0, 6), anchor="w")
            self._vol_cards[key] = vl

        # CDI info box
        cdi_box = section(left)
        cdi_box.grid(row=10, column=0, sticky="ew", padx=16, pady=(0, 16))
        caption(cdi_box, "CDI D+0  (fonte BCB/Yahoo)").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self._lbl_cdi_diario = lbl(cdi_box, "—", size=11, color=P["green"])
        self._lbl_cdi_diario.grid(row=1, column=0, sticky="w", padx=12)
        self._lbl_cdi_mensal = lbl(cdi_box, "—", size=11, color=P["green"])
        self._lbl_cdi_mensal.grid(row=2, column=0, sticky="w", padx=12)
        self._lbl_cdi_anual  = lbl(cdi_box, "—", size=11, color=P["green"])
        self._lbl_cdi_anual.grid(row=3, column=0, sticky="w", padx=12, pady=(0, 10))

        # ─ Gráfico
        self._ativo_chart_frame = card(parent)
        self._ativo_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

        # Popular se já tiver dados
        if len(self.app.prices) > 2:
            self.after(200, self._draw_ativo_chart)

    def _fetch_ativo(self):
        ticker = self.ativo_ticker.get().strip().upper()
        rng    = self.ativo_range_var.get()
        lam    = float(self.ativo_lambda.get())
        self._lbl_status.configure(text="● Carregando...", text_color=P["yellow"])

        def task():
            try:
                data   = self.brapi.get_quote(ticker, range_=rng)
                result = data.get("results", [{}])[0]
                hist   = result.get("historicalDataPrice", [])
                price  = float(result.get("regularMarketPrice", 0) or 0)

                prices = np.array([h["close"] for h in hist if h.get("close")], dtype=float)
                vol_ew = FinancialEngine.ewma_vol(prices, lam) if len(prices) > 5 else 0
                vol_hv = FinancialEngine.hist_vol(prices, 21) if len(prices) > 21 else vol_ew
                jpm    = FinancialEngine.jpm_vol(prices, lam) if len(prices) > 5 else {}
                ewma_s = FinancialEngine.ewma_series(prices, lam) if len(prices) > 2 else np.array([])

                self.app.spot       = price
                self.app.prices     = prices
                self.app.prices_hist = hist   # lista raw com timestamps
                self.app.ticker     = ticker
                self.app.asset_info = result
                self.app.vol_ewma   = vol_ew
                self.app.vol_hv21   = vol_hv
                self.app.jpm_vols   = jpm
                self.app.lag_vol_atm = vol_ew

                # Busca preço na data_inicio (S0 real para MC/LSM)
                s_ini = FinancialEngine.spot_at_date(hist, self.app.data_base)
                if np.isnan(s_ini) or s_ini <= 0:
                    s_ini = prices[0] if len(prices) > 0 else price
                self.app.spot_inicio = s_ini

                self.after(0, lambda: self._update_ativo_ui(result, prices, price, vol_ew, vol_hv, jpm, ewma_s, hist))
            except Exception as ex:
                _msg = str(ex)
                self.after(0, lambda m=_msg: [
                    messagebox.showerror("Erro Yahoo Finance", m),
                    self._lbl_status.configure(text="● Erro", text_color=P["red"])
                ])

        threading.Thread(target=task, daemon=True).start()

    def _update_ativo_ui(self, result, prices, price, vol_ew, vol_hv, jpm, ewma_s, hist):
        self._lbl_status.configure(text="● Online", text_color=P["success"])
        self._lbl_ticker_hdr.configure(
            text=f"📌 {self.app.ticker}  R${price:.2f}")

        self._vol_cards["ewma_aa"].configure(text=f"{vol_ew*100:.2f}%")
        self._vol_cards["hv21"].configure(text=f"{vol_hv*100:.2f}%")
        self._vol_cards["jpm_1d"].configure(text=f"{jpm.get('vol_1d_pct', 0):.4f}%")
        self._vol_cards["jpm_10d"].configure(text=f"{jpm.get('vol_10d_pct', 0):.3f}%")
        self._vol_cards["jpm_21d"].configure(text=f"{jpm.get('vol_21d_pct', 0):.3f}%")
        self._vol_cards["spot_val"].configure(text=f"R$ {price:,.2f}")

        cdi_a = self.app.cdi_aa
        self._lbl_cdi_diario.configure(
            text=f"Diária: {self.app.cdi_diario*100:.6f}% a.d.")
        self._lbl_cdi_mensal.configure(
            text=f"Mensal: {self.app.cdi_mensal*100:.4f}% a.m.")
        self._lbl_cdi_anual.configure(
            text=f"Anual:  {cdi_a*100:.2f}% a.a.")

        self._draw_ativo_chart(prices, ewma_s, hist)
        self._propagar_dados_ativo()

    def _draw_ativo_chart(self, prices=None, ewma_s=None, hist=None):
        if prices is None:
            prices = self.app.prices
        if len(prices) < 2:
            return

        fig = Figure(figsize=(10, 6), dpi=94)
        fig.patch.set_facecolor(P["chart_bg"])
        gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

        closes = prices
        rets   = np.diff(closes) / closes[:-1]
        vol20  = pd.Series(rets).rolling(20).std() * np.sqrt(252) * 100
        ewma_plot = FinancialEngine.ewma_series(closes, 0.94) * 100

        # Preço
        ax1 = fig.add_subplot(gs[0, :])
        ax1.set_facecolor(P["panel"])
        ax1.plot(range(len(closes)), closes, color=P["accent"], linewidth=1.8)
        ax1.fill_between(range(len(closes)), closes, closes.min() * 0.99,
                         alpha=0.12, color=P["accent"])
        ax1.axhline(closes[-1], color=P["yellow"], linewidth=1, linestyle="--",
                    label=f"Último: R${closes[-1]:.2f}")
        ax1.set_title(f"{self.app.ticker} — Histórico de Preços", fontsize=12)
        ax1.set_xlabel("Pregões (nº sequencial)"); ax1.set_ylabel("Preço (R$)")
        ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

        # Retornos
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.set_facecolor(P["panel"])
        colors = [P["green"] if r >= 0 else P["red"] for r in rets]
        ax2.bar(range(len(rets)), rets * 100, color=colors, width=1.0, alpha=0.8)
        ax2.set_title("Retornos Diários (%)", fontsize=10)
        ax2.set_xlabel("Pregão (nº)"); ax2.set_ylabel("Retorno (%)")
        ax2.grid(True, alpha=0.3)

        # Vol EWMA vs HV
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.set_facecolor(P["panel"])
        ax3.plot(range(len(ewma_plot)), ewma_plot, color=P["yellow"], linewidth=1.6,
                 label="EWMA (λ=0.94)")
        ax3.plot(range(len(vol20)), vol20.values, color=P["accent2"], linewidth=1.4,
                 linestyle="--", label="HV-20d")
        ax3.set_title("Volatilidade Anualizada (%)", fontsize=10)
        ax3.set_xlabel("Pregão (nº)"); ax3.set_ylabel("Volatilidade (% a.a.)")
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

        # Histograma retornos
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.set_facecolor(P["panel"])
        ax4.hist(rets * 100, bins=50, color=P["accent2"], alpha=0.75, edgecolor=P["panel"])
        mu_r, sd_r = np.mean(rets)*100, np.std(rets)*100
        ax4.axvline(mu_r, color=P["yellow"], linewidth=1.5, label=f"μ={mu_r:.3f}%")
        ax4.axvline(mu_r - 2*sd_r, color=P["red"], linewidth=1, linestyle="--")
        ax4.axvline(mu_r + 2*sd_r, color=P["green"], linewidth=1, linestyle="--")
        ax4.set_title("Distribuição de Retornos", fontsize=10)
        ax4.set_xlabel("Retorno Diário (%)"); ax4.set_ylabel("Frequência")
        ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

        # Retorno acumulado
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.set_facecolor(P["panel"])
        cum = np.cumprod(1 + rets) * closes[0]
        ax5.plot(range(len(cum)), cum, color=P["success"], linewidth=1.5)
        ax5.fill_between(range(len(cum)), cum, cum.min()*0.995, alpha=0.1, color=P["success"])
        ax5.set_title("Retorno Acumulado (rebase no preço inicial)", fontsize=10)
        ax5.set_xlabel("Pregão (nº)"); ax5.set_ylabel("Preço Rebaseado (R$)")
        ax5.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._ativo_chart_frame)


    # ══════════════════════════════════════════════════════════════════════
    # ABA 3 — CURVA DE VOL (LAGRANGE 3 NÓS)
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_vol(self, parent):
        parent.columnconfigure(0, weight=1, minsize=320)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=320)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "📈  Curva de Vol — Lagrange 3 Nós").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        caption(left, "Nós fixos em 10%, 50% e 90% delta (moneyness proxy).").grid(
            row=1, column=0, sticky="w", padx=16)

        # Status automático
        self._lagrange_status = lbl(left,
            "Status: Aguardando Monte Carlo...",
            size=10, color=P["yellow"])
        self._lagrange_status.grid(row=2, column=0, sticky="w", padx=16, pady=(2, 4))

        divider(left).grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 12))

        params_vol = [
            ("Vol ATM (nó central, %):",         "vol_atm",     "25.0"),
            ("Spot ATM (S₀):",                    "vol_spot",    "50.00"),
            ("Skew OTM call (+%, nó 90delta):",   "vol_skew_otm","0.0"),
            ("Skew ITM put (+%, nó 10delta):",    "vol_skew_itm","0.0"),
        ]
        for i, (lb, attr, default) in enumerate(params_vol):
            caption(left, lb).grid(row=4+i*2, column=0, sticky="w", padx=16, pady=(6, 0))
            e = entry(left, default, 160)
            e.grid(row=5+i*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        divider(left).grid(row=13, column=0, sticky="ew", padx=16, pady=(12, 8))

        caption(left, "Interpolação Lagrange em strikes adicionais:").grid(
            row=14, column=0, sticky="w", padx=16)

        tbl_frame = ctk.CTkFrame(left, fg_color="transparent")
        tbl_frame.grid(row=15, column=0, sticky="nsew", padx=12, pady=4)
        self.vol_tree = ttk.Treeview(tbl_frame, columns=("Strike", "Vol%", "Moneyness"),
                                      show="headings", height=7, style="Pro.Treeview")
        for c, w in [("Strike", 80), ("Vol%", 70), ("Moneyness", 80)]:
            self.vol_tree.heading(c, text=c)
            self.vol_tree.column(c, width=w, anchor="center")
        vsb = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.vol_tree.yview)
        self.vol_tree.configure(yscrollcommand=vsb.set)
        self.vol_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        add_row = ctk.CTkFrame(left, fg_color="transparent")
        add_row.grid(row=16, column=0, sticky="w", padx=12, pady=4)
        self.vol_add_k = entry(add_row, "55", 80)
        self.vol_add_k.pack(side="left", padx=4)
        self.vol_add_v = entry(add_row, "28", 70)
        self.vol_add_v.pack(side="left", padx=4)
        btn_sm(add_row, "+ Ponto", self._add_vol_point, P["accent2"]).pack(side="left", padx=4)
        btn_sm(add_row, "🗑 Excluir", self._delete_vol_point, "#3A1A1A").pack(side="left", padx=4)

        btn(left, "▶  Plotar Smile / Skew", self._draw_vol_curve).grid(
            row=17, column=0, padx=16, pady=(8, 4), sticky="ew")
        btn_sm(left, "↑ Preencher com Vol EWMA", self._preencher_vol_ewma, P["card2"]).grid(
            row=18, column=0, padx=16, pady=(0, 4), sticky="ew")
        btn(left, "🔄 Auto-Gerar (MC+LSM)", self._lagrange_auto_gerar, P["accent3"]).grid(
            row=19, column=0, padx=16, pady=(0, 8), sticky="ew")
        btn(left, "📡 Buscar Opções Yahoo Finance",
            self._buscar_opcoes_yahoo_vol, P["accent2"]).grid(
            row=20, column=0, padx=16, pady=(0, 4), sticky="ew")
        self._vol_yahoo_status = caption(left, "")
        self._vol_yahoo_status.grid(row=21, column=0, sticky="w", padx=16, pady=(0, 16))

        self._vol_extra = []   # pontos extras

        # Chart
        self._vol_chart_frame = card(parent)
        self._vol_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

    def _preencher_vol_ewma(self):
        if self.app.vol_ewma > 0:
            self.vol_atm.delete(0, "end")
            self.vol_atm.insert(0, f"{self.app.vol_ewma*100:.2f}")

        spot = self.app.spot_inicio if self.app.spot_inicio > 0 else self.app.spot
        if spot > 0:
            self.vol_spot.delete(0, "end")
            self.vol_spot.insert(0, f"{spot:.2f}")

        # DEFAULT NÃO-ZERO para evitar reta constante
        self.vol_skew_otm.delete(0, "end")
        self.vol_skew_otm.insert(0, "2.0")
        self.vol_skew_itm.delete(0, "end")
        self.vol_skew_itm.insert(0, "4.0")

    def _add_vol_point(self):
        try:
            k = float(self.vol_add_k.get())
            v = float(self.vol_add_v.get())
            self._vol_extra.append((k, v))
            spot = float(self.vol_spot.get())
            m = (k - spot) / spot * 100
            self.vol_tree.insert("", "end", values=(f"{k:.2f}", f"{v:.2f}%", f"{m:+.1f}%"))
        except Exception as ex:
            messagebox.showerror("Erro", str(ex))

    def _delete_vol_point(self):
        """Exclui apenas o nó extra selecionado na tabela."""
        sel = self.vol_tree.selection()
        if not sel:
            messagebox.showinfo("Excluir Ponto", "Selecione um ponto na tabela para excluir.")
            return
        item = sel[0]
        idx = self.vol_tree.index(item)
        if 0 <= idx < len(self._vol_extra):
            self._vol_extra.pop(idx)
        self.vol_tree.delete(item)

    def _buscar_opcoes_yahoo_vol(self):
        """Busca dados reais de opções do Yahoo Finance para a curva de vol."""
        try:
            ticker = self.app.ticker
            if not ticker:
                messagebox.showwarning("Yahoo Finance",
                    "Carregue um ativo primeiro (Aba Ativo).")
                return
            self._vol_yahoo_status.configure(
                text="🔄 Buscando opções... (funcionalidade em desenvolvimento)",
                text_color=P["yellow"])
        except Exception as ex:
            messagebox.showerror("Erro Yahoo Finance", str(ex))

    def _lagrange_auto_gerar(self):
        """
        Gera automaticamente os 3 nós de Lagrange (10/50/90 percentis)
        a partir do Monte Carlo com os parâmetros atuais do ativo.
        Preenche os campos de ATM, Skew OTM e Skew ITM automaticamente.
        """
        try:
            s = self.app
            S0  = s.spot_inicio if s.spot_inicio > 0 else s.spot
            if S0 <= 0:
                messagebox.showwarning("Auto Lagrange",
                    "Carregue o ativo primeiro para obter o preço na data de início.")
                return
            mu   = s.taxa_prefixada
            vol  = s.vol_ewma if s.vol_ewma > 0 else 0.25
            du   = s.du if s.du > 0 else 252

            nodes_k, nodes_v = FinancialEngine.lagrange_auto_from_mc(S0, mu, vol, du)

            v_itm, v_atm, v_otm = nodes_v[0], nodes_v[1], nodes_v[2]
            sk_otm = max(0.0, v_otm - v_atm)
            sk_itm = max(0.0, v_itm - v_atm)

            self.vol_atm.delete(0, "end"); self.vol_atm.insert(0, f"{v_atm*100:.2f}")
            self.vol_spot.delete(0, "end"); self.vol_spot.insert(0, f"{nodes_k[1]:.2f}")
            self.vol_skew_otm.delete(0, "end"); self.vol_skew_otm.insert(0, f"{sk_otm*100:.2f}")
            self.vol_skew_itm.delete(0, "end"); self.vol_skew_itm.insert(0, f"{sk_itm*100:.2f}")

            # Salva no state
            s.lag_vol_atm  = v_atm
            s.lag_skew_otm = sk_otm
            s.lag_skew_itm = sk_itm

            messagebox.showinfo("Auto Lagrange ✓",
                f"Nós gerados automaticamente via MC ({du} DU):\n"
                f"  ITM (P10): R${nodes_k[0]:.2f}  σ={v_itm*100:.1f}%\n"
                f"  ATM (P50): R${nodes_k[1]:.2f}  σ={v_atm*100:.1f}%\n"
                f"  OTM (P90): R${nodes_k[2]:.2f}  σ={v_otm*100:.1f}%\n"
                f"  Skew OTM: +{sk_otm*100:.2f}%   Skew ITM: +{sk_itm*100:.2f}%")
            self._draw_vol_curve()
        except Exception as ex:
            messagebox.showerror("Erro Auto Lagrange", str(ex))
        except Exception as ex:
            messagebox.showerror("Erro", str(ex))

    def _draw_vol_curve(self):
        try:
            # Spot: SEMPRE usar spot_inicio (preço na data_base)
            spot = self.app.spot_inicio if self.app.spot_inicio > 0 else \
                   float(self.vol_spot.get() or 50)

            fonte = "Manual (execute MC para automático)"
            nodes_k = None
            nodes_v = None
            all_k = None
            all_v = None

            # ── PRIORIDADE 1: Dados automáticos do MC+LSM ────────────────
            if self.app.lagrange_auto_ready:
                all_k = self.app.lagrange_auto_all_k.copy()
                all_v = self.app.lagrange_auto_all_v.copy()
                nodes_k = self.app.lagrange_auto_nodes_k
                nodes_v = self.app.lagrange_auto_nodes_v

                # Adicionar pontos LSM se disponíveis
                if self.app.lagrange_lsm_strikes is not None:
                    all_k = np.concatenate([all_k, self.app.lagrange_lsm_strikes])
                    all_v = np.concatenate([all_v, self.app.lagrange_lsm_vols])

                # Atualizar campos na UI
                self.vol_atm.delete(0, "end")
                self.vol_atm.insert(0, f"{self.app.vol_ewma*100:.2f}" if self.app.vol_ewma > 0
                                    else f"{self.app.lagrange_auto_nodes_v[1]*100:.2f}")
                self.vol_spot.delete(0, "end")
                self.vol_spot.insert(0, f"{spot:.2f}")
                self.vol_skew_otm.delete(0, "end")
                self.vol_skew_otm.insert(0, f"{self.app.lagrange_skew_otm_auto*100:.2f}")
                self.vol_skew_itm.delete(0, "end")
                self.vol_skew_itm.insert(0, f"{self.app.lagrange_skew_itm_auto*100:.2f}")

                # Limpar pontos extras manuais
                self._vol_extra = []
                for item in self.vol_tree.get_children():
                    self.vol_tree.delete(item)

                fonte = self.app.lagrange_fonte

            else:
                # ── PRIORIDADE 2: Fallback manual ────────────────────────
                vol_atm = float(self.vol_atm.get() or 25) / 100
                sk_otm  = float(self.vol_skew_otm.get() or 2) / 100
                sk_itm  = float(self.vol_skew_itm.get() or 4) / 100

                nodes_k, nodes_v = self.eng.lagrange_3nodes(spot, vol_atm, sk_otm, sk_itm)

                extra_k = [p[0] for p in self._vol_extra]
                extra_v = [p[1] / 100 for p in self._vol_extra]

                all_k = np.array(list(nodes_k) + extra_k)
                all_v = np.array(list(nodes_v) + extra_v)

                # Salva no state
                self.app.lag_vol_atm  = vol_atm
                self.app.lag_skew_otm = sk_otm
                self.app.lag_skew_itm = sk_itm

            # Ordenar por strike
            order = np.argsort(all_k)
            all_k = all_k[order]
            all_v = all_v[order]

            x_fine = np.linspace(spot * 0.75, spot * 1.30, 500)
            y_lag  = self.eng.lagrange_interpolate(all_k, all_v, x_fine)
            y_lag  = np.clip(y_lag, 0.01, None)

            moneyness = (x_fine - spot) / spot * 100

            fig = Figure(figsize=(9, 5.5), dpi=94)
            fig.patch.set_facecolor(P["chart_bg"])
            gs_fig = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)

            # Smile
            ax1 = fig.add_subplot(gs_fig[0, :])
            ax1.set_facecolor(P["panel"])
            ax1.plot(x_fine, y_lag * 100, color=P["accent2"], linewidth=2.5,
                     label=f"Smile Lagrange — {fonte}")
            # Nós
            if nodes_k is not None and nodes_v is not None:
                ax1.scatter(nodes_k, nodes_v * 100, color=P["yellow"], s=120, zorder=6,
                            label="Nós (P10/P50/P90 MC)", marker="D")
            # Pontos LSM extras
            if self.app.lagrange_lsm_strikes is not None and self.app.lagrange_auto_ready:
                ax1.scatter(self.app.lagrange_lsm_strikes,
                            self.app.lagrange_lsm_vols * 100,
                            color=P["accent3"], s=90, zorder=7, label="Pontos LSM", marker="^")
            # Pontos manuais extras
            if self._vol_extra:
                extra_k = [p[0] for p in self._vol_extra]
                extra_v = [p[1] for p in self._vol_extra]
                ax1.scatter(extra_k, extra_v, color=P["accent"], s=70, zorder=5,
                            label="Pontos extras")
            ax1.fill_between(x_fine, y_lag * 100, np.clip(y_lag * 100 - 2, 0, None),
                             alpha=0.12, color=P["accent2"])
            ax1.axvline(spot, color=P["yellow"], linewidth=1.5, linestyle=":",
                        label=f"ATM = R${spot:.2f}")
            ax1.set_title(f"VOLATILIDADE IMPLÍCITA — Smile / Skew  |  Fonte: {fonte}", fontsize=11)
            ax1.set_xlabel("Strike (R$)"); ax1.set_ylabel("Volatilidade Implícita (% a.a.)")
            ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

            # Eixo secundário: moneyness
            ax1b = ax1.twiny()
            ax1b.set_xlim(ax1.get_xlim())
            tick_ks = np.array([spot*0.85, spot*0.92, spot, spot*1.08, spot*1.15])
            ax1b.set_xticks(tick_ks)
            ax1b.set_xticklabels([f"{(k-spot)/spot*100:+.0f}%" for k in tick_ks],
                                  fontsize=8, color=P["muted"])

            # Skew (derivada numérica)
            ax2 = fig.add_subplot(gs_fig[1, 0])
            ax2.set_facecolor(P["panel"])
            skew_num = np.gradient(y_lag * 100, x_fine)
            ax2.plot(x_fine, skew_num, color=P["red"], linewidth=2)
            ax2.axhline(0, color=P["muted"], linewidth=0.8)
            ax2.axvline(spot, color=P["yellow"], linewidth=1, linestyle=":")
            ax2.set_title("Skew de Volatilidade (∂σ/∂K)", fontsize=10)
            ax2.set_xlabel("Strike (R$)"); ax2.set_ylabel("Skew (∂σ/∂K)")
            ax2.grid(True, alpha=0.3)

            # Curvatura (convexidade)
            ax3 = fig.add_subplot(gs_fig[1, 1])
            ax3.set_facecolor(P["panel"])
            conv_num = np.gradient(skew_num, x_fine)
            ax3.plot(x_fine, conv_num, color=P["accent"], linewidth=2)
            ax3.axhline(0, color=P["muted"], linewidth=0.8)
            ax3.axvline(spot, color=P["yellow"], linewidth=1, linestyle=":")
            ax3.set_title("Convexidade — Curvatura do Smile (∂²σ/∂K²)", fontsize=10)
            ax3.set_xlabel("Strike (R$)"); ax3.set_ylabel("Convexidade (∂²σ/∂K²)")
            ax3.grid(True, alpha=0.3)

            fig.tight_layout()
            embed_chart(fig, self._vol_chart_frame)

            # Atualizar label de status
            try:
                if "automático" in fonte.lower():
                    self._lagrange_status.configure(
                        text=f"✅ {fonte} — coerente com o papel",
                        text_color=P["green"])
                else:
                    self._lagrange_status.configure(
                        text="⚠️ Execute Monte Carlo primeiro para curva automática",
                        text_color=P["yellow"])
            except Exception:
                pass

        except Exception as ex:
            messagebox.showerror("Erro curva de vol", str(ex))


    # ══════════════════════════════════════════════════════════════════════
    # ABA 4 — ESTRUTURA DE OPÇÕES / POF
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_estrutura(self, parent):
        parent.columnconfigure(0, weight=1, minsize=340)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=340)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure((0, 1), weight=1)

        h2(left, "📊  Pernas da Estrutura POF").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 12))

        row = 2
        for lb, attr, opts in [("Tipo", "est_tipo", ["Call", "Put"]),
                                 ("Ação", "est_acao", ["Compra", "Venda"])]:
            caption(left, lb).grid(row=row, column=0, sticky="w", padx=16, pady=(6, 0))
            var = ctk.StringVar(value=opts[0])
            setattr(self, attr + "_var", var)
            ctk.CTkOptionMenu(left, variable=var, values=opts,
                              fg_color=P["card2"], button_color=P["accent2"],
                              command=lambda _: self._est_auto_calc_bs(),
                              width=140).grid(row=row+1, column=0, sticky="w", padx=16, pady=(0, 4))
            row += 2

        num_fields = [
            ("Strike (R$)",    "est_strike", "50.00"),
            ("Quantidade",     "est_qty",    "1"),
            ("Prêmio (R$)",    "est_premio", "2.50"),
            ("Vol Implícita %","est_sigma",  "25.0"),
        ]
        col_idx = 0
        for i, (lb, attr, default) in enumerate(num_fields):
            c = i % 2
            r_base = row + (i // 2) * 3
            caption(left, lb).grid(row=r_base, column=c, sticky="w", padx=16, pady=(8, 0))
            e = entry(left, default, 120)
            e.grid(row=r_base+1, column=c, sticky="w", padx=16, pady=(0, 4))
            setattr(self, attr, e)

        # Auto-calc BS on strike or sigma change
        self.est_strike.bind("<KeyRelease>", lambda e: self._est_auto_calc_bs())
        self.est_sigma.bind("<KeyRelease>", lambda e: self._est_auto_calc_bs())

        row += 8
        btn(left, "＋  Adicionar Perna", self._add_leg, P["accent2"]).grid(
            row=row, column=0, columnspan=2, padx=16, pady=8, sticky="ew")
        row += 1
        # ── Botões de gestão das pernas (excluir selecionado / limpar tudo)
        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=row, column=0, columnspan=2, padx=16, pady=(0, 4), sticky="ew")
        btn_row.columnconfigure((0, 1), weight=1)
        btn_sm(btn_row, "🗑 Excluir Selecionado", self._delete_selected_leg, "#3A1A1A").grid(
            row=0, column=0, sticky="ew", padx=(0, 4))
        btn_sm(btn_row, "🗑 Limpar Tudo", self._clear_legs, "#3A1A1A").grid(
            row=0, column=1, sticky="ew", padx=(4, 0))
        row += 1

        # Spot & taxa
        divider(left).grid(row=row, column=0, columnspan=2, sticky="ew", padx=16, pady=8)
        row += 1
        caption(left, "Spot (S₀)").grid(row=row, column=0, sticky="w", padx=16)
        self.est_spot = entry(left, str(self.app.spot or 50), 120)
        self.est_spot.grid(row=row+1, column=0, sticky="w", padx=16, pady=(0, 4))

        caption(left, "Taxa r (% a.a.)").grid(row=row, column=1, sticky="w", padx=16)
        self.est_r = entry(left, f"{self.app.taxa_prefixada*100:.2f}", 120)
        self.est_r.grid(row=row+1, column=1, sticky="w", padx=16, pady=(0, 4))
        row += 2

        btn_sm(left, "↑ Spot do ativo", self._usar_spot_ativo, P["card2"]).grid(
            row=row, column=0, sticky="w", padx=16, pady=2)
        row += 1

        # Tabela pernas
        divider(left).grid(row=row, column=0, columnspan=2, sticky="ew", padx=16, pady=8)
        row += 1
        caption(left, "PERNAS ATIVAS").grid(row=row, column=0, columnspan=2, sticky="w", padx=16)
        row += 1

        legs_frame = ctk.CTkFrame(left, fg_color="transparent")
        legs_frame.grid(row=row, column=0, columnspan=2, sticky="nsew", padx=12, pady=4)
        cols = ("Tipo", "Ação", "Strike", "Qty", "Prêmio", "Vol%")
        self.legs_tree = ttk.Treeview(legs_frame, columns=cols, show="headings",
                                       height=6, style="Pro.Treeview")
        for c in cols:
            self.legs_tree.heading(c, text=c)
            self.legs_tree.column(c, width=55, anchor="center")
        self.legs_tree.pack(fill="both", expand=True)

        btn(left, "▶  Calcular Payoff", self._draw_payoff, P["success"], P["green"], "#000").grid(
            row=row+1, column=0, columnspan=2, padx=16, pady=12, sticky="ew")

        # Chart
        self._est_chart_frame = card(parent)
        self._est_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

    def _usar_spot_ativo(self):
        if self.app.spot > 0:
            self.est_spot.delete(0, "end")
            self.est_spot.insert(0, f"{self.app.spot:.2f}")

    def _est_auto_calc_bs(self):
        """Calcula automaticamente o prêmio BS quando tipo ou ação muda na estrutura POF."""
        try:
            spot = float(self.est_spot.get()) if self.est_spot.get() else self.app.spot
            strike = float(self.est_strike.get()) if self.est_strike.get() else spot
            sigma = float(self.est_sigma.get()) / 100 if self.est_sigma.get() else self.app.vol_ewma
            r = float(self.est_r.get()) / 100 if self.est_r.get() else self.app.taxa_prefixada
            du = self.app.du
            T = du / 252 if du > 0 else 1/252
            tipo = self.est_tipo_var.get().lower()
            if spot > 0 and sigma > 0 and T > 0:
                premio_bs = self.eng.bs_price(spot, strike, T, r, sigma, tipo)
                self.est_premio.delete(0, "end")
                self.est_premio.insert(0, f"{premio_bs:.2f}")
        except Exception:
            pass

    def _add_leg(self):
        try:
            leg = dict(
                tipo=self.est_tipo_var.get(), acao=self.est_acao_var.get(),
                strike=float(self.est_strike.get()),
                qty=float(self.est_qty.get()),
                premio=float(self.est_premio.get()),
                sigma=float(self.est_sigma.get()) / 100,
            )
            self.app.legs.append(leg)
            vals = (leg["tipo"], leg["acao"], f'{leg["strike"]:.2f}',
                    f'{leg["qty"]:.0f}', f'{leg["premio"]:.2f}', f'{leg["sigma"]*100:.1f}%')
            self.legs_tree.insert("", "end", values=vals)
            self._draw_payoff()
        except Exception as ex:
            messagebox.showerror("Erro", str(ex))

    def _delete_selected_leg(self):
        """Exclui apenas a perna selecionada na tabela (não limpa tudo)."""
        sel = self.legs_tree.selection()
        if not sel:
            messagebox.showinfo("Excluir Perna", "Selecione uma perna na tabela para excluir.")
            return
        item = sel[0]
        idx = self.legs_tree.index(item)
        if 0 <= idx < len(self.app.legs):
            self.app.legs.pop(idx)
        self.legs_tree.delete(item)
        if self.app.legs:
            self._draw_payoff()
        else:
            for w in self._est_chart_frame.winfo_children():
                w.destroy()

    def _clear_legs(self):
        self.app.legs.clear()
        for item in self.legs_tree.get_children():
            self.legs_tree.delete(item)
        for w in self._est_chart_frame.winfo_children():
            w.destroy()

    def _draw_payoff(self):
        if not self.app.legs:
            return
        try:
            S0 = float(self.est_spot.get())
            r  = float(self.est_r.get()) / 100
            # Fix 3: T calculado desde a DATA DE INÍCIO da operação (não da data presente)
            # O gráfico de payoff representa a estrutura do começo da operação
            du_total = FinancialEngine.du_between(
                self.app.data_base, self.app.data_venc, self.app.feriados_b3)
            T  = du_total / 252 if du_total > 0 else 1/252

            S_range = np.linspace(S0 * 0.50, S0 * 1.55, 500)
            payoff  = self.app.payoff(S_range)

            bs_pnl = np.zeros_like(S_range)
            for leg in self.app.legs:
                K, sig, p = leg["strike"], leg["sigma"], leg["premio"]
                sign = 1 if leg["acao"] == "Compra" else -1
                # BS calculado com T do INÍCIO da operação
                bs_v = np.array([self.eng.bs_price(s, K, T, r, sig, leg["tipo"].lower())
                                  for s in S_range])
                bs_pnl += sign * leg["qty"] * (bs_v - p)

            fig = Figure(figsize=(9, 5.5), dpi=94)
            fig.patch.set_facecolor(P["chart_bg"])
            gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

            ax1 = fig.add_subplot(gs_fig[0, :])
            ax1.set_facecolor(P["panel"])
            ax1.plot(S_range, payoff, color=P["accent"], linewidth=2.2, label="Payoff no Vencimento")
            ax1.plot(S_range, bs_pnl, color=P["yellow"], linewidth=1.6,
                     linestyle="--", label=f"P&L BS (início operação, T={T*252:.0f} DU)")
            ax1.axhline(0, color=P["muted"], linewidth=0.8)
            ax1.axvline(S0, color=P["green"], linewidth=1.2, linestyle=":",
                        alpha=0.8, label=f"Spot={S0:.2f}")
            ax1.fill_between(S_range, payoff, 0, where=(payoff > 0), alpha=0.15, color=P["green"])
            ax1.fill_between(S_range, payoff, 0, where=(payoff < 0), alpha=0.15, color=P["red"])
            ax1.set_title(f"PAYOFF DA ESTRUTURA POF — {len(self.app.legs)} perna(s)"
                          f"  |  Data Início: {self.app.data_base}  →  Venc.: {self.app.data_venc}",
                          fontsize=11)
            ax1.set_xlabel("Preço no Vencimento (R$)"); ax1.set_ylabel("P&L (R$)")
            ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

            greek_labels = {
                "delta": ("Delta (Δ)", "Delta (Δ)"),
                "gamma": ("Gamma (Γ)", "Gamma (Γ / R$²)"),
                "theta": ("Theta (Θ/dia)", "Theta (R$/dia)"),
            }
            greek_plots = [("delta","Delta",P["accent2"]),
                           ("gamma","Gamma",P["yellow"]),
                           ("theta","Theta",P["red"]),]
            spots = np.linspace(S0*0.7, S0*1.3, 150)
            for gi, (gk, gn, gc) in enumerate(greek_plots):
                axi = fig.add_subplot(gs_fig[1, gi])
                axi.set_facecolor(P["panel"])
                total_g = np.zeros(len(spots))
                for leg in self.app.legs:
                    sign = 1 if leg["acao"] == "Compra" else -1
                    g_vals = [self.eng.greeks(s, leg["strike"], T, r,
                                              leg["sigma"], leg["tipo"].lower())[gk]
                              for s in spots]
                    total_g += sign * leg["qty"] * np.array(g_vals)
                axi.plot(spots, total_g, color=gc, linewidth=2)
                axi.axvline(S0, color=P["muted"], linewidth=0.8, linestyle=":")
                axi.axhline(0, color=P["muted"], linewidth=0.6)
                gl = greek_labels.get(gk, (gn, gn))
                axi.set_title(f"{gl[0]} da Estrutura", fontsize=10)
                axi.set_xlabel("Spot (R$)"); axi.set_ylabel(gl[1])
                axi.grid(True, alpha=0.3)

            fig.tight_layout()
            embed_chart(fig, self._est_chart_frame)
        except Exception as ex:
            messagebox.showerror("Erro Payoff", str(ex))


    # ══════════════════════════════════════════════════════════════════════
    # ABA 5 — MONTE CARLO
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_mc(self, parent):
        parent.columnconfigure(0, weight=1, minsize=280)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=280)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "🎲  Monte Carlo — Simulação de Preços").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        mc_fields = [
            ("Preço Inicial S₀",   "mc_s0",    "50.00"),
            ("Drift μ / Taxa r (% a.a.) — mesma taxa de todas as abas", "mc_mu", f"{TAXA_LIVRE_RISCO_GLOBAL*100:.1f}"),
            ("Vol σ (% a.a.)",      "mc_sigma", "30.0"),
            ("Dias Úteis",          "mc_days",  "252"),
            ("Nº Simulações",       "mc_sims",  "5000"),
            ("Seed Aleatório",      "mc_seed",  "42"),
        ]
        for i, (lb, attr, default) in enumerate(mc_fields):
            caption(left, lb).grid(row=2+i*2, column=0, sticky="w", padx=16, pady=(6, 0))
            e = entry(left, default, 160)
            e.grid(row=3+i*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        row = 2 + len(mc_fields)*2
        caption(left, "Intervalo de Confiança").grid(row=row, column=0, sticky="w", padx=16, pady=(8, 0))
        self.mc_ci_var = ctk.StringVar(value="95%")
        ctk.CTkOptionMenu(left, variable=self.mc_ci_var,
                          values=["90%", "95%", "99%"],
                          fg_color=P["card2"], button_color=P["accent2"],
                          width=160).grid(row=row+1, column=0, sticky="w", padx=16, pady=(0, 4))

        btn_sm(left, "↑ Usar Vol EWMA do ativo", self._mc_usar_ewma, P["card2"]).grid(
            row=row+2, column=0, sticky="w", padx=16, pady=(8, 0))
        btn(left, "▶  Rodar Monte Carlo", self._run_mc, P["accent2"]).grid(
            row=row+3, column=0, padx=16, pady=12, sticky="ew")

        # Resultados
        res_box = section(left)
        res_box.grid(row=row+4, column=0, sticky="ew", padx=16, pady=(0, 16))
        res_box.columnconfigure((0, 1), weight=1)

        caption(res_box, "ESTATÍSTICAS DO PREÇO FINAL").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self._mc_labels = {}
        mc_stats = [("Média", "mean"), ("P5", "p5"), ("P25", "p25"),
                    ("Mediana", "median"), ("P75", "p75"), ("P95", "p95"),
                    ("P(alta)", "prob_up"), ("Sharpe", "sharpe")]
        for i, (name, key) in enumerate(mc_stats):
            r, c = divmod(i, 2)
            f = ctk.CTkFrame(res_box, fg_color=P["card2"], corner_radius=6)
            f.grid(row=r+1, column=c, sticky="nsew", padx=4, pady=3)
            caption(f, name).pack(padx=8, pady=(4, 0), anchor="w")
            vl = lbl(f, "—", size=12, weight="bold", color=P["accent"])
            vl.pack(padx=8, pady=(0, 4), anchor="w")
            self._mc_labels[key] = vl

        self._mc_chart_frame = card(parent)
        self._mc_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

    def _mc_usar_ewma(self):
        if self.app.vol_ewma > 0:
            self.mc_sigma.delete(0, "end")
            self.mc_sigma.insert(0, f"{self.app.vol_ewma*100:.2f}")
        if self.app.spot > 0:
            self.mc_s0.delete(0, "end")
            self.mc_s0.insert(0, f"{self.app.spot:.2f}")

    def _run_mc(self):
        try:
            S0   = float(self.mc_s0.get())
            mu   = float(self.mc_mu.get()) / 100
            sig  = float(self.mc_sigma.get()) / 100
            days = int(self.mc_days.get())
            sims = int(self.mc_sims.get())
            seed = int(self.mc_seed.get())
            ci   = int(self.mc_ci_var.get().replace("%", ""))

            paths  = self.eng.monte_carlo(S0, mu, sig, days, sims, seed)
            finals = paths[:, -1]
            lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2

            self._mc_labels["mean"].configure(text=f"R${np.mean(finals):.2f}")
            self._mc_labels["p5"].configure(text=f"R${np.percentile(finals, 5):.2f}")
            self._mc_labels["p25"].configure(text=f"R${np.percentile(finals, 25):.2f}")
            self._mc_labels["median"].configure(text=f"R${np.median(finals):.2f}")
            self._mc_labels["p75"].configure(text=f"R${np.percentile(finals, 75):.2f}")
            self._mc_labels["p95"].configure(text=f"R${np.percentile(finals, 95):.2f}")
            self._mc_labels["prob_up"].configure(text=f"{(finals > S0).mean()*100:.1f}%")
            ret = (finals / S0 - 1)
            sharpe = ret.mean() / (ret.std() + 1e-9) * np.sqrt(252 / max(days, 1))
            self._mc_labels["sharpe"].configure(text=f"{sharpe:.3f}")

            self._draw_mc_chart(paths, finals, S0, lo, hi, ci, days)

            # ── NOVO: Gerar Lagrange automático ─────────────────────
            try:
                lagrange_data = self.eng.lagrange_from_mc_full(
                    S0=S0, mu=mu, sigma=sig, du_total=days,
                    n_sims=sims, seed=seed
                )

                if lagrange_data:
                    s = self.app
                    s.lagrange_auto_nodes_k = lagrange_data["nodes_k"]
                    s.lagrange_auto_nodes_v = lagrange_data["nodes_v"]
                    s.lagrange_auto_all_k = lagrange_data["all_k"]
                    s.lagrange_auto_all_v = lagrange_data["all_v"]
                    s.lagrange_skew_otm_auto = lagrange_data["skew_otm"]
                    s.lagrange_skew_itm_auto = lagrange_data["skew_itm"]
                    s.lagrange_auto_ready = True
                    s.lagrange_fonte = "Monte Carlo (automático)"

                    # Atualizar campos na aba Curva de Vol se existirem
                    try:
                        spot_inicio = s.spot_inicio if s.spot_inicio > 0 else S0
                        self.vol_spot.delete(0, "end")
                        self.vol_spot.insert(0, f"{spot_inicio:.2f}")
                        self.vol_atm.delete(0, "end")
                        self.vol_atm.insert(0, f"{sig*100:.2f}")
                        self.vol_skew_otm.delete(0, "end")
                        self.vol_skew_otm.insert(0, f"{lagrange_data['skew_otm']*100:.2f}")
                        self.vol_skew_itm.delete(0, "end")
                        self.vol_skew_itm.insert(0, f"{lagrange_data['skew_itm']*100:.2f}")

                        # Limpar tabela de pontos extras
                        for item in self.vol_tree.get_children():
                            self.vol_tree.delete(item)
                        self._vol_extra = []

                        # Atualizar status
                        try:
                            self._lagrange_status.configure(
                                text="✅ Curva gerada automaticamente (MC) — pronta",
                                text_color=P["green"]
                            )
                        except Exception:
                            pass
                    except Exception:
                        pass  # aba ainda não construída

                    # Redesenhar curva de vol se aba estiver ativa
                    try:
                        self._draw_vol_curve()
                    except Exception:
                        pass

                    # Log de validação
                    coh = lagrange_data["coherence"]
                    print("=" * 60)
                    print("CURVA DE LAGRANGE — VALIDAÇÃO AUTOMÁTICA")
                    print("=" * 60)
                    print(f"Spot inicial (S0):  R$ {S0:.2f}")
                    print(f"Vol EWMA anual:     {sig*100:.1f}%")
                    print(f"Desvio-padrão no período: {sig * np.sqrt(days/252)*100:.1f}% ({days} DU)")
                    print(f"P10: R$ {lagrange_data['percentiles']['P10']:.2f} "
                          f"→ {coh['p10_std_distance']}σ (esperado ~{coh['expected_distance']}σ) "
                          f"{'✅' if coh['p10_coherent'] else '❌'}")
                    print(f"P90: R$ {lagrange_data['percentiles']['P90']:.2f} "
                          f"→ {coh['p90_std_distance']}σ (esperado ~{coh['expected_distance']}σ) "
                          f"{'✅' if coh['p90_coherent'] else '❌'}")
                    print(f"Skew OTM: {lagrange_data['skew_otm']*100:+.2f}%")
                    print(f"Skew ITM: {lagrange_data['skew_itm']*100:+.2f}%")
                    print(f"Coerência geral: {'✅ OK' if coh['overall_coherent'] else '⚠️ Verificar'}")
                    print("=" * 60)

            except Exception as e:
                print(f"⚠️ Erro ao gerar Lagrange automático: {e}")

        except Exception as ex:
            messagebox.showerror("Erro MC", str(ex))

    def _draw_mc_chart(self, paths, finals, S0, lo, hi, ci, days):
        fig = Figure(figsize=(9, 5.5), dpi=94)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.3)

        t = np.arange(paths.shape[1])
        p_lo  = np.percentile(paths, lo, axis=0)
        p_hi  = np.percentile(paths, hi, axis=0)
        p_med = np.median(paths, axis=0)

        ax1 = fig.add_subplot(gs_fig[0, :])
        ax1.set_facecolor(P["panel"])
        n_show = min(150, paths.shape[0])
        for i in range(n_show):
            ax1.plot(t, paths[i], color=P["accent"], alpha=0.025, linewidth=0.5)
        ax1.fill_between(t, p_lo, p_hi, color=P["accent2"], alpha=0.28, label=f"IC {ci}%")
        ax1.plot(t, p_med, color=P["yellow"], linewidth=2, label="Mediana")
        ax1.axhline(S0, color=P["muted"], linewidth=1, linestyle="--", label=f"S₀={S0:.2f}")
        ax1.set_title(f"CAMINHOS MONTE CARLO — {paths.shape[0]:,} simulações", fontsize=11)
        ax1.set_xlabel("Dias Úteis"); ax1.set_ylabel("Preço (R$)")
        ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

        ax2 = fig.add_subplot(gs_fig[1, 0])
        ax2.set_facecolor(P["panel"])
        n_bins = min(80, len(finals) // 40)
        ax2.hist(finals, bins=n_bins, color=P["accent2"], alpha=0.75, edgecolor=P["panel"])
        for pct, col, ls in [(lo, P["red"], "--"), (50, P["yellow"], "-"), (hi, P["green"], "--")]:
            v = np.percentile(finals, pct)
            ax2.axvline(v, color=col, linewidth=1.8, linestyle=ls, label=f"P{int(pct)}={v:.2f}")
        ax2.axvline(S0, color=P["muted"], linewidth=1, linestyle=":")
        ax2.set_title("DISTRIBUIÇÃO DO PREÇO FINAL (MC)", fontsize=10)
        ax2.set_xlabel("Preço Final (R$)"); ax2.set_ylabel("Frequência"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs_fig[1, 1])
        ax3.set_facecolor(P["panel"])
        rets_mc = (finals - S0) / S0 * 100
        ax3.hist(rets_mc, bins=60, color=P["success"], alpha=0.7, edgecolor=P["panel"])
        ax3.axvline(0, color=P["muted"], linewidth=1)
        ax3.axvline(np.mean(rets_mc), color=P["yellow"], linewidth=1.5,
                    label=f"μ={np.mean(rets_mc):.1f}%")
        ax3.set_title("DISTRIBUIÇÃO DO RETORNO FINAL (%)", fontsize=10)
        ax3.set_xlabel("Retorno Total (%)"); ax3.set_ylabel("Frequência"); ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._mc_chart_frame)


    # ══════════════════════════════════════════════════════════════════════
    # ABA 6 — ANÁLISE BS
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_bs(self, parent):
        parent.columnconfigure(0, weight=1, minsize=300)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure((0, 1), weight=1)

        h2(left, "🔬  Black-Scholes + Gregas").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 12))

        bs_fields = [
            ("Spot S₀",          "an_s",   "50.00"),
            ("Strike K",         "an_k",   "52.00"),
            ("Vol σ (%)",         "an_sig", "28.0"),
            ("Taxa r (% a.a.) — mesma taxa global",  "an_r",   f"{TAXA_LIVRE_RISCO_GLOBAL*100:.1f}"),
            ("Prazo (DU)",        "an_du",  "63"),
        ]
        for i, (lb, attr, default) in enumerate(bs_fields):
            r = 2 + i*2
            c = 0 if i < 3 else 1 - (i - 3)
            caption(left, lb).grid(row=r, column=0, sticky="w", padx=16, pady=(6, 0))
            e = entry(left, default, 140)
            e.grid(row=r+1, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        row = 14
        caption(left, "Tipo").grid(row=row, column=0, sticky="w", padx=16, pady=(8, 0))
        self.an_tipo_var = ctk.StringVar(value="Call")
        ctk.CTkOptionMenu(left, variable=self.an_tipo_var, values=["Call", "Put"],
                          fg_color=P["card2"], button_color=P["accent2"],
                          command=lambda _: self._calc_bs(),
                          width=140).grid(row=row+1, column=0, sticky="w", padx=16, pady=(0, 4))

        btn_sm(left, "↑ Spot/Vol do ativo", self._bs_usar_ativo, P["card2"]).grid(
            row=row+2, column=0, sticky="w", padx=16, pady=4)

        btn(left, "▶  Calcular BS + Gregas", self._calc_bs).grid(
            row=row+3, column=0, columnspan=2, padx=16, pady=10, sticky="ew")

        # Resultados BS
        res_box = section(left)
        res_box.grid(row=row+4, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))
        res_box.columnconfigure((0, 1), weight=1)

        caption(res_box, "PRÊMIO BS + GREGAS").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self._an_labels = {}
        bs_res = [("Prêmio BS", "bs_price", P["accent"]),
                  ("Delta",    "bs_delta", P["accent2"]),
                  ("Gamma",    "bs_gamma", P["yellow"]),
                  ("Theta",    "bs_theta", P["red"]),
                  ("Vega",     "bs_vega",  P["green"]),
                  ("Rho",      "bs_rho",   P["muted"])]
        for i, (name, key, color) in enumerate(bs_res):
            r, c = divmod(i, 2)
            f = ctk.CTkFrame(res_box, fg_color=P["card2"], corner_radius=6)
            f.grid(row=r+1, column=c, sticky="nsew", padx=4, pady=3)
            caption(f, name).pack(padx=8, pady=(4, 0), anchor="w")
            vl = lbl(f, "—", size=13, weight="bold", color=color)
            vl.pack(padx=8, pady=(0, 4), anchor="w")
            self._an_labels[key] = vl

        # Vol implícita
        divider(left).grid(row=row+5, column=0, columnspan=2, sticky="ew", padx=16, pady=8)
        caption(left, "VOL IMPLÍCITA (inversa BS)").grid(
            row=row+6, column=0, columnspan=2, sticky="w", padx=16)
        caption(left, "Prêmio Mercado (R$)").grid(
            row=row+7, column=0, sticky="w", padx=16, pady=(4, 0))
        self.an_mkt = entry(left, "3.20", 140)
        self.an_mkt.grid(row=row+8, column=0, sticky="w", padx=16)
        btn_sm(left, "Calcular Vol Impl.", self._calc_iv, P["accent2"]).grid(
            row=row+8, column=1, sticky="w", padx=8)
        self._iv_lbl = lbl(left, "Vol Impl: —", size=13, weight="bold", color=P["yellow"])
        self._iv_lbl.grid(row=row+9, column=0, columnspan=2, padx=16, pady=8)

        self._an_chart_frame = card(parent)
        self._an_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

    def _bs_usar_ativo(self):
        if self.app.spot > 0:
            self.an_s.delete(0, "end")
            self.an_s.insert(0, f"{self.app.spot:.2f}")
        if self.app.vol_ewma > 0:
            self.an_sig.delete(0, "end")
            self.an_sig.insert(0, f"{self.app.vol_ewma*100:.2f}")

    def _calc_bs(self):
        try:
            S   = float(self.an_s.get())
            K   = float(self.an_k.get())
            sig = float(self.an_sig.get()) / 100
            r   = float(self.an_r.get()) / 100
            du  = int(self.an_du.get())
            T   = du / 252
            tp  = self.an_tipo_var.get().lower()

            price = self.eng.bs_price(S, K, T, r, sig, tp)
            g     = self.eng.greeks(S, K, T, r, sig, tp)

            self._an_labels["bs_price"].configure(text=f"R$ {price:.4f}")
            self._an_labels["bs_delta"].configure(text=f"{g['delta']:.4f}")
            self._an_labels["bs_gamma"].configure(text=f"{g['gamma']:.6f}")
            self._an_labels["bs_theta"].configure(text=f"{g['theta']:.4f}/dia")
            self._an_labels["bs_vega"].configure(text=f"{g['vega']:.4f}")
            self._an_labels["bs_rho"].configure(text=f"{g['rho']:.4f}")

            self._draw_bs_chart(S, K, sig, r, du, tp)
        except Exception as ex:
            messagebox.showerror("Erro BS", str(ex))

    def _calc_iv(self):
        try:
            S   = float(self.an_s.get())
            K   = float(self.an_k.get())
            r   = float(self.an_r.get()) / 100
            du  = int(self.an_du.get())
            T   = du / 252
            mkt = float(self.an_mkt.get())
            tp  = self.an_tipo_var.get().lower()
            iv  = self.eng.implied_vol(mkt, S, K, T, r, tp)
            if np.isnan(iv):
                self._iv_lbl.configure(text="Vol Impl: não convergiu", text_color=P["red"])
            else:
                self._iv_lbl.configure(text=f"Vol Impl: {iv*100:.2f}% a.a.", text_color=P["yellow"])
        except Exception as ex:
            messagebox.showerror("Erro IV", str(ex))

    def _draw_bs_chart(self, S, K, sig, r, du, tp):
        fig = Figure(figsize=(10, 5.5), dpi=94)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)
        spots = np.linspace(S * 0.55, S * 1.45, 250)
        T = du / 252

        ax0 = fig.add_subplot(gs_fig[0, :])
        ax0.set_facecolor(P["panel"])
        prices = [self.eng.bs_price(s, K, T, r, sig, tp) for s in spots]
        ax0.plot(spots, prices, color=P["accent"], linewidth=2.5, label=f"Prêmio {tp.upper()}")
        ax0.axvline(S, color=P["green"], linewidth=1.2, linestyle=":", label=f"Spot={S:.2f}")
        ax0.axvline(K, color=P["yellow"], linewidth=1.2, linestyle="--", label=f"Strike={K:.2f}")
        ax0.fill_between(spots, prices, 0, alpha=0.1, color=P["accent"])
        ax0.set_title("SUPERFÍCIE DE PRÊMIO BLACK-SCHOLES", fontsize=11)
        ax0.set_xlabel("Spot (R$)"); ax0.set_ylabel("Prêmio (R$)")
        ax0.legend(fontsize=9); ax0.grid(True, alpha=0.3)

        greek_plots = [
            ("delta", "Delta (Δ)", P["accent2"], gs_fig[1, 0]),
            ("gamma", "Gamma (Γ)", P["yellow"],  gs_fig[1, 1]),
            ("theta", "Theta (Θ/dia)", P["red"], gs_fig[1, 2]),
        ]
        greek_ylabels = {
            "delta": "Delta (Δ)",
            "gamma": "Gamma (Γ / R$²)",
            "theta": "Theta (R$/dia)",
        }
        for gk, gn, gc, gspec in greek_plots:
            axi = fig.add_subplot(gspec)
            axi.set_facecolor(P["panel"])
            vals = [self.eng.greeks(s, K, T, r, sig, tp)[gk] for s in spots]
            axi.plot(spots, vals, color=gc, linewidth=2)
            axi.axvline(S, color=P["muted"], linewidth=0.8, linestyle=":")
            axi.set_title(f"{gn} — {tp.upper()}", fontsize=10)
            axi.set_xlabel("Spot (R$)"); axi.set_ylabel(greek_ylabels.get(gk, gn))
            axi.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._an_chart_frame)


    # ══════════════════════════════════════════════════════════════════════
    # ABA 8 — LSM (Longstaff-Schwartz + Monte Carlo + P&L Analytics)
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_lsm(self, parent):
        # Layout: painel esquerdo (parâmetros + P&L) | painel direito (abas de gráfico)
        parent.columnconfigure(0, weight=1, minsize=340)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        # ── Painel esquerdo scrollável ────────────────────────────────────
        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="x", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "🧮  LSM — Longstaff-Schwartz por Perna").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        caption(left, "MC forward + backward induction LSM. P&L analítico por perna e estrutura.").grid(
            row=1, column=0, sticky="w", padx=16)
        divider(left).grid(row=2, column=0, sticky="ew", padx=16, pady=(8, 10))

        # ── Datas
        caption(left, "━━  Parâmetros Centralizados  ━━").grid(
            row=3, column=0, sticky="w", padx=16, pady=(0, 4))
        for i_r, (cap_txt, attr, default) in enumerate([
            ("Data Início Operação (AAAA-MM-DD)", "lsm_data_ini", str(self.app.data_base)),
            ("Data Hoje / Análise (AAAA-MM-DD)",  "lsm_data_hoje",str(self.app.data_hoje)),
            ("Data Vencimento (AAAA-MM-DD)",       "lsm_data_fim", str(self.app.data_venc)),
        ]):
            caption(left, cap_txt).grid(row=4+i_r*2, column=0, sticky="w", padx=16, pady=(4, 0))
            e = entry(left, default, 170)
            e.grid(row=5+i_r*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        btn_sm(left, "↑ Sincronizar datas", self._lsm_preencher_datas, P["card2"]).grid(
            row=10, column=0, sticky="w", padx=16, pady=2)
        divider(left).grid(row=11, column=0, sticky="ew", padx=16, pady=8)

        # ── Parâmetros do ativo
        caption(left, "━━  Parâmetros do Ativo  ━━").grid(
            row=12, column=0, sticky="w", padx=16, pady=(0, 4))
        for i_r, (cap_txt, attr, default) in enumerate([
            ("Preço Inicial S₀",                                    "lsm_s0",  "50.00"),
            ("Vol σ EWMA (% a.a.)",                                 "lsm_vol", "25.00"),
            (f"Taxa r livre risco (% a.a.) — global {TAXA_LIVRE_RISCO_GLOBAL*100:.1f}%",
                                                                    "lsm_r",   f"{TAXA_LIVRE_RISCO_GLOBAL*100:.2f}"),
            ("DU Total Operação (auto)",                             "lsm_du_total", str(self.app.du)),
        ]):
            caption(left, cap_txt).grid(row=13+i_r*2, column=0, sticky="w", padx=16, pady=(4, 0))
            e = entry(left, default, 170)
            e.grid(row=14+i_r*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        divider(left).grid(row=22, column=0, sticky="ew", padx=16, pady=8)

        # ── Parâmetros MC
        caption(left, "━━  Simulação MC  ━━").grid(row=23, column=0, sticky="w", padx=16)
        for i_r, (lb, attr, default) in enumerate([
            ("Nº Simulações", "lsm_sims", "5000"),
            ("Seed",          "lsm_seed", "42"),
        ]):
            caption(left, lb).grid(row=24+i_r*2, column=0, sticky="w", padx=16, pady=(4, 0))
            e = entry(left, default, 170)
            e.grid(row=25+i_r*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        caption(left, "Grau base Lagrange (1=linear, 2=quad, 3=cúbico)").grid(
            row=28, column=0, sticky="w", padx=16, pady=(8, 0))
        self.lsm_grau_var = ctk.StringVar(value="3")
        ctk.CTkOptionMenu(left, variable=self.lsm_grau_var, values=["1", "2", "3"],
                          fg_color=P["card2"], button_color=P["accent2"],
                          width=100).grid(row=29, column=0, sticky="w", padx=16, pady=(0, 4))

        caption(left, "Nº caminhos visíveis no gráfico").grid(
            row=30, column=0, sticky="w", padx=16, pady=(8, 0))
        self.lsm_n_show = entry(left, "80", 100)
        self.lsm_n_show.grid(row=31, column=0, sticky="w", padx=16, pady=(0, 4))

        btn(left, "▶  Rodar LSM (todas as pernas)", self._run_lsm, P["accent2"]).grid(
            row=32, column=0, padx=16, pady=10, sticky="ew")

        # ── Mini-painel DU/Spot (atualizado ao rodar)
        res_hdr = section(left)
        res_hdr.grid(row=33, column=0, sticky="ew", padx=16, pady=(0, 4))
        res_hdr.columnconfigure(0, weight=1)
        caption(res_hdr, "DU / SPOT").grid(row=0, column=0, sticky="w", padx=12, pady=(8, 2))
        self._lsm_labels = {}
        for i_lbl, (key, txt, col) in enumerate([
                ("du_passado", "DU início→hoje", P["muted"]),
                ("du_futuro",  "DU hoje→venc",   P["muted"]),
                ("spot_ini",   "Spot ini → hoje", P["text"])]):
            f = ctk.CTkFrame(res_hdr, fg_color=P["card2"], corner_radius=6)
            f.grid(row=i_lbl+1, column=0, sticky="ew", padx=8, pady=2)
            f.columnconfigure(0, weight=1)
            caption(f, txt).grid(row=0, column=0, sticky="w", padx=8, pady=(4, 0))
            vl = lbl(f, "—", size=12, weight="bold", color=col)
            vl.grid(row=1, column=0, sticky="w", padx=8, pady=(0, 4))
            self._lsm_labels[key] = vl

        # ── P&L AGREGADO DA ESTRUTURA (topo do painel de resultados)
        pnl_agg_frame = section(left)
        pnl_agg_frame.grid(row=34, column=0, sticky="ew", padx=16, pady=(8, 4))
        pnl_agg_frame.columnconfigure(0, weight=1)
        pnl_agg_frame.columnconfigure(1, weight=1)

        h2(pnl_agg_frame, "📊  P&L AGREGADO DA ESTRUTURA").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(8, 4))
        divider(pnl_agg_frame).grid(row=1, column=0, columnspan=2, sticky="ew", padx=12)

        self._pnl_agg_labels = {}
        pnl_agg_items = [
            ("pnl_total_lsm",  "P&L Total LSM",          P["accent2"]),
            ("pnl_total_mc",   "P&L Total MC",            P["yellow"]),
            ("premio_total",   "Prêmio Líq. da Estrutura",P["muted"]),
            ("breakeven_inf",  "Breakeven Inferior",      P["red"]),
            ("breakeven_sup",  "Breakeven Superior",      P["red"]),
            ("max_ganho",      "Ganho Máx. Estrutura",    P["green"]),
            ("max_perda",      "Perda Máx. Estrutura",    P["red"]),
            ("prob_ganho_mc",  "Prob. Lucro (MC)",         P["success"]),
            ("var_95",         "VaR 95% (1 dia)",          P["accent3"]),
            ("sharpe_mc",      "Sharpe Estimado",          P["accent"]),
        ]
        for i_p, (key, txt, col) in enumerate(pnl_agg_items):
            r_f, c_f = divmod(i_p, 2)
            f = ctk.CTkFrame(pnl_agg_frame, fg_color=P["card2"], corner_radius=6)
            f.grid(row=r_f+2, column=c_f, sticky="nsew", padx=4, pady=2)
            caption(f, txt).pack(padx=8, pady=(5, 0), anchor="w")
            vl = lbl(f, "—", size=13, weight="bold", color=col)
            vl.pack(padx=8, pady=(0, 5), anchor="w")
            self._pnl_agg_labels[key] = vl

        # ── TABELA STRESS TEST (cenários -30%..+30%)
        stress_frame = section(left)
        stress_frame.grid(row=35, column=0, sticky="ew", padx=16, pady=(4, 4))
        stress_frame.columnconfigure(0, weight=1)
        h2(stress_frame, "🎯  Stress Test — P&L por Cenário").grid(
            row=0, column=0, sticky="w", padx=12, pady=(8, 4))

        tree_frame = ctk.CTkFrame(stress_frame, fg_color="transparent")
        tree_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
        tree_frame.columnconfigure(0, weight=1)

        cols_st = ("cenario", "spot_proj", "pnl_estrutura", "pnl_pct_caixa", "status")
        self._stress_tree = ttk.Treeview(tree_frame, columns=cols_st,
                                          show="headings", height=9,
                                          style="Pro.Treeview")
        hdrs_st = [("cenario","Cenário",80), ("spot_proj","Spot Proj.",75),
                   ("pnl_estrutura","P&L Estr. (R$)",100),
                   ("pnl_pct_caixa","% Caixa Deriv.",85),("status","Status",70)]
        for cid, htxt, hw in hdrs_st:
            self._stress_tree.heading(cid, text=htxt)
            self._stress_tree.column(cid, width=hw, anchor="center")
        self._stress_tree.pack(fill="x", expand=True)

        # ── P&L POR PERNA (cards detalhados)
        self._lsm_legs_result_frame = section(left)
        self._lsm_legs_result_frame.grid(row=36, column=0, sticky="ew", padx=16, pady=(4, 16))
        self._lsm_legs_result_frame.columnconfigure(0, weight=1)
        h2(self._lsm_legs_result_frame, "🔍  Resultado Detalhado por Perna").grid(
            row=0, column=0, sticky="w", padx=12, pady=(8, 4))
        self._lsm_legs_result_inner = ctk.CTkFrame(
            self._lsm_legs_result_frame, fg_color="transparent")

        self._lsm_legs_result_inner.grid(row=1, column=0, sticky="ew", padx=4, pady=(0, 8))

        # ── Painel direito: notebook de gráficos
        right_outer = card(parent)
        right_outer.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)
        right_outer.columnconfigure(0, weight=1)
        right_outer.rowconfigure(1, weight=1)

        # Abas de gráfico dentro do painel direito
        tab_bar = ctk.CTkFrame(right_outer, fg_color=P["panel"], corner_radius=0, height=40)
        tab_bar.grid(row=0, column=0, sticky="ew")
        tab_bar.pack_propagate(False)
        self._lsm_chart_frame = ctk.CTkFrame(right_outer, fg_color="transparent")
        self._lsm_chart_frame.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)

        self._lsm_active_tab = ctk.StringVar(value="mc")
        self._lsm_last_data  = {}   # salva dados para replotagem ao mudar aba

        def _make_tab_btn(txt, key):
            def _switch():
                self._lsm_active_tab.set(key)
                _refresh_tab()
            b = ctk.CTkButton(tab_bar, text=txt, command=_switch,
                              width=130, height=32, corner_radius=0,
                              fg_color=P["accent2"], hover_color=P["accent"],
                              text_color=P["text"], font=ctk.CTkFont(size=11, weight="bold"))
            b.pack(side="left", padx=2, pady=4)
            return b

        def _refresh_tab():
            if not self._lsm_last_data:
                return
            d = self._lsm_last_data
            tab = self._lsm_active_tab.get()
            if tab == "mc":
                self._draw_lsm_mc(d["paths"], d["finals"], d["S_hoje"],
                                   d["leg_results"], d["du_futuro"], d["du_passado"])
            elif tab == "pnl":
                self._draw_lsm_pnl(d["finals"], d["S_hoje"], d["leg_results"])
            elif tab == "dist":
                self._draw_lsm_dist(d["finals"], d["leg_results"], d["S_hoje"])
            elif tab == "gregas":
                self._draw_lsm_gregas(d["S_hoje"], d["leg_results"], d["r"], d["du_futuro"])

        _make_tab_btn("📈 MC Paths", "mc")
        _make_tab_btn("💰 P&L Curvas", "pnl")
        _make_tab_btn("📊 Distribuição", "dist")
        _make_tab_btn("🔢 Gregas", "gregas")
        self._lsm_refresh_tab = _refresh_tab

    # ── Sincronizar datas ─────────────────────────────────────────────────
    def _lsm_preencher_datas(self):
        self.lsm_data_ini.delete(0, "end");  self.lsm_data_ini.insert(0, str(self.app.data_base))
        self.lsm_data_hoje.delete(0, "end"); self.lsm_data_hoje.insert(0, str(self.app.data_hoje))
        self.lsm_data_fim.delete(0, "end");  self.lsm_data_fim.insert(0, str(self.app.data_venc))
        try:
            d1 = datetime.strptime(self.lsm_data_ini.get(), "%Y-%m-%d").date()
            d2 = datetime.strptime(self.lsm_data_fim.get(), "%Y-%m-%d").date()
            du = FinancialEngine.du_between(d1, d2, self.app.feriados_b3)
            self.lsm_du_total.delete(0, "end"); self.lsm_du_total.insert(0, str(du))
        except Exception:
            pass

    # ── Motor principal LSM ───────────────────────────────────────────────
    def _run_lsm(self):
        try:
            d_ini  = datetime.strptime(self.lsm_data_ini.get(),  "%Y-%m-%d").date()
            d_hoje = datetime.strptime(self.lsm_data_hoje.get(), "%Y-%m-%d").date()
            d_fim  = datetime.strptime(self.lsm_data_fim.get(),  "%Y-%m-%d").date()

            feriados   = self.app.feriados_b3
            du_passado = FinancialEngine.du_between(d_ini, d_hoje, feriados)
            du_futuro  = FinancialEngine.du_between(d_hoje, d_fim, feriados)
            du_total   = FinancialEngine.du_between(d_ini, d_fim, feriados)

            self.lsm_du_total.delete(0, "end"); self.lsm_du_total.insert(0, str(du_total))

            S0   = float(self.lsm_s0.get())
            vol  = float(self.lsm_vol.get()) / 100
            r    = float(self.lsm_r.get()) / 100
            sims = int(self.lsm_sims.get())
            seed = int(self.lsm_seed.get())
            grau = int(self.lsm_grau_var.get())

            if du_total <= 0:
                messagebox.showerror("Erro LSM", "Datas inválidas: du_total = 0"); return
            if not self.app.legs:
                messagebox.showwarning("LSM", "Nenhuma perna cadastrada na aba Estrutura POF."); return

            # Preço hoje
            if self.app.spot > 0:
                S_hoje = float(self.app.spot)
            elif len(self.app.prices) >= 1:
                S_hoje = float(self.app.prices[-1])
            elif du_passado > 0:
                S_hoje = float(FinancialEngine.monte_carlo(S0, r, vol, du_passado, 1, seed)[0, -1])
            else:
                S_hoje = S0

            if du_futuro <= 0:
                messagebox.showerror("Erro LSM", "Vencimento já passou (du_futuro = 0)"); return

            # ── Simulação MC (compartilhada por todas as pernas)
            paths  = FinancialEngine.monte_carlo(S_hoje, r, vol, du_futuro, sims, seed)
            finals = paths[:, -1]
            dt     = 1 / 252
            disc   = np.exp(-r * dt)

            # ── LSM por perna
            leg_results = []
            for i_leg, leg in enumerate(self.app.legs):
                K    = leg["strike"]
                tipo = leg["tipo"].lower()
                acao = leg["acao"]
                qty  = leg["qty"]
                p    = leg["premio"]

                def intrinsic(S, _K=K, _tipo=tipo):
                    return np.maximum(S - _K, 0.0) if _tipo == "call" else np.maximum(_K - S, 0.0)

                # ── Backward induction vectorizado
                cf = intrinsic(paths[:, -1]).copy()
                for t in range(du_futuro - 1, 0, -1):
                    S_t = paths[:, t]
                    itm = intrinsic(S_t) > 0
                    if itm.sum() < grau + 1:
                        cf *= disc; continue
                    S_itm  = S_t[itm]
                    cf_itm = cf[itm] * disc
                    X = np.column_stack([S_itm**k for k in range(grau + 1)])
                    try:
                        coef, _, _, _ = np.linalg.lstsq(X, cf_itm, rcond=None)
                        cont_val = X @ coef
                    except Exception:
                        cf *= disc; continue
                    exerc  = intrinsic(S_itm) >= cont_val
                    new_cf = cf.copy() * disc
                    new_cf[itm] = np.where(exerc, intrinsic(S_itm), cf[itm] * disc)
                    cf = new_cf

                T_fut      = du_futuro / 252
                lsm_price  = float(np.mean(cf) * disc)
                mc_price   = float(np.mean(intrinsic(finals)) * np.exp(-r * T_fut))
                prob_ex    = float(np.mean(intrinsic(finals) > 0) * 100)
                sign       = 1 if acao == "Compra" else -1

                # P&L por caminho (distribuição completa)
                pnl_distrib  = sign * qty * (intrinsic(finals) * np.exp(-r * T_fut) - p)
                pnl_lsm      = sign * qty * (lsm_price - p)
                pnl_mc       = sign * qty * (mc_price  - p)

                # Gregas BS para data de hoje
                T_hoje = du_futuro / 252
                g = FinancialEngine.greeks(S_hoje, K, T_hoje, r, vol, leg["tipo"].lower())

                leg_results.append({
                    "i": i_leg + 1, "tipo": leg["tipo"], "acao": acao,
                    "strike": K, "qty": qty, "premio": p,
                    "lsm_price": lsm_price, "mc_price": mc_price,
                    "prob_ex": prob_ex, "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc,
                    "pnl_distrib": pnl_distrib,
                    "delta": g["delta"] * sign * qty,
                    "gamma": g["gamma"] * sign * qty,
                    "theta": g["theta"] * sign * qty,
                    "vega":  g["vega"]  * sign * qty,
                    "intrinsic_fn": intrinsic,
                })

            # ── P&L agregado da estrutura (soma todas as pernas)
            self._update_pnl_aggregates(leg_results, finals, S_hoje, r, du_futuro, vol)

            # ── Stress test
            self._update_stress_table(leg_results, S_hoje, r, du_futuro / 252)

            # ── Labels DU/Spot
            self._lsm_labels["du_passado"].configure(text=f"{du_passado} d.u.")
            self._lsm_labels["du_futuro"].configure(text=f"{du_futuro} d.u.")
            self._lsm_labels["spot_ini"].configure(text=f"R$ {S0:.2f} → R$ {S_hoje:.2f}")

            # ── Resultado por perna (cards detalhados)
            self._update_leg_cards(leg_results)

            # ── Salva dados e plota aba ativa
            self._lsm_last_data = dict(paths=paths, finals=finals, S_hoje=S_hoje,
                                        leg_results=leg_results, du_futuro=du_futuro,
                                        du_passado=du_passado, S0=S0, r=r, vol=vol)
            self._lsm_refresh_tab()

            # ── NOVO: Refinar Lagrange com pontos LSM ────────────────
            try:
                if self.app.legs and self.app.lagrange_auto_ready:
                    lsm_strikes = []
                    lsm_vols = []
                    S0_lsm = self.app.spot_inicio if self.app.spot_inicio > 0 else float(self.lsm_s0.get())
                    r_lsm = self.app.taxa_prefixada
                    du_lsm = FinancialEngine.du_between(d_ini, d_fim, feriados)
                    T_lsm = du_lsm / 252 if du_lsm > 0 else 0

                    for leg in self.app.legs:
                        K = leg["strike"]
                        sigma_leg = leg.get("sigma", self.app.vol_ewma)
                        lsm_strikes.append(K)

                        # Extrair vol implícita do preço LSM da perna
                        lsm_price = None
                        for res in leg_results:
                            if abs(res["strike"] - K) < 0.001:
                                lsm_price = res["lsm_price"]
                                break

                        if lsm_price is not None and T_lsm > 0:
                            iv = self.eng.implied_vol(lsm_price, S0_lsm, K, T_lsm, r_lsm, leg["tipo"].lower())
                            if not np.isnan(iv) and iv > 0:
                                lsm_vols.append(iv)
                            else:
                                lsm_vols.append(sigma_leg)
                        else:
                            lsm_vols.append(sigma_leg)

                    if lsm_strikes:
                        self.app.lagrange_lsm_strikes = np.array(lsm_strikes)
                        self.app.lagrange_lsm_vols = np.array(lsm_vols)
                        self.app.lagrange_fonte = "Monte Carlo + LSM (automático)"
                        print(f"✅ LSM: {len(lsm_strikes)} pontos adicionados à curva de Lagrange")
            except Exception as e:
                print(f"⚠️ Erro ao adicionar pontos LSM ao Lagrange: {e}")

        except Exception as ex:
            import traceback; traceback.print_exc()
            messagebox.showerror("Erro LSM", str(ex))

    # ── P&L Agregado ──────────────────────────────────────────────────────
    def _update_pnl_aggregates(self, leg_results, finals, S_hoje, r, du_futuro, vol):
        T = du_futuro / 252
        # Soma P&L de todas as pernas por caminho MC
        pnl_total_paths = np.zeros(len(finals))
        for res in leg_results:
            pnl_total_paths += res["pnl_distrib"]

        pnl_total_lsm = sum(r_["pnl_lsm"] for r_ in leg_results)
        pnl_total_mc  = sum(r_["pnl_mc"]  for r_ in leg_results)
        premio_liq    = sum((1 if r_["acao"]=="Compra" else -1) * r_["qty"] * r_["premio"]
                            for r_ in leg_results)
        prob_ganho    = float(np.mean(pnl_total_paths > 0) * 100)
        max_ganho_mc  = float(np.percentile(pnl_total_paths, 99))
        max_perda_mc  = float(np.percentile(pnl_total_paths, 1))
        var_95        = float(np.percentile(pnl_total_paths, 5))   # VaR 95% histórico

        # Sharpe simplificado: E[P&L] / std[P&L]
        std_pnl  = float(np.std(pnl_total_paths))
        sharpe   = (float(np.mean(pnl_total_paths)) / std_pnl) if std_pnl > 1e-8 else 0.0

        # Breakeven via payoff estrutura sobre range de spot
        S_range  = np.linspace(S_hoje * 0.50, S_hoje * 1.60, 2000)
        pnl_range = self.app.payoff(S_range)   # usa payoff completo da estrutura
        zeros = np.where(np.diff(np.sign(pnl_range)))[0]
        if len(zeros) >= 1:
            be_inf = float(S_range[zeros[0]])
            be_sup = float(S_range[zeros[-1]]) if len(zeros) > 1 else float("nan")
        else:
            be_inf = be_sup = float("nan")

        def _upd(key, txt):
            if key in self._pnl_agg_labels:
                self._pnl_agg_labels[key].configure(text=txt)

        _upd("pnl_total_lsm",  f"R$ {pnl_total_lsm:+,.2f}")
        _upd("pnl_total_mc",   f"R$ {pnl_total_mc:+,.2f}")
        _upd("premio_total",   f"R$ {premio_liq:+,.2f}")
        _upd("breakeven_inf",  f"R$ {be_inf:,.2f}" if not np.isnan(be_inf) else "—")
        _upd("breakeven_sup",  f"R$ {be_sup:,.2f}" if not np.isnan(be_sup) else "—")
        _upd("max_ganho",      f"R$ {max_ganho_mc:+,.2f}  (p99)")
        _upd("max_perda",      f"R$ {max_perda_mc:+,.2f}  (p1)")
        _upd("prob_ganho_mc",  f"{prob_ganho:.1f}%")
        _upd("var_95",         f"R$ {var_95:+,.2f}  (p5)")
        _upd("sharpe_mc",      f"{sharpe:.3f}")

    # ── Stress test ───────────────────────────────────────────────────────
    def _update_stress_table(self, leg_results, S_hoje, r, T):
        cenarios = [
            ("–30%", -0.30), ("–20%", -0.20), ("–15%", -0.15),
            ("–10%", -0.10), ("–5%",  -0.05), ("  ATM",  0.00),
            ("+5%",  +0.05), ("+10%", +0.10), ("+15%", +0.15),
            ("+20%", +0.20), ("+30%", +0.30),
        ]
        # limpa
        for row in self._stress_tree.get_children():
            self._stress_tree.delete(row)

        for cen_lbl, pct in cenarios:
            S_proj = S_hoje * (1 + pct)
            pnl_tot = 0.0
            for res in leg_results:
                intrinsic_val = float(res["intrinsic_fn"](np.array([S_proj]))[0])
                pv_payoff = intrinsic_val * np.exp(-r * T)
                sign = 1 if res["acao"] == "Compra" else -1
                pnl_tot += sign * res["qty"] * (pv_payoff - res["premio"])

            caixa_deriv = self.app.caixa_derivativo if self.app.caixa_derivativo > 0 else 1.0
            pnl_pct = pnl_tot / caixa_deriv * 100
            status = "✅ Lucro" if pnl_tot > 0 else ("⚠️ Zero" if abs(pnl_tot) < 0.01 else "❌ Perda")
            tag = "ganho" if pnl_tot > 0 else ("neutro" if abs(pnl_tot) < 0.01 else "perda")
            self._stress_tree.insert("", "end",
                values=(cen_lbl, f"R${S_proj:,.2f}", f"R${pnl_tot:+,.2f}",
                        f"{pnl_pct:+.1f}%", status),
                tags=(tag,))

        self._stress_tree.tag_configure("ganho",  foreground=P["green"])
        self._stress_tree.tag_configure("perda",  foreground=P["red"])
        self._stress_tree.tag_configure("neutro", foreground=P["yellow"])

    # ── Cards detalhados por perna ────────────────────────────────────────
    def _update_leg_cards(self, leg_results):
        for w in self._lsm_legs_result_inner.winfo_children():
            w.destroy()

        for res in leg_results:
            pnl_color = P["green"] if res["pnl_lsm"] >= 0 else P["red"]
            f = ctk.CTkFrame(self._lsm_legs_result_inner, fg_color=P["card2"], corner_radius=8,
                             border_width=1, border_color=P["border"])
            f.pack(fill="x", padx=2, pady=4)
            f.columnconfigure(0, weight=1); f.columnconfigure(1, weight=1)

            # Cabeçalho da perna
            hdr_f = ctk.CTkFrame(f, fg_color=P["panel"], corner_radius=6)
            hdr_f.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(6, 4))
            moneyness = "ATM"
            s = self.app.spot or 1
            if res["strike"] > s * 1.02:   moneyness = "OTM"
            elif res["strike"] < s * 0.98: moneyness = "ITM"
            lbl(hdr_f, f"Perna {res['i']} — {res['acao']} {res['tipo']}  "
                        f"K={res['strike']:.2f}  [{moneyness}]",
                size=12, weight="bold", color=P["accent"]).pack(side="left", padx=10, pady=5)
            lbl(hdr_f, f"Qty={res['qty']:.0f}  |  Prêm=R${res['premio']:.4f}",
                size=11, color=P["muted"]).pack(side="right", padx=10)

            # Métricas em grid 2x3
            metrics = [
                ("LSM Preço",    f"R$ {res['lsm_price']:.4f}",  P["accent2"]),
                ("MC Preço",     f"R$ {res['mc_price']:.4f}",   P["yellow"]),
                ("P(exercício)", f"{res['prob_ex']:.1f}%",       P["accent"]),
                ("P&L LSM",      f"R$ {res['pnl_lsm']:+,.2f}",  pnl_color),
                ("P&L MC",       f"R$ {res['pnl_mc']:+,.2f}",   pnl_color),
                ("Delta (Δ)",    f"{res['delta']:+.4f}",         P["text"]),
                ("Gamma (Γ)",    f"{res['gamma']:+.6f}",         P["text"]),
                ("Theta (Θ)/d",  f"R$ {res['theta']:+.4f}",     P["red"]),
                ("Vega (V)/1%",  f"R$ {res['vega']:+.4f}",      P["success"]),
            ]
            for i_m, (m_lbl, m_val, m_col) in enumerate(metrics):
                r_m, c_m = divmod(i_m, 2)
                mf = ctk.CTkFrame(f, fg_color=P["bg"], corner_radius=4)
                mf.grid(row=r_m+1, column=c_m, sticky="nsew", padx=4, pady=2)
                caption(mf, m_lbl).pack(padx=6, pady=(4, 0), anchor="w")
                lbl(mf, m_val, size=12, weight="bold", color=m_col).pack(padx=6, pady=(0, 4), anchor="w")

            # Linha de P&L projetado (distribuição MC simples)
            p5  = float(np.percentile(res["pnl_distrib"], 5))
            p50 = float(np.percentile(res["pnl_distrib"], 50))
            p95 = float(np.percentile(res["pnl_distrib"], 95))
            dist_f = ctk.CTkFrame(f, fg_color=P["bg"], corner_radius=4)
            dist_f.grid(row=6, column=0, columnspan=2, sticky="ew", padx=4, pady=(2, 6))
            lbl(dist_f,
                f"P&L MC  p5={p5:+,.2f}  |  mediana={p50:+,.2f}  |  p95={p95:+,.2f}",
                size=11, color=P["muted"]).pack(padx=8, pady=4)

    # ══════════════════════════════════════════════════════════════════════
    # GRÁFICOS LSM — 4 painéis independentes
    # ══════════════════════════════════════════════════════════════════════

    def _draw_lsm_mc(self, paths, finals, S_hoje, leg_results, du_futuro, du_passado):
        """Aba MC Paths: caminhos futuros + IC 90% + strikes."""
        try:
            n_show = int(self.lsm_n_show.get())
        except Exception:
            n_show = 80

        fig = Figure(figsize=(11, 6.5), dpi=90)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(2, 1, figure=fig, hspace=0.4, height_ratios=[3, 1])

        ax1 = fig.add_subplot(gs_fig[0])
        ax1.set_facecolor(P["panel"])
        t_fut = np.arange(paths.shape[1])
        n_show_r = min(n_show, paths.shape[0])
        for i in range(n_show_r):
            ax1.plot(t_fut, paths[i], color=P["accent"], alpha=0.02, linewidth=0.5)

        p_lo  = np.percentile(paths, 5,  axis=0)
        p_hi  = np.percentile(paths, 95, axis=0)
        p_med = np.median(paths, axis=0)
        ax1.fill_between(t_fut, p_lo, p_hi, color=P["accent2"], alpha=0.25, label="IC 90%")
        ax1.plot(t_fut, p_med, color=P["yellow"], linewidth=2, label="Mediana futura")

        colors_k = [P["red"], P["accent3"], P["green"], P["yellow"], P["accent"], P["accent2"]]
        for i_l, res in enumerate(leg_results):
            ax1.axhline(res["strike"], color=colors_k[i_l % len(colors_k)],
                        linewidth=1.4, linestyle="--",
                        label=f"K{res['i']}={res['strike']:.2f} ({res['tipo'][0]})")
        ax1.axhline(S_hoje, color=P["success"], linewidth=1.5, linestyle=":",
                    label=f"S_hoje={S_hoje:.2f}")

        if len(self.app.prices) >= 2:
            hist_len = min(du_passado or 20, len(self.app.prices))
            hist     = self.app.prices[-max(hist_len, 20):]
            t_hist   = np.arange(-len(hist) + 1, 1)
            ax1.plot(t_hist, hist, color=P["success"], linewidth=1.8, label="Histórico real")

        ax1.set_title(f"LSM — {self.app.ticker or 'Ativo'}  |  {len(leg_results)} perna(s)  "
                      f"|  {paths.shape[0]:,} simulações  |  IC 5–95%", fontsize=11)
        ax1.set_xlabel("Dias Úteis (negativo=passado, positivo=futuro)")
        ax1.set_ylabel("Preço (R$)"); ax1.legend(fontsize=7, ncol=4); ax1.grid(True, alpha=0.3)

        # Painel inferior: fan plot dos percentis ao longo do tempo
        ax2 = fig.add_subplot(gs_fig[1])
        ax2.set_facecolor(P["panel"])
        pcts = [10, 25, 50, 75, 90]
        cols_fan = [P["muted"], P["accent2"], P["yellow"], P["accent2"], P["muted"]]
        for pct, col in zip(pcts, cols_fan):
            vals = np.percentile(paths, pct, axis=0)
            ax2.plot(t_fut, vals, color=col, linewidth=1, alpha=0.7,
                     label=f"p{pct}" if pct in (10, 50, 90) else None)
        ax2.fill_between(t_fut, np.percentile(paths, 10, axis=0),
                          np.percentile(paths, 90, axis=0), color=P["accent2"], alpha=0.15)
        ax2.axhline(S_hoje, color=P["success"], linewidth=0.8, linestyle=":")
        ax2.set_title("Fan Plot percentis (p10/p25/p50/p75/p90)", fontsize=9)
        ax2.set_xlabel("Dias Úteis (futuro)"); ax2.set_ylabel("Preço (R$)")
        ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._lsm_chart_frame)

    def _draw_lsm_pnl(self, finals, S_hoje, leg_results):
        """Aba P&L Curvas: payoff estrutura + P&L líquido por perna + distribuição MC P&L."""
        n_legs = len(leg_results)
        n_rows = 2 + (n_legs + 1) // 2

        fig = Figure(figsize=(11, 3.5 * n_rows), dpi=90)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(n_rows, 2, figure=fig, hspace=0.55, wspace=0.35)

        S_range = np.linspace(S_hoje * 0.50, S_hoje * 1.60, 600)
        colors_k = [P["red"], P["accent3"], P["green"], P["yellow"], P["accent"], P["accent2"]]

        # ── Linha 1: P&L ESTRUTURA COMPLETA
        ax_struct = fig.add_subplot(gs_fig[0, :])
        ax_struct.set_facecolor(P["panel"])
        pnl_struct = self.app.payoff(S_range)
        ax_struct.plot(S_range, pnl_struct, color=P["accent"], linewidth=2.5,
                       label="P&L Estrutura (venc.)")
        ax_struct.fill_between(S_range, pnl_struct, 0,
                                where=pnl_struct >= 0, color=P["green"], alpha=0.15, label="Lucro")
        ax_struct.fill_between(S_range, pnl_struct, 0,
                                where=pnl_struct < 0,  color=P["red"],   alpha=0.15, label="Perda")
        ax_struct.axhline(0, color=P["muted"], linewidth=0.8)
        ax_struct.axvline(S_hoje, color=P["success"], linewidth=1.2, linestyle=":",
                          label=f"Spot={S_hoje:.2f}")
        # Marca breakevens
        zeros_idx = np.where(np.diff(np.sign(pnl_struct)))[0]
        for zi in zeros_idx:
            be = float(S_range[zi])
            ax_struct.axvline(be, color=P["yellow"], linewidth=1, linestyle="--",
                              label=f"BE≈{be:.2f}")
        ax_struct.set_title("P&L TOTAL DA ESTRUTURA no Vencimento", fontsize=12)
        ax_struct.set_xlabel("Spot (R$)"); ax_struct.set_ylabel("P&L (R$)")
        ax_struct.legend(fontsize=8, ncol=4); ax_struct.grid(True, alpha=0.3)

        # ── Linha 2: distribuição MC do P&L total
        ax_dist_pnl = fig.add_subplot(gs_fig[1, 0])
        ax_dist_pnl.set_facecolor(P["panel"])
        T_disc = len(finals) / 252  # aproximação
        pnl_total_paths = np.zeros(len(finals))
        for res in leg_results:
            pnl_total_paths += res["pnl_distrib"]
        ax_dist_pnl.hist(pnl_total_paths, bins=60, color=P["accent2"], alpha=0.75,
                          edgecolor=P["panel"])
        ax_dist_pnl.axvline(0, color=P["red"], linewidth=1.5, label="Zero")
        ax_dist_pnl.axvline(np.percentile(pnl_total_paths, 5),  color=P["accent3"],
                             linewidth=1.2, linestyle="--", label="VaR 5%")
        ax_dist_pnl.axvline(np.median(pnl_total_paths), color=P["yellow"],
                             linewidth=1.5, label="Mediana")
        ax_dist_pnl.set_title("Distribuição P&L Total (MC)", fontsize=10)
        ax_dist_pnl.set_xlabel("P&L Total (R$)"); ax_dist_pnl.set_ylabel("Frequência")
        ax_dist_pnl.legend(fontsize=7); ax_dist_pnl.grid(True, alpha=0.3)

        # ── Linha 2: barras LSM vs MC por perna
        ax_bars = fig.add_subplot(gs_fig[1, 1])
        ax_bars.set_facecolor(P["panel"])
        x  = np.arange(n_legs)
        w  = 0.35
        pnl_lsm_v = [r["pnl_lsm"] for r in leg_results]
        pnl_mc_v  = [r["pnl_mc"]  for r in leg_results]
        ax_bars.bar(x - w/2, pnl_lsm_v, w, color=P["accent2"], alpha=0.85, label="P&L LSM")
        ax_bars.bar(x + w/2, pnl_mc_v,  w, color=P["yellow"],  alpha=0.75, label="P&L MC")
        for xi, (vl, vm) in enumerate(zip(pnl_lsm_v, pnl_mc_v)):
            ax_bars.text(xi - w/2, vl + (abs(vl)*0.04 if vl >= 0 else -abs(vl)*0.12),
                         f"{vl:+.2f}", ha="center", va="bottom", fontsize=7, color=P["text"])
            ax_bars.text(xi + w/2, vm + (abs(vm)*0.04 if vm >= 0 else -abs(vm)*0.12),
                         f"{vm:+.2f}", ha="center", va="bottom", fontsize=7, color=P["text"])
        ax_bars.axhline(0, color=P["muted"], linewidth=0.8)
        ax_bars.set_xticks(x)
        ax_bars.set_xticklabels([f"P{r['i']}\n{r['tipo'][0]}{r['strike']:.0f}"
                                  for r in leg_results], fontsize=8)
        ax_bars.set_title("P&L por Perna: LSM vs MC (R$)", fontsize=10)
        ax_bars.set_xlabel("Perna"); ax_bars.set_ylabel("P&L Esperado (R$)")
        ax_bars.legend(fontsize=8); ax_bars.grid(True, alpha=0.3)

        # ── Linhas 3+: curva P&L líquida por perna individual
        for i_l, res in enumerate(leg_results):
            r_off, c_off = divmod(i_l, 2)
            axi = fig.add_subplot(gs_fig[r_off + 2, c_off])
            axi.set_facecolor(P["panel"])
            payoff_int = res["intrinsic_fn"](S_range)
            sign = 1 if res["acao"] == "Compra" else -1
            pnl_liq  = sign * res["qty"] * (payoff_int - res["premio"])
            pnl_lsm_range = np.full_like(S_range, sign * res["qty"] * (res["lsm_price"] - res["premio"]))

            axi.plot(S_range, pnl_liq, color=colors_k[i_l % len(colors_k)],
                     linewidth=2.2, label="P&L líq. (venc.)")
            axi.axhline(res["pnl_lsm"], color=P["accent2"], linewidth=1.5, linestyle="--",
                        label=f"P&L LSM={res['pnl_lsm']:+.2f}")
            axi.axhline(res["pnl_mc"],  color=P["yellow"],  linewidth=1.2, linestyle=":",
                        label=f"P&L MC={res['pnl_mc']:+.2f}")
            axi.fill_between(S_range, pnl_liq, 0, where=pnl_liq >= 0,
                              color=P["green"], alpha=0.12)
            axi.fill_between(S_range, pnl_liq, 0, where=pnl_liq < 0,
                              color=P["red"], alpha=0.12)
            axi.axhline(0, color=P["muted"], linewidth=0.6)
            axi.axvline(res["strike"], color=colors_k[i_l % len(colors_k)],
                        linewidth=1, linestyle="--", alpha=0.5)
            axi.axvline(S_hoje, color=P["success"], linewidth=0.8, linestyle=":")

            # Breakeven da perna
            be_idx = np.where(np.diff(np.sign(pnl_liq)))[0]
            for bi in be_idx:
                axi.axvline(S_range[bi], color=P["yellow"], linewidth=0.8, linestyle="-.",
                            alpha=0.7, label=f"BE≈{S_range[bi]:.2f}")

            moneyness = "ATM"
            s = self.app.spot or 1
            if res["strike"] > s * 1.02:   moneyness = "OTM"
            elif res["strike"] < s * 0.98: moneyness = "ITM"

            axi.set_title(f"P{res['i']}: {res['acao']} {res['tipo']}  K={res['strike']:.2f}"
                          f"  [{moneyness}]  p(ex)={res['prob_ex']:.0f}%", fontsize=9)
            axi.set_xlabel("Spot (R$)", fontsize=8)
            axi.set_ylabel("P&L líq. (R$)", fontsize=8)
            axi.legend(fontsize=6, loc="upper left"); axi.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._lsm_chart_frame)

    def _draw_lsm_dist(self, finals, leg_results, S_hoje):
        """Aba Distribuição: distribuição de preços finais + prob exercício."""
        fig = Figure(figsize=(11, 6.5), dpi=90)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)

        colors_k = [P["red"], P["accent3"], P["green"], P["yellow"], P["accent"], P["accent2"]]

        # ── Distribuição de preços finais
        ax1 = fig.add_subplot(gs_fig[0, :])
        ax1.set_facecolor(P["panel"])
        ax1.hist(finals, bins=80, color=P["accent2"], alpha=0.70, edgecolor=P["panel"],
                 density=True, label="Dist. preços finais")
        for i_l, res in enumerate(leg_results):
            ax1.axvline(res["strike"], color=colors_k[i_l % len(colors_k)],
                        linewidth=1.8, linestyle="--",
                        label=f"K{res['i']}={res['strike']:.2f} ({res['tipo'][0]})")
        ax1.axvline(np.median(finals), color=P["yellow"], linewidth=2, label="Mediana")
        ax1.axvline(np.percentile(finals, 5),  color=P["red"],   linewidth=1.2,
                    linestyle="--", label="p5")
        ax1.axvline(np.percentile(finals, 95), color=P["green"], linewidth=1.2,
                    linestyle="--", label="p95")
        ax1.axvline(S_hoje, color=P["success"], linewidth=1.5, linestyle=":",
                    label=f"Spot={S_hoje:.2f}")
        ax1.set_title("Distribuição de Preços no Vencimento (densidade)", fontsize=11)
        ax1.legend(fontsize=7, ncol=4); ax1.grid(True, alpha=0.3)

        # ── Barras prob exercício
        ax2 = fig.add_subplot(gs_fig[1, 0])
        ax2.set_facecolor(P["panel"])
        x     = np.arange(len(leg_results))
        probs = [r["prob_ex"] for r in leg_results]
        bcols = [P["green"] if p >= 50 else P["red"] for p in probs]
        bars  = ax2.bar(x, probs, color=bcols, alpha=0.85, edgecolor=P["border"])
        for bar, pval in zip(bars, probs):
            ax2.text(bar.get_x() + bar.get_width()/2, pval + 1.5,
                     f"{pval:.1f}%", ha="center", va="bottom", fontsize=9, color=P["text"])
        ax2.axhline(50, color=P["yellow"], linewidth=1.2, linestyle="--", label="50%")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"P{r['i']}\n{r['tipo'][0]}{r['strike']:.0f}"
                              for r in leg_results], fontsize=8)
        ax2.set_ylim(0, 110)
        ax2.set_title("Prob. Exercício por Perna (%)", fontsize=10)
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

        # ── Distribuição P&L total MC
        ax3 = fig.add_subplot(gs_fig[1, 1])
        ax3.set_facecolor(P["panel"])
        pnl_tot = np.zeros(len(finals))
        for res in leg_results:
            pnl_tot += res["pnl_distrib"]
        ax3.hist(pnl_tot, bins=60, color=P["accent3"], alpha=0.70, edgecolor=P["panel"],
                 density=True, label="P&L total MC")
        ax3.axvline(0, color=P["red"],    linewidth=1.5, label="Zero")
        ax3.axvline(np.percentile(pnl_tot, 5),  color=P["accent3"],
                    linewidth=1.2, linestyle="--", label=f"VaR 5%={np.percentile(pnl_tot,5):.2f}")
        ax3.axvline(np.median(pnl_tot),  color=P["yellow"],
                    linewidth=1.5, label=f"Mediana={np.median(pnl_tot):.2f}")
        ax3.fill_betweenx([0, ax3.get_ylim()[1] if ax3.get_ylim()[1] > 0 else 1],
                           np.percentile(pnl_tot, 5), 0,
                           color=P["red"], alpha=0.12)
        ax3.set_title("Distribuição P&L Total da Estrutura", fontsize=10)
        ax3.legend(fontsize=7); ax3.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._lsm_chart_frame)

    def _draw_lsm_gregas(self, S_hoje, leg_results, r, du_futuro):
        """Aba Gregas: delta/gamma/theta/vega ao longo do spot para cada perna."""
        fig = Figure(figsize=(11, 7.5), dpi=90)
        fig.patch.set_facecolor(P["chart_bg"])
        gs_fig = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.35)

        T      = du_futuro / 252
        S_rng  = np.linspace(S_hoje * 0.55, S_hoje * 1.45, 300)
        greek_axes = {
            "delta": fig.add_subplot(gs_fig[0, 0]),
            "gamma": fig.add_subplot(gs_fig[0, 1]),
            "theta": fig.add_subplot(gs_fig[1, 0]),
            "vega":  fig.add_subplot(gs_fig[1, 1]),
        }
        greek_titles = {"delta": "Delta (Δ)", "gamma": "Gamma (Γ)",
                        "theta": "Theta (Θ) / dia", "vega": "Vega (V) / 1%"}
        greek_colors = {"delta": P["accent2"], "gamma": P["yellow"],
                        "theta": P["red"], "vega": P["success"]}

        colors_leg = [P["red"], P["accent3"], P["green"], P["yellow"], P["accent"], P["accent2"]]

        for gk, ax_g in greek_axes.items():
            ax_g.set_facecolor(P["panel"])
            # gregas agregadas da estrutura
            agg = np.zeros(len(S_rng))
            for i_l, res in enumerate(leg_results):
                sign = 1 if res["acao"] == "Compra" else -1
                vals = np.array([
                    FinancialEngine.greeks(s, res["strike"], T, r,
                                           self.app.vol_ewma if self.app.vol_ewma > 0 else 0.25,
                                           res["tipo"].lower())[gk] * sign * res["qty"]
                    for s in S_rng
                ])
                ax_g.plot(S_rng, vals, color=colors_leg[i_l % len(colors_leg)],
                          linewidth=1.5, alpha=0.75,
                          label=f"P{res['i']} {res['tipo'][0]}{res['strike']:.0f}")
                agg += vals
            ax_g.plot(S_rng, agg, color=greek_colors[gk], linewidth=2.5,
                      label="Estrutura (total)")
            ax_g.axhline(0,      color=P["muted"],   linewidth=0.6)
            ax_g.axvline(S_hoje, color=P["success"], linewidth=1.0, linestyle=":",
                         label=f"Spot={S_hoje:.2f}")
            ax_g.set_title(greek_titles[gk], fontsize=11)
            ax_g.set_xlabel("Spot (R$)", fontsize=8)
            _ylabels_greek = {
                "delta": "Delta (Δ)", "gamma": "Gamma (Γ / R$²)",
                "theta": "Theta (R$/dia)", "vega": "Vega (R$/%vol)"
            }
            ax_g.set_ylabel(_ylabels_greek.get(gk, gk), fontsize=8)
            ax_g.legend(fontsize=7, ncol=2); ax_g.grid(True, alpha=0.3)

        fig.tight_layout()
        embed_chart(fig, self._lsm_chart_frame)

    # ══════════════════════════════════════════════════════════════════════
    # ABA 7 — RESUMO EXECUTIVO
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_resumo(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        top.columnconfigure(3, weight=1)

        h1(top, "📋  Resumo Executivo COE/POF").grid(row=0, column=0, padx=8, pady=4)

        btn(top, "🔄  Gerar Resumo", self._gerar_resumo, P["accent2"], width=180).grid(
            row=0, column=1, padx=8)
        btn(top, "📋  Copiar", self._copiar_resumo, P["success"], P["green"], "#000", width=120).grid(
            row=0, column=2, padx=4)
        btn(top, "💾  Salvar .txt", self._salvar_resumo, P["card2"], width=130).grid(
            row=0, column=3, padx=4, sticky="w")
        btn(top, "📄  Exportar PDF", self._exportar_pdf, P["accent3"], width=150).grid(
            row=0, column=4, padx=4, sticky="w")

        # Área de texto
        self._resumo_text = ctk.CTkTextbox(
            parent, font=ctk.CTkFont(family="Courier", size=12),
            fg_color=P["card"], text_color=P["text"],
            border_color=P["border"], border_width=1,
            corner_radius=10, wrap="none",
        )
        self._resumo_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    def _gerar_resumo(self):
        # ── Atualizar CDI e IPCA antes de gerar (non-blocking se já temos valores)
        threading.Thread(target=self._load_cdi, daemon=True).start()

        s = self.app
        now = datetime.now().strftime("%d/%m/%Y %H:%M")
        du  = s.du
        T   = du / 252

        # ── Caixa / prefixado
        vpn      = FinancialEngine.vpn_prefixado(s.caixa_alocado, s.taxa_prefixada, du)
        ret_brut = s.caixa_alocado * (1 + s.taxa_prefixada) ** T - s.caixa_alocado
        pct_cdi  = (s.taxa_prefixada / s.cdi_aa * 100) if s.cdi_aa > 0 else 0

        # ── Alerta CDI anormal
        cdi_alert = ""
        if s.cdi_aa < 0.01:
            cdi_alert = f"  🔴 CDI ANORMAL: {s.cdi_aa*100:.4f}% a.a. — verifique a API do BCB!\n"
        elif s.cdi_aa > 0.20:
            cdi_alert = f"  🟡 CDI alto: {s.cdi_aa*100:.2f}% a.a. — confirmar\n"

        # ── CDI derivados corrigidos
        cdi_diario_pct  = s.cdi_diario * 100    # ~0.0537% a.d. para CDI=14.50%
        cdi_mensal_pct  = s.cdi_mensal * 100    # ~1.14% a.m.
        ts_cdi = BrapiClient._cdi_timestamp or "local"

        # ── Lagrange nós e status
        nodes_k, nodes_v = FinancialEngine.lagrange_3nodes(
            s.spot or 1, s.lag_vol_atm, s.lag_skew_otm, s.lag_skew_itm)

        if s.lagrange_auto_ready:
            _lagrange_status_str = (
                "  ✅ Curva gerada automaticamente via Monte Carlo\n"
                "  ✅ Coerente com a distribuição projetada do papel\n"
                f"  Skew ITM: +{s.lagrange_skew_itm_auto*100:.2f}%  | Skew OTM: +{s.lagrange_skew_otm_auto*100:.2f}%"
            )
        else:
            _lagrange_status_str = (
                "  ⚠️  Execute Monte Carlo para gerar curva automática coerente com o papel"
            )

        # ── Diagnóstico vol
        diag_vol = []
        if s.vol_ewma > 0 and s.vol_hv21 > 0:
            diff_pp = abs(s.vol_ewma - s.vol_hv21) * 100
            if diff_pp > 15:
                diag_vol.append(f"⚠️  Vol EWMA vs HV-21d diferem {diff_pp:.1f}pp — verificar janela de dados")
            if s.vol_ewma > 0.80:
                diag_vol.append("⚠️  Vol EWMA > 80% a.a. — extremamente alta, verificar ticker/período")
            if s.vol_ewma < 0.05:
                diag_vol.append("⚠️  Vol EWMA < 5% a.a. — suspeitosamente baixa, verificar dados")
        if s.lag_skew_otm == 0.0 and s.lag_skew_itm == 0.0:
            diag_vol.append("ℹ️  Skew OTM e ITM = 0% — smile plano (conservador). Use '🔄 Auto-Gerar' na Curva de Vol para calcular automaticamente.")
        diag_vol_str = "\n".join(f"  {d}" for d in diag_vol) if diag_vol else "  ✅ Volatilidade dentro dos parâmetros esperados."

        # ── Estrutura de opções
        linhas_pernas = ""
        premio_total_compra = 0.0
        premio_total_venda  = 0.0
        tipos_usados = set()
        du_total_check = FinancialEngine.du_between(s.data_base, s.data_venc, s.feriados_b3)
        T_check = du_total_check / 252 if du_total_check > 0 else 1/252
        S0_check = s.spot_inicio if s.spot_inicio > 0 else s.spot

        for i, leg in enumerate(s.legs, 1):
            tipos_usados.add(leg["tipo"])
            sinal = 1 if leg["acao"] == "Compra" else -1
            premio_total_compra += leg["premio"] * leg["qty"] if leg["acao"] == "Compra" else 0
            premio_total_venda  += leg["premio"] * leg["qty"] if leg["acao"] == "Venda"  else 0
            # Verificação T = DU_total
            bs_verificado = FinancialEngine.bs_price(
                S0_check, leg["strike"], T_check, s.taxa_prefixada,
                leg["sigma"] if leg["sigma"] > 0 else (s.vol_ewma if s.vol_ewma > 0 else 0.25),
                leg["tipo"].lower())
            diff_premio = abs(leg["premio"] - bs_verificado)
            audit_flag  = "✅" if diff_premio < 0.10 else f"⚠️  BS(T_total)≈{bs_verificado:.2f}"
            linhas_pernas += (
                f"  Perna {i}: {leg['acao']} {leg['tipo']}"
                f"  K={leg['strike']:.2f}  Qty={leg['qty']:.0f}"
                f"  Prêmio=R${leg['premio']:.2f}  σ={leg['sigma']*100:.1f}%  {audit_flag}\n"
            )
        if not linhas_pernas:
            linhas_pernas = "  (nenhuma perna cadastrada)\n"

        premio_liquido = premio_total_venda - premio_total_compra

        # ── Identificar estratégia
        if len(s.legs) == 2:
            tipos_l = [(l["tipo"], l["acao"]) for l in s.legs]
            strikes = [l["strike"] for l in s.legs]
            if set(t for t,a in tipos_l) == {"Call","Put"} and len(set(strikes))==1:
                estrategia_nome = "Straddle (Call + Put no mesmo strike)"
            elif all(t=="Call" for t,a in tipos_l):
                estrategia_nome = "Spread de Call"
            elif all(t=="Put" for t,a in tipos_l):
                estrategia_nome = "Spread de Put"
            else:
                estrategia_nome = "Estrutura personalizada"
        elif len(s.legs) == 1:
            l = s.legs[0]
            estrategia_nome = f"{l['acao']} {l['tipo']} (single leg)"
        elif len(s.legs) > 2:
            estrategia_nome = f"Estrutura multi-perna ({len(s.legs)} pernas)"
        else:
            estrategia_nome = "Sem pernas cadastradas"

        # ── CDI no período (com CDI correto)
        cdi_periodo = (1 + s.cdi_aa) ** (du_total_check / 252) - 1
        cdi_reais   = s.caixa_total * cdi_periodo

        # ── IPCA no período (usando IPCA mensal real — convenção 21 d.u./mês)
        ipca_mensal_real = getattr(s, "ipca_mensal", BrapiClient._ipca_mensal_cache)
        ipca_aa_real     = getattr(s, "ipca_aa",     BrapiClient._ipca_aa_cache)
        meses_periodo    = du_total_check / 21.0
        ipca_periodo     = (1 + ipca_mensal_real) ** meses_periodo - 1
        ipca_reais       = s.caixa_total * ipca_periodo

        # ── Retorno total da operação
        ret_caixa   = s.caixa_alocado * ((1 + s.taxa_prefixada) ** T - 1)
        ret_deriv   = premio_liquido  # P&L líquido do caixa derivativo
        ret_total   = ret_caixa + ret_deriv
        ret_total_pct = ret_total / s.caixa_total * 100 if s.caixa_total > 0 else 0

        ret_vs_cdi   = ret_total / cdi_reais * 100  if cdi_reais   > 0 else float("nan")
        ret_real     = (1 + ret_total / s.caixa_total) / (1 + ipca_periodo) - 1 if ipca_periodo > -1 else float("nan")
        ret_vs_ipca  = ret_total / ipca_reais * 100 if ipca_reais > 0 else float("nan")

        # ── Break-even CDI e IPCA (via brentq para precisão numérica)
        alvo_cdi  = cdi_reais  - ret_caixa
        alvo_ipca = ipca_reais - ret_caixa

        def _payoff_bruto(S_T_arr):
            """Payoff bruto dos derivativos em S_T (sem descontar prêmio)."""
            total = np.zeros_like(S_T_arr, dtype=float)
            for leg in s.legs:
                K, qty = leg["strike"], leg["qty"]
                sign = 1 if leg["acao"] == "Compra" else -1
                if leg["tipo"] == "Call":
                    total += sign * qty * np.maximum(S_T_arr - K, 0)
                else:
                    total += sign * qty * np.maximum(K - S_T_arr, 0)
            return total

        S_min = max(0.01, (s.spot or 50) * 0.05)
        S_max = (s.spot or 50) * 3.0
        S_rng = np.linspace(S_min, S_max, 20000)
        payoff_bruto_rng = _payoff_bruto(S_rng)

        def _find_be(alvo):
            """Encontra break-evens via brentq (precisão numérica)."""
            diff = payoff_bruto_rng - alvo
            cruzamentos = np.where(np.diff(np.sign(diff)))[0]
            bes = []
            for ci in cruzamentos:
                try:
                    # Usar brentq no intervalo local para maior precisão
                    f = lambda x: float(_payoff_bruto(np.array([x]))[0]) - alvo
                    be = brentq(f, float(S_rng[ci]), float(S_rng[ci + 1]), xtol=1e-4)
                    bes.append(be)
                except Exception:
                    # Fallback: interpolação linear
                    try:
                        be = float(np.interp(0, [diff[ci], diff[ci+1]], [S_rng[ci], S_rng[ci+1]]))
                        bes.append(be)
                    except Exception:
                        pass
            return bes

        be_cdi  = _find_be(alvo_cdi)  if s.legs else []
        be_ipca = _find_be(alvo_ipca) if s.legs else []

        def _fmt_be(bes, spot):
            if not bes:
                return ("  Não calculado (sem pernas cadastradas ou estrutura sem cruzamento no intervalo analisado)\n"
                        f"  → Intervalo de busca: R$ {S_min:,.2f} a R$ {S_max:,.2f}")
            linhas = []
            for b in bes:
                var_pct = (b/spot - 1)*100 if spot > 0 else 0
                linhas.append(f"  R$ {b:,.2f}  ({var_pct:+.1f}% vs spot_inicio)")
            return "\n".join(linhas)

        spot_ref = S0_check if S0_check > 0 else (s.spot or 1)

        # ── Diagnóstico geral (CDI alinhado à taxa prefixada?)
        diag_geral = []
        if cdi_alert:
            diag_geral.append(cdi_alert.strip())
        if du_total_check != du:
            diag_geral.append(f"⚠️  DU calculado ({du_total_check}) difere do DU do AppState ({du}) — reconferir datas")
        if S0_check == s.spot and s.prices_hist:
            diag_geral.append("ℹ️  Preço inicial = spot atual (histórico não cobre data_inicio). Monte Carlo e LSM partem do spot atual.")
        elif S0_check != s.spot and s.spot > 0:
            var_desde_ini = (s.spot / S0_check - 1) * 100
            diag_geral.append(f"📊 Variação do ativo desde início: {var_desde_ini:+.1f}%  (R${S0_check:.2f} → R${s.spot:.2f})")
        if not s.legs:
            diag_geral.append("⚠️  Nenhuma perna cadastrada — Resumo parcial")
        # CDI vs taxa prefixada
        diff_cdi_taxa = abs(s.cdi_aa - s.taxa_prefixada) * 100   # em pp
        if diff_cdi_taxa <= 2.0:
            diag_geral.append(f"✅ Taxa prefixada ({s.taxa_prefixada*100:.2f}%) alinhada ao CDI ({s.cdi_aa*100:.2f}%) — diferença {diff_cdi_taxa:.2f}pp")
        elif diff_cdi_taxa > 5.0:
            diag_geral.append(f"⚠️  Taxa prefixada ({s.taxa_prefixada*100:.2f}%) e CDI ({s.cdi_aa*100:.2f}%) divergem {diff_cdi_taxa:.2f}pp — verifique se é intencional")
        else:
            diag_geral.append(f"ℹ️  Taxa prefixada = {pct_cdi:.1f}% do CDI — diferença {diff_cdi_taxa:.2f}pp")
        diag_str = "\n".join(f"  {d}" for d in diag_geral) if diag_geral else "  ✅ Parâmetros consistentes entre abas."

        jpm = s.jpm_vols
        resumo = f"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║         RESUMO EXECUTIVO — COE / POF  v3.1                                     ║
║         Gerado em: {now:<58}║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  IDENTIFICAÇÃO DA OPERAÇÃO                                                      ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Ativo / Ticker     : {s.ticker or 'Não definido'}
  Estratégia         : {estrategia_nome}
  Spot atual (mercado) : R$ {s.spot:,.2f}
  Spot início (data_base) : R$ {S0_check:,.2f}  ← usado em BS / MC / LSM
  Data Início        : {s.data_base.strftime('%d/%m/%Y')}
  Data Hoje (análise): {s.data_hoje.strftime('%d/%m/%Y')}
  Data Vencimento    : {s.data_venc.strftime('%d/%m/%Y')}
  DU Total (início→venc) : {du_total_check} d.u.   T = {T_check:.4f} anos
  DU Passado (ini→hoje): {FinancialEngine.du_between(s.data_base, s.data_hoje, s.feriados_b3)} d.u.
  DU Restante (hoje→venc): {FinancialEngine.du_between(s.data_hoje, s.data_venc, s.feriados_b3)} d.u.

╠══════════════════════════════════════════════════════════════════════════════════╣
║  ALOCAÇÃO DE CAIXA                                                              ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Caixa Total        : R$ {s.caixa_total:>16,.2f}
  Alocado Prefixado  : R$ {s.caixa_alocado:>16,.2f}  ({s.pct_caixa*100:.1f}% do total)
  Reserva Derivativo : R$ {s.caixa_derivativo:>16,.2f}  ({(1-s.pct_caixa)*100:.1f}% do total)

  Taxa Prefixada     : {s.taxa_prefixada*100:.2f}% a.a.
  CDI atual (BCB)    : {s.cdi_aa*100:.2f}% a.a.  [atualizado: {ts_cdi}]{cdi_alert}
  Taxa / CDI         : {pct_cdi:.1f}% do CDI
  CDI diário (D+0)   : {cdi_diario_pct:.6f}% a.d.   (= (1+{s.cdi_aa*100:.2f}%)^(1/252)-1)
  CDI mensal         : {cdi_mensal_pct:.4f}% a.m.    (= (1+{s.cdi_aa*100:.2f}%)^(21/252)-1)

  VPL do Prefixado   : R$ {vpn:>16,.2f}
  Rend. Bruto (taxa) : R$ {ret_brut:>16,.2f}
  Prêmio Líq. Estrutura : R$ {premio_liquido:>+14,.2f}  (Venda - Compra)

╠══════════════════════════════════════════════════════════════════════════════════╣
║  VOLATILIDADE DO ATIVO                                                          ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Vol EWMA (λ=0.94)  : {s.vol_ewma*100:.2f}% a.a.
  Vol HV-21d         : {s.vol_hv21*100:.2f}% a.a.
  Diferença EWMA-HV  : {abs(s.vol_ewma-s.vol_hv21)*100:.2f}pp
  Vol J.P.M 1d       : {jpm.get('vol_1d_pct', 0):.4f}% a.d.
  Vol J.P.M 10d      : {jpm.get('vol_10d_pct', 0):.3f}% (10 d.u.)
  Vol J.P.M Mensal   : {jpm.get('vol_21d_pct', 0):.3f}% (21 d.u.)
  Vol J.P.M Anual    : {jpm.get('vol_anual_pct', 0):.2f}% a.a.

  Diagnóstico:
{diag_vol_str}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  CURVA DE VOLATILIDADE — LAGRANGE 3 NÓS                                        ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Fonte                   : {s.lagrange_fonte}
  Nó 1 (10Δ / ITM put)   : Strike R$ {nodes_k[0]:>8.2f}   Vol {nodes_v[0]*100:.2f}%
  Nó 2 (ATM / 50Δ)       : Strike R$ {nodes_k[1]:>8.2f}   Vol {nodes_v[1]*100:.2f}%
  Nó 3 (90Δ / OTM call)  : Strike R$ {nodes_k[2]:>8.2f}   Vol {nodes_v[2]*100:.2f}%
  Skew OTM call     : +{s.lag_skew_otm*100:.2f}%  {'(automático via MC)' if s.lag_skew_otm != 0 else '(padrão = 0, use Auto-Gerar)'}
  Skew ITM put      : +{s.lag_skew_itm*100:.2f}%  {'(automático via MC)' if s.lag_skew_itm != 0 else '(padrão = 0, use Auto-Gerar)'}
{_lagrange_status_str}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  ESTRUTURA DE OPÇÕES (POF) — Auditoria de Prêmios BS                           ║
╠══════════════════════════════════════════════════════════════════════════════════╣
{linhas_pernas}
  NOTA: ✅ = prêmio coerente com BS usando T=DU_total e S0=spot_inicio
        ⚠️  = diferença > R$0,10 — revisar o prêmio inserido

╠══════════════════════════════════════════════════════════════════════════════════╣
║  COMPARATIVO DA OPERAÇÃO vs. CDI no período                                    ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  CDI anual                  : {s.cdi_aa*100:.2f}% a.a.  [fonte: BCB SGS — atualizado: {ts_cdi}]
  CDI no período ({du_total_check} DU)  : {cdi_periodo*100:.4f}%  →  R$ {cdi_reais:,.2f}
    (cálculo: (1+{s.cdi_aa*100:.2f}%)^({du_total_check}/252)-1 = {cdi_periodo*100:.4f}%)
  Retorno caixa prefixado    : R$ {ret_caixa:,.2f}  ({ret_caixa/s.caixa_total*100:.2f}% do caixa total)
  P&L estimado derivativos   : R$ {ret_deriv:+,.2f}  (prêmio líq. — valor no vencimento depende do spot)
  Retorno total estimado     : R$ {ret_total:+,.2f}  ({ret_total_pct:.2f}% do caixa total)
  Retorno total vs. CDI      : {f'{ret_vs_cdi:.1f}% do CDI' if not (isinstance(ret_vs_cdi, float) and np.isnan(ret_vs_cdi)) else 'N/D'}
  Resultado vs. CDI          : {'✅ BATE o CDI' if ret_total >= cdi_reais else '❌ PERDE do CDI' if not np.isnan(ret_vs_cdi) else '(calcular após definir estrutura)'}

  Break-even (Spots onde operação = CDI):
{_fmt_be(be_cdi, spot_ref)}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  COMPARATIVO DA OPERAÇÃO vs. IPCA no período                                   ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  IPCA mensal real (IBGE)    : {ipca_mensal_real*100:.4f}% a.m.  (último dado fechado BCB SGS 433)
  IPCA projetado anual       : ~{ipca_aa_real*100:.2f}% a.a.  (BCB SGS 13522 ou proxy 12 meses)
  IPCA no período ({du_total_check} DU)  : {ipca_periodo*100:.4f}%  →  R$ {ipca_reais:,.2f}
    (cálculo: (1+{ipca_mensal_real*100:.4f}%)^({du_total_check}/21)-1 = {ipca_periodo*100:.4f}%)
  Fonte: IBGE via BCB SGS 433 | projeção 2026: ~{ipca_aa_real*100:.2f}% a.a.
  Retorno real da operação   : {f'{ret_real*100:.2f}%' if not (isinstance(ret_real, float) and np.isnan(ret_real)) else 'N/D'}  (acima da inflação)
  Resultado vs. IPCA         : {'✅ Protege contra inflação' if isinstance(ret_real, float) and not np.isnan(ret_real) and ret_real >= 0 else '❌ Perde para inflação' if isinstance(ret_real, float) and not np.isnan(ret_real) else '(calcular após definir estrutura)'}

  Break-even (Spots onde operação = IPCA):
{_fmt_be(be_ipca, spot_ref)}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  ANÁLISE DE BREAK-EVEN — INTERPRETAÇÃO                                         ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Os spots de break-even indicam a que preço o ativo precisa chegar no
  vencimento para que o PAYOFF DOS DERIVATIVOS compense o custo/ganho
  do prêmio E iguale o benchmark (CDI ou IPCA).

  → Spot ACIMA do break-even superior: estrutura de CALL bate o benchmark
  → Spot ABAIXO do break-even inferior: estrutura de PUT bate o benchmark
  → Spot ENTRE os break-evens: operação NÃO bate o benchmark selecionado

  Spot de referência (data início): R$ {spot_ref:,.2f}
  Spot atual (mercado):             R$ {s.spot:,.2f}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  DIAGNÓSTICO GERAL — CONSISTÊNCIA DE PARÂMETROS                                ║
╠══════════════════════════════════════════════════════════════════════════════════╣
{diag_str}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  PARÂMETROS DE AUDITORIA TÉCNICA                                                ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Modelo de Prec.    : Black-Scholes (europeu, sem dividendos)
  T usado em BS/MC/LSM : DU_TOTAL/252 = {T_check:.4f} anos  (data_inicio → data_venc)
  S0 usado em BS/MC/LSM : R$ {S0_check:.2f}  (preço na data_inicio, não spot atual)
  Vol base           : EWMA J.P.Morgan λ=0.94 (RiskMetrics)
  Interp. Smile      : Lagrange 3 nós em 10Δ / ATM / 90Δ
  Taxa livre risco   : {s.taxa_prefixada*100:.2f}% a.a. (usada em BS/MC/LSM — NÃO é o CDI)
  CDI (benchmark)    : {s.cdi_aa*100:.2f}% a.a. (usado APENAS para comparativos)
  IPCA (benchmark)   : {ipca_mensal_real*100:.4f}% a.m. / ~{ipca_aa_real*100:.2f}% a.a.
  Base dias úteis    : 252 d.u./ano (convenção brasileira) | 21 d.u./mês (IPCA)
  API cotações       : Yahoo Finance (EOD, .SA auto) + BCB SGS (CDI/IPCA)
  Feriados B3        : {'Calendário oficial (brasilapi.com.br)' if s.feriados_b3 else 'Fallback fixo 2025-2026'}

╚══════════════════════════════════════════════════════════════════════════════════╝
""".strip()

        self.app.resumo_texto = resumo
        self._resumo_text.configure(state="normal")
        self._resumo_text.delete("1.0", "end")
        self._resumo_text.insert("1.0", resumo)

    def _copiar_resumo(self):
        txt = self._resumo_text.get("1.0", "end")
        self.clipboard_clear()
        self.clipboard_append(txt)
        messagebox.showinfo("✅ Copiado", "Resumo copiado para a área de transferência.\nCole no WhatsApp ou e-mail.")

    def _salvar_resumo(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Texto", "*.txt"), ("Todos", "*.*")],
            initialfile=f"resumo_coe_pof_{date.today().isoformat()}.txt"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._resumo_text.get("1.0", "end"))
            messagebox.showinfo("Salvo", f"Arquivo salvo em:\n{path}")

    # ══════════════════════════════════════════════════════════════════════
    # EXPORTAÇÃO PDF FORMATADA (presentável a cliente)
    # ══════════════════════════════════════════════════════════════════════
    def _exportar_pdf(self):
        if not _REPORTLAB_OK:
            messagebox.showerror(
                "ReportLab não instalado",
                "Para exportar PDF, instale o ReportLab:\n\n"
                "  pip install reportlab\n\n"
                "Depois reinicie o programa."
            )
            return

        # Garante que o resumo foi gerado
        if not self.app.resumo_texto:
            self._gerar_resumo()

        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf"), ("Todos", "*.*")],
            initialfile=f"relatorio_coe_pof_{date.today().isoformat()}.pdf"
        )
        if not path:
            return

        try:
            s = self.app
            doc = SimpleDocTemplate(
                path,
                pagesize=A4,
                rightMargin=1.8*cm, leftMargin=1.8*cm,
                topMargin=2*cm,    bottomMargin=2*cm,
            )
            styles = getSampleStyleSheet()
            story  = []

            # ── Estilos customizados
            style_title = ParagraphStyle(
                "COETitle", parent=styles["Title"],
                fontSize=20, textColor=rl_colors.HexColor("#00C8F8"),
                spaceAfter=6, fontName="Helvetica-Bold",
            )
            style_sub = ParagraphStyle(
                "COESub", parent=styles["Normal"],
                fontSize=11, textColor=rl_colors.HexColor("#64748B"),
                spaceAfter=20,
            )
            style_h2 = ParagraphStyle(
                "COEH2", parent=styles["Heading2"],
                fontSize=12, textColor=rl_colors.HexColor("#7C5CFC"),
                spaceBefore=14, spaceAfter=4, fontName="Helvetica-Bold",
            )
            style_body = ParagraphStyle(
                "COEBody", parent=styles["Normal"],
                fontSize=9.5, spaceAfter=3,
                fontName="Courier",
            )
            style_small = ParagraphStyle(
                "COESmall", parent=styles["Normal"],
                fontSize=8, textColor=rl_colors.HexColor("#64748B"),
                spaceAfter=2,
            )

            def hr():
                return HRFlowable(width="100%", thickness=0.5,
                                   color=rl_colors.HexColor("#1E2540"))

            # ── CAPA
            story.append(Spacer(1, 1.5*cm))
            story.append(Paragraph("COE / POF", style_title))
            story.append(Paragraph("Gestor Profissional de Estruturas de Opções  v3.1", style_sub))
            story.append(hr())
            story.append(Spacer(1, 0.4*cm))

            info_data = [
                ["Ativo / Ticker", s.ticker or "Não definido"],
                ["Data de Início", s.data_base.strftime("%d/%m/%Y")],
                ["Data de Vencimento", s.data_venc.strftime("%d/%m/%Y")],
                ["Dias Úteis Totais", str(s.du)],
                ["Spot Início", f"R$ {(s.spot_inicio or s.spot):,.2f}"],
                ["Spot Atual", f"R$ {s.spot:,.2f}"],
                ["Gerado em", datetime.now().strftime("%d/%m/%Y %H:%M")],
            ]
            tbl_info = Table(info_data, colWidths=[5*cm, 9*cm])
            tbl_info.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (0,-1), rl_colors.HexColor("#0F1320")),
                ("TEXTCOLOR", (0,0), (0,-1), rl_colors.HexColor("#00C8F8")),
                ("TEXTCOLOR", (1,0), (1,-1), rl_colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
                ("FONTSIZE", (0,0), (-1,-1), 9),
                ("ROWBACKGROUNDS", (0,0), (-1,-1),
                 [rl_colors.HexColor("#141828"), rl_colors.HexColor("#0F1320")]),
                ("GRID", (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1E2540")),
                ("LEFTPADDING", (0,0), (-1,-1), 8),
                ("RIGHTPADDING", (0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 5),
                ("BOTTOMPADDING", (0,0), (-1,-1), 5),
            ]))
            story.append(tbl_info)
            story.append(Spacer(1, 0.6*cm))
            story.append(PageBreak())

            # ── Seção: Caixa
            story.append(Paragraph("💰 Alocação de Caixa", style_h2))
            story.append(hr())
            du = s.du; T = du / 252
            vpn     = FinancialEngine.vpn_prefixado(s.caixa_alocado, s.taxa_prefixada, du)
            ret_brut= s.caixa_alocado * (1 + s.taxa_prefixada) ** T - s.caixa_alocado
            pct_cdi = (s.taxa_prefixada / s.cdi_aa * 100) if s.cdi_aa > 0 else 0
            caixa_data = [
                ["Parâmetro", "Valor"],
                ["Caixa Total",        f"R$ {s.caixa_total:,.2f}"],
                ["Alocado Prefixado",   f"R$ {s.caixa_alocado:,.2f}  ({s.pct_caixa*100:.1f}%)"],
                ["Reserva Derivativo",  f"R$ {s.caixa_derivativo:,.2f}  ({(1-s.pct_caixa)*100:.1f}%)"],
                ["Taxa Prefixada",      f"{s.taxa_prefixada*100:.2f}% a.a."],
                ["CDI atual",           f"{s.cdi_aa*100:.2f}% a.a."],
                ["Taxa / CDI",          f"{pct_cdi:.1f}% do CDI"],
                ["VPL Prefixado",       f"R$ {vpn:,.2f}"],
                ["Rendimento Bruto",    f"R$ {ret_brut:,.2f}"],
            ]
            tbl_caixa = Table(caixa_data, colWidths=[6*cm, 9*cm])
            tbl_caixa.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), rl_colors.HexColor("#7C5CFC")),
                ("TEXTCOLOR", (0,0), (-1,0), rl_colors.white),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE", (0,0), (-1,-1), 9),
                ("ROWBACKGROUNDS", (0,1), (-1,-1),
                 [rl_colors.HexColor("#141828"), rl_colors.HexColor("#0F1320")]),
                ("TEXTCOLOR", (0,1), (-1,-1), rl_colors.HexColor("#E2E8F0")),
                ("GRID", (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1E2540")),
                ("LEFTPADDING", (0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            story.append(tbl_caixa)
            story.append(Spacer(1, 0.5*cm))

            # ── Seção: Volatilidade
            story.append(Paragraph("📊 Volatilidade do Ativo", style_h2))
            story.append(hr())
            jpm = s.jpm_vols
            vol_data = [
                ["Métrica", "Valor"],
                ["Vol EWMA (λ=0.94)",  f"{s.vol_ewma*100:.2f}% a.a."],
                ["Vol HV-21d",          f"{s.vol_hv21*100:.2f}% a.a."],
                ["Diferença EWMA-HV",   f"{abs(s.vol_ewma-s.vol_hv21)*100:.2f}pp"],
                ["JPM Vol 1d",          f"{jpm.get('vol_1d_pct',0):.4f}% a.d."],
                ["JPM Vol Anual",       f"{jpm.get('vol_anual_pct',0):.2f}% a.a."],
                ["Skew OTM call",       f"+{s.lag_skew_otm*100:.2f}%"],
                ["Skew ITM put",        f"+{s.lag_skew_itm*100:.2f}%"],
            ]
            tbl_vol = Table(vol_data, colWidths=[6*cm, 9*cm])
            tbl_vol.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), rl_colors.HexColor("#00C8F8")),
                ("TEXTCOLOR", (0,0), (-1,0), rl_colors.black),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE", (0,0), (-1,-1), 9),
                ("ROWBACKGROUNDS", (0,1), (-1,-1),
                 [rl_colors.HexColor("#141828"), rl_colors.HexColor("#0F1320")]),
                ("TEXTCOLOR", (0,1), (-1,-1), rl_colors.HexColor("#E2E8F0")),
                ("GRID", (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1E2540")),
                ("LEFTPADDING", (0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            story.append(tbl_vol)
            story.append(Spacer(1, 0.5*cm))

            # ── Seção: Estrutura de opções
            story.append(Paragraph("🎯 Estrutura de Opções (POF)", style_h2))
            story.append(hr())
            if s.legs:
                pernas_data = [["#", "Tipo", "Ação", "Strike", "Qtd", "Prêmio (R$)", "Vol σ (%)"]]
                for i, leg in enumerate(s.legs, 1):
                    pernas_data.append([
                        str(i), leg["tipo"], leg["acao"],
                        f"R$ {leg['strike']:,.2f}", f"{leg['qty']:.0f}",
                        f"R$ {leg['premio']:.4f}", f"{leg['sigma']*100:.1f}%",
                    ])
                tbl_legs = Table(pernas_data, colWidths=[1.2*cm,2*cm,2*cm,3*cm,1.5*cm,3.5*cm,2.5*cm])
                tbl_legs.setStyle(TableStyle([
                    ("BACKGROUND", (0,0), (-1,0), rl_colors.HexColor("#F97316")),
                    ("TEXTCOLOR", (0,0), (-1,0), rl_colors.white),
                    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                    ("FONTSIZE", (0,0), (-1,-1), 8.5),
                    ("ROWBACKGROUNDS", (0,1), (-1,-1),
                     [rl_colors.HexColor("#141828"), rl_colors.HexColor("#0F1320")]),
                    ("TEXTCOLOR", (0,1), (-1,-1), rl_colors.HexColor("#E2E8F0")),
                    ("GRID", (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1E2540")),
                    ("ALIGN", (3,0), (-1,-1), "RIGHT"),
                    ("LEFTPADDING", (0,0), (-1,-1), 6),
                    ("TOPPADDING", (0,0), (-1,-1), 4),
                    ("BOTTOMPADDING", (0,0), (-1,-1), 4),
                ]))
                story.append(tbl_legs)
            else:
                story.append(Paragraph("Nenhuma perna cadastrada.", style_small))
            story.append(Spacer(1, 0.5*cm))

            # ── Seção: Benchmarks
            story.append(Paragraph("📈 Comparativo vs. CDI e IPCA", style_h2))
            story.append(hr())
            # Re-compute
            cdi_periodo_r  = (1 + s.cdi_aa) ** T - 1
            cdi_reais_r    = s.caixa_total * cdi_periodo_r
            try:
                ipca_periodo_r = self.brapi.get_ipca_projecao(du)
            except Exception:
                # Fallback: 4.86% a.a. projetado 2026, convertido para período
                meses_r = du / 21.0
                ipca_periodo_r = (1 + 0.0067) ** meses_r - 1
            ipca_reais_r   = s.caixa_total * ipca_periodo_r
            ret_caixa_r    = s.caixa_alocado * ((1 + s.taxa_prefixada) ** T - 1)
            premio_liq_r   = sum((1 if l["acao"]=="Venda" else -1)*l["qty"]*l["premio"] for l in s.legs)
            ret_total_r    = ret_caixa_r + premio_liq_r
            bench_data = [
                ["Métrica", "Valor"],
                ["CDI no período",        f"{cdi_periodo_r*100:.4f}%  →  R$ {cdi_reais_r:,.2f}"],
                ["IPCA no período",       f"{ipca_periodo_r*100:.4f}%  →  R$ {ipca_reais_r:,.2f}"],
                ["Retorno caixa prefixado",f"R$ {ret_caixa_r:,.2f}"],
                ["P&L líq. derivativos",  f"R$ {premio_liq_r:+,.2f}"],
                ["Retorno total est.",    f"R$ {ret_total_r:+,.2f}  ({ret_total_r/s.caixa_total*100:.2f}% do caixa)"],
                ["Retorno vs. CDI",       f"{'BATE CDI ✅' if ret_total_r >= cdi_reais_r else 'PERDE do CDI ❌'}"],
                ["Retorno vs. IPCA",      f"{'Protege inflação ✅' if ret_total_r >= ipca_reais_r else 'Perde para inflação ❌'}"],
            ]
            tbl_bench = Table(bench_data, colWidths=[6*cm, 10*cm])
            tbl_bench.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), rl_colors.HexColor("#22C55E")),
                ("TEXTCOLOR", (0,0), (-1,0), rl_colors.white),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE", (0,0), (-1,-1), 9),
                ("ROWBACKGROUNDS", (0,1), (-1,-1),
                 [rl_colors.HexColor("#141828"), rl_colors.HexColor("#0F1320")]),
                ("TEXTCOLOR", (0,1), (-1,-1), rl_colors.HexColor("#E2E8F0")),
                ("GRID", (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1E2540")),
                ("LEFTPADDING", (0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            story.append(tbl_bench)
            story.append(Spacer(1, 0.5*cm))

            # ── Seção: Resumo completo em texto (copy-paste ready)
            story.append(PageBreak())
            story.append(Paragraph("📋 Resumo Completo (texto auditável)", style_h2))
            story.append(hr())
            story.append(Spacer(1, 0.2*cm))
            for line in self.app.resumo_texto.splitlines():
                story.append(Paragraph(
                    line.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"),
                    style_body
                ))

            # ── Rodapé
            story.append(Spacer(1, 1*cm))
            story.append(hr())
            story.append(Paragraph(
                f"Gerado por COE/POF v3.1 — {datetime.now().strftime('%d/%m/%Y %H:%M')} — "
                "Yahoo Finance · BCB · Black-Scholes · Monte Carlo · Lagrange",
                style_small
            ))

            doc.build(story)
            messagebox.showinfo("✅ PDF exportado", f"Relatório salvo em:\n{path}")

        except Exception as ex:
            messagebox.showerror("Erro PDF", f"Falha ao gerar PDF:\n{str(ex)}\n\n"
                                 "Verifique se o ReportLab está instalado:\n  pip install reportlab")



# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = AppMain()
    app.mainloop()