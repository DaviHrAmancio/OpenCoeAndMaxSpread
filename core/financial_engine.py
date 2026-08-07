"""Motor financeiro: Black-Scholes, gregas, volatilidade, Monte Carlo, Lagrange e utilidades de calendário."""

from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from scipy.optimize import brentq

from core.execution_guard import ExecutionCounter

class FinancialEngine:

    # ── Black-Scholes ──────────────────────────────────────────────────────
    @staticmethod
    def bs_price(S, K, T, r, sigma, option_type="call"):
        S = float(S or 0.0)
        K = float(K or 0.0)
        T = float(T or 0.0)
        sigma = float(sigma or 0.0)
        if S <= 0 or K <= 0:
            return 0.0
        if T <= 0 or sigma <= 0:
            return max(0, S - K) if option_type == "call" else max(0, K - S)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if option_type == "call":
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def greeks(S, K, T, r, sigma, option_type="call"):
        S = float(S or 0.0)
        K = float(K or 0.0)
        T = float(T or 0.0)
        sigma = float(sigma or 0.0)
        if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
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
    def monte_carlo(
        S0, mu, sigma, T_days, n_sims=10000, seed=42, *, execution_id=None
    ):
        """Simula caminhos GBM com RNG local e determinístico.

        ``default_rng`` evita interferência do estado global do NumPy. Quando
        ``execution_id`` é informado, a guarda acusa uma segunda chamada do
        motor dentro do mesmo evento de UI/pipeline.
        """
        if execution_id is not None:
            ExecutionCounter.record(
                "monte_carlo", execution_id, max_calls=1
            )

        T_days = int(T_days)
        n_sims = int(n_sims)
        if T_days < 0:
            raise ValueError("T_days deve ser >= 0")
        if n_sims <= 0:
            raise ValueError("n_sims deve ser > 0")

        rng = np.random.default_rng(int(seed))
        dt = 1 / 252
        Z = rng.standard_normal((n_sims, T_days))
        log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        paths = S0 * np.exp(np.cumsum(log_returns, axis=1))
        return np.hstack([np.full((n_sims, 1), S0), paths])



    # ── Longstaff-Schwartz genérico (engine compartilhada Open COE / COE Mesa) ──
    @staticmethod
    def lsm_american_option(paths, K: float, r: float, option_type: str = "call", degree: int = 2) -> dict:
        """Preço LSM e estatísticas de exercício para uma opção americana simples.

        Engine propositalmente headless: não depende de UI. Deve ser usada tanto
        pelo Open COE quanto pelo COE Mesa quando a análise exigir regressão LSM.
        """
        paths = np.asarray(paths, dtype=float)
        if paths.ndim != 2 or paths.shape[1] < 2 or K <= 0:
            return {"price": 0.0, "mc_price": 0.0, "exercise_time": np.array([]), "early_prob": 0.0}
        n_sims, n_steps_plus = paths.shape
        n_steps = n_steps_plus - 1
        dt = 1 / 252
        disc = np.exp(-float(r) * dt)
        degree = max(1, int(degree))
        typ = str(option_type).lower()

        def intrinsic(S):
            S = np.asarray(S, dtype=float)
            return np.maximum(S - K, 0.0) if typ == "call" else np.maximum(K - S, 0.0)

        cf = intrinsic(paths[:, -1]).copy()
        exercise_time = np.full(n_sims, n_steps, dtype=int)

        for t in range(n_steps - 1, 0, -1):
            S_t = paths[:, t]
            imm = intrinsic(S_t)
            itm = imm > 0
            if int(np.sum(itm)) < degree + 2:
                cf *= disc
                continue
            S_itm = S_t[itm]
            y = cf[itm] * disc
            X = np.column_stack([S_itm ** k for k in range(degree + 1)])
            try:
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                cont = X @ coef
            except Exception:
                cf *= disc
                continue
            ex = imm[itm] >= cont
            new_cf = cf * disc
            idxs = np.where(itm)[0]
            ex_idxs = idxs[ex]
            new_cf[ex_idxs] = imm[ex_idxs]
            exercise_time[ex_idxs] = t
            cf = new_cf

        T = n_steps / 252
        price = float(np.mean(cf) * disc)
        terminal_intr = intrinsic(paths[:, -1])
        mc_price = float(np.mean(terminal_intr) * np.exp(-float(r) * T))
        early_prob = float(np.mean(exercise_time < n_steps)) if n_sims else 0.0
        return {
            "price": price,
            "mc_price": mc_price,
            "exercise_time": exercise_time,
            "early_prob": early_prob,
            "best_day_median": int(np.median(exercise_time)) if len(exercise_time) else n_steps,
            "terminal_prob": float(np.mean(exercise_time >= n_steps)) if n_sims else 0.0,
        }

    @staticmethod
    def americana_zeragem_summary(paths, K: float, r: float, option_type: str = "call", degree: int = 2,
                                  scale: float = 1.0, slippage: float = 0.0, fixed_fee: float = 0.0) -> dict:
        """Análise americana com exercício + zeragem imediata do subjacente.

        Não modela venda da opção no book. Mantém a convenção operacional já usada
        no Open COE: compara carregar até vencimento, janela média MC e decisão LSM.
        """
        paths = np.asarray(paths, dtype=float)
        if paths.ndim != 2 or paths.shape[1] < 2:
            return {"hold_value": 0.0, "window_value": 0.0, "lsm_value": 0.0, "best_mc_day": 0, "lsm_best_day": 0}
        typ = str(option_type).lower()
        def intrinsic(S):
            S = np.asarray(S, dtype=float)
            return np.maximum(S - K, 0.0) if typ == "call" else np.maximum(K - S, 0.0)
        step_values = intrinsic(paths) * float(scale) - float(slippage) * float(scale) - float(fixed_fee)
        mean_by_day = np.mean(step_values, axis=0)
        best_mc_day = int(np.argmax(mean_by_day))
        window_value = float(mean_by_day[best_mc_day])
        hold_value = float(mean_by_day[-1])
        lsm = FinancialEngine.lsm_american_option(paths, K, r, typ, degree)
        lsm_value = float(lsm.get("price", 0.0) * float(scale))
        return {
            "hold_value": hold_value,
            "window_value": window_value,
            "lsm_value": lsm_value,
            "gain_vs_hold": lsm_value - hold_value,
            "best_mc_day": best_mc_day,
            "lsm_best_day": int(lsm.get("best_day_median", paths.shape[1]-1)),
            "early_prob": float(lsm.get("early_prob", 0.0)),
            "exercise_time": lsm.get("exercise_time", np.array([])),
        }

    # ── Busca preço histórico na data_inicio ──────────────────────────────
    @staticmethod
    def spot_at_date_info(prices_hist: list, data_inicio: date) -> dict:
        """
        Retorna o fechamento historicamente válido para a data de início.

        Regra quant conservadora:
        - NÃO usa preço futuro inexistente.
        - Se data_inicio for fim de semana/feriado, usa o último fechamento
          disponível ANTERIOR ou IGUAL à data de início.
        - Se data_inicio for posterior ao último histórico disponível, retorna
          NaN e sinaliza que o sistema deve usar spot atual apenas como proxy.

        Retorno:
        {
          "spot": float,
          "source": str,
          "asof_date": date|None,
          "status": "ok"|"future_start"|"before_history"|"empty_history"
        }
        """
        if not prices_hist:
            return {"spot": float("nan"), "source": "sem_historico",
                    "asof_date": None, "status": "empty_history"}

        rows = []
        for x in prices_hist:
            try:
                d = datetime.fromtimestamp(int(x["date"])).date()
                c = float(x["close"])
                if c > 0:
                    rows.append((d, c))
            except Exception:
                pass
        if not rows:
            return {"spot": float("nan"), "source": "historico_invalido",
                    "asof_date": None, "status": "empty_history"}

        rows.sort(key=lambda t: t[0])
        first_d, first_c = rows[0]
        last_d, last_c = rows[-1]

        if data_inicio > last_d:
            return {"spot": float("nan"),
                    "source": f"data_inicio_futura_sem_cotacao; ultimo_historico={last_d.isoformat()}",
                    "asof_date": last_d, "status": "future_start"}

        if data_inicio < first_d:
            return {"spot": first_c,
                    "source": f"data_inicio_antes_do_historico; usando_primeiro_fechamento={first_d.isoformat()}",
                    "asof_date": first_d, "status": "before_history"}

        # último fechamento <= data_inicio. Evita vazamento de preço posterior.
        prior = [(d, c) for d, c in rows if d <= data_inicio]
        d, c = prior[-1]
        source = "fechamento_exato_data_inicio" if d == data_inicio else "ultimo_fechamento_anterior_ou_igual_data_inicio"
        return {"spot": c, "source": f"{source}; asof={d.isoformat()}",
                "asof_date": d, "status": "ok"}

    @staticmethod
    def spot_at_date(prices_hist: list, data_inicio: date) -> float:
        """Compatibilidade: retorna apenas o spot historicamente válido."""
        return float(FinancialEngine.spot_at_date_info(prices_hist, data_inicio).get("spot", float("nan")))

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
                               seed: int = 42, *, paths: np.ndarray | None = None,
                               execution_id=None) -> dict:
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

        # 1. Consumir os caminhos já gerados pelo pipeline. Só simula aqui
        # quando a função é usada isoladamente (compatibilidade/headless).
        if paths is None:
            paths = FinancialEngine.monte_carlo(
                S0, mu, sigma, du_total, n_sims, seed, execution_id=execution_id
            )
        else:
            paths = np.asarray(paths, dtype=float)
            expected_shape = (int(n_sims), int(du_total) + 1)
            if paths.ndim != 2 or paths.shape != expected_shape:
                raise ValueError(
                    f"paths incompatível: recebido {paths.shape}; esperado {expected_shape}"
                )
            if not np.allclose(paths[:, 0], float(S0), rtol=0.0, atol=1e-12):
                raise ValueError("paths não corresponde ao S0 informado")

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

        # 4. Calcular quantis padronizados corretamente.
        # Em GBM, ln(S_T/S0) tem média (mu - 0.5*sigma²)T. Comparar a
        # distância bruta a zero com 1.28 mistura drift com dispersão e gera
        # falso negativo — especialmente no P90.
        drift_log = (mu - 0.5 * sigma**2) * T
        scale_log = sigma * np.sqrt(T)
        if scale_log > 0:
            z_p10 = (np.log(p10 / S0) - drift_log) / scale_log
            z_p90 = (np.log(p90 / S0) - drift_log) / scale_log
            dist_p10_std = abs(float(z_p10))
            dist_p90_std = abs(float(z_p90))
            raw_dist_p10_std = abs(float(np.log(p10 / S0) / scale_log))
            raw_dist_p90_std = abs(float(np.log(p90 / S0) / scale_log))
        else:
            dist_p10_std = dist_p90_std = 1.2815515655446004
            raw_dist_p10_std = raw_dist_p90_std = 1.2815515655446004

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

        # 7. Validação de coerência do gerador GBM. A tolerância considera
        # o erro amostral do quantil empírico; não depende do preço nominal do ativo.
        expected_dist = float(abs(norm.ppf(0.10)))
        phi_q = float(norm.pdf(expected_dist))
        quantile_se = float(np.sqrt(0.10 * 0.90 / max(int(n_sims), 1)) / phi_q)
        tolerance = max(0.08, 3.0 * quantile_se)
        p10_ok = abs(dist_p10_std - expected_dist) <= tolerance
        p90_ok = abs(dist_p90_std - expected_dist) <= tolerance

        coherence = {
            "p10_std_distance": round(dist_p10_std, 4),
            "p90_std_distance": round(dist_p90_std, 4),
            "raw_p10_std_distance": round(raw_dist_p10_std, 4),
            "raw_p90_std_distance": round(raw_dist_p90_std, 4),
            "expected_distance": round(expected_dist, 4),
            "tolerance": round(tolerance, 4),
            "quantile_se": round(quantile_se, 4),
            "p10_coherent": p10_ok,
            "p90_coherent": p90_ok,
            "overall_coherent": p10_ok and p90_ok,
            "skewness": round(skew_log, 4),
            "diagnosis": (
                "GBM coerente após centralização pelo drift"
                if p10_ok and p90_ok
                else "Distribuição simulada diverge do GBM configurado; revisar inputs/amostra"
            ),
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
