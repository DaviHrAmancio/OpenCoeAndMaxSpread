"""Motor de Regime Quant / Markov Stress para o Open COE.

Este módulo não substitui Monte Carlo, Black-Scholes ou LSM. Ele adiciona uma
camada de leitura estatística do próprio ativo: o papel é classificado em
regimes usando retorno curto, tendência, volatilidade, drawdown e distância de
médias móveis. Em seguida, estima-se uma cadeia de Markov ponderada por recência
para responder: dado o regime atual do ativo, qual a chance de migrar para
stress, neutralidade, risk-on ou euforia no horizonte da estrutura?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class MarkovStateSpec:
    key: str
    label: str
    description: str


class MarkovRegimeEngine:
    """Cadeia de Markov discreta para regimes quantitativos do ativo.

    Estados:
    - Stress Agudo: queda curta forte, drawdown relevante, vol pressionada.
    - Risk-off:     papel fraco, abaixo das médias, tendência deteriorando.
    - Neutro:       sem assimetria estatística dominante.
    - Risk-on:      tendência positiva saudável.
    - Euforia:      ativo esticado, retorno forte demais contra média/vol.

    A matriz usa `decay ** idade`, em que idade=0 é a transição mais recente.
    Assim, D-1 e D-5 pesam mais que D-90/D-252, sem contaminar MC/BS/LSM.
    """

    STATES: tuple[MarkovStateSpec, ...] = (
        MarkovStateSpec("stress", "Stress Agudo", "choque curto + drawdown/vol"),
        MarkovStateSpec("risk_off", "Risk-off", "tendência fraca / pressão vendedora"),
        MarkovStateSpec("neutral", "Neutro", "sem direção dominante"),
        MarkovStateSpec("risk_on", "Risk-on", "tendência positiva saudável"),
        MarkovStateSpec("euphoria", "Euforia", "ativo esticado / assimetria ruim"),
    )
    STATE_LABELS: tuple[str, ...] = tuple(s.label for s in STATES)
    STATE_KEYS: tuple[str, ...] = tuple(s.key for s in STATES)

    @classmethod
    def state_index_from_key(cls, key: str | None) -> int | None:
        if key is None:
            return None
        normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        aliases = {
            "stress_agudo": "stress",
            "stress_macro": "stress",
            "guerra": "stress",
            "war": "stress",
            "crise": "stress",
            "balanco_negativo": "stress",
            "balanço_negativo": "stress",
            "riskoff": "risk_off",
            "risk_on": "risk_on",
            "riskon": "risk_on",
            "neutro": "neutral",
            "neutral": "neutral",
            "euforia": "euphoria",
            "esticado": "euphoria",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized in cls.STATE_KEYS:
            return cls.STATE_KEYS.index(normalized)
        return None

    @staticmethod
    def _clean_prices(prices: Iterable[float]) -> np.ndarray:
        arr = np.asarray(list(prices), dtype=float)
        arr = arr[np.isfinite(arr)]
        arr = arr[arr > 0]
        return arr

    @staticmethod
    def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=float)
        n = len(x)
        if n < window:
            return out
        # Vectorised via cumsum: Var = E[x²] - E[x]²  (ddof=1 correction applied)
        cs  = np.cumsum(x)
        cs2 = np.cumsum(x ** 2)
        sum_x  = cs[window - 1:]
        sum_x[1:] = cs[window:] - cs[:n - window]
        sum_x2 = cs2[window - 1:]
        sum_x2[1:] = cs2[window:] - cs2[:n - window]
        var = (sum_x2 - sum_x ** 2 / window) / (window - 1)
        var = np.maximum(var, 0.0)          # numerical guard against tiny negatives
        out[window - 1:] = np.sqrt(var)
        return out

    @staticmethod
    def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=float)
        if len(x) < window:
            return out
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[window - 1:] = (c[window:] - c[:-window]) / window
        return out

    @staticmethod
    def _rolling_max(x: np.ndarray, window: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=float)
        n = len(x)
        if n < window:
            return out
        from collections import deque
        dq: deque[int] = deque()    # stores indices; front = index of current max
        for i in range(n):
            # evict indices outside the window
            while dq and dq[0] < i - window + 1:
                dq.popleft()
            # evict indices whose values are smaller than x[i]
            while dq and x[dq[-1]] <= x[i]:
                dq.pop()
            dq.append(i)
            if i >= window - 1:
                out[i] = x[dq[0]]
        return out

    @staticmethod
    def _robust_z(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        med = np.nanmedian(arr)
        mad = np.nanmedian(np.abs(arr - med))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < 1e-10:
            scale = np.nanstd(arr)
        if not np.isfinite(scale) or scale < 1e-10:
            scale = 1.0
        return (arr - med) / scale

    @staticmethod
    def _safe_pctile(arr: np.ndarray, pct: float, default: float = 0.0) -> float:
        finite = np.asarray(arr, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == 0:
            return float(default)
        return float(np.percentile(finite, pct))

    @classmethod
    def _build_feature_frame(cls, prices: np.ndarray) -> dict[str, np.ndarray]:
        """Cria features cronológicas alinhadas aos retornos D-1.

        Para cada índice de retorno t, a data implícita é o preço prices[t+1].
        """
        returns = np.diff(prices) / prices[:-1]
        n = len(returns)
        px_end = prices[1:]

        r1 = returns.copy()
        r5 = np.full(n, np.nan, dtype=float)
        r20 = np.full(n, np.nan, dtype=float)
        r60 = np.full(n, np.nan, dtype=float)
        for i in range(n):
            end_idx = i + 1  # índice em prices
            if end_idx >= 5:
                r5[i] = prices[end_idx] / prices[end_idx - 5] - 1.0
            if end_idx >= 20:
                r20[i] = prices[end_idx] / prices[end_idx - 20] - 1.0
            if end_idx >= 60:
                r60[i] = prices[end_idx] / prices[end_idx - 60] - 1.0

        vol5 = cls._rolling_std(returns, 5) * np.sqrt(252)
        vol20 = cls._rolling_std(returns, 20) * np.sqrt(252)
        vol60 = cls._rolling_std(returns, 60) * np.sqrt(252)

        ma20_px = cls._rolling_mean(prices, 20)[1:]
        ma60_px = cls._rolling_mean(prices, 60)[1:]
        dist_ma20 = px_end / ma20_px - 1.0
        dist_ma60 = px_end / ma60_px - 1.0

        rollmax20 = cls._rolling_max(prices, 20)[1:]
        rollmax60 = cls._rolling_max(prices, 60)[1:]
        dd20 = px_end / rollmax20 - 1.0
        dd60 = px_end / rollmax60 - 1.0

        # Vol ratio: vol curta contra regime médio. Valores altos penalizam regime.
        vol_ratio = vol20 / np.where(np.isfinite(vol60) & (vol60 > 1e-12), vol60, np.nan)

        return {
            "returns": returns,
            "r1": r1,
            "r5": r5,
            "r20": r20,
            "r60": r60,
            "vol5": vol5,
            "vol20": vol20,
            "vol60": vol60,
            "vol_ratio": vol_ratio,
            "dist_ma20": dist_ma20,
            "dist_ma60": dist_ma60,
            "dd20": dd20,
            "dd60": dd60,
            "px_end": px_end,
        }

    @classmethod
    def _score_regime(cls, f: dict[str, np.ndarray]) -> np.ndarray:
        """Score contínuo de regime; positivo = melhor, negativo = stress."""
        r1z = cls._robust_z(f["r1"])
        r5z = cls._robust_z(f["r5"])
        r20z = cls._robust_z(f["r20"])
        r60z = cls._robust_z(f["r60"])
        ma20z = cls._robust_z(f["dist_ma20"])
        ma60z = cls._robust_z(f["dist_ma60"])
        dd20z = cls._robust_z(f["dd20"])
        dd60z = cls._robust_z(f["dd60"])
        volz = cls._robust_z(f["vol20"])
        volrz = cls._robust_z(f["vol_ratio"])

        score = (
            0.23 * r1z +
            0.22 * r5z +
            0.18 * r20z +
            0.09 * r60z +
            0.10 * ma20z +
            0.07 * ma60z +
            0.16 * dd20z +
            0.08 * dd60z -
            0.13 * volz -
            0.08 * volrz
        )
        score = np.where(np.isfinite(score), score, np.nan)
        return score

    @classmethod
    def _classify_regimes(cls, f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Classifica cada ponto histórico em um dos cinco regimes."""
        score = cls._score_regime(f)
        valid = np.isfinite(score)
        if valid.sum() < 30:
            # fallback curto: classifica só por retorno diário, ainda sem quebrar a aba
            ret = f["returns"]
            q10 = cls._safe_pctile(ret, 10, -0.02)
            q30 = cls._safe_pctile(ret, 30, -0.005)
            q70 = cls._safe_pctile(ret, 70, 0.005)
            q90 = cls._safe_pctile(ret, 90, 0.02)
            states = np.full(len(ret), 2, dtype=int)
            states[ret <= q10] = 0
            states[(ret > q10) & (ret <= q30)] = 1
            states[(ret >= q70) & (ret < q90)] = 3
            states[ret >= q90] = 4
            thresholds = {"q10": q10, "q30": q30, "q70": q70, "q90": q90, "mode": "fallback_return"}
            return states, score, thresholds

        q10 = cls._safe_pctile(score[valid], 10)
        q30 = cls._safe_pctile(score[valid], 30)
        q70 = cls._safe_pctile(score[valid], 70)
        q90 = cls._safe_pctile(score[valid], 90)
        states = np.full(len(score), 2, dtype=int)
        states[score <= q10] = 0
        states[(score > q10) & (score <= q30)] = 1
        states[(score >= q70) & (score < q90)] = 3
        states[score >= q90] = 4

        # Regras de override: choque curto/vol/drawdown devem marcar stress mesmo que
        # a tendência de 60 dias ainda pareça boa.
        r1_p05 = cls._safe_pctile(f["r1"], 5, -0.03)
        r5_p10 = cls._safe_pctile(f["r5"], 10, -0.05)
        dd20_p10 = cls._safe_pctile(f["dd20"], 10, -0.08)
        dd60_p10 = cls._safe_pctile(f["dd60"], 10, -0.12)
        vol20_p80 = cls._safe_pctile(f["vol20"], 80, 0.35)
        dist20_p10 = cls._safe_pctile(f["dist_ma20"], 10, -0.05)

        acute_stress = (
            ((f["r1"] <= r1_p05) & (f["dd20"] <= dd20_p10)) |
            ((f["r5"] <= r5_p10) & (f["vol20"] >= vol20_p80) & (f["dist_ma20"] <= dist20_p10)) |
            ((f["dd60"] <= dd60_p10) & (f["r20"] < 0))
        )
        states[np.isfinite(score) & acute_stress] = 0

        # Pressão persistente sem pânico: não deve parecer neutro se o papel
        # segue em drawdown relevante/abaixo das médias.
        dd20_p20 = cls._safe_pctile(f["dd20"], 20, -0.05)
        dd60_p20 = cls._safe_pctile(f["dd60"], 20, -0.08)
        dist20_p20 = cls._safe_pctile(f["dist_ma20"], 20, -0.03)
        pressure_riskoff = (
            ((f["dd20"] <= dd20_p20) | (f["dist_ma20"] <= dist20_p20)) &
            ((f["r20"] < 0) | (f["dd60"] <= dd60_p20))
        )
        mask_pressure = np.isfinite(score) & pressure_riskoff & (states > 1)
        states[mask_pressure] = 1

        # Euforia só é positiva se também estiver esticada contra média.
        dist20_p90 = cls._safe_pctile(f["dist_ma20"], 90, 0.06)
        r20_p90 = cls._safe_pctile(f["r20"], 90, 0.12)
        # Limiar de drawdown dinâmico: 70º percentil do dd20 (tipicamente próximo de 0
        # para ativos em tendência) evita que volatilidade intrínseca do papel impeça
        # a classificação de euforia — substitui a constante fixa -0.01.
        dd20_p70_euf = cls._safe_pctile(f["dd20"], 70, -0.01)
        euphoria = (f["r20"] >= r20_p90) & (f["dist_ma20"] >= dist20_p90) & (f["dd20"] >= dd20_p70_euf)
        states[np.isfinite(score) & euphoria] = 4

        thresholds = {
            "q10": q10, "q30": q30, "q70": q70, "q90": q90,
            "r1_p05": r1_p05, "r5_p10": r5_p10,
            "dd20_p10": dd20_p10, "dd60_p10": dd60_p10,
            "vol20_p80": vol20_p80, "dist20_p10": dist20_p10,
            "mode": "quant_features",
        }
        return states, score, thresholds

    @staticmethod
    def _normalize_rows(mat: np.ndarray) -> np.ndarray:
        row_sum = mat.sum(axis=1, keepdims=True)
        zero_rows = row_sum.squeeze() <= 0
        if np.any(zero_rows):
            mat[zero_rows, :] = 1.0
            row_sum = mat.sum(axis=1, keepdims=True)
        return mat / row_sum

    @staticmethod
    def _last_finite(arr: np.ndarray, default: float = 0.0) -> float:
        finite = np.asarray(arr, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == 0:
            return float(default)
        return float(finite[-1])

    @classmethod
    def _snapshot(cls, f: dict[str, np.ndarray], score: np.ndarray) -> dict[str, float]:
        return {
            "r1": cls._last_finite(f["r1"]),
            "r5": cls._last_finite(f["r5"]),
            "r20": cls._last_finite(f["r20"]),
            "r60": cls._last_finite(f["r60"]),
            "vol5": cls._last_finite(f["vol5"]),
            "vol20": cls._last_finite(f["vol20"]),
            "vol60": cls._last_finite(f["vol60"]),
            "vol_ratio": cls._last_finite(f["vol_ratio"], 1.0),
            "dist_ma20": cls._last_finite(f["dist_ma20"]),
            "dist_ma60": cls._last_finite(f["dist_ma60"]),
            "dd20": cls._last_finite(f["dd20"]),
            "dd60": cls._last_finite(f["dd60"]),
            "score": cls._last_finite(score),
        }

    @classmethod
    def run(
        cls,
        prices: Iterable[float],
        spot: float | None = None,
        horizon_days: int = 63,
        lookback_days: int = 252,
        decay: float = 0.97,
        n_sims: int = 5000,
        seed: int = 42,
        current_state: str | None = None,
        shock_return: float | None = None,
        smoothing: float = 0.03,
    ) -> dict[str, Any]:
        """Executa projeção Markov por regime quantitativo do ativo.

        Parameters
        ----------
        prices:
            Série histórica de preços em ordem cronológica.
        spot:
            Preço inicial da projeção. Se omitido, usa o último preço histórico.
        horizon_days:
            Horizonte em dias úteis.
        lookback_days:
            Janela histórica usada na estimação de estados e transições.
        decay:
            Fator de decaimento exponencial de recência. 0.97 significa que uma
            transição de 90 pregões atrás recebe ~6,4% do peso de D-1.
        current_state:
            Estado inicial forçado: stress, risk_off, neutral, risk_on, euphoria.
        shock_return:
            Choque manual de D0 em decimal. Ex.: -0.035 para -3,5%. Só define
            estado inicial se current_state não foi forçado.
        smoothing:
            Pseudocontagem por célula para evitar matriz degenerada.
        """
        prices_arr = cls._clean_prices(prices)
        if len(prices_arr) < 65:
            raise ValueError("Histórico insuficiente para Regime Quant. Carregue pelo menos 65 pregões do ativo.")

        horizon_days = int(max(1, min(int(horizon_days), 1260)))
        lookback_days = int(max(65, min(int(lookback_days), len(prices_arr) - 1)))
        decay = float(decay)
        if not (0.50 <= decay <= 1.00):
            raise ValueError("Decaimento precisa estar entre 0.50 e 1.00.")
        n_sims = int(max(500, min(int(n_sims), 50_000)))
        smoothing = float(max(1e-6, smoothing))

        # Usa lookback + folga de 60 pregões para calcular D-60/MM60 corretamente.
        history_needed = min(len(prices_arr), lookback_days + 61)
        px = prices_arr[-history_needed:]
        f_full = cls._build_feature_frame(px)
        states_full, score_full, thresholds = cls._classify_regimes(f_full)

        # Corta exatamente a janela usada na matriz/transição.
        returns_full = f_full["returns"]
        if len(returns_full) > lookback_days:
            sl = slice(len(returns_full) - lookback_days, None)
            returns = returns_full[sl]
            states = states_full[sl]
            score = score_full[sl]
            f = {k: (v[sl] if isinstance(v, np.ndarray) and len(v) == len(returns_full) else v) for k, v in f_full.items()}
        else:
            returns = returns_full
            states = states_full
            score = score_full
            f = f_full

        n_states = len(cls.STATES)
        counts = np.full((n_states, n_states), smoothing, dtype=float)
        n_transitions = max(0, len(states) - 1)
        for t in range(n_transitions):
            age = (n_transitions - 1) - t
            w = decay ** age
            counts[int(states[t]), int(states[t + 1])] += w
        transition_matrix = cls._normalize_rows(counts.copy())

        # Amostragem empírica de retornos condicionada ao regime.
        idx_by_state: list[np.ndarray] = []
        weights_by_state: list[np.ndarray] = []
        for s in range(n_states):
            idx = np.where(states == s)[0]
            if len(idx) == 0:
                idx = np.arange(len(returns))
            ages = (len(returns) - 1) - idx
            weights = decay ** ages
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(idx)) / len(idx)
            idx_by_state.append(idx)
            weights_by_state.append(weights)

        forced_idx = cls.state_index_from_key(current_state)
        if forced_idx is not None:
            initial_state = forced_idx
            initial_source = "forçado pelo operador"
        elif shock_return is not None and abs(float(shock_return)) > 1e-12:
            # Choque D0 é avaliado contra a distribuição histórica de r1.
            shock = float(shock_return)
            r1_p10 = cls._safe_pctile(f["r1"], 10, -0.02)
            r1_p30 = cls._safe_pctile(f["r1"], 30, -0.005)
            r1_p70 = cls._safe_pctile(f["r1"], 70, 0.005)
            r1_p90 = cls._safe_pctile(f["r1"], 90, 0.02)
            if shock <= r1_p10:
                initial_state = 0
            elif shock <= r1_p30:
                initial_state = 1
            elif shock >= r1_p90:
                initial_state = 4
            elif shock >= r1_p70:
                initial_state = 3
            else:
                initial_state = 2
            initial_source = "choque D0 manual"
        else:
            initial_state = int(states[-1])
            initial_source = "regime automático do ativo"

        initial_dist = np.zeros(n_states, dtype=float)
        initial_dist[initial_state] = 1.0
        horizon_probs = initial_dist @ np.linalg.matrix_power(transition_matrix, horizon_days)

        rng = np.random.default_rng(int(seed))
        s0 = float(spot if spot is not None and spot > 0 else prices_arr[-1])
        # Floor absoluto: preço nunca cai abaixo de 0.5% de S0 em nenhum passo.
        # Evita que caminhos em stress prolongado derivem para valores irreais em
        # horizontes longos (>90 DU), sem alterar a distribuição em cenários normais.
        price_floor_abs = s0 * 0.005
        finals = np.empty(n_sims, dtype=float)
        final_states = np.empty(n_sims, dtype=int)
        path_store_n = min(n_sims, 10_000)
        # Amostra aleatória de índices para o cone — evita viés de seleção quando
        # n_sims > 10k (os primeiros caminhos são sempre iniciados do mesmo estado).
        path_store_idx = set(
            rng.choice(n_sims, size=path_store_n, replace=False).tolist()
            if n_sims > path_store_n else range(n_sims)
        )
        path_store = np.empty((path_store_n, horizon_days + 1), dtype=float)
        _path_store_map: dict[int, int] = {sim_i: store_i for store_i, sim_i in enumerate(sorted(path_store_idx))}
        state_final_counts = np.zeros(n_states, dtype=int)

        # Metricas de persistencia EXCLUINDO D0.
        # Se D0 ja for Stress, contar D0 tornaria P(stress no caminho)=100%
        # por definicao. Para mesa isso e uma tautologia, nao uma metrica.
        stress_after_d0 = 0
        riskoff_after_d0 = 0
        stress_days_total = 0
        riskoff_days_total = 0
        stress_exit_days: list[int] = []

        transition_cdf = np.cumsum(transition_matrix, axis=1)
        for i in range(n_sims):
            state = initial_state
            price = s0
            saw_stress_after = False
            saw_riskoff_after = False
            stress_days = 0
            riskoff_days = 0
            exit_day = None
            _store_i = _path_store_map.get(i)
            if _store_i is not None:
                path_store[_store_i, 0] = price
            for d in range(1, horizon_days + 1):
                u = rng.random()
                state = int(np.searchsorted(transition_cdf[state], u, side="right"))
                state = min(state, n_states - 1)
                ridx_pool = idx_by_state[state]
                rweights = weights_by_state[state]
                r_idx = int(rng.choice(ridx_pool, p=rweights))
                ret = float(returns[r_idx])
                price = max(price_floor_abs, price * (1.0 + ret))

                is_stress = state == 0
                is_riskoff = state in (0, 1)
                saw_stress_after = saw_stress_after or is_stress
                saw_riskoff_after = saw_riskoff_after or is_riskoff
                stress_days += int(is_stress)
                riskoff_days += int(is_riskoff)
                if initial_state == 0 and exit_day is None and not is_stress:
                    exit_day = d

                if _store_i is not None:
                    path_store[_store_i, d] = price
            finals[i] = price
            final_states[i] = state
            state_final_counts[state] += 1
            stress_after_d0 += int(saw_stress_after)
            riskoff_after_d0 += int(saw_riskoff_after)
            stress_days_total += stress_days
            riskoff_days_total += riskoff_days
            if initial_state == 0:
                stress_exit_days.append(exit_day if exit_day is not None else horizon_days)

        path_percentiles = {
            "p05": np.percentile(path_store, 5, axis=0),
            "p10": np.percentile(path_store, 10, axis=0),
            "p50": np.percentile(path_store, 50, axis=0),
            "p90": np.percentile(path_store, 90, axis=0),
            "p95": np.percentile(path_store, 95, axis=0),
        }

        snapshot = cls._snapshot(f, score)
        regime_counts_abs = np.bincount(states, minlength=n_states)
        regime_counts = regime_counts_abs / max(1, len(states))
        transition_obs_by_state = np.bincount(states[:-1], minlength=n_states) if len(states) > 1 else np.zeros(n_states, dtype=int)
        transition_weight_by_state = np.maximum(counts.sum(axis=1) - smoothing * n_states, 0.0)

        price_by_final_state: dict[str, dict[str, float | int | None]] = {}
        for s_idx, spec in enumerate(cls.STATES):
            vals = finals[final_states == s_idx]
            if len(vals):
                price_by_final_state[spec.label] = {
                    "n": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "p05": float(np.percentile(vals, 5)),
                    "p50": float(np.percentile(vals, 50)),
                    "p95": float(np.percentile(vals, 95)),
                }
            else:
                price_by_final_state[spec.label] = {"n": 0, "mean": None, "p05": None, "p50": None, "p95": None}

        avg_stress_days = stress_days_total / max(1, n_sims)
        avg_riskoff_days = riskoff_days_total / max(1, n_sims)
        avg_stress_exit_day = float(np.mean(stress_exit_days)) if stress_exit_days else None

        return {
            "state_labels": cls.STATE_LABELS,
            "state_keys": cls.STATE_KEYS,
            "state_descriptions": tuple(s.description for s in cls.STATES),
            "initial_state": initial_state,
            "initial_state_label": cls.STATE_LABELS[initial_state],
            "initial_source": initial_source,
            "transition_matrix": transition_matrix,
            "weighted_counts": counts,
            # Probabilidade analítica via matrix_power (determinística, sem ruído de
            # semente). Pode divergir levemente de final_state_probs_sim por causa da
            # amostragem empírica de retornos e da aleatoriedade da simulação.
            "horizon_probs": horizon_probs,
            "final_state_probs_sim": state_final_counts / max(1, n_sims),
            "final_states": final_states,
            "final_prices": finals,
            "price_by_final_state": price_by_final_state,
            "path_percentiles": path_percentiles,
            "spot": s0,
            "last_historical_price": float(prices_arr[-1]),
            "horizon_days": horizon_days,
            "lookback_days": lookback_days,
            "decay": decay,
            "n_sims": n_sims,
            "last_return": float(returns[-1]),
            "historical_returns": returns,
            "historical_states": states,
            "regime_score": score,
            "regime_thresholds": thresholds,
            "feature_snapshot": snapshot,
            "regime_frequency": regime_counts,
            "regime_counts_abs": regime_counts_abs,
            "transition_obs_by_state": transition_obs_by_state,
            "transition_weight_by_state": transition_weight_by_state,
            "prob_stress_path": stress_after_d0 / max(1, n_sims),
            "prob_riskoff_or_stress_path": riskoff_after_d0 / max(1, n_sims),
            "metrics": {
                "expected_price": float(np.mean(finals)),
                "expected_return": float(np.mean(finals / s0 - 1.0)),
                "p05": float(np.percentile(finals, 5)),
                "p10": float(np.percentile(finals, 10)),
                "p50": float(np.percentile(finals, 50)),
                "p90": float(np.percentile(finals, 90)),
                "p95": float(np.percentile(finals, 95)),
                "prob_up": float(np.mean(finals > s0)),
                "prob_stress_final": float(horizon_probs[0]),
                "prob_riskoff_or_stress_final": float(horizon_probs[0] + horizon_probs[1]),
                "prob_stress_after_d0": stress_after_d0 / max(1, n_sims),
                "prob_riskoff_or_stress_after_d0": riskoff_after_d0 / max(1, n_sims),
                "avg_stress_days": float(avg_stress_days),
                "avg_riskoff_or_stress_days": float(avg_riskoff_days),
                "avg_stress_share": float(avg_stress_days / max(1, horizon_days)),
                "avg_riskoff_or_stress_share": float(avg_riskoff_days / max(1, horizon_days)),
                "avg_stress_exit_day": avg_stress_exit_day,
            },
        }
