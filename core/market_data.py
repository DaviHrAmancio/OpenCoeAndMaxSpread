"""Cliente de dados de mercado. Mantém o nome BrapiClient por compatibilidade, mas usa Yahoo Finance/BCB."""

from datetime import datetime, timedelta
from threading import Lock, RLock
from time import monotonic
import requests

from core.execution_guard import DuplicateEventGuard


class MarketDataUnavailableError(RuntimeError):
    """Dados obrigatórios do BCB não puderam ser obtidos."""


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

    # Cache em memória: reinicia a cada processo/sessão e expira em 20 min.
    CACHE_TTL_SECONDS = 20 * 60
    ERROR_TTL_SECONDS = 30
    _cache_lock = RLock()
    _fetch_locks = {"cdi": Lock(), "ipca": Lock()}
    _cache: dict[str, tuple[float, object]] = {}
    _error_cache: dict[str, tuple[float, Exception]] = {}
    _http_guard = DuplicateEventGuard(dedupe_window_seconds=2.0)

    # Timestamps exibidos na UI.
    _cdi_timestamp: str = ""
    _ipca_timestamp: str = ""

    @classmethod
    def reset_cache(cls) -> None:
        """Limpa cache e erros; usado por testes e retry explícito."""
        with cls._cache_lock:
            cls._cache.clear()
            cls._error_cache.clear()
            cls._cdi_timestamp = ""
            cls._ipca_timestamp = ""
        cls._http_guard.reset()

    @classmethod
    def _cache_get(cls, key: str):
        now = monotonic()
        with cls._cache_lock:
            item = cls._cache.get(key)
            if item is not None:
                expires_at, value = item
                if now < expires_at:
                    print(f"[MARKET CACHE HIT] {key}")
                    return value
                cls._cache.pop(key, None)
            err_item = cls._error_cache.get(key)
            if err_item is not None:
                expires_at, error = err_item
                if now < expires_at:
                    print(f"[MARKET ERROR CACHE HIT] {key}: {error}")
                    raise error
                cls._error_cache.pop(key, None)
        return None

    @classmethod
    def _cache_set(cls, key: str, value) -> None:
        with cls._cache_lock:
            cls._cache[key] = (monotonic() + cls.CACHE_TTL_SECONDS, value)
            cls._error_cache.pop(key, None)
        print(f"[MARKET CACHE SET] {key} ttl={cls.CACHE_TTL_SECONDS}s")

    @classmethod
    def _cache_error(cls, key: str, error: Exception) -> None:
        with cls._cache_lock:
            cls._error_cache[key] = (monotonic() + cls.ERROR_TTL_SECONDS, error)

    def _get_bcb_last(self, serie: str, description: str) -> tuple[float, str]:
        url = (
            f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{serie}"
            f"/dados/ultimos/1?formato=json"
        )
        if not self._http_guard.allow("bcb_http", url):
            raise RuntimeError(f"Chamada HTTP duplicada bloqueada para série {serie}")
        print(f"[BCB REQUEST] série {serie} ({description})")
        response = requests.get(url, timeout=10, headers=self.HEADERS)
        response.raise_for_status()
        items = response.json()
        if not items or "valor" not in items[0]:
            raise ValueError(f"BCB série {serie} retornou payload vazio/inválido")
        return float(items[0]["valor"]), str(items[0].get("data", "data não informada"))

    def get_cdi_diario(self, *, force_refresh: bool = False) -> float:
        """Retorna o CDI anual da série BCB SGS 4389, sem fallback silencioso."""
        if not force_refresh:
            cached = self._cache_get("cdi_4389")
            if cached is not None:
                return float(cached)

        with self._fetch_locks["cdi"]:
            if not force_refresh:
                cached = self._cache_get("cdi_4389")
                if cached is not None:
                    return float(cached)
            try:
                raw, data_ref = self._get_bcb_last("4389", "CDI anualizado")
                taxa_aa = raw / 100.0
                if not 0.01 <= taxa_aa <= 0.30:
                    raise ValueError(
                        f"CDI fora do intervalo de sanidade: {taxa_aa*100:.4f}% a.a."
                    )
                BrapiClient._cdi_timestamp = data_ref
                self._cache_set("cdi_4389", taxa_aa)
                print(
                    f"[CDI OK] série 4389: {taxa_aa*100:.2f}% a.a. "
                    f"(referência {data_ref})"
                )
                return taxa_aa
            except Exception as ex:
                error = MarketDataUnavailableError(
                    "Não foi possível obter CDI atual — verifique conexão. "
                    f"Detalhe: {ex}"
                )
                self._cache_error("cdi_4389", error)
                print(f"[CDI ERROR] {error}")
                raise error from ex

    def get_ipca_mensal(self, *, force_refresh: bool = False) -> tuple[float, float]:
        """Retorna IPCA mensal (433) e acumulado 12m (13522), ambos atuais."""
        if not force_refresh:
            cached = self._cache_get("ipca_433_13522")
            if cached is not None:
                return tuple(cached)

        with self._fetch_locks["ipca"]:
            if not force_refresh:
                cached = self._cache_get("ipca_433_13522")
                if cached is not None:
                    return tuple(cached)
            try:
                raw_m, data_m = self._get_bcb_last("433", "IPCA mensal")
                raw_aa, data_aa = self._get_bcb_last("13522", "IPCA acumulado 12 meses")
                ipca_mensal = raw_m / 100.0
                ipca_aa = raw_aa / 100.0
                if not 0.0 <= ipca_mensal <= 0.05:
                    raise ValueError(f"IPCA mensal fora do range: {raw_m:.4f}%")
                if not 0.0 <= ipca_aa <= 0.30:
                    raise ValueError(f"IPCA 12m fora do range: {raw_aa:.4f}%")
                BrapiClient._ipca_timestamp = f"mensal {data_m}; 12m {data_aa}"
                result = (ipca_mensal, ipca_aa)
                self._cache_set("ipca_433_13522", result)
                print(
                    f"[IPCA OK] 433={ipca_mensal*100:.4f}% a.m. ({data_m}) | "
                    f"13522={ipca_aa*100:.2f}% a.a. ({data_aa})"
                )
                return result
            except Exception as ex:
                error = MarketDataUnavailableError(
                    "Não foi possível obter IPCA atual — verifique conexão. "
                    f"Detalhe: {ex}"
                )
                self._cache_error("ipca_433_13522", error)
                print(f"[IPCA ERROR] {error}")
                raise error from ex

    def get_ipca_projecao(self, du_periodo: int) -> float:
        """Acumula o IPCA mensal atual no período, sem fallback hardcoded."""
        ipca_mensal, _ = self.get_ipca_mensal()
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
