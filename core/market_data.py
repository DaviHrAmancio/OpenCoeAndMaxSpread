"""Cliente de dados de mercado. Mantém o nome BrapiClient por compatibilidade, mas usa Yahoo Finance/BCB."""

from datetime import datetime, timedelta
import requests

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
