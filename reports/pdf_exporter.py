"""Exportacao PDF institucional para o COE / POF.

Este modulo substitui o antigo PDF textual por um relatorio quantitativo
institucional, com tema dark, dashboard executivo, graficos, manual de
interpretacao e glossario tecnico.

A classe foi desenhada para receber o AppState atual, preservando os calculos
existentes do sistema e evitando alteracoes agressivas na UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Any, Iterable
import math
import tempfile

import numpy as np

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
        TableStyle, PageBreak, Image as RLImage, KeepTogether
    )
    from reportlab.pdfbase.pdfmetrics import stringWidth
    REPORTLAB_OK = True
except Exception:  # pragma: no cover
    REPORTLAB_OK = False

try:
    from matplotlib.figure import Figure
    import matplotlib.gridspec as gridspec
except Exception:  # pragma: no cover
    Figure = None
    gridspec = None

from core.financial_engine import FinancialEngine
from core.markov_engine import MarkovRegimeEngine
try:
    from config.settings import STRUCTURER_NAME
except Exception:
    STRUCTURER_NAME = "Davi Henrique de Souza Amâncio"
try:
    from ui.theme import P
except Exception:
    # Fallback para permitir exportação PDF/headless sem carregar customtkinter.
    P = {
        "bg": "#080B12", "panel": "#0F1320", "card": "#141828",
        "card2": "#1A1F30", "border": "#1E2540", "accent": "#00C8F8",
        "accent2": "#7C5CFC", "accent3": "#F97316", "green": "#22C55E",
        "red": "#EF4444", "yellow": "#F59E0B", "text": "#E2E8F0",
        "muted": "#64748B", "chart_bg": "#0A0D17", "success": "#10B981",
        "warning": "#FBBF24",
    }


@dataclass
class PDFExportConfig:
    output_dir: Path | str = Path("exports")
    filename_prefix: str = "relatorio_institucional_coe_pof"
    version: str = "v3.1"
    author: str = "COE / POF"
    structurer_name: str = STRUCTURER_NAME
    dpi: int = 220

    def __post_init__(self):
        # Aceita tanto Path quanto string vindo da UI/filedialog.
        # Corrige erro: "str object has no attribute mkdir".
        self.output_dir = Path(self.output_dir)


class NumberFormatter:
    @staticmethod
    def brl(v: float | int | None, default: str = "-") -> str:
        try:
            if v is None or not np.isfinite(float(v)):
                return default
            return f"R$ {float(v):,.2f}"
        except Exception:
            return default

    @staticmethod
    def pct(v: float | int | None, digits: int = 2, default: str = "-") -> str:
        try:
            if v is None or not np.isfinite(float(v)):
                return default
            return f"{float(v)*100:.{digits}f}%"
        except Exception:
            return default

    @staticmethod
    def num(v: float | int | None, digits: int = 2, default: str = "-") -> str:
        try:
            if v is None or not np.isfinite(float(v)):
                return default
            return f"{float(v):,.{digits}f}"
        except Exception:
            return default


class InstitutionalPDFExporter:
    """Gera relatorio institucional quantitativo em PDF.

    Parametros principais
    ---------------------
    app_state:
        Instancia de AppState do sistema.
    financial_engine:
        Classe/instancia com motores quantitativos existentes.
    market_client:
        Cliente de dados, usado apenas para IPCA quando disponivel.
    resumo_texto:
        Texto do resumo executivo gerado pela aba atual. Ele e incluido como
        anexo auditavel no final do PDF para preservar a rastreabilidade.
    """

    def __init__(
        self,
        app_state: Any,
        financial_engine: Any = FinancialEngine,
        market_client: Any | None = None,
        resumo_texto: str = "",
        config: PDFExportConfig | None = None,
    ):
        if not REPORTLAB_OK:
            raise RuntimeError("ReportLab nao esta instalado. Instale com: pip install reportlab")
        self.s = app_state
        self.eng = financial_engine
        self.market_client = market_client
        self.resumo_texto = resumo_texto or getattr(app_state, "resumo_texto", "") or ""
        self.config = config or PDFExportConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.tmpdir = Path(tempfile.mkdtemp(prefix="coe_pof_pdf_"))
        self.fmt = NumberFormatter()
        self.styles = self._build_styles()
        self.chart_paths: list[Path] = []
        self.section_counter = 0

    # ------------------------------------------------------------------
    # API publica
    # ------------------------------------------------------------------
    def _refresh_pdf_quant_state(self) -> None:
        """Recalcula, em modo headless, a curva de vol antes de exportar.

        O PDF não pode depender da ordem em que o usuário clicou nas abas.
        Sempre que exportar, recalculamos os nós MC de Lagrange/smile/skew/
        convexidade com o S0, vol, taxa e DU oficiais da operação. Assim as
        tabelas e plots da curva de vol no PDF ficam coerentes com os demais
        cálculos já atualizados.
        """
        try:
            S0 = self._spot_ini() or self._spot_atual() or 0
            mu = float(getattr(self.s, "taxa_prefixada", 0) or getattr(self.s, "cdi_aa", 0) or 0)
            sigma = float(getattr(self.s, "vol_ewma", 0) or getattr(self.s, "lag_vol_atm", 0) or 0.25)
            du = max(int(self._du()), 1)
            full = self.eng.lagrange_from_mc_full(S0, mu, sigma, du, n_sims=5000, seed=42)
            if not full:
                return
            self._pdf_lagrange_nodes_k = np.array(full.get("nodes_k"), dtype=float)
            self._pdf_lagrange_nodes_v = np.array(full.get("nodes_v"), dtype=float)
            self._pdf_lagrange_all_k = np.array(full.get("all_k", self._pdf_lagrange_nodes_k), dtype=float)
            self._pdf_lagrange_all_v = np.array(full.get("all_v", self._pdf_lagrange_nodes_v), dtype=float)
            self._pdf_lagrange_skew_otm = float(full.get("skew_otm", 0) or 0)
            self._pdf_lagrange_skew_itm = float(full.get("skew_itm", 0) or 0)
            # Atualiza state para anexo/resumo e demais métodos que leem esses campos.
            self.s.lagrange_auto_ready = True
            self.s.lagrange_auto_nodes_k = self._pdf_lagrange_nodes_k
            self.s.lagrange_auto_nodes_v = self._pdf_lagrange_nodes_v
            self.s.lagrange_auto_all_k = self._pdf_lagrange_all_k
            self.s.lagrange_auto_all_v = self._pdf_lagrange_all_v
            self.s.lagrange_skew_otm_auto = self._pdf_lagrange_skew_otm
            self.s.lagrange_skew_itm_auto = self._pdf_lagrange_skew_itm
            self.s.lag_vol_atm = sigma
            self.s.lag_skew_otm = self._pdf_lagrange_skew_otm
            self.s.lag_skew_itm = self._pdf_lagrange_skew_itm
            self.s.lagrange_fonte = "PDF refresh: Monte Carlo oficial da operação"
        except Exception as ex:
            # Não bloqueia exportação; apenas deixa fallback manual.
            print(f"⚠️ PDF refresh curva vol falhou: {ex}")

    def export(self, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._refresh_pdf_quant_state()
        self._refresh_markov_quant_state()

        doc = BaseDocTemplate(
            str(output_path),
            pagesize=A4,
            leftMargin=1.2 * cm,
            rightMargin=1.2 * cm,
            topMargin=1.45 * cm,
            bottomMargin=1.25 * cm,
            title="Relatorio Institucional Quantitativo COE / POF",
            author=self.config.author,
        )
        frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
        template = PageTemplate(id="dark", frames=[frame], onPage=self._draw_page_background)
        doc.addPageTemplates([template])

        story = []
        story += self._cover()
        story += self._toc_visual()
        story += self._dashboard_executivo()
        story += self._identificacao_operacao()
        story += self._alocacao_caixa()
        story += self._estrutura_opcoes()
        story += self._black_scholes_section()
        story += self._monte_carlo_section()
        story += self._markov_regime_section()
        story += self._lsm_section()
        story += self._americana_section()
        story += self._volatilidade_section()
        story += self._smile_lagrange_section()
        story += self._breakeven_payoff_section()
        story += self._comparativos_section()
        story += self._diagnostico_quantitativo()
        story += self._auditoria_tecnica()
        story += self._manual_interpretacao()
        story += self._glossario_tecnico()
        story += self._conclusao_executiva()
        story += self._anexo_resumo_auditavel()

        doc.build(story)
        return output_path

    def export_manual(self, output_path: str | Path) -> Path:
        """Gera PDF separado apenas com manual operacional e glossario."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = BaseDocTemplate(
            str(output_path), pagesize=A4,
            leftMargin=1.2*cm, rightMargin=1.2*cm,
            topMargin=1.45*cm, bottomMargin=1.25*cm,
            title="Manual de Interpretacao COE / POF",
            author=self.config.author,
        )
        frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
        doc.addPageTemplates([PageTemplate(id="dark", frames=[frame], onPage=self._draw_page_background)])
        story = []
        story += self._manual_cover()
        story += self._manual_interpretacao(include_pagebreak=False)
        story += self._glossario_tecnico(include_pagebreak=True)
        doc.build(story)
        return output_path

    # ------------------------------------------------------------------
    # Estilos e canvas
    # ------------------------------------------------------------------
    def _hex(self, value: str):
        return rl_colors.HexColor(value)

    def _build_styles(self):
        base = getSampleStyleSheet()
        return {
            "title": ParagraphStyle(
                "InstitutionalTitle", parent=base["Title"], fontName="Helvetica-Bold",
                fontSize=24, leading=28, alignment=TA_LEFT,
                textColor=self._hex(P["text"]), spaceAfter=8,
            ),
            "subtitle": ParagraphStyle(
                "InstitutionalSubtitle", parent=base["Normal"], fontName="Helvetica",
                fontSize=10.5, leading=14, textColor=self._hex("#A7B4C8"), spaceAfter=12,
            ),
            "section": ParagraphStyle(
                "SectionTitle", parent=base["Heading1"], fontName="Helvetica-Bold",
                fontSize=15, leading=18, textColor=self._hex(P["accent"]),
                spaceBefore=4, spaceAfter=8,
            ),
            "h2": ParagraphStyle(
                "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
                fontSize=11.5, leading=14, textColor=self._hex(P["accent2"]),
                spaceBefore=8, spaceAfter=5,
            ),
            "body": ParagraphStyle(
                "Body", parent=base["Normal"], fontName="Helvetica",
                fontSize=8.8, leading=11.5, textColor=self._hex(P["text"]), spaceAfter=5,
            ),
            "small": ParagraphStyle(
                "Small", parent=base["Normal"], fontName="Helvetica",
                fontSize=7.4, leading=9.2, textColor=self._hex("#9AA8BD"), spaceAfter=3,
            ),
            "mono": ParagraphStyle(
                "Mono", parent=base["Code"], fontName="Courier",
                fontSize=6.2, leading=7.5, textColor=self._hex("#C6D3E5"), spaceAfter=1,
                wordWrap="CJK", splitLongWords=True,
            ),
            "mono_audit": ParagraphStyle(
                "MonoAudit", parent=base["Code"], fontName="Courier",
                fontSize=7.0, leading=8.8, textColor=self._hex("#C6D3E5"), spaceAfter=1.5,
                wordWrap="LTR", splitLongWords=False,
            ),
            "table_cell": ParagraphStyle(
                "TableCell", parent=base["Normal"], fontName="Helvetica",
                fontSize=6.65, leading=8.2, textColor=self._hex(P["text"]),
                wordWrap="LTR", splitLongWords=False,
            ),
            "table_header": ParagraphStyle(
                "TableHeader", parent=base["Normal"], fontName="Helvetica-Bold",
                fontSize=6.75, leading=8.2, textColor=rl_colors.white,
                wordWrap="LTR", splitLongWords=False,
            ),
            "card_title": ParagraphStyle(
                "CardTitle", parent=base["Normal"], fontName="Helvetica-Bold",
                fontSize=7.5, leading=9, textColor=self._hex("#9AA8BD"),
            ),
            "card_value": ParagraphStyle(
                "CardValue", parent=base["Normal"], fontName="Helvetica-Bold",
                fontSize=12, leading=14, textColor=self._hex(P["text"]),
            ),
        }

    def _draw_page_background(self, canvas, doc):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(self._hex(P["bg"]))
        canvas.rect(0, 0, w, h, fill=1, stroke=0)

        # Grid discreto
        canvas.setStrokeColor(self._hex("#101A2D"))
        canvas.setLineWidth(0.25)
        step = 26
        for x in range(0, int(w), step):
            canvas.line(x, 0, x, h)
        for y in range(0, int(h), step):
            canvas.line(0, y, w, y)

        # Header / footer
        canvas.setFillColor(self._hex(P["panel"]))
        canvas.rect(0, h - 1.05*cm, w, 1.05*cm, fill=1, stroke=0)
        canvas.setFillColor(self._hex(P["accent"]))
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(1.2*cm, h - 0.68*cm, "COE / POF - RELATORIO INSTITUCIONAL QUANTITATIVO")
        canvas.setFillColor(self._hex("#6F7C91"))
        canvas.setFont("Helvetica", 7)
        canvas.drawRightString(w - 1.2*cm, h - 0.68*cm, datetime.now().strftime("%d/%m/%Y %H:%M"))

        canvas.setStrokeColor(self._hex(P["border"]))
        canvas.setLineWidth(0.6)
        canvas.line(1.2*cm, 0.9*cm, w - 1.2*cm, 0.9*cm)
        canvas.setFillColor(self._hex("#6F7C91"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(1.2*cm, 0.55*cm, f"Estruturador: {self.config.structurer_name} | Yahoo Finance - BCB - Black-Scholes - Monte Carlo - Lagrange - LSM")
        canvas.drawRightString(w - 1.2*cm, 0.55*cm, f"Pagina {doc.page}")

        # Watermark discreto
        canvas.setFillColor(self._hex("#0D1424"))
        canvas.setFont("Helvetica-Bold", 34)
        canvas.rotate(35)
        canvas.drawString(10*cm, -2.5*cm, "COE / POF")
        canvas.restoreState()

    # ------------------------------------------------------------------
    # Componentes visuais
    # ------------------------------------------------------------------
    def _p(self, txt: str, style: str = "body"):
        safe = str(txt).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return Paragraph(safe, self.styles[style])

    def _section_title(self, title: str):
        self.section_counter += 1
        return [
            Paragraph(f"{self.section_counter:02d}. {title}", self.styles["section"]),
            Paragraph(f"Estruturador: {self.config.structurer_name}", self.styles["small"]),
            self._rule(),
        ]

    def _rule(self):
        return Table([[""]], colWidths=[18.2*cm], rowHeights=[0.035*cm], style=TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), self._hex(P["border"])),
            ("LINEBELOW", (0,0), (-1,-1), 0, self._hex(P["border"])),
        ]))

    def _table(self, rows: list[list[Any]], widths: list[float] | None = None, accent: str = "accent2"):
        """Tabela institucional com quebra automática e largura travada na área útil.

        Corrige vazamento de texto para fora da página/caixa: todas as células
        viram Paragraph, os textos longos são quebrados, e larguras maiores que
        a área útil do relatório são redimensionadas proporcionalmente.
        """
        if not rows:
            return Spacer(1, 0.01*cm)
        data = []
        for r_i, row in enumerate(rows):
            data.append([self._cell(v, header=(r_i == 0)) for v in row])

        if widths:
            total = float(sum(widths)) or 1.0
            max_total = 18.2
            scale = min(1.0, max_total / total)
            col_widths = [max(0.42, w * scale) * cm for w in widths]
        else:
            n = max(len(rows[0]), 1)
            col_widths = [(18.2 / n) * cm] * n

        tbl = Table(data, colWidths=col_widths, repeatRows=1, splitByRow=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), self._hex(P.get(accent, P["accent2"]))),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [self._hex(P["card"]), self._hex(P["panel"])]),
            ("GRID", (0,0), (-1,-1), 0.25, self._hex(P["border"])),
            ("LEFTPADDING", (0,0), (-1,-1), 4),
            ("RIGHTPADDING", (0,0), (-1,-1), 4),
            ("TOPPADDING", (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
        ]))
        return tbl

    def _safe_inline(self, value: Any, max_chars: int | None = None) -> str:
        txt = "-" if value is None else str(value)
        # Evita símbolos/control chars que estouram o layout em fontes padrão.
        repl = {"\t": " ", "\r": " ", "│": "|", "║": "|", "╠": "=", "╚": "=", "╣": "=", "═": "=", "■": "*"}
        for a, b in repl.items():
            txt = txt.replace(a, b)
        txt = " ".join(txt.split()) if "\n" not in txt else txt.replace("\n", " ")
        # Abrevia termos longos usados como cabecalho para evitar quebra editorial feia em tabelas estreitas.
        replacements = {
            "Lotes/estr.": "Lotes/Estr.",
            "Quantidade inteira executavel": "Qtd. inteira executavel",
            "Sem vantagem robusta de exercicio antecipado.": "Sem vantagem antecipada robusta.",
            "Ganho concentrado no vencimento": "Ganho no vencimento",
        }
        for a, b in replacements.items():
            txt = txt.replace(a, b)
        if max_chars and len(txt) > max_chars:
            txt = txt[:max_chars-1].rstrip() + "…"
        return txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def _cell(self, value: Any, header: bool = False):
        """Célula de tabela sem truncamento agressivo.

        A versão anterior cortava frases com reticências em diagnósticos
        importantes. Para relatório institucional, o correto é permitir
        quebra de linha dentro da célula e aumentar a altura da linha.
        Só higienizamos caracteres perigosos, sem cortar o conteúdo.
        """
        style = self.styles["table_header" if header else "table_cell"]
        return Paragraph(self._safe_inline(value, None), style)

    def _cards_grid(self, cards: list[tuple[str, str, str, str]], columns: int = 4):
        rows = []
        for i in range(0, len(cards), columns):
            row = []
            for card in cards[i:i+columns]:
                title, value, subtitle, tone = card
                tone_color = {
                    "positive": P["green"], "negative": P["red"],
                    "warning": P["yellow"], "accent": P["accent"],
                    "neutral": P["text"], "purple": P["accent2"],
                }.get(tone, P["text"])
                inner = Table([
                    [Paragraph(title, self.styles["card_title"])],
                    [Paragraph(f'<font color="{tone_color}">{value}</font>', self.styles["card_value"])],
                    [Paragraph(subtitle, self.styles["small"])],
                ], colWidths=[4.25*cm])
                inner.setStyle(TableStyle([
                    ("BACKGROUND", (0,0), (-1,-1), self._hex(P["card"])),
                    ("BOX", (0,0), (-1,-1), 0.55, self._hex(P["border"])),
                    ("LEFTPADDING", (0,0), (-1,-1), 7),
                    ("RIGHTPADDING", (0,0), (-1,-1), 7),
                    ("TOPPADDING", (0,0), (-1,-1), 5),
                    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
                ]))
                row.append(inner)
            while len(row) < columns:
                row.append("")
            rows.append(row)
        tbl = Table(rows, colWidths=[4.55*cm]*columns)
        tbl.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
        return tbl

    def _chart_image(self, fig: Figure, name: str, width_cm: float = 17.2, height_cm: float | None = None):
        path = self.tmpdir / f"{name}.png"
        fig.savefig(path, dpi=self.config.dpi, facecolor=P["chart_bg"], bbox_inches="tight")
        self.chart_paths.append(path)
        img = RLImage(str(path))
        # Mantem proporcao e limita altura para evitar LayoutError em paginas A4.
        target_w = width_cm * cm
        if height_cm:
            target_h = height_cm * cm
        else:
            ratio = (img.imageHeight / img.imageWidth) if img.imageWidth else 0.56
            target_h = target_w * ratio
        max_h = 14.6 * cm
        if target_h > max_h:
            scale = max_h / target_h
            target_h = max_h
            target_w = target_w * scale
        img.drawWidth = target_w
        img.drawHeight = target_h
        return img

    # ------------------------------------------------------------------
    # Calculos auxiliares
    # ------------------------------------------------------------------
    def _du(self) -> int:
        try:
            return int(self.s.du)
        except Exception:
            return 0

    def _T(self) -> float:
        return max(self._du(), 0) / 252

    def _spot_ini(self) -> float:
        return float(getattr(self.s, "spot_inicio", 0) or getattr(self.s, "spot", 0) or 0)

    def _spot_atual(self) -> float:
        return float(getattr(self.s, "spot", 0) or self._spot_ini() or 0)

    def _du_between_safe(self, d1, d2) -> int:
        try:
            if d1 is None or d2 is None or d2 <= d1:
                return 0
            return int(self.eng.du_between(d1, d2, getattr(self.s, "feriados_b3", set())))
        except Exception:
            return 0

    def _du_remaining_calendar(self) -> int:
        return self._du_between_safe(getattr(self.s, "data_hoje", date.today()), getattr(self.s, "data_venc", date.today()))

    def _du_until_start(self) -> int:
        return self._du_between_safe(getattr(self.s, "data_hoje", date.today()), getattr(self.s, "data_base", date.today()))

    def _spot_ini_source_label(self) -> str:
        src = str(getattr(self.s, "spot_inicio_fonte", "") or "")
        status = str(getattr(self.s, "spot_inicio_status", "") or "")
        asof = getattr(self.s, "spot_inicio_data", None)
        if "proxy_spot_atual" in src or status == "future_start":
            return "Proxy: spot atual usado, pois data_inicio nao possui cotacao historica"
        if asof:
            return f"Historico: fechamento em {asof}"
        if src:
            return src
        return "Nao informado"

    def _temporal_status(self) -> tuple[str, str]:
        db = getattr(self.s, "data_base", date.today())
        dh = getattr(self.s, "data_hoje", date.today())
        dv = getattr(self.s, "data_venc", date.today())
        if db >= dv:
            return ("INVALIDO", "Data de inicio maior/igual ao vencimento; nao ha horizonte valido de operacao.")
        if dh > dv:
            return ("VENCIDA", "Data de analise posterior ao vencimento; relatorio deve ser tratado como pos-mortem.")
        if dh < db:
            return ("PRE-INICIO", "Operacao ainda nao iniciou. S0 e proxy operacional, nao fechamento real da data de inicio.")
        return ("ATIVA", "Data de analise dentro da janela operacional.")

    def _temporal_audit_text(self) -> str:
        return ("Regra temporal institucional: BS, MC, payoff, caixa, comparativos e auditoria usam exclusivamente "
                "o intervalo data_inicio→data_vencimento. A data presente entra apenas nos blocos de LSM e Lagrange, "
                "quando usada como marco de regressao/atualizacao operacional.")

    def _aloc_real(self) -> dict:
        try:
            return self.s.alocacao_derivativos_real()
        except Exception:
            return {
                "lote": 100, "reserva_derivativo_orcada": getattr(self.s, "caixa_derivativo_orcado", getattr(self.s, "caixa_derivativo", 0)),
                "caixa_orcado": getattr(self.s, "caixa_alocado_orcado", getattr(self.s, "caixa_alocado", 0)),
                "custo_liquido_por_estrutura": 0.0, "qtd_estruturas": 0,
                "capital_derivativo_real": 0.0, "sobra_derivativo": getattr(self.s, "caixa_derivativo", 0),
                "caixa_ajustado": getattr(self.s, "caixa_alocado", 0), "premio_liquido_real": 0.0,
                "multiplicador_contratos": 0, "venda_detectada": False, "margem_nao_calculada": False,
            }

    def _premio_liq(self) -> float:
        return float(self._aloc_real().get("premio_liquido_real", 0) or 0)

    def _payoff_stats(self):
        S0 = self._spot_ini() or self._spot_atual() or 1
        sr = np.linspace(S0*0.45, S0*1.65, 1400)
        try:
            pf = self.s.payoff(sr)
        except Exception:
            pf = np.zeros_like(sr)
        mx = float(np.nanmax(pf)) if len(pf) else 0
        mn = float(np.nanmin(pf)) if len(pf) else 0
        zeros = np.where(np.diff(np.sign(pf)))[0]
        be_inf = float(sr[zeros[0]]) if len(zeros) else float("nan")
        be_sup = float(sr[zeros[-1]]) if len(zeros) > 1 else float("nan")
        return sr, pf, mx, mn, be_inf, be_sup

    def _benchmark_values(self):
        du = self._du(); T = self._T(); s = self.s
        cdi_aa = getattr(s, "cdi_aa", None)
        ipca_mensal = getattr(s, "ipca_mensal", None)
        if cdi_aa is None or ipca_mensal is None:
            raise RuntimeError(
                "CDI/IPCA obrigatórios não carregados; atualize os dados do BCB antes do PDF."
            )
        cdi_periodo = (1 + float(cdi_aa)) ** T - 1 if T > 0 else 0
        cdi_reais = getattr(s, "caixa_total", 0) * cdi_periodo
        if self.market_client:
            ipca_periodo = self.market_client.get_ipca_projecao(du)
        else:
            ipca_periodo = (1 + float(ipca_mensal)) ** (du/21 if du else 0) - 1
        ipca_reais = getattr(s, "caixa_total", 0) * ipca_periodo
        ret_caixa = self._aloc_real().get("caixa_ajustado", getattr(s, "caixa_alocado", 0)) * ((1 + getattr(s, "taxa_prefixada", 0)) ** T - 1) if T > 0 else 0
        ret_total = ret_caixa + self._premio_liq()
        return cdi_periodo, cdi_reais, ipca_periodo, ipca_reais, ret_caixa, ret_total

    def _benchmark_breakevens_values(self):
        """Break-evens contra benchmarks com prêmio líquido incluído no alvo.

        O sistema separa duas leituras:
        1) payoff líquido da estrutura (`s.payoff`) para break-even financeiro da opção;
        2) payoff intrínseco necessário para a operação total igualar CDI/IPCA.

        Para a segunda leitura, o alvo correto é:
        benchmark_reais - retorno_caixa - premio_liquido_real.
        """
        _, cdi_r, _, ipca_r, ret_caixa, _ = self._benchmark_values()
        premio_liq = self._premio_liq()
        spot_ref = self._spot_ini() or self._spot_atual() or 1
        alvo_cdi = cdi_r - ret_caixa - premio_liq
        alvo_ipca = ipca_r - ret_caixa - premio_liq
        try:
            be_cdi = self.s.benchmark_breakevens(alvo_cdi, spot_ref)
        except Exception:
            be_cdi = []
        try:
            be_ipca = self.s.benchmark_breakevens(alvo_ipca, spot_ref)
        except Exception:
            be_ipca = []
        return alvo_cdi, alvo_ipca, be_cdi, be_ipca

    def _fmt_benchmark_bes(self, bes) -> str:
        spot = self._spot_ini() or self._spot_atual() or 1
        if not bes:
            return "Sem cruzamento no intervalo analisado"
        parts = []
        for b in bes:
            var_pct = (float(b) / spot - 1) * 100 if spot > 0 else 0
            parts.append(f"{self.fmt.brl(float(b))} ({var_pct:+.1f}% vs S0)")
        return " | ".join(parts)

    def _vol_diag(self) -> str:
        ew = float(getattr(self.s, "vol_ewma", 0) or 0)
        hv = float(getattr(self.s, "vol_hv21", 0) or 0)
        diff = abs(ew - hv) * 100
        if ew <= 0:
            return "Volatilidade nao carregada. Carregue o ativo antes de exportar."
        if diff > 15:
            return f"Divergencia relevante entre EWMA e HV ({diff:.1f}pp). Revisar janela e regime de mercado."
        if ew > 0.8:
            return "Volatilidade muito elevada. Estrutura exige leitura de risco extrema."
        if ew < 0.05:
            return "Volatilidade muito baixa. Pode haver problema de dados ou ativo pouco volátil."
        return "Volatilidade dentro de faixa operacional, sem alerta critico automatico."

    # ------------------------------------------------------------------
    # Regime Quant / Markov Stress
    # ------------------------------------------------------------------
    def _refresh_markov_quant_state(self) -> None:
        """Recalcula Regime Quant para o PDF com o mesmo spot carregado no Open COE.

        Este bloco e deliberadamente independente do S0 historico da operacao.
        Para diagnostico de regime, a pergunta correta e sobre o estado atual do
        papel carregado no Open COE. Por isso o spot usado aqui e a cotacao
        carregada/atual, evitando divergencia visual tipo header em R$57 e cone
        em R$62.
        """
        try:
            self._ensure_markov_result(force=False)
        except Exception as ex:
            print(f"⚠️ PDF refresh Regime Quant falhou: {ex}")

    def _ensure_markov_result(self, force: bool = False) -> dict | None:
        try:
            raw_prices = getattr(self.s, "prices", [])
            prices = np.array(raw_prices, dtype=float) if raw_prices is not None else np.array([], dtype=float)
            prices = prices[np.isfinite(prices)]
            prices = prices[prices > 0]
            if len(prices) < 65:
                return None
            spot = self._spot_atual() or float(prices[-1])
            existing = getattr(self.s, "markov_result", None)
            if existing and not force:
                old_spot = float(existing.get("spot", 0) or 0)
                if abs(old_spot - spot) <= max(0.01, 0.0005 * max(spot, 1.0)):
                    return self._attach_markov_pnl(existing)
            res = MarkovRegimeEngine.run(
                prices=prices,
                spot=spot,
                horizon_days=max(1, self._du()),
                lookback_days=min(252, max(65, len(prices) - 1)),
                decay=0.97,
                n_sims=5000,
                seed=42,
            )
            self.s.markov_result = self._attach_markov_pnl(res)
            return self.s.markov_result
        except Exception as ex:
            print(f"⚠️ Regime Quant indisponivel no PDF: {ex}")
            return None

    def _attach_markov_pnl(self, res: dict | None) -> dict | None:
        if not res:
            return res
        try:
            finals = np.asarray(res.get("final_prices", []), dtype=float)
            if len(finals) and getattr(self.s, "legs", None):
                pnl = np.asarray(self.s.payoff(finals), dtype=float)
                res["pnl_metrics"] = {
                    "mean": float(np.mean(pnl)),
                    "p05": float(np.percentile(pnl, 5)),
                    "p50": float(np.percentile(pnl, 50)),
                    "p95": float(np.percentile(pnl, 95)),
                    "prob_negative": float(np.mean(pnl < 0)),
                }
                by_state = {}
                final_states = res.get("final_states")
                labels = res.get("state_labels", [])
                if final_states is not None:
                    fs = np.asarray(final_states, dtype=int)
                    for idx, lab in enumerate(labels):
                        vals = pnl[fs == idx]
                        if len(vals):
                            by_state[str(lab)] = {
                                "n": int(len(vals)),
                                "mean": float(np.mean(vals)),
                                "p05": float(np.percentile(vals, 5)),
                                "p50": float(np.percentile(vals, 50)),
                                "p95": float(np.percentile(vals, 95)),
                            }
                res["pnl_by_final_state"] = by_state
        except Exception:
            pass
        return res

    def _markov_exec_text(self, res: dict | None = None) -> str:
        res = res or self._ensure_markov_result()
        if not res:
            return "Regime Quant nao disponivel: carregue ativo com pelo menos 65 pregoes para habilitar D-60/MM60."
        snap = res.get("feature_snapshot", {}) or {}
        met = res.get("metrics", {}) or {}
        regime = res.get("initial_state_label", "-")
        risk_share = float(met.get("avg_riskoff_or_stress_share", 0) or 0)
        p_def = float(met.get("prob_riskoff_or_stress_final", 0) or 0)
        if regime in ("Stress Agudo", "Risk-off") or risk_share >= 0.45:
            base = "Regime Quant defensivo: o papel esta em stress/risk-off ou apresenta persistencia elevada de regimes negativos."
        elif regime == "Euforia":
            base = "Regime Quant esticado: o papel esta em euforia estatistica, com risco maior de reversao contra estruturas montadas no topo."
        else:
            base = "Regime Quant sem alerta extremo: o papel nao domina stress, mas a matriz deve ser lida junto de volatilidade, drawdown e payoff."
        return (
            f"{base} Regime D0={regime}; D-5={snap.get('r5',0)*100:.2f}%; "
            f"D-20={snap.get('r20',0)*100:.2f}%; DD20={snap.get('dd20',0)*100:.2f}%; "
            f"persistencia Stress/Risk-off={risk_share*100:.1f}% do caminho; "
            f"P(final Stress/Risk-off)={p_def*100:.1f}%."
        )

    # ------------------------------------------------------------------
    # Secoes do relatorio
    # ------------------------------------------------------------------
    def _cover(self):
        s = self.s
        story = [Spacer(1, 2.5*cm)]
        story.append(Paragraph("COE / POF", self.styles["title"]))
        story.append(Paragraph("Gestor Profissional de Estruturas de Opcoes", self.styles["subtitle"]))
        story.append(Spacer(1, 0.5*cm))
        story.append(self._rule())
        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph("RELATORIO INSTITUCIONAL QUANTITATIVO COMPLETO", self.styles["section"]))
        story.append(Paragraph(
            "Material de analise quantitativa, auditoria matematica, interpretacao operacional e documentacao tecnica da estrutura.",
            self.styles["body"]
        ))
        story.append(Paragraph(f"Estruturador: {self.config.structurer_name}", self.styles["body"]))
        story.append(Spacer(1, 0.6*cm))
        rows = [
            ["Campo", "Valor"],
            ["Ticker", getattr(s, "ticker", "-") or "-"],
            ["Ativo", getattr(s, "asset_info", {}).get("longName", "-") if isinstance(getattr(s, "asset_info", {}), dict) else "-"],
            ["Versao", self.config.version],
            ["Estruturador", self.config.structurer_name],
            ["Tipo da estrutura", self._infer_strategy_name()],
            ["Data inicio", getattr(s, "data_base", date.today()).strftime("%d/%m/%Y")],
            ["Data vencimento", getattr(s, "data_venc", date.today()).strftime("%d/%m/%Y")],
            ["DU modelo", str(self._du())],
            ["T modelo", self.fmt.num(self._T(), 4)],
            ["Spot inicial / S0", self.fmt.brl(self._spot_ini())],
            ["Fonte do S0", self._spot_ini_source_label()],
            ["Cotacao carregada", self.fmt.brl(self._spot_atual()) + " (informativa; nao altera horizonte do modelo)"],
            ["Gerado em", datetime.now().strftime("%d/%m/%Y %H:%M")],
        ]
        story.append(self._table(rows, widths=[5.0, 12.2], accent="accent2"))
        story.append(Spacer(1, 1.2*cm))
        story.append(Paragraph("Research institucional - uso interno / analitico", self.styles["small"]))
        story.append(PageBreak())
        return story

    def _manual_cover(self):
        return [
            Spacer(1, 3*cm),
            Paragraph("MANUAL OPERACIONAL", self.styles["title"]),
            Paragraph("COE / POF - Interpretacao de graficos, metricas e modelos quantitativos", self.styles["subtitle"]),
            Paragraph(f"Estruturador: {self.config.structurer_name}", self.styles["body"]),
            Spacer(1, 0.5*cm), self._rule(), Spacer(1, 1*cm), PageBreak()
        ]

    def _toc_visual(self):
        story = self._section_title("Sumario executivo navegavel")
        items = [
            "Dashboard executivo", "Identificacao da operacao", "Alocacao de caixa",
            "Estrutura de opcoes", "Black-Scholes", "Monte Carlo", "Regime Quant / Markov Stress", "LSM",
            "Americana - Exercicio antecipado", "Volatilidade", "Curva de volatilidade", "Smile / Skew / Convexidade",
            "Break-even e Payoffs", "Comparativos CDI/IPCA", "Diagnostico quantitativo",
            "Auditoria tecnica", "Manual de interpretacao", "Glossario tecnico", "Conclusao executiva",
        ]
        rows = [["#", "Secao", "Finalidade"]]
        for i, item in enumerate(items, 1):
            rows.append([f"{i:02d}", item, self._toc_purpose(item)])
        story.append(self._table(rows, widths=[1.4, 5.8, 10.0], accent="accent"))
        story.append(PageBreak())
        return story

    def _toc_purpose(self, item: str) -> str:
        txt = item.lower()
        if "dashboard" in txt: return "Leitura rapida dos principais indicadores e alertas."
        if "auditoria" in txt: return "Rastrear premissas, modelos e consistencia tecnica."
        if "markov" in txt or "regime" in txt: return "Classificar regime estatistico do ativo e projetar transicoes ponderadas por recencia."
        if "americana" in txt: return "Auditar carregar versus exercer e zerar antes do vencimento."
        if "manual" in txt: return "Explicar como interpretar cada grafico e metrica."
        if "glossario" in txt: return "Padronizar termos quantitativos usados no relatorio."
        return "Documentar e interpretar a estrutura quantitativa."

    def _dashboard_executivo(self):
        s = self.s
        _, _, _, _, ret_caixa, ret_total = self._benchmark_values()
        sr, pf, mx, mn, be_inf, be_sup = self._payoff_stats()
        skew = float(getattr(s, "lagrange_skew_otm_auto", 0) or getattr(s, "lag_skew_otm", 0) or 0)
        conv = self._estimate_convexity()
        cards = [
            ("Cotacao carregada", self.fmt.brl(self._spot_atual()), "Informativa; modelo usa S0", "accent"),
            ("Spot inicial / S0", self.fmt.brl(self._spot_ini()), self._spot_ini_source_label(), "purple"),
            ("Volatilidade EWMA", self.fmt.pct(getattr(s, "vol_ewma", 0)), "RiskMetrics lambda=0.94", "warning"),
            ("CDI", self.fmt.pct(getattr(s, "cdi_aa", 0)), "Benchmark anual", "neutral"),
            ("IPCA", self.fmt.pct(getattr(s, "ipca_aa", 0)), "IPCA 12m/proxy anual", "neutral"),
            ("Carrego inicial", self.fmt.brl(ret_total), "Caixa + premio liquido; nao inclui payoff terminal", "positive" if ret_total >= 0 else "negative"),
            ("Break-even inferior", self.fmt.brl(be_inf), "Cruzamento do payoff", "warning"),
            ("Break-even superior", self.fmt.brl(be_sup), "Cruzamento do payoff", "warning"),
            ("Payoff max", self.fmt.brl(mx), "Range analisado", "positive"),
            ("Payoff min", self.fmt.brl(mn), "Range analisado", "negative"),
            ("VaR MC 95%", self.fmt.brl(self._mc_payoff_var()), "Percentil 5% do P&L terminal simulado", "negative"),
            ("Prob. bater CDI", f"{self._mc_prob_beats('cdi'):.1f}%", "MC: carrego + payoff terminal", "positive"),
            ("Prob. bater IPCA", f"{self._mc_prob_beats('ipca'):.1f}%", "MC: carrego + payoff terminal", "positive"),
            ("Skew", f"{skew*100:+.2f}pp", "Assimetria da curva", "accent"),
            ("Convexidade", self.fmt.num(conv, 5), "Curvatura numerica", "purple"),
            ("T modelo", self.fmt.num(self._T(), 4), "DU inicio→venc / 252", "neutral"),
            ("DU modelo", str(self._du()), "Data inicio→vencimento", "neutral"),
            ("Reserva derivativo", self.fmt.brl(self._aloc_real().get("reserva_derivativo_orcada", 0)), "Orcada para derivativos", "warning"),
            ("Derivativo real", self.fmt.brl(self._aloc_real().get("capital_derivativo_real", 0)), "Executado por lotes", "accent"),
            ("Estruturas", str(self._aloc_real().get("qtd_estruturas", 0)), "Qtd. inteira compravel", "purple"),
            ("Sobra p/ caixa", self.fmt.brl(self._aloc_real().get("sobra_derivativo", 0)), "Nao cabe em novo lote", "neutral"),
        ]
        mr = self._ensure_markov_result()
        if mr:
            m = mr.get("metrics", {}) or {}
            snap = mr.get("feature_snapshot", {}) or {}
            sync_ok = abs(float(mr.get("spot", 0) or 0) - self._spot_atual()) <= max(0.01, 0.0005 * max(self._spot_atual(), 1.0))
            cards.extend([
                ("Regime Quant", mr.get("initial_state_label", "-"), "Classificacao automatica do papel", "warning" if mr.get("initial_state_label") in ("Stress Agudo", "Risk-off") else "accent"),
                ("Persist. Stress/Risk-off", f"{m.get('avg_riskoff_or_stress_share',0)*100:.1f}%", "% medio do caminho em regime defensivo", "negative" if m.get('avg_riskoff_or_stress_share',0) >= 0.45 else "neutral"),
                ("P final defensivo", f"{m.get('prob_riskoff_or_stress_final',0)*100:.1f}%", "Stress ou Risk-off no horizonte", "negative"),
                ("Spot Markov", self.fmt.brl(mr.get("spot", 0)), "Sincronizado" if sync_ok else "DIVERGENTE", "positive" if sync_ok else "negative"),
            ])
        am = self._americana_compute()
        if am:
            cards.extend([
                ("Americana", am.get("decision", "-"), am.get("dashboard_reason", am.get("signal", "")), "warning" if am.get("decision") == "CARREGAR" else "accent"),
                ("Americana LSM", f"DU {am.get('best_lsm_day', 0)}", f"Ganho {self.fmt.brl(am.get('gain', 0))}", "purple"),
                ("Exerc. antes venc.", f"{am.get('prob_before', 0)*100:.1f}%", "probabilidade antes do vencimento", "accent"),
                ("Gatilho Americana", am.get("trigger_summary", "Sem gatilho"), "fronteira por perna", "neutral"),
            ])
        story = self._section_title("Dashboard executivo")
        story.append(self._cards_grid(cards, columns=4))
        story.append(Spacer(1, 0.35*cm))
        story.append(self._p("Diagnostico sintetico: " + self._executive_diagnostic(), "body"))
        story.append(self._p("Auditoria temporal: " + self._temporal_audit_text(), "small"))
        story.append(PageBreak())
        return story

    def _identificacao_operacao(self):
        s = self.s
        story = self._section_title("Identificacao da operacao")
        rows = [
            ["Parametro", "Valor", "Uso quantitativo"],
            ["Ticker", getattr(s, "ticker", "-") or "-", "Referencia de mercado"],
            ["Estruturador", self.config.structurer_name, "Responsavel pela estruturacao"],
            ["Estrategia", self._infer_strategy_name(), "Classificacao operacional"],
            ["Data inicio", getattr(s, "data_base", date.today()).strftime("%d/%m/%Y"), "Inicio do T modelo"],
            ["Vencimento", getattr(s, "data_venc", date.today()).strftime("%d/%m/%Y"), "Data terminal"],
            ["DU modelo", str(self._du()), "Inicio→vencimento; base anual 252"],
            ["T modelo", self.fmt.num(self._T(), 4), "DU modelo / 252"],
            ["Spot inicio / S0", self.fmt.brl(self._spot_ini()), "S0 para BS/MC/payoff/comparativos"],
            ["Fonte do S0", self._spot_ini_source_label(), "Auditoria de origem"],
            ["Cotacao carregada", self.fmt.brl(self._spot_atual()), "Informativa; nao redefine S0 nem T"],
        ]
        story.append(self._table(rows, widths=[4.2, 5.2, 7.8], accent="accent"))
        story.append(Spacer(1, 0.3*cm))
        story.append(self._p("Esta secao fixa a regra temporal da operacao: todos os modelos principais usam exclusivamente data_inicio→data_vencimento. A cotacao carregada e apenas informativa; nao redefine S0 nem T. Data presente fica restrita aos blocos LSM e Lagrange quando houver regressao/atualizacao operacional."))
        return story

    def _alocacao_caixa(self):
        s = self.s
        du = self._du(); T = self._T()
        aloc = self._aloc_real()
        caixa_aj = float(aloc.get("caixa_ajustado", getattr(s, "caixa_alocado", 0)) or 0)
        vpn = self.eng.vpn_prefixado(caixa_aj, getattr(s, "taxa_prefixada", 0), du) if du > 0 else 0
        ret_brut = caixa_aj * ((1 + getattr(s, "taxa_prefixada", 0)) ** T - 1) if T > 0 else 0
        story = self._section_title("Alocacao de caixa e derivativos por lote")
        rows = [
            ["Item", "Valor", "Interpretacao"],
            ["Caixa total", self.fmt.brl(getattr(s, "caixa_total", 0)), "Capital base da operacao"],
            ["Caixa prefixado orcado", f"{self.fmt.brl(aloc.get('caixa_orcado', 0))} ({getattr(s, 'pct_caixa', 0)*100:.1f}%)", "Parcela defensiva inicial"],
            ["Reserva derivativo orcada", f"{self.fmt.brl(aloc.get('reserva_derivativo_orcada', 0))} ({(1-getattr(s, 'pct_caixa', 0))*100:.1f}%)", "Orcamento maximo para opcoes"],
            ["Lote padrao", f"{int(aloc.get('lote', 100))} opcoes", "Unidade minima operacional"],
            ["Custo liquido por estrutura", self.fmt.brl(aloc.get('custo_liquido_por_estrutura', 0)), "Soma dos premios x lotes por 1 estrutura"],
            ["Qtd. maxima de estruturas", str(aloc.get('qtd_estruturas', 0)), "floor(reserva / custo estrutura)"],
            ["Capital real em derivativos", self.fmt.brl(aloc.get('capital_derivativo_real', 0)), "Valor efetivamente executavel"],
            ["Sobra realocada ao caixa", self.fmt.brl(aloc.get('sobra_derivativo', 0)), "Nao compra nova estrutura inteira"],
            ["Caixa prefixado ajustado", self.fmt.brl(caixa_aj), "Caixa orcado + sobra derivativa"],
            ["Taxa prefixada", self.fmt.pct(getattr(s, "taxa_prefixada", 0)), "Taxa de carrego"],
            ["VPL prefixado ajustado", self.fmt.brl(vpn), "Valor presente sobre caixa ajustado"],
            ["Rendimento bruto ajustado", self.fmt.brl(ret_brut), "Resultado esperado da parcela caixa ajustada"],
        ]
        story.append(self._table(rows, widths=[4.9, 5.4, 7.4], accent="green"))
        if aloc.get("margem_nao_calculada"):
            story.append(self._p("Alerta: estrutura com venda de opcao detectada. Premio recebido nao substitui calculo de margem/garantia; implemente motor de margem antes de usar para venda descoberta.", "small"))
        story.append(Spacer(1, 0.25*cm))
        return story

    def _estrutura_opcoes(self):
        story = self._section_title("Estrutura de opcoes")
        legs = getattr(self.s, "legs", []) or []
        if not legs:
            story.append(self._p("Nenhuma perna cadastrada. O relatorio preserva as secoes, mas os graficos de payoff ficam sem conteudo operacional."))
            return story
        aloc = self._aloc_real()
        rows = [["#", "Tipo", "Acao", "Strike", "Lotes/Estr.", "Lote", "Estr.", "Premio", "Vol", "Auditoria"]]
        S0 = self._spot_ini() or 1
        T = self._T() or 1/252
        r = getattr(self.s, "taxa_prefixada", 0)
        for i, l in enumerate(legs, 1):
            bs = self.eng.bs_price(S0, l.get("strike", S0), T, r, l.get("sigma", getattr(self.s, "vol_ewma", 0.25)), l.get("tipo", "Call").lower())
            diff = abs(float(l.get("premio", 0)) - bs)
            audit = "OK" if diff <= 0.10 else f"Revisar: BS {bs:.2f}"
            rows.append([i, l.get("tipo"), l.get("acao"), self.fmt.brl(l.get("strike")), self.fmt.num(l.get("qty"), 0), int(aloc.get("lote",100)), int(aloc.get("qtd_estruturas",0)), self.fmt.brl(l.get("premio")), self.fmt.pct(l.get("sigma")), audit])
        story.append(self._table(rows, widths=[0.7, 1.4, 1.5, 1.8, 1.3, 1.0, 1.0, 1.7, 1.3, 1.4], accent="accent3"))
        story.append(Spacer(1, 0.3*cm))
        fig = self._fig_payoff()
        if fig:
            story.append(self._chart_image(fig, "payoff_estrutura", width_cm=17.2))
        story.append(PageBreak())
        return story

    def _black_scholes_section(self):
        story = self._section_title("Black-Scholes")
        S0 = self._spot_ini() or 1
        T = self._T() or 1/252
        r = getattr(self.s, "taxa_prefixada", 0)
        rows = [["Perna", "S0", "K", "T", "r", "sigma", "Premio inserido", "Premio BS", "Dif %"]]
        for i, l in enumerate(getattr(self.s, "legs", []) or [], 1):
            sig = l.get("sigma", getattr(self.s, "vol_ewma", 0.25))
            bs = self.eng.bs_price(S0, l.get("strike", S0), T, r, sig, l.get("tipo", "Call").lower())
            prem = float(l.get("premio", 0))
            diff = ((prem - bs) / bs * 100) if bs else 0
            rows.append([i, self.fmt.brl(S0), self.fmt.brl(l.get("strike")), self.fmt.num(T, 4), self.fmt.pct(r), self.fmt.pct(sig), self.fmt.brl(prem), self.fmt.brl(bs), f"{diff:+.1f}%"])
        if len(rows) == 1:
            rows.append(["-", self.fmt.brl(S0), "-", self.fmt.num(T, 4), self.fmt.pct(r), self.fmt.pct(getattr(self.s, "vol_ewma", 0)), "-", "-", "-"])
        story.append(self._table(rows, widths=[1.2,2.2,2.2,1.4,1.8,1.8,2.5,2.2,1.9], accent="accent2"))
        story.append(self._p("Formula usada: C = S*N(d1) - K*e^(-rT)*N(d2); P = K*e^(-rT)*N(-d2) - S*N(-d1). A auditoria compara o premio inserido pelo usuario com o premio teorico calculado pelas premissas correntes."))
        fig = self._fig_black_scholes()
        if fig:
            story.append(self._chart_image(fig, "black_scholes", width_cm=17.2))
        story.append(PageBreak())
        return story

    def _monte_carlo_section(self):
        story = self._section_title("Monte Carlo")
        S0 = self._spot_ini() or self._spot_atual() or 1
        sigma = float(getattr(self.s, "vol_ewma", 0) or 0.25)
        mu = float(getattr(self.s, "taxa_prefixada", 0) or 0)
        du = max(self._du(), 1)
        paths = self.eng.monte_carlo(S0, mu, sigma, du, n_sims=3500, seed=42)
        finals = paths[:, -1]
        ret = finals / S0 - 1
        var5 = np.percentile(ret, 5)
        es5 = ret[ret <= var5].mean() if np.any(ret <= var5) else var5
        try:
            payoff_terminal = self.s.payoff(finals)
        except Exception:
            payoff_terminal = np.zeros_like(finals)
        cdi_p, cdi_r, ipca_p, ipca_r, ret_caixa, ret_carrego = self._benchmark_values()
        resultado_total_mc = ret_caixa + payoff_terminal
        rows = [
            ["Parametro", "Valor", "Interpretacao"],
            ["S0 simulado", self.fmt.brl(S0), self._spot_ini_source_label()],
            ["Horizonte temporal", f"{du} DU", "Sempre data_inicio→data_vencimento"],
            ["Lote padrao", f"{int(self._aloc_real().get('lote',100))} opcoes", "Restricao operacional"],
            ["Estruturas simuladas", str(int(self._aloc_real().get('qtd_estruturas',0))), "Quantidade inteira executavel"],
            ["Capital derivativo real", self.fmt.brl(self._aloc_real().get('capital_derivativo_real',0)), "Alocacao efetiva em opcoes"],
            ["Caminhos", "3.500", "Simulacao gerada para o PDF"],
            ["Seed", "42", "Reprodutibilidade"],
            ["Drift", self.fmt.pct(mu), "Taxa de crescimento esperada"],
            ["Sigma", self.fmt.pct(sigma), "Volatilidade anual"],
            ["Media terminal", self.fmt.brl(np.mean(finals)), "Centro da distribuicao"],
            ["Mediana terminal", self.fmt.brl(np.median(finals)), "Ponto central robusto"],
            ["P5 / P95", f"{self.fmt.brl(np.percentile(finals,5))} / {self.fmt.brl(np.percentile(finals,95))}", "Faixa de risco"],
            ["VaR 5% spot", f"{var5*100:.2f}%", "Perda relativa no percentil 5"],
            ["Expected Shortfall spot", f"{es5*100:.2f}%", "Media das piores caudas"],
            ["E[Payoff terminal]", self.fmt.brl(float(np.mean(payoff_terminal))), "Media do payoff da estrutura nos cenarios MC"],
            ["E[Resultado total]", self.fmt.brl(float(np.mean(resultado_total_mc))), "Carrego caixa + payoff terminal MC"],
            ["Prob. bater CDI", f"{(resultado_total_mc >= cdi_r).mean()*100:.1f}%", "Probabilidade MC de superar benchmark CDI"],
            ["Prob. bater IPCA", f"{(resultado_total_mc >= ipca_r).mean()*100:.1f}%", "Probabilidade MC de superar benchmark IPCA"],
            ["Prob. alta", f"{(finals>S0).mean()*100:.1f}%", "Probabilidade terminal acima do S0"],
        ]
        story.append(self._table(rows, widths=[4.5,4.2,8.5], accent="accent"))
        fig = self._fig_monte_carlo(paths, finals, S0)
        if fig:
            story.append(self._chart_image(fig, "monte_carlo", width_cm=17.2))
        story.append(PageBreak())
        return story

    def _markov_regime_section(self):
        story = self._section_title("Regime Quant / Markov Stress")
        res = self._ensure_markov_result()
        if not res:
            story.append(self._p("Regime Quant nao executado: carregue um ativo com historico minimo de 65 pregoes para habilitar D-1/D-5/D-20/D-60, drawdown e matriz Markov."))
            story.append(PageBreak())
            return story

        snap = res.get("feature_snapshot", {}) or {}
        met = res.get("metrics", {}) or {}
        spot_pdf = self._spot_atual()
        spot_mkv = float(res.get("spot", 0) or 0)
        sync_ok = abs(spot_pdf - spot_mkv) <= max(0.01, 0.0005 * max(spot_pdf, 1.0))

        cards = [
            ("Regime D0", str(res.get("initial_state_label", "-")), str(res.get("initial_source", "-")), "warning" if res.get("initial_state_label") in ("Stress Agudo", "Risk-off") else "accent"),
            ("Spot sync", "OK" if sync_ok else "DIVERG.", f"Open {self.fmt.brl(spot_pdf)} | Markov {self.fmt.brl(spot_mkv)}", "positive" if sync_ok else "negative"),
            ("D-1 / D-5", f"{snap.get('r1',0)*100:.2f}% / {snap.get('r5',0)*100:.2f}%", "choque imediato e semanal", "accent"),
            ("D-20 / D-60", f"{snap.get('r20',0)*100:.2f}% / {snap.get('r60',0)*100:.2f}%", "tendencia e ciclo", "purple"),
            ("Drawdown 20/60", f"{snap.get('dd20',0)*100:.2f}% / {snap.get('dd60',0)*100:.2f}%", "pressao acumulada", "negative"),
            ("Persist. defensiva", f"{met.get('avg_riskoff_or_stress_share',0)*100:.1f}%", "Stress/Risk-off medio no caminho", "negative" if met.get('avg_riskoff_or_stress_share',0) >= 0.45 else "neutral"),
            ("P final defensivo", f"{met.get('prob_riskoff_or_stress_final',0)*100:.1f}%", "Stress ou Risk-off no horizonte", "warning"),
            ("Preco esperado", self.fmt.brl(met.get("expected_price", 0)), f"P5 {self.fmt.brl(met.get('p05',0))} | P95 {self.fmt.brl(met.get('p95',0))}", "accent"),
        ]
        pm = res.get("pnl_metrics") or {}
        if pm:
            cards.extend([
                ("P&L Markov medio", self.fmt.brl(pm.get("mean", 0)), f"P5 {self.fmt.brl(pm.get('p05',0))} | P50 {self.fmt.brl(pm.get('p50',0))}", "positive" if pm.get("mean",0) >= 0 else "negative"),
                ("Prob. P&L negativo", f"{pm.get('prob_negative',0)*100:.1f}%", "payoff terminal condicionado aos regimes", "negative" if pm.get('prob_negative',0) > 0.35 else "neutral"),
            ])
        story.append(self._cards_grid(cards, columns=4))
        story.append(Spacer(1, 0.25*cm))
        story.append(self._p(self._markov_exec_text(res)))

        rows = [["Estado origem", "N trans.", "Peso efetivo"] + list(res.get("state_labels", []))]
        labels = list(res.get("state_labels", []))
        mat = np.asarray(res.get("transition_matrix"), dtype=float)
        obs = res.get("transition_obs_by_state", [0]*len(labels))
        eff = res.get("transition_weight_by_state", [0]*len(labels))
        for i, lab in enumerate(labels):
            rows.append([lab, int(obs[i]) if i < len(obs) else 0, f"{float(eff[i]) if i < len(eff) else 0:.1f}"] + [f"{mat[i,j]*100:.1f}%" for j in range(len(labels))])
        story.append(Paragraph("Matriz de transicao ponderada por recencia", self.styles["h2"]))
        story.append(self._table(rows, widths=[3.0,1.4,1.7,2.0,2.0,2.0,2.0,2.0], accent="accent2"))

        rows2 = [["Regime final", "Prob.", "Preco medio", "P5", "P50", "P95"]]
        p_by = res.get("price_by_final_state", {}) or {}
        hp = np.asarray(res.get("horizon_probs", []), dtype=float)
        for i, lab in enumerate(labels):
            d = p_by.get(lab, {}) or {}
            rows2.append([lab, f"{(hp[i] if i < len(hp) else 0)*100:.1f}%", self.fmt.brl(d.get("mean")), self.fmt.brl(d.get("p05")), self.fmt.brl(d.get("p50")), self.fmt.brl(d.get("p95"))])
        story.append(Spacer(1, 0.18*cm))
        story.append(Paragraph("Preco final condicionado ao regime final", self.styles["h2"]))
        story.append(self._table(rows2, widths=[3.4,1.7,3.0,3.0,3.0,3.0], accent="accent"))

        if res.get("pnl_by_final_state"):
            rows3 = [["Regime final", "N", "P&L medio", "P5", "P50", "P95"]]
            for lab, d in (res.get("pnl_by_final_state") or {}).items():
                rows3.append([lab, d.get("n", 0), self.fmt.brl(d.get("mean")), self.fmt.brl(d.get("p05")), self.fmt.brl(d.get("p50")), self.fmt.brl(d.get("p95"))])
            story.append(Spacer(1, 0.18*cm))
            story.append(Paragraph("P&L da estrutura condicionado ao regime final", self.styles["h2"]))
            story.append(self._table(rows3, widths=[3.4,1.2,3.2,3.0,3.0,3.0], accent="green"))

        fig = self._fig_markov_regime(res)
        if fig:
            story.append(Spacer(1, 0.25*cm))
            story.append(self._chart_image(fig, "regime_quant_markov", width_cm=17.2))
        story.append(PageBreak())
        return story

    def _lsm_section(self):
        story = self._section_title("LSM - Longstaff-Schwartz")
        story.append(self._p("O metodo Longstaff-Schwartz estima valor de exercicio antecipado por regressao dos fluxos de caixa futuros sobre bases polinomiais do ativo. Esta e uma das unicas secoes que pode usar a data presente como marco operacional de regressao/atualizacao; os demais modelos preservam o intervalo data_inicio→data_vencimento."))
        rows = [["Item", "Descricao"]]
        rows += [
            ["Regressao", "Base polinomial sobre o spot simulado em cada passo"],
            ["Continuidade otima", "Comparacao entre exercicio imediato e valor de continuacao"],
            ["Payoff antecipado", "Exercicio simulado quando payoff intrinseco supera continuacao"],
            ["Comparacao BS", "BS usado como referencia fechada europeia"],
            ["Comparacao MC", "MC terminal usado como estimativa de distribuicao"],
        ]
        story.append(self._table(rows, widths=[4.5, 12.7], accent="accent2"))
        fig = self._fig_lsm_proxy()
        if fig:
            story.append(self._chart_image(fig, "lsm_proxy", width_cm=17.2))
        story.append(PageBreak())
        return story


    def _americana_leg_intrinsic(self, S, leg):
        K = float(leg.get("strike", 0) or 0)
        if leg.get("tipo") == "Call":
            return np.maximum(np.asarray(S) - K, 0.0)
        return np.maximum(K - np.asarray(S), 0.0)

    def _americana_analyze_leg_pdf(self, paths, leg, r: float, degree: int, scale: float):
        """Versao headless da aba Americana para o PDF.

        Regra: nao usa book/lâmina. Simula exercicio + zeragem imediata do subjacente.
        Compra Call: compra no strike e zera vendendo no preco projetado.
        Compra Put: vende no strike e zera recomprando no preco projetado.
        Venda de opcao e tratada como assignment adverso.
        """
        n_sims, n_steps_plus = paths.shape
        n_steps = max(0, n_steps_plus - 1)
        dt = 1/252
        premio = float(leg.get("premio", 0) or 0)
        sign = 1.0 if leg.get("acao") == "Compra" else -1.0
        tipo = leg.get("tipo", "Call")
        intrinsic = self._americana_leg_intrinsic(paths, leg) * scale
        premium_total = premio * scale
        pnl_exercise = sign * intrinsic - sign * premium_total
        hold_vals = pnl_exercise[:, -1]
        hold_value = float(np.mean(hold_vals))
        day_curve = np.mean(pnl_exercise, axis=0)
        mc_best_day = int(np.argmax(day_curve[1:]) + 1) if n_steps >= 1 else 0
        mc_best_value = float(day_curve[mc_best_day]) if len(day_curve) else 0.0

        # Fronteira aproximada: preco no melhor dia MC onde exercer supera carregar o mesmo caminho.
        trigger_price = None
        trigger_rule = "Sem gatilho robusto"
        if n_steps >= 1:
            adv_mask = pnl_exercise[:, mc_best_day] > hold_vals
            trigger_count = int(np.sum(adv_mask))
            if trigger_count >= max(20, int(0.01 * n_sims)):
                adv_prices = paths[adv_mask, mc_best_day]
                if tipo == "Call":
                    trigger_price = float(np.percentile(adv_prices, 25))
                    trigger_rule = f"S >= R$ {trigger_price:,.2f}"
                else:
                    trigger_price = float(np.percentile(adv_prices, 75))
                    trigger_rule = f"S <= R$ {trigger_price:,.2f}"

        # LSM backward induction simples.
        cash = pnl_exercise[:, -1].copy()
        exercise_time = np.full(n_sims, n_steps, dtype=int)
        for t in range(n_steps - 1, 0, -1):
            itm = intrinsic[:, t] > 0
            if np.sum(itm) < max(8, degree + 2):
                cash *= np.exp(-r * dt)
                continue
            X = paths[itm, t]
            Y = cash[itm] * np.exp(-r * dt)
            try:
                coeff = np.polyfit(X, Y, int(degree))
                cont = np.polyval(coeff, X)
            except Exception:
                cont = np.full_like(X, np.nanmean(Y))
            ex_val = pnl_exercise[itm, t]
            ex_now = ex_val > cont
            idx_itm = np.where(itm)[0]
            chosen = idx_itm[ex_now]
            cash[chosen] = pnl_exercise[chosen, t]
            exercise_time[chosen] = t
            not_chosen = np.setdiff1d(np.arange(n_sims), chosen, assume_unique=False)
            cash[not_chosen] *= np.exp(-r * dt)

        lsm_value = float(np.mean(cash))
        prob_early = float(np.mean(exercise_time < n_steps)) if n_steps > 0 else 0.0
        lsm_best_day = int(round(float(np.median(exercise_time)))) if len(exercise_time) else 0
        lsm_prefers_maturity = (lsm_best_day >= n_steps) or (prob_early < 0.05)
        gain_lsm = lsm_value - hold_value
        gain_mc = mc_best_value - hold_value
        if gain_lsm > 0.01 and not lsm_prefers_maturity:
            leg_signal = "Monitorar gatilho"
        elif gain_lsm > 0.01 and lsm_prefers_maturity:
            leg_signal = "Ganho concentrado no vencimento"
        elif gain_mc > 0.01:
            leg_signal = "Janela MC; LSM nao confirma"
        else:
            leg_signal = "Carregar vencimento"
        return {
            "leg": leg,
            "mc_best_day": mc_best_day,
            "lsm_best_day": lsm_best_day,
            "mc_best_value": mc_best_value,
            "lsm_value": lsm_value,
            "hold_value": hold_value,
            "gain_lsm": gain_lsm,
            "gain_mc": gain_mc,
            "prob_early": prob_early,
            "exercise_time": exercise_time,
            "day_curve_mc": day_curve,
            "trigger_rule": trigger_rule,
            "leg_signal": leg_signal,
            "lsm_prefers_maturity": bool(lsm_prefers_maturity),
        }

    def _americana_compute(self):
        aloc = self._aloc_real()
        if not getattr(self.s, "legs", None) or int(aloc.get("qtd_estruturas", 0) or 0) <= 0:
            return None
        S0 = self._spot_ini() or self._spot_atual() or 1.0
        r = float(getattr(self.s, "taxa_prefixada", 0.0) or 0.0)
        sig = float(getattr(self.s, "vol_ewma", 0.0) or 0.0)
        if sig <= 0:
            sig = 0.25
        days = max(1, int(self._du()))
        sims = 3500
        seed = 42
        degree = 2
        paths = self.eng.monte_carlo(S0, r, sig, days, sims, seed)
        scale_base = int(aloc.get("lote", 100) or 100) * int(aloc.get("qtd_estruturas", 0) or 0)
        results = []
        for i, leg in enumerate(self.s.legs, start=1):
            scale = scale_base * float(leg.get("qty", 1) or 1)
            res = self._americana_analyze_leg_pdf(paths, leg, r, degree, scale)
            # v6.7: defesa de auditoria — nenhum dia da Americana pode exceder DU modelo.
            res["mc_best_day"] = min(max(0, int(res.get("mc_best_day", 0))), days)
            res["lsm_best_day"] = min(max(0, int(res.get("lsm_best_day", 0))), days)
            if "exercise_time" in res:
                res["exercise_time"] = np.clip(res["exercise_time"], 0, days)
            res["idx"] = i
            res["scale"] = scale
            results.append(res)
        hold_total = float(sum(r0["hold_value"] for r0 in results))
        lsm_total = float(sum(r0["lsm_value"] for r0 in results))
        mc_total = float(sum(r0["mc_best_value"] for r0 in results))
        gain = lsm_total - hold_total
        gain_mc = mc_total - hold_total
        prob_early = float(np.mean([r0["prob_early"] for r0 in results])) if results else 0.0
        best_lsm_day = int(round(np.median([r0["lsm_best_day"] for r0 in results]))) if results else 0
        best_mc_day = int(round(np.median([r0["mc_best_day"] for r0 in results]))) if results else 0
        maturity_count = sum(1 for r0 in results if r0.get("lsm_prefers_maturity"))
        prob_before = prob_early
        prob_maturity = 1.0 - prob_before
        call_triggers = [r0.get("trigger_rule") for r0 in results if r0.get("leg", {}).get("tipo") == "Call" and r0.get("trigger_rule") != "Sem gatilho robusto"]
        put_triggers = [r0.get("trigger_rule") for r0 in results if r0.get("leg", {}).get("tipo") == "Put" and r0.get("trigger_rule") != "Sem gatilho robusto"]
        trigger_summary = []
        if call_triggers:
            trigger_summary.append("Call " + call_triggers[0])
        if put_triggers:
            trigger_summary.append("Put " + put_triggers[0])
        trigger_summary = " | ".join(trigger_summary) if trigger_summary else "Sem gatilho robusto"
        if gain > 0.01 and prob_early >= 0.10 and maturity_count < len(results):
            decision = "MONITORAR GATILHO"
            signal = "LSM antecipa; exercer apenas se a fronteira de preco for atingida."
            criterion = "Fronteira ativa antes do vencimento."
            dashboard_reason = "monitorar fronteira; nao e ordem automatica"
        elif gain > 0.01 and maturity_count >= len(results):
            decision = "CARREGAR"
            signal = "LSM melhora o valor, mas o exercicio fica concentrado no vencimento."
            criterion = "Ganho sem janela antecipada robusta."
            dashboard_reason = "ganho concentrado no vencimento"
        elif gain_mc > 0.01:
            decision = "JANELA PROJETADA"
            signal = "Monte Carlo mostra janela favoravel, mas LSM nao confirma exercicio antecipado robusto."
            criterion = "Monitorar, nao executar automaticamente."
            dashboard_reason = "janela MC sem confirmacao LSM"
        else:
            decision = "CARREGAR"
            signal = "Sem vantagem robusta de exercicio antecipado."
            criterion = "Carregar ate vencimento."
            dashboard_reason = "sem vantagem antecipada robusta"
        return {
            "paths": paths,
            "results": results,
            "hold_total": hold_total,
            "lsm_total": lsm_total,
            "mc_total": mc_total,
            "gain": gain,
            "gain_mc": gain_mc,
            "prob_early": prob_early,
            "prob_before": prob_before,
            "prob_maturity": prob_maturity,
            "trigger_summary": trigger_summary,
            "dashboard_reason": dashboard_reason,
            "best_lsm_day": best_lsm_day,
            "best_mc_day": best_mc_day,
            "decision": decision,
            "signal": signal,
            "criterion": criterion,
        }

    def _americana_section(self):
        story = self._section_title("Americana - Exercicio antecipado com zeragem")
        data = self._americana_compute()
        if data is None:
            story.append(self._p("Analise Americana indisponivel: nao ha estrutura executavel por lote ou nao ha pernas cadastradas."))
            return story
        rows = [["Metrica", "Valor", "Leitura"]]
        rows += [
            ["Decisao", data["decision"], data["signal"]],
            ["MC melhor dia", f"DU {data['best_mc_day']}", "Melhor janela media por Monte Carlo"],
            ["LSM melhor dia", f"DU {data['best_lsm_day']}", "Mediana do dia otimo por regressao"],
            ["Carregar vencimento", self.fmt.brl(data["hold_total"]), "P&L esperado se levar ate vencimento"],
            ["Janela MC", self.fmt.brl(data["mc_total"]), "Soma das melhores janelas medias por perna"],
            ["Valor LSM", self.fmt.brl(data["lsm_total"]), "Valor estimado por regressao de exercicio"],
            ["Ganho LSM vs carregar", self.fmt.brl(data["gain"]), data["criterion"]],
            ["Prob. antes do venc.", f"{data.get('prob_before', 0)*100:.1f}%", "Exercicio projetado antes do vencimento"],
            ["Prob. no vencimento", f"{data.get('prob_maturity', 0)*100:.1f}%", "Exercicio/valor concentrado no vencimento"],
            ["Gatilho agregado", data.get("trigger_summary", "Sem gatilho robusto"), "Fronteira de preco por perna"],
        ]
        story.append(self._table(rows, widths=[4.7,4.0,8.5], accent="accent2"))
        leg_rows = [["Perna", "Tipo", "Acao", "K", "MC dia", "LSM dia", "Gatilho", "Valor LSM", "Sinal"]]
        for r0 in data["results"]:
            leg = r0["leg"]
            leg_rows.append([
                r0.get("idx"), leg.get("tipo"), leg.get("acao"), self.fmt.brl(leg.get("strike", 0)),
                f"DU {r0['mc_best_day']}", f"DU {r0['lsm_best_day']}", r0.get("trigger_rule", "-"),
                self.fmt.brl(r0.get("lsm_value", 0)), r0.get("leg_signal", "-")
            ])
        story.append(Spacer(1, 0.2*cm))
        story.append(self._table(leg_rows, widths=[1.3,1.8,1.9,2.4,1.6,1.7,3.5,2.2,3.2], accent="accent3"))
        story.append(self._p("Leitura: esta secao nao simula venda da opcao no book. Ela projeta o papel, calcula exercicio com zeragem imediata do subjacente e compara contra carregar ate o vencimento. Quando o melhor dia LSM cai no vencimento, a decisao deve continuar como carregar, mesmo que o valor LSM seja ligeiramente maior."))
        story.append(PageBreak())
        fig1 = self._fig_americana(data, part=1)
        if fig1:
            story.append(self._chart_image(fig1, "americana_mc_exercicio", width_cm=17.2, height_cm=11.8))
        story.append(PageBreak())
        fig2 = self._fig_americana(data, part=2)
        if fig2:
            story.append(self._chart_image(fig2, "americana_lsm_decisao", width_cm=17.2, height_cm=11.8))
        story.append(PageBreak())
        return story

    def _volatilidade_section(self):
        story = self._section_title("Volatilidade")
        jpm = getattr(self.s, "jpm_vols", {}) or {}
        rows = [
            ["Metrica", "Valor", "Leitura"],
            ["EWMA", self.fmt.pct(getattr(self.s, "vol_ewma", 0)), "Peso maior para eventos recentes"],
            ["HV 21d", self.fmt.pct(getattr(self.s, "vol_hv21", 0)), "Volatilidade historica curta"],
            ["JPM 1d", f"{jpm.get('vol_1d_pct', 0):.4f}%", "Vol diaria RiskMetrics"],
            ["JPM 10d", f"{jpm.get('vol_10d_pct', 0):.3f}%", "Escala raiz do tempo"],
            ["JPM anual", f"{jpm.get('vol_anual_pct', 0):.2f}%", "Vol anualizada"],
        ]
        story.append(self._table(rows, widths=[4.2,4.2,8.8], accent="green"))
        story.append(self._p("Diagnostico: " + self._vol_diag()))
        fig = self._fig_volatility_history()
        if fig:
            story.append(self._chart_image(fig, "volatilidade", width_cm=17.2))
        return story

    def _smile_lagrange_section(self):
        story = self._section_title("Curva de volatilidade - Smile / Skew / Convexidade")
        rows = [["No", "Strike", "Vol", "Funcao"]]
        spot = self._spot_ini() or self._spot_atual() or 1
        if getattr(self, "_pdf_lagrange_nodes_k", None) is not None:
            ks = self._pdf_lagrange_nodes_k
            vs = self._pdf_lagrange_nodes_v
        elif getattr(self.s, "lagrange_auto_ready", False) and getattr(self.s, "lagrange_auto_nodes_k", None) is not None:
            ks = self.s.lagrange_auto_nodes_k
            vs = self.s.lagrange_auto_nodes_v
        else:
            ks, vs = self.eng.lagrange_3nodes(spot, getattr(self.s, "lag_vol_atm", 0.25), getattr(self.s, "lag_skew_otm", 0), getattr(self.s, "lag_skew_itm", 0))
        labels = ["P10 / wing put", "ATM / centro", "P90 / wing call"]
        for i, (k, v) in enumerate(zip(ks, vs), 1):
            rows.append([i, self.fmt.brl(k), self.fmt.pct(v), labels[i-1]])
        story.append(self._table(rows, widths=[1.5,4.0,3.0,8.7], accent="accent2"))
        story.append(self._p("Interpretacao automatica: " + self._smile_interpretation() + " Regra: Lagrange pode usar marco presente apenas para atualizacao/regressao da curva; o horizonte-base segue data_inicio→vencimento."))
        fig = self._fig_smile(ks, vs)
        if fig:
            story.append(self._chart_image(fig, "smile_lagrange", width_cm=17.2))
        story.append(PageBreak())
        return story

    def _breakeven_payoff_section(self):
        story = self._section_title("Break-even e Payoffs")
        sr, pf, mx, mn, be_inf, be_sup = self._payoff_stats()
        rows = [
            ["Metrica", "Valor", "Interpretacao"],
            ["Payoff maximo", self.fmt.brl(mx), "Maximo no range analisado"],
            ["Payoff minimo", self.fmt.brl(mn), "Minimo no range analisado"],
            ["Break-even inferior", self.fmt.brl(be_inf), "Primeiro cruzamento com zero"],
            ["Break-even superior", self.fmt.brl(be_sup), "Ultimo cruzamento com zero"],
            ["S0 modelo", self.fmt.brl(self._spot_ini()), "Referencia de payoff no vencimento"],
        ]
        story.append(self._table(rows, widths=[4.6,4.2,8.4], accent="accent3"))
        fig = self._fig_payoff(benchmark=True)
        if fig:
            story.append(self._chart_image(fig, "payoff_benchmark", width_cm=17.2))
        return story

    def _comparativos_section(self):
        story = self._section_title("Comparativos CDI/IPCA")
        cdi_p, cdi_r, ipca_p, ipca_r, ret_caixa, ret_total = self._benchmark_values()
        alvo_cdi, alvo_ipca, be_cdi, be_ipca = self._benchmark_breakevens_values()
        rows = [
            ["Benchmark", "Periodo", "Valor R$", "Resultado"],
            ["CDI", self.fmt.pct(cdi_p, 4), self.fmt.brl(cdi_r), "Bate" if ret_total >= cdi_r else "Perde"],
            ["IPCA", self.fmt.pct(ipca_p, 4), self.fmt.brl(ipca_r), "Protege" if ret_total >= ipca_r else "Nao protege"],
            ["Operacao", f"{ret_total/getattr(self.s,'caixa_total',1)*100:.2f}%", self.fmt.brl(ret_total), "Caixa + premio liquido"],
        ]
        story.append(self._table(rows, widths=[4.0,4.0,4.5,4.7], accent="green"))
        be_rows = [
            ["Alvo", "Payoff intrinseco necessario", "Spots de break-even"],
            ["CDI", self.fmt.brl(alvo_cdi), self._fmt_benchmark_bes(be_cdi)],
            ["IPCA", self.fmt.brl(alvo_ipca), self._fmt_benchmark_bes(be_ipca)],
        ]
        story.append(self._table(be_rows, widths=[2.4,5.2,9.6], accent="accent3"))
        story.append(self._p("Leitura: o carrego inicial considera caixa prefixado + premio liquido. Para bater CDI/IPCA no vencimento, o payoff intrinseco dos derivativos precisa cobrir o benchmark, o retorno do caixa e o premio liquido ja pago/recebido. Em estrutura bidirecional comprada, isso exige movimento suficiente para cima ou para baixo fora da zona central."))
        return story

    def _diagnostico_quantitativo(self):
        story = self._section_title("Diagnostico quantitativo")
        diagnostics = [
            self._executive_diagnostic(),
            self._vol_diag(),
            self._smile_interpretation(),
            self._markov_exec_text(),
            "Premissas temporais usam DU/252; Regime Quant usa a cotacao carregada do papel para diagnostico atual de stress, sem alterar BS/MC/LSM.",
        ]
        rows = [["Severidade", "Diagnostico quantitativo"]]
        for d in diagnostics:
            sev = "Alerta" if any(k in d.lower() for k in ["revis", "nao", "diverg", "baixa", "elevada"]) else "OK"
            # Sem truncar: a frase completa deve aparecer, com quebra de linha natural.
            rows.append([sev, d])
        story.append(self._table(rows, widths=[2.2, 15.0], accent="yellow"))
        return story

    def _auditoria_tecnica(self):
        story = self._section_title("Auditoria tecnica")
        rows = [
            ["Parametro", "Valor", "Regra de auditoria"],
            ["Modelo de precificacao", "Black-Scholes europeu", "Referencia teorica para premio/gregas"],
            ["T", f"{self._T():.4f} anos", "DU_MODELO / 252 = data_inicio→data_vencimento"],
            ["S0", self.fmt.brl(self._spot_ini()), "Preco na data_inicio"],
            ["Vol base", self.fmt.pct(getattr(self.s, "vol_ewma", 0)), "EWMA RiskMetrics"],
            ["Smile", "Lagrange 3 nos", "P10/ATM/P90 ou manual"],
            ["Taxa livre de risco", self.fmt.pct(getattr(self.s, "taxa_prefixada", 0)), "Usada em BS/MC/LSM"],
            ["CDI", self.fmt.pct(getattr(self.s, "cdi_aa", 0)), "Benchmark, nao taxa de desconto"],
            ["IPCA", self.fmt.pct(getattr(self.s, "ipca_aa", 0)), "Benchmark inflacionario"],
            ["Fonte de dados", "Yahoo Finance + BCB SGS", "Dependente de disponibilidade externa"],
            ["Lote operacional", f"{int(self._aloc_real().get('lote',100))} opcoes", "Payoff e premio escalam por lote"],
            ["Estruturas inteiras", str(int(self._aloc_real().get('qtd_estruturas',0))), "Sem compra fracionaria de estrutura"],
        ]
        mr = self._ensure_markov_result()
        if mr:
            rows.extend([
                ["Regime Quant", mr.get("initial_state_label", "-"), "Classificacao D0 por retornos D-1/D-5/D-20/D-60, vol, drawdown e medias"],
                ["Spot Markov", self.fmt.brl(mr.get("spot", 0)), "Deve bater com a cotacao carregada/Open COE, nao com S0 historico da operacao"],
                ["Amostra Markov", f"{int(sum(mr.get('transition_obs_by_state', [])))} transicoes", "Matriz ponderada por recencia; peso efetivo aparece na secao Regime Quant"],
            ])
        story.append(self._table(rows, widths=[4.6,5.2,7.4], accent="accent2"))
        story.append(PageBreak())
        return story

    def _manual_interpretacao(self, include_pagebreak: bool = True):
        story = self._section_title("Manual de interpretacao")
        manual = [
            ("Regra temporal da estrutura", "BS, MC, payoff, caixa, CDI/IPCA e auditoria devem usar exclusivamente o intervalo data_inicio→data_vencimento. A data presente nao altera T nem S0. Ela so pode aparecer em LSM e Lagrange quando servir como marco de regressao ou atualizacao operacional."),
            ("Estruturador", f"Estrutura preparada por {self.config.structurer_name}. Esse nome deve aparecer em todos os relatorios, manuais e abas operacionais para rastreabilidade interna."),
            ("Smile de volatilidade", "Eixo X representa strikes; eixo Y representa volatilidade implicita. Smile flat indica volatilidade semelhante entre strikes. Smile inclinado indica assimetria de risco. Convexidade alta nas pontas sugere wing risk."),
            ("Grafico de payoff", "Mostra o resultado financeiro da estrutura no vencimento ja escalado pela quantidade inteira de estruturas executaveis, respeitando lote padrao de opcoes. A linha zero separa lucro e perda."),
            ("Alocacao por lotes", "O orcamento derivativo nao e necessariamente igual ao capital executado. O sistema calcula custo por estrutura, quantidade inteira compravel, capital real usado e sobra realocada ao caixa."),
            ("Monte Carlo", "Caminhos simulados projetam possiveis trajetorias do ativo. O histograma terminal mostra a distribuicao de precos no vencimento. Percentis medem dispersao e risco de cauda."),
            ("Regime Quant / Markov Stress", "Classifica o estado estatistico atual do papel usando D-1, D-5, D-20, D-60, volatilidade, drawdown e medias moveis. A matriz de transicao e ponderada por recencia e serve como overlay de stress, nao como promessa de preco."),
            ("Black-Scholes", "Calcula premio teorico e gregas com S0, K, T, r e sigma. Divergencias contra premio inserido indicam premio operacional diferente do teorico."),
            ("LSM", "Estima valor por regressao em caminhos simulados. Serve para comparar valor de continuacao, payoff esperado e probabilidade de exercicio por perna."),
            ("Americana", "Analisa exercicio antecipado com zeragem imediata do subjacente. Nao usa book/lâmina; compara carregar ate vencimento contra janelas projetadas por MC e LSM."),
            ("CDI/IPCA", "CDI mede benchmark financeiro; IPCA mede protecao inflacionaria. A operacao pode perder no carrego inicial quando o premio liquido consome o rendimento do caixa; no vencimento, ela so bate o benchmark se o payoff dos derivativos superar a zona de break-even."),
        ]
        for title, body in manual:
            story.append(Paragraph(title, self.styles["h2"]))
            story.append(self._p(body))
        if include_pagebreak:
            story.append(PageBreak())
        return story

    def _glossario_tecnico(self, include_pagebreak: bool = False):
        story = self._section_title("Glossario tecnico")
        terms = [
            ("EWMA", "Volatilidade com media movel exponencial, dando mais peso aos retornos recentes."),
            ("HV", "Volatilidade historica observada em uma janela de retornos."),
            ("IV", "Volatilidade implicita extraida de precos de opcoes."),
            ("Skew", "Inclinacao da curva de volatilidade entre strikes."),
            ("Convexidade", "Curvatura da curva de volatilidade ou do payoff."),
            ("Smile", "Formato da curva de volatilidade por strike."),
            ("Delta", "Sensibilidade do preco da opcao ao spot."),
            ("Gamma", "Sensibilidade do delta ao spot."),
            ("Theta", "Sensibilidade ao tempo."),
            ("Vega", "Sensibilidade a volatilidade."),
            ("Rho", "Sensibilidade a taxa de juros."),
            ("Drift", "Taxa esperada de crescimento no modelo estocastico."),
            ("VaR", "Perda estimada em determinado percentil."),
            ("Expected Shortfall", "Media das perdas alem do VaR."),
            ("Monte Carlo", "Simulacao de cenarios aleatorios para precos futuros."),
            ("Cadeia de Markov", "Modelo de transicao entre estados discretos. Aqui os estados sao regimes do ativo: Stress, Risk-off, Neutro, Risk-on e Euforia."),
            ("Persistencia de regime", "Percentual medio do caminho simulado que permanece em Stress ou Risk-off, excluindo a tautologia de contar o proprio D0."),
            ("LSM", "Longstaff-Schwartz, metodo de regressao para opcoes com exercicio antecipado."),
            ("RiskMetrics", "Metodologia EWMA popularizada pelo J.P. Morgan."),
            ("Black-Scholes", "Modelo fechado de precificacao de opcoes europeias."),
            ("Break-even", "Preco em que resultado se iguala a zero ou a um benchmark."),
            ("Moneyness", "Relacao entre spot e strike."),
            ("Exercicio antecipado", "Decisao de exercer antes do vencimento quando a fronteira projetada torna o resultado superior a carregar."),
            ("Zeragem imediata", "Apos exercer a opcao, a posicao no subjacente e encerrada no preco projetado; nao e venda da opcao no book."),
        ]
        rows = [["Termo", "Definicao"]] + terms
        story.append(self._table(rows, widths=[4.2, 13.0], accent="accent"))
        if include_pagebreak:
            story.append(PageBreak())
        return story

    def _conclusao_executiva(self):
        story = self._section_title("Conclusao executiva")
        story.append(self._p(self._executive_diagnostic()))
        story.append(self._p(self._markov_exec_text()))
        story.append(self._p("A leitura final deve combinar: alocacao de caixa, custo liquido dos derivativos, faixa de break-even, volatilidade projetada, Regime Quant / Markov Stress e comparativo contra CDI/IPCA. O relatorio preserva o texto auditavel original no anexo para conferencia."))
        return story

    def _anexo_resumo_auditavel(self):
        story = self._section_title("Anexo - resumo executivo auditavel")
        if not self.resumo_texto:
            story.append(self._p("Resumo textual nao gerado antes da exportacao."))
            return story

        import textwrap

        def is_separator(line: str) -> bool:
            stripped = line.strip()
            if not stripped:
                return False
            chars = set(stripped)
            return len(stripped) >= 20 and chars.issubset(set("=-*_|■═"))

        section_count = 0
        for raw in self.resumo_texto.splitlines():
            line = raw.rstrip()
            if not line.strip():
                story.append(Spacer(1, 0.08*cm))
                continue

            # Separadores gigantes viram uma linha fina limpa; não entram como texto denso.
            if is_separator(line):
                story.append(Spacer(1, 0.06*cm))
                story.append(self._rule())
                story.append(Spacer(1, 0.06*cm))
                continue

            clean = self._safe_inline(line, max_chars=None)
            # Cabeçalhos do resumo ficam mais legíveis e ajudam a quebrar o bloco auditável.
            is_heading = (clean.startswith("|") and clean.endswith("|") and len(clean) < 90) or clean.startswith("RESUMO EXECUTIVO")
            style = self.styles["h2"] if is_heading else self.styles["mono_audit"]
            width = 86 if not is_heading else 78
            wrapped = textwrap.wrap(clean, width=width, break_long_words=False, break_on_hyphens=False) or [clean]
            for chunk in wrapped:
                story.append(Paragraph(chunk, style))
            if is_heading:
                section_count += 1
                if section_count in {6, 11, 16}:
                    story.append(PageBreak())
        return story

    # ------------------------------------------------------------------
    # Figuras
    # ------------------------------------------------------------------
    def _fig_payoff(self, benchmark: bool = False):
        if Figure is None: return None
        S0 = self._spot_ini() or self._spot_atual() or 1
        sr, pf, mx, mn, be_inf, be_sup = self._payoff_stats()
        fig = Figure(figsize=(8.8, 4.6), dpi=120)
        fig.patch.set_facecolor(P["chart_bg"])
        ax = fig.add_subplot(111)
        ax.set_facecolor(P["panel"])
        ax.plot(sr, pf, color=P["accent"], linewidth=2.2, label="Payoff no vencimento")
        ax.fill_between(sr, pf, 0, where=pf>=0, color=P["green"], alpha=0.18)
        ax.fill_between(sr, pf, 0, where=pf<0, color=P["red"], alpha=0.18)
        ax.axhline(0, color=P["muted"], linewidth=0.8)
        ax.axvline(S0, color=P["yellow"], linestyle=":", label=f"S0 {S0:.2f}")
        for be in [be_inf, be_sup]:
            if np.isfinite(be): ax.axvline(be, color=P["accent3"], linestyle="--", linewidth=1.1, label=f"BE {be:.2f}")
        if benchmark:
            cdi_p, cdi_r, ipca_p, ipca_r, _, _ = self._benchmark_values()
            ax.axhline(cdi_r, color=P["green"], linestyle="--", linewidth=1.0, label="CDI R$")
            ax.axhline(ipca_r, color=P["accent2"], linestyle="--", linewidth=1.0, label="IPCA R$")
        ax.set_title("Payoff da Estrutura", color=P["accent"], fontsize=11)
        ax.set_xlabel("Spot no vencimento (R$)"); ax.set_ylabel("P&L (R$)")
        ax.tick_params(colors=P["muted"]); ax.grid(True, alpha=0.25); ax.legend(fontsize=7)
        return fig

    def _fig_black_scholes(self):
        if Figure is None: return None
        S0 = self._spot_ini() or 1; T = self._T() or 1/252; r = getattr(self.s, "taxa_prefixada", 0)
        legs = getattr(self.s, "legs", []) or []
        if not legs: return None
        leg = legs[0]
        K = leg.get("strike", S0); sig = leg.get("sigma", getattr(self.s, "vol_ewma", 0.25)); tp = leg.get("tipo", "Call").lower()
        spots = np.linspace(S0*0.55, S0*1.45, 220)
        prices = [self.eng.bs_price(x, K, T, r, sig, tp) for x in spots]
        fig = Figure(figsize=(8.8, 4.4), dpi=120); fig.patch.set_facecolor(P["chart_bg"])
        ax = fig.add_subplot(111); ax.set_facecolor(P["panel"])
        ax.plot(spots, prices, color=P["accent"], linewidth=2.2, label=f"Premio {tp.upper()}")
        ax.axvline(S0, color=P["yellow"], linestyle=":", label="S0")
        ax.axvline(K, color=P["accent3"], linestyle="--", label="K")
        ax.set_title("Superficie de Premio Black-Scholes", color=P["accent"], fontsize=11)
        ax.set_xlabel("Spot (R$)"); ax.set_ylabel("Premio teorico (R$)")
        ax.tick_params(colors=P["muted"]); ax.grid(True, alpha=0.25); ax.legend(fontsize=7)
        return fig

    def _fig_monte_carlo(self, paths, finals, S0):
        if Figure is None: return None
        fig = Figure(figsize=(8.8, 5.6), dpi=120); fig.patch.set_facecolor(P["chart_bg"])
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.34)
        ax1 = fig.add_subplot(gs[0, :]); ax1.set_facecolor(P["panel"])
        t = np.arange(paths.shape[1]); n_show = min(120, paths.shape[0])
        for i in range(n_show): ax1.plot(t, paths[i], color=P["accent"], alpha=0.035, linewidth=0.5)
        ax1.plot(t, np.median(paths, axis=0), color=P["yellow"], linewidth=2, label="Mediana")
        ax1.fill_between(t, np.percentile(paths,5,axis=0), np.percentile(paths,95,axis=0), color=P["accent2"], alpha=0.20, label="P5-P95")
        ax1.set_title("Trajetorias Monte Carlo", color=P["accent"], fontsize=10); ax1.set_xlabel("DU"); ax1.set_ylabel("Preco")
        ax1.tick_params(colors=P["muted"]); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=7)
        ax2 = fig.add_subplot(gs[1,0]); ax2.set_facecolor(P["panel"]); ax2.hist(finals, bins=55, color=P["accent2"], alpha=0.75)
        ax2.axvline(S0, color=P["yellow"], linestyle=":"); ax2.set_title("Histograma terminal", color=P["accent"], fontsize=9); ax2.tick_params(colors=P["muted"]); ax2.grid(True, alpha=0.22)
        ax3 = fig.add_subplot(gs[1,1]); ax3.set_facecolor(P["panel"]); sorted_f = np.sort(finals); cdf = np.arange(1,len(sorted_f)+1)/len(sorted_f)
        ax3.plot(sorted_f, cdf, color=P["green"], linewidth=2); ax3.set_title("Distribuicao acumulada", color=P["accent"], fontsize=9); ax3.tick_params(colors=P["muted"]); ax3.grid(True, alpha=0.22)
        return fig

    def _fig_lsm_proxy(self):
        if Figure is None: return None
        S0 = self._spot_atual() or self._spot_ini() or 1  # LSM pode usar marco presente por regra operacional
        sr, pf, *_ = self._payoff_stats()
        fig = Figure(figsize=(8.8, 4.2), dpi=120); fig.patch.set_facecolor(P["chart_bg"])
        ax = fig.add_subplot(111); ax.set_facecolor(P["panel"])
        ax.plot(sr, pf, color=P["accent"], linewidth=2, label="Payoff estrutura")
        ax.axvline(S0, color=P["yellow"], linestyle=":", label="Marco LSM / cotacao carregada")
        for l in getattr(self.s, "legs", []) or []:
            ax.axvline(l.get("strike", S0), color=P["accent3"], linestyle="--", alpha=0.7)
        ax.set_title("LSM - Leitura operacional por strikes e payoff", color=P["accent"], fontsize=10)
        ax.set_xlabel("Spot (R$)"); ax.set_ylabel("P&L (R$)"); ax.tick_params(colors=P["muted"]); ax.grid(True, alpha=0.25); ax.legend(fontsize=7)
        return fig

    def _fig_volatility_history(self):
        if Figure is None: return None
        raw_prices = getattr(self.s, "prices", [])
        prices = np.array(raw_prices, dtype=float) if raw_prices is not None else np.array([], dtype=float)
        if len(prices) < 5: return None
        ew = self.eng.ewma_series(prices, 0.94) * 100
        rets = np.diff(np.log(prices)); hv = np.array([np.std(rets[max(0,i-20):i+1])*np.sqrt(252)*100 for i in range(len(rets))])
        fig = Figure(figsize=(8.8, 4.3), dpi=120); fig.patch.set_facecolor(P["chart_bg"])
        ax = fig.add_subplot(111); ax.set_facecolor(P["panel"])
        ax.plot(ew, color=P["yellow"], linewidth=1.7, label="EWMA")
        ax.plot(hv, color=P["accent2"], linewidth=1.3, linestyle="--", label="HV 20d")
        ax.set_title("Comparacao EWMA vs HV", color=P["accent"], fontsize=10)
        ax.set_xlabel("Pregoes"); ax.set_ylabel("Vol a.a. (%)"); ax.tick_params(colors=P["muted"]); ax.grid(True, alpha=0.25); ax.legend(fontsize=7)
        return fig

    def _fig_smile(self, ks, vs):
        if Figure is None: return None
        spot = self._spot_ini() or self._spot_atual() or 1
        if getattr(self, "_pdf_lagrange_all_k", None) is not None:
            all_k = np.array(self._pdf_lagrange_all_k, dtype=float)
            all_v = np.array(self._pdf_lagrange_all_v, dtype=float)
        else:
            all_k = np.array(ks, dtype=float); all_v = np.array(vs, dtype=float)
        x = np.linspace(max(0.01, spot*0.72), spot*1.32, 350)
        try:
            y = self.eng.lagrange_interpolate(all_k, all_v, x)
        except Exception:
            y = np.interp(x, all_k, all_v)
        y = np.clip(y, 0.001, None)
        skew = np.gradient(y*100, x); conv = np.gradient(skew, x)
        fig = Figure(figsize=(8.8, 5.4), dpi=120); fig.patch.set_facecolor(P["chart_bg"])
        gs = gridspec.GridSpec(2,2,figure=fig,hspace=0.42,wspace=0.35)
        ax1 = fig.add_subplot(gs[0,:]); ax1.set_facecolor(P["panel"]); ax1.plot(x,y*100,color=P["accent2"],linewidth=2.4,label="Smile Lagrange"); ax1.scatter(all_k,all_v*100,color=P["yellow"],s=45,zorder=4,label="Nos"); ax1.axvline(spot,color=P["accent3"],linestyle=":",label="ATM")
        ax1.set_title("Smile de Volatilidade", color=P["accent"], fontsize=10); ax1.set_xlabel("Strike"); ax1.set_ylabel("Vol (%)"); ax1.tick_params(colors=P["muted"]); ax1.grid(True,alpha=0.25); ax1.legend(fontsize=7)
        ax2 = fig.add_subplot(gs[1,0]); ax2.set_facecolor(P["panel"]); ax2.plot(x,skew,color=P["red"],linewidth=1.8); ax2.axhline(0,color=P["muted"],linewidth=0.8); ax2.set_title("Skew dSigma/dK", color=P["accent"], fontsize=9); ax2.tick_params(colors=P["muted"]); ax2.grid(True,alpha=0.25)
        ax3 = fig.add_subplot(gs[1,1]); ax3.set_facecolor(P["panel"]); ax3.plot(x,conv,color=P["accent"],linewidth=1.8); ax3.axhline(0,color=P["muted"],linewidth=0.8); ax3.set_title("Convexidade d2Sigma/dK2", color=P["accent"], fontsize=9); ax3.tick_params(colors=P["muted"]); ax3.grid(True,alpha=0.25)
        return fig


    def _fig_americana(self, data: dict, part: int = 1):
        if Figure is None or not data:
            return None
        paths = data.get("paths")
        results = data.get("results", [])
        if paths is None or not len(results):
            return None
        days = np.arange(paths.shape[1])
        grid_col = P.get("border", P.get("muted", "#26324a"))
        fig = Figure(figsize=(9.2, 6.2), dpi=125)
        fig.patch.set_facecolor(P["chart_bg"])

        if part == 1:
            gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.42)
            ax1 = fig.add_subplot(gs[0, 0]); ax1.set_facecolor(P["panel"])
            for pth in paths[:120]:
                ax1.plot(days, pth, color=P["accent2"], alpha=0.06, linewidth=0.55)
            ax1.plot(days, np.median(paths, axis=0), color=P["yellow"], lw=2.0, label="Mediana MC")
            ax1.set_title("Monte Carlo - caminhos projetados do papel", color=P["accent"], fontsize=10.5, weight="bold")
            ax1.set_xlabel("DU"); ax1.set_ylabel("Preco do papel")
            ax1.legend(fontsize=7.2)

            ax2 = fig.add_subplot(gs[1, 0]); ax2.set_facecolor(P["panel"])
            for r0 in results:
                leg = r0["leg"]
                label = f"{leg.get('acao')} {leg.get('tipo')} K={float(leg.get('strike',0)):.2f}"
                ax2.plot(days, r0["day_curve_mc"], lw=1.8, label=label)
                ax2.axhline(r0["hold_value"], lw=0.9, alpha=0.55, linestyle="--", color=P["muted"])
                ax2.axvline(r0["mc_best_day"], lw=0.85, alpha=0.38, linestyle=":", color=P["yellow"])
            ax2.axhline(0, color=P["muted"], lw=0.9)
            ax2.set_title("Exercicio por dia - Monte Carlo versus carregar", color=P["accent"], fontsize=10.5, weight="bold")
            ax2.set_xlabel("DU"); ax2.set_ylabel("P&L exercicio + zeragem (R$)")
            ax2.legend(fontsize=7.2)
            fig.suptitle("Americana - MC e janela de exercicio", color=P["text"], fontsize=12.2, weight="bold")
            axes = [ax1, ax2]
        else:
            gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.42)
            ax3 = fig.add_subplot(gs[0, 0]); ax3.set_facecolor(P["panel"])
            bins = np.arange(0, paths.shape[1]+1)
            for r0 in results:
                leg = r0["leg"]
                ax3.hist(r0["exercise_time"], bins=bins, alpha=0.48, label=f"LSM {leg.get('tipo')}")
            ax3.axvline(paths.shape[1]-1, color=P["yellow"], linestyle="--", lw=1, alpha=0.85, label="Vencimento")
            ax3.set_title("Distribuicao do dia otimo - LSM", color=P["accent"], fontsize=10.5, weight="bold")
            ax3.set_xlabel("DU de exercicio"); ax3.set_ylabel("Frequencia")
            ax3.legend(fontsize=7.2)

            ax4 = fig.add_subplot(gs[1, 0]); ax4.set_facecolor(P["panel"])
            labels = ["Carregar", "Janela MC", "LSM", "Ganho LSM"]
            vals = [data.get("hold_total",0), data.get("mc_total",0), data.get("lsm_total",0), data.get("gain",0)]
            cols = [P["muted"], P["yellow"], P["accent2"], P["green"] if data.get("gain",0) > 0 else P["red"]]
            ax4.bar(labels, vals, color=cols)
            ax4.axhline(0, color=P["muted"], lw=0.9)
            ax4.set_title("Carregar vs janela MC vs LSM", color=P["accent"], fontsize=10.5, weight="bold")
            ax4.set_ylabel("P&L esperado (R$)")
            fig.suptitle("Americana - LSM e decisao operacional", color=P["text"], fontsize=12.2, weight="bold")
            axes = [ax3, ax4]

        for ax in axes:
            ax.tick_params(colors=P["muted"], labelsize=8.0)
            for spine in ax.spines.values():
                spine.set_color(grid_col)
            ax.xaxis.label.set_color(P["muted"])
            ax.yaxis.label.set_color(P["muted"])
            ax.grid(True, alpha=0.13, color=grid_col)
        return fig

    def _fig_markov_regime(self, res: dict):
        if Figure is None or not res:
            return None
        try:
            labels = list(res.get("state_labels", []))
            mat = np.asarray(res.get("transition_matrix"), dtype=float)
            finals = np.asarray(res.get("final_prices", []), dtype=float)
            pp = res.get("path_percentiles", {}) or {}
            horizon = int(res.get("horizon_days", max(self._du(), 1)))
            spot = float(res.get("spot", self._spot_atual()) or self._spot_atual() or 1)
            x = np.arange(horizon + 1)
            if len(labels) == 0 or mat.size == 0 or len(finals) == 0:
                return None
            fig = Figure(figsize=(9.2, 6.4), dpi=125)
            fig.patch.set_facecolor(P["chart_bg"])
            gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.34)

            ax1 = fig.add_subplot(gs[0, 0]); ax1.set_facecolor(P["panel"])
            im = ax1.imshow(mat * 100, cmap="Blues", vmin=0, vmax=max(1, float(np.max(mat * 100))))
            ax1.set_title("Matriz Markov P(i->j)", color=P["accent"], fontsize=9.5)
            ax1.set_xticks(range(len(labels))); ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.0)
            ax1.set_yticks(range(len(labels))); ax1.set_yticklabels(labels, fontsize=7.0)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax1.text(j, i, f"{mat[i,j]*100:.0f}%", ha="center", va="center", fontsize=6.5, color="#E2E8F0")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

            ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor(P["panel"])
            if all(k in pp for k in ("p05", "p95", "p10", "p90", "p50")):
                ax2.fill_between(x, pp["p05"], pp["p95"], color=P["accent2"], alpha=0.18, label="P5-P95")
                ax2.fill_between(x, pp["p10"], pp["p90"], color=P["accent"], alpha=0.14, label="P10-P90")
                ax2.plot(x, pp["p50"], color=P["yellow"], linewidth=1.8, label="Mediana")
            ax2.axhline(spot, color=P["muted"], linewidth=0.9, linestyle="--", label=f"Spot {spot:.2f}")
            ax2.set_title("Cone condicionado a regimes", color=P["accent"], fontsize=9.5)
            ax2.set_xlabel("DU"); ax2.set_ylabel("Preco")
            ax2.legend(fontsize=6.5)

            ax3 = fig.add_subplot(gs[1, 0]); ax3.set_facecolor(P["panel"])
            bins = min(55, max(18, len(finals)//80))
            ax3.hist(finals, bins=bins, color=P["accent2"], alpha=0.72, edgecolor=P["panel"])
            for pct, color, ls in [(5, P["red"], "--"), (50, P["yellow"], "-"), (95, P["green"], "--")]:
                v = np.percentile(finals, pct)
                ax3.axvline(v, color=color, linestyle=ls, linewidth=1.2, label=f"P{pct} {v:.2f}")
            ax3.axvline(spot, color=P["muted"], linewidth=0.9, linestyle=":")
            ax3.set_title("Distribuicao de preco final", color=P["accent"], fontsize=9.5)
            ax3.set_xlabel("Preco final"); ax3.set_ylabel("Freq.")
            ax3.legend(fontsize=6.5)

            ax4 = fig.add_subplot(gs[1, 1]); ax4.set_facecolor(P["panel"])
            probs = np.asarray(res.get("horizon_probs", []), dtype=float) * 100
            ax4.bar(labels, probs, color=P["accent"], alpha=0.80)
            ax4.set_title("Probabilidade de regime no horizonte", color=P["accent"], fontsize=9.5)
            ax4.set_ylabel("Prob. (%)")
            ax4.tick_params(axis="x", labelrotation=25, labelsize=7.0)
            for i, pval in enumerate(probs):
                ax4.text(i, pval + max(0.8, probs.max()*0.02), f"{pval:.1f}%", ha="center", fontsize=6.5, color=P["text"])

            for ax in [ax1, ax2, ax3, ax4]:
                ax.tick_params(colors=P["muted"], labelsize=7.0)
                ax.grid(True, alpha=0.16, color=P.get("border", "#26324a"))
                for spine in ax.spines.values():
                    spine.set_color(P.get("border", "#26324a"))
            return fig
        except Exception as ex:
            print(f"⚠️ Figura Markov PDF falhou: {ex}")
            return None

    # ------------------------------------------------------------------
    # Diagnosticos
    # ------------------------------------------------------------------
    def _infer_strategy_name(self) -> str:
        legs = getattr(self.s, "legs", []) or []
        if len(legs) == 2:
            tipos = {l.get("tipo") for l in legs}; acoes = {l.get("acao") for l in legs}; strikes = {round(float(l.get("strike",0)),2) for l in legs}
            if tipos == {"Call", "Put"} and len(strikes) == 1 and acoes == {"Compra"}:
                return "Straddle comprado"
            if tipos == {"Call", "Put"} and len(strikes) == 1 and acoes == {"Venda"}:
                return "Straddle vendido"
        if not legs: return "Sem pernas cadastradas"
        return f"Estrutura customizada com {len(legs)} perna(s)"

    def _executive_diagnostic(self) -> str:
        _, cdi_r, _, ipca_r, _, ret_total = self._benchmark_values()
        vol = float(getattr(self.s, "vol_ewma", 0) or 0)
        if ret_total < cdi_r:
            base = "No carrego inicial, a operacao fica abaixo do CDI porque o rendimento do caixa ainda precisa compensar o premio liquido dos derivativos; a superacao do benchmark depende do payoff terminal."
        else:
            base = "No carrego inicial, a operacao supera o CDI antes da contribuicao terminal do payoff."
        if ret_total < ipca_r:
            base += " Contra IPCA, a leitura inicial tambem depende da compensacao entre carrego, premio e payoff terminal."
        else:
            base += " Contra IPCA, a leitura inicial e positiva antes do payoff terminal."
        if vol > 0.5:
            base += " A volatilidade elevada aumenta dispersao terminal e torna os break-evens mais sensiveis."
        return base

    def _estimate_convexity(self) -> float:
        spot = self._spot_ini() or self._spot_atual() or 1
        try:
            if getattr(self, "_pdf_lagrange_nodes_k", None) is not None:
                ks = self._pdf_lagrange_nodes_k; vs = self._pdf_lagrange_nodes_v
            elif getattr(self.s, "lagrange_auto_ready", False):
                ks = self.s.lagrange_auto_nodes_k; vs = self.s.lagrange_auto_nodes_v
            else:
                ks, vs = self.eng.lagrange_3nodes(spot, getattr(self.s,"lag_vol_atm",0.25), getattr(self.s,"lag_skew_otm",0), getattr(self.s,"lag_skew_itm",0))
            x = np.linspace(spot*0.8, spot*1.2, 80); y = self.eng.lagrange_interpolate(ks, vs, x)
            return float(np.nanmean(np.gradient(np.gradient(y, x), x)))
        except Exception:
            return 0.0

    def _simple_var(self) -> float:
        try:
            _, pf, *_ = self._payoff_stats()
            return float(np.percentile(pf, 5))
        except Exception:
            return 0.0

    def _mc_payoff_var(self) -> float:
        """VaR operacional baseado em distribuição MC terminal, não em grade uniforme de spot."""
        try:
            S0 = self._spot_ini() or self._spot_atual() or 1
            du = max(self._du(), 1)
            sigma = float(getattr(self.s, "vol_ewma", 0) or 0.25)
            mu = float(getattr(self.s, "taxa_prefixada", 0) or getattr(self.s, "cdi_aa", 0) or 0)
            paths = self.eng.monte_carlo(S0, mu, sigma, du, n_sims=3500, seed=42)
            finals = paths[:, -1]
            pnl = self.s.payoff(finals)
            return float(np.percentile(pnl, 5))
        except Exception:
            return self._simple_var()


    def _mc_prob_beats(self, benchmark: str = "cdi") -> float:
        """Probabilidade MC do resultado total superar CDI/IPCA no intervalo data_inicio→vencimento."""
        try:
            S0 = self._spot_ini() or self._spot_atual() or 1
            du = max(self._du(), 1)
            sigma = float(getattr(self.s, "vol_ewma", 0) or 0.25)
            mu = float(getattr(self.s, "taxa_prefixada", 0) or getattr(self.s, "cdi_aa", 0) or 0)
            paths = self.eng.monte_carlo(S0, mu, sigma, du, n_sims=3500, seed=42)
            finals = paths[:, -1]
            try:
                payoff = self.s.payoff(finals)
            except Exception:
                payoff = np.zeros_like(finals)
            cdi_p, cdi_r, ipca_p, ipca_r, ret_caixa, _ = self._benchmark_values()
            result = ret_caixa + payoff
            target = cdi_r if str(benchmark).lower() == "cdi" else ipca_r
            return float(np.mean(result >= target) * 100)
        except Exception:
            return 0.0

    def _smile_interpretation(self) -> str:
        skew_otm = float(getattr(self, "_pdf_lagrange_skew_otm", getattr(self.s, "lagrange_skew_otm_auto", 0)) or getattr(self.s, "lag_skew_otm", 0) or 0)
        skew_itm = float(getattr(self, "_pdf_lagrange_skew_itm", getattr(self.s, "lagrange_skew_itm_auto", 0)) or getattr(self.s, "lag_skew_itm", 0) or 0)
        conv = abs(self._estimate_convexity())
        if abs(skew_otm) < 0.002 and abs(skew_itm) < 0.002:
            txt = "Smile relativamente flat, com baixa assimetria observada."
        elif skew_itm > skew_otm:
            txt = "Wing put mais inclinada; mercado/modelo atribui mais risco relativo a quedas."
        elif skew_otm > skew_itm:
            txt = "Wing call mais inclinada; assimetria favorece cauda de alta."
        else:
            txt = "Assimetria moderada entre wings."
        if conv > 0.002:
            txt += " Curvatura elevada nas extremidades; revisar extrapolacao."
        else:
            txt += " Convexidade controlada no intervalo analisado."
        return txt
