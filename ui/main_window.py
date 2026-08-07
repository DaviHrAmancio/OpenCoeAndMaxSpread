"""Janela principal do sistema COE / POF.

A classe AppMain preserva o comportamento do arquivo monolítico original,
mas agora consome motores, estado e helpers modularizados.
"""

from datetime import date, datetime, timedelta
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import textwrap
import threading
import warnings
from time import time_ns

warnings.filterwarnings("ignore")

import customtkinter as ctk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec

# PDF export (reportlab — opcional; fallback para texto se não disponível)
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, KeepTogether
    )
    from reportlab.platypus import Image as RLImage
    _REPORTLAB_OK = True
except ImportError:
    _REPORTLAB_OK = False

from config.settings import STRUCTURER_NAME
from core.financial_engine import FinancialEngine
from core.market_data import BrapiClient, MarketDataUnavailableError
from core.app_state import AppState
from core.markov_engine import MarkovRegimeEngine
from core.execution_guard import DuplicateEventGuard, ExecutionCounter
from ui.theme import P
from ui.helpers import (
    lbl, h1, h2, caption, entry, card, section, btn, btn_sm,
    divider, embed_chart, style_treeview, metric_card,
)
from reports.pdf_exporter import InstitutionalPDFExporter, PDFExportConfig
from ui.mesa_legacy_frame import COEMesaLegacyFrame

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
        self.markov_eng = MarkovRegimeEngine()
        self.app = AppState()
        style_treeview()
        self._mesa_frame_ref = None
        self._ui_event_guard = DuplicateEventGuard(dedupe_window_seconds=0.75)
        self._mc_repro_fingerprints = {}
        self._market_load_lock = threading.Lock()
        self._market_load_inflight = False
        self._market_error_shown = False

        self._build_header()
        self._content = ctk.CTkFrame(self, fg_color=P["bg"])
        self._content.pack(fill="both", expand=True)
        self._open_frame = ctk.CTkFrame(self._content, fg_color=P["bg"])
        self._open_frame.pack(fill="both", expand=True)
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

        mode_box = ctk.CTkFrame(right, fg_color=P["card2"], corner_radius=8)
        mode_box.pack(side="right", padx=10, pady=6)
        lbl(mode_box, "INTERFACE", size=9, color=P["muted"]).pack(side="left", padx=(8, 4))
        self.interface_mode_var = ctk.StringVar(value="Open COE")
        self.interface_selector = ctk.CTkSegmentedButton(
            mode_box, values=["Open COE", "COE Mesa"],
            variable=self.interface_mode_var, command=self._select_interface,
            selected_color=P["green"], selected_hover_color=P["green"],
            unselected_color=P["panel"], unselected_hover_color=P["card"],
            fg_color=P["panel"], text_color=P["text"], width=180, height=30
        )
        self.interface_selector.pack(side="left", padx=(0, 8), pady=5)

        self._lbl_status = lbl(right, "● Aguardando configuração", size=11, color=P["yellow"])
        self._lbl_status.pack(side="right", padx=8)

        self._lbl_ticker_hdr = lbl(right, "", size=12, weight="bold", color=P["accent"])
        self._lbl_ticker_hdr.pack(side="right", padx=8)

        self._lbl_cdi_hdr = lbl(right, "CDI: —", size=11, color=P["muted"])
        self._lbl_cdi_hdr.pack(side="right", padx=8)

        lbl(right, f"Estruturador: {STRUCTURER_NAME} · B3 · Yahoo Finance · BS · MC · EWMA · Lagrange", size=10, color=P["muted"]).pack(side="right", padx=8)


    def _select_interface(self, value=None):
        """Alterna o front dentro da mesma janela.

        Open COE mostra o front atual. COE Mesa mostra o front legado v1.6
        embutido, sem abrir nova janela, sem Toplevel e sem criar aba extra.
        """
        mode = value or self.interface_mode_var.get()
        if mode == "COE Mesa":
            self._open_frame.pack_forget()
            if self._mesa_frame_ref is None:
                self._mesa_frame_ref = COEMesaLegacyFrame(self._content)
            self._mesa_frame_ref.show()
            self._lbl_status.configure(text="● COE Mesa ativo", text_color=P["green"])
        else:
            if self._mesa_frame_ref is not None:
                self._mesa_frame_ref.hide()
            self._open_frame.pack(fill="both", expand=True)
            self._lbl_status.configure(text="● Open COE ativo", text_color=P["yellow"])

    # ── Tabs ───────────────────────────────────────────────────────────────
    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(
            self._open_frame, fg_color=P["bg"],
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
            ("📉  Regime Quant",    self._build_tab_markov),
            ("🔬  Análise BS",       self._build_tab_bs),
            ("🧮  LSM",              self._build_tab_lsm),
            ("🇺🇸  Americana",       self._build_tab_americana),
            ("📋  Resumo Executivo", self._build_tab_resumo),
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
        h1(parent, "⚙️  Configuração Inicial da Operação\nEstruturador: Davi Henrique de Souza Amâncio").grid(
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
            ("Taxa Livre Risco / Prefixada (% a.a.)",     "cfg_taxa",       ""),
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
        self._confirm_config_btn = btn(
            box_deriv, "⏳  Carregando CDI/IPCA...",
            self._confirmar_config, P["success"], P["green"], "#000"
        )
        self._confirm_config_btn.configure(state="disabled")
        self._confirm_config_btn.grid(
            row=11, column=0, padx=16, pady=(0, 16), sticky="ew")

        # Bind auto-preview
        self.cfg_caixa_total.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_pct_caixa.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_taxa.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_base.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_hoje.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self.cfg_data_venc.bind("<KeyRelease>", lambda e: self._atualizar_preview())
        self._atualizar_preview()

        # CDI/feriados assíncronos: agendados após o mainloop iniciar para evitar
        # RuntimeError "main thread is not in main loop" no Tkinter.
        self.after(200, self._request_market_data)
        self.after(250, lambda: threading.Thread(target=self._load_feriados_b3, daemon=True).start())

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

    def _request_market_data(self, *, force_refresh: bool = False):
        """Agenda uma única carga de CDI/IPCA por vez."""
        with self._market_load_lock:
            if self._market_load_inflight:
                print("[DUPLICATE GUARD] carga CDI/IPCA já está em andamento")
                return
            if self.app.market_data_ready and not force_refresh:
                print("[MARKET DATA] estado já carregado; nenhuma nova chamada HTTP")
                return
            self._market_load_inflight = True

        threading.Thread(
            target=self._load_cdi, kwargs={"force_refresh": force_refresh}, daemon=True
        ).start()

    def _load_cdi(self, *, force_refresh: bool = False):
        """Carrega benchmarks obrigatórios e atualiza a UI sem fallback numérico."""
        try:
            cdi = self.brapi.get_cdi_diario(force_refresh=force_refresh)
            ipca_m, ipca_a = self.brapi.get_ipca_mensal(force_refresh=force_refresh)

            self.app.cdi_aa = cdi
            self.app.cdi_diario = BrapiClient.cdi_diario_from_anual(cdi)
            self.app.cdi_mensal = BrapiClient.cdi_mensal_from_anual(cdi)
            self.app.ipca_mensal = ipca_m
            self.app.ipca_aa = ipca_a
            self.app.market_data_ready = True
            self.app.market_data_error = ""

            cdi_d = self.app.cdi_diario * 100
            cdi_m = self.app.cdi_mensal * 100
            cdi_a = cdi * 100
            ts = BrapiClient._cdi_timestamp or datetime.now().strftime("%d/%m/%Y")
            alerta = (
                f"CDI D+0: {cdi_d:.6f}% a.d. | {cdi_m:.4f}% a.m. | "
                f"{cdi_a:.2f}% a.a. | série 4389: {ts}"
            )
            hdr_txt = f"CDI {cdi_a:.2f}% a.a. (BCB 4389: {ts})"

            def apply_success():
                self._cfg_lbl_cdi.configure(text=alerta, text_color=P["green"])
                self._lbl_cdi_hdr.configure(text=hdr_txt, text_color=P["green"])
                self._confirm_config_btn.configure(
                    state="normal", text="✅  Confirmar Configuração e Ir para Ativo",
                    command=self._confirmar_config, fg_color=P["success"]
                )
                self._market_error_shown = False
                # O CDI atual vira o valor inicial das taxas; o usuário ainda pode editar.
                self._set_rate_fields(cdi_a)
                self._atualizar_preview()

            self.after(0, apply_success)
        except Exception as ex:
            self.app.market_data_ready = False
            self.app.market_data_error = str(ex)

            def apply_error():
                msg = "Não foi possível obter CDI atual — verifique conexão"
                self._cfg_lbl_cdi.configure(text=f"🔴 {msg}", text_color=P["red"])
                self._lbl_cdi_hdr.configure(text="🔴 CDI indisponível", text_color=P["red"])
                self._confirm_config_btn.configure(
                    state="normal", text="↻  Tentar carregar CDI/IPCA novamente",
                    command=lambda: self._request_market_data(force_refresh=True),
                    fg_color=P["red"]
                )
                if not self._market_error_shown:
                    self._market_error_shown = True
                    messagebox.showerror("Dados BCB obrigatórios", f"{msg}.\n\n{ex}")

            self.after(0, apply_error)
        finally:
            with self._market_load_lock:
                self._market_load_inflight = False

    def _set_rate_fields(self, cdi_percent: float) -> None:
        """Preenche campos de taxa ainda vazios com o CDI obtido do BCB."""
        for attr, decimals in (
            ("cfg_taxa", 2), ("mc_mu", 2), ("an_r", 2),
            ("am_mu", 2), ("lsm_r", 2), ("est_r", 2),
        ):
            widget = getattr(self, attr, None)
            if widget is None:
                continue
            try:
                current = widget.get().strip()
                if not current or current in {"0", "0.0", "0.00", "nan"}:
                    widget.delete(0, "end")
                    widget.insert(0, f"{cdi_percent:.{decimals}f}")
            except Exception:
                pass
        self.app.taxa_prefixada = cdi_percent / 100.0

    def _require_market_data(self) -> bool:
        if self.app.market_data_ready and self.app.cdi_aa is not None:
            return True
        messagebox.showerror(
            "CDI obrigatório",
            self.app.market_data_error
            or "Aguarde a atualização do CDI/IPCA pelo BCB antes de calcular."
        )
        return False

    def _atualizar_preview(self):
        if not self.app.market_data_ready:
            return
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
            self.markov_horizon.delete(0, "end"); self.markov_horizon.insert(0, str(du))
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
        if not self._require_market_data():
            return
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

            # CDI/IPCA já foram carregados e estão em cache; não repetir o pipeline.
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
        IMPORTANTE: MC e LSM usam spot_inicio. Se data_inicio for futura, spot_inicio é proxy auditado pelo spot atual.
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

        # ── Monte Carlo: S0 de modelo (histórico na data_inicio ou proxy auditado se data futura)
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

        # ── Regime Quant: usa o mesmo S0 auditado do Open COE
        try:
            self.markov_horizon.delete(0, "end")
            self.markov_horizon.insert(0, str(du))
            self._markov_s0_lbl.configure(text=f"S0 usado: R$ {spot_ini:.2f} | Spot atual: R$ {spot_atual:.2f}")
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

        # ── LSM: S0 de modelo (histórico na data_inicio ou proxy auditado se data futura)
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
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "📡  Dados do Ativo\nEstruturador: Davi Henrique de Souza Amâncio").grid(row=0, column=0, sticky="w", padx=16, pady=(16, 4))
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

                # Busca S0 de forma auditável.
                # Regra quant: se data_inicio for futura, não existe cotação histórica;
                # usa-se o spot atual apenas como proxy operacional, com alerta explícito.
                info_s0 = FinancialEngine.spot_at_date_info(hist, self.app.data_base)
                s_ini = float(info_s0.get("spot", float("nan")))
                if np.isnan(s_ini) or s_ini <= 0:
                    s_ini = price
                    self.app.spot_inicio_fonte = (
                        "proxy_spot_atual_por_data_inicio_futura"
                        if info_s0.get("status") == "future_start"
                        else "proxy_spot_atual_por_historico_indisponivel"
                    )
                    self.app.spot_inicio_status = info_s0.get("status", "proxy")
                    self.app.spot_inicio_data = None
                else:
                    self.app.spot_inicio_fonte = info_s0.get("source", "historico")
                    self.app.spot_inicio_status = info_s0.get("status", "ok")
                    self.app.spot_inicio_data = info_s0.get("asof_date")
                self.app.spot_inicio = s_ini

                # Auditoria temporal da operação
                self.app.temporal_alerts = []
                if self.app.data_base > self.app.data_hoje:
                    self.app.temporal_alerts.append(
                        "Data de início é posterior à data de análise; operação em pré-início. "
                        "S0 não é fechamento real da data de início, e sim proxy operacional."
                    )
                if self.app.data_base >= self.app.data_venc:
                    self.app.temporal_alerts.append(
                        "Data de início maior ou igual ao vencimento; estrutura temporal inválida."
                    )
                if self.app.data_hoje > self.app.data_venc:
                    self.app.temporal_alerts.append(
                        "Data de análise posterior ao vencimento; operação vencida."
                    )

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
        if self.app.market_data_ready and cdi_a is not None:
            self._lbl_cdi_diario.configure(
                text=f"Diária: {self.app.cdi_diario*100:.6f}% a.d.")
            self._lbl_cdi_mensal.configure(
                text=f"Mensal: {self.app.cdi_mensal*100:.4f}% a.m.")
            self._lbl_cdi_anual.configure(
                text=f"Anual:  {cdi_a*100:.2f}% a.a.")
        else:
            self._lbl_cdi_diario.configure(text="CDI indisponível")
            self._lbl_cdi_mensal.configure(text="CDI indisponível")
            self._lbl_cdi_anual.configure(text="CDI indisponível")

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
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "📈  Curva de Vol — Lagrange 3 Nós\nEstruturador: Davi Henrique de Souza Amâncio").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        caption(left, "Nós fixos em 10%, 50% e 90% delta (moneyness proxy).").grid(
            row=1, column=0, sticky="w", padx=16)

        # Dependência explícita: o aviso precisa existir na UI, não só no console.
        self._lagrange_banner = ctk.CTkFrame(
            left, fg_color=P["card2"], border_color=P["yellow"],
            border_width=1, corner_radius=8
        )
        self._lagrange_banner.grid(row=2, column=0, sticky="ew", padx=16, pady=(6, 8))
        self._lagrange_status = lbl(
            self._lagrange_banner,
            "⚠️ Rode o Monte Carlo primeiro para calibrar a curva.",
            size=11, weight="bold", color=P["yellow"]
        )
        self._lagrange_status.pack(fill="x", padx=12, pady=10)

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
                        text=f"✅ {fonte} — curva calibrada",
                        text_color=P["green"])
                    self._lagrange_banner.configure(border_color=P["green"])
                else:
                    self._lagrange_status.configure(
                        text="⚠️ Rode o Monte Carlo primeiro para calibrar a curva.",
                        text_color=P["yellow"])
                    self._lagrange_banner.configure(border_color=P["yellow"])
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
        left.pack(fill="both", expand=True)
        left.columnconfigure((0, 1), weight=1)

        h2(left, "📊  Pernas da Estrutura POF\nEstruturador: Davi Henrique de Souza Amâncio").grid(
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
        self.est_r = entry(left, "", 120)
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
        if not self.app.market_data_ready:
            return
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
        if not self._require_market_data():
            return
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
        if not self._require_market_data():
            return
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
            aloc_real = self.app.alocacao_derivativos_real()
            mult_contratos = float(aloc_real.get("multiplicador_contratos", 0) or 0)

            bs_pnl = np.zeros_like(S_range)
            for leg in self.app.legs:
                K, sig, p = leg["strike"], leg["sigma"], leg["premio"]
                sign = 1 if leg["acao"] == "Compra" else -1
                escala = float(leg["qty"]) * mult_contratos
                # BS calculado com T do INÍCIO da operação
                bs_v = np.array([self.eng.bs_price(s, K, T, r, sig, leg["tipo"].lower())
                                  for s in S_range])
                bs_pnl += sign * escala * (bs_v - p)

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
                    total_g += sign * float(leg["qty"]) * mult_contratos * np.array(g_vals)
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
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "🎲  Monte Carlo — Simulação de Preços\nEstruturador: Davi Henrique de Souza Amâncio").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        mc_fields = [
            ("Preço Inicial S₀",   "mc_s0",    "50.00"),
            ("Drift μ / Taxa r (% a.a.) — mesma taxa de todas as abas", "mc_mu", ""),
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
        if not self._require_market_data():
            return
        signature = (
            self.mc_s0.get(), self.mc_mu.get(), self.mc_sigma.get(),
            self.mc_days.get(), self.mc_sims.get(), self.mc_seed.get(),
            self.mc_ci_var.get(),
        )
        if not self._ui_event_guard.allow("run_mc", signature):
            return
        execution_id = f"mc-{time_ns()}"
        ExecutionCounter.record("mc_pipeline", execution_id, max_calls=1)
        try:
            S0   = float(self.mc_s0.get())
            mu   = float(self.mc_mu.get()) / 100
            sig  = float(self.mc_sigma.get()) / 100
            days = int(self.mc_days.get())
            sims = int(self.mc_sims.get())
            seed = int(self.mc_seed.get())
            ci   = int(self.mc_ci_var.get().replace("%", ""))

            paths  = self.eng.monte_carlo(
                S0, mu, sig, days, sims, seed, execution_id=execution_id
            )
            finals = paths[:, -1]
            fingerprint = hashlib.sha256(
                np.ascontiguousarray(finals).tobytes()
            ).hexdigest()[:16]
            repro_key = (S0, mu, sig, days, sims, seed)
            previous = self._mc_repro_fingerprints.get(repro_key)
            if previous is not None and previous != fingerprint:
                raise RuntimeError(
                    "Falha de reprodutibilidade: mesmos inputs/seed produziram "
                    f"fingerprints diferentes ({previous} != {fingerprint})"
                )
            self._mc_repro_fingerprints[repro_key] = fingerprint
            print(
                f"[MC REPRO] seed={seed} fingerprint={fingerprint} "
                f"status={'MATCH' if previous == fingerprint else 'BASELINE'}"
            )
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
                    n_sims=sims, seed=seed, paths=paths, execution_id=execution_id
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
                                text="✅ Curva calibrada pelo Monte Carlo — pronta para uso.",
                                text_color=P["green"]
                            )
                            self._lagrange_banner.configure(border_color=P["green"])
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
                    print(
                        f"Banda: ±{coh['tolerance']}σ | SE quantil={coh['quantile_se']} | "
                        f"distâncias brutas sem drift: P10={coh['raw_p10_std_distance']}σ, "
                        f"P90={coh['raw_p90_std_distance']}σ"
                    )
                    print(f"Diagnóstico: {coh['diagnosis']}")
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
    # ABA 6 — REGIME QUANT / MARKOV STRESS (OPEN COE)
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_markov(self, parent):
        """Aba isolada do Open COE para Regime Quant / Markov Stress.

        Não é usada pelo COE Mesa e não altera BS/MC/LSM. A aba classifica o
        próprio ativo por retorno D-1/D-5/D-20/D-60, volatilidade, drawdown e
        distância de médias móveis; depois projeta transições de regime por
        cadeia de Markov ponderada por recência.
        """
        parent.columnconfigure(0, weight=1, minsize=340)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=340)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "📉  Regime Quant / Markov Stress\nSomente Open COE").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        caption(left, "Classifica o regime do próprio papel e projeta transições ponderadas por recência. Não mexe em COE Mesa, MC, BS ou LSM.").grid(
            row=1, column=0, sticky="w", padx=16, pady=(0, 8))
        divider(left).grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 12))

        row = 3
        self._markov_s0_lbl = caption(left, "S0 usado: carregue um ativo em Configuração ou Ativo & Volatilidade")
        self._markov_s0_lbl.grid(row=row, column=0, sticky="w", padx=16, pady=(2, 10))
        row += 1

        fields = [
            ("Horizonte da projeção (DU)", "markov_horizon", str(max(1, self.app.du))),
            ("Lookback histórico usado (pregões)", "markov_lookback", "252"),
            ("Decaimento de recência λ", "markov_decay", "0.97"),
            ("Simulações de caminhos", "markov_sims", "5000"),
            ("Seed", "markov_seed", "42"),
            ("Choque D0 manual (%) — opcional", "markov_shock", "0"),
        ]
        for label_txt, attr, default in fields:
            caption(left, label_txt).grid(row=row, column=0, sticky="w", padx=16, pady=(8, 0))
            e = entry(left, default, 160)
            e.grid(row=row + 1, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)
            row += 2

        caption(left, "Regime D0 do ativo").grid(row=row, column=0, sticky="w", padx=16, pady=(10, 0))
        self.markov_state_var = ctk.StringVar(value="Auto pelo regime do papel")
        ctk.CTkOptionMenu(
            left,
            variable=self.markov_state_var,
            values=[
                "Auto pelo regime do papel",
                "Stress Agudo",
                "Risk-off",
                "Neutro",
                "Risk-on",
                "Euforia / Esticado",
            ],
            fg_color=P["card2"], button_color=P["accent2"], width=230,
        ).grid(row=row + 1, column=0, sticky="w", padx=16, pady=(0, 8))
        row += 2

        btn_sm(left, "↺ Sincronizar com ativo/configuração", self._markov_sync_inputs, P["card2"]).grid(
            row=row, column=0, sticky="ew", padx=16, pady=(8, 4))
        btn(left, "▶  Rodar Regime Quant", self._run_markov, P["accent2"]).grid(
            row=row + 1, column=0, sticky="ew", padx=16, pady=(4, 12))
        row += 2

        info = section(left)
        info.grid(row=row, column=0, sticky="ew", padx=16, pady=(0, 16))
        caption(info, "LEITURA CORRETA").pack(anchor="w", padx=12, pady=(10, 3))
        lbl(info,
            "• D-1 captura choque imediato.\n"
            "• D-5 captura stress semanal.\n"
            "• D-20/D-60 capturam tendência e ciclo.\n"
            "• Drawdown e médias móveis classificam pressão real do papel.\n"
            "• Markov projeta migração de regime, não promessa de preço.",
            size=10, color=P["muted"], justify="left").pack(anchor="w", padx=12, pady=(0, 10))

        right = ctk.CTkFrame(parent, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        metrics = card(right)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        metrics.columnconfigure(tuple(range(7)), weight=1)
        self._markov_labels = {}
        metric_specs = [
            ("Regime D0", "estado", P["yellow"]),
            ("D-1 / D-5", "ret_curto", P["accent"]),
            ("D-20 / D-60", "ret_medio", P["accent2"]),
            ("Drawdown 20/60", "drawdown", P["red"]),
            ("Spot sync", "spot_sync", P["green"]),
            ("Persist. Stress/Risk-off", "persist", P["red"]),
            ("P&L estrutura", "pnl", P["accent2"]),
        ]
        for i, (label_txt, key, color) in enumerate(metric_specs):
            f = ctk.CTkFrame(metrics, fg_color=P["card2"], corner_radius=8)
            f.grid(row=0, column=i, sticky="nsew", padx=5, pady=8)
            caption(f, label_txt).pack(anchor="w", padx=8, pady=(7, 0))
            val = lbl(f, "—", size=12, weight="bold", color=color)
            val.pack(anchor="w", padx=8, pady=(0, 7))
            self._markov_labels[key] = val

        self._markov_chart_frame = card(right)
        self._markov_chart_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 6))

        bottom = card(right)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=2)
        caption(bottom, "FEATURES DO REGIME ATUAL").grid(
            row=0, column=0, sticky="w", padx=12, pady=(10, 4))
        self.markov_feature_tree = ttk.Treeview(bottom, columns=("feature", "valor"), show="headings", height=5, style="Pro.Treeview")
        self.markov_feature_tree.heading("feature", text="Feature")
        self.markov_feature_tree.heading("valor", text="Valor atual")
        self.markov_feature_tree.column("feature", width=135, anchor="w")
        self.markov_feature_tree.column("valor", width=110, anchor="center")
        self.markov_feature_tree.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))

        caption(bottom, "MATRIZ DE TRANSIÇÃO PONDERADA POR RECÊNCIA").grid(
            row=0, column=1, sticky="w", padx=12, pady=(10, 4))
        cols = ("estado", "n", "peso") + MarkovRegimeEngine.STATE_LABELS
        self.markov_matrix_tree = ttk.Treeview(bottom, columns=cols, show="headings", height=5, style="Pro.Treeview")
        for c in cols:
            self.markov_matrix_tree.heading(c, text=c)
            self.markov_matrix_tree.column(c, width=115 if c == "estado" else 68 if c in ("n", "peso") else 82, anchor="center")
        self.markov_matrix_tree.grid(row=1, column=1, sticky="ew", padx=12, pady=(0, 10))

        if len(self.app.prices) > 65:
            self.after(200, self._markov_sync_inputs)

    def _markov_sync_inputs(self):
        """Sincroniza a aba Regime Quant com o estado atual do Open COE."""
        try:
            du = max(1, int(self.app.du))
            self.markov_horizon.delete(0, "end")
            self.markov_horizon.insert(0, str(du))
        except Exception:
            pass
        try:
            spot_markov = self.app.spot if self.app.spot > 0 else (float(self.app.prices[-1]) if len(self.app.prices) else 0)
            if spot_markov > 0:
                self._markov_s0_lbl.configure(
                    text=f"Spot Markov/Open COE: R$ {spot_markov:.2f} | Último hist.: R$ {float(self.app.prices[-1]) if len(self.app.prices) else 0:.2f} | Ticker: {self.app.ticker or '—'}"
                )
            else:
                self._markov_s0_lbl.configure(text="S0 usado: carregue um ativo antes de rodar")
        except Exception:
            pass

    def _run_markov(self):
        if not self._require_market_data():
            return
        try:
            if len(self.app.prices) < 65:
                messagebox.showwarning(
                    "Regime Quant / Markov Stress",
                    "Carregue primeiro o ativo em Configuração ou Ativo & Volatilidade. O motor precisa de pelo menos 65 pregões para D-60/MM60."
                )
                return

            horizon = int(float(self.markov_horizon.get().replace(",", ".")))
            lookback = int(float(self.markov_lookback.get().replace(",", ".")))
            decay = float(self.markov_decay.get().replace(",", "."))
            sims = int(float(self.markov_sims.get().replace(",", ".")))
            seed = int(float(self.markov_seed.get().replace(",", ".")))
            shock_pct = float(self.markov_shock.get().replace(",", ".") or 0.0)
            shock = shock_pct / 100.0

            mode_map = {
                "Auto pelo regime do papel": None,
                "Stress Agudo": "stress",
                "Risk-off": "risk_off",
                "Neutro": "neutral",
                "Risk-on": "risk_on",
                "Euforia / Esticado": "euphoria",
            }
            current_state = mode_map.get(self.markov_state_var.get())
            spot_markov = self.app.spot if self.app.spot > 0 else float(self.app.prices[-1])

            result = self.markov_eng.run(
                prices=self.app.prices,
                spot=spot_markov,
                horizon_days=horizon,
                lookback_days=lookback,
                decay=decay,
                n_sims=sims,
                seed=seed,
                current_state=current_state,
                shock_return=shock,
            )
            self.app.markov_result = result

            snap = result.get("feature_snapshot", {})
            self._markov_labels["estado"].configure(
                text=f"{result['initial_state_label']} ({result['initial_source']})")
            self._markov_labels["ret_curto"].configure(
                text=f"{snap.get('r1', 0)*100:.2f}% / {snap.get('r5', 0)*100:.2f}%")
            self._markov_labels["ret_medio"].configure(
                text=f"{snap.get('r20', 0)*100:.2f}% / {snap.get('r60', 0)*100:.2f}%")
            self._markov_labels["drawdown"].configure(
                text=f"{snap.get('dd20', 0)*100:.2f}% / {snap.get('dd60', 0)*100:.2f}%")
            last_hist = float(result.get("last_historical_price", 0) or 0)
            spot_delta = abs(float(result.get("spot", 0) or 0) - spot_markov)
            sync_txt = "OK" if spot_delta <= max(0.01, 0.0005 * max(spot_markov, 1.0)) else "DIVERG."
            self._markov_labels["spot_sync"].configure(text=f"{sync_txt} | R$ {spot_markov:.2f}")
            self._markov_labels["persist"].configure(
                text=f"{result.get('metrics', {}).get('avg_riskoff_or_stress_share', 0)*100:.1f}%")

            pnl_txt = "sem pernas"
            if self.app.legs:
                pnl = self.app.payoff(result["final_prices"])
                result["pnl_metrics"] = {
                    "mean": float(np.mean(pnl)),
                    "p05": float(np.percentile(pnl, 5)),
                    "p50": float(np.percentile(pnl, 50)),
                    "p95": float(np.percentile(pnl, 95)),
                    "prob_negative": float(np.mean(pnl < 0)),
                }
                by_state = {}
                final_states = result.get("final_states")
                labels = result.get("state_labels", [])
                if final_states is not None:
                    for idx, lab in enumerate(labels):
                        vals = pnl[np.asarray(final_states) == idx]
                        if len(vals):
                            by_state[str(lab)] = {
                                "n": int(len(vals)),
                                "mean": float(np.mean(vals)),
                                "p05": float(np.percentile(vals, 5)),
                                "p50": float(np.percentile(vals, 50)),
                                "p95": float(np.percentile(vals, 95)),
                            }
                result["pnl_by_final_state"] = by_state
                pnl_txt = f"μ {float(np.mean(pnl)):,.0f} | P5 {float(np.percentile(pnl,5)):,.0f}"
            self._markov_labels["pnl"].configure(text=pnl_txt)

            self._update_markov_feature_table(result)
            self._update_markov_matrix_table(result)
            self._draw_markov_chart(result)
            self._markov_sync_inputs()
            self._lbl_status.configure(text="● Regime Quant executado", text_color=P["success"])
            self.tabs.set("📉  Regime Quant")
        except Exception as ex:
            messagebox.showerror("Erro Regime Quant", str(ex))

    def _update_markov_feature_table(self, result):
        for item in self.markov_feature_tree.get_children():
            self.markov_feature_tree.delete(item)
        snap = result.get("feature_snapshot", {}) or {}
        rows = [
            ("Retorno D-1", f"{snap.get('r1', 0)*100:.2f}%"),
            ("Retorno D-5", f"{snap.get('r5', 0)*100:.2f}%"),
            ("Retorno D-20", f"{snap.get('r20', 0)*100:.2f}%"),
            ("Retorno D-60", f"{snap.get('r60', 0)*100:.2f}%"),
            ("Vol 20/60 a.a.", f"{snap.get('vol20', 0)*100:.2f}% / {snap.get('vol60', 0)*100:.2f}%"),
            ("DD 20/60", f"{snap.get('dd20', 0)*100:.2f}% / {snap.get('dd60', 0)*100:.2f}%"),
            ("Dist. MM20/60", f"{snap.get('dist_ma20', 0)*100:.2f}% / {snap.get('dist_ma60', 0)*100:.2f}%"),
            ("Score regime", f"{snap.get('score', 0):.2f}"),
        ]
        for vals in rows:
            self.markov_feature_tree.insert("", "end", values=vals)

    def _update_markov_matrix_table(self, result):
        for item in self.markov_matrix_tree.get_children():
            self.markov_matrix_tree.delete(item)
        labels = result["state_labels"]
        mat = result["transition_matrix"]
        obs = result.get("transition_obs_by_state", [0] * len(labels))
        eff = result.get("transition_weight_by_state", [0.0] * len(labels))
        for i, label_txt in enumerate(labels):
            vals = [label_txt, int(obs[i]) if i < len(obs) else 0, f"{float(eff[i]) if i < len(eff) else 0:.1f}"] + [f"{mat[i, j]*100:.1f}%" for j in range(len(labels))]
            self.markov_matrix_tree.insert("", "end", values=vals)

    def _draw_markov_chart(self, result):
        labels = list(result["state_labels"])
        mat = result["transition_matrix"]
        finals = result["final_prices"]
        spot = result["spot"]
        horizon = int(result["horizon_days"])
        pp = result["path_percentiles"]
        x = np.arange(horizon + 1)

        fig = Figure(figsize=(10.5, 6.8), dpi=94)
        fig.patch.set_facecolor(P["chart_bg"])
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.33)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor(P["panel"])
        im = ax1.imshow(mat * 100, vmin=0, vmax=max(1, float(np.max(mat * 100))), cmap="Blues")
        ax1.set_xticks(range(len(labels))); ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax1.set_yticks(range(len(labels))); ax1.set_yticklabels(labels, fontsize=8)
        ax1.set_title("Matriz P(i→j) ponderada por recência", fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax1.text(j, i, f"{mat[i, j]*100:.0f}%", ha="center", va="center", fontsize=8, color="#E2E8F0")
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor(P["panel"])
        ax2.fill_between(x, pp["p05"], pp["p95"], color=P["accent2"], alpha=0.18, label="P5–P95")
        ax2.fill_between(x, pp["p10"], pp["p90"], color=P["accent"], alpha=0.15, label="P10–P90")
        ax2.plot(x, pp["p50"], color=P["yellow"], linewidth=2, label="Mediana")
        ax2.axhline(spot, color=P["muted"], linewidth=1, linestyle="--", label=f"S0={spot:.2f}")
        ax2.set_title("Cone condicionado a regimes do ativo", fontsize=10)
        ax2.set_xlabel("Dias úteis"); ax2.set_ylabel("Preço (R$)")
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_facecolor(P["panel"])
        bins = min(70, max(20, len(finals) // 60))
        ax3.hist(finals, bins=bins, color=P["accent2"], alpha=0.72, edgecolor=P["panel"])
        for pct, color, ls in [(5, P["red"], "--"), (50, P["yellow"], "-"), (95, P["green"], "--")]:
            v = np.percentile(finals, pct)
            ax3.axvline(v, color=color, linestyle=ls, linewidth=1.6, label=f"P{pct}=R${v:.2f}")
        ax3.axvline(spot, color=P["muted"], linewidth=1, linestyle=":")
        ax3.set_title("Distribuição de preço final", fontsize=10)
        ax3.set_xlabel("Preço final (R$)"); ax3.set_ylabel("Frequência")
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_facecolor(P["panel"])
        probs = result["horizon_probs"] * 100
        ax4.bar(labels, probs, color=P["accent"], alpha=0.80)
        ax4.set_title(f"Probabilidade de regime no horizonte ({horizon} DU)", fontsize=10)
        ax4.set_ylabel("Probabilidade (%)")
        ax4.tick_params(axis="x", labelrotation=25)
        ax4.grid(True, axis="y", alpha=0.3)
        for i, pval in enumerate(probs):
            ax4.text(i, pval + max(1, probs.max() * 0.02), f"{pval:.1f}%", ha="center", fontsize=8)

        fig.tight_layout()
        embed_chart(fig, self._markov_chart_frame)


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
        left.pack(fill="both", expand=True)
        left.columnconfigure((0, 1), weight=1)

        h2(left, "🔬  Black-Scholes + Gregas\nEstruturador: Davi Henrique de Souza Amâncio").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(16, 4))
        divider(left).grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 12))

        bs_fields = [
            ("Spot S₀",          "an_s",   "50.00"),
            ("Strike K",         "an_k",   "52.00"),
            ("Vol σ (%)",         "an_sig", "28.0"),
            ("Taxa r (% a.a.) — mesma taxa global",  "an_r",   ""),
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
        if not self._require_market_data():
            return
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
        if not self._require_market_data():
            return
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
    # ABA — AMERICANA: EXERCÍCIO ANTECIPADO / LIQUIDEZ DINÂMICA
    # ══════════════════════════════════════════════════════════════════════
    def _build_tab_americana(self, parent):
        """Análise operacional de exercício antecipado estilo opção americana.

        Esta aba NÃO altera a regra temporal institucional do restante do sistema.
        BS, MC base, caixa, payoff e benchmarks continuam usando data_inicio→vencimento.
        A análise americana simula janelas intermediárias para responder:
        carregar até vencimento, exercer/liquidar antes ou já deveria ter exercido?
        """
        parent.columnconfigure(0, weight=1, minsize=440)
        parent.columnconfigure(1, weight=3)
        parent.rowconfigure(0, weight=1)

        left_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", width=440)
        left_scroll.grid(row=0, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left_scroll.columnconfigure(0, weight=1)

        left = card(left_scroll)
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "🇺🇸  Americana — Exercício Antecipado\nEstruturador: Davi Henrique de Souza Amâncio").grid(
            row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        caption(left,
                "Analisa exercício antecipado com zeragem imediata do subjacente: Call compra = compra no strike e zera no preço projetado; "
                "Put compra = vende no strike e recompra no preço projetado. Não usa book/lâmina; usa apenas projeção do papel.").grid(
            row=1, column=0, sticky="w", padx=16, pady=(0, 6))
        divider(left).grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 12))

        fields = [
            ("S0 modelo", "am_s0", "15.81"),
            ("Taxa r / drift (% a.a.)", "am_mu", ""),
            ("Vol σ (% a.a.)", "am_sigma", "43.18"),
            ("Dias úteis modelo", "am_days", str(max(1, getattr(self.app, "du", 1) or 1))),
            ("Nº simulações", "am_sims", "5000"),
            ("Seed", "am_seed", "42"),
            ("Grau regressão LSM", "am_degree", "2"),
            ("Dividendos q (% a.a.) — opcional", "am_divyield", "0.00"),
            ("Custo percentual opcional (% intrínseco)", "am_slippage", "0.00"),
            ("Custo fixo opcional por exercício (R$)", "am_exercise_fee", "0.00"),
        ]
        for i, (lb, attr, default) in enumerate(fields):
            caption(left, lb).grid(row=3+i*2, column=0, sticky="w", padx=16, pady=(6, 0))
            e = entry(left, default, 165)
            e.grid(row=4+i*2, column=0, sticky="w", padx=16, pady=(0, 2))
            setattr(self, attr, e)

        row = 3 + len(fields)*2
        btn_sm(left, "↻ Sincronizar com operação", self._americana_sync, P["card2"]).grid(
            row=row, column=0, sticky="ew", padx=16, pady=(10, 4))
        btn(left, "▶ Rodar Americana", self._run_americana, P["accent2"]).grid(
            row=row+1, column=0, sticky="ew", padx=16, pady=(4, 10))

        res = section(left)
        res.grid(row=row+2, column=0, sticky="ew", padx=16, pady=(0, 16))
        res.columnconfigure((0, 1), weight=1)
        caption(res, "DECISÃO OPERACIONAL").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10,4))
        self._am_labels = {}
        items = [
            ("decision", "Decisão", P["accent"]),
            ("signal", "Sinal operacional", P["yellow"]),
            ("mc_best", "MC melhor dia", P["yellow"]),
            ("lsm_best", "LSM melhor dia", P["accent2"]),
            ("hold", "Carregar venc.", P["muted"]),
            ("early", "Valor LSM", P["green"]),
            ("gain", "Ganho vs carregar", P["green"]),
            ("prob_early", "Prob. exercício", P["accent3"]),
            ("trigger_call", "Gatilho Call", P["accent"]),
            ("trigger_put", "Gatilho Put", P["accent"]),
            ("structures", "Estruturas/lote", P["muted"]),
            ("criterion", "Critério", P["muted"]),
        ]
        for i, (key, txt, col) in enumerate(items):
            r, c = divmod(i, 2)
            f = ctk.CTkFrame(res, fg_color=P["card2"], corner_radius=6)
            f.grid(row=r+1, column=c, sticky="nsew", padx=4, pady=3)
            caption(f, txt).pack(padx=8, pady=(4, 0), anchor="w")
            vl = lbl(f, "—", size=12, weight="bold", color=col, wraplength=155, justify="left")
            vl.pack(padx=8, pady=(0, 6), anchor="w", fill="x")
            self._am_labels[key] = vl

        tree_frame = section(left)
        tree_frame.grid(row=row+3, column=0, sticky="ew", padx=16, pady=(0, 16))
        h2(tree_frame, "📌 Resultado por Perna").grid(row=0, column=0, sticky="w", padx=12, pady=(8, 4))
        cols = ("perna", "tipo", "acao", "K", "mc_dia", "lsm_dia", "gatilho", "valor", "decisao")
        self._am_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=8, style="Pro.Treeview")
        widths = [("perna",42), ("tipo",52), ("acao",62), ("K",70), ("mc_dia",65), ("lsm_dia",65), ("gatilho",150), ("valor",85), ("decisao",180)]
        for cid, w in widths:
            self._am_tree.heading(cid, text=cid.upper())
            self._am_tree.column(cid, width=w, anchor="center")
        self._am_tree.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

        self._am_chart_frame = card(parent)
        self._am_chart_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 4), pady=4)

    def _americana_sync(self):
        """Preenche a aba Americana com os parâmetros oficiais da operação."""
        s = self.app
        aloc = s.alocacao_derivativos_real()
        def setv(widget, value):
            widget.delete(0, "end"); widget.insert(0, str(value))
        if s.spot_inicio > 0:
            setv(self.am_s0, f"{s.spot_inicio:.2f}")
        setv(self.am_mu, f"{s.taxa_prefixada*100:.2f}")
        if s.vol_ewma > 0:
            setv(self.am_sigma, f"{s.vol_ewma*100:.2f}")
        setv(self.am_days, str(max(1, s.du)))
        setv(self.am_sims, "5000")
        setv(self.am_seed, "42")
        setv(self.am_degree, "2")
        if hasattr(self, "am_divyield"):
            setv(self.am_divyield, "0.00")
        if hasattr(self, "am_slippage"):
            setv(self.am_slippage, "0.00")
        if hasattr(self, "am_exercise_fee"):
            setv(self.am_exercise_fee, "0.00")
        messagebox.showinfo("Americana", f"Parâmetros sincronizados. Estruturas executáveis: {aloc.get('qtd_estruturas', 0)}")

    def _americana_leg_intrinsic(self, S, leg):
        K = float(leg.get("strike", 0) or 0)
        if leg.get("tipo") == "Call":
            return np.maximum(np.asarray(S) - K, 0.0)
        return np.maximum(K - np.asarray(S), 0.0)

    def _americana_analyze_leg(self, paths, leg, r, degree, scale, slippage=0.0, fixed_fee=0.0):
        """Análise americana por perna com exercício + zeragem imediata.

        A pergunta operacional NÃO é vender a opção no book. A pergunta é:
        se o subjacente projetado tocar determinada região antes do vencimento,
        o exercício com zeragem imediata supera carregar até o vencimento?

        Retorna:
        - melhor janela MC;
        - decisão LSM;
        - fronteira/gatilho de preço por perna;
        - comparação honesta entre carregar, janela MC e LSM.
        """
        n_sims, n_steps_plus = paths.shape
        n_steps = n_steps_plus - 1
        dt = 1/252
        premio = float(leg.get("premio", 0) or 0)
        sign = 1.0 if leg.get("acao") == "Compra" else -1.0
        tipo = leg.get("tipo", "Call")
        K = float(leg.get("strike", 0) or 0)

        intrinsic = self._americana_leg_intrinsic(paths, leg) * scale
        premium_total = premio * scale
        exec_cost = np.maximum(intrinsic, 0.0) * float(slippage) + float(fixed_fee)
        pnl_exercise = sign * intrinsic - sign * premium_total - exec_cost

        hold_vals = pnl_exercise[:, -1]
        hold_value = float(np.mean(hold_vals))

        # MC: melhor janela média e melhor dia por caminho.
        day_curve = np.mean(pnl_exercise, axis=0)
        mc_best_day = int(np.argmax(day_curve[1:]) + 1) if n_steps >= 1 else 0
        mc_best_value = float(day_curve[mc_best_day])
        mc_idx = np.argmax(pnl_exercise[:, 1:], axis=1) + 1 if n_steps >= 1 else np.zeros(n_sims, dtype=int)
        mc_vals = pnl_exercise[np.arange(n_sims), mc_idx]

        # Gatilho/fronteira aproximada: preço do subjacente no melhor dia MC
        # onde exercer/zerar supera carregar o mesmo caminho até o vencimento.
        adv_mask = pnl_exercise[:, mc_best_day] > hold_vals
        trigger_price = None
        trigger_rule = "Sem gatilho robusto"
        trigger_count = int(np.sum(adv_mask))
        if trigger_count >= max(20, int(0.01 * n_sims)):
            adv_prices = paths[adv_mask, mc_best_day]
            if tipo == "Call":
                trigger_price = float(np.percentile(adv_prices, 25))
                trigger_rule = f"Exercer/zerar se S >= R$ {trigger_price:,.2f}"
            else:
                trigger_price = float(np.percentile(adv_prices, 75))
                trigger_rule = f"Exercer/zerar se S <= R$ {trigger_price:,.2f}"

        # LSM: backward induction para estimar exercício ótimo.
        cash = pnl_exercise[:, -1].copy()
        exercise_time = np.full(n_sims, n_steps, dtype=int)
        for t in range(n_steps-1, 0, -1):
            itm = intrinsic[:, t] > 0
            if np.sum(itm) < max(8, degree + 2):
                cash *= np.exp(-r*dt)
                continue
            X = paths[itm, t]
            Y = cash[itm] * np.exp(-r*dt)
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
            cash[not_chosen] *= np.exp(-r*dt)

        lsm_value = float(np.mean(cash))
        prob_early = float(np.mean(exercise_time < n_steps))
        lsm_best_day = int(round(float(np.median(exercise_time))))
        lsm_prefers_maturity = (lsm_best_day >= n_steps) or (prob_early < 0.05)
        gain_lsm = lsm_value - hold_value
        gain_mc = mc_best_value - hold_value

        if gain_lsm > 0.01 and not lsm_prefers_maturity:
            leg_signal = "Monitorar gatilho"
        elif gain_mc > 0.01 and lsm_prefers_maturity:
            leg_signal = "Janela MC; LSM carrega"
        else:
            leg_signal = "Carregar venc."

        return {
            "mc_best_day": mc_best_day,
            "lsm_best_day": lsm_best_day,
            "mc_value": float(np.mean(mc_vals)),
            "mc_best_value": mc_best_value,
            "lsm_value": lsm_value,
            "hold_value": hold_value,
            "gain_lsm": gain_lsm,
            "gain_mc": gain_mc,
            "prob_early": prob_early,
            "exercise_time": exercise_time,
            "mc_idx": mc_idx,
            "day_curve_mc": day_curve,
            "day_curve_intrinsic": np.mean(intrinsic, axis=0),
            "trigger_price": trigger_price,
            "trigger_rule": trigger_rule,
            "trigger_count": trigger_count,
            "leg_signal": leg_signal,
            "lsm_prefers_maturity": bool(lsm_prefers_maturity),
        }

    def _run_americana(self):
        if not self._require_market_data():
            return
        try:
            s = self.app
            if not s.legs:
                messagebox.showwarning("Americana", "Cadastre ao menos uma perna na Estrutura POF."); return
            aloc = s.alocacao_derivativos_real()
            if int(aloc.get("qtd_estruturas", 0) or 0) <= 0:
                messagebox.showwarning("Americana", "Reserva insuficiente para montar 1 estrutura completa por lote."); return

            # v6.7: trava institucional de parâmetros oficiais da operação.
            # A aba Americana pode ter inputs para visualização/controle operacional,
            # mas S0, taxa, volatilidade e DU devem seguir a operação sincronizada.
            # Isso evita casos inválidos como exibir DU 22 em uma operação oficial de 20 DU.
            S0 = float(s.spot_inicio or self.am_s0.get())
            mu = float(s.taxa_prefixada if getattr(s, "taxa_prefixada", 0) else float(self.am_mu.get()) / 100)
            sig = float(s.vol_ewma if getattr(s, "vol_ewma", 0) else float(self.am_sigma.get()) / 100)
            q_div = float(self.am_divyield.get()) / 100 if hasattr(self, "am_divyield") else 0.0
            slippage = float(self.am_slippage.get()) / 100 if hasattr(self, "am_slippage") else 0.0
            fixed_fee = float(self.am_exercise_fee.get()) if hasattr(self, "am_exercise_fee") else 0.0
            official_days = max(1, int(getattr(s, "du", 0) or int(self.am_days.get())))
            manual_days = int(self.am_days.get())
            days = official_days
            sims = int(self.am_sims.get())
            seed = int(self.am_seed.get())
            degree = max(1, min(3, int(self.am_degree.get())))

            # Atualiza visualmente os campos oficiais para não deixar estado stale/cacheado na interface.
            try:
                self.am_s0.delete(0, "end"); self.am_s0.insert(0, f"{S0:.2f}")
                self.am_mu.delete(0, "end"); self.am_mu.insert(0, f"{mu*100:.2f}")
                self.am_sigma.delete(0, "end"); self.am_sigma.insert(0, f"{sig*100:.2f}")
                self.am_days.delete(0, "end"); self.am_days.insert(0, str(days))
            except Exception:
                pass

            paths = self.eng.monte_carlo(S0, mu - q_div, sig, days, sims, seed)
            scale_base = int(aloc.get("lote", 100)) * int(aloc.get("qtd_estruturas", 0))

            results = []
            for i, leg in enumerate(s.legs, start=1):
                scale = scale_base * float(leg.get("qty", 1) or 1)
                res = self._americana_analyze_leg(paths, leg, mu, degree, scale, slippage=slippage, fixed_fee=fixed_fee)
                # Defesa adicional: nenhum dia exibido pode ultrapassar o DU oficial da operação.
                res["mc_best_day"] = min(max(0, int(res.get("mc_best_day", 0))), days)
                res["lsm_best_day"] = min(max(0, int(res.get("lsm_best_day", 0))), days)
                if "exercise_time" in res:
                    res["exercise_time"] = np.clip(res["exercise_time"], 0, days)
                res["leg"] = leg; res["idx"] = i; res["scale"] = scale
                results.append(res)

            hold_total = float(sum(r["hold_value"] for r in results))
            early_total = float(sum(r["lsm_value"] for r in results))
            mc_window_total = float(sum(r["mc_best_value"] for r in results))
            gain = early_total - hold_total
            gain_mc = mc_window_total - hold_total
            prob_early = float(np.mean([r["prob_early"] for r in results])) if results else 0
            best_lsm_day = int(round(np.median([r["lsm_best_day"] for r in results])))
            best_mc_day = int(round(np.median([r["mc_best_day"] for r in results])))
            lsm_maturity_count = sum(1 for r in results if r.get("lsm_prefers_maturity"))

            if gain > 0.01 and prob_early >= 0.10 and lsm_maturity_count < len(results):
                decisao = "MONITORAR GATILHO"
                signal = "LSM antecipa; exercer só se gatilho bater"
                criterio_txt = "Fronteira ativa"
                decision_color = P["green"]
            elif gain > 0.01 and lsm_maturity_count >= len(results):
                decisao = "CARREGAR"
                signal = "LSM melhora, mas concentrado no vencimento"
                criterio_txt = "Ganho só no venc."
                decision_color = P["yellow"]
            elif gain_mc > 0.01:
                decisao = "JANELA PROJETADA"
                signal = "MC mostra janela; LSM não confirma"
                criterio_txt = "Monitorar, não exercer agora"
                decision_color = P["yellow"]
            else:
                decisao = "CARREGAR"
                signal = "Sem vantagem robusta de exercício antecipado"
                criterio_txt = "Carregar base"
                decision_color = P["yellow"]

            # Gatilhos agregados por tipo.
            call_triggers = [r["trigger_price"] for r in results if r["leg"].get("tipo") == "Call" and r.get("trigger_price") is not None]
            put_triggers = [r["trigger_price"] for r in results if r["leg"].get("tipo") == "Put" and r.get("trigger_price") is not None]
            call_txt = f"S ≥ R$ {np.median(call_triggers):,.2f}" if call_triggers else "—"
            put_txt = f"S ≤ R$ {np.median(put_triggers):,.2f}" if put_triggers else "—"

            self._am_labels["decision"].configure(text=decisao, text_color=decision_color)
            if "signal" in self._am_labels:
                self._am_labels["signal"].configure(text=signal, text_color=decision_color)
            self._am_labels["mc_best"].configure(text=f"DU {best_mc_day}")
            self._am_labels["lsm_best"].configure(text=f"DU {best_lsm_day}")
            self._am_labels["hold"].configure(text=f"R$ {hold_total:,.2f}")
            self._am_labels["early"].configure(text=f"R$ {early_total:,.2f}")
            self._am_labels["gain"].configure(text=f"R$ {gain:+,.2f}", text_color=P["green"] if gain > 0 else P["red"])
            self._am_labels["prob_early"].configure(text=f"{prob_early*100:.1f}%")
            self._am_labels["structures"].configure(text=f"{aloc.get('qtd_estruturas')} × {aloc.get('lote')}")
            if "trigger_call" in self._am_labels:
                self._am_labels["trigger_call"].configure(text=call_txt)
            if "trigger_put" in self._am_labels:
                self._am_labels["trigger_put"].configure(text=put_txt)
            if "criterion" in self._am_labels:
                self._am_labels["criterion"].configure(text=criterio_txt)

            for row in self._am_tree.get_children():
                self._am_tree.delete(row)
            for r0 in results:
                leg = r0["leg"]
                ganho_leg = r0["lsm_value"] - r0["hold_value"]
                dec = r0.get("leg_signal", "Carregar")
                self._am_tree.insert("", "end", values=(
                    r0["idx"], leg.get("tipo"), leg.get("acao"), f"R$ {leg.get('strike',0):.2f}",
                    f"DU {r0['mc_best_day']}", f"DU {r0['lsm_best_day']}",
                    r0.get("trigger_rule", "—"),
                    f"R$ {r0['lsm_value']:,.2f}", dec
                ))

            self._draw_americana(paths, results, hold_total, early_total, gain, mc_window_total=mc_window_total)
        except Exception as ex:
            messagebox.showerror("Erro Americana", str(ex))

    def _draw_americana(self, paths, results, hold_total, early_total, gain, mc_window_total=None):
        try:
            fig = Figure(figsize=(11.5, 8.5), dpi=115, facecolor=P["bg"])
            gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1], wspace=0.25, hspace=0.36)
            days = np.arange(paths.shape[1])
            grid_col = P.get("line", P.get("border", P.get("muted", "#26324a")))

            ax1 = fig.add_subplot(gs[0, 0]); ax1.set_facecolor(P["panel"])
            for pth in paths[:80]:
                ax1.plot(days, pth, color=P["accent2"], alpha=0.07, linewidth=0.8)
            ax1.plot(days, np.median(paths, axis=0), color=P["yellow"], lw=2.0, label="Mediana MC")
            ax1.set_title("Monte Carlo — caminhos de preço", color=P["accent"], fontsize=11, weight="bold")
            ax1.set_xlabel("DU"); ax1.set_ylabel("Preço")
            ax1.legend(fontsize=8)

            ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor(P["panel"])
            for r0 in results:
                leg = r0["leg"]
                label = f"{leg.get('acao')} {leg.get('tipo')} K={leg.get('strike'):.2f}"
                ax2.plot(days, r0["day_curve_mc"], lw=1.8, label=label)
                ax2.axhline(r0["hold_value"], lw=0.9, alpha=0.45, linestyle="--", color=P["muted"])
                if r0.get("mc_best_day") is not None:
                    ax2.axvline(r0["mc_best_day"], lw=0.8, alpha=0.35, linestyle=":", color=P["yellow"])
            ax2.axhline(0, color=P["muted"], lw=1)
            ax2.set_title("Exercício por dia — MC vs carregar", color=P["accent"], fontsize=11, weight="bold")
            ax2.set_xlabel("DU"); ax2.set_ylabel("P&L exercício (R$)")
            ax2.legend(fontsize=8)

            ax3 = fig.add_subplot(gs[1, 0]); ax3.set_facecolor(P["panel"])
            bins = np.arange(0, paths.shape[1]+1)
            for r0 in results:
                leg = r0["leg"]
                ax3.hist(r0["exercise_time"], bins=bins, alpha=0.45, label=f"LSM {leg.get('tipo')}")
            ax3.axvline(paths.shape[1]-1, color=P["yellow"], linestyle="--", lw=1, alpha=0.7, label="Vencimento")
            ax3.set_title("Distribuição do dia ótimo — LSM", color=P["accent"], fontsize=11, weight="bold")
            ax3.set_xlabel("DU de exercício"); ax3.set_ylabel("Frequência")
            ax3.legend(fontsize=8)

            ax4 = fig.add_subplot(gs[1, 1]); ax4.set_facecolor(P["panel"])
            if mc_window_total is None:
                mc_window_total = early_total
            labels = ["Carregar", "Janela MC", "LSM", "Ganho LSM"]
            vals = [hold_total, mc_window_total, early_total, gain]
            colors = [P["muted"], P["yellow"], P["accent2"], P["green"] if gain > 0 else P["red"]]
            ax4.bar(labels, vals, color=colors)
            ax4.axhline(0, color=P["muted"], lw=1)
            ax4.set_title("Carregar vs janela MC vs LSM", color=P["accent"], fontsize=11, weight="bold")
            ax4.set_ylabel("P&L esperado (R$)")

            for ax in [ax1, ax2, ax3, ax4]:
                ax.tick_params(colors=P["muted"], labelsize=8)
                for spine in ax.spines.values():
                    spine.set_color(grid_col)
                ax.xaxis.label.set_color(P["muted"])
                ax.yaxis.label.set_color(P["muted"])
                ax.grid(True, alpha=0.12, color=grid_col)

            fig.suptitle("Americana — fronteira de exercício por perna | Estruturador: Davi Henrique de Souza Amâncio",
                         color=P["text"], fontsize=13, weight="bold")
            embed_chart(fig, self._am_chart_frame)
        except Exception as ex:
            messagebox.showerror("Erro Gráfico Americana", str(ex))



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
        left.pack(fill="both", expand=True)
        left.columnconfigure(0, weight=1)

        h2(left, "🧮  LSM — Longstaff-Schwartz por Perna\nEstruturador: Davi Henrique de Souza Amâncio").grid(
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
            ("Taxa r livre risco (% a.a.) — carregada do BCB",
                                                                    "lsm_r",   ""),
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
        if not self._require_market_data():
            return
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
                aloc_real = self.app.alocacao_derivativos_real()
                mult_contratos = float(aloc_real.get("multiplicador_contratos", 0) or 0)
                qty_eff = float(qty) * mult_contratos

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
                pnl_distrib  = sign * qty_eff * (intrinsic(finals) * np.exp(-r * T_fut) - p)
                pnl_lsm      = sign * qty_eff * (lsm_price - p)
                pnl_mc       = sign * qty_eff * (mc_price  - p)

                # Gregas BS para data de hoje
                T_hoje = du_futuro / 252
                g = FinancialEngine.greeks(S_hoje, K, T_hoje, r, vol, leg["tipo"].lower())

                leg_results.append({
                    "i": i_leg + 1, "tipo": leg["tipo"], "acao": acao,
                    "strike": K, "qty": qty, "qty_eff": qty_eff, "premio": p,
                    "lsm_price": lsm_price, "mc_price": mc_price,
                    "prob_ex": prob_ex, "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc,
                    "pnl_distrib": pnl_distrib,
                    "delta": g["delta"] * sign * qty_eff,
                    "gamma": g["gamma"] * sign * qty_eff,
                    "theta": g["theta"] * sign * qty_eff,
                    "vega":  g["vega"]  * sign * qty_eff,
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
        premio_liq    = self.app.alocacao_derivativos_real().get("premio_liquido_real", 0)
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
                pnl_tot += sign * float(res.get("qty_eff", res["qty"])) * (pv_payoff - res["premio"])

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
            lbl(hdr_f, f"Lotes/estr={res['qty']:.0f} | Contratos={res.get('qty_eff', res['qty']):.0f} | Prêm=R${res['premio']:.4f}",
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
            pnl_liq  = sign * float(res.get("qty_eff", res["qty"])) * (payoff_int - res["premio"])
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
                                           res["tipo"].lower())[gk] * sign * float(res.get("qty_eff", res["qty"]))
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

        h1(top, "📋  Resumo Executivo COE/POF\nEstruturador: Davi Henrique de Souza Amâncio").grid(row=0, column=0, padx=8, pady=4)

        btn(top, "🔄  Gerar Resumo", self._gerar_resumo, P["accent2"], width=180).grid(
            row=0, column=1, padx=8)
        btn(top, "📋  Copiar", self._copiar_resumo, P["success"], P["green"], "#000", width=120).grid(
            row=0, column=2, padx=4)
        btn(top, "💾  Salvar .txt", self._salvar_resumo, P["card2"], width=130).grid(
            row=0, column=3, padx=4, sticky="w")
        btn(top, "📄  Exportar PDF", self._exportar_pdf, P["accent3"], width=150).grid(
            row=0, column=4, padx=4, sticky="w")
        btn(top, "📘  Manual PDF", self._exportar_manual_instrucao, P["card2"], width=150).grid(
            row=0, column=5, padx=4, sticky="w")

        # Área de texto
        self._resumo_text = ctk.CTkTextbox(
            parent, font=ctk.CTkFont(family="Courier", size=12),
            fg_color=P["card"], text_color=P["text"],
            border_color=P["border"], border_width=1,
            corner_radius=10, wrap="none",
        )
        self._resumo_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    def _gerar_resumo(self):
        if not self._require_market_data():
            return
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
        cdi_diario_pct  = s.cdi_diario * 100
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

        premio_liquido = s.alocacao_derivativos_real().get("premio_liquido_real", premio_total_venda - premio_total_compra)
        aloc_real = s.alocacao_derivativos_real()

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
        ipca_mensal_real = float(s.ipca_mensal)
        ipca_aa_real     = float(s.ipca_aa)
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

        # ── Break-even CDI e IPCA
        # Regra correta: o payoff intrínseco precisa cobrir benchmark - retorno do caixa - prêmio líquido real.
        # Para straddle comprado, prêmio_liquido é negativo; portanto o alvo fica mais distante, como deve ser.
        alvo_cdi  = cdi_reais  - ret_caixa - premio_liquido
        alvo_ipca = ipca_reais - ret_caixa - premio_liquido

        spot_ref = S0_check if S0_check > 0 else (s.spot or 1)
        S_min = max(0.01, spot_ref * 0.05)
        S_max = spot_ref * 3.0
        be_cdi  = s.benchmark_breakevens(alvo_cdi, spot_ref)  if s.legs else []
        be_ipca = s.benchmark_breakevens(alvo_ipca, spot_ref) if s.legs else []

        def _fmt_be(bes, spot):
            if not bes:
                return ("  Não calculado (sem pernas cadastradas ou estrutura sem cruzamento no intervalo analisado)\n"
                        f"  → Intervalo de busca: R$ {S_min:,.2f} a R$ {S_max:,.2f}")
            linhas = []
            for b in bes:
                var_pct = (b/spot - 1)*100 if spot > 0 else 0
                linhas.append(f"  R$ {b:,.2f}  ({var_pct:+.1f}% vs spot_inicio)")
            return "\n".join(linhas)

        # ── Diagnóstico geral (CDI alinhado à taxa prefixada?)
        diag_geral = []
        if cdi_alert:
            diag_geral.append(cdi_alert.strip())
        if du_total_check != du:
            diag_geral.append(f"⚠️  DU calculado ({du_total_check}) difere do DU do AppState ({du}) — reconferir datas")
        if S0_check == s.spot and s.prices_hist:
            diag_geral.append("⚠️  S0 = spot atual por ausência de cotação histórica válida para data_inicio. Se data_inicio for futura, isso é proxy operacional, não preço realizado.")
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

        # ── Regime Quant / Markov Stress para o resumo executivo
        markov_bloco = ""
        try:
            prices_mkv = np.asarray(s.prices, dtype=float) if getattr(s, "prices", None) is not None else np.array([])
            prices_mkv = prices_mkv[np.isfinite(prices_mkv)]
            prices_mkv = prices_mkv[prices_mkv > 0]
            if len(prices_mkv) >= 65:
                spot_mkv = s.spot if s.spot > 0 else float(prices_mkv[-1])
                result_mkv = getattr(s, "markov_result", None)
                old_spot_mkv = float((result_mkv or {}).get("spot", 0) or 0) if isinstance(result_mkv, dict) else 0
                if not isinstance(result_mkv, dict) or abs(old_spot_mkv - spot_mkv) > max(0.01, 0.0005 * max(spot_mkv, 1.0)):
                    result_mkv = self.markov_eng.run(
                        prices=prices_mkv,
                        spot=spot_mkv,
                        horizon_days=max(1, du_total_check),
                        lookback_days=min(252, max(65, len(prices_mkv)-1)),
                        decay=0.97,
                        n_sims=5000,
                        seed=42,
                    )
                    s.markov_result = result_mkv
                snap_mkv = result_mkv.get("feature_snapshot", {})
                met_mkv = result_mkv.get("metrics", {})
                sync_mkv = "OK" if abs(float(result_mkv.get("spot", 0) or 0) - spot_mkv) <= max(0.01, 0.0005 * max(spot_mkv, 1.0)) else "DIVERGENTE"
                obs_mkv = result_mkv.get("transition_obs_by_state", [])
                labels_mkv = result_mkv.get("state_labels", [])
                samples_mkv = " | ".join(
                    f"{lab}:{int(obs_mkv[i]) if i < len(obs_mkv) else 0}" for i, lab in enumerate(labels_mkv)
                )
                pnl_mkv_txt = "  P&L Markov estrutura: sem pernas cadastradas"
                if s.legs:
                    pnl_mkv = np.asarray(s.payoff(result_mkv["final_prices"]), dtype=float)
                    result_mkv["pnl_metrics"] = {
                        "mean": float(np.mean(pnl_mkv)),
                        "p05": float(np.percentile(pnl_mkv, 5)),
                        "p50": float(np.percentile(pnl_mkv, 50)),
                        "p95": float(np.percentile(pnl_mkv, 95)),
                        "prob_negative": float(np.mean(pnl_mkv < 0)),
                    }
                    pnl_mkv_txt = (
                        f"  P&L Markov estrutura: média R$ {np.mean(pnl_mkv):,.2f} | "
                        f"P5 R$ {np.percentile(pnl_mkv,5):,.2f} | "
                        f"P50 R$ {np.percentile(pnl_mkv,50):,.2f} | "
                        f"P95 R$ {np.percentile(pnl_mkv,95):,.2f} | "
                        f"Prob. negativo {(pnl_mkv < 0).mean()*100:.1f}%"
                    )
                markov_bloco = f"""
╠══════════════════════════════════════════════════════════════════════════════════╣
║  REGIME QUANT / MARKOV STRESS — Overlay do papel                              ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Regime D0           : {result_mkv.get('initial_state_label', '-')}  ({result_mkv.get('initial_source', '-')})
  Spot Open COE       : R$ {spot_mkv:,.2f}
  Spot Markov         : R$ {float(result_mkv.get('spot', 0) or 0):,.2f}  [{sync_mkv}]
  Horizonte Markov    : {int(result_mkv.get('horizon_days', du_total_check))} d.u.
  Lookback / λ        : {int(result_mkv.get('lookback_days', 0))} pregões / {float(result_mkv.get('decay', 0)):.2f}

  Retorno D-1 / D-5   : {snap_mkv.get('r1',0)*100:.2f}% / {snap_mkv.get('r5',0)*100:.2f}%
  Retorno D-20/D-60   : {snap_mkv.get('r20',0)*100:.2f}% / {snap_mkv.get('r60',0)*100:.2f}%
  Drawdown 20/60      : {snap_mkv.get('dd20',0)*100:.2f}% / {snap_mkv.get('dd60',0)*100:.2f}%
  Vol 20/60 a.a.      : {snap_mkv.get('vol20',0)*100:.2f}% / {snap_mkv.get('vol60',0)*100:.2f}%
  Distância MM20/MM60 : {snap_mkv.get('dist_ma20',0)*100:.2f}% / {snap_mkv.get('dist_ma60',0)*100:.2f}%

  Persist. Stress/Risk-off : {met_mkv.get('avg_riskoff_or_stress_share',0)*100:.1f}% do caminho simulado
  P(final Stress)          : {met_mkv.get('prob_stress_final',0)*100:.1f}%
  P(final Stress/Risk-off) : {met_mkv.get('prob_riskoff_or_stress_final',0)*100:.1f}%
  Preço esperado Markov    : R$ {met_mkv.get('expected_price',0):,.2f}
  Preço P5/P50/P95         : R$ {met_mkv.get('p05',0):,.2f} / R$ {met_mkv.get('p50',0):,.2f} / R$ {met_mkv.get('p95',0):,.2f}
{pnl_mkv_txt}

  Amostra por regime       : {samples_mkv}
  Leitura                  : Markov mede migração de regime do papel; não altera BS, MC, LSM ou COE Mesa.
"""
            else:
                markov_bloco = """
╠══════════════════════════════════════════════════════════════════════════════════╣
║  REGIME QUANT / MARKOV STRESS                                                  ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Não executado: carregue ativo com pelo menos 65 pregões para D-60/MM60.
"""
        except Exception as ex:
            markov_bloco = f"""
╠══════════════════════════════════════════════════════════════════════════════════╣
║  REGIME QUANT / MARKOV STRESS                                                  ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Não executado: {ex}
"""

        jpm = s.jpm_vols
        resumo = f"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║         RESUMO EXECUTIVO — COE / POF  v3.1                                     ║
║         Gerado em: {now:<58}║
║         Estruturador: {STRUCTURER_NAME:<54}║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  IDENTIFICAÇÃO DA OPERAÇÃO                                                      ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Ativo / Ticker     : {s.ticker or 'Não definido'}
  Estruturador       : {STRUCTURER_NAME}
  Estratégia         : {estrategia_nome}
  Cotação carregada  : R$ {s.spot:,.2f}  (informativa; não redefine S0 nem T)
  S0 de modelo       : R$ {S0_check:,.2f}  ← usado em BS / MC / payoff / comparativos
  Fonte do S0        : {getattr(s, 'spot_inicio_fonte', 'não auditado')}
  Data Início        : {s.data_base.strftime('%d/%m/%Y')}
  Data Vencimento    : {s.data_venc.strftime('%d/%m/%Y')}
  DU Modelo (início→venc) : {du_total_check} d.u.   T = {T_check:.4f} anos
  Regra temporal     : BS, MC, caixa, payoff, CDI/IPCA e auditoria usam apenas data_inicio→data_vencimento.
                       Data presente só pode entrar nos blocos LSM e Lagrange.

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

{markov_bloco}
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
  Regra temporal: Lagrange pode usar data presente apenas para atualização/regressão da curva;
  o horizonte de operação permanece data_inicio→data_vencimento.

╠══════════════════════════════════════════════════════════════════════════════════╣
║  ESTRUTURA DE OPÇÕES (POF) — Auditoria de Prêmios BS                           ║
╠══════════════════════════════════════════════════════════════════════════════════╣
{linhas_pernas}
  NOTA: ✅ = prêmio coerente com BS usando T=DU_MODELO e S0 de modelo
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

  Spot de referência / S0 modelo: R$ {spot_ref:,.2f}
  Fonte do S0:                    {getattr(s, 'spot_inicio_fonte', 'não auditado')}
  Cotação carregada:              R$ {s.spot:,.2f}  (informativa; não altera o horizonte do modelo)

╠══════════════════════════════════════════════════════════════════════════════════╣
║  DIAGNÓSTICO GERAL — CONSISTÊNCIA DE PARÂMETROS                                ║
╠══════════════════════════════════════════════════════════════════════════════════╣
{diag_str}

╠══════════════════════════════════════════════════════════════════════════════════╣
║  PARÂMETROS DE AUDITORIA TÉCNICA                                                ║
╠══════════════════════════════════════════════════════════════════════════════════╣
  Modelo de Prec.    : Black-Scholes (europeu, sem dividendos)
  T usado em BS/MC/payoff : DU_MODELO/252 = {T_check:.4f} anos  (data_inicio → data_venc)
  S0 usado em BS/MC/payoff : R$ {S0_check:.2f}
  Observação LSM/Lagrange : podem usar data presente apenas como marco de regressão/atualização operacional.
  Fonte do S0           : {getattr(s, 'spot_inicio_fonte', 'não auditado')}
  Nota S0               : se a data_inicio for futura, S0 é proxy pelo spot atual, não fechamento real futuro.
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

    def _refresh_lagrange_for_pdf_export(self):
        """Recalcula e replota a curva de volatilidade antes do PDF.

        Evita exportar smile/skew/convexidade com estado velho quando o usuário
        gerou Monte Carlo/LSM depois da primeira curva de vol. O PDF deve sempre
        usar os parâmetros oficiais atuais da operação.
        """
        try:
            s = self.app
            S0 = s.spot_inicio if getattr(s, "spot_inicio", 0) > 0 else getattr(s, "spot", 0)
            if not S0 or S0 <= 0:
                return
            mu = float(getattr(s, "taxa_prefixada", 0) or getattr(s, "cdi_aa", 0) or 0)
            vol = float(getattr(s, "vol_ewma", 0) or getattr(s, "lag_vol_atm", 0) or 0.25)
            du = max(int(getattr(s, "du", 0) or 0), 1)
            full = FinancialEngine.lagrange_from_mc_full(S0, mu, vol, du, n_sims=5000, seed=42)
            if not full:
                return
            s.lagrange_auto_ready = True
            s.lagrange_auto_nodes_k = np.array(full["nodes_k"], dtype=float)
            s.lagrange_auto_nodes_v = np.array(full["nodes_v"], dtype=float)
            s.lagrange_auto_all_k = np.array(full.get("all_k", full["nodes_k"]), dtype=float)
            s.lagrange_auto_all_v = np.array(full.get("all_v", full["nodes_v"]), dtype=float)
            s.lagrange_skew_otm_auto = float(full.get("skew_otm", 0) or 0)
            s.lagrange_skew_itm_auto = float(full.get("skew_itm", 0) or 0)
            s.lag_vol_atm = vol
            s.lag_skew_otm = s.lagrange_skew_otm_auto
            s.lag_skew_itm = s.lagrange_skew_itm_auto
            s.lagrange_fonte = "PDF refresh: Monte Carlo oficial da operação"

            # Atualiza campos e replota se a aba de curva já existir.
            try:
                if hasattr(self, "vol_atm"):
                    self.vol_atm.delete(0, "end"); self.vol_atm.insert(0, f"{vol*100:.2f}")
                    self.vol_spot.delete(0, "end"); self.vol_spot.insert(0, f"{S0:.2f}")
                    self.vol_skew_otm.delete(0, "end"); self.vol_skew_otm.insert(0, f"{s.lagrange_skew_otm_auto*100:.2f}")
                    self.vol_skew_itm.delete(0, "end"); self.vol_skew_itm.insert(0, f"{s.lagrange_skew_itm_auto*100:.2f}")
                    self._draw_vol_curve()
            except Exception as draw_ex:
                print(f"⚠️ Replot curva vol para PDF falhou: {draw_ex}")
        except Exception as ex:
            print(f"⚠️ Refresh Lagrange para PDF falhou: {ex}")

    # ══════════════════════════════════════════════════════════════════════
    # EXPORTAÇÃO PDF FORMATADA (presentável a cliente)
    # ══════════════════════════════════════════════════════════════════════
    def _exportar_pdf(self):
        """Exporta o relatorio institucional quantitativo completo."""
        if not self._require_market_data():
            return
        if not _REPORTLAB_OK:
            messagebox.showerror(
                "ReportLab não instalado",
                "Para exportar PDF, instale o ReportLab:\n\n  pip install reportlab\n\nDepois reinicie o programa."
            )
            return

        # Recalcula smile/skew/convexidade antes de qualquer resumo/PDF.
        self._refresh_lagrange_for_pdf_export()
        # Regenera o resumo para o anexo auditável não carregar curva antiga.
        self._gerar_resumo()

        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf"), ("Todos", "*.*")],
            initialfile=f"relatorio_institucional_coe_pof_{date.today().isoformat()}.pdf"
        )
        if not path:
            return

        try:
            exporter = InstitutionalPDFExporter(
                app_state=self.app,
                financial_engine=FinancialEngine,
                market_client=self.brapi,
                resumo_texto=self.app.resumo_texto,
                config=PDFExportConfig(output_dir=Path(os.path.dirname(path) or "exports"))
            )
            exporter.export(path)
            messagebox.showinfo("✅ PDF institucional exportado", f"Relatório salvo em:\n{path}")
        except Exception as ex:
            messagebox.showerror(
                "Erro PDF",
                f"Falha ao gerar PDF institucional:\n{str(ex)}\n\n"
                "Verifique dependências:\n  pip install reportlab matplotlib numpy pandas scipy requests customtkinter"
            )

    def _exportar_manual_instrucao(self):
        """Exporta PDF separado com manual operacional e glossario."""
        if not _REPORTLAB_OK:
            messagebox.showerror(
                "ReportLab não instalado",
                "Para exportar o manual em PDF, instale o ReportLab:\n\n  pip install reportlab"
            )
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf"), ("Todos", "*.*")],
            initialfile=f"manual_operacional_coe_pof_{date.today().isoformat()}.pdf"
        )
        if not path:
            return

        try:
            exporter = InstitutionalPDFExporter(
                app_state=self.app,
                financial_engine=FinancialEngine,
                market_client=self.brapi,
                resumo_texto=self.app.resumo_texto,
                config=PDFExportConfig(output_dir=Path(os.path.dirname(path) or "exports"))
            )
            exporter.export_manual(path)
            messagebox.showinfo("✅ Manual exportado", f"Manual salvo em:\n{path}")
        except Exception as ex:
            messagebox.showerror("Erro Manual PDF", f"Falha ao gerar manual:\n{str(ex)}")



# ─────────────────────────────────────────────────────────────────────────────
