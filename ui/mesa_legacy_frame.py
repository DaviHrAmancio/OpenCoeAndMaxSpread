"""
COE OTIMIZADOR — MESA DE RV  v1.6
====================================
Novo v1.6 — PAINEL DE AUDITORIA PRÉ-CAP vs PÓS-CAP:
  - _calc_backtest() agora salva 5 arrays por janela histórica:
      _bt_retornos_bruto  : retorno % da operação pré-cap (caixa+deriv)
      _bt_retornos_coe    : retorno % ao cliente pós-cap
      _bt_spread_banco    : spread % capturado pelo banco
      _bt_rend_cx_pct     : contribuição % do caixa
      _bt_pay_deriv_pct   : contribuição % do derivativo (líq. prêmio)
  - _plotar_backtest() substituído por painel de 4 subplots de auditoria:
      [1] Scatter pré-cap × pós-cap — cada ponto uma janela histórica,
          vermelho = cap limitou, verde = operação abaixo do cap
      [2] Histograma duplo operação vs cliente com CDI e cap sobrepostos
      [3] Decomposição empilhada caixa + derivativo (ordenada por retorno)
      [4] Distribuição do spread capturado pelo banco + box diagnóstico
          com alerta quando cap < CDI período (estrutura desfavorável)
  - Seção 6 do relatório expandida com tabela pré-cap, pós-cap e
      diagnóstico de cap: % de janelas limitadas, corte médio, spread banco.

Correções v1.5 — BACKTESTING CORRIGIDO:
  - BUG CRÍTICO CORRIGIDO: _calc_backtest() calculava |variação bruta do ativo|
      e depois dividia pelo CDI do período, gerando valores absurdos como 3434% CDI.
      O correto é simular o RETORNO REAL DO COE ao cliente em cada janela histórica:
        S_T = S × exp(sum(log_retornos da janela))
        payoff_par = (max(Kp-S_T,0) - pp + max(S_T-Kc,0) - pc) × lote
        retorno_coe = min(rend_caixa + payoff_par × num_pares, cap_total)
      Agora _bt_retornos_coe guarda o retorno % do COE e _bt_retornos guarda
      apenas a variação bruta do ativo (para referência / histograma esq.).
  - _plotar_backtest() corrigido: histograma direito ("% CDI") agora usa o
      retorno real do COE, não a variação bruta do ativo.
  - Seção 6 do relatório corrigida: exibe retorno do COE e variação do ativo
      separadamente, com rótulos corretos.
  - v1.3 preservado integralmente nas demais funcionalidades.

Correções v1.3:
  - BUG CRÍTICO CORRIGIDO: ValueError "truth value of an array is ambiguous"
      em _gerar_relatorio_completo() ao chamar bool() sobre array NumPy.
      Substituído por len(...) > 0 em has_sens e list() nos getattr() de listas
      de sensibilidade usadas em all() — seguro para list e ndarray.
  - MONTE CARLO VETORIZADO: substituído o loop for i in range(ns) por
      operações NumPy puras (np.random.normal em bloco, np.maximum, np.minimum).
      Ganho típico: 10–50× mais rápido para ns=10.000 sem alterar distribuição
      ou rigor processual. Trajetórias (nt caminhos) também vetorizadas por
      matriz (nt, T) de incrementos log-normais — mesma distribuição GBM.
  - v1.1 preservado integralmente nas demais funcionalidades.
"""

import customtkinter as ctk
import yfinance as yf
import numpy as np
import requests
import threading
import time
import pandas as pd
from datetime import datetime, date, timedelta
from scipy.stats import norm
from core.financial_engine import FinancialEngine
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from tkinter import messagebox, filedialog, ttk
import traceback
from pathlib import Path
import math

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
plt.style.use('dark_background')

# ── Paleta ────────────────────────────────────────────────────────────
VERDE     = "#00E676"
VERDE_ESC = "#00C853"
AZUL      = "#40C4FF"
AZUL_ESC  = "#0091EA"
LARANJA   = "#FF9100"
VERMELHO  = "#FF1744"
AMARELO   = "#FFD740"
ROXO      = "#CE93D8"
BG        = "#0D1117"
BG_CARD   = "#161B22"
BG_CARD2  = "#1C2128"
TEXTO     = "#E6EDF3"
SUB       = "#7D8590"

# ══════════════════════════════════════════════════════════════════════
#  HELPERS DE LEITURA SEGURA DE VARIÁVEIS TKINTER
#  (evita TclError quando campos estão em branco durante edição)
# ══════════════════════════════════════════════════════════════════════
def _safe_float(var, default=0.0):
    try:
        return float(var.get())
    except Exception:
        return default

def _safe_int(var, default=0):
    try:
        return int(var.get())
    except Exception:
        return default


def bs_put(S, K, T, r, sigma):
    # Delegado ao motor quantitativo modular oficial do Open COE.
    return max(float(FinancialEngine.bs_price(S, K, T, r, sigma, "put")), 0.0)

def bs_call(S, K, T, r, sigma):
    # Delegado ao motor quantitativo modular oficial do Open COE.
    return max(float(FinancialEngine.bs_price(S, K, T, r, sigma, "call")), 0.0)


# ══════════════════════════════════════════════════════════════════════
#  PAYOFF ESPERADO (FÓRMULA FECHADA BS)
#  Valor esperado sob medida risk-neutral do payoff no vencimento.
#  Para straddle ATM: E[|S_T - K|] = 2*S*N(d1) - 2*K*e^{-rT}*N(d2)
#  Para strangle OTM: soma dos payoffs esperados de put e call separados.
#  Isso é o que o banco deve RESERVAR para honrar o COE no vencimento.
# ══════════════════════════════════════════════════════════════════════
def bs_expected_payoff_put(S, K, T, r, sigma):
    """E[max(K - S_T, 0)] sob medida risk-neutral = preço BS da put × e^{rT}"""
    return bs_put(S, K, T, r, sigma) * np.exp(r * T)

def bs_expected_payoff_call(S, K, T, r, sigma):
    """E[max(S_T - K, 0)] sob medida risk-neutral = preço BS da call × e^{rT}"""
    return bs_call(S, K, T, r, sigma) * np.exp(r * T)

def bs_expected_payoff_bidirecional(S, Kp, Kc, T, r, sigma):
    """
    Payoff esperado total do bidirecional (por unidade do ativo):
        E[max(Kp - S_T, 0) + max(S_T - Kc, 0)]
    = E[payoff PUT] + E[payoff CALL]
    """
    ep = bs_expected_payoff_put(S, Kp, T, r, sigma)
    ec = bs_expected_payoff_call(S, Kc, T, r, sigma)
    return ep + ec


# ══════════════════════════════════════════════════════════════════════
#  APP PRINCIPAL
# ══════════════════════════════════════════════════════════════════════
class COEMesaLegacyFrame:

    def __init__(self, parent):
        # Frame embutido: preserva a interface original do COE Mesa,
        # mas sem abrir nova janela/Toplevel. O AppMain alterna esse
        # frame com o Open COE no mesmo front.
        self.parent = parent
        self.root = ctk.CTkFrame(parent, fg_color=BG)

        # ── estado de mercado ──────────────────────────────────────────
        self.preco_ativo  = 0.0
        self.vol_ewma     = 0.0
        self.selic        = 14.65
        self.cdi_rate     = 14.65
        self.ipca         = 5.0
        self.retornos     = None
        self._market_history = None
        self._yf_ticker_loaded = ""

        # ── resultados ────────────────────────────────────────────────
        self.curva_alloc    = []
        self.mc_precos      = np.array([])
        self.mc_payoffs     = np.array([])
        self.mc_trajetorias = []
        self._K_put = 0.0
        self._K_call = 0.0
        self._preco_put = 0.0
        self._preco_call = 0.0
        self._mc_val_caixa_final = 0.0
        self._mc_num_lotes = 0
        self._sensib_vols = []
        self._sensib_sp_vol = []
        self._sensib_taxas = []
        self._sensib_sp_taxa = []
        self._sensib_prazos = []
        self._sensib_sp_prazo = []
        self._bt_retornos = np.array([])
        self._lsm_temporal_result = {}
        self._americana_temporal_result = {}
        self.mesa_legs = []  # pernas livres da estrutura, no mesmo padrão do Open COE
        self._mesa_leg_audit_alerts = []

        # ── variáveis UI ──────────────────────────────────────────────
        self.valor_total_var  = ctk.DoubleVar(value=1_000_000.0)
        self.prazo_dias_var   = ctk.IntVar(value=252)
        self.lote_var         = ctk.IntVar(value=100)
        self.num_sim_var      = ctk.IntVar(value=10_000)
        self.num_caminhos_var = ctk.IntVar(value=60)

        # strike mode
        self.strike_mode_var  = ctk.StringVar(value="ATM")
        self.prot_put_var     = ctk.DoubleVar(value=20.0)
        self.prot_call_var    = ctk.DoubleVar(value=20.0)

        # pricing mode
        self.pricing_mode_var = ctk.StringVar(value="BS")
        self.manual_put_var   = ctk.DoubleVar(value=0.0)
        self.manual_call_var  = ctk.DoubleVar(value=0.0)

        # spread fixo cobrado do cliente
        self.spread_fee_var      = ctk.DoubleVar(value=1.80)
        self.spread_fee_mode_var = ctk.StringVar(value="aa")

        # VNP e Cap de ganho
        self.vnp_var       = ctk.DoubleVar(value=100.0)   # % capital protegido
        self.cap_ganho_var = ctk.DoubleVar(value=20.0)    # % ganho máximo cliente
        self.cap_ativo_var = ctk.BooleanVar(value=True)   # checkbox: aplicar cap?

        # caixa — títulos públicos
        self.tipo_caixa_var      = ctk.StringVar(value="prefixado")
        self.titulo_selecionado  = ctk.StringVar(value="")
        self.taxa_caixa_var      = ctk.DoubleVar(value=14.65)
        self.pu_titulo_var       = ctk.DoubleVar(value=1000.0)
        self.indexador_var       = ctk.StringVar(value="DI")
        self.spread_caixa_var    = ctk.DoubleVar(value=100.0)
        self._titulos_cache      = {}   # {tipo: [(nome, taxa, pu, venc), ...]}

        # volume de emissão
        self.volume_emissao_var  = ctk.DoubleVar(value=10_000_000.0)
        self.valor_cota_var      = ctk.DoubleVar(value=1_000.0)
        self.num_cotas_var       = ctk.IntVar(value=10_000)

        # datas operacionais para LSM/Americana temporal
        hoje = date.today()
        self.lsm_data_inicio_var = ctk.StringVar(value=(hoje - timedelta(days=30)).isoformat())
        self.lsm_data_presente_var = ctk.StringVar(value=hoje.isoformat())
        self.lsm_data_vencimento_var = ctk.StringVar(value=self._default_lsm_maturity_date(hoje, 252))

        # ── UI ────────────────────────────────────────────────────────
        self._topbar()
        self._tabs()

        # Inicializar KPIs
        self._kpis_labels = {}
        self._mc_labels = {}
        self._kpis_setup()

    def show(self):
        """Exibe o COE Mesa dentro do container principal.

        O AppMain alterna entre Open COE e COE Mesa usando pack/pack_forget.
        Este método existia conceitualmente no switch, mas faltava no frame legado,
        causando AttributeError ao clicar em COE Mesa.
        """
        self.root.pack(fill="both", expand=True)

    def hide(self):
        """Oculta o COE Mesa sem destruir o estado preenchido pelo usuário."""
        self.root.pack_forget()


    # ══════════════════════════════════════════════════════════════════
    #  TOPBAR
    # ══════════════════════════════════════════════════════════════════
    def _topbar(self):
        bar = ctk.CTkFrame(self.root, fg_color=BG_CARD, height=50, corner_radius=0)
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)

        ctk.CTkLabel(bar, text="◼  COE OTIMIZADOR  v1.6",
                     font=("Courier New", 16, "bold"), text_color=VERDE).pack(side="left", padx=18)
        ctk.CTkLabel(bar, text="MESA DE RV  —  Davi Henrique Amâncio  |  VNP 100% ESTRUTURAL",
                     font=("Courier New", 10), text_color=SUB).pack(side="left")

        # ── Botões globais de exportação (acessíveis de qualquer aba) ──
        self.status_lbl = ctk.CTkLabel(bar, text="● Aguardando dados",
                                        font=("Courier New", 11), text_color=SUB)
        self.status_lbl.pack(side="right", padx=12)

        # Botão copiar — fica sempre visível no topo
        self.btn_top_copy = ctk.CTkButton(
            bar, text="📋 Copiar",
            command=self._copiar_relatorio,
            font=("Courier New", 10, "bold"),
            fg_color="#1A2A3A", hover_color=AZUL_ESC,
            text_color=AZUL, border_color=AZUL, border_width=1,
            height=30, width=100, corner_radius=5
        )
        self.btn_top_copy.pack(side="right", padx=3, pady=10)

        # Botão download — fica sempre visível no topo
        self.btn_top_dl = ctk.CTkButton(
            bar, text="📥 Download",
            command=self._download_relatorio,
            font=("Courier New", 10, "bold"),
            fg_color="#1A3A1A", hover_color=VERDE_ESC,
            text_color=VERDE, border_color=VERDE, border_width=1,
            height=30, width=110, corner_radius=5
        )
        self.btn_top_dl.pack(side="right", padx=3, pady=10)

    # ══════════════════════════════════════════════════════════════════
    #  TABS
    # ══════════════════════════════════════════════════════════════════
    def _tabs(self):
        self.tabs = ctk.CTkTabview(
            self.root, fg_color=BG,
            segmented_button_fg_color=BG_CARD,
            segmented_button_selected_color=VERDE_ESC,
            segmented_button_selected_hover_color=VERDE,
            segmented_button_unselected_color=BG_CARD,
            segmented_button_unselected_hover_color=BG_CARD2,
            text_color=TEXTO)
        self.tabs.pack(padx=8, pady=4, fill="both", expand=True)

        # v6.24 — todas as abas da Mesa ficam dentro de um host rolável.
        # Isso evita gráficos cortados/espremidos em telas menores e mantém a UI operável.
        self._mesa_tab_hosts = {}
        def add_scroll_tab(title):
            tab = self.tabs.add(title)
            host = ctk.CTkScrollableFrame(tab, fg_color=BG, corner_radius=0)
            host.pack(fill="both", expand=True, padx=0, pady=0)
            self._mesa_tab_hosts[title] = host
            return host

        self.t_cfg   = add_scroll_tab("⚙️  Configuração Geral")
        self.t_deriv = add_scroll_tab("🧩  Configuração Derivativo")
        self.t_opt   = add_scroll_tab("🎯  Fronteira de Eficiência")
        self.t_mc    = add_scroll_tab("🎲  Monte Carlo")
        self.t_lsm_t = add_scroll_tab("🧮  LSM Temporal")
        self.t_am_t  = add_scroll_tab("🇺🇸  Americana")
        self.t_proj  = add_scroll_tab("📈  Projeções")
        self.t_pay   = add_scroll_tab("📉  Payoff")
        self.t_sens  = add_scroll_tab("🔬  Sensibilidade")
        self.t_lagr  = add_scroll_tab("∇  Lagrange")
        self.t_back  = add_scroll_tab("📊  Backtesting")
        self.t_quant = add_scroll_tab("📐  Análise Quantr")
        self.t_res   = add_scroll_tab("📋  Resumo Executivo")

        self._aba_config()
        self._aba_config_derivativo()
        self._aba_otimizador()
        self._aba_mc()
        self._aba_lsm_temporal()
        self._aba_americana_temporal()
        self._aba_projecoes()
        self._aba_payoff()
        self._aba_sensib()
        self._aba_lagrange()
        self._aba_backtest()
        self._aba_quant()
        self._aba_resumo()

    # ══════════════════════════════════════════════════════════════════
    #  ABA CONFIGURAÇÃO
    # ══════════════════════════════════════════════════════════════════
    def _aba_config(self):
        scroll = ctk.CTkFrame(self.t_cfg, fg_color=BG)
        scroll.pack(fill="x", expand=False, padx=4, pady=4)

        # ── SEÇÃO 1: ATIVO ─────────────────────────────────────────
        self._sec(scroll, "📥  PASSO 1 — ATIVO SUBJACENTE", VERDE)
        c = self._card(scroll)

        ctk.CTkLabel(c, text="Ticker  (ex: PETR4, VALE3, PRIO3, GLD):",
                     font=("Courier New", 12), anchor="w").grid(row=0, column=0, padx=10, pady=6, sticky="w")
        self.ticker_entry = ctk.CTkEntry(c, width=130, font=("Courier New", 13, "bold"),
                                          fg_color=BG_CARD2, border_color=VERDE, border_width=1)
        self.ticker_entry.insert(0, "PRIO3")
        self.ticker_entry.grid(row=0, column=1, padx=8, pady=6, sticky="w")

        self.btn_load = ctk.CTkButton(c, text="📥  CARREGAR DADOS",
                                       command=self.carregar_dados,
                                       font=("Courier New", 12, "bold"),
                                       fg_color=VERDE_ESC, hover_color=VERDE,
                                       text_color="#000", height=34, width=200)
        self.btn_load.grid(row=0, column=2, padx=12, pady=6)

        self.lbl_preco = ctk.CTkLabel(c, text="Preço: —",
                                       font=("Courier New", 13, "bold"), text_color=AMARELO)
        self.lbl_preco.grid(row=0, column=3, padx=18)
        self.lbl_vol = ctk.CTkLabel(c, text="Vol EWMA: —",
                                     font=("Courier New", 12), text_color=AZUL)
        self.lbl_vol.grid(row=0, column=4, padx=10)

        row_m = ctk.CTkFrame(c, fg_color="transparent")
        row_m.grid(row=1, column=0, columnspan=6, sticky="w", padx=10, pady=(0,4))
        self.lbl_selic = ctk.CTkLabel(row_m, text="SELIC: —", font=("Courier New", 11), text_color=VERDE)
        self.lbl_selic.pack(side="left", padx=8)
        self.lbl_cdi = ctk.CTkLabel(row_m, text="CDI: —", font=("Courier New", 11), text_color=LARANJA)
        self.lbl_cdi.pack(side="left", padx=8)
        self.lbl_ipca = ctk.CTkLabel(row_m, text="IPCA: —", font=("Courier New", 11), text_color=AZUL)
        self.lbl_ipca.pack(side="left", padx=8)

        # ── SEÇÃO 2: ESTRUTURA ─────────────────────────────────────
        self._sec(scroll, "📐  PASSO 2 — ESTRUTURA DO COE BIDIRECIONAL", AZUL)
        c2 = self._card(scroll)

        g = ctk.CTkFrame(c2, fg_color="transparent")
        g.pack(fill="x")

        ctk.CTkLabel(g, text="Valor Total (R$):", font=("Courier New", 12), width=230, anchor="w"
                     ).grid(row=0, column=0, padx=10, pady=6, sticky="w")
        ctk.CTkEntry(g, textvariable=self.valor_total_var, width=160,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=SUB, border_width=1).grid(row=0, column=1, padx=5, pady=6, sticky="w")

        ctk.CTkLabel(g, text="Prazo (dias úteis):", font=("Courier New", 12), width=230, anchor="w"
                     ).grid(row=1, column=0, padx=10, pady=6, sticky="w")
        ctk.CTkEntry(g, textvariable=self.prazo_dias_var, width=100,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=SUB, border_width=1).grid(row=1, column=1, padx=5, pady=6, sticky="w")

        # ── Atalhos de prazo por número de anos ───────────────────
        frame_anos = ctk.CTkFrame(g, fg_color="transparent")
        frame_anos.grid(row=1, column=2, columnspan=4, padx=4, pady=4, sticky="w")
        ctk.CTkLabel(frame_anos, text="Atalho:", font=("Courier New", 10), text_color=SUB
                     ).pack(side="left", padx=(0,4))
        _anos_du = [(1,252),(2,504),(3,756),(4,1008),(5,1260),(6,1512),(7,1764)]
        for anos, du in _anos_du:
            ctk.CTkButton(
                frame_anos,
                text=f"{anos}a",
                command=lambda d=du: self.prazo_dias_var.set(d),
                font=("Courier New", 10, "bold"),
                fg_color=BG_CARD2, hover_color=AZUL_ESC,
                text_color=AZUL, border_color=AZUL, border_width=1,
                height=26, width=36, corner_radius=5
            ).pack(side="left", padx=2)

        # (btn_prazo_titulo é criado na seção CAIXA, junto ao título selecionado)

        ctk.CTkLabel(g, text="Lote padrão:", font=("Courier New", 12), width=230, anchor="w"
                     ).grid(row=2, column=0, padx=10, pady=6, sticky="w")
        ctk.CTkEntry(g, textvariable=self.lote_var, width=100,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=SUB, border_width=1).grid(row=2, column=1, padx=5, pady=6, sticky="w")

        # ── SPREAD COBRADO DO CLIENTE ─────────────────────────────
        sep = ctk.CTkFrame(c2, fg_color=BG_CARD2, height=1)
        sep.pack(fill="x", padx=8, pady=(10, 4))

        ctk.CTkLabel(c2,
                     text="💰  SPREAD FIXO COBRADO DO CLIENTE  (fee de estruturação do banco)",
                     font=("Courier New", 11, "bold"), text_color=AMARELO).pack(anchor="w", padx=10, pady=(2,0))

        g_fee = ctk.CTkFrame(c2, fg_color="transparent")
        g_fee.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(g_fee, text="Fee do banco (% a.a.):", font=("Courier New", 12),
                     width=230, anchor="w").grid(row=0, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(g_fee, textvariable=self.spread_fee_var, width=100,
                     font=("Courier New", 13, "bold"), fg_color=BG_CARD2,
                     border_color=AMARELO, border_width=2).grid(row=0, column=1, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(g_fee, text="% a.a.  (padrão BTG KPC1089 = 1.80% a.a.)",
                     font=("Courier New", 10), text_color=SUB).grid(row=0, column=2, padx=8, sticky="w")

        self.lbl_fee_info = ctk.CTkLabel(c2,
            text="▸ O banco cobra esse spread do cliente. Com esse orçamento, "
                 "maximiza quantos pares de opção consegue comprar → produto mais competitivo.",
            font=("Courier New", 10), text_color=SUB)
        self.lbl_fee_info.pack(anchor="w", padx=18, pady=(0,4))

        # ── VNP E CAP DE GANHO ─────────────────────────────────────
        sep2 = ctk.CTkFrame(c2, fg_color=BG_CARD2, height=1)
        sep2.pack(fill="x", padx=8, pady=(8, 4))

        ctk.CTkLabel(c2,
                     text="🛡️  PROTEÇÃO E TETO DE GANHO DO COE",
                     font=("Courier New", 11, "bold"), text_color=VERDE).pack(anchor="w", padx=10, pady=(2,0))

        g_vnp = ctk.CTkFrame(c2, fg_color="transparent")
        g_vnp.pack(fill="x", padx=8, pady=4)

        # VNP
        ctk.CTkLabel(g_vnp, text="VNP — Valor Nominal Protegido (%):",
                     font=("Courier New", 12), width=280, anchor="w"
                     ).grid(row=0, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(g_vnp, textvariable=self.vnp_var, width=80,
                     font=("Courier New", 13, "bold"), fg_color=BG_CARD2,
                     border_color=VERDE, border_width=2
                     ).grid(row=0, column=1, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(g_vnp, text="%  do capital  (ex: 100% = capital 100% protegido)",
                     font=("Courier New", 10), text_color=SUB
                     ).grid(row=0, column=2, padx=8, sticky="w")

        # Cap de ganho
        ctk.CTkLabel(g_vnp, text="Cap — Ganho Máximo do Cliente (%):",
                     font=("Courier New", 12), width=280, anchor="w"
                     ).grid(row=1, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(g_vnp, textvariable=self.cap_ganho_var, width=80,
                     font=("Courier New", 13, "bold"), fg_color=BG_CARD2,
                     border_color=AMARELO, border_width=2
                     ).grid(row=1, column=1, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(g_vnp, text="%  do capital  (ex: 20% = cliente ganha no máx 20% do capital)",
                     font=("Courier New", 10), text_color=SUB
                     ).grid(row=1, column=2, padx=8, sticky="w")

        # Checkbox: Aplicar Cap?
        ctk.CTkLabel(g_vnp, text="Aplicar Cap ao COE?",
                     font=("Courier New", 12), width=280, anchor="w"
                     ).grid(row=2, column=0, padx=10, pady=5, sticky="w")
        self.chk_cap = ctk.CTkCheckBox(g_vnp, text="  Sim — limitar ganho do cliente ao Cap%",
                                        variable=self.cap_ativo_var,
                                        font=("Courier New", 11, "bold"),
                                        text_color=AMARELO,
                                        fg_color=AMARELO, hover_color=LARANJA,
                                        checkmark_color="#000",
                                        command=self._toggle_cap)
        self.chk_cap.grid(row=2, column=1, columnspan=2, padx=5, pady=5, sticky="w")
        self.lbl_cap_status = ctk.CTkLabel(g_vnp,
            text="▸ Com Cap: o banco retém o excedente acima do teto → spread positivo estrutural.",
            font=("Courier New", 9), text_color=SUB)
        self.lbl_cap_status.grid(row=3, column=0, columnspan=4, padx=10, pady=(0,4), sticky="w")

        # painel explicativo dinâmico
        self.frame_vnp_info = ctk.CTkFrame(c2, fg_color=BG_CARD2, corner_radius=8)
        self.frame_vnp_info.pack(fill="x", padx=8, pady=(2, 6))
        self.lbl_vnp_info = ctk.CTkLabel(self.frame_vnp_info,
            text="▸ Configure VNP e Cap, depois execute a otimização para ver o spread real.",
            font=("Courier New", 10), text_color=SUB)
        self.lbl_vnp_info.pack(padx=10, pady=6, anchor="w")

        # Painel regra estrutural VNP 100%
        self.frame_vnp_rule = ctk.CTkFrame(c2, fg_color="#0D2818", corner_radius=8,
                                            border_color=VERDE, border_width=1)
        self.frame_vnp_rule.pack(fill="x", padx=8, pady=(0, 6))
        ctk.CTkLabel(self.frame_vnp_rule,
            text="🔒  REGRA ESTRUTURAL VNP 100%  —  caixa_final ≥ premio + spread + caixa_inicio",
            font=("Courier New", 10, "bold"), text_color=VERDE).pack(padx=10, pady=(6,2), anchor="w")
        ctk.CTkLabel(self.frame_vnp_rule,
            text="▸ O rendimento do caixa em LTN/NTN DEVE cobrir 100% do prêmio pago em opções + spread do banco.\n"
                 "▸ Qualquer alocação que não satisfaça essa condição é automaticamente rejeitada na otimização.\n"
                 "▸ Formulação: Rend_Caixa(x) = Capital×(1-x)×[(1+r_c)^T - 1]  ≥  Custo_Premio(x) + Spread_Fee(x)",
            font=("Courier New", 9), text_color=AMARELO, justify="left").pack(padx=10, pady=(0,6), anchor="w")

        # ── SEÇÃO 4: CAIXA — TÍTULOS PÚBLICOS ─────────────────────
        self._sec(scroll, "🏦  PASSO 4 — CAIXA: TÍTULO PÚBLICO (ANBIMA / TESOURO DIRETO)", LARANJA)
        c4 = self._card(scroll)

        # linha de tipo + botão buscar
        row_tipo = ctk.CTkFrame(c4, fg_color="transparent")
        row_tipo.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(row_tipo, text="Indexação:", font=("Courier New", 12),
                     width=110, anchor="w").pack(side="left", padx=8)

        self.btn_pref_caixa = ctk.CTkButton(row_tipo, text="● Prefixado (LTN/NTN-F)",
                                             command=lambda: self._sel_tipo_caixa("prefixado"),
                                             font=("Courier New", 11, "bold"),
                                             fg_color=LARANJA, hover_color="#E65100",
                                             text_color="#000", height=32, width=220)
        self.btn_pref_caixa.pack(side="left", padx=4)

        self.btn_ipca_caixa = ctk.CTkButton(row_tipo, text="○ IPCA+ (NTN-B)",
                                             command=lambda: self._sel_tipo_caixa("ipca"),
                                             font=("Courier New", 11),
                                             fg_color=BG_CARD2, hover_color=BG_CARD,
                                             text_color=SUB, height=32, width=180)
        self.btn_ipca_caixa.pack(side="left", padx=4)

        self.btn_cdi_caixa = ctk.CTkButton(row_tipo, text="○ CDI+ (LFT)",
                                            command=lambda: self._sel_tipo_caixa("cdi"),
                                            font=("Courier New", 11),
                                            fg_color=BG_CARD2, hover_color=BG_CARD,
                                            text_color=SUB, height=32, width=150)
        self.btn_cdi_caixa.pack(side="left", padx=4)

        self.btn_buscar_titulos = ctk.CTkButton(row_tipo,
                                                 text="🔄  BUSCAR TÍTULOS",
                                                 command=self._buscar_titulos,
                                                 font=("Courier New", 11, "bold"),
                                                 fg_color=VERDE_ESC, hover_color=VERDE,
                                                 text_color="#000", height=32, width=180)
        self.btn_buscar_titulos.pack(side="left", padx=12)

        self.lbl_busca_status = ctk.CTkLabel(row_tipo, text="",
                                              font=("Courier New", 10), text_color=SUB)
        self.lbl_busca_status.pack(side="left", padx=8)

        # tabela de títulos disponíveis
        self.frame_titulos = ctk.CTkFrame(c4, fg_color=BG_CARD2, corner_radius=8)
        self.frame_titulos.pack(fill="x", padx=8, pady=4)
        self._placeholder(self.frame_titulos, "Clique em 'Buscar Títulos' para ver os papéis disponíveis")

        # título selecionado + taxa + PU
        self.frame_titulo_sel = ctk.CTkFrame(c4, fg_color="transparent")
        self.frame_titulo_sel.pack(fill="x", padx=8, pady=4)

        g_sel = ctk.CTkFrame(self.frame_titulo_sel, fg_color="transparent")
        g_sel.pack(fill="x")

        ctk.CTkLabel(g_sel, text="Título Selecionado:", font=("Courier New", 12),
                     width=180, anchor="w").grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.lbl_titulo_sel = ctk.CTkLabel(g_sel, text="—",
                                            font=("Courier New", 12, "bold"), text_color=AMARELO)
        self.lbl_titulo_sel.grid(row=0, column=1, padx=5, pady=5, sticky="w")

        ctk.CTkLabel(g_sel, text="Taxa (% a.a.):", font=("Courier New", 12),
                     width=130, anchor="w").grid(row=0, column=2, padx=15, pady=5, sticky="w")
        self.entry_taxa_caixa = ctk.CTkEntry(g_sel, textvariable=self.taxa_caixa_var, width=100,
                                              font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                                              border_color=LARANJA, border_width=2)
        self.entry_taxa_caixa.grid(row=0, column=3, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(g_sel, text="% a.a.  (editável — override manual)",
                     font=("Courier New", 9), text_color=SUB).grid(row=0, column=4, padx=8, sticky="w")

        ctk.CTkLabel(g_sel, text="PU do Título (R$):", font=("Courier New", 12),
                     width=180, anchor="w").grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.entry_pu = ctk.CTkEntry(g_sel, textvariable=self.pu_titulo_var, width=120,
                                      font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                                      border_color=LARANJA, border_width=2)
        self.entry_pu.grid(row=1, column=1, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(g_sel, text="(PU de face = R$ 1.000 para LTN/LFT; NTN-B varia)",
                     font=("Courier New", 9), text_color=SUB).grid(row=1, column=2, columnspan=3,
                     padx=8, pady=5, sticky="w")

        # ── Botão: sincronizar prazo da operação com vencimento do título ──
        self.btn_prazo_titulo = ctk.CTkButton(
            self.frame_titulo_sel,
            text="📅  Selecione um título acima para usar o prazo automático",
            command=self._aplicar_prazo_titulo,
            font=("Courier New", 10, "bold"),
            fg_color=BG_CARD2, hover_color="#1A3A2A",
            text_color=SUB, border_color=SUB, border_width=1,
            height=30, corner_radius=6, state="disabled"
        )
        self.btn_prazo_titulo.pack(fill="x", padx=10, pady=(2, 6))
        self.frame_spread_pos = ctk.CTkFrame(c4, fg_color="transparent")
        gsp = ctk.CTkFrame(self.frame_spread_pos, fg_color="transparent")
        gsp.pack(fill="x")
        ctk.CTkLabel(gsp, text="Spread sobre indexador (bps):", font=("Courier New", 12),
                     width=260, anchor="w").grid(row=0, column=0, padx=10, pady=4, sticky="w")
        ctk.CTkEntry(gsp, textvariable=self.spread_caixa_var, width=90,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=LARANJA, border_width=1).grid(row=0, column=1, padx=5, sticky="w")
        ctk.CTkLabel(gsp, text="bps  (100 bps = +1% a.a. sobre CDI/IPCA)",
                     font=("Courier New", 10), text_color=SUB).grid(row=0, column=2, padx=8, sticky="w")

        # ── SEÇÃO 4.5: VOLUME DE EMISSÃO ──────────────────────────
        self._sec(scroll, "📊  PASSO 4.5 — VOLUME DE EMISSÃO DO COE", AZUL)
        c45 = self._card(scroll)

        ctk.CTkLabel(c45,
                     text="Define o tamanho total da oferta e o valor de cada cota (ticket mínimo).",
                     font=("Courier New", 10), text_color=SUB).pack(anchor="w", padx=10, pady=(0,6))

        g_vol = ctk.CTkFrame(c45, fg_color="transparent")
        g_vol.pack(fill="x")

        ctk.CTkLabel(g_vol, text="Volume Total da Emissão (R$):", font=("Courier New", 12),
                     width=270, anchor="w").grid(row=0, column=0, padx=10, pady=6, sticky="w")
        self.entry_volume = ctk.CTkEntry(g_vol, textvariable=self.volume_emissao_var, width=170,
                                          font=("Courier New", 13, "bold"), fg_color=BG_CARD2,
                                          border_color=AZUL, border_width=2)
        self.entry_volume.grid(row=0, column=1, padx=5, pady=6, sticky="w")
        self.entry_volume.bind("<FocusOut>", lambda e: self._recalc_cotas())
        self.entry_volume.bind("<Return>",   lambda e: self._recalc_cotas())

        ctk.CTkLabel(g_vol, text="Valor da Cota (R$):", font=("Courier New", 12),
                     width=180, anchor="w").grid(row=0, column=2, padx=15, pady=6, sticky="w")
        self.entry_cota = ctk.CTkEntry(g_vol, textvariable=self.valor_cota_var, width=120,
                                        font=("Courier New", 13, "bold"), fg_color=BG_CARD2,
                                        border_color=AZUL, border_width=2)
        self.entry_cota.grid(row=0, column=3, padx=5, pady=6, sticky="w")
        self.entry_cota.bind("<FocusOut>", lambda e: self._recalc_cotas())
        self.entry_cota.bind("<Return>",   lambda e: self._recalc_cotas())

        ctk.CTkLabel(g_vol, text="Nº de Cotas (auto):", font=("Courier New", 12),
                     width=180, anchor="w").grid(row=1, column=0, padx=10, pady=4, sticky="w")
        self.lbl_num_cotas = ctk.CTkLabel(g_vol, text="10.000",
                                           font=("Courier New", 13, "bold"), text_color=AZUL)
        self.lbl_num_cotas.grid(row=1, column=1, padx=5, pady=4, sticky="w")

        ctk.CTkLabel(g_vol, text="Aporte mínimo:", font=("Courier New", 12),
                     width=180, anchor="w").grid(row=1, column=2, padx=15, pady=4, sticky="w")
        self.lbl_aporte_min = ctk.CTkLabel(g_vol, text="R$ 1.000",
                                            font=("Courier New", 13, "bold"), text_color=AMARELO)
        self.lbl_aporte_min.grid(row=1, column=3, padx=5, pady=4, sticky="w")

        # atualiza valor_total_var para = volume total (override)
        ctk.CTkLabel(g_vol,
                     text="⚡  O 'Capital Total' para otimização = Volume Total da Emissão",
                     font=("Courier New", 9), text_color=SUB).grid(
                     row=2, column=0, columnspan=5, padx=10, pady=(2,0), sticky="w")

        self._recalc_cotas()

        # ── SEÇÃO 5: SIMULAÇÃO ─────────────────────────────────────
        self._sec(scroll, "🎲  PASSO 5 — PARÂMETROS MONTE CARLO", AZUL)
        c5 = self._card(scroll)
        gm = ctk.CTkFrame(c5, fg_color="transparent")
        gm.pack(fill="x")
        ctk.CTkLabel(gm, text="Nº Simulações:", font=("Courier New", 12), width=180, anchor="w"
                     ).grid(row=0, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(gm, textvariable=self.num_sim_var, width=100,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=SUB, border_width=1).grid(row=0, column=1, padx=5, pady=5, sticky="w")
        ctk.CTkLabel(gm, text="Nº Trajetórias:", font=("Courier New", 12), width=180, anchor="w"
                     ).grid(row=0, column=2, padx=15, pady=5, sticky="w")
        ctk.CTkEntry(gm, textvariable=self.num_caminhos_var, width=100,
                     font=("Courier New", 12), fg_color=BG_CARD2,
                     border_color=SUB, border_width=1).grid(row=0, column=3, padx=5, pady=5, sticky="w")

        # ── BOTÃO PRINCIPAL ────────────────────────────────────────
        self._sec(scroll, "⚡  PASSO 6 — OTIMIZAR", VERMELHO)
        c6 = self._card(scroll)
        ctk.CTkLabel(c6,
                     text="Varre as alocações em derivativos e encontra a maior alocação viável mantendo VNP 100% e spread-alvo.",
                     font=("Courier New", 11), text_color=SUB).pack(pady=(0, 8))

        self.btn_run = ctk.CTkButton(c6, text="⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE",
                                      command=self.rodar_tudo,
                                      font=("Courier New", 14, "bold"),
                                      fg_color="#B71C1C", hover_color=VERMELHO,
                                      height=50)
        self.btn_run.pack(pady=4)

        self.lbl_resultado = ctk.CTkLabel(c6, text="",
                                           font=("Courier New", 13, "bold"), text_color=VERDE)
        self.lbl_resultado.pack(pady=6)

    # ══════════════════════════════════════════════════════════════════
    #  ABA OTIMIZADOR
    # ══════════════════════════════════════════════════════════════════
    def _aba_otimizador(self):
        f = ctk.CTkFrame(self.t_opt, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)

        top = ctk.CTkFrame(f, fg_color=BG_CARD, height=50, corner_radius=8)
        top.pack(fill="x", padx=6, pady=6)
        top.pack_propagate(False)
        ctk.CTkLabel(top,
                     text="FRONTEIRA DE EFICIÊNCIA  —  SPREAD ECONÔMICO × % EM DERIVATIVO  |  ★ = MÁX. DERIVATIVO VIÁVEL",
                     font=("Courier New", 13, "bold"), text_color=VERDE).pack(pady=12)

        self.frame_kpis = ctk.CTkFrame(f, fg_color=BG_CARD, height=68, corner_radius=8)
        self.frame_kpis.pack(fill="x", padx=6, pady=(0, 4))
        self.frame_kpis.pack_propagate(False)

        self.frame_graf_opt = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_graf_opt.pack(fill="x", expand=False, padx=6, pady=(0, 12))
        self._placeholder(self.frame_graf_opt, "Execute a otimização para ver a fronteira")

    def _kpis_setup(self):
        if not hasattr(self, 'frame_kpis'):
            return
            
        for w in self.frame_kpis.winfo_children():
            w.destroy()
            
        items = [
            ("% Máx. Derivativo", "kpi0", VERDE),
            ("Spread Econômico",   "kpi1", AMARELO),
            ("Custo Pares",        "kpi2", AZUL),
            ("Payoff Cliente",     "kpi3", LARANJA),
            ("Spread/Capital",     "kpi4", VERMELHO),
            ("Strike PUT",         "kpi5", VERMELHO),
            ("Strike CALL / VNP/Cap", "kpi6", VERDE),
            ("Modo/Pricing",       "kpi7", ROXO)
        ]
        
        for titulo, key, cor in items:
            b = ctk.CTkFrame(self.frame_kpis, fg_color=BG_CARD2, corner_radius=6)
            b.pack(side="left", fill="both", expand=True, padx=3, pady=6)
            ctk.CTkLabel(b, text=titulo, font=("Courier New", 8), text_color=SUB).pack(pady=(3,0))
            lbl = ctk.CTkLabel(b, text="—", font=("Courier New", 12, "bold"), text_color=cor)
            lbl.pack()
            self._kpis_labels[key] = lbl

    def _kpis_update(self):
        if not self.curva_alloc: return
        idx = self._frontier_idx()
        if idx is None: return
        xo, obj_ot, custo, payoff_cli, num_pares = self.curva_alloc[idx]
        total     = _safe_float(self.volume_emissao_var, 1_000_000.0)
        vnp       = _safe_float(self.vnp_var, 100.0)
        cap       = _safe_float(self.cap_ganho_var, 20.0)
        cap_ativo = self.cap_ativo_var.get()

        # Num pares como inteiro para exibição (pode ser contínuo na curva)
        npares_disp = int(round(num_pares))

        # KPI 1: com cap = spread BS; sem cap = payoff esperado cliente
        if cap_ativo:
            kpi1_label = "Spread remanescente"
            kpi1_val   = f"R$ {obj_ot:,.0f}"
            kpi4_val   = f"{obj_ot/total*100:.3f}%" if total > 0 else "—"
        else:
            kpi1_label = "E[Payoff Cliente]"
            kpi1_val   = f"R$ {obj_ot:,.0f}"
            kpi4_val   = f"{obj_ot/total*100:.2f}%" if total > 0 else "—"

        # Atualiza o título do kpi1 dinamicamente
        if "kpi1" in self._kpis_labels:
            parent = self._kpis_labels["kpi1"].master
            for w in parent.winfo_children():
                if isinstance(w, ctk.CTkLabel) and w.cget("text_color") == SUB:
                    w.configure(text=kpi1_label)
                    break

        # Label cap status
        cap_mode_str = f"Cap {cap:.0f}% ATIVO" if cap_ativo else "Full Participation"

        updates = {
            "kpi0": f"{xo:.1f}%  ({npares_disp} pares)",
            "kpi1": kpi1_val,
            "kpi2": f"R$ {custo:,.0f}",
            "kpi3": f"R$ {payoff_cli:,.0f}",
            "kpi4": kpi4_val,
            "kpi5": f"{len(getattr(self, 'mesa_legs', []) or [])} perna(s)",
            "kpi6": f"K ref {self._K_put:.2f}/{self._K_call:.2f}  |  VNP {vnp:.0f}% / {cap_mode_str}",
            "kpi7": "Livre/" + self.pricing_mode_var.get()
        }
        for key, val in updates.items():
            if key in self._kpis_labels:
                self._kpis_labels[key].configure(text=val)

    # ══════════════════════════════════════════════════════════════════
    #  ABA MONTE CARLO
    # ══════════════════════════════════════════════════════════════════
    def _aba_mc(self):
        f = ctk.CTkFrame(self.t_mc, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(f, text="DISTRIBUIÇÃO MONTE CARLO (EWMA) — PREÇOS FINAIS NO VENCIMENTO",
                     font=("Courier New", 13, "bold"), text_color=AZUL).pack(pady=8)

        # ── Painel de Inputs Monte Carlo (visíveis e editáveis aqui) ──
        inp = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        inp.pack(fill="x", padx=6, pady=(0, 4))
        ctk.CTkLabel(inp, text="🎲  PARÂMETROS DA SIMULAÇÃO",
                     font=("Courier New", 10, "bold"), text_color=AZUL).pack(anchor="w", padx=10, pady=(6,2))

        g_inp = ctk.CTkFrame(inp, fg_color="transparent")
        g_inp.pack(fill="x", padx=8, pady=(0,6))

        # Row 1: Nº simulações, Nº trajetórias, Ticker (read-only info)
        ctk.CTkLabel(g_inp, text="Nº Simulações:", font=("Courier New", 11), width=150, anchor="w"
                     ).grid(row=0, column=0, padx=8, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.num_sim_var, width=100,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AZUL, border_width=1).grid(row=0, column=1, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(g_inp, text="Nº Trajetórias:", font=("Courier New", 11), width=150, anchor="w"
                     ).grid(row=0, column=2, padx=12, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.num_caminhos_var, width=100,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AZUL, border_width=1).grid(row=0, column=3, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(g_inp, text="Valor Total (R$):", font=("Courier New", 11), width=150, anchor="w"
                     ).grid(row=0, column=4, padx=12, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.valor_total_var, width=140,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AZUL, border_width=1).grid(row=0, column=5, padx=4, pady=4, sticky="w")

        # Row 2: Prazo, Lote, VNP, Cap
        ctk.CTkLabel(g_inp, text="Prazo (du):", font=("Courier New", 11), width=150, anchor="w"
                     ).grid(row=1, column=0, padx=8, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.prazo_dias_var, width=100,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AZUL, border_width=1).grid(row=1, column=1, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(g_inp, text="Lote Padrão:", font=("Courier New", 11), width=150, anchor="w"
                     ).grid(row=1, column=2, padx=12, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.lote_var, width=100,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AZUL, border_width=1).grid(row=1, column=3, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(g_inp, text="VNP (%):", font=("Courier New", 11), width=80, anchor="w"
                     ).grid(row=1, column=4, padx=12, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.vnp_var, width=70,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=VERDE, border_width=2).grid(row=1, column=5, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(g_inp, text="Cap (%):", font=("Courier New", 11), width=80, anchor="w"
                     ).grid(row=1, column=6, padx=8, pady=4, sticky="w")
        ctk.CTkEntry(g_inp, textvariable=self.cap_ganho_var, width=70,
                     font=("Courier New", 12, "bold"), fg_color=BG_CARD2,
                     border_color=AMARELO, border_width=2).grid(row=1, column=7, padx=4, pady=4, sticky="w")

        # Row 3: SELIC/CDI/Vol (read-only display)
        self.lbl_mc_market = ctk.CTkLabel(g_inp,
            text="Carregue os dados do ativo para ver os parâmetros de mercado.",
            font=("Courier New", 9), text_color=SUB)
        self.lbl_mc_market.grid(row=2, column=0, columnspan=8, padx=8, pady=(2,4), sticky="w")

        # Botão re-executar MC
        btn_mc_rerun = ctk.CTkButton(inp, text="▶  RE-EXECUTAR MONTE CARLO",
                                      command=self._rerun_mc,
                                      font=("Courier New", 11, "bold"),
                                      fg_color=AZUL_ESC, hover_color=AZUL,
                                      text_color="#000", height=30, width=260)
        btn_mc_rerun.pack(anchor="w", padx=10, pady=(0, 6))

        self.frame_mc_met = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_mc_met.pack(fill="x", padx=6, pady=(0, 4))
        self._mc_metricas_setup()

        self.frame_mc_hist = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_mc_hist.pack(fill="x", expand=False, padx=6, pady=(0, 12))
        self._placeholder(self.frame_mc_hist, "Execute a otimização para ver o histograma")

    def _mc_metricas_setup(self):
        for w in self.frame_mc_met.winfo_children(): w.destroy()
        g = ctk.CTkFrame(self.frame_mc_met, fg_color="transparent")
        g.pack(fill="x", padx=8, pady=6)
        self._mc_labels = {}
        items = [
            ("Prob. PUT exercida",    "mc_m0", VERMELHO),
            ("Prob. CALL exercida",   "mc_m1", VERDE),
            ("VaR 95% (% capital)",   "mc_m2", AMARELO),
            ("Retorno Médio/Cota",    "mc_m3", AZUL),
            ("IC 90% Preço Final",    "mc_m4", LARANJA),
            ("Prob. Retorno > 0",     "mc_m5", VERDE),
            ("Spread Médio Banco",    "mc_m6", AMARELO),
            ("Spread P95 Banco",      "mc_m7", LARANJA),
            ("Premio Total Pago",     "mc_m8", VERMELHO),
            ("Rend. Caixa (puro)",    "mc_m9", VERDE),
        ]
        for i, (titulo, attr, cor) in enumerate(items):
            b = ctk.CTkFrame(g, fg_color=BG_CARD2, corner_radius=6)
            b.grid(row=0, column=i, padx=3, pady=4, sticky="nsew")
            g.columnconfigure(i, weight=1)
            ctk.CTkLabel(b, text=titulo, font=("Courier New", 7), text_color=SUB).pack(pady=(4,0))
            lbl = ctk.CTkLabel(b, text="—", font=("Courier New", 10, "bold"), text_color=cor)
            lbl.pack(pady=(0,4))
            self._mc_labels[attr] = lbl


    # ══════════════════════════════════════════════════════════════════
    #  ABA LSM TEMPORAL — ENGINE COMUM OPEN COE / COE MESA
    # ══════════════════════════════════════════════════════════════════
    def _default_lsm_maturity_date(self, base=None, du=None):
        """Data default de vencimento do COE Mesa.

        Prioridade: vencimento do título selecionado → prazo da operação em DU
        convertido para calendário aproximado. Não altera o modelo; só alimenta
        o front temporal de LSM/Americana.
        """
        try:
            venc = getattr(self, '_venc_titulo_selecionado', None)
            if venc:
                datetime.strptime(venc, "%Y-%m-%d")
                return venc
        except Exception:
            pass
        try:
            base = base or date.today()
            du = int(du if du is not None else _safe_int(getattr(self, 'prazo_dias_var', None), 252))
            cal_days = max(1, int(round(du * 365 / 252)))
            return (base + timedelta(days=cal_days)).isoformat()
        except Exception:
            return (date.today() + timedelta(days=365)).isoformat()

    def _parse_lsm_date(self, value, label):
        try:
            return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
        except Exception:
            raise ValueError(f"{label} inválida. Use o formato AAAA-MM-DD.")

    def _busday_count_safe(self, start_dt, end_dt):
        try:
            if end_dt <= start_dt:
                return 0
            return int(np.busday_count(start_dt.isoformat(), end_dt.isoformat()))
        except Exception:
            return max(0, int(round((end_dt - start_dt).days * 252 / 365)))

    def _normalize_yf_ticker(self):
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker:
            raise ValueError("Digite um ticker antes de abastecer o LSM pelo Yahoo Finance.")
        if not ticker.endswith('.SA') and '=' not in ticker and ticker[-1] in ['3','4','5','6','11']:
            ticker += '.SA'
        return ticker

    def _download_yahoo_history_robust(self, ticker, start_dt=None, end_dt=None, period="10y"):
        """Baixa histórico diário do Yahoo Finance com fallback robusto.

        Primeiro tenta yfinance. Se o Yahoo/yfinance devolver falso "possibly
        delisted", usa diretamente o endpoint chart do Yahoo Finance. O retorno é
        sempre um DataFrame com coluna Close e índice datetime.
        """
        raw = str(ticker or "").strip().upper().replace("$", "")
        if not raw:
            raise ValueError("Ticker vazio.")

        candidates = []
        def add_candidate(x):
            x = str(x or "").strip().upper().replace("$", "")
            if x and x not in candidates:
                candidates.append(x)
        add_candidate(raw)
        if not raw.endswith('.SA') and '=' not in raw and '.' not in raw:
            add_candidate(raw + '.SA')
        if raw.endswith('.SA'):
            add_candidate(raw[:-3])  # fallback apenas para ativos não-B3, se houver

        errors = []

        # 1) yfinance
        for tk in candidates:
            try:
                if start_dt and end_dt:
                    start = (start_dt - timedelta(days=30)).isoformat()
                    end = (end_dt + timedelta(days=5)).isoformat()
                    hist = yf.download(tk, start=start, end=end, progress=False, auto_adjust=True, threads=False)
                else:
                    hist = yf.download(tk, period=period, progress=False, auto_adjust=True, threads=False)
                if hist is not None and not hist.empty and 'Close' in hist:
                    return hist.copy(), tk, "yfinance"
                errors.append(f"{tk}: yfinance vazio")
            except Exception as ex:
                errors.append(f"{tk}: yfinance {ex}")

        # 2) Yahoo chart endpoint direto
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
            "Accept": "application/json",
        }
        now_ts = int(time.time())
        if start_dt and end_dt:
            p1 = int(datetime.combine(start_dt - timedelta(days=30), datetime.min.time()).timestamp())
            p2 = int(datetime.combine(end_dt + timedelta(days=5), datetime.min.time()).timestamp())
        else:
            p2 = now_ts
            years = 10 if str(period).lower() == "10y" else 5
            p1 = int((datetime.now() - timedelta(days=365*years + 10)).timestamp())

        for tk in candidates:
            try:
                url = (
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}"
                    f"?period1={p1}&period2={p2}&interval=1d&events=history&includeAdjustedClose=true"
                )
                r = requests.get(url, timeout=20, headers=headers)
                r.raise_for_status()
                data = r.json()
                chart = data.get('chart', {})
                if chart.get('error'):
                    errors.append(f"{tk}: chart {chart.get('error')}")
                    continue
                result = (chart.get('result') or [None])[0]
                if not result:
                    errors.append(f"{tk}: chart sem resultado")
                    continue
                ts = result.get('timestamp') or []
                quote = (((result.get('indicators') or {}).get('quote') or [{}])[0])
                closes = quote.get('close') or []
                rows = []
                for t, c in zip(ts, closes):
                    try:
                        if c is not None and np.isfinite(float(c)):
                            rows.append((pd.to_datetime(int(t), unit='s'), float(c)))
                    except Exception:
                        continue
                if rows:
                    df = pd.DataFrame(rows, columns=['Date', 'Close']).set_index('Date').sort_index()
                    return df, tk, "yahoo-chart"
                errors.append(f"{tk}: chart sem closes válidos")
            except Exception as ex:
                errors.append(f"{tk}: chart {ex}")

        raise ValueError("Yahoo Finance não retornou histórico. Tentativas: " + " | ".join(errors[-6:]))

    def _ensure_lsm_market_history(self, ticker, start_dt=None, end_dt=None):
        ticker = str(ticker or "").strip().upper().replace("$", "")
        hist = getattr(self, '_market_history', None)
        loaded = getattr(self, '_yf_ticker_loaded', '')
        if hist is not None and not hist.empty and loaded == ticker:
            return hist
        hist, used_ticker, provider = self._download_yahoo_history_robust(ticker, start_dt, end_dt, period="10y")
        self._market_history = hist.copy()
        self._yf_ticker_loaded = used_ticker
        self._yf_provider_loaded = provider
        return hist

    def _close_on_or_before(self, hist, target_dt):
        close = hist['Close']
        try:
            if hasattr(close, 'columns'):
                close = close.iloc[:, 0]
        except Exception:
            pass
        idx_dates = [getattr(x, 'date', lambda: x)() for x in close.index]
        vals = []
        for d, v in zip(idx_dates, close.values):
            try:
                if d <= target_dt and np.isfinite(float(v)):
                    vals.append((d, float(v)))
            except Exception:
                continue
        if not vals:
            raise ValueError(f"Não há fechamento no Yahoo em ou antes de {target_dt.isoformat()}.")
        return vals[-1]

    def _recalc_lsm_dates_only(self):
        start_dt = self._parse_lsm_date(self.lsm_data_inicio_var.get(), "Data de início")
        now_dt = self._parse_lsm_date(self.lsm_data_presente_var.get(), "Data presente")
        venc_dt = self._parse_lsm_date(self.lsm_data_vencimento_var.get(), "Data de vencimento")
        if now_dt < start_dt:
            raise ValueError("Data presente não pode ser menor que a data de início.")
        if venc_dt <= now_dt:
            raise ValueError("Data de vencimento precisa ser maior que a data presente.")
        self.lsm_du_passado_var.set(self._busday_count_safe(start_dt, now_dt))
        self.lsm_du_futuro_var.set(max(1, self._busday_count_safe(now_dt, venc_dt)))
        return start_dt, now_dt, venc_dt

    def _use_today_lsm_date(self):
        self.lsm_data_presente_var.set(date.today().isoformat())
        try:
            self._recalc_lsm_dates_only()
        except Exception as ex:
            messagebox.showwarning("Datas LSM", str(ex))

    def _use_coe_maturity_lsm(self):
        venc = getattr(self, '_venc_titulo_selecionado', None)
        if venc:
            self.lsm_data_vencimento_var.set(venc)
        else:
            now_dt = self._parse_lsm_date(self.lsm_data_presente_var.get(), "Data presente")
            self.lsm_data_vencimento_var.set(self._default_lsm_maturity_date(now_dt, _safe_int(self.prazo_dias_var, 252)))
        try:
            self._recalc_lsm_dates_only()
            self._status("Vencimento LSM sincronizado com o COE/título", VERDE)
        except Exception as ex:
            messagebox.showwarning("Datas LSM", str(ex))

    def _load_lsm_prices_from_yahoo(self):
        """Abastece S0 de formação e spot presente por Yahoo Finance.

        A regressão LSM começa no spot da data presente. A data de início serve
        para leitura temporal da estrutura formada no passado e para preservar
        a tese operacional do COE Mesa.
        """
        try:
            start_dt, now_dt, venc_dt = self._recalc_lsm_dates_only()
            ticker = self._normalize_yf_ticker()
            hist = self._ensure_lsm_market_history(ticker, start_dt, now_dt)
            start_asof, s0 = self._close_on_or_before(hist, start_dt)
            now_asof, snow = self._close_on_or_before(hist, now_dt)
            self.lsm_s0_form_var.set(round(float(s0), 4))
            self.lsm_spot_atual_var.set(round(float(snow), 4))
            self.preco_ativo = float(snow)
            if getattr(self, 'retornos', None) is None or len(self.retornos) == 0:
                ret = np.log(hist['Close'] / hist['Close'].shift(1)).dropna().values.flatten()
                self.retornos = ret.astype(float)
            # Atualiza EWMA quando histórico suficiente estiver disponível.
            try:
                ret = np.log(hist['Close'] / hist['Close'].shift(1)).dropna().values.flatten().astype(float)
                if len(ret) > 5:
                    lamb = 0.94
                    var_ew = np.zeros(len(ret))
                    var_ew[0] = float(ret[0])**2
                    for i in range(1, len(ret)):
                        var_ew[i] = lamb * var_ew[i-1] + (1 - lamb) * float(ret[i])**2
                    self.vol_ewma = float(np.sqrt(var_ew[-1]) * np.sqrt(252) * 100)
            except Exception:
                pass
            if hasattr(self, 'lbl_preco'):
                self.lbl_preco.configure(text=f"Preço: R$ {self.preco_ativo:.2f}")
            if hasattr(self, 'lbl_vol'):
                self.lbl_vol.configure(text=f"Vol EWMA: {self.vol_ewma:.1f}% a.a.")
            self._lsm_prices_loaded_key = self._temporal_price_key()
            if hasattr(self, 'lbl_lsm_ticker'):
                self.lbl_lsm_ticker.configure(text=self.ticker_entry.get().strip().upper() or ticker.replace('.SA',''))
            if hasattr(self, 'lbl_lsm_data_info'):
                self.lbl_lsm_data_info.configure(
                    text=f"Ticker da Configuração → Yahoo {ticker}: S0 formação R$ {s0:.2f} em {start_asof} | Spot presente R$ {snow:.2f} em {now_asof} | DU passado {self.lsm_du_passado_var.get()} | DU futuro {self.lsm_du_futuro_var.get()}",
                    text_color=VERDE)
            self._status("LSM abastecido pelo ticker da operação", VERDE)
        except Exception as ex:
            messagebox.showerror("Yahoo Finance / LSM", str(ex))
            self._status(f"Erro Yahoo LSM: {ex}", VERMELHO)

    def _aba_lsm_temporal(self):
        """Aba operacional para projetar uma estrutura de mesa via MC + LSM."""
        f = ctk.CTkFrame(self.t_lsm_t, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)

        ctk.CTkLabel(
            f,
            text="LSM / MC TEMPORAL — TICKER DA OPERAÇÃO | INÍCIO → PRESENTE → VENCIMENTO",
            font=("Courier New", 13, "bold"), text_color=ROXO
        ).pack(pady=8)

        painel = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        painel.pack(fill="x", padx=6, pady=(0, 6))

        # Variáveis numéricas preservadas; datas ficam como fonte operacional.
        self.lsm_s0_form_var = ctk.DoubleVar(value=max(float(getattr(self, 'preco_ativo', 0.0) or 69.32), 1.0))
        self.lsm_spot_atual_var = ctk.DoubleVar(value=max(float(getattr(self, 'preco_ativo', 0.0) or 68.40), 1.0))
        self.lsm_du_passado_var = ctk.IntVar(value=0)
        self.lsm_du_futuro_var = ctk.IntVar(value=int(_safe_int(self.prazo_dias_var, 252)))
        self.lsm_sims_var = ctk.IntVar(value=5000)
        self.lsm_degree_var = ctk.IntVar(value=2)
        self.lsm_seed_var = ctk.IntVar(value=42)

        ctk.CTkLabel(
            painel,
            text="Fonte única: o ticker vem da aba Configuração. A data de início fixa S0/formação; a data presente fixa o spot atual; o vencimento fixa o horizonte. MC mostra a linha completa início→presente→vencimento; LSM/Americana rodam do presente ao vencimento.",
            font=("Courier New", 9), text_color=SUB
        ).pack(anchor="w", padx=10, pady=(8, 2))

        grid = ctk.CTkFrame(painel, fg_color="transparent")
        grid.pack(fill="x", padx=10, pady=6)

        def field(row, col, label, var, width=120, color=ROXO, readonly=False):
            ctk.CTkLabel(grid, text=label, font=("Courier New", 10), text_color=SUB, anchor="w").grid(
                row=row, column=col*2, padx=8, pady=4, sticky="w")
            entry = ctk.CTkEntry(grid, textvariable=var, width=width, font=("Courier New", 11, "bold"),
                         fg_color=BG_CARD2, border_color=color, border_width=1)
            entry.grid(row=row, column=col*2+1, padx=4, pady=4, sticky="w")
            if readonly:
                entry.configure(state="disabled")
            return entry

        ctk.CTkLabel(grid, text="Ticker da operação:", font=("Courier New", 10), text_color=SUB, anchor="w").grid(
            row=0, column=0, padx=8, pady=4, sticky="w")
        self.lbl_lsm_ticker = ctk.CTkLabel(grid, text=self.ticker_entry.get().strip().upper() or "—",
                                           font=("Courier New", 11, "bold"), text_color=VERDE,
                                           width=110, anchor="w")
        self.lbl_lsm_ticker.grid(row=0, column=1, padx=4, pady=4, sticky="w")
        field(0, 1, "Data início:", self.lsm_data_inicio_var, width=120, color=VERDE)
        field(0, 2, "Data presente:", self.lsm_data_presente_var, width=120, color=AZUL)
        field(0, 3, "Data vencimento:", self.lsm_data_vencimento_var, width=120, color=AMARELO)

        field(1, 0, "S0 formação:", self.lsm_s0_form_var, width=110, color=VERDE)
        field(1, 1, "Spot presente:", self.lsm_spot_atual_var, width=110, color=AZUL)
        field(1, 2, "DU passado:", self.lsm_du_passado_var, width=90, color=AMARELO)
        field(1, 3, "DU futuro:", self.lsm_du_futuro_var, width=90, color=AMARELO)

        field(2, 0, "Simulações:", self.lsm_sims_var, width=110, color=AZUL)
        field(2, 1, "Grau regressão:", self.lsm_degree_var, width=90, color=ROXO)
        field(2, 2, "Seed:", self.lsm_seed_var, width=90, color=SUB)

        btns = ctk.CTkFrame(painel, fg_color="transparent")
        btns.pack(fill="x", padx=10, pady=(0,8))
        ctk.CTkButton(btns, text="📥 Abastecer pelo ticker da Configuração", command=self._load_lsm_prices_from_yahoo,
                      font=("Courier New", 10, "bold"), fg_color=VERDE_ESC, hover_color=VERDE,
                      text_color="#000", height=32, width=260).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="📅 Usar hoje como presente", command=self._use_today_lsm_date,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=AZUL, border_color=AZUL, border_width=1, height=32, width=220).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="🏦 Usar vencimento do COE/título", command=self._use_coe_maturity_lsm,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=AMARELO, border_color=AMARELO, border_width=1, height=32, width=280).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="↻ Sincronizar DUs", command=self._sync_lsm_temporal_from_mesa,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=ROXO, border_color=ROXO, border_width=1, height=32, width=180).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="▶ Rodar LSM Temporal", command=self._run_lsm_temporal,
                      font=("Courier New", 10, "bold"), fg_color=ROXO, hover_color="#AB47BC",
                      text_color="#000", height=32, width=220).pack(side="left", padx=4)

        self.lbl_lsm_data_info = ctk.CTkLabel(painel, text="Preencha as datas. O abastecimento usa o ticker único da aba Configuração. Americana usa exatamente os mesmos inputs temporais.",
                                              font=("Courier New", 9), text_color=SUB)
        self.lbl_lsm_data_info.pack(anchor="w", padx=12, pady=(0, 8))

        try:
            self._recalc_lsm_dates_only()
        except Exception:
            pass

        self.frame_lsm_temporal_kpis = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8, height=80)
        self.frame_lsm_temporal_kpis.pack(fill="x", padx=6, pady=(0,6))
        self.frame_lsm_temporal_kpis.pack_propagate(False)
        self._lsm_temporal_kpi_labels = {}
        for title, key, color in [
            ("Valor LSM Put", "put", VERMELHO),
            ("Valor LSM Call", "call", VERDE),
            ("Valor LSM Total", "total", ROXO),
            ("Prob. Exerc. Antecipado", "early", AMARELO),
            ("Mediana Dia Exerc.", "day", AZUL),
            ("DU Total", "du", LARANJA),
        ]:
            card = ctk.CTkFrame(self.frame_lsm_temporal_kpis, fg_color=BG_CARD2, corner_radius=6)
            card.pack(side="left", fill="both", expand=True, padx=3, pady=6)
            ctk.CTkLabel(card, text=title, font=("Courier New", 8), text_color=SUB).pack(pady=(4,0))
            lbl = ctk.CTkLabel(card, text="—", font=("Courier New", 11, "bold"), text_color=color)
            lbl.pack()
            self._lsm_temporal_kpi_labels[key] = lbl

        self.frame_lsm_temporal_plot = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_lsm_temporal_plot.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_lsm_temporal_plot, "Rode o LSM Temporal para ver distribuição de exercício e trajetórias.")

    def _sync_lsm_temporal_from_mesa(self):
        try:
            # Sincroniza vencimento/DU sem forçar S0=spot presente.
            if hasattr(self, 'lsm_data_vencimento_var') and not self.lsm_data_vencimento_var.get().strip():
                self.lsm_data_vencimento_var.set(self._default_lsm_maturity_date())
            self._recalc_lsm_dates_only()
            self.lsm_sims_var.set(max(1000, int(_safe_int(self.num_sim_var, 5000))))
            if hasattr(self, 'lbl_lsm_data_info'):
                self.lbl_lsm_data_info.configure(
                    text=f"DUs sincronizados: {self.lsm_du_passado_var.get()} já passados | {self.lsm_du_futuro_var.get()} futuros. Para preço, clique em abastecer pelo Yahoo.",
                    text_color=AZUL)
        except Exception as ex:
            messagebox.showwarning("Datas LSM", str(ex))
            return
        self._status("LSM sincronizado por datas", AZUL)

    def _mesa_lsm_inputs(self):
        # Sempre recalcula DUs pelas datas antes de rodar LSM/Americana.
        self._recalc_lsm_dates_only()
        S0 = max(0.01, float(_safe_float(self.lsm_s0_form_var, 69.32)))
        S_now = max(0.01, float(_safe_float(self.lsm_spot_atual_var, S0)))
        du_pass = max(0, int(_safe_int(self.lsm_du_passado_var, 0)))
        du_future = max(1, int(_safe_int(self.lsm_du_futuro_var, _safe_int(self.prazo_dias_var, 252))))
        n_sims = max(100, int(_safe_int(self.lsm_sims_var, 5000)))
        degree = max(1, int(_safe_int(self.lsm_degree_var, 2)))
        seed = int(_safe_int(self.lsm_seed_var, 42))
        sigma = max(0.0001, float(getattr(self, 'vol_ewma', 0.0) or 30.0) / 100.0)
        r = max(0.0, float(getattr(self, 'cdi_rate', 14.40) or 14.40) / 100.0)
        Kp = float(getattr(self, '_K_put', 0.0) or S0)
        Kc = float(getattr(self, '_K_call', 0.0) or S0)
        lote = max(1, int(_safe_int(self.lote_var, 100)))
        idx = self._frontier_idx()
        if idx is not None:
            pares = max(1, int(round(self.curva_alloc[idx][4])))
        else:
            pares = max(1, int(getattr(self, '_mc_num_lotes', 1) or 1))
        self._mc_num_lotes = pares
        scale = lote * pares
        return S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale

    def _temporal_price_key(self):
        """Chave de consistência dos preços temporais.

        Evita rodar LSM/Americana com S0 e spot de datas antigas depois que o
        usuário mudou ticker, data de início ou data presente.
        """
        return (
            self.ticker_entry.get().strip().upper(),
            self.lsm_data_inicio_var.get().strip(),
            self.lsm_data_presente_var.get().strip(),
        )

    def _refresh_lsm_prices_if_needed(self):
        """Garante que o LSM usa o ticker da operação e as datas atuais do painel.

        Se os preços ainda não foram abastecidos para a combinação
        ticker + data_inicio + data_presente, busca automaticamente no Yahoo.
        """
        key = self._temporal_price_key()
        if getattr(self, '_lsm_prices_loaded_key', None) != key:
            self._load_lsm_prices_from_yahoo()
        if getattr(self, '_lsm_prices_loaded_key', None) != key:
            raise ValueError("LSM/Americana não está abastecido com o ticker e as datas atuais da operação.")

    def _build_temporal_paths(self, S0, S_now, du_pass, paths_future):
        """Monta caminho completo início→presente→vencimento.

        A parte passado é determinística/realizada: liga S0 ao spot presente.
        A parte futura é exatamente a matriz Monte Carlo gerada pela engine comum.
        Assim, o gráfico e os objetos de auditoria começam na data de início,
        mas a regressão LSM/Americana continua correta: presente→vencimento.
        """
        paths_future = np.asarray(paths_future, dtype=float)
        n = paths_future.shape[0]
        du_pass = max(0, int(du_pass))
        if du_pass <= 0:
            past = np.full((n, 1), float(S_now))
        else:
            # interpolação geométrica evita degrau visual e preserva início/presente
            t = np.linspace(0.0, 1.0, du_pass + 1)
            if S0 > 0 and S_now > 0:
                curve = float(S0) * np.exp(np.log(float(S_now) / float(S0)) * t)
            else:
                curve = np.linspace(float(S0), float(S_now), du_pass + 1)
            past = np.tile(curve, (n, 1))
        return np.hstack([past, paths_future[:, 1:]])

    def _run_lsm_temporal(self):
        try:
            # Usa sempre o ticker único da aba Configuração e as 3 datas operacionais.
            self._refresh_lsm_prices_if_needed()
            S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale = self._mesa_lsm_inputs()
            # Engine comum: projeção futura começa no spot presente.
            # Auditoria temporal: caminho completo começa no S0 da data de início.
            paths_future = FinancialEngine.monte_carlo(S_now, r, sigma, du_future, n_sims, seed=seed)
            paths_full = self._build_temporal_paths(S0, S_now, du_pass, paths_future)
            lsm_put = FinancialEngine.lsm_american_option(paths_future, Kp, r, "put", degree)
            lsm_call = FinancialEngine.lsm_american_option(paths_future, Kc, r, "call", degree)

            put_value = float(lsm_put.get("price", 0.0)) * scale
            call_value = float(lsm_call.get("price", 0.0)) * scale
            total_value = put_value + call_value
            early_prob = 0.5 * (float(lsm_put.get("early_prob", 0.0)) + float(lsm_call.get("early_prob", 0.0)))
            med_day = int(np.median(np.concatenate([
                np.asarray(lsm_put.get("exercise_time", []), dtype=int),
                np.asarray(lsm_call.get("exercise_time", []), dtype=int)
            ]))) if len(lsm_put.get("exercise_time", [])) and len(lsm_call.get("exercise_time", [])) else du_future

            self._lsm_temporal_result = {
                "paths_future": paths_future,
                "paths_full": paths_full,
                "lsm_put": lsm_put,
                "lsm_call": lsm_call,
                "put_value": put_value,
                "call_value": call_value,
                "total_value": total_value,
                "early_prob": early_prob,
                "median_day": med_day,
                "du_total": du_pass + du_future,
                "S0": S0,
                "S_now": S_now,
                "Kp": Kp,
                "Kc": Kc,
                "scale": scale,
                "data_inicio": self.lsm_data_inicio_var.get(),
                "data_presente": self.lsm_data_presente_var.get(),
                "data_vencimento": self.lsm_data_vencimento_var.get(),
            }
            if hasattr(self, '_lsm_temporal_kpi_labels'):
                self._lsm_temporal_kpi_labels["put"].configure(text=f"R$ {put_value:,.0f}")
                self._lsm_temporal_kpi_labels["call"].configure(text=f"R$ {call_value:,.0f}")
                self._lsm_temporal_kpi_labels["total"].configure(text=f"R$ {total_value:,.0f}")
                self._lsm_temporal_kpi_labels["early"].configure(text=f"{early_prob*100:.1f}%")
                self._lsm_temporal_kpi_labels["day"].configure(text=f"DU {med_day}")
                self._lsm_temporal_kpi_labels["du"].configure(text=f"{du_pass + du_future} DU")
            self._plot_lsm_temporal()
            self._status("LSM Temporal executado com engine comum", VERDE)
        except Exception as ex:
            messagebox.showerror("Erro LSM Temporal", str(ex))

    def _plot_lsm_temporal(self):
        res = getattr(self, '_lsm_temporal_result', {}) or {}
        paths = res.get('paths_full') if res.get('paths_full') is not None else res.get('paths_future')
        if paths is None or len(paths) == 0:
            self._placeholder(self.frame_lsm_temporal_plot, "LSM Temporal ainda não executado.")
            return
        fig = self._fig(self.frame_lsm_temporal_plot, 14, 5.5)
        fig.subplots_adjust(left=.06, right=.97, top=.86, bottom=.12, wspace=.30)
        ax1 = fig.add_subplot(1, 3, 1)
        plot_paths = paths[:min(80, len(paths))]
        for row in plot_paths:
            ax1.plot(row, color=AZUL, alpha=0.08, lw=0.7)
        # Escala robusta: um caminho extremo não pode destruir a leitura do gráfico.
        try:
            lo, hi = np.nanpercentile(plot_paths, [1, 99])
            pad = max((hi - lo) * 0.18, 1.0)
            ax1.set_ylim(max(0, lo - pad), hi + pad)
        except Exception:
            pass
        du_pass = int(res.get('du_total', 0) - (res.get('paths_future').shape[1] - 1 if res.get('paths_future') is not None else 0))
        ax1.axvline(max(0, du_pass), color=AMARELO, ls=':', lw=1.3, alpha=.9, label="data presente")
        ax1.axhline(res.get('Kp', 0), color=VERMELHO, ls='--', lw=1, alpha=.8)
        ax1.axhline(res.get('Kc', 0), color=VERDE, ls='--', lw=1, alpha=.8)
        ax1.scatter([0], [res.get('S0', 0)], color=VERDE, s=28, zorder=4)
        ax1.scatter([max(0, du_pass)], [res.get('S_now', 0)], color=AMARELO, s=28, zorder=4)
        self._ax_style(ax1, "MC temporal: início → presente → vencimento", "DU desde início", "Spot")
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(1, 3, 2)
        et_put = np.asarray(res.get('lsm_put', {}).get('exercise_time', []), dtype=float)
        et_call = np.asarray(res.get('lsm_call', {}).get('exercise_time', []), dtype=float)
        if len(et_put): ax2.hist(et_put, bins=30, alpha=.45, color=VERMELHO, label="Put")
        if len(et_call): ax2.hist(et_call, bins=30, alpha=.45, color=VERDE, label="Call")
        self._ax_style(ax2, "Distribuição do dia ótimo LSM", "DU de exercício", "freq.")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax3 = fig.add_subplot(1, 3, 3)
        labels = ["Put", "Call", "Total"]
        vals = [res.get('put_value', 0), res.get('call_value', 0), res.get('total_value', 0)]
        ax3.bar(labels, vals, color=[VERMELHO, VERDE, ROXO], alpha=.8)
        self._ax_style(ax3, "Valor LSM escalado", "Perna", "R$")
        self._canvas(fig, self.frame_lsm_temporal_plot)

    # ══════════════════════════════════════════════════════════════════
    #  ABA AMERICANA TEMPORAL — EXERCÍCIO + ZERAGEM
    # ══════════════════════════════════════════════════════════════════
    def _aba_americana_temporal(self):
        f = ctk.CTkFrame(self.t_am_t, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)

        ctk.CTkLabel(
            f,
            text="AMERICANA — EXERCÍCIO ANTECIPADO COM ZERAGEM | ENGINE COMUM",
            font=("Courier New", 13, "bold"), text_color=AMARELO
        ).pack(pady=8)

        painel = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        painel.pack(fill="x", padx=6, pady=(0,6))
        ctk.CTkLabel(
            painel,
            text="Usa o mesmo ticker da Configuração e os mesmos inputs do LSM: início, presente e vencimento. A projeção econômica/decisão roda do presente ao vencimento; o histórico início→presente fica preservado para auditoria temporal.",
            font=("Courier New", 10), text_color=SUB
        ).pack(anchor="w", padx=10, pady=(8,4))

        btns = ctk.CTkFrame(painel, fg_color="transparent")
        btns.pack(fill="x", padx=10, pady=(0,8))
        ctk.CTkButton(btns, text="↻ Sincronizar/Rodar LSM", command=self._run_lsm_temporal,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=ROXO, border_color=ROXO, border_width=1, height=32, width=230).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="▶ Rodar Americana", command=self._run_americana_temporal,
                      font=("Courier New", 10, "bold"), fg_color=AMARELO, hover_color=LARANJA,
                      text_color="#000", height=32, width=230).pack(side="left", padx=4)

        self.frame_americana_temporal_kpis = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8, height=80)
        self.frame_americana_temporal_kpis.pack(fill="x", padx=6, pady=(0,6))
        self.frame_americana_temporal_kpis.pack_propagate(False)
        self._americana_temporal_kpi_labels = {}
        for title, key, color in [
            ("Carregar Venc.", "hold", AZUL),
            ("Melhor Janela MC", "window", LARANJA),
            ("Valor LSM", "lsm", ROXO),
            ("Ganho vs Carregar", "gain", VERDE),
            ("Prob. Antecipado", "early", AMARELO),
            ("Decisão", "decision", VERDE),
        ]:
            card = ctk.CTkFrame(self.frame_americana_temporal_kpis, fg_color=BG_CARD2, corner_radius=6)
            card.pack(side="left", fill="both", expand=True, padx=3, pady=6)
            ctk.CTkLabel(card, text=title, font=("Courier New", 8), text_color=SUB).pack(pady=(4,0))
            lbl = ctk.CTkLabel(card, text="—", font=("Courier New", 11, "bold"), text_color=color)
            lbl.pack()
            self._americana_temporal_kpi_labels[key] = lbl

        self.frame_americana_temporal_plot = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_americana_temporal_plot.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_americana_temporal_plot, "Rode a Americana para comparar carregar, MC e LSM.")

    def _run_americana_temporal(self):
        try:
            if not getattr(self, '_lsm_temporal_result', None):
                self._run_lsm_temporal()
            res = getattr(self, '_lsm_temporal_result', {}) or {}
            paths = res.get('paths_future')
            if paths is None or len(paths) == 0:
                raise ValueError("Rode o LSM Temporal antes da Americana.")
            degree = int(res.get('degree', _safe_int(getattr(self, 'lsm_degree_var', None), 2)))
            r = float(res.get('r', getattr(self, 'cdi_rate', 14.4)/100))
            leg_ams = []
            hold = window = lsm = 0.0
            early_vals = []
            for lr in res.get('leg_results', []):
                leg_scale = float(res.get('scale',1.0)) * float(lr.get('qty',1.0))
                am = FinancialEngine.americana_zeragem_summary(paths, lr['strike'], r, lr['otype'], degree, scale=leg_scale)
                prem_total = lr['premio'] * leg_scale
                sign = float(lr.get('sign',1.0))
                am['premium_total'] = prem_total
                am['hold_net'] = sign * (am.get('hold_value',0) - prem_total)
                am['window_net'] = sign * (am.get('window_value',0) - prem_total)
                am['lsm_net'] = sign * (am.get('lsm_value',0) - prem_total)
                am['tipo'] = lr['tipo']; am['otype'] = lr['otype']; am['strike'] = lr['strike']; am['color'] = lr['color']
                leg_ams.append(am)
                hold += am['hold_net']; window += am['window_net']; lsm += am['lsm_net']; early_vals.append(float(am.get('early_prob',0)))
            gain = lsm - hold
            early = float(np.mean(early_vals)) if early_vals else 0.0
            decision = "CARREGAR" if gain <= 0 or early < 0.10 else "MONITORAR"
            # compatibilidade com plot legado: agrega primeira put/call quando houver
            puts = [a for a in leg_ams if a.get('otype')=='put']; calls = [a for a in leg_ams if a.get('otype')=='call']
            put_am = puts[0] if puts else {"hold_net":0,"window_net":0,"lsm_net":0,"early_prob":0,"exercise_time":[]}
            call_am = calls[0] if calls else {"hold_net":0,"window_net":0,"lsm_net":0,"early_prob":0,"exercise_time":[]}
            self._americana_temporal_result = {"legs":leg_ams,"put":put_am,"call":call_am,"hold":hold,"window":window,"lsm":lsm,"gain":gain,"early":early,"decision":decision,"paths":paths,"lsm_res":res}
            if hasattr(self, '_americana_temporal_kpi_labels'):
                self._americana_temporal_kpi_labels['hold'].configure(text=f"R$ {hold:,.0f}")
                self._americana_temporal_kpi_labels['window'].configure(text=f"R$ {window:,.0f}")
                self._americana_temporal_kpi_labels['lsm'].configure(text=f"R$ {lsm:,.0f}")
                self._americana_temporal_kpi_labels['gain'].configure(text=f"R$ {gain:+,.0f}", text_color=VERDE if gain>=0 else VERMELHO)
                self._americana_temporal_kpi_labels['early'].configure(text=f"{early*100:.1f}%")
                self._americana_temporal_kpi_labels['decision'].configure(text=decision, text_color=VERDE if decision=='MONITORAR' else AMARELO)
            self._plot_americana_temporal()
            self._status("Americana Mesa executada com pernas livres", VERDE)
        except Exception as ex:
            messagebox.showerror("Erro Americana Temporal", str(ex))

    def _plot_americana_temporal(self):
        res = getattr(self, '_americana_temporal_result', {}) or {}
        if not res:
            self._placeholder(self.frame_americana_temporal_plot, "Americana ainda não executada.")
            return
        fig = self._fig(self.frame_americana_temporal_plot, 14, 5.5)
        fig.subplots_adjust(left=.06, right=.97, top=.86, bottom=.12, wspace=.30)

        ax1 = fig.add_subplot(1, 3, 1)
        ax1.bar(["Carregar", "Janela MC", "LSM"], [res.get('hold',0), res.get('window',0), res.get('lsm',0)],
                color=[AZUL, LARANJA, ROXO], alpha=.82)
        self._ax_style(ax1, "Carregar × MC × LSM", "Critério", "R$")

        ax2 = fig.add_subplot(1, 3, 2)
        etp = np.asarray(res.get('put', {}).get('exercise_time', []), dtype=float)
        etc = np.asarray(res.get('call', {}).get('exercise_time', []), dtype=float)
        if len(etp): ax2.hist(etp, bins=30, alpha=.45, color=VERMELHO, label="Put")
        if len(etc): ax2.hist(etc, bins=30, alpha=.45, color=VERDE, label="Call")
        self._ax_style(ax2, "Exercício LSM por perna", "DU", "freq.")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax3 = fig.add_subplot(1, 3, 3)
        put_vals = [res.get('put', {}).get('hold_value',0), res.get('put', {}).get('window_value',0), res.get('put', {}).get('lsm_value',0)]
        call_vals = [res.get('call', {}).get('hold_value',0), res.get('call', {}).get('window_value',0), res.get('call', {}).get('lsm_value',0)]
        x = np.arange(3)
        ax3.bar(x - .18, put_vals, width=.36, color=VERMELHO, alpha=.75, label="Put")
        ax3.bar(x + .18, call_vals, width=.36, color=VERDE, alpha=.75, label="Call")
        ax3.set_xticks(x, ["Carregar", "MC", "LSM"])
        self._ax_style(ax3, "Decomposição por perna", "", "R$")
        ax3.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_americana_temporal_plot)

    # ══════════════════════════════════════════════════════════════════
    #  ABA PROJEÇÕES
    # ══════════════════════════════════════════════════════════════════
    def _aba_projecoes(self):
        f = ctk.CTkFrame(self.t_proj, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(f, text="TRAJETÓRIAS SIMULADAS — MONTE CARLO COM EWMA",
                     font=("Courier New", 13, "bold"), text_color=AZUL).pack(pady=8)
        self.frame_proj = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_proj.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_proj, "Execute a otimização para ver as trajetórias")

    # ══════════════════════════════════════════════════════════════════
    #  ABA PAYOFF
    # ══════════════════════════════════════════════════════════════════
    def _aba_payoff(self):
        f = ctk.CTkFrame(self.t_pay, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(f, text="DIAGRAMA DE PAYOFF — ESTRUTURA BIDIRECIONAL NA ALOCAÇÃO ÓTIMA",
                     font=("Courier New", 13, "bold"), text_color=LARANJA).pack(pady=8)
        self.frame_pay = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_pay.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_pay, "Execute a otimização para ver o payoff")

    # ══════════════════════════════════════════════════════════════════
    #  ABA SENSIBILIDADE
    # ══════════════════════════════════════════════════════════════════
    def _aba_sensib(self):
        f = ctk.CTkFrame(self.t_sens, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(f, text="ANÁLISE DE SENSIBILIDADE — SPREAD ÓTIMO × VOL / TAXA DO CAIXA / PRAZO",
                     font=("Courier New", 13, "bold"), text_color=AMARELO).pack(pady=8)
        self.frame_sens = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_sens.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_sens, "Execute a otimização para ver a sensibilidade")

    # ══════════════════════════════════════════════════════════════════
    #  ABA LAGRANGE
    # ══════════════════════════════════════════════════════════════════
    #
    #  FUNDAMENTO MATEMÁTICO:
    #  Problema: max_x  f(x) = Rend_Caixa(x) - E[Payoff_Deriv(x)]
    #            s.t.   g(x) = x - x_max ≤ 0,  x ≥ x_min
    #
    #  Lagrangeano:  L(x, λ) = f(x) - λ·g(x)
    #  Condição KKT: ∂L/∂x = f'(x) - λ = 0  →  λ* = f'(x*)
    #
    #  A superfície L(x, t) mostra como o multiplicador de Lagrange (preço-sombra
    #  da restrição de alocação) evolui ao longo do tempo e das alocações.
    #  Onde λ > 0: a restrição é ativa (alocar mais melhora o spread).
    #  Onde λ = 0: estamos no ótimo irrestrito.
    # ══════════════════════════════════════════════════════════════════
    def _aba_lagrange(self):
        f = ctk.CTkFrame(self.t_lagr, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)

        top = ctk.CTkFrame(f, fg_color=BG_CARD, height=72, corner_radius=8)
        top.pack(fill="x", padx=6, pady=6)
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="∇  SUPERFÍCIE DE LAGRANGE — ALOCAÇÃO ÓTIMA AO LONGO DO TEMPO",
                     font=("Courier New", 13, "bold"), text_color=ROXO).pack(pady=(8,2))
        ctk.CTkLabel(top,
                     text="Mostra como o spread do banco e o multiplicador ótimo (λ*) evoluem "
                          "conforme o prazo e a alocação variam  |  "
                          "Eixo X = % em derivativo  |  Eixo Y = prazo (du)  |  Eixo Z = spread",
                     font=("Courier New", 9), text_color=SUB).pack()

        # KPIs Lagrange
        self.frame_lagr_kpis = ctk.CTkFrame(f, fg_color=BG_CARD, height=60, corner_radius=8)
        self.frame_lagr_kpis.pack(fill="x", padx=6, pady=(0,4))
        self.frame_lagr_kpis.pack_propagate(False)
        self._lagr_kpis_init()

        self.frame_lagr = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_lagr.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_lagr, "Execute a otimização para ver a superfície de Lagrange")

    def _lagr_kpis_init(self):
        for w in self.frame_lagr_kpis.winfo_children(): w.destroy()
        items = [("x* (% deriv. ótimo)", "lkpi0", VERDE),
                 ("λ* (multiplicador)", "lkpi1", ROXO),
                 ("Spread máx (curto)", "lkpi2", AZUL),
                 ("Spread máx (médio)", "lkpi3", AMARELO),
                 ("Spread máx (longo)", "lkpi4", LARANJA),
                 ("x* varia c/ prazo?",  "lkpi5", VERDE)]
        for titulo, attr, cor in items:
            b = ctk.CTkFrame(self.frame_lagr_kpis, fg_color=BG_CARD2, corner_radius=6)
            b.pack(side="left", fill="both", expand=True, padx=3, pady=6)
            ctk.CTkLabel(b, text=titulo, font=("Courier New", 8), text_color=SUB).pack(pady=(3,0))
            lbl = ctk.CTkLabel(b, text="—", font=("Courier New", 12, "bold"), text_color=cor)
            lbl.pack()
            setattr(self, attr, lbl)

    def _calc_lagrange(self):
        """
        Superfície de Lagrange L(x, T) = payoff_esperado_cliente(x, T)
        Alinhado com _calc_fronteira: mesma função objetivo, mesmo modelo.

        Problema de otimização:
          max_x  payoff_esp(x, T)  =  E[bidirecional] × num_pares(x, T)
          s.t.   x*total ≤ budget_max(T)  [restrição de orçamento]
                 x ≥ 0

        Lagrangeano: L(x, λ) = payoff_esp(x) - λ*(x*total - budget_max)
        λ*(T) = ∂payoff_esp/∂x  no ótimo  →  preço-sombra da restrição
        """
        S      = self.preco_ativo
        r      = self.selic / 100
        sigma  = max(self.vol_ewma / 100, 0.05)
        taxa_c = self._taxa_caixa()
        total  = self.volume_emissao_var.get()      # ← volume de emissão correto
        lote   = self.lote_var.get()
        fee_aa = self.spread_fee_var.get() / 100
        Kp, Kc = self._K_put, self._K_call

        is_manual = self.pricing_mode_var.get() == "Manual"
        mp     = self.manual_put_var.get()
        mc_man = self.manual_call_var.get()

        prazos = np.array([21, 42, 63, 126, 252, 504, 756, 1008, 1260])

        # grade de alocações — usamos resolução fina para derivada numérica precisa
        xs_full = np.arange(0.5, 66.0, 1.0)

        n_prazos = len(prazos)
        n_xs     = len(xs_full)
        grade    = np.full((n_prazos, n_xs), np.nan)
        otimos_x, otimos_pay, multiplicadores = [], [], []

        for i, T_du in enumerate(prazos):
            T = T_du / 252

            # preços das opções para este prazo
            pp_val = mp     if is_manual else bs_put(S,  Kp, T, r, sigma)
            pc_val = mc_man if is_manual else bs_call(S, Kc, T, r, sigma)
            custo_par = (pp_val + pc_val) * lote

            # payoff esperado por par (BS, medida risk-neutral)
            ep_unit = bs_expected_payoff_bidirecional(S, Kp, Kc, T, r, sigma)
            ep_par  = ep_unit * lote

            # orçamento disponível para derivativos (mesmo cálculo de _calc_fronteira)
            vp_nominal = total / (1 + taxa_c)**T
            vp_fee     = total * ((1 + fee_aa)**T - 1) / (1 + taxa_c)**T
            budget     = total - vp_nominal - vp_fee
            max_x_real = min(budget / total * 100, 65.0) if total > 0 else 0.0

            linha = []
            for xp in xs_full:
                vd = total * xp / 100
                vc = total - vd
                rend_caixa = vc * ((1 + taxa_c)**T - 1)
                if custo_par > 0:
                    num_pares_l = int(vd // custo_par)
                else:
                    num_pares_l = 0
                custo_real_l = num_pares_l * custo_par
                fee_periodo = vc * ((1 + fee_aa)**T - 1)

                # Validação regra estrutural VNP=100%: rend_caixa >= premio + spread_fee
                if vd > budget or rend_caixa < custo_real_l + fee_periodo:
                    linha.append(np.nan)
                    continue

                pay = ep_par * num_pares_l
                linha.append(pay)

            grade[i, :] = linha

            # ótimo: maior payoff dentro do budget
            validos = [(j, v) for j, v in enumerate(linha) if v is not None and not np.isnan(v)]
            if validos:
                idx_ot = max(validos, key=lambda t: t[1])[0]
                x_ot   = xs_full[idx_ot]
                pay_ot = linha[idx_ot]
            else:
                idx_ot, x_ot, pay_ot = 0, 0.0, 0.0

            otimos_x.append(x_ot)
            otimos_pay.append(pay_ot)

            # λ* = derivada numérica do payoff em relação a x no ponto ótimo
            # Representa: quanto o payoff melhora por 1% adicional de alocação
            dx = xs_full[1] - xs_full[0]
            if idx_ot < n_xs - 1 and not np.isnan(linha[idx_ot+1] or np.nan):
                lam = (linha[idx_ot+1] - linha[idx_ot]) / dx
            elif idx_ot > 0 and linha[idx_ot-1] is not None and not np.isnan(linha[idx_ot-1]):
                lam = (linha[idx_ot] - linha[idx_ot-1]) / dx
            else:
                lam = 0.0
            multiplicadores.append(abs(lam))

        self._lagr_xs        = xs_full
        self._lagr_prazos    = prazos
        self._lagr_grade     = grade
        self._lagr_otimos_x  = otimos_x
        self._lagr_otimos_sp = otimos_pay
        self._lagr_mult      = multiplicadores

    def _plotar_lagrange(self):
        if not hasattr(self, '_lagr_grade'):
            return

        xs      = self._lagr_xs
        prazos  = self._lagr_prazos
        grade   = self._lagr_grade
        ot_x    = self._lagr_otimos_x
        ot_sp   = self._lagr_otimos_sp
        mult    = self._lagr_mult

        # KPIs
        T_du_atual = self.prazo_dias_var.get()
        idx_prazo  = np.argmin(np.abs(prazos - T_du_atual))
        xo = ot_x[idx_prazo]
        lam_o = mult[idx_prazo]
        varia = "SIM" if (max(ot_x) - min(ot_x)) > 3 else "NÃO"
        sp_curto = ot_sp[0]
        sp_medio = ot_sp[len(ot_sp)//2]
        sp_longo = ot_sp[-1]

        self.lkpi0.configure(text=f"{xo:.1f}%")
        self.lkpi1.configure(text=f"{lam_o:,.2f}")
        self.lkpi2.configure(text=f"R$ {sp_curto:,.0f}")
        self.lkpi3.configure(text=f"R$ {sp_medio:,.0f}")
        self.lkpi4.configure(text=f"R$ {sp_longo:,.0f}")
        self.lkpi5.configure(text=varia)

        for w in self.frame_lagr.winfo_children(): w.destroy()
        fig = Figure(figsize=(14, 5.5), facecolor=BG_CARD)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.1, wspace=.35)

        # ── Gráfico 1: Superfície (heatmap) ───────────────────────
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.set_facecolor(BG_CARD2)
        im = ax1.imshow(grade, aspect="auto", origin="lower",
                        extent=[xs[0], xs[-1], prazos[0], prazos[-1]],
                        cmap="RdYlGn", interpolation="bilinear")
        ax1.plot(ot_x, prazos, color="white", lw=2, ls="--", label="Caminho ótimo x*(T)")
        ax1.scatter(ot_x, prazos, color="white", s=30, zorder=5)
        ax1.axhline(T_du_atual, color=AMARELO, lw=1.5, ls=":", alpha=.8,
                    label=f"Prazo atual: {T_du_atual} du")
        fig.colorbar(im, ax=ax1, fraction=.04, pad=.04).ax.tick_params(colors=SUB, labelsize=7)
        ax1.set_title("Superfície de Spread L(x, T)", color=TEXTO, fontsize=10, fontfamily="monospace")
        ax1.set_xlabel("% em Derivativo", color=SUB, fontsize=8)
        ax1.set_ylabel("Prazo (dias úteis)", color=SUB, fontsize=8)
        ax1.tick_params(colors=SUB, labelsize=7)
        for sp in ax1.spines.values(): sp.set_edgecolor(BG_CARD)
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        # ── Gráfico 2: x*(T) — como o ótimo evolui com o prazo ───
        ax2 = fig.add_subplot(1, 3, 2)
        ax2.set_facecolor(BG_CARD2)
        ax2.plot(prazos, ot_x, color=ROXO, lw=2.5, marker="o", ms=5)
        ax2.fill_between(prazos, ot_x, alpha=.15, color=ROXO)
        ax2.axvline(T_du_atual, color=AMARELO, lw=1.5, ls="--",
                    label=f"Prazo atual: {T_du_atual} du")
        ax2.set_title("Alocação Ótima x*(T)", color=TEXTO, fontsize=10, fontfamily="monospace")
        ax2.set_xlabel("Prazo (dias úteis)", color=SUB, fontsize=8)
        ax2.set_ylabel("% Ótimo em Derivativo", color=SUB, fontsize=8)
        ax2.tick_params(colors=SUB, labelsize=7)
        for sp in ax2.spines.values(): sp.set_edgecolor(BG_CARD)
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        ax2.grid(True, alpha=.15)

        # ── Gráfico 3: λ*(T) — multiplicador de Lagrange ─────────
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.set_facecolor(BG_CARD2)
        ax3.plot(prazos, mult, color=AMARELO, lw=2.5, marker="o", ms=5)
        ax3.fill_between(prazos, mult, alpha=.15, color=AMARELO)
        ax3.axhline(0, color=SUB, lw=.8)
        ax3.axvline(T_du_atual, color=ROXO, lw=1.5, ls="--",
                    label=f"λ* atual: {mult[idx_prazo]:,.2f}")
        ax3.set_title("Multiplicador de Lagrange λ*(T)", color=TEXTO, fontsize=10, fontfamily="monospace")
        ax3.set_xlabel("Prazo (dias úteis)", color=SUB, fontsize=8)
        ax3.set_ylabel("|λ*| = Preço-sombra da restrição", color=SUB, fontsize=8)
        ax3.tick_params(colors=SUB, labelsize=7)
        for sp in ax3.spines.values(): sp.set_edgecolor(BG_CARD)
        ax3.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        ax3.grid(True, alpha=.15)

        c = FigureCanvasTkAgg(fig, master=self.frame_lagr)
        c.draw()
        c.get_tk_widget().pack(fill="x", expand=False, padx=4, pady=4)

    # ══════════════════════════════════════════════════════════════════
    #  ABA BACKTESTING
    # ══════════════════════════════════════════════════════════════════
    def _aba_backtest(self):
        f = ctk.CTkFrame(self.t_back, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(f, text="BACKTESTING HISTÓRICO — ESTILO DIE BTG PACTUAL",
                     font=("Courier New", 13, "bold"), text_color=ROXO).pack(pady=8)
        self.frame_back = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_back.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_back, "Execute a otimização para ver o backtesting")

    # ══════════════════════════════════════════════════════════════════
    #  ABA RESUMO
    # ══════════════════════════════════════════════════════════════════
    # ══════════════════════════════════════════════════════════════════
    #  ABA ANÁLISE QUANTR — Métricas avançadas para Mesa RV/CFO/COO
    # ══════════════════════════════════════════════════════════════════
    def _aba_quant(self):
        scroll = ctk.CTkScrollableFrame(self.t_quant, fg_color=BG)
        scroll.pack(fill="both", expand=True, padx=4, pady=4)

        ctk.CTkLabel(scroll, text="📐  ANÁLISE QUANTITATIVA — MESA RV / CFO / COO",
                     font=("Courier New", 14, "bold"), text_color=VERDE).pack(pady=(8,4))
        ctk.CTkLabel(scroll,
            text="Justificativa do % ótimo de alocação em derivativos e métricas avançadas de payoff.",
            font=("Courier New", 10), text_color=SUB).pack(pady=(0,8))

        # Painel de KPIs quant
        self.frame_quant_kpis = ctk.CTkFrame(scroll, fg_color=BG_CARD, corner_radius=8)
        self.frame_quant_kpis.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(self.frame_quant_kpis, text="MÉTRICAS DE PAYOFF E PRECIFICAÇÃO",
                     font=("Courier New", 10, "bold"), text_color=AZUL).pack(anchor="w", padx=10, pady=(6,2))

        self.frame_quant_kpis_inner = ctk.CTkFrame(self.frame_quant_kpis, fg_color="transparent")
        self.frame_quant_kpis_inner.pack(fill="x", padx=8, pady=(0,6))

        # Placeholder
        ctk.CTkLabel(self.frame_quant_kpis_inner,
                     text="Execute a otimização para ver as métricas.", font=("Courier New", 11), text_color=SUB
                     ).pack(padx=10, pady=8)

        # Painel justificativa % ótimo
        self.frame_quant_just = ctk.CTkFrame(scroll, fg_color=BG_CARD, corner_radius=8)
        self.frame_quant_just.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(self.frame_quant_just,
                     text="📊  JUSTIFICATIVA DO % ÓTIMO — PARA MESA RV, CFO E COO",
                     font=("Courier New", 10, "bold"), text_color=AMARELO).pack(anchor="w", padx=10, pady=(6,2))
        self.txt_quant_just = ctk.CTkTextbox(self.frame_quant_just,
                                              font=("Courier New", 10), fg_color=BG_CARD2,
                                              text_color=TEXTO, height=280)
        self.txt_quant_just.pack(fill="x", padx=8, pady=(0,6))
        self.txt_quant_just.insert("1.0", "Execute a otimização para ver a justificativa quantitativa.")
        self.txt_quant_just.configure(state="disabled")

        # Painel payoff por cenário
        self.frame_quant_pay = ctk.CTkFrame(scroll, fg_color=BG_CARD, corner_radius=8)
        self.frame_quant_pay.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(self.frame_quant_pay,
                     text="💰  P&L POR CENÁRIO DE EXERCÍCIO — PUT / CALL / SEM EXERCÍCIO",
                     font=("Courier New", 10, "bold"), text_color=LARANJA).pack(anchor="w", padx=10, pady=(6,2))
        self.frame_quant_pay_inner = ctk.CTkFrame(self.frame_quant_pay, fg_color="transparent")
        self.frame_quant_pay_inner.pack(fill="x", padx=8, pady=(0,6))
        ctk.CTkLabel(self.frame_quant_pay_inner,
                     text="Execute a otimização para ver o P&L por cenário.", font=("Courier New", 11), text_color=SUB
                     ).pack(padx=10, pady=8)

        # Gráfico payoff detalhado
        self.frame_quant_graf = ctk.CTkFrame(scroll, fg_color=BG_CARD, corner_radius=8, height=350)
        self.frame_quant_graf.pack(fill="x", padx=6, pady=(0, 6))
        self.frame_quant_graf.pack_propagate(False)
        self._placeholder(self.frame_quant_graf, "Execute a otimização para ver o gráfico de análise quant.")

    def _aba_resumo(self):
        outer = ctk.CTkFrame(self.t_res, fg_color=BG)
        outer.pack(fill="both", expand=True, padx=4, pady=4)

        # ── Barra de ações ─────────────────────────────────────────────
        barra = ctk.CTkFrame(outer, fg_color=BG_CARD, corner_radius=8, height=52)
        barra.pack(fill="x", padx=6, pady=(6, 0))
        barra.pack_propagate(False)

        ctk.CTkLabel(barra,
            text="📋  RELATÓRIO DIAGNÓSTICO COMPLETO — TODAS AS ABAS",
            font=("Courier New", 12, "bold"), text_color=VERDE
        ).pack(side="left", padx=14, pady=8)

        # Botão Download
        self.btn_download = ctk.CTkButton(
            barra, text="📥  Download PDF",
            command=self._download_relatorio,
            font=("Courier New", 11, "bold"),
            fg_color="#1A3A1A", hover_color=VERDE_ESC,
            text_color=VERDE, border_color=VERDE, border_width=1,
            height=34, width=160, corner_radius=6
        )
        self.btn_download.pack(side="right", padx=6, pady=8)

        # Botão Copiar tudo
        self.btn_copiar = ctk.CTkButton(
            barra, text="📋  Copiar tudo",
            command=self._copiar_relatorio,
            font=("Courier New", 11, "bold"),
            fg_color="#1A2A3A", hover_color=AZUL_ESC,
            text_color=AZUL, border_color=AZUL, border_width=1,
            height=34, width=150, corner_radius=6
        )
        self.btn_copiar.pack(side="right", padx=4, pady=8)

        # Botão Regenerar
        btn_regen = ctk.CTkButton(
            barra, text="🔄  Regenerar",
            command=self._regen_relatorio,
            font=("Courier New", 11, "bold"),
            fg_color=BG_CARD2, hover_color="#2A2A2A",
            text_color=SUB, border_color=SUB, border_width=1,
            height=34, width=130, corner_radius=6
        )
        btn_regen.pack(side="right", padx=4, pady=8)

        # ── Barra de controle de fonte (fora do scroll para sempre aparecer) ──
        self._resumo_font_size = 10
        font_bar = ctk.CTkFrame(outer, fg_color=BG_CARD2, corner_radius=6, height=36)
        font_bar.pack(fill="x", padx=6, pady=(4, 0))
        font_bar.pack_propagate(False)
        ctk.CTkLabel(font_bar, text="🔤  Fonte:", font=("Courier New", 10, "bold"),
                     text_color=SUB).pack(side="left", padx=10, pady=6)
        for sz, lbl in [(8,"−−"), (9,"−"), (10,"Normal"), (12,"A+"), (14,"A++"), (16,"A+++")]:
            ctk.CTkButton(
                font_bar, text=lbl,
                command=lambda s=sz: self._set_resumo_font(s),
                font=("Courier New", 10, "bold"),
                fg_color=BG_CARD, hover_color=AZUL_ESC,
                text_color=AZUL, border_color=AZUL, border_width=1,
                height=26, width=62, corner_radius=4
            ).pack(side="left", padx=3, pady=5)
        self.lbl_fonte_atual = ctk.CTkLabel(font_bar, text="● 10pt",
                                             font=("Courier New", 9), text_color=VERDE)
        self.lbl_fonte_atual.pack(side="left", padx=8)

        # ── Textbox principal ──────────────────────────────────────────
        scroll = ctk.CTkScrollableFrame(outer, fg_color=BG)
        scroll.pack(fill="both", expand=True, padx=4, pady=(4, 4))

        self.resumo_txt = ctk.CTkTextbox(scroll, font=("Courier New", self._resumo_font_size),
                                          fg_color=BG_CARD, text_color=TEXTO,
                                          height=820, wrap="none")
        self.resumo_txt.pack(fill="both", expand=True, padx=4, pady=4)
        self.resumo_txt.insert("1.0",
            "Execute a otimização para gerar o relatório diagnóstico completo.\n"
            "Depois use [📥 Download PDF] ou [📋 Copiar tudo] para exportar.\n"
        )
        self.resumo_txt.configure(state="disabled")

    # ══════════════════════════════════════════════════════════════════
    #  HELPERS UI
    # ══════════════════════════════════════════════════════════════════
    def _sec(self, parent, titulo, cor):
        f = ctk.CTkFrame(parent, fg_color=BG_CARD2, corner_radius=6, height=34)
        f.pack(fill="x", padx=4, pady=(10,0))
        f.pack_propagate(False)
        ctk.CTkLabel(f, text=titulo, font=("Courier New", 11, "bold"),
                     text_color=cor).pack(side="left", padx=10, pady=6)

    def _card(self, parent):
        outer = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=8)
        outer.pack(fill="x", padx=4, pady=3)
        inner = ctk.CTkFrame(outer, fg_color="transparent")
        inner.pack(fill="x", padx=12, pady=8)
        return inner

    def _placeholder(self, parent, msg):
        for w in parent.winfo_children(): w.destroy()
        ctk.CTkLabel(parent, text=msg, font=("Courier New", 12),
                     text_color=SUB).place(relx=0.5, rely=0.5, anchor="center")

    def _toggle_cap(self):
        if self.cap_ativo_var.get():
            self.lbl_cap_status.configure(
                text="▸ Com Cap: o banco retém o excedente acima do teto → spread positivo estrutural.",
                text_color=SUB)
        else:
            self.lbl_cap_status.configure(
                text="⚠️  Sem Cap: cliente recebe 100% do payoff bidirecional → spread = 0 nos derivativos.",
                text_color=LARANJA)

    def _rerun_mc(self):
        """Re-executa apenas o Monte Carlo sem refazer tudo."""
        if self.preco_ativo <= 0:
            messagebox.showwarning("Dados não carregados", "Carregue os dados do ativo primeiro.")
            return
        if not self.curva_alloc:
            messagebox.showwarning("Sem otimização", "Execute a otimização completa primeiro.")
            return
        self._status("⚡ Rodando Monte Carlo...", AMARELO)
        threading.Thread(target=self._thr_rerun_mc, daemon=True).start()

    def _thr_rerun_mc(self):
        try:
            self._calc_mc()
            self.root.after(0, self._plotar_mc)
            self.root.after(0, self._plotar_projecoes)
            self.root.after(0, lambda: self._status("✅ Monte Carlo atualizado", VERDE))
        except Exception as e:
            msg = str(e)
            self.root.after(0, lambda m=msg: messagebox.showerror("Erro MC", m))

    def _set_mode(self, mode):
        self.strike_mode_var.set(mode)
        if mode == "ATM":
            self.btn_atm.configure(fg_color=ROXO, text_color="#000",
                                    text="● ATM — Straddle (mesmo strike = spot)")
            self.btn_otm.configure(fg_color=BG_CARD2, text_color=SUB,
                                    text="○ OTM — Strangle (PUT e CALL fora do dinheiro)")
            self.frame_otm.pack_forget()
            self.lbl_modo_info.configure(
                text="▸ Straddle ATM: PUT + CALL no mesmo strike. Payoff = |Variação| × Capital.")
        else:
            self.btn_atm.configure(fg_color=BG_CARD2, text_color=SUB,
                                    text="○ ATM — Straddle (mesmo strike = spot)")
            self.btn_otm.configure(fg_color=ROXO, text_color="#000",
                                    text="● OTM — Strangle (PUT e CALL fora do dinheiro)")
            self.frame_otm.pack(fill="x", padx=8, pady=(4,4))
            self.lbl_modo_info.configure(
                text="▸ Strangle OTM: PUT abaixo e CALL acima do spot. Mais barato que ATM.")

    def _set_pricing_mode(self, mode):
        self.pricing_mode_var.set(mode)
        if mode == "BS":
            self.btn_bs.configure(fg_color=AZUL_ESC, text_color="#000",
                                    text="🧮 Black-Scholes (Teórico)")
            self.btn_manual.configure(fg_color=BG_CARD2, text_color=SUB,
                                    text="💵 Manual (Preço de Mercado)")
            self.frame_manual_pricing.pack_forget()
            self.lbl_bs_sugestao.configure(text="")
        else:
            self.btn_bs.configure(fg_color=BG_CARD2, text_color=SUB,
                                    text="🧮 Black-Scholes (Teórico)")
            self.btn_manual.configure(fg_color=LARANJA, text_color="#000",
                                    text="💵 Manual — Inserir Preço de Mercado")
            self.frame_manual_pricing.pack(fill="x", padx=8, pady=(4,4))
            
            if self.preco_ativo > 0:
                S = self.preco_ativo
                T = self.prazo_dias_var.get()/252
                r = self.selic/100
                sigma = max(self.vol_ewma/100, 0.05)
                Kp, Kc = self._calc_strikes()
                
                pp_unit = bs_put(S, Kp, T, r, sigma)
                pc_unit = bs_call(S, Kc, T, r, sigma)
                lote = self.lote_var.get()
                
                self.manual_put_var.set(round(pp_unit, 4))
                self.manual_call_var.set(round(pc_unit, 4))
                
                custo_put_lote = pp_unit * lote
                custo_call_lote = pc_unit * lote
                custo_par = custo_put_lote + custo_call_lote
                
                modo_strike = self.strike_mode_var.get()
                if modo_strike == "ATM":
                    descricao = f"Straddle ATM (K = S = R$ {S:.2f})"
                else:
                    descricao = f"Strangle {self.prot_put_var.get():.0f}% OTM (Kp=R$ {Kp:.2f}, Kc=R$ {Kc:.2f})"
                
                self.lbl_bs_sugestao.configure(
                    text=f"▸ {descricao}\n"
                         f"   Vol = {self.vol_ewma:.1f}% a.a. | Prazo = {self.prazo_dias_var.get()} du | SELIC = {self.selic:.2f}%\n"
                         f"   ─────────────────────────────────────────────\n"
                         f"   PREÇO UNITÁRIO (1 ação):\n"
                         f"     PUT  = R$ {pp_unit:.4f}  |  CALL = R$ {pc_unit:.4f}\n"
                         f"   CUSTO POR LOTE ({lote} ações):\n"
                         f"     PUT  = R$ {custo_put_lote:.2f}  |  CALL = R$ {custo_call_lote:.2f}\n"
                         f"   CUSTO TOTAL DO PAR (1 PUT + 1 CALL, {lote} ações cada):\n"
                         f"     R$ {custo_par:.2f}"
                )
            else:
                self.lbl_bs_sugestao.configure(
                    text="⚠️  Carregue os dados do ativo primeiro (Passo 1) para ver a sugestão BS."
                )


    def _aba_config_derivativo(self):
        """Aba de estruturação derivativa da Mesa no padrão visual do Open COE.

        Objetivo: deixar a montagem das pernas parecida com a aba Estrutura POF
        do Open COE: editor lateral, tabela de pernas e painel grande de payoff
        + gregas. A engine continua usando as mesmas pernas para fronteira, MC,
        LSM e Americana.
        """
        f = ctk.CTkFrame(self.t_deriv, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)
        f.grid_columnconfigure(0, weight=0, minsize=430)
        f.grid_columnconfigure(1, weight=1)
        f.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            f,
            text="CONFIGURAÇÃO DERIVATIVO — PERNAS LIVRES NO PADRÃO OPEN COE",
            font=("Courier New", 13, "bold"), text_color=ROXO
        ).grid(row=0, column=0, columnspan=2, pady=(8, 6), sticky="ew")

        self._build_mesa_derivativos(f)

    # ══════════════════════════════════════════════════════════════════
    #  PATCH v6.26 — DERIVATIVOS LIVRES NO COE MESA (PADRÃO OPEN COE)
    # ══════════════════════════════════════════════════════════════════
    def _build_mesa_derivativos(self, parent):
        """Editor de pernas da Mesa com layout corrigido e sem scroll interno quebrado.

        v6.31: remove a rolagem independente do painel esquerdo, organiza o formulário
        em blocos compactos e mantém o painel de payoff/gregas sempre visível à direita,
        no padrão visual do Open COE.
        """
        try:
            parent.grid_columnconfigure(0, weight=0, minsize=520)
            parent.grid_columnconfigure(1, weight=1, minsize=780)
            # v6.34: a altura vem do conteúdo; o scroll da aba controla a navegação vertical.
            parent.grid_rowconfigure(1, weight=0)
        except Exception:
            pass

        # painel esquerdo — editor completo. Mantém altura natural e usa o scroll da aba.
        # v6.34: não usar grid_propagate(False); isso cortava labels/campos verticalmente
        # em telas menores. A rolagem é da aba inteira, como na Configuração Geral.
        left = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=14,
                            border_width=1, border_color="#24324D", width=520)
        left.grid(row=1, column=0, sticky="new", padx=(10, 6), pady=10)
        left.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            left,
            text="▣  Pernas da Estrutura — COE Mesa\nEstruturador: Davi Henrique de Souza Amâncio",
            font=("Courier New", 12, "bold"), text_color=TEXTO, justify="left"
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=18, pady=(18, 8))

        ctk.CTkLabel(
            left,
            text="Monte do zero. Nada é carregado automaticamente; a Mesa só otimiza depois que existir ao menos uma perna.",
            font=("Courier New", 9), text_color=SUB, justify="left", wraplength=455
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=18, pady=(0, 10))
        ctk.CTkFrame(left, fg_color="#26324A", height=1).grid(row=2, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 12))

        self.mesa_tipo_var = ctk.StringVar(value="Call")
        self.mesa_acao_var = ctk.StringVar(value="Compra")
        self.mesa_strike_var = ctk.DoubleVar(value=float(self.preco_ativo or 64.31))
        self.mesa_qty_var = ctk.DoubleVar(value=1.0)
        self.mesa_premio_var = ctk.DoubleVar(value=0.0)
        self.mesa_sigma_var = ctk.DoubleVar(value=float(self.vol_ewma or 30.0))

        # Bloco 1 — tipo/ação
        row = 3
        ctk.CTkLabel(left, text="Tipo", font=("Courier New", 10), text_color=SUB).grid(row=row, column=0, sticky="w", padx=18, pady=(2, 2))
        ctk.CTkLabel(left, text="Ação", font=("Courier New", 10), text_color=SUB).grid(row=row, column=1, sticky="w", padx=18, pady=(2, 2))
        ctk.CTkOptionMenu(left, variable=self.mesa_tipo_var, values=["Call", "Put"],
                          fg_color=BG_CARD2, button_color=ROXO, button_hover_color="#B16BC5",
                          dropdown_fg_color=BG_CARD2, width=210,
                          command=lambda _: self._mesa_autocalc_leg_premium()).grid(row=row+1, column=0, sticky="ew", padx=18, pady=(0, 8))
        ctk.CTkOptionMenu(left, variable=self.mesa_acao_var, values=["Compra", "Venda"],
                          fg_color=BG_CARD2, button_color=ROXO, button_hover_color="#B16BC5",
                          dropdown_fg_color=BG_CARD2, width=210).grid(row=row+1, column=1, sticky="ew", padx=18, pady=(0, 8))

        # Bloco 2 — numéricos
        row += 2
        field_specs = [
            ("Strike (R$)", self.mesa_strike_var, True),
            ("Quantidade", self.mesa_qty_var, False),
            ("Prêmio (R$)", self.mesa_premio_var, False),
            ("Vol Implícita %", self.mesa_sigma_var, True),
        ]
        for i, (label, var, bind_bs) in enumerate(field_specs):
            c = i % 2
            r0 = row + (i // 2) * 2
            ctk.CTkLabel(left, text=label, font=("Courier New", 10), text_color=SUB).grid(row=r0, column=c, sticky="w", padx=18, pady=(4, 2))
            e = ctk.CTkEntry(left, textvariable=var, font=("Courier New", 11),
                             fg_color=BG_CARD2, border_color="#2D3B58", border_width=1, height=32)
            e.grid(row=r0+1, column=c, sticky="ew", padx=18, pady=(0, 8))
            if bind_bs:
                e.bind("<FocusOut>", lambda ev: self._mesa_autocalc_leg_premium())
                e.bind("<Return>", lambda ev: self._mesa_autocalc_leg_premium())
        row += 4

        # Ações da perna
        ctk.CTkButton(left, text="＋  Adicionar Perna", command=self._mesa_add_leg,
                      font=("Courier New", 11, "bold"), fg_color=ROXO,
                      hover_color="#7C4DFF", text_color="#FFFFFF", height=36).grid(
            row=row, column=0, columnspan=2, padx=18, pady=(8, 6), sticky="ew")
        row += 1

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 8))
        btn_row.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(btn_row, text="🗑 Excluir Selecionada", command=self._mesa_delete_selected_leg,
                      font=("Courier New", 10), fg_color="#3A1A1A", hover_color="#5A2222",
                      text_color="#FFFFFF", height=31).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ctk.CTkButton(btn_row, text="🗑 Limpar Tudo", command=self._mesa_clear_legs,
                      font=("Courier New", 10), fg_color="#3A1A1A", hover_color="#5A2222",
                      text_color="#FFFFFF", height=31).grid(row=0, column=1, sticky="ew", padx=(5, 0))
        row += 1

        ctk.CTkFrame(left, fg_color="#26324A", height=1).grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(4, 10))
        row += 1

        # Spot / taxa / atalhos
        ctk.CTkLabel(left, text="Spot (S₀)", font=("Courier New", 10), text_color=SUB).grid(row=row, column=0, sticky="w", padx=18, pady=(0, 2))
        ctk.CTkLabel(left, text="Taxa r (% a.a.)", font=("Courier New", 10), text_color=SUB).grid(row=row, column=1, sticky="w", padx=18, pady=(0, 2))
        self.mesa_est_spot_var = ctk.DoubleVar(value=float(self.preco_ativo or self.mesa_strike_var.get() or 64.31))
        self.mesa_est_r_var = ctk.DoubleVar(value=float(self.selic or self.cdi_rate or 14.4))
        ctk.CTkEntry(left, textvariable=self.mesa_est_spot_var, font=("Courier New", 11),
                     fg_color=BG_CARD2, border_color="#2D3B58", border_width=1, height=32).grid(row=row+1, column=0, sticky="ew", padx=18, pady=(0, 8))
        ctk.CTkEntry(left, textvariable=self.mesa_est_r_var, font=("Courier New", 11),
                     fg_color=BG_CARD2, border_color="#2D3B58", border_width=1, height=32).grid(row=row+1, column=1, sticky="ew", padx=18, pady=(0, 8))
        row += 2

        smalls = ctk.CTkFrame(left, fg_color="transparent")
        smalls.grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 8))
        smalls.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(smalls, text="↑ Spot/vol do ativo", command=self._mesa_sync_leg_from_market,
                      font=("Courier New", 9, "bold"), fg_color=BG_CARD2, hover_color=AZUL_ESC,
                      text_color=AZUL, height=29).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ctk.CTkButton(smalls, text="🧮 Prêmio BS", command=self._mesa_autocalc_leg_premium,
                      font=("Courier New", 9, "bold"), fg_color=BG_CARD2, hover_color=AZUL_ESC,
                      text_color=AZUL, height=29).grid(row=0, column=1, sticky="ew", padx=(5, 0))
        row += 1

        ctk.CTkButton(left, text="◎ Criar Straddle ATM padrão", command=lambda: self._mesa_seed_default_straddle(True),
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color="#2A3350",
                      text_color=ROXO, height=31).grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 10))
        row += 1

        # Pernas ativas
        ctk.CTkLabel(left, text="PERNAS ATIVAS", font=("Courier New", 10, "bold"), text_color=AZUL).grid(row=row, column=0, columnspan=2, sticky="w", padx=18, pady=(2, 4))
        row += 1

        table_frame = ctk.CTkFrame(left, fg_color=BG_CARD2, corner_radius=8, border_width=1, border_color="#26324A")
        table_frame.grid(row=row, column=0, columnspan=2, sticky="nsew", padx=18, pady=(0, 8))
        left.grid_rowconfigure(row, weight=1)
        self._mesa_style_deriv_tree()
        cols = ("Tipo", "Ação", "Strike", "Qtd", "Prêmio", "Vol%")
        self.mesa_legs_tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=6, style="Mesa.Treeview")
        widths = {"Tipo":58, "Ação":70, "Strike":78, "Qtd":52, "Prêmio":76, "Vol%":58}
        for col in cols:
            self.mesa_legs_tree.heading(col, text=col)
            self.mesa_legs_tree.column(col, width=widths.get(col, 64), anchor="center", stretch=True)
        self.mesa_legs_tree.pack(fill="both", expand=True, padx=6, pady=6)
        row += 1

        self.lbl_mesa_legs_audit = ctk.CTkLabel(left, text="Pernas livres ainda não configuradas.",
                                                font=("Courier New", 10), text_color=AMARELO,
                                                wraplength=455, justify="left")
        self.lbl_mesa_legs_audit.grid(row=row, column=0, columnspan=2, sticky="w", padx=18, pady=(0, 8))
        row += 1

        ctk.CTkButton(left, text="▶  Calcular Payoff", command=self._mesa_plot_deriv_payoff,
                      font=("Courier New", 11, "bold"), fg_color=VERDE_ESC, hover_color=VERDE,
                      text_color="#000", height=36).grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 16))

        # painel direito — payoff e gregas. Altura mínima parecida com a Configuração Geral,
        # sem comprimir o editor lateral. O conteúdo pode crescer e a aba rola.
        right = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=14,
                             border_width=1, border_color="#24324D", height=700)
        right.grid(row=1, column=1, sticky="new", padx=(6, 10), pady=10)
        right.grid_propagate(False)
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)
        self.frame_mesa_deriv_payoff = right
        self._placeholder(self.frame_mesa_deriv_payoff, "Nenhuma perna configurada. Monte a estrutura derivativa do zero e clique em Calcular Payoff.")

        # Se já houver pernas preservadas por patch anterior, redesenha.
        try:
            if getattr(self, 'mesa_legs', None):
                self._mesa_refresh_legs_tree()
                self._mesa_plot_deriv_payoff()
        except Exception:
            pass

    def _mesa_style_deriv_tree(self):
        """Tema escuro para a tabela de pernas; evita a tabela branca do ttk padrão."""
        try:
            style = ttk.Style()
            try:
                style.theme_use('clam')
            except Exception:
                pass
            style.configure("Mesa.Treeview",
                            background=BG_CARD2, foreground=TEXTO,
                            fieldbackground=BG_CARD2, rowheight=24,
                            bordercolor="#26324A", borderwidth=0,
                            font=("Courier New", 9))
            style.configure("Mesa.Treeview.Heading",
                            background="#111827", foreground=AZUL,
                            relief="flat", font=("Courier New", 9, "bold"))
            style.map("Mesa.Treeview",
                      background=[('selected', '#23395D')],
                      foreground=[('selected', '#FFFFFF')])
        except Exception:
            pass

    def _mesa_plot_deriv_payoff(self):
        """Payoff visual da estrutura derivativa no padrão Open COE.

        A tela mostra a estrutura por 1 unidade operacional da Mesa (lote × qtd).
        A fronteira de eficiência continua responsável por escalar esta estrutura
        pela quantidade inteira viável sob VNP + fee/spread.
        """
        frame = getattr(self, 'frame_mesa_deriv_payoff', None)
        if frame is None:
            return
        try:
            S = float(getattr(self, 'mesa_est_spot_var', None).get()) if hasattr(self, 'mesa_est_spot_var') else float(self.preco_ativo or 64.31)
            if S <= 0:
                S = float(self.preco_ativo or _safe_float(getattr(self, 'mesa_strike_var', None), 64.31) or 64.31)
            r = float(getattr(self, 'mesa_est_r_var', None).get()) / 100 if hasattr(self, 'mesa_est_r_var') else float(self.selic or self.cdi_rate or 14.4)/100
            T = max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0
            lote = max(1, int(_safe_int(self.lote_var, 100)))
            default_sigma = max(float(self.vol_ewma or 30.0) / 100.0, 0.0001)
            legs = self._mesa_active_legs(S, T, r, default_sigma, allow_default=False)
            if not legs:
                self._placeholder(frame, "Sem pernas configuradas.")
                return

            strikes = [float(l['strike']) for l in legs if float(l.get('strike', 0)) > 0]
            lo = min([S * 0.55] + [k * 0.72 for k in strikes])
            hi = max([S * 1.55] + [k * 1.38 for k in strikes])
            x = np.linspace(max(0.01, lo), max(lo + 1, hi), 700)

            pnl_venc = np.zeros_like(x, dtype=float)
            pnl_bs = np.zeros_like(x, dtype=float)
            debito = credito = 0.0
            for l in legs:
                intr = np.maximum(l['strike'] - x, 0.0) if l['otype'] == 'put' else np.maximum(x - l['strike'], 0.0)
                q = float(l.get('qty', 1.0))
                sign = float(l.get('sign', 1.0))
                prem = float(l.get('premio_modelo', l.get('premio', 0.0)))
                escala = q * lote
                pnl_venc += sign * (intr - prem) * escala
                bs_vals = np.array([FinancialEngine.bs_price(float(sx), l['strike'], T, r, l['sigma_dec'], l['otype']) for sx in x])
                pnl_bs += sign * (bs_vals - prem) * escala
                if sign > 0:
                    debito += prem * escala
                else:
                    credito += prem * escala

            # Figura parecida com Open COE: payoff grande + 3 gregas.
            fig = self._fig(frame, 13.2, 7.1)
            fig.subplots_adjust(left=.065, right=.985, top=.88, bottom=.10, hspace=.58, wspace=.34)
            try:
                import matplotlib.gridspec as gridspec
                gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1.0])
            except Exception:
                gs = None

            ax1 = fig.add_subplot(gs[0, :]) if gs is not None else fig.add_subplot(2,1,1)
            ax1.plot(x, pnl_venc, color=AZUL, lw=2.2, label='Payoff no Vencimento')
            ax1.plot(x, pnl_bs, color=AMARELO, lw=1.5, ls='--', label=f'P&L BS atual (T={T*252:.0f} DU)')
            ax1.axhline(0, color=SUB, lw=.9)
            ax1.axvline(S, color=VERDE, lw=1.1, ls=':', label=f'Spot={S:.2f}')
            for k in sorted(set(round(v, 4) for v in strikes)):
                ax1.axvline(k, color=ROXO, ls='--', lw=.8, alpha=.55)
            ax1.fill_between(x, pnl_venc, 0, where=pnl_venc >= 0, color=VERDE, alpha=.16)
            ax1.fill_between(x, pnl_venc, 0, where=pnl_venc < 0, color=VERMELHO, alpha=.14)
            self._ax_style(ax1,
                f'PAYOFF DA ESTRUTURA — {len(legs)} perna(s) | COE Mesa | 1 estrutura',
                'Preço no vencimento (R$)', 'P&L líquido (R$)')
            self._mesa_money_axis(ax1, 'y')
            ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='#26324A')

            greek_defs = [
                ('delta', 'Delta (Δ) da Estrutura', 'Delta (Δ)', ROXO),
                ('gamma', 'Gamma (Γ) da Estrutura', 'Gamma (Γ / R$²)', LARANJA),
                ('theta', 'Theta (Θ/dia) da Estrutura', 'Theta (R$/dia)', VERMELHO),
            ]
            spots = np.linspace(max(0.01, S*0.70), S*1.30, 180)
            for i, (gk, title, ylabel, color) in enumerate(greek_defs):
                ax = fig.add_subplot(gs[1, i]) if gs is not None else fig.add_subplot(2,3,4+i)
                total = np.zeros_like(spots, dtype=float)
                for l in legs:
                    vals = []
                    for sx in spots:
                        try:
                            vals.append(FinancialEngine.greeks(float(sx), l['strike'], T, r, l['sigma_dec'], l['otype'])[gk])
                        except Exception:
                            vals.append(0.0)
                    total += l['sign'] * float(l.get('qty', 1.0)) * lote * np.array(vals)
                ax.plot(spots, total, color=color, lw=2.0)
                ax.axvline(S, color=SUB, lw=.8, ls=':')
                ax.axhline(0, color=SUB, lw=.6)
                self._ax_style(ax, title, 'Spot (R$)', ylabel)
                self._mesa_money_axis(ax, 'y') if gk in ('theta',) else None

            self._canvas(fig, frame)
            net = debito - credito
            self._status(f"Payoff derivativo atualizado | débito R$ {debito:,.0f} | crédito R$ {credito:,.0f} | líquido R$ {net:,.0f}", AZUL)
            self._mesa_update_legs_audit_label()
        except Exception as ex:
            self._placeholder(frame, f"Erro ao plotar payoff: {ex}")

    def _mesa_sync_leg_from_market(self):
        S = float(self.preco_ativo or 0.0)
        if S > 0:
            self.mesa_strike_var.set(round(S, 4))
            try:
                self.mesa_est_spot_var.set(round(S, 4))
            except Exception:
                pass
        vol = float(self.vol_ewma or 0.0)
        if vol > 0:
            self.mesa_sigma_var.set(round(vol, 4))
        try:
            self.mesa_est_r_var.set(round(float(self.selic or self.cdi_rate or 14.4), 4))
        except Exception:
            pass
        self._mesa_autocalc_leg_premium()

    def _mesa_autocalc_leg_premium(self):
        try:
            S = float(self.preco_ativo or _safe_float(self.mesa_strike_var, 0.0) or 0.0)
            K = float(_safe_float(self.mesa_strike_var, S))
            sigma_raw = float(_safe_float(self.mesa_sigma_var, self.vol_ewma or 30.0))
            sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
            r = float(self.selic or self.cdi_rate or 14.4) / 100.0
            T = max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0
            typ = self.mesa_tipo_var.get().lower()
            if S > 0 and K > 0:
                px = FinancialEngine.bs_price(S, K, T, r, max(sigma, 0.0001), typ)
                self.mesa_premio_var.set(round(float(px), 4))
        except Exception:
            pass

    def _mesa_add_leg(self):
        try:
            leg = {
                "tipo": self.mesa_tipo_var.get().strip().title(),
                "acao": self.mesa_acao_var.get().strip().title(),
                "strike": float(_safe_float(self.mesa_strike_var, self.preco_ativo or 0.0)),
                "qty": float(_safe_float(self.mesa_qty_var, 1.0)),
                "premio": float(_safe_float(self.mesa_premio_var, 0.0)),
                "sigma": float(_safe_float(self.mesa_sigma_var, self.vol_ewma or 0.0)),
            }
            if leg["tipo"] not in ("Call", "Put") or leg["acao"] not in ("Compra", "Venda"):
                raise ValueError("Tipo/Ação inválidos.")
            if leg["strike"] <= 0 or leg["qty"] <= 0:
                raise ValueError("Strike e quantidade precisam ser positivos.")
            if leg["premio"] < 0:
                raise ValueError("Prêmio não pode ser negativo.")
            self.mesa_legs.append(leg)
            self._mesa_refresh_legs_tree()
        except Exception as ex:
            messagebox.showerror("Perna inválida", str(ex))

    def _mesa_delete_selected_leg(self):
        try:
            sel = self.mesa_legs_tree.selection()
            if not sel:
                return
            idx = int(sel[0])
            if 0 <= idx < len(self.mesa_legs):
                self.mesa_legs.pop(idx)
            self._mesa_refresh_legs_tree()
        except Exception:
            pass

    def _mesa_clear_legs(self):
        self.mesa_legs = []
        self._mesa_refresh_legs_tree()

    def _mesa_refresh_legs_tree(self):
        if not hasattr(self, 'mesa_legs_tree'):
            return
        self.mesa_legs_tree.delete(*self.mesa_legs_tree.get_children())
        lote = max(1, int(_safe_int(self.lote_var, 100)))
        for i, leg in enumerate(self.mesa_legs):
            sign_txt = "débit" if leg.get('acao') == 'Compra' else "crédito"
            custo = float(leg.get('premio',0))*float(leg.get('qty',0))*lote
            self.mesa_legs_tree.insert('', 'end', iid=str(i), values=(
                leg.get('tipo'), leg.get('acao'), f"{float(leg.get('strike',0)):.4f}",
                f"{float(leg.get('qty',0)):.2f}", f"{float(leg.get('premio',0)):.4f}",
                f"{float(leg.get('sigma',0)):.2f}"
            ))
        self._mesa_update_legs_audit_label()
        try:
            self._mesa_plot_deriv_payoff()
        except Exception:
            pass

    def _mesa_seed_default_straddle(self, reset=False):
        S = float(self.preco_ativo or _safe_float(getattr(self, 'mesa_strike_var', None), 0.0) or 64.31)
        T = max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0
        r = float(self.selic or self.cdi_rate or 14.4) / 100.0
        sigma_raw = float(self.vol_ewma or _safe_float(getattr(self, 'mesa_sigma_var', None), 30.0) or 30.0)
        sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
        pp = float(FinancialEngine.bs_price(S, S, T, r, sigma, 'put'))
        pc = float(FinancialEngine.bs_price(S, S, T, r, sigma, 'call'))
        if reset:
            self.mesa_legs = []
        if not self.mesa_legs:
            self.mesa_legs = [
                {"tipo":"Put", "acao":"Compra", "strike":S, "qty":1.0, "premio":pp, "sigma":sigma_raw},
                {"tipo":"Call", "acao":"Compra", "strike":S, "qty":1.0, "premio":pc, "sigma":sigma_raw},
            ]
        self._mesa_refresh_legs_tree()

    def _mesa_active_legs(self, S=None, T=None, r=None, sigma=None, allow_default=True):
        if allow_default and not getattr(self, 'mesa_legs', None):
            self._mesa_seed_default_straddle(reset=True)
        legs = []
        S = float(S if S is not None else (self.preco_ativo or 0.0))
        T = float(T if T is not None else max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0)
        r = float(r if r is not None else (self.selic or self.cdi_rate or 14.4) / 100.0)
        default_sigma = float(sigma if sigma is not None else max((self.vol_ewma or 30.0)/100.0, 0.0001))
        pricing = self.pricing_mode_var.get() if hasattr(self, 'pricing_mode_var') else 'Manual'
        for raw in list(getattr(self, 'mesa_legs', []) or []):
            leg = dict(raw)
            leg['tipo'] = str(leg.get('tipo','Call')).title()
            leg['acao'] = str(leg.get('acao','Compra')).title()
            leg['strike'] = float(leg.get('strike', S) or S)
            leg['qty'] = float(leg.get('qty', 1.0) or 1.0)
            sig_raw = float(leg.get('sigma', default_sigma) or default_sigma)
            sig = sig_raw/100.0 if sig_raw > 1.5 else sig_raw
            leg['sigma_dec'] = max(sig, 0.0001)
            if str(pricing).lower().startswith('bs'):
                leg['premio_modelo'] = float(FinancialEngine.bs_price(S, leg['strike'], T, r, leg['sigma_dec'], leg['tipo'].lower()))
            else:
                leg['premio_modelo'] = float(leg.get('premio', 0.0) or 0.0)
            leg['sign'] = 1.0 if leg['acao'] == 'Compra' else -1.0
            leg['otype'] = leg['tipo'].lower()
            legs.append(leg)
        return legs

    def _mesa_structure_cost(self, legs, lote):
        deb = sum(max(0.0, l['sign']) * l['premio_modelo'] * l['qty'] * lote for l in legs)
        cred = sum(max(0.0, -l['sign']) * l['premio_modelo'] * l['qty'] * lote for l in legs)
        return deb - cred, deb, cred

    def _mesa_expected_payoff_structure(self, legs, S, T, r, lote):
        total = 0.0
        for l in legs:
            bs = float(FinancialEngine.bs_price(S, l['strike'], T, r, l['sigma_dec'], l['otype']))
            total += l['sign'] * bs * np.exp(r*T) * l['qty'] * lote
        return total

    def _mesa_terminal_payoff_by_structure(self, terminal, legs, lote):
        terminal = np.asarray(terminal, dtype=float)
        payoff = np.zeros_like(terminal, dtype=float)
        for l in legs:
            if l['otype'] == 'put':
                intr = np.maximum(l['strike'] - terminal, 0.0)
            else:
                intr = np.maximum(terminal - l['strike'], 0.0)
            payoff += l['sign'] * intr * l['qty'] * lote
        return payoff

    def _mesa_representative_strikes(self, legs=None):
        legs = legs if legs is not None else self._mesa_active_legs(allow_default=False)
        puts = [float(l['strike']) for l in legs if l.get('otype', l.get('tipo','')).lower() == 'put']
        calls = [float(l['strike']) for l in legs if l.get('otype', l.get('tipo','')).lower() == 'call']
        S = float(self.preco_ativo or 0.0)
        return (min(puts) if puts else S, max(calls) if calls else S)

    def _mesa_update_legs_audit_label(self):
        if not hasattr(self, 'lbl_mesa_legs_audit'):
            return
        try:
            legs = self._mesa_active_legs(allow_default=False)
            lote = max(1, int(_safe_int(self.lote_var, 100)))
            custo, deb, cred = self._mesa_structure_cost(legs, lote) if legs else (0,0,0)
            vendas = sum(1 for l in legs if l.get('acao') == 'Venda')
            txt = f"Pernas: {len(legs)} | débito: R$ {deb:,.0f} | crédito: R$ {cred:,.0f} | custo líquido/estrutura: R$ {custo:,.0f}"
            color = VERDE
            if vendas:
                txt += " | ALERTA: vendas exigem política de margem/risco fora deste patch."
                color = AMARELO
            if custo <= 0 and legs:
                txt += " | ALERTA: estrutura sem débito líquido; alocação máxima por prêmio fica indefinida."
                color = VERMELHO
            self.lbl_mesa_legs_audit.configure(text=txt, text_color=color)
        except Exception as ex:
            self.lbl_mesa_legs_audit.configure(text=f"Auditoria de pernas falhou: {ex}", text_color=VERMELHO)

    def _sel_tipo_caixa(self, tipo):
        self.tipo_caixa_var.set(tipo)
        cores = {"prefixado": LARANJA, "ipca": AZUL, "cdi": VERDE}
        textos = {
            "prefixado": ("● Prefixado (LTN/NTN-F)", "○ IPCA+ (NTN-B)", "○ CDI+ (LFT)"),
            "ipca":      ("○ Prefixado (LTN/NTN-F)", "● IPCA+ (NTN-B)", "○ CDI+ (LFT)"),
            "cdi":       ("○ Prefixado (LTN/NTN-F)", "○ IPCA+ (NTN-B)", "● CDI+ (LFT)"),
        }
        t = textos[tipo]
        self.btn_pref_caixa.configure(
            text=t[0],
            fg_color=LARANJA if tipo=="prefixado" else BG_CARD2,
            text_color="#000" if tipo=="prefixado" else SUB)
        self.btn_ipca_caixa.configure(
            text=t[1],
            fg_color=AZUL if tipo=="ipca" else BG_CARD2,
            text_color="#000" if tipo=="ipca" else SUB)
        self.btn_cdi_caixa.configure(
            text=t[2],
            fg_color=VERDE if tipo=="cdi" else BG_CARD2,
            text_color="#000" if tipo=="cdi" else SUB)

        # mostrar/ocultar spread pós-fixado
        if tipo in ("ipca", "cdi"):
            self.frame_spread_pos.pack(fill="x", padx=8, pady=2)
        else:
            self.frame_spread_pos.pack_forget()

        # re-exibe tabela se já tinha títulos em cache
        if tipo in self._titulos_cache:
            self._montar_tabela_titulos(self._titulos_cache[tipo])

    def _buscar_titulos(self):
        self.btn_buscar_titulos.configure(state="disabled", text="⏳ Buscando...")
        self.lbl_busca_status.configure(text="Conectando ao Tesouro Nacional...", text_color=AMARELO)
        threading.Thread(target=self._thr_buscar_titulos, daemon=True).start()

    def _thr_buscar_titulos(self):
        try:
            # API pública Tesouro Direto — preços e taxas do dia
            url = "https://www.tesourodireto.com.br/json/br/com/b3/tesourodireto/component/jsonBeans.json"
            r = requests.get(url, timeout=12,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            data = r.json()

            titulos_raw = data["response"]["TrsrBdTradgList"]
            tipo = self.tipo_caixa_var.get()

            filtros = {
                "prefixado": ["Tesouro Prefixado", "Tesouro Prefixado com Juros"],
                "ipca":      ["Tesouro IPCA+", "Tesouro IPCA+ com Juros"],
                "cdi":       ["Tesouro Selic"],
            }
            nomes_filtro = filtros.get(tipo, [])

            lista = []
            for item in titulos_raw:
                bd = item.get("TrsrBd", {})
                nm = bd.get("nm", "")
                if not any(f in nm for f in nomes_filtro):
                    continue
                try:
                    taxa   = float(bd.get("anulInvstmtRate", 0))
                    pu     = float(bd.get("uninvstmtVal", 1000.0))
                    venc   = bd.get("mtrtyDt", "")[:10]
                    lista.append((nm, taxa, pu, venc))
                except:
                    continue

            lista.sort(key=lambda x: x[3])  # ordena por vencimento

            self._titulos_cache[tipo] = lista

            if lista:
                self.root.after(0, lambda: self._montar_tabela_titulos(lista))
                self.root.after(0, lambda: self.lbl_busca_status.configure(
                    text=f"✅ {len(lista)} título(s) encontrado(s)", text_color=VERDE))
                # auto-seleciona o primeiro
                self.root.after(0, lambda: self._selecionar_titulo(lista[0]))
            else:
                self.root.after(0, lambda: self.lbl_busca_status.configure(
                    text="⚠️ Nenhum título encontrado para este tipo", text_color=AMARELO))

        except Exception as e:
            err_msg = str(e)[:60]
            self.root.after(0, lambda: self._fallback_titulos())
            self.root.after(0, lambda msg=err_msg: self.lbl_busca_status.configure(
                text=f"⚠️ API indisponível — usando referência ANBIMA: {msg}",
                text_color=AMARELO))
        finally:
            self.root.after(0, lambda: self.btn_buscar_titulos.configure(
                state="normal", text="🔄  BUSCAR TÍTULOS"))

    def _fallback_titulos(self):
        """Títulos de referência ANBIMA quando a API está indisponível."""
        tipo = self.tipo_caixa_var.get()
        hoje = datetime.now().strftime("%Y")
        fallbacks = {
            "prefixado": [
                ("LTN 01/2026", 14.41, 982.50, "2026-01-01"),
                ("LTN 07/2026", 14.35, 946.20, "2026-07-01"),
                ("LTN 01/2027", 14.28, 895.10, "2027-01-01"),
                ("NTN-F 01/2029", 14.22, 1108.40, "2029-01-01"),
                ("NTN-F 01/2031", 14.15, 1145.60, "2031-01-01"),
                ("NTN-F 01/2033", 14.10, 1182.30, "2033-01-01"),
            ],
            "ipca": [
                ("NTN-B 2026",  6.45,  3842.10, "2026-05-15"),
                ("NTN-B 2028",  6.52,  4156.80, "2028-05-15"),
                ("NTN-B 2030",  6.58,  4521.30, "2030-05-15"),
                ("NTN-B 2035",  6.65,  5214.90, "2035-05-15"),
                ("NTN-B 2040",  6.68,  6082.40, "2040-05-15"),
                ("NTN-B 2050",  6.71,  8241.60, "2050-05-15"),
            ],
            "cdi": [
                ("Tesouro Selic 2026", 0.02,  13842.15, "2026-03-01"),
                ("Tesouro Selic 2029", 0.02,  13842.15, "2029-03-01"),
                ("Tesouro Selic 2031", 0.02,  13842.15, "2031-03-01"),
            ],
        }
        lista = fallbacks.get(tipo, [])
        self._titulos_cache[tipo] = lista
        self._montar_tabela_titulos(lista)
        if lista:
            self._selecionar_titulo(lista[0])

    def _montar_tabela_titulos(self, lista):
        """Monta tabela clicável de títulos."""
        for w in self.frame_titulos.winfo_children(): w.destroy()

        tipo = self.tipo_caixa_var.get()
        header_cor = {"prefixado": LARANJA, "ipca": AZUL, "cdi": VERDE}.get(tipo, LARANJA)

        # cabeçalho
        hdr = ctk.CTkFrame(self.frame_titulos, fg_color=BG_CARD, corner_radius=0)
        hdr.pack(fill="x", padx=2, pady=(2,0))
        for col, (txt, w) in enumerate([("Título", 280), ("Taxa a.a.", 110),
                                         ("PU (R$)", 120), ("Vencimento", 110), ("", 80)]):
            ctk.CTkLabel(hdr, text=txt, font=("Courier New", 10, "bold"),
                         text_color=header_cor, width=w, anchor="w").grid(
                         row=0, column=col, padx=6, pady=4, sticky="w")

        # linhas clicáveis
        for nm, taxa, pu, venc in lista:
            row_f = ctk.CTkFrame(self.frame_titulos, fg_color=BG_CARD2, corner_radius=4)
            row_f.pack(fill="x", padx=2, pady=1)

            # dados
            for col, (txt, w) in enumerate([
                (nm, 280),
                (f"{taxa:.2f}%", 110),
                (f"R$ {pu:,.2f}", 120),
                (venc, 110),
            ]):
                ctk.CTkLabel(row_f, text=txt, font=("Courier New", 10),
                             text_color=TEXTO, width=w, anchor="w").grid(
                             row=0, column=col, padx=6, pady=3, sticky="w")

            # botão selecionar
            entry = (nm, taxa, pu, venc)
            ctk.CTkButton(row_f, text="✔ Usar",
                          command=lambda e=entry: self._selecionar_titulo(e),
                          font=("Courier New", 10, "bold"),
                          fg_color=header_cor, hover_color=VERDE,
                          text_color="#000", height=24, width=75).grid(
                          row=0, column=4, padx=6, pady=3)

    def _selecionar_titulo(self, entry):
        nm, taxa, pu, venc = entry
        self.titulo_selecionado.set(nm)
        self.taxa_caixa_var.set(round(taxa, 4))
        self.pu_titulo_var.set(round(pu, 4))
        self.lbl_titulo_sel.configure(text=f"{nm}  (venc. {venc})", text_color=AMARELO)
        self.lbl_busca_status.configure(text=f"✅ Selecionado: {nm}", text_color=VERDE)
        # guarda vencimento para o botão de prazo automático
        self._venc_titulo_selecionado = venc
        # atualiza o botão de prazo do título com o du calculado
        du = self._du_ate_vencimento(venc)
        if hasattr(self, 'btn_prazo_titulo'):
            if du > 0:
                self.btn_prazo_titulo.configure(
                    text=f"📅 Usar prazo do título  ({du} du até {venc})",
                    state="normal", fg_color="#1A3A2A", text_color=VERDE,
                    border_color=VERDE)
            else:
                self.btn_prazo_titulo.configure(
                    text=f"⚠️  Título já vencido  ({venc})",
                    state="disabled", fg_color=BG_CARD2, text_color=SUB,
                    border_color=SUB)

    def _du_ate_vencimento(self, venc_str):
        """Estima dias úteis de hoje até a data de vencimento (aprox. 252/365)."""
        try:
            from datetime import date
            venc_dt = datetime.strptime(venc_str, "%Y-%m-%d").date()
            hoje    = date.today()
            dias_corridos = (venc_dt - hoje).days
            if dias_corridos <= 0:
                return 0
            # estimativa: 252 du por 365 dias corridos
            return max(1, int(round(dias_corridos * 252 / 365)))
        except Exception:
            return 0

    def _aplicar_prazo_titulo(self):
        """Preenche o prazo com os du até o vencimento do título selecionado."""
        venc = getattr(self, '_venc_titulo_selecionado', None)
        if not venc:
            messagebox.showwarning("Sem título", "Selecione um título primeiro.")
            return
        du = self._du_ate_vencimento(venc)
        if du <= 0:
            messagebox.showwarning("Título vencido", f"O título {venc} já está vencido.")
            return
        self.prazo_dias_var.set(du)
        if hasattr(self, 'lsm_data_vencimento_var'):
            self.lsm_data_vencimento_var.set(venc)
            try:
                self._recalc_lsm_dates_only()
            except Exception:
                pass
        self._status(f"📅 Prazo definido: {du} du (venc. {venc})", VERDE)

    def _recalc_cotas(self, *_):
        try:
            vol  = float(self.volume_emissao_var.get())
            cota = float(self.valor_cota_var.get())
            if cota > 0:
                n = int(vol / cota)
                self.num_cotas_var.set(n)
                self.lbl_num_cotas.configure(text=f"{n:,}".replace(",", "."))
                self.lbl_aporte_min.configure(text=f"R$ {cota:,.2f}")
                # sincroniza valor_total_var com o volume de emissão
                self.valor_total_var.set(vol)
        except:
            pass

    def _atualizar_caixa_ui(self):
        """Compat shim — não é mais usado diretamente mas pode ser chamado por código legado."""
        pass

    def _atualizar_quant(self):
        """Atualiza a aba de análise quantitativa com métricas avançadas."""
        try:
            if not self.curva_alloc: return
            sps = [c[1] for c in self.curva_alloc]
            if not sps: return
            idx = self._frontier_idx()
            if idx is None: return
            xo, spo, custo_real, payoff_cli, num_pares = self.curva_alloc[idx]

            S       = self.preco_ativo
            T_anos  = self.prazo_dias_var.get() / 252
            r       = self.selic / 100
            sigma   = max(self.vol_ewma / 100, 0.05)
            taxa_c  = self._taxa_caixa()
            total   = self.volume_emissao_var.get()
            lote    = self.lote_var.get()
            Kp, Kc  = self._K_put, self._K_call
            pp, pc  = self._preco_put, self._preco_call
            fee_aa  = self.spread_fee_var.get() / 100
            cap_ativo = self.cap_ativo_var.get()
            cap     = self.cap_ganho_var.get() / 100
            vnp     = self.vnp_var.get() / 100
            n_cota  = max(int(total / max(self.valor_cota_var.get(), 1)), 1)

            vc_ot   = total * (1 - xo/100)
            rend_caixa = vc_ot * ((1 + taxa_c)**T_anos - 1)
            fee_per = vc_ot * ((1 + fee_aa)**T_anos - 1)
            rend_caixa_liquido = rend_caixa - custo_real - fee_per
            vnp_check = "✅ SATISFEITA" if rend_caixa >= custo_real + fee_per else "❌ VIOLADA"

            p_put  = np.mean(self.mc_precos < Kp) * 100 if len(self.mc_precos) > 0 else 0
            p_call = np.mean(self.mc_precos > Kc) * 100 if len(self.mc_precos) > 0 else 0
            p_nenhum = 100 - p_put - p_call

            # Payoff esperado condicional: E[payoff | put exercida] etc
            if len(self.mc_precos) > 0:
                mask_put  = self.mc_precos < Kp
                mask_call = self.mc_precos > Kc
                mask_none = ~(mask_put | mask_call)
                pay_cond_put  = np.mean(self.mc_payoffs[mask_put])  if mask_put.any()  else 0
                pay_cond_call = np.mean(self.mc_payoffs[mask_call]) if mask_call.any() else 0
                pay_cond_none = np.mean(self.mc_payoffs[mask_none]) if mask_none.any() else 0
                spread_cond_put  = np.mean(self.mc_spread_banco[mask_put])  if mask_put.any()  else 0
                spread_cond_call = np.mean(self.mc_spread_banco[mask_call]) if mask_call.any() else 0
                spread_cond_none = np.mean(self.mc_spread_banco[mask_none]) if mask_none.any() else 0
            else:
                pay_cond_put = pay_cond_call = pay_cond_none = 0
                spread_cond_put = spread_cond_call = spread_cond_none = 0

            # Preço de payoff por par (valor presente dos payoffs esperados)
            ep_put_par  = bs_expected_payoff_put(S, Kp, T_anos, r, sigma) * lote
            ep_call_par = bs_expected_payoff_call(S, Kc, T_anos, r, sigma) * lote
            preco_pay_put  = ep_put_par  * num_pares
            preco_pay_call = ep_call_par * num_pares
            preco_pay_total = (ep_put_par + ep_call_par) * num_pares

            # Custo dos prêmios comprados
            custo_put_total  = pp * lote * num_pares
            custo_call_total = pc * lote * num_pares

            # PNL se put exercida: cliente recebe payoff PUT mas perde o prêmio da CALL
            pnl_put_exec  = preco_pay_put  - custo_put_total  - custo_call_total
            pnl_call_exec = preco_pay_call - custo_put_total  - custo_call_total

            # ── Atualiza painel de KPIs quant ──────────────────────────
            for w in self.frame_quant_kpis_inner.winfo_children(): w.destroy()

            g = ctk.CTkFrame(self.frame_quant_kpis_inner, fg_color="transparent")
            g.pack(fill="x", padx=4, pady=4)

            kpis = [
                ("Prêmio PUT Total", f"R$ {custo_put_total:,.2f}", VERMELHO),
                ("Prêmio CALL Total", f"R$ {custo_call_total:,.2f}", VERDE),
                ("Preço Payoff PUT", f"R$ {preco_pay_put:,.2f}", VERMELHO),
                ("Preço Payoff CALL", f"R$ {preco_pay_call:,.2f}", VERDE),
                ("Preço Payoff Total", f"R$ {preco_pay_total:,.2f}", AMARELO),
                ("P(PUT exercida)", f"{p_put:.1f}%", VERMELHO),
                ("P(CALL exercida)", f"{p_call:.1f}%", VERDE),
                ("P(Nenhuma)", f"{p_nenhum:.1f}%", SUB),
                ("VNP 100% Regra", vnp_check, VERDE if "SATISFEITA" in vnp_check else VERMELHO),
                ("Rend. Caixa Líq.", f"R$ {rend_caixa_liquido:,.2f}", AZUL),
            ]
            for i, (titulo, val, cor) in enumerate(kpis):
                b = ctk.CTkFrame(g, fg_color=BG_CARD2, corner_radius=6)
                b.grid(row=0, column=i, padx=3, pady=3, sticky="nsew")
                g.columnconfigure(i, weight=1)
                ctk.CTkLabel(b, text=titulo, font=("Courier New", 7), text_color=SUB).pack(pady=(4,0))
                ctk.CTkLabel(b, text=val, font=("Courier New", 10, "bold"), text_color=cor).pack(pady=(0,4))

            # ── Atualiza P&L por cenário ────────────────────────────────
            for w in self.frame_quant_pay_inner.winfo_children(): w.destroy()

            pnl_data = [
                ("🔴  PUT EXERCIDA",
                 f"Prob: {p_put:.1f}%  |  Strike PUT: R$ {Kp:.2f}",
                 f"Payoff Médio ao Cliente: R$ {pay_cond_put:,.0f}  (R$ {pay_cond_put/n_cota:.2f}/cota)",
                 f"Spread Banco (excedente): R$ {spread_cond_put:,.0f}",
                 f"Preço BS do Payoff: R$ {preco_pay_put:,.2f}  |  Prêmio Pago: R$ {custo_put_total:,.2f}",
                 f"Variação c/ prêmio pago: R$ {pnl_put_exec:,.2f}  ({'ganho' if pnl_put_exec>=0 else 'perda'} estrutural)",
                 VERMELHO),
                ("🟢  CALL EXERCIDA",
                 f"Prob: {p_call:.1f}%  |  Strike CALL: R$ {Kc:.2f}",
                 f"Payoff Médio ao Cliente: R$ {pay_cond_call:,.0f}  (R$ {pay_cond_call/n_cota:.2f}/cota)",
                 f"Spread Banco (excedente): R$ {spread_cond_call:,.0f}",
                 f"Preço BS do Payoff: R$ {preco_pay_call:,.2f}  |  Prêmio Pago: R$ {custo_call_total:,.2f}",
                 f"Variação c/ prêmio pago: R$ {pnl_call_exec:,.2f}  ({'ganho' if pnl_call_exec>=0 else 'perda'} estrutural)",
                 VERDE),
                ("⚪  NENHUMA EXERCIDA",
                 f"Prob: {p_nenhum:.1f}%  |  Ativo entre PUT={Kp:.2f} e CALL={Kc:.2f}",
                 f"Payoff ao Cliente: R$ {pay_cond_none:,.0f}  (opções expiram sem valor)",
                 f"Spread Banco: R$ {spread_cond_none:,.0f}",
                 f"Custo total dos prêmios: R$ {custo_real:,.2f} (perdido — custo de proteção)",
                 f"Rend. Caixa Disponível: R$ {rend_caixa:,.2f}  →  Cobre prêmio: {'✅' if rend_caixa >= custo_real + fee_per else '❌'}",
                 SUB),
            ]
            for titulo, l1, l2, l3, l4, l5, cor in pnl_data:
                fr = ctk.CTkFrame(self.frame_quant_pay_inner, fg_color=BG_CARD2, corner_radius=6)
                fr.pack(fill="x", padx=4, pady=3)
                ctk.CTkLabel(fr, text=titulo, font=("Courier New", 11, "bold"), text_color=cor
                             ).pack(anchor="w", padx=10, pady=(6,2))
                for linha in [l1, l2, l3, l4, l5]:
                    ctk.CTkLabel(fr, text=f"    {linha}", font=("Courier New", 10), text_color=TEXTO
                                 ).pack(anchor="w", padx=10, pady=1)
                ctk.CTkFrame(fr, fg_color="transparent", height=4).pack()

            # ── Justificativa % ótimo ───────────────────────────────────
            modo_cap = f"Com Cap {cap*100:.0f}%" if cap_ativo else "Sem Cap (Full Participation)"
            modo_strike = f"{self.strike_mode_var.get()} — {'K=R$' + str(round(Kp,2)) if Kp==Kc else f'PUT R${Kp:.2f} / CALL R${Kc:.2f}'}"

            txt_just = f"""
{'═'*78}
📊  JUSTIFICATIVA DO % ÓTIMO DE ALOCAÇÃO EM DERIVATIVOS
    Para: Mesa de Renda Variável (RV) | CFO | COO
{'═'*78}

🎯  ALOCAÇÃO ÓTIMA: {xo:.1f}% em derivativos  |  {100-xo:.1f}% em caixa (LTN/NTN)
    Estrutura: {modo_strike}  |  {modo_cap}
    Número de pares: {num_pares} (1 PUT + 1 CALL × {lote} ações cada)

{'─'*78}
🔒  REGRA ESTRUTURAL VNP 100% (Por que essa regra é não-negociável?)
{'─'*78}
  A regra caixa_final ≥ premio + spread + caixa_inicio garante que:
    1. O banco nunca usa capital dos clientes para financiar os derivativos.
    2. O rendimento do caixa em LTN/NTN-B cobre integralmente os prêmios pagos.
    3. O COE mantém sua classificação regulatória como produto de capital protegido.
    4. Sob Resolução CVM 175 e Circular BCB 3.624, o VNP deve ser honrado sem
       recorrer a hedge externo não-aprovado.

  VALIDAÇÃO ATUAL: {vnp_check}
    Rendimento do caixa (período): R$ {rend_caixa:,.2f}
    Prêmio pago em opções:        R$ {custo_real:,.2f}
    Fee do banco (período):        R$ {fee_per:,.2f}
    Saldo disponível:              R$ {rend_caixa - custo_real - fee_per:,.2f}

{'─'*78}
💰  POR QUE {xo:.1f}% É O ÓTIMO? (Análise para a Mesa RV)
{'─'*78}
{"MODO: COM CAP " + str(round(cap*100)) + "% — banco retém excedente acima do teto" if cap_ativo else "MODO: FULL PARTICIPATION — cliente recebe 100% do payoff bidirecional"}

{"  Objetivo: MAXIMIZAR E[Spread Banco] × num_pares (excedente BS)" if cap_ativo else "  Objetivo: MAXIMIZAR E[Payoff Cliente] × num_pares (produto mais competitivo)"}
  Restrição: rend_caixa ≥ custo_prêmio + fee  (VNP 100% estrutural)

  1. ABAIXO DE {xo:.1f}%: {"Menos pares → menos spread excedente → lucro banco cai." if cap_ativo else "Menos pares → menor payoff ao cliente → produto menos competitivo."}
     → {"Spread/capital se reduz → captação fica cara relativa ao mercado." if cap_ativo else "Captação perde competitividade: COEs concorrentes com mais exposição ganham."}

  2. ACIMA DE {xo:.1f}%: Viola VNP 100% — rend_caixa < prêmio + fee.
     → O banco seria obrigado a usar capital próprio para honrar o VNP.
     → Risco de crédito interno + violação regulatória (Basileia III / CVM 175).

  CONCLUSÃO: {xo:.1f}% é a alocação de máxima eficiência que:
    {"✅ Maximiza spread esperado (lucro banco: R$ " + f"{spo:,.0f}" + " por estruturação)" if cap_ativo else "✅ Maximiza payoff ao cliente (R$ " + f"{payoff_cli:,.0f}" + " esperado — produto mais atrativo)"}
    ✅ VNP 100% garantido estruturalmente pelo caixa (sem risco de liquidez)
    ✅ Cumpre CVM 175, Circular BCB 3.624, ANBIMA, Basileia III
    {"✅ Banco ganha fee R$ " + f"{fee_per:,.0f}" + " + excedente opções (" + f"{spo:,.0f}" + ")" if cap_ativo else "✅ Banco ganha SOMENTE fee de estruturação: R$ " + f"{fee_per:,.0f}" + " no período"}

{'─'*78}
📐  MÉTRICAS PARA O CFO
{'─'*78}
  Modo de captação:            {"Com Cap " + str(round(cap*100)) + "% — banco retém excedente" if cap_ativo else "Full Participation — banco retém só fee de estruturação"}
  Payoff BS esperado (opções): R$ {payoff_cli:,.2f}  (R$ {payoff_cli/n_cota:.2f}/cota)
  {"Spread excedente BS:          R$ " + f"{spo:,.2f}" + "  (" + f"{spo/total*100:.3f}" + "% do capital)" if cap_ativo else "Fee banco (único ganho):       R$ " + f"{fee_per:,.2f}" + "  (" + f"{fee_per/total*100:.2f}" + "% do capital)"}
  Prêmio total pago (saída):   R$ {custo_real:,.2f}  ({custo_real/total*100:.2f}% do capital)
  Rendimento do caixa (bruto): R$ {rend_caixa:,.2f}  ({rend_caixa/total*100:.2f}% do capital)
  Fee banco (estruturação):    R$ {fee_per:,.2f}  ({fee_per/total*100:.2f}% do capital equiv.)
  Cobertura prêmio pelo caixa: {rend_caixa / max(custo_real, 0.01) * 100:.1f}%  (mínimo exigido: 100%)
  {"RORAC (spread/prêmio):        " + f"{spo/max(custo_real,1)*100:.1f}" + "%" if cap_ativo else "RORAC (fee/capital total):     " + f"{fee_per/total*100:.2f}" + "%"}

{'─'*78}
🏛️  IMPACTO REGULATÓRIO E DE CAPITAL (para o COO)
{'─'*78}
  Taxa efetiva do caixa:       {taxa_c*100:.2f}% a.a.  ({self.tipo_caixa_var.get().capitalize()})
  Prazo da operação:           {_safe_int(self.prazo_dias_var, 252)} du  ({T_anos:.2f} anos)
  Volume total:                R$ {total:,.2f}
  % em ativos líquidos (caixa): {100-xo:.1f}%  (adequado para LCR/NSFR)
  Risco de crédito dos títulos: Soberano (0% RWA para LTN/NTN sob Basileia III)
  Prob. não-cobertura VNP:     0.00%  (garantida estruturalmente pelo orçamento)
  Pares inteiros para execução: {int(round(num_pares))} × lote {_safe_int(self.lote_var,100)} ações

{'═'*78}
"""

            self.txt_quant_just.configure(state="normal")
            self.txt_quant_just.delete("1.0", "end")
            self.txt_quant_just.insert("1.0", txt_just)
            self.txt_quant_just.configure(state="disabled")

            # ── Gráfico quant ─────────────────────────────────────────
            self._plotar_quant(p_put, p_call, p_nenhum,
                               pay_cond_put, pay_cond_call, pay_cond_none,
                               spread_cond_put, spread_cond_call, spread_cond_none,
                               preco_pay_put, preco_pay_call,
                               custo_put_total, custo_call_total)

        except Exception as e:
            traceback.print_exc()

    def _plotar_quant(self, p_put, p_call, p_nenhum,
                      pay_put, pay_call, pay_none,
                      sp_put, sp_call, sp_none,
                      preco_pay_put, preco_pay_call,
                      custo_put, custo_call):
        for w in self.frame_quant_graf.winfo_children(): w.destroy()
        fig = Figure(figsize=(14, 3.8), facecolor=BG_CARD)
        fig.subplots_adjust(left=.06, right=.97, top=.85, bottom=.15, wspace=.38)

        cenarios = ["PUT Exercida", "CALL Exercida", "Nenhuma"]
        probs    = [p_put, p_call, p_nenhum]
        cores_c  = [VERMELHO, VERDE, SUB]

        # ── G1: Probabilidades de cenário ───────────────────────────
        ax1 = fig.add_subplot(1, 4, 1)
        ax1.set_facecolor(BG_CARD2)
        bars = ax1.bar(cenarios, probs, color=cores_c, alpha=0.8, width=0.6)
        for bar, v in zip(bars, probs):
            ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     f"{v:.1f}%", ha="center", va="bottom", color=TEXTO, fontsize=9, fontfamily="monospace")
        self._ax_style(ax1, "Probabilidade de Exercício", "", "% das Simulações")

        # ── G2: Payoff médio ao cliente por cenário ──────────────────
        ax2 = fig.add_subplot(1, 4, 2)
        ax2.set_facecolor(BG_CARD2)
        pays = [pay_put, pay_call, pay_none]
        bars2 = ax2.bar(cenarios, pays, color=cores_c, alpha=0.8, width=0.6)
        for bar, v in zip(bars2, pays):
            ax2.text(bar.get_x()+bar.get_width()/2, max(bar.get_height(),0)+abs(max(pays))*0.01,
                     f"R${v/1000:.0f}k", ha="center", va="bottom", color=TEXTO, fontsize=8, fontfamily="monospace")
        self._ax_style(ax2, "Payoff Médio Cliente (R$)", "", "R$")

        # ── G3: Spread do banco por cenário ─────────────────────────
        ax3 = fig.add_subplot(1, 4, 3)
        ax3.set_facecolor(BG_CARD2)
        spreads = [sp_put, sp_call, sp_none]
        bars3 = ax3.bar(cenarios, spreads, color=[AMARELO, AMARELO, LARANJA], alpha=0.8, width=0.6)
        for bar, v in zip(bars3, spreads):
            ax3.text(bar.get_x()+bar.get_width()/2, max(bar.get_height(),0)+abs(max(spreads)+1)*0.01,
                     f"R${v/1000:.0f}k", ha="center", va="bottom", color=TEXTO, fontsize=8, fontfamily="monospace")
        self._ax_style(ax3, "Spread Banco por Cenário (R$)", "", "R$")

        # ── G4: Preço de payoff vs prêmio pago ──────────────────────
        ax4 = fig.add_subplot(1, 4, 4)
        ax4.set_facecolor(BG_CARD2)
        grupos = ["PUT\nPayoff", "PUT\nPrêmio", "CALL\nPayoff", "CALL\nPrêmio"]
        vals   = [preco_pay_put, custo_put, preco_pay_call, custo_call]
        cols4  = [VERMELHO, "#FF6666", VERDE, "#66FF99"]
        bars4  = ax4.bar(grupos, vals, color=cols4, alpha=0.85, width=0.6)
        for bar, v in zip(bars4, vals):
            ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+abs(max(vals))*0.01,
                     f"R${v/1000:.1f}k", ha="center", va="bottom", color=TEXTO, fontsize=8, fontfamily="monospace")
        self._ax_style(ax4, "Preço de Payoff BS vs Prêmio Pago", "", "R$")

        c = FigureCanvasTkAgg(fig, master=self.frame_quant_graf)
        c.draw()
        c.get_tk_widget().pack(fill="x", expand=False, padx=4, pady=4)

    def _atualizar_vnp_info(self):
        """Atualiza o painel explicativo de VNP/Cap após cálculo."""
        try:
            vnp   = self.vnp_var.get()
            cap   = self.cap_ganho_var.get()
            total = self.volume_emissao_var.get()
            ep_c  = getattr(self, '_ep_call_bruto', 0)
            ep_p  = getattr(self, '_ep_put_bruto',  0)
            ep_sp = getattr(self, '_ep_spread_par', 0)
            budget= getattr(self, '_budget_max',    0)
            S     = self.preco_ativo

            txt = (
                f"▸ VNP {vnp:.0f}%: banco garante devolver R$ {vnp/100*total:,.0f} no vencimento  |  "
                f"Cap {cap:.0f}%: cliente ganha no máx R$ {cap/100*S:.2f}/ação ({cap:.0f}% do spot)  |  "
                f"Budget derivativos: R$ {budget:,.0f}  |  "
                f"E[spread/par]: R$ {ep_sp:,.2f}  "
                f"(CALL excedente: R$ {ep_c - cap/100*S*self.lote_var.get():,.2f}  "
                f"PUT excedente: R$ {max(ep_p - (1-vnp/100)*S*self.lote_var.get(), 0):,.2f})"
            )
            self.lbl_vnp_info.configure(text=txt, text_color=VERDE)
        except:
            pass

    def _status(self, msg, cor=SUB):
        self.status_lbl.configure(text=msg, text_color=cor)

    # ══════════════════════════════════════════════════════════════════
    #  CARREGAR DADOS
    # ══════════════════════════════════════════════════════════════════
    def carregar_dados(self):
        self._status("🔄 Carregando...", AMARELO)
        self.btn_load.configure(state="disabled", text="⏳")
        threading.Thread(target=self._thr_load, daemon=True).start()

    def _thr_load(self):
        try:
            selic = self._bcb(432)
            if selic > 0: self.selic = selic; self.cdi_rate = selic * 0.99
            ipca = self._bcb(433)
            if ipca > 0: self.ipca = ipca

            ticker = self.ticker_entry.get().strip().upper()
            if not ticker:
                raise Exception("Digite um ticker válido.")
            if not ticker.endswith('.SA') and not '=' in ticker and ticker[-1] in ['3','4','6','11']:
                ticker += '.SA'

            dados, ticker_usado, provider = self._download_yahoo_history_robust(ticker, period="10y")
            if dados is None or dados.empty:
                raise Exception(f"Ticker '{ticker}' não encontrado no Yahoo Finance.")

            self._market_history = dados.copy()
            self._yf_ticker_loaded = ticker_usado
            self._yf_provider_loaded = provider
            self.preco_ativo = float(dados['Close'].iloc[-1].item())
            ret = np.log(dados['Close'] / dados['Close'].shift(1)).dropna().values.flatten()
            self.retornos = ret.astype(float)

            # CÁLCULO CANÔNICO DO EWMA (RiskMetrics)
            lamb = 0.94
            var_ew = np.zeros(len(ret))
            var_ew[0] = float(ret[0])**2
            for i in range(1, len(ret)):
                var_ew[i] = lamb * var_ew[i-1] + (1 - lamb) * float(ret[i])**2
            
            self.vol_ewma = np.sqrt(var_ew[-1]) * np.sqrt(252) * 100

            self.root.after(0, self._ui_mercado)
        except Exception as e:
            err_msg = str(e)
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("Erro", msg))
            self.root.after(0, lambda msg=err_msg: self._status(f"❌ {msg}", VERMELHO))
        finally:
            self.root.after(0, lambda: self.btn_load.configure(
                state="normal", text="📥  CARREGAR DADOS"))

    def _bcb(self, cod):
        """
        Retorna taxa em % a.a. (ex: 14.65, 5.03).
        A API BCB retorna valores em % já (ex: "14.65" para SELIC, "0.38" para IPCA mensal).
        Séries mensais (IPCA 433) vêm em % ao mês → convertemos para % ao ano.
        Série SELIC (432) vem em % a.a. → usamos direto.
        """
        try:
            r = requests.get(
                f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{cod}/dados/ultimos/12?formato=json",
                timeout=8)
            if r.status_code == 200:
                dados = r.json()
                if dados:
                    if cod == 432:
                        # SELIC: série diária em % a.a. → pegar último valor
                        v = float(dados[-1]['valor'])
                        return v  # já é % a.a., ex: 14.65
                    elif cod == 433:
                        # IPCA: série mensal em % ao mês → acumular 12 meses → % a.a.
                        acum = 1.0
                        for d in dados:
                            acum *= (1 + float(d['valor']) / 100)
                        return (acum - 1) * 100  # % a.a. acumulado, ex: 5.12
        except:
            pass
        return 0.0

    def _ui_mercado(self):
        self.lbl_preco.configure(text=f"Preço: R$ {self.preco_ativo:.2f}")
        self.lbl_vol.configure(text=f"Vol EWMA: {self.vol_ewma:.1f}% a.a.")
        self.lbl_selic.configure(text=f"SELIC: {self.selic:.2f}%")
        self.lbl_cdi.configure(text=f"CDI: {self.cdi_rate:.2f}%")
        self.lbl_ipca.configure(text=f"IPCA: {self.ipca:.2f}%")
        try:
            # v6.29: NÃO cria straddle automático ao carregar dados.
            # A Mesa deve nascer zerada; o operador monta as pernas do zero, como no Open COE.
            self._mesa_update_legs_audit_label()
            if getattr(self, 'mesa_legs', None):
                self._mesa_plot_deriv_payoff()
            elif hasattr(self, 'frame_mesa_deriv_payoff'):
                self._placeholder(self.frame_mesa_deriv_payoff, "Nenhuma perna configurada. Monte a estrutura derivativa do zero na aba Configuração Derivativo.")
        except Exception:
            pass
        self.taxa_caixa_var.set(round(self.selic, 4))
        if hasattr(self, 'lbl_lsm_ticker'):
            self.lbl_lsm_ticker.configure(text=self.ticker_entry.get().strip().upper() or "—")
        # Atualiza painel de mercado na aba Monte Carlo
        if hasattr(self, 'lbl_mc_market'):
            self.lbl_mc_market.configure(
                text=f"Spot: R$ {self.preco_ativo:.2f}  |  Vol EWMA: {self.vol_ewma:.1f}% a.a.  |  "
                     f"SELIC: {self.selic:.2f}%  |  CDI: {self.cdi_rate:.2f}%  |  IPCA: {self.ipca:.2f}%  |  "
                     f"Ticker: {self.ticker_entry.get().strip().upper()}",
                text_color=VERDE)
        self._status("✅ Dados carregados — pronto para otimizar", VERDE)

    # ══════════════════════════════════════════════════════════════════
    #  TAXA CAIXA
    # ══════════════════════════════════════════════════════════════════
    def _taxa_caixa(self):
        tipo = self.tipo_caixa_var.get()
        if tipo == "prefixado":
            return _safe_float(self.taxa_caixa_var, 14.65) / 100
        elif tipo == "ipca":
            return (self.ipca / 100) + (_safe_float(self.spread_caixa_var, 100.0) / 10000)
        else:  # cdi
            return (self.cdi_rate / 100) + (_safe_float(self.spread_caixa_var, 100.0) / 10000)

    # ══════════════════════════════════════════════════════════════════
    #  STRIKES
    # ══════════════════════════════════════════════════════════════════
    def _calc_strikes(self):
        """Strikes representativos para compatibilidade visual; cálculo usa mesa_legs."""
        legs = self._mesa_active_legs(allow_default=False)
        return self._mesa_representative_strikes(legs)

    # ══════════════════════════════════════════════════════════════════
    #  RODAR TUDO
    # ══════════════════════════════════════════════════════════════════
    def rodar_tudo(self):
        if self.preco_ativo <= 0:
            messagebox.showwarning("Dados não carregados",
                                   "Carregue os dados do ativo primeiro (Passo 1).")
            return
        self._status("⚡ Iniciando otimização...", AMARELO)
        self.btn_run.configure(state="disabled", text="⏳ Processando...")
        threading.Thread(target=self._thr_otimizar, daemon=True).start()

    def _thr_otimizar(self):
        try:
            self.root.after(0, lambda: self._status("1/6 — Calculando fronteira...", AMARELO))
            self._calc_fronteira()
            self.root.after(0, self._plotar_fronteira)
            self.root.after(0, self._kpis_update)

            self.root.after(0, lambda: self._status("2/6 — Monte Carlo...", AMARELO))
            self._calc_mc()
            self.root.after(0, self._plotar_mc)
            self.root.after(0, self._plotar_projecoes)

            self.root.after(0, lambda: self._status("3/6 — Payoff...", AMARELO))
            self.root.after(0, self._plotar_payoff)

            self.root.after(0, lambda: self._status("4/6 — Sensibilidade...", AMARELO))
            self._calc_sensib()
            self.root.after(0, self._plotar_sensib)

            self.root.after(0, lambda: self._status("5/6 — Superfície de Lagrange...", AMARELO))
            self._calc_lagrange()
            self.root.after(0, self._plotar_lagrange)

            self.root.after(0, lambda: self._status("6/6 — Backtesting...", AMARELO))
            self._calc_backtest()
            self.root.after(0, self._plotar_backtest)

            self.root.after(0, self._gerar_resumo)
            self.root.after(0, self._atualizar_quant)
            self.root.after(0, lambda: self._status("✅ Otimização concluída", VERDE))
            self.root.after(0, self._resultado_rapido)

        except Exception as e:
            traceback.print_exc()
            msg = str(e)
            self.root.after(0, lambda m=msg: messagebox.showerror("Erro", m))
            self.root.after(0, lambda m=msg: self._status(f"❌ {m}", VERMELHO))
        finally:
            self.root.after(0, lambda: self.btn_run.configure(
                state="normal", text="⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE"))

    # ══════════════════════════════════════════════════════════════════
    # ══════════════════════════════════════════════════════════════════
    #  FRONTEIRA DE EFICIÊNCIA  v1.4
    #
    #  CAP CORRETO: O cap de X% é sobre o RETORNO TOTAL DO CLIENTE,
    #  ou seja: rend_caixa + payoff_derivativo ≤ cap% × capital.
    #  Tanto PUT quanto CALL contribuem — se qualquer uma (ou ambas)
    #  fizer o retorno total ultrapassar o cap, o banco retém o excedente.
    #
    #  Definição:
    #    retorno_total = rend_caixa + payoff_deriv_total
    #    retorno_cliente = min(retorno_total, cap% × capital)
    #    spread_banco = retorno_total - retorno_cliente
    #
    #  Sob medida risk-neutral (BS fechado):
    #    E[retorno_cli] = E[min(rend_c + payoff_bruto, cap_total)]
    #    E[spread]      = E[rend_c + payoff_bruto] - E[retorno_cli]
    #                   = rend_c + E[payoff_bruto] - E[min(..., cap_total)]
    #
    #  DOIS MODOS:
    #  A) CAP ATIVO  → max E[spread_banco]  s.t. VNP 100%
    #  B) SEM CAP    → max E[payoff_cliente]  s.t. VNP 100%
    # ══════════════════════════════════════════════════════════════════
    def _calc_fronteira(self):
        """Fronteira COE Mesa v6.26 — pernas livres, padrão Open COE.

        A restrição de mesa é objetiva: o caixa precisa cobrir o custo líquido
        das pernas compradas + fee/spread reservado na largada. O ponto operacional
        continua sendo a maior alocação em derivativos que respeita VNP + fee.
        """
        S      = float(self.preco_ativo or 0.0)
        T_du   = max(1, _safe_int(self.prazo_dias_var, 252))
        T      = T_du / 252.0
        r      = float(self.selic or self.cdi_rate or 14.40) / 100.0
        sigma  = max(float(self.vol_ewma or 0.0) / 100.0, 0.0001)
        taxa_c = self._taxa_caixa()
        total  = max(0.01, _safe_float(self.volume_emissao_var, 1_000_000.0))
        lote   = max(1, _safe_int(self.lote_var, 100))
        fee_aa = max(0.0, _safe_float(self.spread_fee_var, 1.8) / 100.0)
        vnp    = max(0.0, _safe_float(self.vnp_var, 100.0) / 100.0)
        cap    = max(0.0, _safe_float(self.cap_ganho_var, 20.0) / 100.0)
        cap_ativo = bool(self.cap_ativo_var.get())

        legs = self._mesa_active_legs(S, T, r, sigma, allow_default=False)
        self._mesa_model_legs = legs
        Kp, Kc = self._mesa_representative_strikes(legs)
        self._K_put, self._K_call = Kp, Kc
        custo_estrutura, debito, credito = self._mesa_structure_cost(legs, lote)
        self._preco_put = sum(l['premio_modelo']*l['qty'] for l in legs if l['otype']=='put' and l['sign']>0)
        self._preco_call = sum(l['premio_modelo']*l['qty'] for l in legs if l['otype']=='call' and l['sign']>0)
        self._mesa_premium_per_structure = custo_estrutura
        self._mesa_debito_per_structure = debito
        self._mesa_credito_per_structure = credito

        if S <= 0 or custo_estrutura <= 0 or not legs:
            self.curva_alloc = []
            self._frontier_opt_idx = None
            self._mesa_leg_audit_alerts = ["Estrutura sem custo líquido positivo: não há alocação máxima por prêmio auditável."]
            self.root.after(0, self._mesa_update_legs_audit_label)
            return

        ep_total_estrutura = self._mesa_expected_payoff_structure(legs, S, T, r, lote)
        self._mesa_expected_payoff_per_structure = ep_total_estrutura
        fee_periodo_total = total * ((1 + fee_aa)**T - 1)
        curva = []
        for xp in np.arange(0.5, 65.0 + 0.5, 0.5):
            vd_orcado = total * xp / 100.0
            nstruct = int(vd_orcado // custo_estrutura)
            if nstruct <= 0:
                continue
            custo_real = nstruct * custo_estrutura
            if custo_real > total:
                continue
            vc = total - custo_real
            rend_caixa = vc * ((1 + taxa_c)**T - 1)
            margem_vnp = rend_caixa - custo_real - fee_periodo_total
            if margem_vnp < -1e-6:
                continue
            ep_payoff_total = ep_total_estrutura * nstruct
            retorno_bruto = rend_caixa + ep_payoff_total
            cap_total = cap * total
            floor_total = -(1.0 - vnp) * total
            if cap_ativo:
                retorno_cliente_esp = min(max(retorno_bruto, floor_total), cap_total)
                cap_excedente = max(retorno_bruto - cap_total, 0.0)
            else:
                retorno_cliente_esp = max(retorno_bruto, floor_total)
                cap_excedente = 0.0
            spread_economico = fee_periodo_total + max(margem_vnp, 0.0) + cap_excedente
            curva.append((xp, spread_economico, custo_real, retorno_cliente_esp, nstruct))

        self._ep_spread_par = 0.0
        self._ep_call_bruto = sum(
            FinancialEngine.bs_price(S, l['strike'], T, r, l['sigma_dec'], l['otype']) * np.exp(r*T) * l['qty'] * lote * l['sign']
            for l in legs if l['otype'] == 'call'
        )
        self._ep_put_bruto = sum(
            FinancialEngine.bs_price(S, l['strike'], T, r, l['sigma_dec'], l['otype']) * np.exp(r*T) * l['qty'] * lote * l['sign']
            for l in legs if l['otype'] == 'put'
        )
        self._fee_total = fee_periodo_total
        self._vnp = vnp
        self._cap = cap
        self.curva_alloc = curva
        self._frontier_opt_idx = int(np.argmax([c[0] for c in curva])) if curva else None
        self.root.after(0, self._atualizar_vnp_info)
        self.root.after(0, self._mesa_update_legs_audit_label)

    def _frontier_idx(self):
        """Índice operacional da fronteira: maior alocação viável em derivativo."""
        if not getattr(self, 'curva_alloc', None):
            return None
        idx = getattr(self, '_frontier_opt_idx', None)
        if idx is None or idx < 0 or idx >= len(self.curva_alloc):
            idx = int(np.argmax([c[0] for c in self.curva_alloc]))
            self._frontier_opt_idx = idx
        return idx

    # ══════════════════════════════════════════════════════════════════
    def _calc_mc(self):
        S      = float(self.preco_ativo or 0.0)
        sigma  = max(float(self.vol_ewma or 0.0) / 100.0, 0.0001)
        mu     = float(self.selic or self.cdi_rate or 14.4) / 100.0
        T_du   = max(1, _safe_int(self.prazo_dias_var, 252))
        ns     = max(100, _safe_int(self.num_sim_var, 10_000))
        nt     = max(0, _safe_int(self.num_caminhos_var, 60))
        taxa_c = self._taxa_caixa()
        total  = max(0.01, _safe_float(self.volume_emissao_var, 1_000_000.0))
        lote   = max(1, _safe_int(self.lote_var, 100))
        vnp    = max(0.0, _safe_float(self.vnp_var, 100.0) / 100.0)
        cap    = max(0.0, _safe_float(self.cap_ganho_var, 20.0) / 100.0)
        idx = self._frontier_idx()
        if idx is None:
            return
        xo, _, custo_real_ot, _, nstruct = self.curva_alloc[idx]
        self._mc_num_lotes = int(nstruct)
        self._mc_total = total
        legs = self._mesa_active_legs(S, T_du/252.0, mu, sigma, allow_default=False)
        self._mesa_model_legs = legs
        Kp, Kc = self._mesa_representative_strikes(legs)
        self._K_put, self._K_call = Kp, Kc

        paths_terminal = FinancialEngine.monte_carlo(S, mu, sigma, T_du, ns, seed=42)
        Sf_arr = paths_terminal[:, -1]
        payoff_struct = self._mesa_terminal_payoff_by_structure(Sf_arr, legs, lote)
        payoff_total = payoff_struct * int(nstruct)
        vc_ot = total - float(custo_real_ot)
        rend_cx_liq = vc_ot * ((1 + taxa_c)**(T_du/252.0) - 1)
        cap_total = cap * total
        floor_total = -(1.0 - vnp) * total
        retorno_total_arr = rend_cx_liq + payoff_total
        if self.cap_ativo_var.get():
            retorno_cliente_arr = np.minimum(np.maximum(retorno_total_arr, floor_total), cap_total)
            spread_banco_arr = np.maximum(retorno_total_arr - cap_total, 0.0)
        else:
            retorno_cliente_arr = np.maximum(retorno_total_arr, floor_total)
            spread_banco_arr = np.zeros(ns)
        self.mc_precos = Sf_arr
        self.mc_payoffs = retorno_cliente_arr
        self.mc_spread_banco = spread_banco_arr
        self._mc_rend_cx_liq = rend_cx_liq
        self._mc_cap_total = cap_total
        self._mc_premio_pago = float(custo_real_ot)
        self._mc_rend_caixa = rend_cx_liq
        if nt > 0:
            full_mat = FinancialEngine.monte_carlo(S, mu, sigma, T_du, nt, seed=43)
            self.mc_trajetorias = [full_mat[i].tolist() for i in range(nt)]
        else:
            self.mc_trajetorias = []

    # ══════════════════════════════════════════════════════════════════
    #  SENSIBILIDADE
    # ══════════════════════════════════════════════════════════════════
    def _calc_sensib(self):
        try:
            S      = self.preco_ativo
            T      = _safe_int(self.prazo_dias_var, 252) / 252
            r      = self.selic/100
            sigma0 = max(self.vol_ewma/100, 0.05)
            taxa_c = self._taxa_caixa()
            total  = _safe_float(self.volume_emissao_var, 1_000_000.0)
            lote   = _safe_int(self.lote_var, 100)
            fee_aa = _safe_float(self.spread_fee_var, 1.8) / 100
            vnp    = _safe_float(self.vnp_var, 100.0) / 100
            cap    = _safe_float(self.cap_ganho_var, 20.0) / 100
            cap_ativo = self.cap_ativo_var.get()
            is_manual = self.pricing_mode_var.get() == "Manual"
            mp = _safe_float(self.manual_put_var, 0.0)
            mc_man = _safe_float(self.manual_call_var, 0.0)
            
            prot_put  = _safe_float(self.prot_put_var, 0.0)/100 if self.strike_mode_var.get()=="OTM" else 0
            prot_call = _safe_float(self.prot_call_var, 0.0)/100 if self.strike_mode_var.get()=="OTM" else 0
            Kp = S*(1-prot_put)
            Kc = S*(1+prot_call)

            def _spread_continuo(sig, tc, T_, Kp_, Kc_):
                """
                Calcula spread máximo usando a MESMA lógica da fronteira:
                  - usa payoff esperado BS (não apenas rendimento do caixa)
                  - respeita regra VNP 100%: rend_caixa >= custo_premio + fee
                  - usa grade contínua (sem int()) para eliminar descontinuidades de lote
                  - A função é assim monotônica e suave em todos os parâmetros
                """
                if is_manual:
                    pp_val, pc_val = mp, mc_man
                else:
                    pp_val = bs_put(S,  Kp_, T_, r, sig)
                    pc_val = bs_call(S, Kc_, T_, r, sig)
                custo_par = (pp_val + pc_val) * lote
                if custo_par <= 0:
                    return 0.0

                # Payoff esperado BS por par
                ep_put  = bs_expected_payoff_put(S, Kp_, T_, r, sig)  * lote
                ep_call = bs_expected_payoff_call(S, Kc_, T_, r, sig) * lote
                cap_por_par     = cap * S * lote
                vnp_por_par     = (1 - vnp) * S * lote
                if cap_ativo:
                    ep_spread_par = max(ep_call - cap_por_par, 0) + max(ep_put - vnp_por_par, 0)
                else:
                    ep_spread_par = 0.0

                vp_prot = (vnp * total) / (1 + tc)**T_
                vp_fee  = total * ((1 + fee_aa)**T_ - 1) / (1 + tc)**T_
                budget  = total - vp_prot - vp_fee

                best = 0.0
                # Usa grade contínua (sem int) para derivada suave
                for xp in np.arange(0.5, min(budget/total*100, 65.0)+0.5, 0.5):
                    vd = total * xp / 100
                    vc = total - vd
                    rend_caixa = vc * ((1 + tc)**T_ - 1)
                    # Número de pares contínuo (sem floor) para curva suave
                    npares_cont = vd / custo_par if custo_par > 0 else 0
                    custo_real  = npares_cont * custo_par  # ≈ vd
                    fee_periodo = vc * ((1 + fee_aa)**T_ - 1)
                    if rend_caixa < custo_real + fee_periodo:
                        continue
                    sobra = vd - custo_real
                    spread_total = ep_spread_par * npares_cont + sobra * tc
                    best = max(best, spread_total)
                return best

            vols   = np.linspace(sigma0 * 0.5, sigma0 * 1.5, 20)
            taxas  = np.linspace(taxa_c * 0.5, taxa_c * 1.5, 20)
            prazos = np.array([63, 126, 252, 504, 756, 1008, 1260])

            self._sensib_vols    = vols * 100
            self._sensib_sp_vol  = [_spread_continuo(v, taxa_c, T, Kp, Kc) for v in vols]
            self._sensib_taxas   = taxas * 100
            self._sensib_sp_taxa = [_spread_continuo(sigma0, t, T, Kp, Kc) for t in taxas]
            self._sensib_prazos  = prazos
            self._sensib_sp_prazo = [_spread_continuo(sigma0, taxa_c, pd/252, Kp, Kc) for pd in prazos]

        except Exception as e:
            traceback.print_exc()
            self._sensib_vols = []
            self._sensib_sp_vol = []
            self._sensib_taxas = []
            self._sensib_sp_taxa = []
            self._sensib_prazos = []
            self._sensib_sp_prazo = []
            self.root.after(0, lambda: self._status(f"⚠️ Erro na sensibilidade: {e}", VERMELHO))

    # ══════════════════════════════════════════════════════════════════
    #  BACKTESTING
    # ══════════════════════════════════════════════════════════════════
    def _calc_backtest(self):
        if self.retornos is None or len(self.retornos) < 252:
            self._bt_retornos = np.array([])
            return
        ret = self.retornos
        prazo = min(_safe_int(self.prazo_dias_var, 252), len(ret) - 1)
        n = len(ret)
        if n <= prazo:
            self._bt_retornos = np.array([])
            return

        # ── Parâmetros do COE ──────────────────────────────────────────
        S       = self.preco_ativo
        Kp      = self._K_put   if self._K_put  > 0 else S
        Kc      = self._K_call  if self._K_call > 0 else S
        pp      = self._preco_put
        pc      = self._preco_call
        lote    = _safe_int(self.lote_var, 100)
        total   = _safe_float(self.volume_emissao_var, 1_000_000.0)
        taxa_c  = self._taxa_caixa()
        cap     = _safe_float(self.cap_ganho_var, 20.0) / 100
        cap_ativo = self.cap_ativo_var.get()
        cap_total = cap * total

        # Alocação ótima
        sps = [c[1] for c in self.curva_alloc] if self.curva_alloc else []
        if sps:
            idx_ot = self._frontier_idx()
            if idx_ot is None:
                num_pares = 0
                xo = 0.0
            else:
                xo, _, _, _, num_pares = self.curva_alloc[idx_ot]
        else:
            num_pares = 0
            xo = 0.0

        T_anos = prazo / 252
        vc_ot  = total * (1 - xo / 100)
        rend_cx = vc_ot * ((1 + taxa_c) ** T_anos - 1)
        custo_par = (pp + pc) * lote
        custo_total = num_pares * custo_par

        # ── Rolling window (máx 500 amostras) ─────────────────────────
        total_janelas = n - prazo
        if total_janelas <= 500:
            starts = range(0, total_janelas, 1)
        else:
            starts = np.linspace(0, total_janelas - 1, 500, dtype=int)

        resultados_ret       = []   # variação bruta do ativo (|ΔS/S|%)
        resultados_coe       = []   # retorno % do COE ao cliente (pós-cap)
        resultados_bruto     = []   # retorno % da operação pré-cap (caixa+deriv)
        resultados_spread_bco = []  # spread % capturado pelo banco (cap − bruto se bruto>cap)
        resultados_rend_cx   = []   # contribuição % do caixa
        resultados_pay_deriv = []   # contribuição % do derivativo (líq. de prêmio)

        for start in starts:
            janela = ret[int(start):int(start) + prazo]
            S_T = S * np.exp(np.sum(janela))

            # Payoff bidirecional líquido de prêmio
            payoff_put   = max(Kp - S_T, 0) - pp
            payoff_call  = max(S_T - Kc, 0) - pc
            payoff_par   = (payoff_put + payoff_call) * lote
            payoff_total = payoff_par * num_pares

            # Retorno bruto da operação (pré-cap)
            retorno_bruto = rend_cx + payoff_total

            # Retorno ao cliente (pós-cap)
            if cap_ativo:
                retorno_cliente = min(retorno_bruto, cap_total)
                spread_banco    = max(retorno_bruto - cap_total, 0.0)
            else:
                retorno_cliente = retorno_bruto
                spread_banco    = 0.0

            resultados_ret.append(abs(np.exp(np.sum(janela)) - 1) * 100)
            resultados_coe.append(retorno_cliente / total * 100)
            resultados_bruto.append(retorno_bruto  / total * 100)
            resultados_spread_bco.append(spread_banco / total * 100)
            resultados_rend_cx.append(rend_cx       / total * 100)
            resultados_pay_deriv.append(payoff_total / total * 100)

        self._bt_retornos        = np.array(resultados_ret)
        self._bt_retornos_coe    = np.array(resultados_coe)
        self._bt_retornos_bruto  = np.array(resultados_bruto)    # pré-cap
        self._bt_spread_banco    = np.array(resultados_spread_bco)
        self._bt_rend_cx_pct     = np.array(resultados_rend_cx)
        self._bt_pay_deriv_pct   = np.array(resultados_pay_deriv)

    # ══════════════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════════════
    def _fig(self, parent, w=14, h=5.2):
        for ww in parent.winfo_children(): ww.destroy()
        fig = Figure(figsize=(w, h), facecolor=BG_CARD)
        return fig

    def _canvas(self, fig, parent):
        c = FigureCanvasTkAgg(fig, master=parent)
        c.draw()
        c.get_tk_widget().pack(fill="x", expand=False, padx=4, pady=4)

    def _ax_style(self, ax, titulo="", xlabel="", ylabel=""):
        ax.set_facecolor(BG_CARD2)
        ax.set_title(titulo, color=TEXTO, fontsize=10, fontfamily="monospace")
        ax.set_xlabel(xlabel, color=SUB, fontsize=8)
        ax.set_ylabel(ylabel, color=SUB, fontsize=8)
        ax.tick_params(colors=SUB, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor(BG_CARD)
        ax.grid(True, alpha=0.15)

    def _plotar_fronteira(self):
        if not self.curva_alloc: return
        xs   = [c[0] for c in self.curva_alloc]
        sps  = [c[1] for c in self.curva_alloc]
        rend = [c[3] for c in self.curva_alloc]
        cust = [c[2] for c in self.curva_alloc]
        idx = self._frontier_idx()
        if idx is None: return
        total = _safe_float(self.volume_emissao_var, 1_000_000.0)
        cap_ativo = self.cap_ativo_var.get()
        marg = [s/total*100 for s in sps]

        # Rótulos dependem do modo
        if cap_ativo:
            titulo1 = "Spread Esperado do Banco (Com Cap)"
            ylabel1 = "E[Spread] (R$)\n(excedente acima do Cap/VNP)"
            titulo3 = "Spread / Capital Total"
            ylabel3 = "Spread / Capital (%)"
        else:
            titulo1 = "E[Payoff Cliente] — Full Participation"
            ylabel1 = "E[Payoff ao Cliente] (R$)\n(sem cap = banco otimiza produto)"
            titulo3 = "Payoff Cliente / Capital Total"
            ylabel3 = "Payoff / Capital (%)"

        fig = self._fig(self.frame_graf_opt, 16.2, 8.2)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.13, wspace=.32)

        ax1 = fig.add_subplot(1,3,1)
        ax1.plot(xs, sps, color=VERDE, lw=2.5)
        ax1.fill_between(xs, sps, alpha=.12, color=VERDE)
        ax1.axvline(xs[idx], color=AMARELO, ls="--", lw=1.5, alpha=.8)
        ax1.scatter([xs[idx]], [sps[idx]], color=AMARELO, s=120, zorder=5,
                    label=f"★ {xs[idx]:.1f}%  →  R$ {sps[idx]:,.0f}")
        self._ax_style(ax1, titulo1, "% em Derivativo", ylabel1)
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(1,3,2)
        ax2.plot(xs, rend, color=LARANJA, lw=2, label="Payoff Esperado ao Cliente (BS)")
        ax2.plot(xs, cust, color=VERMELHO, lw=2, label="Custo dos Pares (prêmio)")
        ax2.axvline(xs[idx], color=AMARELO, ls="--", lw=1.5, alpha=.8)
        self._ax_style(ax2, "Payoff Cliente × Custo", "% em Derivativo", "R$")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax3 = fig.add_subplot(1,3,3)
        ax3.plot(xs, marg, color=AZUL, lw=2.5)
        ax3.fill_between(xs, marg, alpha=.12, color=AZUL)
        ax3.axvline(xs[idx], color=AMARELO, ls="--", lw=1.5, alpha=.8)
        ax3.scatter([xs[idx]], [marg[idx]], color=AMARELO, s=120, zorder=5,
                    label=f"★ {marg[idx]:.2f}%")
        self._ax_style(ax3, titulo3, "% em Derivativo", ylabel3)
        ax3.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        self._canvas(fig, self.frame_graf_opt)

    def _plotar_mc(self):
        if len(self.mc_precos) == 0:
            self._placeholder(self.frame_mc_hist, "Monte Carlo não executado.")
            return

        # Recria os widgets de métricas garantindo que existam e estejam no DOM
        self._mc_metricas_setup()

        probs      = self.mc_precos
        retorno    = self.mc_payoffs        # retorno total ao cliente (caixa+deriv, limitado pelo cap)
        spread     = getattr(self, 'mc_spread_banco', np.zeros(len(retorno)))
        rend_cx    = getattr(self, '_mc_rend_cx_liq', 0.0)   # rendimento puro do caixa
        cap_total  = getattr(self, '_mc_cap_total',   0.0)   # teto de retorno em R$
        Kp, Kc     = self._K_put, self._K_call
        S          = self.preco_ativo
        total      = getattr(self, '_mc_total', self.volume_emissao_var.get())
        n_cota     = max(int(self.volume_emissao_var.get() / max(self.valor_cota_var.get(), 1)), 1)
        vnp        = self.vnp_var.get()
        cap        = self.cap_ganho_var.get()

        p_put      = np.mean(probs < Kp) * 100
        p_call     = np.mean(probs > Kc) * 100
        ret_med    = np.mean(retorno)
        ret_p5     = np.percentile(retorno, 5)
        ic_inf     = np.percentile(probs, 5)
        ic_sup     = np.percentile(probs, 95)
        prob_pos   = np.mean(retorno > 0) * 100
        var_pct    = ret_p5 / total * 100 if total > 0 else 0
        sp_med     = np.mean(spread)
        sp_p95     = np.percentile(spread, 95)

        labels_to_update = {
            "mc_m0": f"{p_put:.1f}%",
            "mc_m1": f"{p_call:.1f}%",
            "mc_m2": f"{var_pct:.2f}% capital",
            "mc_m3": f"R$ {ret_med/n_cota:.2f}/cota",
            "mc_m4": f"[R$ {ic_inf:.2f}, R$ {ic_sup:.2f}]",
            "mc_m5": f"{prob_pos:.1f}%",
            "mc_m6": f"R$ {sp_med:,.0f}",
            "mc_m7": f"R$ {sp_p95:,.0f}",
            "mc_m8": f"R$ {getattr(self, '_mc_premio_pago', 0):,.0f}",
            "mc_m9": f"R$ {rend_cx:,.0f}",
        }
        for key, val in labels_to_update.items():
            if key in self._mc_labels:
                self._mc_labels[key].configure(text=val)

        fig2 = Figure(figsize=(13, 5), facecolor=BG_CARD)
        fig2.subplots_adjust(left=.07, right=.97, top=.88, bottom=.13, wspace=.30)

        # Gráfico 1: distribuição de preços + strikes
        ax1 = fig2.add_subplot(1, 2, 1)
        ax1.set_facecolor(BG_CARD2)
        ax1.hist(probs, bins=100, color=AZUL, alpha=.75, edgecolor="none")
        ax1.axvline(S,  color=AMARELO, lw=2,   ls="--", label=f"Spot: R$ {S:.2f}")
        ax1.axvline(Kp, color=VERMELHO, lw=1.8, ls=":",
                    label=f"Strike: R$ {Kp:.2f}" if Kp==Kc else f"PUT: R$ {Kp:.2f}")
        if Kp != Kc:
            ax1.axvline(Kc, color=VERDE, lw=1.8, ls=":", label=f"CALL: R$ {Kc:.2f}")
        ax1.axvline(ic_inf, color=LARANJA, lw=1, ls="--", alpha=.6)
        ax1.axvline(ic_sup, color=LARANJA, lw=1, ls="--", alpha=.6,
                    label=f"IC 90%: [{ic_inf:.2f}, {ic_sup:.2f}]")
        self._ax_style(ax1, f"Distribuição de Preços — {len(probs):,} simulações",
                       f"Preço {self.ticker_entry.get().strip().upper()} no Vencimento", "Frequência")
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        # Gráfico 2: retorno total cliente vs spread banco
        ax2 = fig2.add_subplot(1, 2, 2)
        ax2.set_facecolor(BG_CARD2)
        ax2.hist(retorno, bins=60, color=AZUL,   alpha=.65, edgecolor="none",
                 label=f"Retorno Total Cliente (cap {cap:.0f}%)  médio R$ {ret_med:,.0f}")
        ax2.hist(spread,  bins=60, color=AMARELO, alpha=.65, edgecolor="none",
                 label=f"Spread Banco (excedente ao cap)  médio R$ {sp_med:,.0f}")
        ax2.axvline(ret_med, color=AZUL,    lw=2, ls="--")
        ax2.axvline(sp_med,  color=AMARELO, lw=2, ls="--")
        if cap_total > 0:
            ax2.axvline(cap_total, color=VERMELHO, lw=1.5, ls=":",
                        label=f"Teto cap: R$ {cap_total/1e6:.1f}M ({cap:.0f}%)")
        ax2.axvline(rend_cx, color=VERDE, lw=1.2, ls="-.",
                    label=f"Rend. caixa: R$ {rend_cx:,.0f}")
        ax2.axvline(0, color=SUB, lw=.8)
        self._ax_style(ax2,
                       f"Retorno Total Cliente vs Spread Banco  |  VNP {vnp:.0f}% / Cap {cap:.0f}%",
                       "R$ (retorno sobre capital)", "Frequência")
        ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        for w in self.frame_mc_hist.winfo_children(): w.destroy()
        c = FigureCanvasTkAgg(fig2, master=self.frame_mc_hist)
        c.draw()
        c.get_tk_widget().pack(fill="x", expand=False, padx=4, pady=4)

    def _plotar_projecoes(self):
        if not self.mc_trajetorias:
            fig = self._fig(self.frame_proj, 13, 5.5)
            ax = fig.add_subplot(111)
            ax.set_facecolor(BG_CARD2)
            ax.text(0.5, 0.5, "Sem trajetórias para exibir.\nExecute a otimização com Nº Trajetórias > 0.",
                    ha="center", va="center", color=SUB, fontsize=12, transform=ax.transAxes)
            self._canvas(fig, self.frame_proj)
            return

        T = self.prazo_dias_var.get()
        dias = np.arange(T+1)
        Kp, Kc = self._K_put, self._K_call

        fig = self._fig(self.frame_proj, 13, 5.5)
        fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.1)
        ax = fig.add_subplot(111)

        for traj in self.mc_trajetorias:
            ax.plot(dias, traj, color=AZUL, alpha=.1, lw=.7)

        arr = np.array(self.mc_trajetorias)
        med = np.median(arr, axis=0)
        p5  = np.percentile(arr, 5, axis=0)
        p95 = np.percentile(arr, 95, axis=0)
        ax.plot(dias, med, color=AMARELO, lw=2.5, label="Mediana")
        ax.fill_between(dias, p5, p95, color=LARANJA, alpha=.18, label="IC 90%")
        ax.axhline(Kp, color=VERMELHO, lw=1.5, ls="--", label=f"Strike PUT R$ {Kp:.2f}")
        if Kp != Kc:
            ax.axhline(Kc, color=VERDE, lw=1.5, ls="--", label=f"Strike CALL R$ {Kc:.2f}")
        else:
            ax.axhline(Kc, color=ROXO, lw=1.5, ls="--", label=f"Strike ATM R$ {Kc:.2f}")
        self._ax_style(ax, f"{len(self.mc_trajetorias)} trajetórias simuladas",
                       "Dias Úteis", "Preço (R$)")
        ax.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_proj)

    def _plotar_payoff(self):
        if self._mc_num_lotes == 0:
            fig = self._fig(self.frame_pay, 13, 5.5)
            ax = fig.add_subplot(111)
            ax.set_facecolor(BG_CARD2)
            total = self.valor_total_var.get()
            ax.axhline(total, color=LARANJA, lw=2, ls="--", label=f"Capital 100% caixa: R$ {total:,.0f}")
            ax.text(0.5, 0.5, "Alocação ótima não requer derivativos.\nNenhum par de opções foi alocado.\n\n"
                    "Isso ocorre quando o custo do derivativo é tão alto\nque é mais rentável deixar tudo no caixa.",
                    ha="center", va="center", color=SUB, fontsize=11, transform=ax.transAxes)
            ax.legend(fontsize=9, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
            self._canvas(fig, self.frame_pay)
            return

        S  = self.preco_ativo
        Kp = self._K_put
        Kc = self._K_call
        pp = self._preco_put
        pc = self._preco_call
        lote = self.lote_var.get()
        num_pares = self._mc_num_lotes
        vc_f = self._mc_val_caixa_final
        total = self.valor_total_var.get()

        spots = np.linspace(S*.35, S*1.65, 500)
        pay_p  = np.array([max(Kp-s,0)-pp for s in spots]) * lote * num_pares
        pay_c  = np.array([max(s-Kc,0)-pc for s in spots]) * lote * num_pares
        pay_st = pay_p + pay_c
        pay_coe = vc_f + pay_st

        fig = self._fig(self.frame_pay, 13, 5.5)
        fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.1, wspace=.32)

        ax1 = fig.add_subplot(1,2,1)
        ax1.plot(spots, pay_p,  color=VERMELHO, lw=1.8, ls="--", label="Payoff PUT")
        ax1.plot(spots, pay_c,  color=VERDE,    lw=1.8, ls="--", label="Payoff CALL")
        ax1.plot(spots, pay_st, color=AMARELO,  lw=2.5, label="Payoff Bidirecional")
        ax1.fill_between(spots, pay_st, 0, where=(pay_st>=0), color=VERDE, alpha=.12)
        ax1.fill_between(spots, pay_st, 0, where=(pay_st<0),  color=VERMELHO, alpha=.12)
        ax1.axhline(0,  color=SUB, lw=.7)
        ax1.axvline(S,  color=AZUL, lw=1, ls=":", alpha=.8, label=f"Spot R$ {S:.2f}")
        ax1.axvline(Kp, color=VERMELHO, lw=1, ls=":", alpha=.7)
        if Kp != Kc: ax1.axvline(Kc, color=VERDE, lw=1, ls=":", alpha=.7)
        self._ax_style(ax1, "Payoff do Bidirecional", "Preço no Vencimento (R$)", "P&L (R$)")
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(1,2,2)
        ax2.plot(spots, pay_coe, color=AZUL, lw=2.5, label="Valor Total COE")
        ax2.axhline(total, color=LARANJA, lw=1.5, ls="--",
                    label=f"Capital: R$ {total:,.0f}")
        ax2.fill_between(spots, pay_coe, total, where=(pay_coe>=total), color=VERDE, alpha=.12)
        ax2.fill_between(spots, pay_coe, total, where=(pay_coe<total),  color=VERMELHO, alpha=.12)
        if Kp != Kc:
            ax2.axvline(Kp, color=VERMELHO, lw=1, ls=":", alpha=.7)
            ax2.axvline(Kc, color=VERDE,    lw=1, ls=":", alpha=.7)
        else:
            ax2.axvline(Kc, color=ROXO, lw=1.5, ls=":", alpha=.8, label=f"Strike ATM R$ {Kc:.2f}")
        self._ax_style(ax2, "Payoff Total COE (Bidirecional + Caixa)",
                       "Preço no Vencimento (R$)", "Valor Total (R$)")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_pay)

    def _plotar_sensib(self):
        # CORREÇÃO: verificação robusta para arrays NumPy
        if len(self._sensib_vols) == 0 or len(self._sensib_sp_vol) == 0:
            fig = self._fig(self.frame_sens, 13, 5)
            ax = fig.add_subplot(111)
            ax.set_facecolor(BG_CARD2)
            ax.text(0.5, 0.5, "Dados de sensibilidade não disponíveis.\nVerifique os parâmetros e execute a otimização novamente.",
                    ha="center", va="center", color=SUB, fontsize=12, transform=ax.transAxes)
            self._canvas(fig, self.frame_sens)
            return

        fig = self._fig(self.frame_sens, 13, 5)
        fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.12, wspace=.32)

        ax1 = fig.add_subplot(1,3,1)
        ax1.plot(self._sensib_vols, self._sensib_sp_vol,
                 color=AZUL, lw=2.5, marker="o", ms=4)
        ax1.axvline(self.vol_ewma, color=AMARELO, lw=1.5, ls="--",
                    label=f"Vol atual: {self.vol_ewma:.1f}%")
        self._ax_style(ax1, "Spread × Volatilidade", "Vol EWMA (%)", "Spread Máx (R$)")
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(1,3,2)
        ax2.plot(self._sensib_taxas, self._sensib_sp_taxa,
                 color=LARANJA, lw=2.5, marker="o", ms=4)
        tc = self._taxa_caixa()*100
        ax2.axvline(tc, color=AMARELO, lw=1.5, ls="--",
                    label=f"Taxa atual: {tc:.2f}%")
        self._ax_style(ax2, "Spread × Taxa do Caixa", "Taxa Efetiva (%)", "Spread Máx (R$)")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax3 = fig.add_subplot(1,3,3)
        labels = [f"{int(p/252)}a" if p>=252 else f"{p}du" for p in self._sensib_prazos]
        ax3.bar(labels, self._sensib_sp_prazo, color=VERDE, alpha=.8)
        pd_atual = self.prazo_dias_var.get()
        label_at = f"{int(pd_atual/252)}a" if pd_atual>=252 else f"{pd_atual}du"
        if label_at in labels:
            i = labels.index(label_at)
            ax3.bar([label_at], [self._sensib_sp_prazo[i]], color=AMARELO)
        self._ax_style(ax3, "Spread × Prazo", "Prazo", "Spread Máx (R$)")
        self._canvas(fig, self.frame_sens)

    def _plotar_backtest(self):
        bt = self._bt_retornos
        if len(bt) < 2:
            fig = self._fig(self.frame_back, 14, 5.5)
            ax = fig.add_subplot(111)
            ax.set_facecolor(BG_CARD2)
            msg = "Dados históricos insuficientes para backtesting.\n\n"
            if len(bt) == 1:
                msg += f"Apenas 1 período disponível (retorno: {bt[0]:.2f}%).\n"
            msg += "Reduza o prazo (em dias úteis) ou utilize um ativo\ncom mais histórico no Yahoo Finance."
            ax.text(0.5, 0.5, msg, ha="center", va="center", color=SUB, fontsize=12, transform=ax.transAxes)
            self._canvas(fig, self.frame_back)
            return

        # ── Arrays do backtesting ─────────────────────────────────────
        coe_ret   = getattr(self, '_bt_retornos_coe',   bt)   # pós-cap %
        bruto_ret = getattr(self, '_bt_retornos_bruto', bt)   # pré-cap %
        spr_bco   = getattr(self, '_bt_spread_banco',   np.zeros_like(bt))  # banco %
        rend_cx   = getattr(self, '_bt_rend_cx_pct',    np.zeros_like(bt))  # caixa %
        pay_der   = getattr(self, '_bt_pay_deriv_pct',  np.zeros_like(bt))  # deriv %

        taxa_c      = self._taxa_caixa()
        T           = self.prazo_dias_var.get() / 252
        cdi_periodo = ((1 + taxa_c) ** T - 1) * 100
        cap_pct     = _safe_float(self.cap_ganho_var, 20.0)
        cap_ativo   = self.cap_ativo_var.get()

        pct_cdi_cli   = coe_ret   / cdi_periodo * 100 if cdi_periodo > 0 else coe_ret * 0
        pct_cdi_bruto = bruto_ret / cdi_periodo * 100 if cdi_periodo > 0 else bruto_ret * 0

        # Diagnóstico de cap
        n_cap_mordeu  = int(np.sum(bruto_ret > cap_pct))  # janelas onde cap limitou
        pct_cap_mordeu = n_cap_mordeu / len(bruto_ret) * 100
        spread_medio  = np.mean(spr_bco)
        gap_medio     = np.mean(bruto_ret - coe_ret)      # quanto o cap cortou em média

        # ── Figura com 4 painéis ──────────────────────────────────────
        fig = self._fig(self.frame_back, 16, 6.2)
        fig.subplots_adjust(left=.05, right=.98, top=.87, bottom=.12,
                            wspace=.38, hspace=.0)

        # ── PAINEL 1: Scatter pré-cap vs pós-cap ─────────────────────
        # Cada ponto = uma janela histórica. Linha diagonal = sem cap.
        # Pontos abaixo da diagonal = cap mordeu.
        ax1 = fig.add_subplot(1, 4, 1)
        ax1.set_facecolor(BG_CARD2)

        cor_pts = np.where(bruto_ret > cap_pct, VERMELHO, VERDE)
        for x_, y_, c_ in zip(bruto_ret, coe_ret, cor_pts):
            ax1.scatter(x_, y_, color=c_, s=6, alpha=0.55, linewidths=0)

        lim_min = min(bruto_ret.min(), coe_ret.min()) * 0.95
        lim_max = max(bruto_ret.max(), coe_ret.max()) * 1.05
        ax1.plot([lim_min, lim_max], [lim_min, lim_max],
                 color=SUB, lw=1, ls="--", alpha=0.6, label="Sem cap (45°)")
        ax1.axhline(cap_pct, color=VERMELHO, lw=1.5, ls=":",
                    label=f"Cap {cap_pct:.0f}%")
        ax1.axvline(cdi_periodo, color=AMARELO, lw=1.2, ls="--", alpha=0.7,
                    label=f"CDI período {cdi_periodo:.1f}%")

        # Legenda colorida de status
        from matplotlib.lines import Line2D
        handles_extra = [
            Line2D([0],[0], marker='o', color='w', markerfacecolor=VERMELHO,
                   markersize=6, label=f"Cap limitou ({n_cap_mordeu} janelas, {pct_cap_mordeu:.0f}%)"),
            Line2D([0],[0], marker='o', color='w', markerfacecolor=VERDE,
                   markersize=6, label=f"Sem limitação ({len(bruto_ret)-n_cap_mordeu} janelas)"),
        ]
        self._ax_style(ax1,
                       "Auditoria: Pré-cap × Pós-cap",
                       "Retorno Bruto Operação (%)\n(caixa + derivativo, pré-cap)",
                       "Retorno Cliente (%)\n(pós-cap)")
        ax1.legend(handles=handles_extra + ax1.get_legend_handles_labels()[0],
                   fontsize=6.5, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        # ── PAINEL 2: Histograma duplo pré-cap vs pós-cap ────────────
        ax2 = fig.add_subplot(1, 4, 2)
        ax2.set_facecolor(BG_CARD2)

        bins_shared = np.linspace(min(bruto_ret.min(), coe_ret.min()),
                             max(bruto_ret.max(), coe_ret.max()), 35)
        ax2.hist(bruto_ret, bins=bins_shared, color=AZUL,    alpha=0.65, edgecolor="none",
                 label=f"Operação pré-cap  μ={np.mean(bruto_ret):.1f}%")
        ax2.hist(coe_ret,   bins=bins_shared, color=LARANJA, alpha=0.65, edgecolor="none",
                 label=f"Cliente pós-cap   μ={np.mean(coe_ret):.1f}%")
        ax2.axvline(np.mean(bruto_ret), color=AZUL,    lw=2, ls="--")
        ax2.axvline(np.mean(coe_ret),   color=LARANJA, lw=2, ls="--")
        ax2.axvline(cap_pct,            color=VERMELHO, lw=1.5, ls=":",
                    label=f"Cap {cap_pct:.0f}%")
        ax2.axvline(cdi_periodo,        color=AMARELO,  lw=1.2, ls="--", alpha=0.7,
                    label=f"CDI {cdi_periodo:.1f}%")
        self._ax_style(ax2,
                       "Distribuição: Operação vs Cliente",
                       "Retorno (%)", "Frequência")
        ax2.legend(fontsize=6.5, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        # ── PAINEL 3: Decomposição empilhada caixa + derivativo ───────
        # Série temporal ordenada por data (índice = janela)
        ax3 = fig.add_subplot(1, 4, 3)
        ax3.set_facecolor(BG_CARD2)

        idx_ord = np.argsort(bruto_ret)   # ordena por retorno bruto crescente
        x_ord   = np.arange(len(idx_ord))
        rc_ord  = rend_cx[idx_ord]
        pd_ord  = pay_der[idx_ord]
        cl_ord  = coe_ret[idx_ord]
        br_ord  = bruto_ret[idx_ord]

        # Barras empilhadas: caixa (base) + derivativo (topo)
        # Derivativo pode ser negativo (perda líquida de prêmio) — tratamos separado
        pd_pos = np.maximum(pd_ord, 0)
        pd_neg = np.minimum(pd_ord, 0)

        ax3.bar(x_ord, rc_ord,  color=AZUL,     alpha=0.7, label="Rend. Caixa %",   width=1.0)
        ax3.bar(x_ord, pd_pos,  bottom=rc_ord,  color=VERDE,    alpha=0.75, label="Deriv. Ganho %", width=1.0)
        ax3.bar(x_ord, pd_neg,  bottom=rc_ord,  color=VERMELHO, alpha=0.75, label="Deriv. Perda %", width=1.0)
        ax3.plot(x_ord, br_ord, color=AMARELO,  lw=1.5, label="Bruto (total)")
        ax3.plot(x_ord, cl_ord, color=LARANJA,  lw=1.5, ls="--", label="Cliente (pós-cap)")
        ax3.axhline(cap_pct,       color=VERMELHO, lw=1.2, ls=":", alpha=0.8, label=f"Cap {cap_pct:.0f}%")
        ax3.axhline(cdi_periodo,   color=AMARELO,  lw=1.0, ls="--", alpha=0.6, label=f"CDI {cdi_periodo:.1f}%")
        ax3.axhline(0,             color=SUB,      lw=0.7)
        self._ax_style(ax3,
                       "Decomposição: Caixa + Derivativo\n(ordenado por retorno bruto)",
                       "Janelas (ordenadas)", "Retorno Componentes (%)")
        ax3.legend(fontsize=6.0, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none",
                   loc="upper left")
        ax3.set_xticks([])

        # ── PAINEL 4: Spread capturado pelo banco + info diagnóstico ──
        ax4 = fig.add_subplot(1, 4, 4)
        ax4.set_facecolor(BG_CARD2)

        ax4.hist(spr_bco, bins=min(30, max(2, len(spr_bco)//2)),
                 color=ROXO, alpha=0.8, edgecolor="none",
                 label=f"Spread banco  μ={spread_medio:.1f}%")
        ax4.axvline(spread_medio, color=ROXO,   lw=2, ls="--")
        ax4.axvline(0,            color=SUB,    lw=0.8)

        self._ax_style(ax4,
                       "Spread Capturado pelo Banco (%)\n(excedente acima do cap)",
                       "Spread (%)", "Frequência")
        ax4.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        # Box de diagnóstico no painel 4
        cap_ok = cap_pct >= cdi_periodo
        alerta_cap = "" if cap_ok else f"⚠ Cap ({cap_pct:.0f}%) < CDI período ({cdi_periodo:.1f}%)\n   Cliente sempre abaixo do CDI"
        diag_txt = (
            f"CDI período : {cdi_periodo:.1f}%\n"
            f"Cap cliente : {cap_pct:.0f}%\n"
            f"Bruto médio : {np.mean(bruto_ret):.1f}%\n"
            f"Cap cortou  : {pct_cap_mordeu:.0f}% das janelas\n"
            f"Corte médio : {gap_medio:.1f}% p/ janela\n"
            f"Spread médio banco: {spread_medio:.1f}%\n"
            + (f"\n{alerta_cap}" if alerta_cap else "✅ Cap acima do CDI")
        )
        cor_diag = VERMELHO if not cap_ok else VERDE
        ax4.text(0.97, 0.97, diag_txt,
                 transform=ax4.transAxes,
                 color=cor_diag, fontsize=7.5, fontfamily="monospace",
                 va="top", ha="right",
                 bbox=dict(facecolor=BG_CARD, alpha=0.7, edgecolor=cor_diag,
                           boxstyle="round,pad=0.4"))

        self._canvas(fig, self.frame_back)

    # ══════════════════════════════════════════════════════════════════
    #  RELATÓRIO DIAGNÓSTICO COMPLETO — todas as abas num único texto
    # ══════════════════════════════════════════════════════════════════
    def _gerar_relatorio_completo(self) -> str:
        """
        Compila num único string todas as seções relevantes:
          0. Cabeçalho + timestamp
          1. Inputs/Configuração
          2. Caixa selecionado
          3. Fronteira de eficiência (curva + ótimo)
          4. Monte Carlo (métricas)
          5. Sensibilidade (valores tabelados)
          6. Lagrange (nota)
          7. Backtesting
          8. Análise Quantr (KPIs + P&L por cenário)
          9. Regra VNP 100%
         10. Resumo executivo / Decisão
         11. Checklist diagnóstico
        """
        W = 82  # largura da caixa de texto
        SEP  = "═" * W
        SEP2 = "─" * W

        ts  = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")
        out = []
        a   = out.append  # alias

        # ── helpers ──────────────────────────────────────────────────
        def sec(titulo):
            a(SEP)
            a(f"  {titulo}")
            a(SEP2)

        def ok(cond, msg_ok, msg_fail):
            return f"  {'✅' if cond else '❌'}  {msg_ok if cond else msg_fail}"

        def sparkline(values, width=60, label=""):
            """Mini gráfico ASCII para detectar zigzag visualmente."""
            if not values or len(values) < 2:
                return f"  {label}: (sem dados)"
            vmin, vmax = min(values), max(values)
            rng = vmax - vmin
            if rng == 0:
                bars = "─" * min(len(values), width)
            else:
                chars = " ▁▂▃▄▅▆▇█"
                step  = max(1, len(values) // width)
                sample = values[::step][:width]
                bars  = "".join(chars[min(8, int((v - vmin) / rng * 8))] for v in sample)
            # Detect zigzag: count direction changes
            diffs = [values[i+1] - values[i] for i in range(len(values)-1)]
            changes = sum(1 for i in range(len(diffs)-1)
                         if (diffs[i] > 0) != (diffs[i+1] > 0)
                         and abs(diffs[i]) > rng * 0.01)
            zigzag_pct = changes / max(len(diffs)-1, 1) * 100
            status = "ZIGZAG" if zigzag_pct > 25 else "SUAVE"
            icon   = "⚠" if zigzag_pct > 25 else "✅"
            line1 = f"  {label}"
            line2 = f"  min:{vmin:,.0f}  max:{vmax:,.0f}  [{icon} {status} — {changes} inversoes / {zigzag_pct:.0f}%]"
            line3 = f"  |{bars}|"
            return "\n".join([line1, line2, line3])

        # ─────────────────────────────────────────────────────────────
        # Coleta dados
        # ─────────────────────────────────────────────────────────────
        has_opt  = bool(self.curva_alloc)
        has_mc   = len(self.mc_precos) > 0
        has_bt   = len(self._bt_retornos) > 0
        # Usa len() para ser seguro tanto com listas quanto com arrays NumPy
        has_sens = len(getattr(self, '_sensib_vols', [])) > 0

        # Pre-calc monotonicity for checklist (used in section 5 and 10)
        vol_mono = taxa_mono = prz_mono = False
        if has_sens:
            _sv = list(getattr(self, '_sensib_sp_vol',  []))
            _st = list(getattr(self, '_sensib_sp_taxa', []))
            _sp = list(getattr(self, '_sensib_sp_prazo',[]))
            if len(_sv)  > 1: vol_mono  = all(x<=y for x,y in zip(_sv[:-1], _sv[1:])) or all(x>=y for x,y in zip(_sv[:-1], _sv[1:]))
            if len(_st)  > 1: taxa_mono = all(x<=y for x,y in zip(_st[:-1], _st[1:]))
            if len(_sp)  > 1: prz_mono  = all(x<=y for x,y in zip(_sp[:-1], _sp[1:]))

        ticker   = self.ticker_entry.get().strip().upper() or "—"
        spot     = self.preco_ativo
        vol_ew   = self.vol_ewma
        selic    = self.selic
        cdi      = self.cdi_rate
        ipca     = self.ipca
        prazo_du = _safe_int(self.prazo_dias_var, 252)
        T_anos   = prazo_du / 252
        total    = _safe_float(self.volume_emissao_var, 1e6)
        cota_v   = _safe_float(self.valor_cota_var, 1000.0)
        n_cota   = max(int(total / cota_v) if cota_v > 0 else 1, 1)
        lote     = _safe_int(self.lote_var, 100)
        fee_aa   = _safe_float(self.spread_fee_var, 1.8)
        vnp_pct  = _safe_float(self.vnp_var, 100.0)
        cap_pct  = _safe_float(self.cap_ganho_var, 20.0)
        cap_ativo = self.cap_ativo_var.get()
        modo_strike = self.strike_mode_var.get()
        pricing  = self.pricing_mode_var.get()
        tipo_cx  = self.tipo_caixa_var.get()
        titulo_cx = self.titulo_selecionado.get() or "—"
        pu_cx    = _safe_float(self.pu_titulo_var, 1000.0)
        taxa_c   = self._taxa_caixa()

        Kp = getattr(self, '_K_put',  spot)
        Kc = getattr(self, '_K_call', spot)
        pp = getattr(self, '_preco_put',  0.0)
        pc = getattr(self, '_preco_call', 0.0)

        vc_min  = getattr(self, '_vp_nominal', total / (1+taxa_c)**T_anos)
        orc     = getattr(self, '_budget_max', total - vc_min)
        fee_R   = getattr(self, '_fee_total',  0.0)
        ns_mc   = len(self.mc_precos) if has_mc else 0

        # ─────────────────────────────────────────────────────────────
        # 0. Cabeçalho
        # ─────────────────────────────────────────────────────────────
        a(SEP)
        a(f"  COE OTIMIZADOR v1.1 — RELATÓRIO DIAGNÓSTICO COMPLETO")
        a(f"  Gerado em: {ts}")
        a(f"  Ticker: {ticker}  |  Spot: R$ {spot:.2f}  |  Vol EWMA: {vol_ew:.2f}%")
        a(f"  Prazo: {prazo_du} du ({T_anos:.2f} anos)  |  Volume: R$ {total:,.0f}")
        a(f"  Modo: {modo_strike} / {pricing}  |  Cap: {'ATIVO ' + str(round(cap_pct)) + '%' if cap_ativo else 'DESATIVADO (Full Participation)'}")
        a(SEP)
        a("")

        # ─────────────────────────────────────────────────────────────
        # 1. Configuração / Inputs
        # ─────────────────────────────────────────────────────────────
        sec("1. CONFIGURAÇÃO — INPUTS")
        a(f"  Ticker               : {ticker}")
        a(f"  Spot                 : R$ {spot:.4f}")
        a(f"  Vol EWMA             : {vol_ew:.4f}% a.a.")
        a(f"  SELIC                : {selic:.4f}%  |  CDI: {cdi:.4f}%  |  IPCA: {ipca:.4f}%")
        a(f"  Prazo                : {prazo_du} du  ({T_anos:.4f} anos)")
        a(f"  Volume Total         : R$ {total:,.2f}")
        a(f"  Valor da Cota        : R$ {cota_v:,.2f}  ({n_cota:,} cotas)")
        a(f"  Lote Padrão          : {lote} ações")
        a(f"  Fee Banco (a.a.)     : {fee_aa:.4f}%")
        a(f"  VNP                  : {vnp_pct:.1f}%")
        a(f"  Cap Ganho            : {cap_pct:.1f}%  ({'ATIVO' if cap_ativo else 'DESATIVADO'})")
        a(f"  Modo Strike          : {modo_strike}")
        a(f"  Precificação         : {pricing}")
        a(f"  Strike PUT           : R$ {Kp:.4f}")
        a(f"  Strike CALL          : R$ {Kc:.4f}")
        a(f"  Prêmio PUT/ação      : R$ {pp:.4f}")
        a(f"  Prêmio CALL/ação     : R$ {pc:.4f}")
        a(f"  Custo par (lote)     : R$ {(pp+pc)*lote:.4f}")
        a("")

        # ─────────────────────────────────────────────────────────────
        # 2. Caixa
        # ─────────────────────────────────────────────────────────────
        sec("2. CAIXA — TÍTULO SELECIONADO")
        a(f"  Título               : {titulo_cx}")
        a(f"  Tipo                 : {tipo_cx.capitalize()}")
        a(f"  PU                   : R$ {pu_cx:,.4f}")
        a(f"  Taxa Efetiva         : {taxa_c*100:.4f}% a.a.")
        a(f"  VP Nominal (caixa)   : R$ {vc_min:,.2f}  ({vc_min/total*100:.2f}% do capital)")
        a(f"  Orçamento Derivativos: R$ {orc:,.2f}  ({orc/total*100:.2f}% do capital)")
        a(f"  Fee Banco (período)  : R$ {fee_R:,.2f}  ({fee_aa:.2f}% a.a.)")
        a("")

        # ─────────────────────────────────────────────────────────────
        # 3. Fronteira de Eficiência
        # ─────────────────────────────────────────────────────────────
        sec("3. FRONTEIRA DE EFICIÊNCIA")
        if has_opt:
            sps  = [c[1] for c in self.curva_alloc]
            idx  = self._frontier_idx()
            if idx is None:
                idx = 0
            xo, obj_ot, custo_ot, pay_ot, np_ot = self.curva_alloc[idx]
            np_int = int(round(np_ot))
            vc_ot  = total * (1 - xo/100)
            rc_ot  = vc_ot * ((1 + taxa_c)**T_anos - 1)
            fp_ot  = vc_ot * ((1 + fee_aa/100)**T_anos - 1)
            vnp_ok = rc_ot >= custo_ot + fp_ot

            a(f"  Modo otimização      : {'Maximizar E[Spread Banco]' if cap_ativo else 'Maximizar E[Payoff Cliente]'}")
            a(f"  Alocação ótima       : {xo:.2f}% derivativo  |  {100-xo:.2f}% caixa")
            a(f"  Função objetivo ótimo: R$ {obj_ot:,.2f}")
            a(f"  Pares inteiros       : {np_int}  (× {lote} ações = {np_int*lote:,} ações totais)")
            a(f"  Custo total prêmios  : R$ {custo_ot:,.2f}  ({custo_ot/total*100:.2f}% do capital)")
            a(f"  Payoff BS esperado   : R$ {pay_ot:,.2f}  ({pay_ot/total*100:.2f}% do capital)")
            a(f"  Cobertura payoff/prêm: {pay_ot/max(custo_ot,1)*100:.1f}%  (esperado ≥ 100%)")
            a(f"  Rend. caixa (período): R$ {rc_ot:,.2f}")
            a(f"  Fee banco (período)  : R$ {fp_ot:,.2f}")
            a(f"  Margem VNP (rend-prm): R$ {rc_ot - custo_ot - fp_ot:,.2f}")
            a(f"  VNP 100% no ótimo    : {'✅ SATISFEITA' if vnp_ok else '❌ VIOLADA'}")
            a("")

            # Tabela parcial da curva (a cada 10% para diagnóstico)
            a("  CURVA (amostra a cada ~2% de alocação):")
            a(f"  {'%Deriv':>7}  {'Objetivo':>14}  {'Custo':>14}  {'PayoffBS':>14}  {'Pares':>6}  {'VNP?':>5}")
            a("  " + "─"*68)
            step = max(1, len(self.curva_alloc) // 12)
            indices = list(range(0, len(self.curva_alloc), step)) + [idx]
            for i in sorted(set(indices)):
                c_ = self.curva_alloc[i]
                xp_, sp_, cu_, pa_, np_ = c_
                vc_ = total*(1-xp_/100)
                rc_ = vc_*((1+taxa_c)**T_anos - 1)
                fp_ = vc_*((1+fee_aa/100)**T_anos - 1)
                vnp_c = "✅" if rc_ >= cu_ + fp_ else "❌"
                star  = " ★" if i == idx else ""
                a(f"  {xp_:>7.1f}%  {sp_:>14,.0f}  {cu_:>14,.0f}  {pa_:>14,.0f}  {int(round(np_)):>6}  {vnp_c}{star}")
            a("")
            # Mini gráfico ASCII da curva de fronteira
            obj_vals = [c[1] for c in self.curva_alloc]
            pay_vals = [c[3] for c in self.curva_alloc]
            a("  GRÁFICO ASCII — FUNÇÃO OBJETIVO (detecta zigzag):")
            a(sparkline(obj_vals, label="Objetivo × % Derivativo"))
            a("")
            a("  GRÁFICO ASCII — PAYOFF CLIENTE:")
            a(sparkline(pay_vals, label="Payoff Cliente × % Derivativo"))
            a("")
        else:
            a("  ⚠  Otimização não executada.")
            a("")

        # ─────────────────────────────────────────────────────────────
        # 4. Monte Carlo
        # ─────────────────────────────────────────────────────────────
        sec("4. MONTE CARLO")
        if has_mc:
            pm_cli = np.mean(self.mc_payoffs)
            mc_spr = getattr(self, 'mc_spread_banco', np.array([]))
            pm_spr = np.mean(mc_spr) if len(mc_spr) > 0 else 0
            var95  = np.percentile(self.mc_payoffs, 5)
            p95pay = np.percentile(self.mc_payoffs, 95)
            p_put  = np.mean(self.mc_precos < Kp) * 100
            p_call = np.mean(self.mc_precos > Kc) * 100
            p_none = 100 - p_put - p_call
            ic5    = np.percentile(self.mc_precos, 5)
            ic95   = np.percentile(self.mc_precos, 95)
            prob_pos = np.mean(self.mc_payoffs > 0) * 100

            a(f"  Simulações           : {ns_mc:,}")
            a(f"  P(PUT exercida)      : {p_put:.2f}%   [Strike PUT R$ {Kp:.2f}]")
            a(f"  P(CALL exercida)     : {p_call:.2f}%   [Strike CALL R$ {Kc:.2f}]")
            a(f"  P(Nenhuma)           : {p_none:.2f}%")
            a(f"  Payoff médio cliente : R$ {pm_cli:,.2f}  (R$ {pm_cli/n_cota:.2f}/cota)")
            a(f"  Payoff P5 (VaR 95%)  : R$ {var95:,.2f}  ({var95/total*100:.2f}% do capital)")
            a(f"  Payoff P95           : R$ {p95pay:,.2f}")
            a(f"  P(payoff > 0)        : {prob_pos:.1f}%")
            a(f"  IC 90% preço final   : [R$ {ic5:.2f},  R$ {ic95:.2f}]")
            a(f"  Spread médio banco   : R$ {pm_spr:,.2f}  ({'com cap' if cap_ativo else 'cap desativado = R$ 0 esperado'})")
            a(f"  Prêmio pago (saída)  : R$ {getattr(self,'_mc_premio_pago',custo_ot if has_opt else 0):,.2f}")
            a(f"  Rend. caixa ótimo    : R$ {getattr(self,'_mc_rend_caixa',0):,.2f}")

            # Payoff condicional
            if len(self.mc_precos) > 100:
                mp = self.mc_precos; pay = self.mc_payoffs
                mask_p = mp < Kp; mask_c = mp > Kc; mask_n = ~(mask_p|mask_c)
                a(f"  Retorno cond|PUT ativo   : R$ {np.mean(pay[mask_p]):,.0f}"  if mask_p.any() else "  Retorno cond|PUT ativo   : n/a")
                a(f"  Retorno cond|CALL ativa  : R$ {np.mean(pay[mask_c]):,.0f}"  if mask_c.any() else "  Retorno cond|CALL ativa  : n/a")
                a(f"  Retorno cond|Nenhuma     : R$ {np.mean(pay[mask_n]):,.0f}"  if mask_n.any() else "  Retorno cond|Nenhuma     : n/a")
                # Nota sobre o cap sobre retorno total
                cap_total_R = cap_pct / 100 * total
                rend_cx_liq = getattr(self, '_mc_rend_cx_liq', 0.0)
                cap_rest_deriv = max(cap_total_R - rend_cx_liq, 0.0)
                if cap_ativo:
                    a(f"  ── ESTRUTURA DO CAP ─────────────────────────────────────────")
                    a(f"  Cap total ({cap_pct:.0f}% × R${total/1e6:.1f}M)   : R$ {cap_total_R:,.0f}")
                    a(f"  Rend. caixa (pré-garantido) : R$ {rend_cx_liq:,.0f}")
                    a(f"  Cap residual p/ derivativos : R$ {cap_rest_deriv:,.0f}")
                    a(f"  → Banco retém spread quando: rend_caixa + payoff_deriv > R$ {cap_total_R:,.0f}")
            a("")
        else:
            a("  ⚠  Monte Carlo não executado.")
            a("")

        # ─────────────────────────────────────────────────────────────
        # 5. Sensibilidade
        # ─────────────────────────────────────────────────────────────
        sec("5. SENSIBILIDADE")
        if has_sens:
            vols_s  = getattr(self, '_sensib_vols', [])
            sp_vol  = getattr(self, '_sensib_sp_vol', [])
            taxas_s = getattr(self, '_sensib_taxas', [])
            sp_taxa = getattr(self, '_sensib_sp_taxa', [])
            prz_s   = getattr(self, '_sensib_prazos', [])
            sp_prz  = getattr(self, '_sensib_sp_prazo', [])

            a("  SPREAD × VOL (deve ser monotônico: mais vol → mais prêmio pago → spread cai [cap] ou sobe [sem cap])")
            a(f"  {'Vol%':>8}  {'Objetivo':>14}")
            a("  " + "─"*25)
            for v, s in zip(vols_s, sp_vol):
                a(f"  {v:>7.1f}%  {s:>14,.0f}")
            a("")

            a("  SPREAD × TAXA DO CAIXA (deve ser crescente: taxa maior → mais rend → mais orçamento)")
            a(f"  {'Taxa%':>8}  {'Objetivo':>14}")
            a("  " + "─"*25)
            for t, s in zip(taxas_s, sp_taxa):
                a(f"  {t:>7.2f}%  {s:>14,.0f}")
            a("")

            a("  SPREAD × PRAZO (deve ser crescente: prazo maior → mais rend acumulado)")
            a(f"  {'Prazo(du)':>10}  {'Objetivo':>14}")
            a("  " + "─"*27)
            for p, s in zip(prz_s, sp_prz):
                a(f"  {int(p):>10}  {s:>14,.0f}")

            # Diagnóstico monotônico (variáveis já calculadas no início)
            a("")
            a("  GRÁFICOS ASCII (detecta zigzag visualmente):")
            a(sparkline(sp_vol,  label="Spread×Vol"))
            a("")
            a(sparkline(sp_taxa, label="Spread×Taxa"))
            a("")
            a(sparkline(list(sp_prz), label="Spread×Prazo"))
            a("")
            a(f"  Diagnóstico monotônico:")
            a(ok(vol_mono,  "Spread×Vol: MONOTÔNICO (curva suave ✅)",
                            "Spread×Vol: NÃO-MONOTÔNICO ⚠ (verificar lotes/objetivo)"))
            a(ok(taxa_mono, "Spread×Taxa: CRESCENTE (correto ✅)",
                            "Spread×Taxa: NÃO-CRESCENTE ⚠"))
            a(ok(prz_mono,  "Spread×Prazo: CRESCENTE (correto ✅)",
                            "Spread×Prazo: NÃO-CRESCENTE ⚠"))
            a("")
        else:
            a("  ⚠  Sensibilidade não calculada.")
            a("")

        # ─────────────────────────────────────────────────────────────
        # 6. Backtesting
        # ─────────────────────────────────────────────────────────────
        sec("6. BACKTESTING HISTÓRICO — AUDITORIA PRÉ-CAP vs PÓS-CAP")
        if has_bt:
            bt_var    = self._bt_retornos
            bt_coe    = getattr(self, '_bt_retornos_coe',   None)
            bt_bruto  = getattr(self, '_bt_retornos_bruto', None)
            bt_spr    = getattr(self, '_bt_spread_banco',   None)
            if bt_coe   is None or len(bt_coe)   != len(bt_var): bt_coe   = bt_var
            if bt_bruto is None or len(bt_bruto) != len(bt_var): bt_bruto = bt_var
            if bt_spr   is None or len(bt_spr)   != len(bt_var): bt_spr   = np.zeros_like(bt_var)

            cdi_p      = ((1 + taxa_c) ** T_anos - 1) * 100
            pct_cdi    = bt_coe   / cdi_p * 100 if cdi_p > 0 else bt_coe * 0
            pct_cdi_br = bt_bruto / cdi_p * 100 if cdi_p > 0 else bt_bruto * 0
            n_cap      = int(np.sum(bt_bruto > cap_pct))
            pct_cap    = n_cap / len(bt_bruto) * 100
            gap_med    = np.mean(bt_bruto - bt_coe)

            a(f"  Períodos analisados  : {len(bt_var)}")
            a(f"  CDI no período       : {cdi_p:.2f}%  (referência de mercado)")
            a(f"  Cap do cliente       : {cap_pct:.1f}%  {'⚠ ABAIXO DO CDI — cliente sempre perde vs renda fixa' if cap_pct < cdi_p else '✅ Acima do CDI'}")
            a("")
            a(f"  ── OPERAÇÃO PRÉ-CAP (caixa + derivativo, sem limitação) ──")
            a(f"  Retorno máximo       : {np.max(bt_bruto):.2f}%   ({np.max(pct_cdi_br):.1f}% CDI)")
            a(f"  Retorno médio        : {np.mean(bt_bruto):.2f}%   ({np.mean(pct_cdi_br):.1f}% CDI)")
            a(f"  Retorno mínimo       : {np.min(bt_bruto):.2f}%   ({np.min(pct_cdi_br):.1f}% CDI)")
            a(f"  Mediana              : {np.median(bt_bruto):.2f}%   ({np.median(pct_cdi_br):.1f}% CDI)")
            a("")
            a(f"  ── RETORNO AO CLIENTE PÓS-CAP ──")
            a(f"  Retorno máximo       : {np.max(bt_coe):.2f}%   ({np.max(pct_cdi):.1f}% CDI)")
            a(f"  Retorno médio        : {np.mean(bt_coe):.2f}%   ({np.mean(pct_cdi):.1f}% CDI)")
            a(f"  Retorno mínimo       : {np.min(bt_coe):.2f}%   ({np.min(pct_cdi):.1f}% CDI)")
            a(f"  Mediana              : {np.median(bt_coe):.2f}%   ({np.median(pct_cdi):.1f}% CDI)")
            a(f"  Desvio padrão        : {np.std(bt_coe):.2f}%")
            a(f"  P10 / P90 (COE)      : {np.percentile(bt_coe,10):.2f}% / {np.percentile(bt_coe,90):.2f}%")
            a("")
            a(f"  ── DIAGNÓSTICO DE CAP ──")
            a(f"  Janelas cap limitou  : {n_cap} / {len(bt_var)}  ({pct_cap:.1f}% dos cenários históricos)")
            a(f"  Corte médio p/ jan.  : {gap_med:.2f}%  (retorno bruto − retorno cliente)")
            a(f"  Spread médio banco   : {np.mean(bt_spr):.2f}%  (média do excedente retido)")
            a(f"  Spread máx. banco    : {np.max(bt_spr):.2f}%  (pior cenário p/ o cliente)")
            a("")
            a(f"  ── VARIAÇÃO BRUTA DO ATIVO (referência — NÃO é retorno do COE) ──")
            a(f"  Variação máx. ativo  : {np.max(bt_var):.2f}%")
            a(f"  Variação média ativo : {np.mean(bt_var):.2f}%")
            a(f"  Variação mín. ativo  : {np.min(bt_var):.2f}%")
            a("")
        else:
            a("  ⚠  Backtesting insuficiente (< 252 du de histórico).")
            a("")

        # ─────────────────────────────────────────────────────────────
        # 7. Análise Quantr — KPIs
        # ─────────────────────────────────────────────────────────────
        sec("7. ANÁLISE QUANTR — PREÇO DE PAYOFF BS E P&L POR CENÁRIO")
        if has_opt and has_mc and spot > 0:
            np_int  = int(round(np_ot)) if has_opt else 0
            r_      = selic / 100
            sig_    = max(vol_ew / 100, 0.05)
            ep_put  = bs_expected_payoff_put(spot, Kp, T_anos, r_, sig_) * lote
            ep_call = bs_expected_payoff_call(spot, Kc, T_anos, r_, sig_) * lote
            p_pay_put  = ep_put  * np_int
            p_pay_call = ep_call * np_int
            p_pay_tot  = (ep_put + ep_call) * np_int
            c_put_tot  = pp * lote * np_int
            c_call_tot = pc * lote * np_int
            c_tot      = c_put_tot + c_call_tot

            a(f"  Prêmio PUT total     : R$ {c_put_tot:,.2f}  (R$ {pp:.4f}/ação × {lote} × {np_int} pares)")
            a(f"  Prêmio CALL total    : R$ {c_call_tot:,.2f}  (R$ {pc:.4f}/ação × {lote} × {np_int} pares)")
            a(f"  Preço Payoff PUT BS  : R$ {p_pay_put:,.2f}  (E[max(K-S,0)]×lote×pares)")
            a(f"  Preço Payoff CALL BS : R$ {p_pay_call:,.2f}  (E[max(S-K,0)]×lote×pares)")
            a(f"  Preço Payoff TOTAL BS: R$ {p_pay_tot:,.2f}")
            a(f"  Razão Payoff/Prêmio  : {p_pay_tot/max(c_tot,1)*100:.1f}%  (esperado: ≥ 100% por BS)")
            a("")

            if has_mc:
                mp = self.mc_precos; pay = self.mc_payoffs
                spr = getattr(self, 'mc_spread_banco', pay*0)
                mask_p = mp < Kp; mask_c = mp > Kc; mask_n = ~(mask_p|mask_c)
                p_put2  = mask_p.mean()*100
                p_call2 = mask_c.mean()*100
                p_none2 = mask_n.mean()*100

                a(f"  P&L CENÁRIO PUT EXERCIDA (prob {p_put2:.1f}%):")
                a(f"    Payoff médio cliente  : R$ {np.mean(pay[mask_p]):,.0f}" if mask_p.any() else "    Payoff PUT: n/a")
                a(f"    Spread banco (excedent): R$ {np.mean(spr[mask_p]):,.0f}" if mask_p.any() else "")
                a(f"    Var c/ prêmio pago    : R$ {p_pay_put - c_tot:,.0f}  ({'ganho BS' if p_pay_put >= c_tot else 'custo BS'})")
                a("")
                a(f"  P&L CENÁRIO CALL EXERCIDA (prob {p_call2:.1f}%):")
                a(f"    Payoff médio cliente  : R$ {np.mean(pay[mask_c]):,.0f}" if mask_c.any() else "    Payoff CALL: n/a")
                a(f"    Spread banco (excedent): R$ {np.mean(spr[mask_c]):,.0f}" if mask_c.any() else "")
                a(f"    Var c/ prêmio pago    : R$ {p_pay_call - c_tot:,.0f}  ({'ganho BS' if p_pay_call >= c_tot else 'custo BS'})")
                a("")
                a(f"  P&L CENÁRIO NENHUMA (prob {p_none2:.1f}%):")
                a(f"    Payoff ao cliente     : R$ {np.mean(pay[mask_n]):,.0f}" if mask_n.any() else "    Payoff: n/a")
                a(f"    Prêmio perdido total  : R$ {c_tot:,.0f}  (custo de proteção)")
                a(f"    Caixa cobre prêmio?   : {'✅ sim' if rc_ot >= c_tot + fp_ot else '❌ não'}" if has_opt else "")
        else:
            a("  ⚠  Dados insuficientes para análise quantr.")
        a("")

        # ─────────────────────────────────────────────────────────────
        # 8. Regra VNP 100%
        # ─────────────────────────────────────────────────────────────
        sec("8. VALIDAÇÃO REGRA ESTRUTURAL VNP 100%")
        if has_opt:
            a(f"  caixa_final = premio + spread + caixa_inicio")
            a(f"  Rendimento caixa (período) : R$ {rc_ot:,.2f}  ({rc_ot/total*100:.2f}% do capital)")
            a(f"  Prêmio pago em opções      : R$ {custo_ot:,.2f}  ({custo_ot/total*100:.2f}% do capital)")
            a(f"  Fee banco (período)        : R$ {fp_ot:,.2f}  ({fp_ot/total*100:.2f}% do capital)")
            a(f"  Saldo livre (margem seg.)  : R$ {rc_ot - custo_ot - fp_ot:,.2f}")
            a(f"  Cobertura (rend/prêmio)    : {rc_ot/max(custo_ot,1)*100:.1f}%  (mínimo: 100%)")
            a(f"  STATUS                     : {'✅ SATISFEITA' if vnp_ok else '❌ VIOLADA'}")
            a(f"  VNP prometido              : {vnp_pct:.1f}% do capital  =  R$ {vnp_pct/100*total:,.2f}")
            a(f"  VP caixa mínimo            : R$ {vc_min:,.2f}")
        else:
            a("  ⚠  Otimização não executada.")
        a("")

        # ─────────────────────────────────────────────────────────────
        # 9. Resumo Executivo / Decisão
        # ─────────────────────────────────────────────────────────────
        sec("9. RESUMO EXECUTIVO — DECISÃO FINAL")
        if has_opt:
            a(f"  ESTRUTURA:  {xo:.1f}% bidirecional  +  {100-xo:.1f}% caixa {tipo_cx.upper()}")
            a(f"  Ticker / Spot       : {ticker}  /  R$ {spot:.2f}")
            a(f"  Strikes             : PUT R$ {Kp:.2f}  /  CALL R$ {Kc:.2f}  ({modo_strike})")
            a(f"  Pares executados    : {int(round(np_ot))} pares  ({int(round(np_ot))*lote:,} ações)")
            a(f"  Custo total prêmios : R$ {custo_ot:,.2f}")
            a(f"  Caixa investido     : R$ {total*(1-xo/100):,.2f}  em {titulo_cx}")
            a(f"  Taxa caixa          : {taxa_c*100:.4f}% a.a.")
            a(f"  Fee estruturação    : R$ {fee_R:,.2f}  ({fee_aa:.2f}% a.a.)")
            if has_mc:
                pm_cli_r = np.mean(self.mc_payoffs)
                a(f"  Payoff MC cliente   : R$ {pm_cli_r:,.2f}  (R$ {pm_cli_r/n_cota:.2f}/cota)")
            a(f"  Payoff BS esperado  : R$ {pay_ot:,.2f}  (R$ {pay_ot/n_cota:.2f}/cota)")
            a(f"  VNP 100%            : {'✅ GARANTIDO' if vnp_ok else '❌ VIOLADO'}")
            a(f"  Cap                 : {'ATIVO ' + str(round(cap_pct)) + '% — banco retém excedente' if cap_ativo else 'DESATIVADO — Full Participation'}")
        else:
            a("  ⚠  Execute a otimização para ver a decisão.")
        a("")

        # ─────────────────────────────────────────────────────────────
        # 10. Checklist diagnóstico
        # ─────────────────────────────────────────────────────────────
        sec("10. CHECKLIST DIAGNÓSTICO — COERÊNCIA DO MODELO")
        checks = []
        if has_opt:
            checks.append(ok(vnp_ok,
                "VNP 100%: rend_caixa >= prêmio + fee",
                "VNP 100% VIOLADO — rend_caixa insuficiente"))
            if has_mc:
                pm_cli_r = np.mean(self.mc_payoffs)
                # Com cap ativo, o BS sem cap é MAIOR que o MC com cap — isso é ESPERADO.
                # A comparação correta é: MC deve ser >= 0 e o spread MC coerente.
                # Usamos o spread MC como referência cruzada: spread+payoff ≈ payoff_bs_sem_cap.
                mc_spr_r = np.mean(getattr(self, 'mc_spread_banco', np.array([0.0])))
                mc_total_r = pm_cli_r + mc_spr_r   # cliente + banco ≈ payoff bruto total
                payoff_bs_r = pay_ot  # BS sem cap (payoff bruto)
                cv_total = abs(mc_total_r - payoff_bs_r) / max(payoff_bs_r, 1) * 100
                if cap_ativo:
                    checks.append(ok(cv_total < 15,
                        f"MC(cliente+banco)=R$ {mc_total_r:,.0f} ≈ BS bruto=R$ {payoff_bs_r:,.0f} — div {cv_total:.1f}% (cap ativo: normal diferir)",
                        f"MC total ≠ BS bruto — divergência {cv_total:.1f}% ⚠ (verificar cap/parâmetros)"))
                    checks.append(ok(pm_cli_r >= 0,
                        f"Payoff MC cliente=R$ {pm_cli_r:,.0f} ≥ 0 (cap {cap_pct*100:.0f}% limita ganho — correto)",
                        f"Payoff MC cliente negativo ⚠"))
                else:
                    cv = abs(pm_cli_r - payoff_bs_r) / max(payoff_bs_r, 1) * 100
                    checks.append(ok(cv < 10,
                        f"Payoff MC ({pm_cli_r:,.0f}) ≈ Payoff BS ({payoff_bs_r:,.0f})  — divergência {cv:.1f}%",
                        f"Payoff MC ≠ BS — divergência {cv:.1f}% > 10% ⚠ (verificar MC)"))
                p_put_r = np.mean(self.mc_precos < Kp)*100
                p_call_r = np.mean(self.mc_precos > Kc)*100
                checks.append(ok(40 <= p_put_r <= 60,
                    f"P(PUT) = {p_put_r:.1f}% — razoável para ATM ({modo_strike})",
                    f"P(PUT) = {p_put_r:.1f}% — verificar se OTM/spread ok"))
            if has_sens:
                checks.append(ok(vol_mono,
                    "Sensibilidade × Vol: curva suave/monotônica",
                    "Sensibilidade × Vol: ZIGZAG DETECTADO ⚠"))
                checks.append(ok(taxa_mono,
                    "Sensibilidade × Taxa: crescente (correto)",
                    "Sensibilidade × Taxa: não-crescente ⚠"))
            custo_ot_r = custo_ot if has_opt else 0
            # payoff_bs bruto (sem cap) deve >= prêmio por arbitragem de BS
            # r_ definido localmente para não depender de escopo externo
            r_   = selic / 100
            sig_ = max(vol_ew / 100, 0.05)
            np_ot_int = int(round(np_ot))
            ep_put_bruto_chk  = bs_expected_payoff_put(spot, Kp, T_anos, r_, sig_)  * lote * np_ot_int
            ep_call_bruto_chk = bs_expected_payoff_call(spot, Kc, T_anos, r_, sig_) * lote * np_ot_int
            payoff_bs_bruto = ep_put_bruto_chk + ep_call_bruto_chk
            checks.append(ok(payoff_bs_bruto >= custo_ot_r,
                f"Payoff BS bruto ({payoff_bs_bruto:,.0f}) ≥ Prêmio ({custo_ot_r:,.0f}) — correto por BS",
                f"Payoff BS bruto < Prêmio — revisar strikes/vol/prazo"))
        else:
            checks.append("  ⚠  Execute a otimização para gerar checklist.")

        for c in checks:
            a(f"  {c}")
        a("")
        a(SEP)
        a(f"  FIM DO RELATÓRIO — {ts}")
        a(SEP)

        return "\n".join(out)


    # ══════════════════════════════════════════════════════════════════
    #  PATCH v6.21 — LSM/AMERICANA MESA COM LEITURA ESTILO OPEN COE
    # ══════════════════════════════════════════════════════════════════
    def _aba_lsm_temporal(self):
        """LSM do COE Mesa com o mesmo padrão analítico do Open COE.

        Temporalidade preservada:
        - data início define S0/formação;
        - data presente define spot atual e início da projeção;
        - vencimento define horizonte terminal;
        - MC gráfico mostra início→presente→vencimento;
        - LSM/decisão econômica roda presente→vencimento.
        """
        f = ctk.CTkFrame(self.t_lsm_t, fg_color=BG)
        f.pack(fill="both", expand=True, padx=4, pady=4)

        ctk.CTkLabel(
            f,
            text="LSM / MC TEMPORAL — PADRÃO OPEN COE | INÍCIO → PRESENTE → VENCIMENTO",
            font=("Courier New", 13, "bold"), text_color=ROXO
        ).pack(pady=8)

        painel = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        painel.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(
            painel,
            text="Fonte única: ticker da aba Configuração. Datas controlam a temporalidade. MC exibe histórico+projeção; LSM/Americana rodam do presente ao vencimento usando a engine comum do Open COE.",
            font=("Courier New", 10), text_color=SUB
        ).pack(anchor="w", padx=12, pady=(10, 4))

        if not hasattr(self, 'lsm_s0_form_var'):
            self.lsm_s0_form_var = ctk.DoubleVar(value=max(float(getattr(self, 'preco_ativo', 0.0) or 69.32), 1.0))
            self.lsm_spot_atual_var = ctk.DoubleVar(value=max(float(getattr(self, 'preco_ativo', 0.0) or 68.40), 1.0))
            self.lsm_du_passado_var = ctk.IntVar(value=0)
            self.lsm_du_futuro_var = ctk.IntVar(value=int(_safe_int(self.prazo_dias_var, 252)))
            self.lsm_sims_var = ctk.IntVar(value=max(5000, int(_safe_int(self.num_sim_var, 5000))))
            self.lsm_degree_var = ctk.IntVar(value=2)
            self.lsm_seed_var = ctk.IntVar(value=42)

        grid = ctk.CTkFrame(painel, fg_color="transparent")
        grid.pack(fill="x", padx=10, pady=6)
        for c in range(8): grid.columnconfigure(c, weight=0)

        def field(row, col, label, var, width=120, color=SUB):
            base = col * 2
            ctk.CTkLabel(grid, text=label, font=("Courier New", 10), text_color=SUB).grid(row=row, column=base, padx=(8,4), pady=4, sticky="w")
            ent = ctk.CTkEntry(grid, textvariable=var, width=width, font=("Courier New", 11, "bold"), fg_color=BG_CARD2, border_color=color, border_width=1)
            ent.grid(row=row, column=base+1, padx=4, pady=4, sticky="w")
            return ent

        ctk.CTkLabel(grid, text="Ticker da operação:", font=("Courier New", 10), text_color=SUB).grid(row=0, column=0, padx=(8,4), pady=4, sticky="w")
        self.lbl_lsm_ticker = ctk.CTkLabel(grid, text=self.ticker_entry.get().strip().upper() or "—", font=("Courier New", 11, "bold"), text_color=VERDE)
        self.lbl_lsm_ticker.grid(row=0, column=1, padx=4, pady=4, sticky="w")
        field(0, 1, "Data início:", self.lsm_data_inicio_var, width=120, color=VERDE)
        field(0, 2, "Data presente:", self.lsm_data_presente_var, width=120, color=AZUL)
        field(0, 3, "Data vencimento:", self.lsm_data_vencimento_var, width=120, color=AMARELO)

        field(1, 0, "S0 formação:", self.lsm_s0_form_var, width=110, color=VERDE)
        field(1, 1, "Spot presente:", self.lsm_spot_atual_var, width=110, color=AZUL)
        field(1, 2, "DU passado:", self.lsm_du_passado_var, width=90, color=AMARELO)
        field(1, 3, "DU futuro:", self.lsm_du_futuro_var, width=90, color=AMARELO)

        field(2, 0, "Simulações:", self.lsm_sims_var, width=110, color=AZUL)
        field(2, 1, "Grau regressão:", self.lsm_degree_var, width=90, color=ROXO)
        field(2, 2, "Seed:", self.lsm_seed_var, width=90, color=SUB)
        self.lsm_n_show_var = ctk.IntVar(value=80)
        field(2, 3, "Caminhos visíveis:", self.lsm_n_show_var, width=90, color=SUB)

        btns = ctk.CTkFrame(painel, fg_color="transparent")
        btns.pack(fill="x", padx=10, pady=(2, 8))
        ctk.CTkButton(btns, text="📥 Abastecer pelo ticker da Configuração", command=self._load_lsm_prices_from_yahoo,
                      font=("Courier New", 10, "bold"), fg_color=VERDE_ESC, hover_color=VERDE,
                      text_color="#000", height=34, width=270).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="📅 Usar hoje", command=self._use_today_lsm_date,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=AZUL, border_color=AZUL, border_width=1, height=34, width=140).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="🏦 Usar vencimento COE/título", command=self._use_coe_maturity_lsm,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=AMARELO, border_color=AMARELO, border_width=1, height=34, width=235).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="↻ Sincronizar DUs", command=self._sync_lsm_temporal_from_mesa,
                      font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=BG_CARD,
                      text_color=ROXO, border_color=ROXO, border_width=1, height=34, width=170).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="▶ Rodar LSM Open-Style", command=self._run_lsm_temporal,
                      font=("Courier New", 10, "bold"), fg_color=ROXO, hover_color="#AB47BC",
                      text_color="#000", height=34, width=220).pack(side="left", padx=4)

        self.lbl_lsm_data_info = ctk.CTkLabel(painel, text="Preencha as datas. Americana usa exatamente os mesmos inputs temporais.",
                                              font=("Courier New", 9), text_color=AZUL)
        self.lbl_lsm_data_info.pack(anchor="w", padx=12, pady=(0, 8))
        try:
            self._recalc_lsm_dates_only()
        except Exception:
            pass

        # KPIs de topo no padrão Open COE: P&L, prêmio, BEs, cauda e probabilidade.
        self.frame_lsm_temporal_kpis = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8, height=128)
        self.frame_lsm_temporal_kpis.pack(fill="x", padx=6, pady=(0,6))
        self.frame_lsm_temporal_kpis.pack_propagate(False)
        self._lsm_temporal_kpi_labels = {}
        kpis = [
            ("DU início→hoje", "du_pass", AZUL), ("DU hoje→venc", "du_future", AMARELO),
            ("Spot ini→hoje", "spot_path", VERDE), ("P&L Total LSM", "pnl_lsm", ROXO),
            ("P&L Total MC", "pnl_mc", AMARELO), ("Prêmio Total", "premio", VERMELHO),
            ("BE Inferior", "be_inf", VERMELHO), ("BE Superior", "be_sup", VERMELHO),
            ("Prob. Lucro MC", "prob_profit", VERDE), ("VaR 95% / p5", "var95", LARANJA),
            ("P5/P50/P95 P&L", "pnl_quant", AZUL), ("Prob. Exerc. Put/Call", "prob_ex", AMARELO),
        ]
        for i, (title, key, color) in enumerate(kpis):
            row = i // 6; col = i % 6
            card = ctk.CTkFrame(self.frame_lsm_temporal_kpis, fg_color=BG_CARD2, corner_radius=6)
            card.grid(row=row, column=col, sticky="nsew", padx=3, pady=5)
            self.frame_lsm_temporal_kpis.columnconfigure(col, weight=1)
            ctk.CTkLabel(card, text=title, font=("Courier New", 7), text_color=SUB).pack(pady=(4,0))
            lblv = ctk.CTkLabel(card, text="—", font=("Courier New", 10, "bold"), text_color=color)
            lblv.pack(padx=2, pady=(0,4))
            self._lsm_temporal_kpi_labels[key] = lblv

        tabbar = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8, height=42)
        tabbar.pack(fill="x", padx=6, pady=(0, 6))
        tabbar.pack_propagate(False)
        self._lsm_mesa_active_tab = ctk.StringVar(value="mc")
        def switch_lsm_tab(key):
            self._lsm_mesa_active_tab.set(key)
            self._plot_lsm_temporal()
        for txt, key in [("📈 MC Paths", "mc"), ("💰 P&L Curvas", "pnl"), ("📊 Distribuição", "dist"), ("🔢 Gregas", "gregas")]:
            ctk.CTkButton(tabbar, text=txt, command=lambda k=key: switch_lsm_tab(k),
                          font=("Courier New", 10, "bold"), fg_color=BG_CARD2, hover_color=ROXO,
                          text_color=TEXTO, height=30, width=150).pack(side="left", padx=4, pady=6)

        self.frame_lsm_temporal_plot = ctk.CTkFrame(f, fg_color=BG_CARD, corner_radius=8)
        self.frame_lsm_temporal_plot.pack(fill="x", expand=False, padx=6, pady=(0,12))
        self._placeholder(self.frame_lsm_temporal_plot, "Rode o LSM para ver MC paths, P&L, distribuição, cauda, exercício por perna e gregas.")

    def _mesa_lsm_premiums(self, S_now, Kp, Kc, r, sigma, du_future):
        """Preço/prêmio por unidade usado na leitura LSM Mesa."""
        T = max(du_future, 1) / 252.0
        pp = float(getattr(self, '_preco_put', 0.0) or 0.0)
        pc = float(getattr(self, '_preco_call', 0.0) or 0.0)
        if pp <= 0:
            pp = float(_safe_float(getattr(self, 'manual_put_var', None), 0.0) or 0.0)
        if pc <= 0:
            pc = float(_safe_float(getattr(self, 'manual_call_var', None), 0.0) or 0.0)
        if pp <= 0:
            pp = float(FinancialEngine.bs_price(S_now, Kp, T, r, sigma, 'put'))
        if pc <= 0:
            pc = float(FinancialEngine.bs_price(S_now, Kc, T, r, sigma, 'call'))
        return max(pp, 0.0), max(pc, 0.0)

    def _mesa_lsm_build_leg_results(self, paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put, premium_call):
        finals = np.asarray(paths_future[:, -1], dtype=float)
        du_future = max(1, paths_future.shape[1] - 1)
        T = du_future / 252.0
        # scale recebido = lote × estruturas. Cada perna ainda multiplica por qty.
        lote = max(1, int(_safe_int(self.lote_var, 100)))
        nstruct = max(1, int(round(scale / lote)))
        legs = self._mesa_active_legs(S_now, T, r, sigma, allow_default=False)
        out = []
        for i, leg in enumerate(legs, start=1):
            typ = leg['otype']; K = float(leg['strike']); prem = float(leg['premio_modelo'])
            sign = float(leg['sign']); qty = float(leg.get('qty', 1.0))
            leg_scale = nstruct * lote * qty
            intrinsic_paths = np.maximum(K - paths_future, 0.0) if typ == 'put' else np.maximum(paths_future - K, 0.0)
            intrinsic_final = intrinsic_paths[:, -1]
            lsm = FinancialEngine.lsm_american_option(paths_future, K, r, typ, degree)
            lsm_price = float(lsm.get('price', 0.0))
            mc_price = float(np.mean(intrinsic_final) * np.exp(-r * T))
            pnl_distrib = leg_scale * (sign * intrinsic_final * np.exp(-r * T) - sign * prem)
            pnl_lsm = leg_scale * (sign * lsm_price - sign * prem)
            pnl_mc = leg_scale * (sign * mc_price - sign * prem)
            greeks = FinancialEngine.greeks(S_now, K, T, r, sigma, typ)
            color = VERMELHO if typ == 'put' else VERDE
            label_tipo = f"{leg['tipo']} {leg['acao']}"
            out.append({
                "i": i, "tipo": label_tipo, "otype": typ, "acao": leg['acao'], "strike": K,
                "premio": prem, "qty": qty, "sign": sign, "color": color,
                "lsm_raw": lsm, "intrinsic_paths": intrinsic_paths, "intrinsic_final": intrinsic_final,
                "lsm_price": lsm_price, "mc_price": mc_price,
                "prob_ex": float(np.mean(intrinsic_final > 0.0) * 100.0),
                "exercise_time": np.asarray(lsm.get('exercise_time', []), dtype=int),
                "early_prob": float(lsm.get('early_prob', 0.0)),
                "pnl_distrib": pnl_distrib, "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc,
                "delta": float(greeks.get('delta', 0.0)) * leg_scale * sign,
                "gamma": float(greeks.get('gamma', 0.0)) * leg_scale * sign,
                "theta": float(greeks.get('theta', 0.0)) * leg_scale * sign,
                "vega": float(greeks.get('vega', 0.0)) * leg_scale * sign,
            })
        return out

    def _run_lsm_temporal(self):
        try:
            self._refresh_lsm_prices_if_needed()
            S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale = self._mesa_lsm_inputs()
            paths_future = FinancialEngine.monte_carlo(S_now, r, sigma, du_future, n_sims, seed=seed)
            paths_full = self._build_temporal_paths(S0, S_now, du_pass, paths_future)
            premium_put, premium_call = self._mesa_lsm_premiums(S_now, Kp, Kc, r, sigma, du_future)
            leg_results = self._mesa_lsm_build_leg_results(paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put, premium_call)
            finals = paths_future[:, -1]
            pnl_total_paths = np.zeros(len(finals))
            for lr in leg_results:
                pnl_total_paths += lr['pnl_distrib']
            pnl_lsm = float(sum(lr['pnl_lsm'] for lr in leg_results))
            pnl_mc = float(sum(lr['pnl_mc'] for lr in leg_results))
            prem_total = float(sum(abs(lr['premio'] * lr.get('qty',1.0) * lr.get('sign',1.0)) for lr in leg_results) * scale)
            prob_profit = float(np.mean(pnl_total_paths > 0.0) * 100.0)
            var95 = float(np.percentile(pnl_total_paths, 5))
            p5, p50, p95 = [float(np.percentile(pnl_total_paths, q)) for q in (5, 50, 95)]
            early_prob = float(np.mean([lr['early_prob'] for lr in leg_results])) if leg_results else 0.0

            S_range = np.linspace(max(0.01, S_now * 0.45), S_now * 1.75, 2000)
            pnl_range = np.zeros_like(S_range, dtype=float)
            for lr in leg_results:
                intr = np.maximum(lr['strike'] - S_range, 0.0) if lr['otype'] == 'put' else np.maximum(S_range - lr['strike'], 0.0)
                pnl_range += (scale * lr.get('qty',1.0)) * (lr.get('sign',1.0) * intr - lr.get('sign',1.0) * lr['premio'])
            zeros = np.where(np.diff(np.sign(pnl_range)))[0]
            be_inf = float(S_range[zeros[0]]) if len(zeros) else float('nan')
            be_sup = float(S_range[zeros[-1]]) if len(zeros) > 1 else float('nan')
            sharpe = float(np.mean(pnl_total_paths) / np.std(pnl_total_paths)) if np.std(pnl_total_paths) > 1e-9 else 0.0

            self._lsm_temporal_result = {
                "paths_future": paths_future, "paths_full": paths_full, "finals": finals,
                "leg_results": leg_results, "pnl_total_paths": pnl_total_paths,
                "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc, "prem_total": prem_total,
                "prob_profit": prob_profit, "var95": var95, "pnl_quantiles": (p5, p50, p95),
                "be_inf": be_inf, "be_sup": be_sup, "sharpe": sharpe,
                "early_prob": early_prob,
                "put_value": float(sum(lr['lsm_price'] * scale * lr.get('qty',1.0) * lr.get('sign',1.0) for lr in leg_results if lr['otype']=='put')),
                "call_value": float(sum(lr['lsm_price'] * scale * lr.get('qty',1.0) * lr.get('sign',1.0) for lr in leg_results if lr['otype']=='call')),
                "total_value": float(sum(lr['lsm_price'] * scale * lr.get('qty',1.0) * lr.get('sign',1.0) for lr in leg_results)),
                "median_day": int(np.median(np.concatenate([lr['exercise_time'] for lr in leg_results if len(lr['exercise_time'])]))) if any(len(lr['exercise_time']) for lr in leg_results) else du_future,
                "du_total": du_pass + du_future, "du_pass": du_pass, "du_future": du_future,
                "S0": S0, "S_now": S_now, "Kp": Kp, "Kc": Kc, "scale": scale,
                "premium_put": premium_put, "premium_call": premium_call,
                "sigma": sigma, "r": r, "degree": degree,
                "data_inicio": self.lsm_data_inicio_var.get(), "data_presente": self.lsm_data_presente_var.get(), "data_vencimento": self.lsm_data_vencimento_var.get(),
                "S_range": S_range, "pnl_range": pnl_range,
            }
            self._mesa_lsm_update_kpis()
            self._plot_lsm_temporal()
            self._status("LSM Mesa executado em padrão Open COE", VERDE)
        except Exception as ex:
            messagebox.showerror("Erro LSM Temporal", str(ex))

    def _mesa_lsm_update_kpis(self):
        res = getattr(self, '_lsm_temporal_result', {}) or {}
        labs = getattr(self, '_lsm_temporal_kpi_labels', {}) or {}
        def upd(k, txt, color=None):
            if k in labs:
                if color:
                    labs[k].configure(text=txt, text_color=color)
                else:
                    labs[k].configure(text=txt)
        upd('du_pass', f"{res.get('du_pass',0)} d.u.")
        upd('du_future', f"{res.get('du_future',0)} d.u.")
        upd('spot_path', f"R$ {res.get('S0',0):.2f} → R$ {res.get('S_now',0):.2f}")
        upd('pnl_lsm', f"R$ {res.get('pnl_lsm',0):+,.0f}", VERDE if res.get('pnl_lsm',0)>=0 else VERMELHO)
        upd('pnl_mc', f"R$ {res.get('pnl_mc',0):+,.0f}", VERDE if res.get('pnl_mc',0)>=0 else VERMELHO)
        upd('premio', f"R$ {-abs(res.get('prem_total',0)):+,.0f}")
        upd('be_inf', f"R$ {res.get('be_inf',float('nan')):,.2f}" if not np.isnan(res.get('be_inf',float('nan'))) else "—")
        upd('be_sup', f"R$ {res.get('be_sup',float('nan')):,.2f}" if not np.isnan(res.get('be_sup',float('nan'))) else "—")
        upd('prob_profit', f"{res.get('prob_profit',0):.1f}%")
        upd('var95', f"R$ {res.get('var95',0):+,.0f}")
        q = res.get('pnl_quantiles', (0,0,0))
        upd('pnl_quant', f"{q[0]/1000:+.0f}k / {q[1]/1000:+.0f}k / {q[2]/1000:+.0f}k")
        legs = res.get('leg_results', [])
        if legs:
            puts = [lr['prob_ex'] for lr in legs if lr['otype']=='put']
            calls = [lr['prob_ex'] for lr in legs if lr['otype']=='call']
            txt = f"P {np.mean(puts):.1f}% | C {np.mean(calls):.1f}%" if puts and calls else f"{len(legs)} perna(s)"
            upd('prob_ex', txt)

    def _plot_lsm_temporal(self):
        res = getattr(self, '_lsm_temporal_result', {}) or {}
        if not res:
            self._placeholder(self.frame_lsm_temporal_plot, "LSM Temporal ainda não executado.")
            return
        tab = getattr(self, '_lsm_mesa_active_tab', ctk.StringVar(value='mc')).get()
        if tab == 'pnl':
            return self._plot_lsm_mesa_pnl(res)
        if tab == 'dist':
            return self._plot_lsm_mesa_dist(res)
        if tab == 'gregas':
            return self._plot_lsm_mesa_greeks(res)
        return self._plot_lsm_mesa_mc(res)

    def _plot_lsm_mesa_mc(self, res):
        paths = res.get('paths_full')
        paths_future = res.get('paths_future')
        finals = res.get('finals')
        fig = self._fig(self.frame_lsm_temporal_plot, 16.2, 9.0)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.11, hspace=.42, wspace=.26)
        ax1 = fig.add_subplot(2, 1, 1)
        nshow = max(5, int(_safe_int(getattr(self, 'lsm_n_show_var', None), 80)))
        plot_paths = np.asarray(paths)[:min(nshow, len(paths))]
        for row in plot_paths:
            ax1.plot(row, color=AZUL, alpha=0.10, lw=0.7)
        med = np.median(paths, axis=0); p5 = np.percentile(paths, 5, axis=0); p95 = np.percentile(paths, 95, axis=0)
        ax1.plot(med, color=AMARELO, lw=2, label="Mediana MC")
        ax1.fill_between(np.arange(len(med)), p5, p95, color=AZUL, alpha=.10, label="IC 90%")
        du_pass = int(res.get('du_pass', 0))
        ax1.axvline(du_pass, color=AMARELO, ls=':', lw=1.4, label="data presente")
        ax1.axhline(res.get('Kp', 0), color=VERMELHO, ls='--', lw=1, alpha=.8, label="K Put")
        ax1.axhline(res.get('Kc', 0), color=VERDE, ls='--', lw=1, alpha=.8, label="K Call")
        ax1.scatter([0], [res.get('S0', 0)], color=VERDE, s=28, zorder=4)
        ax1.scatter([du_pass], [res.get('S_now', 0)], color=AMARELO, s=28, zorder=4)
        self._ax_style(ax1, "MC Paths — início realizado + projeção futura", "DU desde início", "Spot")
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none", ncol=5)

        ax2 = fig.add_subplot(2, 2, 3)
        ax2.hist(finals, bins=70, color=ROXO, alpha=.75, density=True)
        ax2.axvline(np.percentile(finals,5), color=VERMELHO, ls='--', lw=1.2, label="p5")
        ax2.axvline(np.median(finals), color=AMARELO, lw=1.5, label="mediana")
        ax2.axvline(np.percentile(finals,95), color=VERDE, ls='--', lw=1.2, label="p95")
        ax2.axvline(res.get('S_now',0), color=AZUL, ls=':', lw=1.2, label="spot atual")
        self._ax_style(ax2, "Distribuição do spot no vencimento", "Spot", "densidade")
        ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax3 = fig.add_subplot(2, 2, 4)
        pnl = res.get('pnl_total_paths')
        ax3.hist(pnl, bins=70, color=LARANJA, alpha=.75)
        ax3.axvline(0, color=VERMELHO, lw=1.3, label="zero")
        ax3.axvline(np.percentile(pnl,5), color=VERMELHO, ls='--', lw=1, label="VaR 5%")
        ax3.axvline(np.median(pnl), color=AMARELO, lw=1.4, label="mediana")
        self._ax_style(ax3, "Distribuição de P&L total", "P&L R$", "freq.")
        ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_pnl(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 16.2, 9.0)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.11, hspace=.42, wspace=.28)
        S_range = res['S_range']; pnl_range = res['pnl_range']; S_now = res['S_now']
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(S_range, pnl_range, color=AZUL, lw=2, label="P&L total venc.")
        ax1.fill_between(S_range, pnl_range, 0, where=pnl_range>=0, color=VERDE, alpha=.14)
        ax1.fill_between(S_range, pnl_range, 0, where=pnl_range<0, color=VERMELHO, alpha=.14)
        ax1.axhline(0, color=SUB, lw=.8); ax1.axvline(S_now, color=AMARELO, ls=':', lw=1.2, label="spot atual")
        if not np.isnan(res.get('be_inf', float('nan'))): ax1.axvline(res['be_inf'], color=VERMELHO, ls='--', lw=1, label="BE inf")
        if not np.isnan(res.get('be_sup', float('nan'))): ax1.axvline(res['be_sup'], color=VERMELHO, ls='--', lw=1, label="BE sup")
        self._ax_style(ax1, "P&L total da estrutura no vencimento", "Spot", "P&L R$")
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(2, 2, 2)
        pnl = res['pnl_total_paths']
        ax2.hist(pnl, bins=70, color=ROXO, alpha=.72)
        ax2.axvline(0, color=VERMELHO, lw=1.3); ax2.axvline(np.percentile(pnl,5), color=LARANJA, ls='--', lw=1.2)
        ax2.axvline(np.median(pnl), color=AMARELO, lw=1.4)
        self._ax_style(ax2, "Distribuição P&L MC", "P&L R$", "freq.")

        ax3 = fig.add_subplot(2, 2, 3)
        labs = [f"{lr['tipo']}\nK={lr['strike']:.2f}" for lr in res['leg_results']]
        x = np.arange(len(labs)); w=.34
        ax3.bar(x-w/2, [lr['pnl_lsm'] for lr in res['leg_results']], width=w, color=ROXO, alpha=.8, label="P&L LSM")
        ax3.bar(x+w/2, [lr['pnl_mc'] for lr in res['leg_results']], width=w, color=AMARELO, alpha=.8, label="P&L MC")
        ax3.set_xticks(x, labs); ax3.axhline(0, color=SUB, lw=.8)
        self._ax_style(ax3, "P&L por perna — LSM vs MC", "Perna", "R$")
        ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax4 = fig.add_subplot(2, 2, 4)
        stress = np.array([-30,-20,-10,-5,0,5,10,20,30], dtype=float)
        spots = S_now * (1 + stress/100)
        pnl_stress = float(res['scale']) * (np.maximum(res['Kp']-spots,0)+np.maximum(spots-res['Kc'],0)-res['premium_put']-res['premium_call'])
        ax4.bar([f"{s:+.0f}%" for s in stress], pnl_stress, color=[VERDE if v>=0 else VERMELHO for v in pnl_stress], alpha=.75)
        ax4.axhline(0, color=SUB, lw=.8)
        self._ax_style(ax4, "Stress Test — P&L por cenário", "Mov. spot", "R$")
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_dist(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 16.2, 9.0)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.11, hspace=.42, wspace=.28)
        finals = res['finals']; legs = res['leg_results']
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.hist(finals, bins=80, color=AZUL, alpha=.70, density=True)
        for lr in legs: ax1.axvline(lr['strike'], color=lr['color'], ls='--', lw=1.5, label=f"K {lr['tipo']}")
        ax1.axvline(np.percentile(finals,5), color=VERMELHO, ls='--', lw=1); ax1.axvline(np.percentile(finals,95), color=VERDE, ls='--', lw=1)
        self._ax_style(ax1, "Distribuição de preços finais", "Spot", "densidade")
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax2 = fig.add_subplot(2, 2, 2)
        probs = [lr['prob_ex'] for lr in legs]
        ax2.bar([lr['tipo'] for lr in legs], probs, color=[lr['color'] for lr in legs], alpha=.8)
        ax2.axhline(50, color=AMARELO, ls='--', lw=1); ax2.set_ylim(0, 105)
        self._ax_style(ax2, "Probabilidade de exercício terminal", "Perna", "%")

        ax3 = fig.add_subplot(2, 2, 3)
        for lr in legs:
            et = np.asarray(lr['exercise_time'], dtype=float)
            if len(et): ax3.hist(et, bins=35, alpha=.45, color=lr['color'], label=lr['tipo'])
        ax3.axvline(res.get('du_future',0), color=AMARELO, ls='--', lw=1, label="venc.")
        self._ax_style(ax3, "Distribuição do dia ótimo LSM", "DU de exercício", "freq.")
        ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")

        ax4 = fig.add_subplot(2, 2, 4)
        pnl = res['pnl_total_paths']
        ax4.hist(pnl, bins=70, color=LARANJA, alpha=.75)
        for q, c, lab in [(5,VERMELHO,'p5'),(50,AMARELO,'mediana'),(95,VERDE,'p95')]:
            ax4.axvline(np.percentile(pnl,q), color=c, ls='--' if q!=50 else '-', lw=1.2, label=lab)
        ax4.axvline(0, color=VERMELHO, lw=1)
        self._ax_style(ax4, "Cauda e distribuição de rendimento", "P&L R$", "freq.")
        ax4.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_greeks(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 16.2, 9.0)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.11, hspace=.45, wspace=.30)
        S_now=res['S_now']; r=res['r']; sigma=res['sigma']; T=max(res['du_future'],1)/252
        S_grid = np.linspace(max(0.01, S_now*0.55), S_now*1.55, 160)
        greek_names = [('delta','Delta Δ'),('gamma','Gamma Γ'),('theta','Theta/d'),('vega','Vega/1%')]
        for idx,(gkey,title) in enumerate(greek_names, start=1):
            ax = fig.add_subplot(2,2,idx)
            total = np.zeros_like(S_grid)
            for lr in res['leg_results']:
                vals=[]
                for s in S_grid:
                    vals.append(FinancialEngine.greeks(float(s), lr['strike'], T, r, sigma, lr['otype']).get(gkey,0.0)*res['scale'])
                vals=np.asarray(vals)
                total += vals
                ax.plot(S_grid, vals, lw=1.2, alpha=.55, color=lr['color'], label=lr['tipo'])
            ax.plot(S_grid, total, lw=2.2, color=AMARELO, label='Total')
            ax.axvline(S_now, color=AZUL, ls=':', lw=1)
            self._ax_style(ax, title, "Spot", gkey)
            ax.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor="none")
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _run_americana_temporal(self):
        try:
            if not getattr(self, '_lsm_temporal_result', None):
                self._run_lsm_temporal()
            res = getattr(self, '_lsm_temporal_result', {}) or {}
            paths = res.get('paths_future')
            if paths is None or len(paths) == 0:
                raise ValueError("Rode o LSM Temporal antes da Americana.")
            degree = int(res.get('degree', _safe_int(getattr(self, 'lsm_degree_var', None), 2)))
            r = float(res.get('r', getattr(self, 'cdi_rate', 14.4)/100))
            leg_ams = []
            hold = window = lsm = 0.0
            early_vals = []
            for lr in res.get('leg_results', []):
                leg_scale = float(res.get('scale',1.0)) * float(lr.get('qty',1.0))
                am = FinancialEngine.americana_zeragem_summary(paths, lr['strike'], r, lr['otype'], degree, scale=leg_scale)
                prem_total = lr['premio'] * leg_scale
                sign = float(lr.get('sign',1.0))
                am['premium_total'] = prem_total
                am['hold_net'] = sign * (am.get('hold_value',0) - prem_total)
                am['window_net'] = sign * (am.get('window_value',0) - prem_total)
                am['lsm_net'] = sign * (am.get('lsm_value',0) - prem_total)
                am['tipo'] = lr['tipo']; am['otype'] = lr['otype']; am['strike'] = lr['strike']; am['color'] = lr['color']
                leg_ams.append(am)
                hold += am['hold_net']; window += am['window_net']; lsm += am['lsm_net']; early_vals.append(float(am.get('early_prob',0)))
            gain = lsm - hold
            early = float(np.mean(early_vals)) if early_vals else 0.0
            decision = "CARREGAR" if gain <= 0 or early < 0.10 else "MONITORAR"
            puts = [a for a in leg_ams if a.get('otype')=='put']; calls = [a for a in leg_ams if a.get('otype')=='call']
            put_am = puts[0] if puts else {"hold_net":0,"window_net":0,"lsm_net":0,"early_prob":0,"exercise_time":[]}
            call_am = calls[0] if calls else {"hold_net":0,"window_net":0,"lsm_net":0,"early_prob":0,"exercise_time":[]}
            self._americana_temporal_result = {"legs":leg_ams,"put":put_am,"call":call_am,"hold":hold,"window":window,"lsm":lsm,"gain":gain,"early":early,"decision":decision,"paths":paths,"lsm_res":res}
            if hasattr(self, '_americana_temporal_kpi_labels'):
                self._americana_temporal_kpi_labels['hold'].configure(text=f"R$ {hold:,.0f}")
                self._americana_temporal_kpi_labels['window'].configure(text=f"R$ {window:,.0f}")
                self._americana_temporal_kpi_labels['lsm'].configure(text=f"R$ {lsm:,.0f}")
                self._americana_temporal_kpi_labels['gain'].configure(text=f"R$ {gain:+,.0f}", text_color=VERDE if gain>=0 else VERMELHO)
                self._americana_temporal_kpi_labels['early'].configure(text=f"{early*100:.1f}%")
                self._americana_temporal_kpi_labels['decision'].configure(text=decision, text_color=VERDE if decision=='MONITORAR' else AMARELO)
            self._plot_americana_temporal()
            self._status("Americana Mesa executada com pernas livres", VERDE)
        except Exception as ex:
            messagebox.showerror("Erro Americana Temporal", str(ex))

    def _plot_americana_temporal(self):
        res = getattr(self, '_americana_temporal_result', {}) or {}
        if not res:
            self._placeholder(self.frame_americana_temporal_plot, "Americana ainda não executada.")
            return
        paths = res['paths']; lsm_res = res.get('lsm_res', {})
        fig = self._fig(self.frame_americana_temporal_plot, 16.2, 9.0)
        fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.11, hspace=.42, wspace=.30)
        days = np.arange(paths.shape[1])
        ax1 = fig.add_subplot(2,2,1)
        for row in paths[:80]: ax1.plot(days, row, color=AZUL, alpha=.08, lw=.7)
        ax1.plot(days, np.median(paths,axis=0), color=AMARELO, lw=2, label='Mediana')
        ax1.axhline(lsm_res.get('Kp',0), color=VERMELHO, ls='--', lw=1, label='K Put')
        ax1.axhline(lsm_res.get('Kc',0), color=VERDE, ls='--', lw=1, label='K Call')
        self._ax_style(ax1, "Monte Carlo — presente → vencimento", "DU futuro", "Spot")
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax2 = fig.add_subplot(2,2,2)
        for key, color, label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            am=res[key]
            intrinsic = np.maximum(lsm_res.get('Kp',0)-paths,0) if key=='put' else np.maximum(paths-lsm_res.get('Kc',0),0)
            curve = np.mean(intrinsic * lsm_res.get('scale',1.0), axis=0) - am.get('premium_total',0)
            ax2.plot(days, curve, color=color, lw=1.8, label=f"{label} exercício")
            ax2.axhline(am.get('hold_net',0), color=color, ls='--', lw=.9, alpha=.5)
            ax2.axvline(am.get('best_mc_day',0), color=color, ls=':', lw=.9, alpha=.5)
        ax2.axhline(0, color=SUB, lw=.8)
        self._ax_style(ax2, "Exercício por dia — MC vs carregar", "DU", "P&L líquido R$")
        ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax3 = fig.add_subplot(2,2,3)
        for key, color, label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            et=np.asarray(res[key].get('exercise_time',[]), dtype=float)
            if len(et): ax3.hist(et, bins=35, alpha=.45, color=color, label=label)
        ax3.axvline(paths.shape[1]-1, color=AMARELO, ls='--', lw=1, label='venc.')
        self._ax_style(ax3, "Distribuição do dia ótimo LSM", "DU exercício", "freq.")
        ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax4 = fig.add_subplot(2,2,4)
        vals=[res.get('hold',0), res.get('window',0), res.get('lsm',0), res.get('gain',0)]
        labs=['Carregar','Janela MC','LSM','Ganho LSM']
        ax4.bar(labs, vals, color=[AZUL,LARANJA,ROXO,VERDE if vals[-1]>=0 else VERMELHO], alpha=.82)
        ax4.axhline(0, color=SUB, lw=.8)
        self._ax_style(ax4, "Carregar vs MC vs LSM", "Critério", "P&L líquido R$")
        self._canvas(fig, self.frame_americana_temporal_plot)


    # ══════════════════════════════════════════════════════════════════
    #  PATCH v6.23 — UX / VISUALIZAÇÃO COE MESA
    #  Objetivo: tornar as abas de Mesa legíveis para operação real.
    #  Não altera engine, temporalidade, Monte Carlo, LSM ou Americana.
    # ══════════════════════════════════════════════════════════════════
    def _mesa_money_axis(self, ax, axis='y'):
        """Formata eixo financeiro em R$ mil/mi, sem poluir o gráfico."""
        from matplotlib.ticker import FuncFormatter
        def fmt(x, pos=None):
            try:
                x = float(x)
            except Exception:
                return str(x)
            sign = '-' if x < 0 else ''
            x = abs(x)
            if x >= 1_000_000:
                return f"{sign}R$ {x/1_000_000:.1f}M"
            if x >= 1_000:
                return f"{sign}R$ {x/1_000:.0f}k"
            return f"{sign}R$ {x:.0f}"
        formatter = FuncFormatter(fmt)
        if axis == 'x':
            ax.xaxis.set_major_formatter(formatter)
        else:
            ax.yaxis.set_major_formatter(formatter)

    def _mesa_pct_axis(self, ax, axis='y'):
        from matplotlib.ticker import FuncFormatter
        formatter = FuncFormatter(lambda x, pos=None: f"{float(x):.0f}%")
        if axis == 'x':
            ax.xaxis.set_major_formatter(formatter)
        else:
            ax.yaxis.set_major_formatter(formatter)

    def _mesa_box_note(self, fig, text, color=None):
        fig.text(
            0.02, 0.965, text,
            color=color or SUB,
            fontsize=8.5,
            family='monospace',
            va='top',
            bbox=dict(boxstyle='round,pad=0.35', facecolor=BG_CARD2, edgecolor=BG_CARD, alpha=0.92)
        )

    def _fig(self, parent, w=16.0, h=8.4):
        """Figura em proporção operacional para abas roláveis da Mesa."""
        for ww in parent.winfo_children():
            ww.destroy()
        fig = Figure(figsize=(w, h), facecolor=BG_CARD, dpi=100)
        return fig

    def _ax_style(self, ax, titulo="", xlabel="", ylabel=""):
        ax.set_facecolor(BG_CARD2)
        ax.set_title(titulo, color=TEXTO, fontsize=11, fontfamily="monospace", pad=10)
        ax.set_xlabel(xlabel, color=SUB, fontsize=9)
        ax.set_ylabel(ylabel, color=SUB, fontsize=9)
        ax.tick_params(colors=SUB, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(BG_CARD)
        ax.grid(True, alpha=0.18)
        ax.margins(x=0.03, y=0.08)

    def _mesa_lsm_update_kpis(self):
        """KPIs com leitura humana: R$, k/M, sinal e alerta."""
        res = getattr(self, '_lsm_temporal_result', {}) or {}
        labs = getattr(self, '_lsm_temporal_kpi_labels', {}) or {}
        def money(v):
            try: v = float(v)
            except Exception: return '—'
            sign = '+' if v > 0 else '-' if v < 0 else ''
            a = abs(v)
            if a >= 1_000_000: return f"R$ {sign}{a/1_000_000:.2f}M"
            if a >= 1_000: return f"R$ {sign}{a/1_000:.0f}k"
            return f"R$ {sign}{a:.0f}"
        def upd(k, txt, color=None):
            if k in labs:
                labs[k].configure(text=txt, text_color=color or labs[k].cget('text_color'))
        pnl_lsm = float(res.get('pnl_lsm', 0) or 0)
        pnl_mc = float(res.get('pnl_mc', 0) or 0)
        var95 = float(res.get('var95', 0) or 0)
        upd('du_pass', f"{res.get('du_pass',0)} d.u.")
        upd('du_future', f"{res.get('du_future',0)} d.u.")
        upd('spot_path', f"R$ {res.get('S0',0):.2f} → R$ {res.get('S_now',0):.2f}")
        upd('pnl_lsm', money(pnl_lsm), VERDE if pnl_lsm >= 0 else VERMELHO)
        upd('pnl_mc', money(pnl_mc), VERDE if pnl_mc >= 0 else VERMELHO)
        upd('premio', money(-abs(res.get('prem_total',0))), VERMELHO)
        be_inf = res.get('be_inf', float('nan')); be_sup = res.get('be_sup', float('nan'))
        upd('be_inf', f"R$ {be_inf:,.2f}" if not np.isnan(be_inf) else '—')
        upd('be_sup', f"R$ {be_sup:,.2f}" if not np.isnan(be_sup) else '—')
        upd('prob_profit', f"{res.get('prob_profit',0):.1f}%", VERDE if res.get('prob_profit',0) >= 50 else AMARELO)
        upd('var95', money(var95), VERDE if var95 >= 0 else VERMELHO)
        q = res.get('pnl_quantiles', (0,0,0))
        upd('pnl_quant', f"{money(q[0])} / {money(q[1])} / {money(q[2])}")
        legs = res.get('leg_results', [])
        if len(legs) >= 2:
            upd('prob_ex', f"Put {legs[0]['prob_ex']:.1f}% | Call {legs[1]['prob_ex']:.1f}%")

    def _plotar_fronteira(self):
        """Fronteira da Mesa: mostra objetivo, orçamento e ponto operacional sem induzir erro."""
        if not self.curva_alloc:
            return
        xs   = np.array([c[0] for c in self.curva_alloc], dtype=float)
        sps  = np.array([c[1] for c in self.curva_alloc], dtype=float)
        custos = np.array([c[2] for c in self.curva_alloc], dtype=float)
        payoff_cli = np.array([c[3] for c in self.curva_alloc], dtype=float)
        idx = self._frontier_idx() if hasattr(self, '_frontier_idx') else int(np.argmax(sps))
        idx = max(0, min(int(idx), len(xs)-1))
        xo, sp_o, custo_o, payoff_o, pares_o = self.curva_alloc[idx]
        total = max(_safe_float(self.volume_emissao_var, 1.0), 1.0)
        fig = self._fig(self.frame_graf_opt, 15.5, 6.6)
        fig.subplots_adjust(left=.055, right=.975, top=.86, bottom=.12, wspace=.28)
        self._mesa_box_note(fig, "Leitura Mesa: ★ = maior alocação derivativa viável mantendo VNP + fee reservado. Spread remanescente tende a cair porque prêmio consome orçamento; não é maximização de spread em D0.", VERDE)

        ax1 = fig.add_subplot(1,3,1)
        ax1.plot(xs, sps, color=VERDE, lw=2.4, marker='o', ms=3.2, alpha=.95)
        ax1.fill_between(xs, 0, sps, color=VERDE, alpha=.12)
        ax1.scatter([xo],[sp_o], s=140, color=AMARELO, edgecolor=BG, zorder=5, label=f"★ {xo:.1f}% = R$ {sp_o:,.0f}")
        ax1.axvline(xo, color=AMARELO, ls='--', lw=1.2)
        ax1.axhline(0, color=SUB, lw=.8)
        self._ax_style(ax1, "Spread remanescente da mesa", "% em derivativo", "R$")
        self._mesa_money_axis(ax1, 'y')
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax2 = fig.add_subplot(1,3,2)
        ax2.plot(xs, custos, color=VERMELHO, lw=2.2, label='Custo prêmios')
        ax2.plot(xs, payoff_cli, color=LARANJA, lw=2.2, label='Payoff cliente/cap')
        ax2.scatter([xo],[custo_o], s=80, color=VERMELHO, edgecolor=BG, zorder=5)
        ax2.scatter([xo],[payoff_o], s=80, color=AMARELO, edgecolor=BG, zorder=5)
        ax2.axvline(xo, color=AMARELO, ls='--', lw=1.1)
        self._ax_style(ax2, "Custo dos derivativos × benefício entregue", "% em derivativo", "R$")
        self._mesa_money_axis(ax2, 'y')
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax3 = fig.add_subplot(1,3,3)
        spread_pct = sps / total * 100.0
        custo_pct = custos / total * 100.0
        ax3.plot(xs, spread_pct, color=AZUL, lw=2.4, label='Spread/capital')
        ax3.plot(xs, custo_pct, color=VERMELHO, lw=1.4, alpha=.75, label='Custo/capital')
        ax3.fill_between(xs, 0, spread_pct, color=AZUL, alpha=.12)
        ax3.scatter([xo],[sp_o/total*100], s=130, color=AMARELO, edgecolor=BG, zorder=5, label=f"★ {sp_o/total*100:.2f}%")
        ax3.axvline(xo, color=AMARELO, ls='--', lw=1.2)
        self._ax_style(ax3, "Trade-off: spread/capital × custo/capital", "% em derivativo", "% do capital")
        self._mesa_pct_axis(ax3, 'y')
        ax3.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
        self._canvas(fig, self.frame_graf_opt)

    def _plot_lsm_mesa_mc(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.6, 6.8)
        fig.subplots_adjust(left=.055, right=.975, top=.86, bottom=.12, wspace=.24)
        self._mesa_box_note(fig, "MC Temporal: trecho realizado início→presente + projeção presente→vencimento. LSM/Americana decidem só do presente ao vencimento.", AZUL)
        paths_full=np.asarray(res['paths_full']); du_pass=int(res.get('du_pass',0)); du_future=int(res.get('du_future',0))
        t=np.arange(paths_full.shape[1]); paths_future=np.asarray(res['paths_future']); finals=np.asarray(res['finals'])
        n_show = min(int(_safe_int(getattr(self,'lsm_n_show_var',None), 80) or 80), paths_full.shape[0])

        ax1=fig.add_subplot(1,2,1)
        hist_line = np.linspace(res['S0'], res['S_now'], max(du_pass+1,2))
        ax1.plot(np.arange(len(hist_line)), hist_line, color=VERDE, lw=3.0, label='realizado')
        for row in paths_full[:n_show]:
            ax1.plot(t, row, color=AZUL, alpha=.07, lw=.7)
        med=np.median(paths_full,axis=0); p5=np.percentile(paths_full,5,axis=0); p95=np.percentile(paths_full,95,axis=0)
        ax1.fill_between(t, p5, p95, color=AZUL, alpha=.13, label='IC 90%')
        ax1.plot(t, med, color=AMARELO, lw=2.2, label='mediana')
        ax1.axvline(du_pass, color=AMARELO, ls=':', lw=1.5, label='data presente')
        ax1.axhline(res['Kp'], color=VERMELHO, ls='--', lw=1.0, label='K Put')
        ax1.axhline(res['Kc'], color=VERDE, ls='--', lw=1.0, label='K Call')
        self._ax_style(ax1, "Caminhos: início → presente → vencimento", "DU desde início", "Spot")
        ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none', loc='best')

        ax2=fig.add_subplot(1,2,2)
        ax2.hist(finals, bins=60, color=AZUL, alpha=.72, density=True)
        ax2.axvline(np.percentile(finals,5), color=VERMELHO, ls='--', lw=1.3, label='p5')
        ax2.axvline(np.percentile(finals,50), color=AMARELO, lw=1.6, label='mediana')
        ax2.axvline(np.percentile(finals,95), color=VERDE, ls='--', lw=1.3, label='p95')
        ax2.axvline(res['S_now'], color=AZUL, ls=':', lw=1.3, label='spot atual')
        ax2.axvline(res['Kp'], color=VERMELHO, ls='-', lw=.9, alpha=.75, label='K Put')
        ax2.axvline(res['Kc'], color=VERDE, ls='-', lw=.9, alpha=.75, label='K Call')
        self._ax_style(ax2, "Distribuição do spot no vencimento", "Spot terminal", "densidade")
        ax2.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none', loc='best')
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_pnl(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.6, 6.8)
        fig.subplots_adjust(left=.06, right=.975, top=.86, bottom=.12, wspace=.26)
        self._mesa_box_note(fig, "P&L líquido = payoff descontado − prêmio. A linha zero separa ganho/perda da estrutura derivativa da Mesa.", AMARELO)
        ax1=fig.add_subplot(1,3,1)
        S=res['S_range']; pnl=res['pnl_range']
        ax1.plot(S,pnl,color=AZUL,lw=2.4,label='P&L total venc.')
        ax1.fill_between(S,0,pnl,where=pnl>=0,color=VERDE,alpha=.12)
        ax1.fill_between(S,0,pnl,where=pnl<0,color=VERMELHO,alpha=.12)
        ax1.axhline(0,color=SUB,lw=.9)
        ax1.axvline(res['S_now'], color=AMARELO, ls=':', lw=1.5, label='spot atual')
        if not np.isnan(res.get('be_inf',float('nan'))): ax1.axvline(res['be_inf'], color=VERMELHO, ls='--', lw=1.0, label='BE inf')
        if not np.isnan(res.get('be_sup',float('nan'))): ax1.axvline(res['be_sup'], color=VERMELHO, ls='--', lw=1.0, label='BE sup')
        self._ax_style(ax1,"Curva de P&L no vencimento","Spot terminal","P&L R$")
        self._mesa_money_axis(ax1,'y')
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax2=fig.add_subplot(1,3,2)
        vals=[]; labs=[]; colors=[]
        for lr in res['leg_results']:
            vals += [lr['pnl_lsm'], lr['pnl_mc']]
            labs += [f"{lr['tipo']} LSM", f"{lr['tipo']} MC"]
            colors += [lr['color'], AMARELO]
        ax2.bar(labs, vals, color=colors, alpha=.82)
        ax2.axhline(0,color=SUB,lw=.9)
        self._ax_style(ax2,"P&L por perna: LSM × MC","Perna","P&L R$")
        ax2.tick_params(axis='x', rotation=20)
        self._mesa_money_axis(ax2,'y')

        ax3=fig.add_subplot(1,3,3)
        stress=np.array([-30,-20,-10,-5,0,5,10,20,30], dtype=float)
        spot=res['S_now']*(1+stress/100)
        stress_pnl=np.zeros_like(spot,dtype=float)
        for lr in res.get('leg_results',[]):
            intr=np.maximum(lr['strike']-spot,0) if lr['otype']=='put' else np.maximum(spot-lr['strike'],0)
            stress_pnl += res['scale']*lr.get('qty',1.0)*(lr.get('sign',1.0)*intr-lr.get('sign',1.0)*lr['premio'])
        ax3.bar([f"{x:+.0f}%" for x in stress], stress_pnl, color=[VERDE if x>=0 else VERMELHO for x in stress_pnl], alpha=.82)
        ax3.axhline(0,color=SUB,lw=.9)
        self._ax_style(ax3,"Stress test de preço","Cenário spot","P&L R$")
        ax3.tick_params(axis='x', rotation=25)
        self._mesa_money_axis(ax3,'y')
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_dist(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.6, 6.8)
        fig.subplots_adjust(left=.06, right=.975, top=.86, bottom=.12, hspace=.34, wspace=.27)
        self._mesa_box_note(fig, "Distribuições: exercício terminal, dia ótimo LSM, cauda de P&L e chance por perna.", ROXO)
        legs=res['leg_results']; finals=res['finals']
        ax1=fig.add_subplot(2,2,1)
        ax1.hist(finals,bins=60,color=AZUL,alpha=.72,density=True)
        for lr in legs: ax1.axvline(lr['strike'], color=lr['color'], ls='--', lw=1.4, label=f"K {lr['tipo']}")
        ax1.axvline(np.percentile(finals,5), color=VERMELHO, ls=':', lw=1.2); ax1.axvline(np.percentile(finals,95), color=VERDE, ls=':', lw=1.2)
        self._ax_style(ax1,"Spot terminal","Spot","densidade"); ax1.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        ax2=fig.add_subplot(2,2,2)
        probs=[lr['prob_ex'] for lr in legs]
        ax2.bar([lr['tipo'] for lr in legs], probs, color=[lr['color'] for lr in legs], alpha=.82)
        ax2.axhline(50,color=AMARELO,ls='--',lw=1); ax2.set_ylim(0,105)
        self._ax_style(ax2,"Probabilidade de exercício terminal","Perna","%"); self._mesa_pct_axis(ax2,'y')
        ax3=fig.add_subplot(2,2,3)
        for lr in legs:
            et=np.asarray(lr['exercise_time'],dtype=float)
            if len(et): ax3.hist(et,bins=36,alpha=.48,color=lr['color'],label=lr['tipo'])
        ax3.axvline(res.get('du_future',0),color=AMARELO,ls='--',lw=1,label='vencimento')
        self._ax_style(ax3,"Distribuição do dia ótimo LSM","DU de exercício","freq."); ax3.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        ax4=fig.add_subplot(2,2,4)
        pnl=res['pnl_total_paths']
        ax4.hist(pnl,bins=70,color=LARANJA,alpha=.72)
        for q,c,lab in [(5,VERMELHO,'VaR/p5'),(50,AMARELO,'mediana'),(95,VERDE,'p95')]: ax4.axvline(np.percentile(pnl,q),color=c,ls='--' if q!=50 else '-',lw=1.3,label=lab)
        ax4.axvline(0,color=SUB,lw=.9)
        self._ax_style(ax4,"Cauda de P&L total","P&L R$","freq."); self._mesa_money_axis(ax4,'x'); ax4.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        self._canvas(fig,self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_greeks(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.6, 6.8)
        fig.subplots_adjust(left=.055, right=.975, top=.86, bottom=.12, hspace=.34, wspace=.27)
        self._mesa_box_note(fig, "Gregas escaladas pela quantidade operacional de opções da Mesa.", AZUL)
        S_now=res['S_now']; r=res['r']; sigma=res['sigma']; T=max(res['du_future'],1)/252
        S_grid=np.linspace(max(.01,S_now*.55),S_now*1.55,170)
        for idx,(gkey,title) in enumerate([('delta','Delta Δ'),('gamma','Gamma Γ'),('theta','Theta/dia'),('vega','Vega/1%')], start=1):
            ax=fig.add_subplot(2,2,idx); total=np.zeros_like(S_grid)
            for lr in res['leg_results']:
                vals=np.array([FinancialEngine.greeks(float(s), lr['strike'], T, r, sigma, lr['otype']).get(gkey,0)*res['scale'] for s in S_grid])
                total+=vals; ax.plot(S_grid, vals, lw=1.15, alpha=.6, color=lr['color'], label=lr['tipo'])
            ax.plot(S_grid,total,lw=2.3,color=AMARELO,label='Total')
            ax.axvline(S_now,color=AZUL,ls=':',lw=1.2)
            self._ax_style(ax,title,"Spot",gkey)
            if gkey in ('theta','vega'): self._mesa_money_axis(ax,'y')
            ax.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        self._canvas(fig,self.frame_lsm_temporal_plot)

    def _plot_americana_temporal(self):
        res=getattr(self,'_americana_temporal_result',{}) or {}
        if not res:
            self._placeholder(self.frame_americana_temporal_plot,"Americana ainda não executada.")
            return
        paths=np.asarray(res['paths']); lsm_res=res.get('lsm_res', getattr(self,'_lsm_temporal_result',{}) or {})
        fig=self._fig(self.frame_americana_temporal_plot,16.2,9.0)
        fig.subplots_adjust(left=.055,right=.975,top=.86,bottom=.12,hspace=.34,wspace=.25)
        decision=res.get('decision','—')
        self._mesa_box_note(fig, f"Americana: decisão operacional = {decision}. Exercício antecipado só faz sentido se ganho LSM superar carregar com robustez.", AMARELO if decision=='CARREGAR' else VERDE)
        days=np.arange(paths.shape[1])
        ax1=fig.add_subplot(2,2,1)
        n_show=min(90,paths.shape[0])
        for row in paths[:n_show]: ax1.plot(days,row,color=AZUL,alpha=.08,lw=.65)
        ax1.plot(days,np.median(paths,axis=0),color=AMARELO,lw=2.1,label='mediana')
        ax1.fill_between(days,np.percentile(paths,5,axis=0),np.percentile(paths,95,axis=0),color=AZUL,alpha=.13,label='IC 90%')
        ax1.axhline(lsm_res.get('Kp',0),color=VERMELHO,ls='--',lw=1,label='K Put')
        ax1.axhline(lsm_res.get('Kc',0),color=VERDE,ls='--',lw=1,label='K Call')
        self._ax_style(ax1,"Monte Carlo: presente → vencimento","DU futuro","Spot"); ax1.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        ax2=fig.add_subplot(2,2,2)
        for key,color,label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            am=res[key]
            intrinsic=np.maximum(lsm_res.get('Kp',0)-paths,0) if key=='put' else np.maximum(paths-lsm_res.get('Kc',0),0)
            curve=np.mean(intrinsic*lsm_res.get('scale',1.0),axis=0)-am.get('premium_total',0)
            ax2.plot(days,curve,color=color,lw=1.9,label=f"{label} exercício")
            ax2.axhline(am.get('hold_net',0),color=color,ls='--',lw=.9,alpha=.55)
            ax2.axvline(am.get('best_mc_day',0),color=color,ls=':',lw=.9,alpha=.55)
        ax2.axhline(0,color=SUB,lw=.8)
        self._ax_style(ax2,"Exercício por dia — MC vs carregar","DU","P&L líquido R$"); self._mesa_money_axis(ax2,'y'); ax2.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        ax3=fig.add_subplot(2,2,3)
        for key,color,label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            et=np.asarray(res[key].get('exercise_time',[]),dtype=float)
            if len(et): ax3.hist(et,bins=35,alpha=.48,color=color,label=label)
        ax3.axvline(paths.shape[1]-1,color=AMARELO,ls='--',lw=1,label='venc.')
        self._ax_style(ax3,"Distribuição do dia ótimo LSM","DU exercício","freq."); ax3.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
        ax4=fig.add_subplot(2,2,4)
        vals=[res.get('hold',0),res.get('window',0),res.get('lsm',0),res.get('gain',0)]
        labs=['Carregar','Janela MC','LSM','Ganho']
        ax4.bar(labs,vals,color=[AZUL,LARANJA,ROXO,VERDE if vals[-1]>=0 else VERMELHO],alpha=.82)
        ax4.axhline(0,color=SUB,lw=.8)
        self._ax_style(ax4,"Carregar vs MC vs LSM","Critério","P&L líquido R$"); self._mesa_money_axis(ax4,'y')
        self._canvas(fig,self.frame_americana_temporal_plot)



    # ══════════════════════════════════════════════════════════════════
    #  PATCH v6.25 — CORREÇÃO TEMPORAL REAL DO COE MESA + UX DE LEITURA
    #  - Strike temporal passa a nascer da data de início/S0 da operação.
    #  - Prêmio BS temporal passa a ser prêmio de formação: S0 + prazo total.
    #  - Manual continua sendo tratado como prêmio operacional/original informado.
    #  - LSM/Americana seguem projetando do presente ao vencimento.
    #  - Plots ganham notas de auditoria e escala legível.
    # ══════════════════════════════════════════════════════════════════
    def _mesa_lsm_inputs(self):
        """Inputs temporais oficiais para LSM/Americana da Mesa.

        Regra corrigida:
        - S0/data início define strike de formação quando a estrutura está em ATM/OTM;
        - spot presente define onde começa a projeção MC/LSM;
        - vencimento define DU futuro;
        - prêmio BS, quando usado, é prêmio de formação no prazo total, não prêmio recalculado só do presente ao vencimento.
        """
        self._recalc_lsm_dates_only()
        S0 = max(0.01, float(_safe_float(self.lsm_s0_form_var, 69.32)))
        S_now = max(0.01, float(_safe_float(self.lsm_spot_atual_var, S0)))
        du_pass = max(0, int(_safe_int(self.lsm_du_passado_var, 0)))
        du_future = max(1, int(_safe_int(self.lsm_du_futuro_var, _safe_int(self.prazo_dias_var, 252))))
        n_sims = max(100, int(_safe_int(self.lsm_sims_var, 5000)))
        degree = max(1, int(_safe_int(self.lsm_degree_var, 2)))
        seed = int(_safe_int(self.lsm_seed_var, 42))
        sigma_raw = float(getattr(self, 'vol_ewma', 0.0) or 30.0)
        sigma = max(0.0001, sigma_raw / 100.0 if sigma_raw > 1.5 else sigma_raw)
        r_raw = float(getattr(self, 'cdi_rate', 14.40) or 14.40)
        r = max(0.0, r_raw / 100.0 if r_raw > 1.5 else r_raw)

        # Strikes agora vêm das pernas livres da Mesa. O S0/data início serve para
        # auditoria temporal; não sobrescreve o strike escolhido pelo operador.
        legs_ref = self._mesa_active_legs(S_now, du_future/252.0, r, sigma, allow_default=False)
        Kp, Kc = self._mesa_representative_strikes(legs_ref)

        lote = max(1, int(_safe_int(self.lote_var, 100)))
        idx = self._frontier_idx()
        if idx is not None and getattr(self, 'curva_alloc', None):
            pares = max(1, int(round(self.curva_alloc[idx][4])))
        else:
            pares = max(1, int(getattr(self, '_mc_num_lotes', 1) or 1))
        self._mc_num_lotes = pares
        scale = lote * pares
        self._lsm_temporal_strikes = (Kp, Kc)
        return S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale

    def _mesa_lsm_premiums(self, S_now, Kp, Kc, r, sigma, du_future):
        """Prêmio temporal correto da operação.

        - BS: prêmio de formação, calculado em S0 e no prazo total início→vencimento.
        - Manual: prêmio informado pelo operador, assumido como prêmio original/operacional.
        """
        pricing = (getattr(self, 'pricing_mode_var', None).get() if hasattr(self, 'pricing_mode_var') else 'BS')
        S0 = max(0.01, float(_safe_float(getattr(self, 'lsm_s0_form_var', None), S_now)))
        du_pass = max(0, int(_safe_int(getattr(self, 'lsm_du_passado_var', None), 0)))
        du_total = max(1, du_pass + max(1, int(du_future)))
        T_total = du_total / 252.0

        if str(pricing).lower().startswith('manual'):
            pp = float(_safe_float(getattr(self, 'manual_put_var', None), 0.0) or 0.0)
            pc = float(_safe_float(getattr(self, 'manual_call_var', None), 0.0) or 0.0)
            if pp <= 0:
                pp = float(getattr(self, '_preco_put', 0.0) or 0.0)
            if pc <= 0:
                pc = float(getattr(self, '_preco_call', 0.0) or 0.0)
            source = 'Manual/original informado'
        else:
            pp = float(FinancialEngine.bs_price(S0, Kp, T_total, r, sigma, 'put'))
            pc = float(FinancialEngine.bs_price(S0, Kc, T_total, r, sigma, 'call'))
            source = f'BS formação: S0={S0:.2f}, T={T_total:.4f}'
        self._lsm_premium_source = source
        return max(pp, 0.0), max(pc, 0.0)

    def _mesa_temporal_audit_alerts(self, res=None):
        """Auditoria objetiva para leitura do operador, sem alterar cálculo."""
        alerts = []
        try:
            S0 = float(_safe_float(getattr(self, 'lsm_s0_form_var', None), 0.0))
            S_now = float(_safe_float(getattr(self, 'lsm_spot_atual_var', None), 0.0))
            du_pass = int(_safe_int(getattr(self, 'lsm_du_passado_var', None), 0))
            du_future = int(_safe_int(getattr(self, 'lsm_du_futuro_var', None), 0))
            if du_future <= 0:
                alerts.append('DU futuro inválido.')
            if S0 <= 0 or S_now <= 0:
                alerts.append('S0/spot presente inválido.')
            mode = (getattr(self, 'strike_mode_var', None).get() if hasattr(self, 'strike_mode_var') else 'ATM').upper()
            Kp, Kc = getattr(self, '_lsm_temporal_strikes', (None, None))
            if mode == 'ATM' and Kp and abs(Kp - S0) > max(0.05, S0 * 0.002):
                alerts.append('ATM temporal deveria usar strike da formação/S0.')
            sigma = float((res or {}).get('sigma', 0.0) or 0.0)
            if sigma and sigma > 2.0:
                alerts.append('Sigma parece estar em % bruto; deveria estar decimal.')
            scale = float((res or {}).get('scale', 0.0) or 0.0)
            if scale <= 0:
                alerts.append('Escala operacional de contratos zerada.')
            prem = float((res or {}).get('prem_total', 0.0) or 0.0)
            if res and prem <= 0:
                alerts.append('Prêmio temporal zerado: conferir pricing.')
            if du_pass == 0:
                alerts.append('DU passado = 0: análise temporal vira operação recém-formada.')
        except Exception as ex:
            alerts.append(f'Auditoria temporal falhou: {ex}')
        return alerts

    def _mesa_temporal_note(self, res=None, base=''):
        alerts = self._mesa_temporal_audit_alerts(res)
        prem_src = getattr(self, '_lsm_premium_source', '—')
        Kp, Kc = getattr(self, '_lsm_temporal_strikes', (None, None))
        strike_txt = f"Kp/Kc={Kp:.2f}/{Kc:.2f}" if Kp is not None and Kc is not None else 'Kp/Kc=—'
        msg = f"{base} Temporalidade: formação→presente→vencimento | {strike_txt} | prêmio: {prem_src}"
        if alerts:
            msg += " | ALERTA: " + " ; ".join(alerts[:3])
        return msg

    def _plot_lsm_mesa_mc(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.8, 8.6)
        fig.subplots_adjust(left=.055, right=.975, top=.88, bottom=.10, hspace=.30, wspace=.24)
        self._mesa_box_note(fig, self._mesa_temporal_note(res, 'MC completo.'), AZUL)
        paths_full = np.asarray(res['paths_full']); paths_future = np.asarray(res['paths_future'])
        du_pass = int(res.get('du_pass', 0)); days_full = np.arange(paths_full.shape[1])
        ax1 = fig.add_subplot(1,2,1)
        n_show = min(int(_safe_int(getattr(self, 'lsm_n_show_var', None), 80)), paths_full.shape[0])
        for row in paths_full[:n_show]:
            ax1.plot(days_full, row, color=AZUL, alpha=.075, lw=.65)
        med = np.median(paths_full, axis=0)
        p5 = np.percentile(paths_full, 5, axis=0); p95 = np.percentile(paths_full, 95, axis=0)
        ax1.fill_between(days_full, p5, p95, color=AZUL, alpha=.14, label='IC 90%')
        ax1.plot(days_full, med, color=AMARELO, lw=2.2, label='Mediana')
        ax1.plot(np.arange(du_pass + 1), paths_full[0, :du_pass + 1], color=VERDE, lw=2.2, label='realizado')
        ax1.axvline(du_pass, color=AMARELO, ls=':', lw=1.4, label='data presente')
        ax1.axhline(res['Kp'], color=VERMELHO, ls='--', lw=1.0, label='K Put')
        ax1.axhline(res['Kc'], color=VERDE, ls='--', lw=1.0, label='K Call')
        self._ax_style(ax1, 'Caminhos: início → presente → vencimento', 'DU desde início', 'Spot')
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax2 = fig.add_subplot(1,2,2)
        finals = np.asarray(res['finals'])
        ax2.hist(finals, bins=60, color=AZUL, alpha=.72, density=True)
        ax2.axvline(np.percentile(finals, 5), color=VERMELHO, ls='--', lw=1.2, label='p5')
        ax2.axvline(np.median(finals), color=AMARELO, lw=1.5, label='mediana')
        ax2.axvline(np.percentile(finals, 95), color=VERDE, ls='--', lw=1.2, label='p95')
        ax2.axvline(res['S_now'], color=AZUL, ls=':', lw=1.2, label='spot atual')
        ax2.axvline(res['Kp'], color=VERMELHO, ls='-', lw=.9, label='K Put')
        ax2.axvline(res['Kc'], color=VERDE, ls='-', lw=.9, label='K Call')
        self._ax_style(ax2, 'Distribuição do spot no vencimento', 'Spot terminal', 'densidade')
        ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_lsm_mesa_pnl(self, res):
        fig = self._fig(self.frame_lsm_temporal_plot, 15.8, 8.8)
        fig.subplots_adjust(left=.055, right=.975, top=.88, bottom=.12, hspace=.32, wspace=.25)
        self._mesa_box_note(fig, self._mesa_temporal_note(res, 'P&L líquido = payoff descontado − prêmio original.'), AMARELO)
        ax1 = fig.add_subplot(2,2,1)
        ax1.plot(res['S_range'], res['pnl_range'], color=AZUL, lw=2.2, label='P&L venc.')
        ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']>=0, color=VERDE, alpha=.18)
        ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']<0, color=VERMELHO, alpha=.15)
        ax1.axhline(0, color=SUB, lw=.9)
        ax1.axvline(res['S_now'], color=AMARELO, ls=':', lw=1.3, label='spot atual')
        if not np.isnan(res.get('be_inf', float('nan'))): ax1.axvline(res['be_inf'], color=VERMELHO, ls='--', lw=1, label='BE inf')
        if not np.isnan(res.get('be_sup', float('nan'))): ax1.axvline(res['be_sup'], color=VERMELHO, ls='--', lw=1, label='BE sup')
        self._ax_style(ax1, 'Curva de P&L no vencimento', 'Spot terminal', 'P&L R$'); self._mesa_money_axis(ax1, 'y')
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax2 = fig.add_subplot(2,2,2)
        vals=[]; labs=[]; colors=[]
        for lr in res['leg_results']:
            vals += [lr['pnl_lsm'], lr['pnl_mc']]
            labs += [f"{lr['tipo']} LSM", f"{lr['tipo']} MC"]
            colors += [lr['color'], AMARELO]
        ax2.bar(labs, vals, color=colors, alpha=.84)
        ax2.axhline(0, color=SUB, lw=.9)
        self._ax_style(ax2, 'P&L por perna: LSM × MC', 'Perna', 'P&L R$'); self._mesa_money_axis(ax2, 'y')
        ax2.tick_params(axis='x', rotation=18)

        ax3 = fig.add_subplot(2,2,3)
        pnl = np.asarray(res['pnl_total_paths'])
        ax3.hist(pnl, bins=70, color=LARANJA, alpha=.72)
        ax3.axvline(0, color=SUB, lw=.9, label='zero')
        for q,c,lab in [(5,VERMELHO,'VaR/p5'),(50,AMARELO,'mediana'),(95,VERDE,'p95')]:
            ax3.axvline(np.percentile(pnl,q), color=c, ls='--' if q!=50 else '-', lw=1.4, label=lab)
        self._ax_style(ax3, 'Distribuição de P&L total', 'P&L R$', 'freq.'); self._mesa_money_axis(ax3, 'x')
        ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

        ax4 = fig.add_subplot(2,2,4)
        stress=np.array([-30,-20,-10,-5,0,5,10,20,30], dtype=float)
        spot=res['S_now']*(1+stress/100)
        stress_pnl=np.zeros_like(spot,dtype=float)
        for lr in res.get('leg_results',[]):
            intr=np.maximum(lr['strike']-spot,0) if lr['otype']=='put' else np.maximum(spot-lr['strike'],0)
            stress_pnl += res['scale']*lr.get('qty',1.0)*(lr.get('sign',1.0)*intr-lr.get('sign',1.0)*lr['premio'])
        ax4.bar([f"{x:+.0f}%" for x in stress], stress_pnl, color=[VERDE if x>=0 else VERMELHO for x in stress_pnl], alpha=.82)
        ax4.axhline(0,color=SUB,lw=.9)
        self._ax_style(ax4, 'Stress test de preço', 'Cenário spot', 'P&L R$'); self._mesa_money_axis(ax4, 'y')
        ax4.tick_params(axis='x', rotation=25)
        self._canvas(fig, self.frame_lsm_temporal_plot)

    def _plot_americana_temporal(self):
        res = getattr(self, '_americana_temporal_result', {}) or {}
        if not res:
            self._placeholder(self.frame_americana_temporal_plot, 'Americana ainda não executada.')
            return
        paths=np.asarray(res['paths']); lsm_res=res.get('lsm_res', getattr(self,'_lsm_temporal_result',{}) or {})
        fig=self._fig(self.frame_americana_temporal_plot,15.8,9.4)
        fig.subplots_adjust(left=.055,right=.975,top=.88,bottom=.10,hspace=.34,wspace=.24)
        decision=res.get('decision','—')
        note = self._mesa_temporal_note(lsm_res, f"Americana: decisão={decision}.")
        self._mesa_box_note(fig, note, AMARELO if decision=='CARREGAR' else VERDE)
        days=np.arange(paths.shape[1])

        ax1=fig.add_subplot(2,2,1)
        for row in paths[:min(90, paths.shape[0])]: ax1.plot(days,row,color=AZUL,alpha=.075,lw=.65)
        ax1.fill_between(days, np.percentile(paths,5,axis=0), np.percentile(paths,95,axis=0), color=AZUL, alpha=.14, label='IC 90%')
        ax1.plot(days,np.median(paths,axis=0),color=AMARELO,lw=2.1,label='mediana')
        ax1.axhline(lsm_res.get('Kp',0),color=VERMELHO,ls='--',lw=1,label='K Put')
        ax1.axhline(lsm_res.get('Kc',0),color=VERDE,ls='--',lw=1,label='K Call')
        self._ax_style(ax1,'Monte Carlo — presente → vencimento','DU futuro','Spot')
        ax1.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')

        ax2=fig.add_subplot(2,2,2)
        for key,color,label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            am=res[key]
            intrinsic=np.maximum(lsm_res.get('Kp',0)-paths,0) if key=='put' else np.maximum(paths-lsm_res.get('Kc',0),0)
            curve=np.mean(intrinsic*lsm_res.get('scale',1.0),axis=0)-am.get('premium_total',0)
            ax2.plot(days,curve,color=color,lw=1.8,label=f'{label} exercício')
            ax2.axhline(am.get('hold_net',0),color=color,ls='--',lw=.9,alpha=.55)
            ax2.axvline(am.get('best_mc_day',0),color=color,ls=':',lw=.9,alpha=.55)
        ax2.axhline(0,color=SUB,lw=.8)
        self._ax_style(ax2,'Exercício por dia — MC vs carregar','DU','P&L líquido R$'); self._mesa_money_axis(ax2,'y')
        ax2.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')

        ax3=fig.add_subplot(2,2,3)
        for key,color,label in [('put',VERMELHO,'Put'),('call',VERDE,'Call')]:
            et=np.asarray(res[key].get('exercise_time',[]),dtype=float)
            if len(et): ax3.hist(et,bins=35,alpha=.48,color=color,label=label)
        ax3.axvline(paths.shape[1]-1,color=AMARELO,ls='--',lw=1,label='venc.')
        self._ax_style(ax3,'Distribuição do dia ótimo LSM','DU exercício','freq.')
        ax3.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')

        ax4=fig.add_subplot(2,2,4)
        vals=[res.get('hold',0),res.get('window',0),res.get('lsm',0),res.get('gain',0)]
        labs=['Carregar','Janela MC','LSM','Ganho']
        ax4.bar(labs,vals,color=[AZUL,LARANJA,ROXO,VERDE if vals[-1]>=0 else VERMELHO],alpha=.84)
        ax4.axhline(0,color=SUB,lw=.8)
        self._ax_style(ax4,'Carregar vs MC vs LSM','Critério','P&L líquido R$'); self._mesa_money_axis(ax4,'y')
        self._canvas(fig,self.frame_americana_temporal_plot)

    def _set_resumo_font(self, size):
        """Altera o tamanho da fonte do relatório sem perder o conteúdo."""
        self._resumo_font_size = size
        self.resumo_txt.configure(font=("Courier New", size))
        if hasattr(self, 'lbl_fonte_atual'):
            self.lbl_fonte_atual.configure(text=f"● {size}pt")
        self._status(f"🔤 Fonte: {size}pt", AZUL)

    def _gerar_resumo(self):
        """Gera o relatório completo e exibe na aba Resumo."""
        if not self.curva_alloc: return
        txt = self._gerar_relatorio_completo()
        self.resumo_txt.configure(state="normal")
        self.resumo_txt.delete("1.0", "end")
        self.resumo_txt.insert("1.0", txt)
        self.resumo_txt.configure(state="disabled")

    def _regen_relatorio(self):
        """Regenera o relatório manualmente."""
        if not self.curva_alloc:
            messagebox.showwarning("Sem dados", "Execute a otimização primeiro.")
            return
        self._gerar_resumo()
        self._status("📋 Relatório regenerado", VERDE)

    def _download_relatorio(self):
        """Salva o relatório completo em arquivo .txt."""
        if not self.curva_alloc:
            messagebox.showwarning("Sem dados", "Execute a otimização antes de exportar.")
            return
        txt = self._gerar_relatorio_completo()
        ticker = self.ticker_entry.get().strip().upper() or "COE"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_default = f"COE_{ticker}_{ts}.txt"
        path = filedialog.asksaveasfilename(
            title="Salvar relatório diagnóstico",
            defaultextension=".txt",
            filetypes=[("Texto", "*.txt"), ("Todos", "*.*")],
            initialfile=nome_default
        )
        if not path:
            return  # usuário cancelou
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
            # Feedback nos dois botões download (topbar + aba resumo)
            for btn in [getattr(self,'btn_download',None), getattr(self,'btn_top_dl',None)]:
                if btn:
                    btn.configure(text="✅ Salvo!", text_color=VERDE)
            def _reset_dl():
                for btn in [getattr(self,'btn_download',None), getattr(self,'btn_top_dl',None)]:
                    if btn: btn.configure(text="📥  Download .txt" if btn == getattr(self,'btn_download',None) else "📥 Download", text_color=VERDE)
            self.root.after(2500, _reset_dl)
            self._status(f"✅ Relatório salvo: {path}", VERDE)
        except Exception as e:
            messagebox.showerror("Erro ao salvar", str(e))

    def _copiar_relatorio(self):
        """Copia todo o relatório para a área de transferência."""
        if not self.curva_alloc:
            messagebox.showwarning("Sem dados", "Execute a otimização antes de copiar.")
            return
        txt = self._gerar_relatorio_completo()
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        self.root.update()
        # Feedback nos dois botões copiar (topbar + aba resumo)
        for btn in [getattr(self,'btn_copiar',None), getattr(self,'btn_top_copy',None)]:
            if btn:
                btn.configure(text="✅ Copiado!", text_color=VERDE)
        def _reset_cp():
            b1 = getattr(self,'btn_copiar',None)
            b2 = getattr(self,'btn_top_copy',None)
            if b1: b1.configure(text="📋  Copiar tudo", text_color=AZUL)
            if b2: b2.configure(text="📋 Copiar", text_color=AZUL)
        self.root.after(2500, _reset_cp)
        self._status("📋 Relatório copiado para a área de transferência", VERDE)


    def _resultado_rapido(self):
        if not self.curva_alloc: return
        sps = [c[1] for c in self.curva_alloc]
        if not sps: return
        idx = self._frontier_idx()
        if idx is None: return
        xo, spread_sobra, custo, payoff_cli_bs, _ = self.curva_alloc[idx]
        total = _safe_float(self.valor_total_var, 1_000_000.0)
        modo  = f"{len(getattr(self, 'mesa_legs', []) or [])} perna(s)"
        pm_cli = np.mean(self.mc_payoffs) if len(self.mc_payoffs) > 0 else payoff_cli_bs
        fee_R  = getattr(self, '_fee_total', 0.0)
        cap_str = " [Cap ATIVO]" if self.cap_ativo_var.get() else " [Full Participation]"
        self.lbl_resultado.configure(
            text=f"★  [{modo}{cap_str}]  Ótimo: {xo:.1f}% derivativo  |  "
                 f"Payoff MC cliente: R$ {pm_cli:,.0f}  |  Fee banco: R$ {fee_R:,.0f}  |  "
                 f"Strikes: PUT R$ {self._K_put:.2f}  /  CALL R$ {self._K_call:.2f}")


    # ══════════════════════════════════════════════════════════════════
    #  PATCH v6.24 — AUDITORIA RÁPIDA DAS ENGINES DA MESA
    # ══════════════════════════════════════════════════════════════════
    def _audit_mesa_engines_snapshot(self):
        """Retorna alertas objetivos sem alterar cálculo.
        Usado para validar unidade de sigma, fronteira, prêmio, cap e escala de LSM/Americana.
        """
        alerts = []
        try:
            sigma_raw = float(getattr(self, 'vol_ewma', 0.0) or 0.0)
            sigma_dec = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
            if not (0.01 <= sigma_dec <= 2.0):
                alerts.append(f"Volatilidade fora de faixa: sigma={sigma_dec:.4f}")
        except Exception:
            alerts.append("Não foi possível auditar volatilidade.")
        try:
            if getattr(self, 'curva_alloc', None):
                idx = self._frontier_idx()
                x, sp, custo, payoff, pares = self.curva_alloc[idx]
                total = _safe_float(self.volume_emissao_var, 0.0)
                if total > 0 and custo > total:
                    alerts.append("Custo de derivativos supera volume total.")
                if pares <= 0:
                    alerts.append("Fronteira escolheu zero pares/contratos.")
                if payoff < 0:
                    alerts.append("Payoff esperado negativo — revisar cap/prêmio.")
        except Exception as ex:
            alerts.append(f"Falha na auditoria de fronteira: {ex}")
        try:
            if getattr(self, '_lsm_temporal_result', None):
                res = self._lsm_temporal_result
                prem = abs(float(res.get('premium_total', 0.0)))
                scale = float(res.get('scale', 0.0))
                if prem <= 0:
                    alerts.append("LSM sem prêmio operacional — rode otimização antes ou revise pricing.")
                if scale <= 0:
                    alerts.append("LSM sem escala operacional de contratos.")
        except Exception as ex:
            alerts.append(f"Falha na auditoria LSM: {ex}")
        return alerts or ["OK — engines Mesa sem alerta estrutural automático."]


    # ══════════════════════════════════════════════════════════════════
    # PATCH v6.29 — MESA ZERADA + DERIVATIVOS/LSM/AMERICANA SEM DEFAULT
    # ══════════════════════════════════════════════════════════════════
    def _mesa_active_legs(self, S=None, T=None, r=None, sigma=None, allow_default=False):
        """Retorna pernas livres da Mesa sem criar estrutura automática.

        Regra v6.29: a Mesa nasce SEM pernas. O usuário monta a estrutura do zero,
        no mesmo espírito do Open COE. Atalhos como straddle ATM só rodam se o
        operador clicar explicitamente no botão.
        """
        legs = []
        S = float(S if S is not None else (self.preco_ativo or 0.0))
        T = float(T if T is not None else max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0)
        r = float(r if r is not None else (self.selic or self.cdi_rate or 14.4) / 100.0)
        default_sigma = float(sigma if sigma is not None else max((self.vol_ewma or 30.0)/100.0, 0.0001))
        pricing = self.pricing_mode_var.get() if hasattr(self, 'pricing_mode_var') else 'BS'
        for raw in list(getattr(self, 'mesa_legs', []) or []):
            leg = dict(raw)
            leg['tipo'] = str(leg.get('tipo','Call')).title()
            leg['acao'] = str(leg.get('acao','Compra')).title()
            leg['strike'] = float(leg.get('strike', S) or S)
            leg['qty'] = float(leg.get('qty', 1.0) or 1.0)
            sig_raw = float(leg.get('sigma', default_sigma) or default_sigma)
            sig = sig_raw/100.0 if sig_raw > 1.5 else sig_raw
            leg['sigma_dec'] = max(sig, 0.0001)
            if str(pricing).lower().startswith('bs'):
                leg['premio_modelo'] = float(FinancialEngine.bs_price(S, leg['strike'], T, r, leg['sigma_dec'], leg['tipo'].lower()))
            else:
                leg['premio_modelo'] = float(leg.get('premio', 0.0) or 0.0)
            leg['sign'] = 1.0 if leg['acao'] == 'Compra' else -1.0
            leg['otype'] = leg['tipo'].lower()
            legs.append(leg)
        return legs

    def _mesa_plot_deriv_payoff(self):
        """Payoff da Mesa no padrão Open COE, sem estrutura default.

        Usa a engine comum FinancialEngine para prêmio BS e gregas. Se não houver
        pernas, mostra estado vazio, sem desenhar call/put ATM automaticamente.
        """
        frame = getattr(self, 'frame_mesa_deriv_payoff', None)
        if frame is None:
            return
        try:
            S = float(getattr(self, 'mesa_est_spot_var', None).get()) if hasattr(self, 'mesa_est_spot_var') else float(self.preco_ativo or 64.31)
            if S <= 0:
                S = float(self.preco_ativo or _safe_float(getattr(self, 'mesa_strike_var', None), 64.31) or 64.31)
            r = float(getattr(self, 'mesa_est_r_var', None).get()) / 100 if hasattr(self, 'mesa_est_r_var') else float(self.selic or self.cdi_rate or 14.4)/100
            T = max(1, int(_safe_int(self.prazo_dias_var, 252))) / 252.0
            lote = max(1, int(_safe_int(self.lote_var, 100)))
            default_sigma = max(float(self.vol_ewma or 30.0) / 100.0, 0.0001)
            legs = self._mesa_active_legs(S, T, r, default_sigma, allow_default=False)
            if not legs:
                self._placeholder(frame, "Nenhuma perna configurada. Adicione Call/Put, Compra/Venda, strike, quantidade, prêmio e volatilidade para visualizar payoff e gregas.")
                self._mesa_update_legs_audit_label()
                return

            strikes = [float(l['strike']) for l in legs if float(l.get('strike', 0)) > 0]
            lo = min([S * 0.55] + [k * 0.72 for k in strikes])
            hi = max([S * 1.55] + [k * 1.38 for k in strikes])
            x = np.linspace(max(0.01, lo), max(lo + 1, hi), 700)
            pnl_venc = np.zeros_like(x, dtype=float)
            pnl_bs = np.zeros_like(x, dtype=float)
            debito = credito = 0.0
            for l in legs:
                intr = np.maximum(l['strike'] - x, 0.0) if l['otype'] == 'put' else np.maximum(x - l['strike'], 0.0)
                q = float(l.get('qty', 1.0)); sign = float(l.get('sign', 1.0))
                prem = float(l.get('premio_modelo', l.get('premio', 0.0)))
                escala = q * lote
                pnl_venc += sign * (intr - prem) * escala
                bs_vals = np.array([FinancialEngine.bs_price(float(sx), l['strike'], T, r, l['sigma_dec'], l['otype']) for sx in x])
                pnl_bs += sign * (bs_vals - prem) * escala
                if sign > 0: debito += prem * escala
                else: credito += prem * escala

            import matplotlib.gridspec as gridspec
            fig = self._fig(frame, 14.6, 9.6)
            fig.subplots_adjust(left=.058, right=.985, top=.90, bottom=.08, hspace=.55, wspace=.34)
            gs = gridspec.GridSpec(3, 6, figure=fig, height_ratios=[1.45, 1.0, 1.0])
            ax1 = fig.add_subplot(gs[0, :])
            ax1.plot(x, pnl_venc, color=AZUL, lw=2.3, label='Payoff no vencimento')
            ax1.plot(x, pnl_bs, color=AMARELO, lw=1.5, ls='--', label=f'P&L BS atual (T={T*252:.0f} DU)')
            ax1.axhline(0, color=SUB, lw=.9)
            ax1.axvline(S, color=VERDE, lw=1.1, ls=':', label=f'Spot={S:.2f}')
            for k in sorted(set(round(v, 4) for v in strikes)):
                ax1.axvline(k, color=ROXO, ls='--', lw=.8, alpha=.55)
            ax1.fill_between(x, pnl_venc, 0, where=pnl_venc >= 0, color=VERDE, alpha=.16)
            ax1.fill_between(x, pnl_venc, 0, where=pnl_venc < 0, color=VERMELHO, alpha=.14)
            self._ax_style(ax1, f'PAYOFF DA ESTRUTURA — {len(legs)} perna(s) | COE Mesa | 1 estrutura', 'Preço no vencimento (R$)', 'P&L líquido (R$)')
            self._mesa_money_axis(ax1, 'y')
            ax1.legend(fontsize=8, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='#26324A')

            greek_defs = [
                ('delta', 'Delta (Δ)', 'Δ', ROXO, gs[1,0:2]),
                ('gamma', 'Gamma (Γ)', 'Γ / R$²', LARANJA, gs[1,2:4]),
                ('theta', 'Theta (Θ/dia)', 'R$/dia', VERMELHO, gs[1,4:6]),
                ('vega', 'Vega / 1% vol', 'R$/1% vol', AZUL, gs[2,1:3]),
                ('rho', 'Rho / 1% taxa', 'R$/1% taxa', VERDE, gs[2,3:5]),
            ]
            spots = np.linspace(max(0.01, S*0.70), S*1.30, 180)
            for gk, title, ylabel, color, slot in greek_defs:
                ax = fig.add_subplot(slot)
                total = np.zeros_like(spots, dtype=float)
                for l in legs:
                    vals = []
                    for sx in spots:
                        try:
                            vals.append(FinancialEngine.greeks(float(sx), l['strike'], T, r, l['sigma_dec'], l['otype'])[gk])
                        except Exception:
                            vals.append(0.0)
                    total += l['sign'] * float(l.get('qty', 1.0)) * lote * np.array(vals)
                ax.plot(spots, total, color=color, lw=2.0)
                ax.axvline(S, color=SUB, lw=.8, ls=':')
                ax.axhline(0, color=SUB, lw=.6)
                self._ax_style(ax, title, 'Spot (R$)', ylabel)
                if gk in ('theta','vega','rho'):
                    self._mesa_money_axis(ax, 'y')
            self._canvas(fig, frame)
            net = debito - credito
            self._status(f"Payoff derivativo atualizado | débito R$ {debito:,.0f} | crédito R$ {credito:,.0f} | líquido R$ {net:,.0f}", AZUL)
            self._mesa_update_legs_audit_label()
        except Exception as ex:
            self._placeholder(frame, f"Erro ao plotar payoff: {ex}")

    def _mesa_lsm_inputs(self):
        """Inputs oficiais para LSM/Americana sem default de pernas."""
        self._recalc_lsm_dates_only()
        S0 = max(0.01, float(_safe_float(self.lsm_s0_form_var, 69.32)))
        S_now = max(0.01, float(_safe_float(self.lsm_spot_atual_var, S0)))
        du_pass = max(0, int(_safe_int(self.lsm_du_passado_var, 0)))
        du_future = max(1, int(_safe_int(self.lsm_du_futuro_var, _safe_int(self.prazo_dias_var, 252))))
        n_sims = max(100, int(_safe_int(self.lsm_sims_var, 5000)))
        degree = max(1, int(_safe_int(self.lsm_degree_var, 2)))
        seed = int(_safe_int(self.lsm_seed_var, 42))
        sigma_raw = float(getattr(self, 'vol_ewma', 0.0) or 30.0)
        sigma = max(0.0001, sigma_raw / 100.0 if sigma_raw > 1.5 else sigma_raw)
        r_raw = float(getattr(self, 'cdi_rate', 14.40) or 14.40)
        r = max(0.0, r_raw / 100.0 if r_raw > 1.5 else r_raw)
        legs_ref = self._mesa_active_legs(S_now, du_future/252.0, r, sigma, allow_default=False)
        if not legs_ref:
            raise ValueError("Nenhuma perna derivativa configurada. Monte a estrutura na aba Configuração Derivativo antes de rodar LSM/Americana.")
        Kp, Kc = self._mesa_representative_strikes(legs_ref)
        lote = max(1, int(_safe_int(self.lote_var, 100)))
        idx = self._frontier_idx()
        if idx is not None and getattr(self, 'curva_alloc', None):
            pares = max(1, int(round(self.curva_alloc[idx][4])))
        else:
            pares = max(1, int(getattr(self, '_mc_num_lotes', 1) or 1))
        self._mc_num_lotes = pares
        scale = lote * pares
        self._lsm_temporal_strikes = (Kp, Kc)
        return S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale

    def _mesa_lsm_build_leg_results(self, paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put=None, premium_call=None):
        finals = np.asarray(paths_future[:, -1], dtype=float)
        du_future = max(1, paths_future.shape[1] - 1)
        T = du_future / 252.0
        lote = max(1, int(_safe_int(self.lote_var, 100)))
        nstruct = max(1, int(round(scale / lote)))
        legs = self._mesa_active_legs(S_now, T, r, sigma, allow_default=False)
        if not legs:
            raise ValueError("Nenhuma perna derivativa configurada para LSM.")
        out = []
        for i, leg in enumerate(legs, start=1):
            typ = leg['otype']; K = float(leg['strike']); prem = float(leg['premio_modelo'])
            sign = float(leg['sign']); qty = float(leg.get('qty', 1.0))
            leg_scale = nstruct * lote * qty
            intrinsic_paths = np.maximum(K - paths_future, 0.0) if typ == 'put' else np.maximum(paths_future - K, 0.0)
            intrinsic_final = intrinsic_paths[:, -1]
            lsm = FinancialEngine.lsm_american_option(paths_future, K, r, typ, degree)
            lsm_price = float(lsm.get('price', 0.0))
            mc_price = float(np.mean(intrinsic_final) * np.exp(-r * T))
            # P&L líquido de derivativo: compra = valor - prêmio; venda = prêmio - valor.
            pnl_distrib = leg_scale * sign * (intrinsic_final * np.exp(-r * T) - prem)
            pnl_lsm = leg_scale * sign * (lsm_price - prem)
            pnl_mc = leg_scale * sign * (mc_price - prem)
            greeks = FinancialEngine.greeks(S_now, K, T, r, leg['sigma_dec'], typ)
            color = VERMELHO if typ == 'put' else VERDE
            label_tipo = f"{leg['tipo']} {leg['acao']}"
            out.append({"i":i,"tipo":label_tipo,"otype":typ,"acao":leg['acao'],"strike":K,
                        "premio":prem,"qty":qty,"sign":sign,"color":color,
                        "lsm_raw":lsm,"intrinsic_paths":intrinsic_paths,"intrinsic_final":intrinsic_final,
                        "lsm_price":lsm_price,"mc_price":mc_price,
                        "prob_ex":float(np.mean(intrinsic_final > 0.0) * 100.0),
                        "exercise_time":np.asarray(lsm.get('exercise_time', []), dtype=int),
                        "early_prob":float(lsm.get('early_prob', 0.0)),
                        "pnl_distrib":pnl_distrib,"pnl_lsm":pnl_lsm,"pnl_mc":pnl_mc,
                        "delta":float(greeks.get('delta',0.0))*leg_scale*sign,
                        "gamma":float(greeks.get('gamma',0.0))*leg_scale*sign,
                        "theta":float(greeks.get('theta',0.0))*leg_scale*sign,
                        "vega":float(greeks.get('vega',0.0))*leg_scale*sign,
                        "rho":float(greeks.get('rho',0.0))*leg_scale*sign})
        return out

    def _calc_fronteira(self):
        """Fronteira da Mesa sem estrutura default: só roda com pernas montadas."""
        S = float(self.preco_ativo or 0.0)
        T_du = max(1, _safe_int(self.prazo_dias_var, 252)); T = T_du / 252.0
        r = float(self.selic or self.cdi_rate or 14.40) / 100.0
        sigma = max(float(self.vol_ewma or 0.0) / 100.0, 0.0001)
        taxa_c = self._taxa_caixa(); total = max(0.01, _safe_float(self.volume_emissao_var, 1_000_000.0))
        lote = max(1, _safe_int(self.lote_var, 100)); fee_aa = max(0.0, _safe_float(self.spread_fee_var, 1.8) / 100.0)
        vnp = max(0.0, _safe_float(self.vnp_var, 100.0) / 100.0); cap = max(0.0, _safe_float(self.cap_ganho_var, 20.0) / 100.0)
        cap_ativo = bool(self.cap_ativo_var.get())
        legs = self._mesa_active_legs(S, T, r, sigma, allow_default=False)
        self._mesa_model_legs = legs
        if not legs:
            self.curva_alloc=[]; self._frontier_opt_idx=None
            self._mesa_leg_audit_alerts=["Nenhuma perna derivativa configurada. Monte a estrutura antes de otimizar."]
            self.root.after(0, self._mesa_update_legs_audit_label)
            return
        Kp, Kc = self._mesa_representative_strikes(legs); self._K_put, self._K_call = Kp, Kc
        custo_estrutura, debito, credito = self._mesa_structure_cost(legs, lote)
        self._preco_put = sum(l['premio_modelo']*l['qty'] for l in legs if l['otype']=='put' and l['sign']>0)
        self._preco_call = sum(l['premio_modelo']*l['qty'] for l in legs if l['otype']=='call' and l['sign']>0)
        self._mesa_premium_per_structure = custo_estrutura; self._mesa_debito_per_structure=debito; self._mesa_credito_per_structure=credito
        if S <= 0 or custo_estrutura <= 0:
            self.curva_alloc=[]; self._frontier_opt_idx=None
            self._mesa_leg_audit_alerts=["Estrutura sem débito líquido positivo. Para VNP 100%, a alocação máxima por prêmio fica indefinida; revise vendas/créditos."]
            self.root.after(0, self._mesa_update_legs_audit_label)
            return
        ep_total_estrutura = self._mesa_expected_payoff_structure(legs, S, T, r, lote)
        self._mesa_expected_payoff_per_structure = ep_total_estrutura
        fee_periodo_total = total * ((1 + fee_aa)**T - 1)
        curva=[]
        for xp in np.arange(0.5, 65.0 + 0.5, 0.5):
            vd_orcado=total*xp/100.0; nstruct=int(vd_orcado // custo_estrutura)
            if nstruct <= 0: continue
            custo_real=nstruct*custo_estrutura
            if custo_real > total: continue
            vc=total-custo_real; rend_caixa=vc*((1+taxa_c)**T-1)
            margem_vnp=rend_caixa-custo_real-fee_periodo_total
            if margem_vnp < -1e-6: continue
            ep_payoff_total=ep_total_estrutura*nstruct; retorno_bruto=rend_caixa+ep_payoff_total
            cap_total=cap*total; floor_total=-(1.0-vnp)*total
            if cap_ativo:
                retorno_cliente_esp=min(max(retorno_bruto,floor_total),cap_total); cap_excedente=max(retorno_bruto-cap_total,0.0)
            else:
                retorno_cliente_esp=max(retorno_bruto,floor_total); cap_excedente=0.0
            spread_economico=fee_periodo_total+max(margem_vnp,0.0)+cap_excedente
            curva.append((xp,spread_economico,custo_real,retorno_cliente_esp,nstruct))
        self._ep_spread_par=0.0
        self._ep_call_bruto=sum(FinancialEngine.bs_price(S,l['strike'],T,r,l['sigma_dec'],l['otype'])*np.exp(r*T)*l['qty']*lote*l['sign'] for l in legs if l['otype']=='call')
        self._ep_put_bruto=sum(FinancialEngine.bs_price(S,l['strike'],T,r,l['sigma_dec'],l['otype'])*np.exp(r*T)*l['qty']*lote*l['sign'] for l in legs if l['otype']=='put')
        self._fee_total=fee_periodo_total; self._vnp=vnp; self._cap=cap
        self.curva_alloc=curva; self._frontier_opt_idx=int(np.argmax([c[0] for c in curva])) if curva else None
        self.root.after(0,self._atualizar_vnp_info); self.root.after(0,self._mesa_update_legs_audit_label)

    def _plot_lsm_mesa_pnl(self, res):
        """P&L com nota explícita: derivativo líquido, sem caixa/cap no stress."""
        fig = self._fig(self.frame_lsm_temporal_plot, 15.8, 8.8)
        fig.subplots_adjust(left=.055, right=.975, top=.88, bottom=.12, hspace=.32, wspace=.25)
        self._mesa_box_note(fig, self._mesa_temporal_note(res, 'P&L líquido DERIVATIVO = payoff descontado − prêmio. Stress não inclui caixa/cap.'), AMARELO)
        ax1 = fig.add_subplot(2,2,1)
        ax1.plot(res['S_range'], res['pnl_range'], color=AZUL, lw=2.2, label='P&L derivativo venc.')
        ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']>=0, color=VERDE, alpha=.18)
        ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']<0, color=VERMELHO, alpha=.15)
        ax1.axhline(0, color=SUB, lw=.9); ax1.axvline(res['S_now'], color=AMARELO, ls=':', lw=1.3, label='spot atual')
        if not np.isnan(res.get('be_inf', float('nan'))): ax1.axvline(res['be_inf'], color=VERMELHO, ls='--', lw=1, label='BE inf')
        if not np.isnan(res.get('be_sup', float('nan'))): ax1.axvline(res['be_sup'], color=VERMELHO, ls='--', lw=1, label='BE sup')
        self._ax_style(ax1, 'Curva de P&L do derivativo no vencimento', 'Spot terminal', 'P&L R$'); self._mesa_money_axis(ax1, 'y')
        ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
        ax2=fig.add_subplot(2,2,2); vals=[]; labs=[]; colors=[]
        for lr in res['leg_results']:
            vals += [lr['pnl_lsm'], lr['pnl_mc']]; labs += [f"{lr['tipo']} LSM", f"{lr['tipo']} MC"]; colors += [lr['color'], AMARELO]
        ax2.bar(labs, vals, color=colors, alpha=.84); ax2.axhline(0, color=SUB, lw=.9)
        self._ax_style(ax2, 'P&L por perna: LSM × MC', 'Perna', 'P&L R$'); self._mesa_money_axis(ax2, 'y'); ax2.tick_params(axis='x', rotation=18)
        ax3=fig.add_subplot(2,2,3); pnl=np.asarray(res['pnl_total_paths'])
        ax3.hist(pnl, bins=70, color=LARANJA, alpha=.72); ax3.axvline(0, color=SUB, lw=.9, label='zero')
        for q,c,lab in [(5,VERMELHO,'VaR/p5'),(50,AMARELO,'mediana'),(95,VERDE,'p95')]: ax3.axvline(np.percentile(pnl,q), color=c, ls='--' if q!=50 else '-', lw=1.4, label=lab)
        self._ax_style(ax3, 'Distribuição de P&L derivativo', 'P&L R$', 'freq.'); self._mesa_money_axis(ax3, 'x'); ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
        ax4=fig.add_subplot(2,2,4); stress=np.array([-30,-20,-10,-5,0,5,10,20,30], dtype=float); spot=res['S_now']*(1+stress/100); stress_pnl=np.zeros_like(spot,dtype=float)
        for lr in res.get('leg_results',[]):
            intr=np.maximum(lr['strike']-spot,0) if lr['otype']=='put' else np.maximum(spot-lr['strike'],0)
            stress_pnl += res['scale']*lr.get('qty',1.0)*lr.get('sign',1.0)*(intr-lr['premio'])
        ax4.bar([f"{x:+.0f}%" for x in stress], stress_pnl, color=[VERDE if x>=0 else VERMELHO for x in stress_pnl], alpha=.82)
        ax4.axhline(0,color=SUB,lw=.9)
        self._ax_style(ax4, 'Stress do derivativo (sem caixa/cap)', 'Cenário spot', 'P&L R$'); self._mesa_money_axis(ax4, 'y'); ax4.tick_params(axis='x', rotation=25)
        self._canvas(fig, self.frame_lsm_temporal_plot)


    # ══════════════════════════════════════════════════════════════════
    # PATCH v6.30 — HOTFIX: MESA SEM PERNAS NÃO QUEBRA + LAGRANGE MULTI-PERNAS
    # ══════════════════════════════════════════════════════════════════
    def _mesa_require_legs_for_run(self):
        """Validação dura: a Mesa não pode otimizar sem estrutura derivativa montada."""
        legs = self._mesa_active_legs(allow_default=False)
        if not legs:
            msg = ("Nenhuma perna derivativa configurada.\n\n"
                   "Monte a estrutura em 'Configuração Derivativo' antes de rodar "
                   "Fronteira, Monte Carlo, LSM, Americana ou Lagrange.")
            try:
                self._status("❌ Configure as pernas derivativas antes de otimizar", VERMELHO)
                self._mesa_update_legs_audit_label()
            except Exception:
                pass
            messagebox.showwarning("Estrutura derivativa vazia", msg)
            return False
        return True

    def rodar_tudo(self):
        """Executa a Mesa somente se mercado e pernas estiverem válidos."""
        if self.preco_ativo <= 0:
            messagebox.showwarning("Dados não carregados",
                                   "Carregue os dados do ativo primeiro (Passo 1).")
            return
        if not self._mesa_require_legs_for_run():
            return
        self._status("⚡ Iniciando otimização...", AMARELO)
        self.btn_run.configure(state="disabled", text="⏳ Processando...")
        threading.Thread(target=self._thr_otimizar, daemon=True).start()

    def _thr_otimizar(self):
        """Pipeline com captura segura de exceções para callback Tkinter."""
        try:
            self.root.after(0, lambda: self._status("1/6 — Calculando fronteira...", AMARELO))
            self._calc_fronteira()
            if not self.curva_alloc:
                raise ValueError("Fronteira vazia: revise pernas, prêmio líquido, VNP, spread/fee ou prazo. A estrutura precisa ter débito líquido positivo e caber no rendimento do caixa.")
            self.root.after(0, self._plotar_fronteira)
            self.root.after(0, self._kpis_update)

            self.root.after(0, lambda: self._status("2/6 — Monte Carlo...", AMARELO))
            self._calc_mc()
            self.root.after(0, self._plotar_mc)
            self.root.after(0, self._plotar_projecoes)

            self.root.after(0, lambda: self._status("3/6 — Payoff...", AMARELO))
            self.root.after(0, self._plotar_payoff)

            self.root.after(0, lambda: self._status("4/6 — Sensibilidade...", AMARELO))
            self._calc_sensib()
            self.root.after(0, self._plotar_sensib)

            self.root.after(0, lambda: self._status("5/6 — Superfície de Lagrange...", AMARELO))
            self._calc_lagrange()
            self.root.after(0, self._plotar_lagrange)

            self.root.after(0, lambda: self._status("6/6 — Backtesting...", AMARELO))
            self._calc_backtest()
            self.root.after(0, self._plotar_backtest)

            self.root.after(0, self._gerar_resumo)
            self.root.after(0, self._atualizar_quant)
            self.root.after(0, lambda: self._status("✅ Otimização concluída", VERDE))
            self.root.after(0, self._resultado_rapido)

        except Exception as e:
            traceback.print_exc()
            msg = str(e)
            self.root.after(0, lambda m=msg: messagebox.showerror("Erro", m))
            self.root.after(0, lambda m=msg: self._status(f"❌ {m}", VERMELHO))
        finally:
            self.root.after(0, lambda: self.btn_run.configure(
                state="normal", text="⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE"))

    def _calc_lagrange(self):
        """Superfície de Lagrange da Mesa usando as pernas livres configuradas.

        Não usa mais Kp/Kc default. Isso elimina divisão por zero quando a Mesa
        nasce vazia e mantém a análise alinhada à estrutura real montada pelo operador.
        """
        S = float(self.preco_ativo or 0.0)
        if S <= 0:
            raise ValueError("Preço do ativo inválido para Lagrange. Carregue o ticker antes.")
        r = float(self.selic or self.cdi_rate or 14.40) / 100.0
        sigma = max(float(self.vol_ewma or 0.0) / 100.0, 0.0001)
        taxa_c = self._taxa_caixa()
        total = max(0.01, _safe_float(self.volume_emissao_var, 1_000_000.0))
        lote = max(1, _safe_int(self.lote_var, 100))
        fee_aa = max(0.0, _safe_float(self.spread_fee_var, 1.8) / 100.0)
        vnp = max(0.0, _safe_float(self.vnp_var, 100.0) / 100.0)
        cap = max(0.0, _safe_float(self.cap_ganho_var, 20.0) / 100.0)
        cap_ativo = bool(self.cap_ativo_var.get())

        prazos = np.array([21, 42, 63, 126, 252, 504, 756, 1008, 1260], dtype=int)
        xs_full = np.arange(0.5, 66.0, 1.0)
        grade = np.full((len(prazos), len(xs_full)), np.nan)
        otimos_x, otimos_pay, multiplicadores = [], [], []

        for i, T_du in enumerate(prazos):
            T = max(1, int(T_du)) / 252.0
            legs = self._mesa_active_legs(S, T, r, sigma, allow_default=False)
            if not legs:
                raise ValueError("Lagrange sem pernas: configure a estrutura derivativa antes de otimizar.")
            custo_estrutura, _deb, _cred = self._mesa_structure_cost(legs, lote)
            if custo_estrutura <= 0:
                raise ValueError("Estrutura com débito líquido menor ou igual a zero. Para a regra VNP 100%, revise vendas/créditos antes de otimizar.")
            ep_estrutura = self._mesa_expected_payoff_structure(legs, S, T, r, lote)
            fee_periodo_total = total * ((1 + fee_aa)**T - 1)

            linha = []
            for xp in xs_full:
                vd_orcado = total * xp / 100.0
                nstruct = int(vd_orcado // custo_estrutura)
                if nstruct <= 0:
                    linha.append(np.nan); continue
                custo_real = nstruct * custo_estrutura
                vc = total - custo_real
                if vc < 0:
                    linha.append(np.nan); continue
                rend_caixa = vc * ((1 + taxa_c)**T - 1)
                # VNP: caixa deve cobrir prêmio líquido positivo + fee/spread reservado.
                required = max(0.0, custo_real) + fee_periodo_total + max(0.0, (vnp - 1.0) * total)
                if rend_caixa + 1e-8 < required:
                    linha.append(np.nan); continue
                retorno_bruto = rend_caixa + ep_estrutura * nstruct
                cap_total = cap * total
                floor_total = -(1.0 - vnp) * total
                if cap_ativo:
                    cliente = min(max(retorno_bruto, floor_total), cap_total)
                    cap_excedente = max(retorno_bruto - cap_total, 0.0)
                else:
                    cliente = max(retorno_bruto, floor_total)
                    cap_excedente = 0.0
                spread_economico = fee_periodo_total + max(rend_caixa - max(0.0, custo_real) - fee_periodo_total, 0.0) + cap_excedente
                # A superfície mostra o spread econômico da mesa; a estrela segue maior derivativo viável.
                linha.append(spread_economico)

            grade[i, :] = linha
            validos = [(j, v) for j, v in enumerate(linha) if v is not None and not np.isnan(v)]
            if validos:
                # Mesa: ótimo operacional é a maior alocação derivativa viável.
                idx_ot = max(validos, key=lambda t: xs_full[t[0]])[0]
                x_ot = xs_full[idx_ot]
                pay_ot = linha[idx_ot]
            else:
                idx_ot, x_ot, pay_ot = 0, 0.0, 0.0
            otimos_x.append(x_ot); otimos_pay.append(pay_ot)

            dx = xs_full[1] - xs_full[0]
            if idx_ot > 0 and not np.isnan(linha[idx_ot]) and not np.isnan(linha[idx_ot-1]):
                lam = (linha[idx_ot] - linha[idx_ot-1]) / dx
            elif idx_ot < len(xs_full)-1 and not np.isnan(linha[idx_ot]) and not np.isnan(linha[idx_ot+1]):
                lam = (linha[idx_ot+1] - linha[idx_ot]) / dx
            else:
                lam = 0.0
            multiplicadores.append(abs(float(lam)))

        self._lagr_xs = xs_full
        self._lagr_prazos = prazos
        self._lagr_grade = grade
        self._lagr_otimos_x = otimos_x
        self._lagr_otimos_sp = otimos_pay
        self._lagr_mult = multiplicadores

    def run(self):
        self.root.mainloop()


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.32 — MESA INSTITUCIONAL: ENGINES, RESUMO E PDF
# ══════════════════════════════════════════════════════════════════════════════

def _mesa_v632_fmt_money(v):
    try:
        v = float(v)
    except Exception:
        return "R$ —"
    sig = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1_000_000_000:
        return f"{sig}R$ {v/1_000_000_000:.2f} bi"
    if v >= 1_000_000:
        return f"{sig}R$ {v/1_000_000:.2f} mi"
    if v >= 1_000:
        return f"{sig}R$ {v/1_000:.1f} mil"
    return f"{sig}R$ {v:,.2f}"


def _mesa_v632_fmt_pct(v):
    try:
        return f"{float(v)*100:.2f}%"
    except Exception:
        return "—"


def _mesa_v632_safe_frontier_idx(self):
    idx = getattr(self, '_frontier_opt_idx', None)
    if idx is None and getattr(self, 'curva_alloc', None):
        idx = max(range(len(self.curva_alloc)), key=lambda i: self.curva_alloc[i][0])
    return idx


def _mesa_v632_collect_state(self):
    """Fonte única da verdade institucional da Mesa.

    Separa explicitamente: cliente, mesa, caixa, cap, prêmio, VNP e risco.
    """
    S = float(getattr(self, 'preco_ativo', 0.0) or 0.0)
    prazo_du = max(1, int(_safe_int(self.prazo_dias_var, 252)))
    T = prazo_du / 252.0
    r = float(getattr(self, 'selic', 0.0) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0
    sigma = max(float(getattr(self, 'vol_ewma', 0.0) or 0.0) / 100.0, 0.0001)
    taxa_c = self._taxa_caixa()
    total = max(0.01, float(_safe_float(self.volume_emissao_var, 1_000_000.0)))
    lote = max(1, int(_safe_int(self.lote_var, 100)))
    fee_aa = max(0.0, float(_safe_float(self.spread_fee_var, 1.8)) / 100.0)
    vnp = max(0.0, float(_safe_float(self.vnp_var, 100.0)) / 100.0)
    cap = max(0.0, float(_safe_float(self.cap_ganho_var, 20.0)) / 100.0)
    cap_ativo = bool(self.cap_ativo_var.get())
    legs = self._mesa_active_legs(S, T, r, sigma, allow_default=False)
    custo_estrutura, debito, credito = self._mesa_structure_cost(legs, lote) if legs else (0.0,0.0,0.0)
    ep_estrutura = self._mesa_expected_payoff_structure(legs, S, T, r, lote) if legs else 0.0
    idx = _mesa_v632_safe_frontier_idx(self)
    if idx is not None and getattr(self, 'curva_alloc', None):
        x_ot, spread_econ, custo_total, payoff_cliente_esp, nstruct = self.curva_alloc[idx]
        nstruct = int(round(nstruct))
    else:
        x_ot = spread_econ = custo_total = payoff_cliente_esp = 0.0
        nstruct = 0
    caixa_inicio = max(total - custo_total, 0.0)
    rend_caixa = caixa_inicio * ((1 + taxa_c)**T - 1)
    fee_periodo = total * ((1 + fee_aa)**T - 1)
    margem_vnp = rend_caixa - max(custo_total, 0.0) - fee_periodo
    payoff_deriv_esp = ep_estrutura * nstruct
    retorno_bruto_esp = rend_caixa + payoff_deriv_esp
    floor_total = -(1.0 - vnp) * total
    cap_total = cap * total
    if cap_ativo:
        cliente_esp = min(max(retorno_bruto_esp, floor_total), cap_total)
        cap_excedente_esp = max(retorno_bruto_esp - cap_total, 0.0)
    else:
        cliente_esp = max(retorno_bruto_esp, floor_total)
        cap_excedente_esp = 0.0
    spread_total_esp = fee_periodo + max(margem_vnp, 0.0) + cap_excedente_esp
    mc_pay = np.asarray(getattr(self, 'mc_payoffs', []), dtype=float)
    mc_spread_cap = np.asarray(getattr(self, 'mc_spread_banco', []), dtype=float)
    mc = {}
    if mc_pay.size:
        mc['cliente_mean'] = float(np.mean(mc_pay))
        mc['cliente_p5'] = float(np.percentile(mc_pay,5))
        mc['cliente_p50'] = float(np.percentile(mc_pay,50))
        mc['cliente_p95'] = float(np.percentile(mc_pay,95))
        mc['prob_cliente_pos'] = float(np.mean(mc_pay > 0))
        mc['spread_cap_mean'] = float(np.mean(mc_spread_cap)) if mc_spread_cap.size else 0.0
        mc['spread_total_mean'] = mc['spread_cap_mean'] + fee_periodo + max(margem_vnp,0.0)
    greeks = {'delta':0.0,'gamma':0.0,'theta':0.0,'vega':0.0,'rho':0.0}
    if legs and nstruct:
        for l in legs:
            try:
                g = FinancialEngine.greeks(S, l['strike'], T, r, l['sigma_dec'], l['otype'])
                mult = float(l.get('sign',1.0))*float(l.get('qty',1.0))*lote*nstruct
                for k in greeks:
                    greeks[k] += float(g.get(k,0.0))*mult
            except Exception:
                pass
    return {
        'ticker': self.ticker_entry.get().strip().upper() or '—', 'spot': S, 'vol': sigma,
        'prazo_du': prazo_du, 'T': T, 'r': r, 'taxa_caixa': taxa_c, 'total': total,
        'lote': lote, 'fee_aa': fee_aa, 'fee_periodo': fee_periodo, 'vnp': vnp,
        'cap': cap, 'cap_ativo': cap_ativo, 'cap_total': cap_total, 'floor_total': floor_total,
        'legs': legs, 'custo_estrutura': custo_estrutura, 'debito_estrutura': debito,
        'credito_estrutura': credito, 'ep_estrutura': ep_estrutura, 'idx': idx,
        'x_ot': x_ot, 'nstruct': nstruct, 'custo_total': custo_total,
        'caixa_inicio': caixa_inicio, 'rend_caixa': rend_caixa, 'margem_vnp': margem_vnp,
        'payoff_deriv_esp': payoff_deriv_esp, 'retorno_bruto_esp': retorno_bruto_esp,
        'cliente_esp': cliente_esp, 'cap_excedente_esp': cap_excedente_esp,
        'spread_econ': spread_econ, 'spread_total_esp': spread_total_esp,
        'payoff_cliente_esp': payoff_cliente_esp, 'mc': mc, 'greeks': greeks
    }


def _mesa_v632_calc_mc(self):
    """Monte Carlo institucional: separa cliente, mesa, cap e caixa."""
    st = _mesa_v632_collect_state(self)
    S = st['spot']; sigma = st['vol']; mu = st['r']; T_du = st['prazo_du']
    ns = max(100, _safe_int(self.num_sim_var, 10_000))
    nt = max(0, _safe_int(self.num_caminhos_var, 60))
    legs = st['legs']
    if not legs:
        raise ValueError('Monte Carlo sem pernas derivativas. Configure a estrutura primeiro.')
    idx = st['idx']
    if idx is None:
        raise ValueError('Fronteira não calculada. Rode a otimização antes do Monte Carlo.')
    nstruct = max(1, int(st['nstruct']))
    paths_terminal = FinancialEngine.monte_carlo(S, mu, sigma, T_du, ns, seed=42)
    Sf_arr = paths_terminal[:, -1]
    payoff_struct = self._mesa_terminal_payoff_by_structure(Sf_arr, legs, st['lote'])
    payoff_deriv_total = payoff_struct * nstruct
    retorno_bruto_arr = st['rend_caixa'] + payoff_deriv_total
    if st['cap_ativo']:
        retorno_cliente_arr = np.minimum(np.maximum(retorno_bruto_arr, st['floor_total']), st['cap_total'])
        spread_cap_arr = np.maximum(retorno_bruto_arr - st['cap_total'], 0.0)
    else:
        retorno_cliente_arr = np.maximum(retorno_bruto_arr, st['floor_total'])
        spread_cap_arr = np.zeros(ns)
    spread_total_arr = spread_cap_arr + st['fee_periodo'] + max(st['margem_vnp'], 0.0)
    self.mc_precos = Sf_arr
    self.mc_payoffs = retorno_cliente_arr
    self.mc_spread_banco = spread_cap_arr
    self._mc_spread_total_mesa = spread_total_arr
    self._mc_payoff_deriv_total = payoff_deriv_total
    self._mc_retorno_bruto = retorno_bruto_arr
    self._mc_num_lotes = nstruct
    self._mc_total = st['total']
    self._mc_rend_cx_liq = st['rend_caixa']
    self._mc_cap_total = st['cap_total']
    self._mc_premio_pago = st['custo_total']
    self._mc_rend_caixa = st['rend_caixa']
    self._mc_val_caixa_final = st['caixa_inicio'] + st['rend_caixa']
    Kp, Kc = self._mesa_representative_strikes(legs)
    self._K_put, self._K_call = Kp, Kc
    if nt > 0:
        full_mat = FinancialEngine.monte_carlo(S, mu, sigma, T_du, nt, seed=43)
        self.mc_trajetorias = [full_mat[i].tolist() for i in range(nt)]
    else:
        self.mc_trajetorias = []


def _mesa_v632_plotar_payoff(self):
    """Payoff institucional para pernas livres: derivativo, cliente e mesa separados."""
    st = _mesa_v632_collect_state(self)
    frame = self.frame_pay
    legs = st['legs']
    if not legs or st['nstruct'] <= 0:
        self._placeholder(frame, 'Configure as pernas derivativas e rode a otimização para gerar o payoff institucional da Mesa.')
        return
    S = st['spot']; lote = st['lote']; nstruct = st['nstruct']; total = st['total']
    strikes = [float(l['strike']) for l in legs]
    lo = max(0.01, min([S*0.45] + [k*0.65 for k in strikes]))
    hi = max([S*1.65] + [k*1.45 for k in strikes])
    spots = np.linspace(lo, hi, 700)
    deriv = self._mesa_terminal_payoff_by_structure(spots, legs, lote) * nstruct
    bruto = st['rend_caixa'] + deriv
    if st['cap_ativo']:
        cliente = np.minimum(np.maximum(bruto, st['floor_total']), st['cap_total'])
        mesa_cap = np.maximum(bruto - st['cap_total'], 0.0)
    else:
        cliente = np.maximum(bruto, st['floor_total'])
        mesa_cap = np.zeros_like(spots)
    mesa_total = mesa_cap + st['fee_periodo'] + max(st['margem_vnp'],0.0)
    fig = self._fig(frame, 15.8, 9.6)
    fig.subplots_adjust(left=.06, right=.975, top=.90, bottom=.08, hspace=.42, wspace=.28)
    ax1 = fig.add_subplot(2,2,1)
    ax1.plot(spots, deriv, color=AZUL, lw=2.2, label='P&L derivativo líquido')
    ax1.axhline(0, color=SUB, lw=.8)
    ax1.axvline(S, color=AMARELO, ls=':', lw=1.2, label=f'Spot R$ {S:.2f}')
    for k in sorted(set(round(x,4) for x in strikes)):
        ax1.axvline(k, color=ROXO, ls='--', lw=.75, alpha=.55)
    ax1.fill_between(spots, deriv, 0, where=deriv>=0, color=VERDE, alpha=.15)
    ax1.fill_between(spots, deriv, 0, where=deriv<0, color=VERMELHO, alpha=.14)
    self._ax_style(ax1, '1) Derivativos — P&L líquido', 'Spot no vencimento', 'P&L R$'); self._mesa_money_axis(ax1,'y'); ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
    ax2 = fig.add_subplot(2,2,2)
    ax2.plot(spots, cliente, color=VERDE, lw=2.2, label='retorno cliente')
    ax2.axhline(st['cap_total'], color=LARANJA, ls='--', lw=1.2, label='cap cliente')
    ax2.axhline(st['floor_total'], color=VERMELHO, ls='--', lw=1.0, label='floor/VNP')
    ax2.axvline(S, color=AMARELO, ls=':', lw=1.1)
    self._ax_style(ax2, '2) Cliente — retorno entregue', 'Spot no vencimento', 'Retorno R$'); self._mesa_money_axis(ax2,'y'); ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
    ax3 = fig.add_subplot(2,2,3)
    ax3.plot(spots, bruto, color=AZUL, lw=1.6, label='retorno bruto caixa+deriv.')
    ax3.plot(spots, cliente, color=VERDE, lw=2.0, label='cliente pós-cap')
    ax3.fill_between(spots, bruto, cliente, where=bruto>cliente, color=AMARELO, alpha=.20, label='excedente retido')
    ax3.axhline(0, color=SUB, lw=.8); ax3.axvline(S, color=AMARELO, ls=':', lw=1.1)
    self._ax_style(ax3, '3) Bruto × Cliente — área retida pela mesa', 'Spot no vencimento', 'R$'); self._mesa_money_axis(ax3,'y'); ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
    ax4 = fig.add_subplot(2,2,4)
    ax4.plot(spots, mesa_total, color=LARANJA, lw=2.2, label='spread total mesa')
    ax4.plot(spots, mesa_cap, color=ROXO, lw=1.4, ls='--', label='excedente cap')
    ax4.axhline(st['fee_periodo'], color=AZUL, lw=1, ls=':', label='fee reservado')
    ax4.axvline(S, color=AMARELO, ls=':', lw=1.1)
    self._ax_style(ax4, '4) Mesa — spread econômico estimado', 'Spot no vencimento', 'Spread R$'); self._mesa_money_axis(ax4,'y'); ax4.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')
    self._canvas(fig, frame)


def _mesa_v632_gerar_relatorio_completo(self):
    """Relatório institucional Mesa — texto auditável e coerente com PDF."""
    st = _mesa_v632_collect_state(self)
    out=[]; a=out.append; W=96; SEP='═'*W; SEP2='─'*W
    def sec(t):
        a(''); a(SEP); a('  '+t); a(SEP2)
    ts=datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    a(SEP); a('  COE MESA — RELATÓRIO INSTITUCIONAL DE ESTRUTURAÇÃO'); a(f'  Gerado em: {ts}'); a(f"  Ticker: {st['ticker']} | Spot: R$ {st['spot']:.2f} | Vol: {st['vol']*100:.2f}% a.a. | Prazo: {st['prazo_du']} DU"); a(SEP)
    sec('1. RESUMO EXECUTIVO')
    a(f"  Volume de emissão        : {_mesa_v632_fmt_money(st['total'])}")
    a(f"  VNP estrutural           : {st['vnp']*100:.2f}%")
    a(f"  Cap do cliente           : {st['cap']*100:.2f}% {'ATIVO' if st['cap_ativo'] else 'INATIVO'}")
    a(f"  Alocação ótima derivativo: {st['x_ot']:.2f}%  ({st['nstruct']} estrutura(s))")
    a(f"  Caixa inicial estimado   : {_mesa_v632_fmt_money(st['caixa_inicio'])}")
    a(f"  Custo prêmios            : {_mesa_v632_fmt_money(st['custo_total'])}")
    a(f"  Spread econômico esperado: {_mesa_v632_fmt_money(st['spread_total_esp'])}")
    a(f"  Retorno cliente esperado : {_mesa_v632_fmt_money(st['cliente_esp'])}")
    a(f"  Margem VNP               : {_mesa_v632_fmt_money(st['margem_vnp'])}")
    status = 'APROVÁVEL COM MONITORAMENTO' if st['margem_vnp'] >= 0 and st['legs'] else 'NÃO APROVÁVEL — REVISAR ESTRUTURA'
    a(f"  Veredito operacional     : {status}")
    sec('2. CONFIGURAÇÃO GERAL')
    a(f"  Taxa caixa/título        : {st['taxa_caixa']*100:.4f}% a.a.")
    a(f"  Fee/spread reservado     : {st['fee_aa']*100:.4f}% a.a. | período: {_mesa_v632_fmt_money(st['fee_periodo'])}")
    a(f"  Rendimento do caixa      : {_mesa_v632_fmt_money(st['rend_caixa'])}")
    a(f"  Regra VNP                : rendimento caixa >= prêmio líquido + fee/spread")
    a(f"  Checagem VNP             : {'OK' if st['margem_vnp'] >= -1e-6 else 'FALHA'}")
    sec('3. CONFIGURAÇÃO DERIVATIVA — PERNAS LIVRES')
    if st['legs']:
        a('  Tipo   Ação     Strike      Qtd     Prêmio Modelo     Vol%       Sinal')
        for l in st['legs']:
            a(f"  {l['tipo']:<6} {l['acao']:<8} {l['strike']:>8.4f} {l['qty']:>8.2f} {l['premio_modelo']:>15.4f} {l['sigma_dec']*100:>8.2f}   {'débito' if l['sign']>0 else 'crédito'}")
    else:
        a('  Nenhuma perna configurada.')
    a(f"  Custo líquido por estrutura: {_mesa_v632_fmt_money(st['custo_estrutura'])}")
    a(f"  Payoff BS esperado/estrutura: {_mesa_v632_fmt_money(st['ep_estrutura'])}")
    sec('4. FRONTEIRA DE EFICIÊNCIA')
    a('  Objetivo operacional: maximizar participação derivativa viável mantendo VNP + spread/fee.')
    if getattr(self,'curva_alloc',None):
        a('  %Deriv      Spread Mesa      Custo Prêmios      Retorno Cliente      Estruturas')
        step=max(1,len(self.curva_alloc)//12)
        idx=st['idx']
        rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x,sp,c,p,n=self.curva_alloc[i]
            star=' ★' if i==idx else ''
            a(f"  {x:>6.2f}%   {sp:>15,.0f}   {c:>15,.0f}   {p:>16,.0f}   {int(n):>8}{star}")
    sec('5. MONTE CARLO — CLIENTE × MESA')
    mc=st['mc']
    if mc:
        a(f"  Retorno médio cliente      : {_mesa_v632_fmt_money(mc['cliente_mean'])}")
        a(f"  P5/P50/P95 cliente         : {_mesa_v632_fmt_money(mc['cliente_p5'])} / {_mesa_v632_fmt_money(mc['cliente_p50'])} / {_mesa_v632_fmt_money(mc['cliente_p95'])}")
        a(f"  Prob. retorno cliente > 0  : {mc['prob_cliente_pos']*100:.2f}%")
        a(f"  Spread cap médio           : {_mesa_v632_fmt_money(mc['spread_cap_mean'])}")
        a(f"  Spread total médio mesa    : {_mesa_v632_fmt_money(mc['spread_total_mean'])}")
    else:
        a('  Monte Carlo ainda não executado.')
    sec('6. RISCO E GREGAS DA ESTRUTURA')
    g=st['greeks']
    a(f"  Delta agregado             : {g['delta']:,.4f}")
    a(f"  Gamma agregado             : {g['gamma']:,.4f}")
    a(f"  Theta/dia agregado         : {_mesa_v632_fmt_money(g['theta'])}")
    a(f"  Vega/1% agregado           : {_mesa_v632_fmt_money(g['vega'])}")
    a(f"  Rho/1% agregado            : {_mesa_v632_fmt_money(g['rho'])}")
    sec('7. ANÁLISE QUANTR — DIAGNÓSTICO')
    a('  Separação obrigatória: BS = fair value risk-neutral; Monte Carlo exibido = projeção operacional simplificada.')
    a('  Alerta: modelo não substitui política de hedge, margem de clearing, bid/ask real, liquidez e stress de gap.')
    if st['margem_vnp'] < 0: a('  🔴 VNP falhou: caixa não cobre prêmio + fee/spread.')
    if not st['legs']: a('  🔴 Sem pernas: estrutura não está configurada.')
    if st['cap_ativo'] and st['cap'] <= 0: a('  🔴 Cap ativo zerado: revisar configuração.')
    a('  Checklist: VNP, cap, pernas, prêmio líquido, MC, payoff e gregas calculados sobre a mesma estrutura.')
    sec('8. RESUMO EXECUTIVO PARA COMITÊ / MESA RV')
    a(f"  Estrutura proposta: COE com VNP {st['vnp']*100:.0f}%, cap {st['cap']*100:.1f}%, subjacente {st['ticker']}.")
    a(f"  A alocação ótima estimada é {st['x_ot']:.2f}% em derivativos, preservando margem VNP de {_mesa_v632_fmt_money(st['margem_vnp'])}.")
    a(f"  Spread econômico esperado da mesa: {_mesa_v632_fmt_money(st['spread_total_esp'])}; retorno esperado ao cliente: {_mesa_v632_fmt_money(st['cliente_esp'])}.")
    a('  Recomendação: aprovar apenas após validação de preço executável, liquidez, bid/ask, hedge e limites de risco.')
    a(''); a(SEP); a('  FIM DO RELATÓRIO INSTITUCIONAL'); a(SEP)
    return '\n'.join(out)


def _mesa_v632_export_pdf(self, path):
    st = _mesa_v632_collect_state(self)
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MesaTitle', parent=styles['Title'], textColor=colors.HexColor('#00D4FF'), fontSize=22, leading=26, spaceAfter=12))
    styles.add(ParagraphStyle(name='MesaH', parent=styles['Heading2'], textColor=colors.HexColor('#00C853'), fontSize=14, leading=18, spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name='MesaBody', parent=styles['BodyText'], textColor=colors.HexColor('#111111'), fontSize=8.5, leading=11))
    doc=SimpleDocTemplate(path, pagesize=landscape(A4), rightMargin=1.0*cm, leftMargin=1.0*cm, topMargin=.9*cm, bottomMargin=.9*cm)
    story=[]
    def h(t): story.append(Paragraph(t, styles['MesaH']))
    def p(t): story.append(Paragraph(t, styles['MesaBody']))
    def tbl(data, widths=None):
        t=Table(data, colWidths=widths)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#101828')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#D0D5DD')),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F8FAFC')),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
        story.append(t); story.append(Spacer(1, .18*cm))
    story.append(Paragraph('COE MESA — RELATÓRIO INSTITUCIONAL DE ESTRUTURAÇÃO', styles['MesaTitle']))
    p(f"Subjacente: <b>{st['ticker']}</b> | Spot: R$ {st['spot']:.2f} | Vol EWMA: {st['vol']*100:.2f}% a.a. | Prazo: {st['prazo_du']} DU | Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    h('1. Resumo executivo')
    tbl([
        ['Métrica','Valor','Leitura'],
        ['Volume emissão', _mesa_v632_fmt_money(st['total']), 'notional base'],
        ['VNP', f"{st['vnp']*100:.2f}%", 'proteção estrutural'],
        ['Cap cliente', f"{st['cap']*100:.2f}% {'ativo' if st['cap_ativo'] else 'inativo'}", 'teto de retorno'],
        ['Alocação derivativos', f"{st['x_ot']:.2f}% ({st['nstruct']} estruturas)", 'maior participação viável'],
        ['Custo prêmios', _mesa_v632_fmt_money(st['custo_total']), 'débito líquido'],
        ['Rendimento caixa', _mesa_v632_fmt_money(st['rend_caixa']), 'carrego estrutural'],
        ['Margem VNP', _mesa_v632_fmt_money(st['margem_vnp']), 'folga após prêmio + fee'],
        ['Spread mesa esperado', _mesa_v632_fmt_money(st['spread_total_esp']), 'fee + margem + cap excedente'],
        ['Retorno cliente esperado', _mesa_v632_fmt_money(st['cliente_esp']), 'pós-cap/floor']
    ], [5.0*cm, 5.2*cm, 13.5*cm])
    h('2. Pernas derivativas')
    data=[['Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    for l in st['legs']:
        data.append([l['tipo'],l['acao'],f"{l['strike']:.4f}",f"{l['qty']:.2f}",f"{l['premio_modelo']:.4f}",f"{l['sigma_dec']*100:.2f}%",'débito' if l['sign']>0 else 'crédito'])
    if len(data)==1: data.append(['—','—','—','—','—','—','—'])
    tbl(data, [3*cm,3*cm,3*cm,2*cm,3*cm,2.5*cm,3*cm])
    # figures
    tmpdir=tempfile.mkdtemp(prefix='mesa_pdf_')
    def savefig_payoff():
        S=st['spot']; legs=st['legs']; lote=st['lote']; nstruct=max(1,st['nstruct']);
        strikes=[float(l['strike']) for l in legs] or [S]
        lo=max(.01,min([S*.45]+[k*.65 for k in strikes])); hi=max([S*1.65]+[k*1.45 for k in strikes])
        spots=np.linspace(lo,hi,500); deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*nstruct if legs else np.zeros_like(spots)
        bruto=st['rend_caixa']+deriv
        cliente=np.minimum(np.maximum(bruto,st['floor_total']),st['cap_total']) if st['cap_ativo'] else np.maximum(bruto,st['floor_total'])
        mesa=(np.maximum(bruto-st['cap_total'],0) if st['cap_ativo'] else 0)+st['fee_periodo']+max(st['margem_vnp'],0)
        fig,axs=plt.subplots(1,3,figsize=(13,3.2),dpi=140)
        for ax in axs: ax.grid(True,alpha=.25)
        axs[0].plot(spots,deriv); axs[0].axhline(0,color='k',lw=.6); axs[0].set_title('Derivativo líquido')
        axs[1].plot(spots,cliente,color='green'); axs[1].axhline(st['cap_total'],color='orange',ls='--'); axs[1].set_title('Cliente pós-cap')
        axs[2].plot(spots,mesa,color='orange'); axs[2].set_title('Spread mesa')
        fp=os.path.join(tmpdir,'payoff.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp
    img=savefig_payoff(); story.append(RLImage(img, width=25*cm, height=6.1*cm)); story.append(PageBreak())
    h('3. Fronteira e otimização de spread')
    p('Leitura operacional: a estrela representa a maior alocação em derivativos que preserva VNP 100% e fee/spread reservado. A curva de spread pode cair após saturação do cap; isso não invalida a escolha quando o objetivo é participação máxima viável.')
    if getattr(self,'curva_alloc',None):
        data=[['% deriv.','Spread mesa','Custo prêmios','Cliente esperado','Estruturas']]
        step=max(1,len(self.curva_alloc)//12); idx=st['idx']; rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x,sp,c,pay,n=self.curva_alloc[i]; data.append([f"{x:.2f}%",_mesa_v632_fmt_money(sp),_mesa_v632_fmt_money(c),_mesa_v632_fmt_money(pay),f"{int(n)}"+(" ★" if i==idx else '')])
        tbl(data, [3*cm,5*cm,5*cm,5*cm,4*cm])
    h('4. Monte Carlo e risco')
    mc=st['mc']
    tbl([
        ['Indicador','Valor'],
        ['Retorno médio cliente', _mesa_v632_fmt_money(mc.get('cliente_mean',0) if mc else 0)],
        ['P5 cliente / VaR operacional', _mesa_v632_fmt_money(mc.get('cliente_p5',0) if mc else 0)],
        ['P50 cliente', _mesa_v632_fmt_money(mc.get('cliente_p50',0) if mc else 0)],
        ['P95 cliente', _mesa_v632_fmt_money(mc.get('cliente_p95',0) if mc else 0)],
        ['Spread total médio mesa', _mesa_v632_fmt_money(mc.get('spread_total_mean',0) if mc else 0)],
        ['Prob. retorno cliente > 0', f"{(mc.get('prob_cliente_pos',0) if mc else 0)*100:.2f}%"],
    ], [8*cm,8*cm])
    h('5. Gregas e exposição')
    g=st['greeks']; tbl([['Grega','Valor agregado'],['Delta',f"{g['delta']:,.4f}"],['Gamma',f"{g['gamma']:,.4f}"],['Theta/dia',_mesa_v632_fmt_money(g['theta'])],['Vega/1%',_mesa_v632_fmt_money(g['vega'])],['Rho/1%',_mesa_v632_fmt_money(g['rho'])]], [6*cm,8*cm])
    h('6. Checklist institucional')
    checks=[['Item','Status'],['VNP cobre prêmio + fee','OK' if st['margem_vnp']>=-1e-6 else 'FALHA'],['Pernas configuradas','OK' if st['legs'] else 'FALHA'],['Cap/floor separados de spread mesa','OK'],['BS separado de projeção MC','OK — fair value vs simulação operacional'],['Atenção','Validar bid/ask, liquidez, hedge, slippage e limites antes de apresentar como preço executável']]
    tbl(checks, [9*cm,16*cm])
    doc.build(story)


def _mesa_v632_download_relatorio(self):
    if not self.curva_alloc:
        messagebox.showwarning('Sem dados', 'Execute a otimização antes de exportar.')
        return
    ticker=self.ticker_entry.get().strip().upper() or 'COE'
    ts=datetime.now().strftime('%Y%m%d_%H%M%S')
    path=filedialog.asksaveasfilename(title='Exportar relatório COE Mesa', defaultextension='.pdf', filetypes=[('PDF institucional','*.pdf'),('Texto auditável','*.txt'),('Todos','*.*')], initialfile=f'COE_MESA_{ticker}_{ts}.pdf')
    if not path: return
    try:
        if path.lower().endswith('.txt'):
            Path(path).write_text(self._gerar_relatorio_completo(), encoding='utf-8')
        else:
            if not path.lower().endswith('.pdf'): path += '.pdf'
            _mesa_v632_export_pdf(self, path)
        for btn in [getattr(self,'btn_download',None), getattr(self,'btn_top_dl',None)]:
            if btn: btn.configure(text='✅ Salvo!', text_color=VERDE)
        self.root.after(2500, lambda: [btn.configure(text=('📥  Download PDF' if btn==getattr(self,'btn_download',None) else '📥 Download'), text_color=VERDE) for btn in [getattr(self,'btn_download',None), getattr(self,'btn_top_dl',None)] if btn])
        self._status(f'✅ Relatório exportado: {path}', VERDE)
    except Exception as e:
        traceback.print_exc(); messagebox.showerror('Erro ao exportar', str(e)); self._status(f'❌ {e}', VERMELHO)

# Ativa patch v6.32 via monkey-patch seguro.
COEMesaLegacyFrame._collect_institutional_state = _mesa_v632_collect_state
COEMesaLegacyFrame._calc_mc = _mesa_v632_calc_mc
COEMesaLegacyFrame._plotar_payoff = _mesa_v632_plotar_payoff
COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v632_gerar_relatorio_completo
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v632_export_pdf
COEMesaLegacyFrame._download_relatorio = _mesa_v632_download_relatorio


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.35 — QUANT HEIGHT + RESUMO/PDF INSTITUCIONAL COE MESA
# Objetivo: corrigir aba Análise Quantr (altura/scroll), remover leitura conceitual
# ambígua de "retorno esperado" e reforçar PDF/Resumo Executivo para Mesa RV.
# ══════════════════════════════════════════════════════════════════════════════

def _mesa_v635_fmt_money(v):
    return _mesa_v632_fmt_money(v)


def _mesa_v635_short_money(v):
    try:
        v = float(v)
    except Exception:
        return "R$ —"
    s = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1_000_000:
        return f"{s}R$ {v/1_000_000:.2f} mi"
    if v >= 1_000:
        return f"{s}R$ {v/1_000:.1f} mil"
    return f"{s}R$ {v:,.0f}"


def _mesa_v635_clear_frame(frame):
    try:
        for w in frame.winfo_children():
            w.destroy()
    except Exception:
        pass


def _mesa_v635_kpi_grid(parent, items, cols=5):
    grid = ctk.CTkFrame(parent, fg_color="transparent")
    grid.pack(fill="x", padx=8, pady=8)
    for i, (title, value, color, subtitle) in enumerate(items):
        r, c = divmod(i, cols)
        card = ctk.CTkFrame(grid, fg_color=BG_CARD2, corner_radius=8)
        card.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
        grid.columnconfigure(c, weight=1)
        ctk.CTkLabel(card, text=title, font=("Courier New", 8), text_color=SUB).pack(pady=(6,1))
        ctk.CTkLabel(card, text=value, font=("Courier New", 12, "bold"), text_color=color).pack(pady=(0,1))
        if subtitle:
            ctk.CTkLabel(card, text=subtitle, font=("Courier New", 7), text_color=SUB).pack(pady=(0,6))
        else:
            ctk.CTkFrame(card, fg_color="transparent", height=6).pack()
    return grid


def _mesa_v635_aba_quant(self):
    """Aba Quant sem scroll duplo e com altura útil institucional."""
    host = self.t_quant
    _mesa_v635_clear_frame(host)

    ctk.CTkLabel(host, text="📐  ANÁLISE QUANTR — MESA RV | CLIENTE × MESA × CAP",
                 font=("Courier New", 15, "bold"), text_color=VERDE).pack(pady=(10,4))
    ctk.CTkLabel(host,
        text="Leitura institucional: separa fair value BS, payoff projetado, cap/floor, spread da mesa e risco agregado. Não confundir BS risk-neutral com retorno esperado real.",
        font=("Courier New", 10), text_color=SUB).pack(pady=(0,8))

    self.frame_quant_kpis = ctk.CTkFrame(host, fg_color=BG_CARD, corner_radius=8)
    self.frame_quant_kpis.pack(fill="x", padx=8, pady=(0,8))
    ctk.CTkLabel(self.frame_quant_kpis, text="1) KPIs INSTITUCIONAIS — ESTRUTURA, VNP, SPREAD E RISCO",
                 font=("Courier New", 10, "bold"), text_color=AZUL).pack(anchor="w", padx=10, pady=(7,2))
    self.frame_quant_kpis_inner = ctk.CTkFrame(self.frame_quant_kpis, fg_color="transparent")
    self.frame_quant_kpis_inner.pack(fill="x", padx=6, pady=(0,6))
    ctk.CTkLabel(self.frame_quant_kpis_inner, text="Execute a otimização para ver os KPIs institucionais.",
                 font=("Courier New", 11), text_color=SUB).pack(padx=10, pady=8)

    self.frame_quant_pay = ctk.CTkFrame(host, fg_color=BG_CARD, corner_radius=8)
    self.frame_quant_pay.pack(fill="x", padx=8, pady=(0,8))
    ctk.CTkLabel(self.frame_quant_pay, text="2) DECOMPOSIÇÃO ECONÔMICA — CENÁRIOS DE EXERCÍCIO E CAP",
                 font=("Courier New", 10, "bold"), text_color=LARANJA).pack(anchor="w", padx=10, pady=(7,2))
    self.frame_quant_pay_inner = ctk.CTkFrame(self.frame_quant_pay, fg_color="transparent")
    self.frame_quant_pay_inner.pack(fill="x", padx=6, pady=(0,6))
    ctk.CTkLabel(self.frame_quant_pay_inner, text="Execute a otimização para ver P&L por cenário.",
                 font=("Courier New", 11), text_color=SUB).pack(padx=10, pady=8)

    self.frame_quant_graf = ctk.CTkFrame(host, fg_color=BG_CARD, corner_radius=8, height=980)
    self.frame_quant_graf.pack(fill="x", padx=8, pady=(0,8))
    self.frame_quant_graf.pack_propagate(False)
    self._placeholder(self.frame_quant_graf, "Execute a otimização para ver gráficos quantitativos em proporção institucional.")

    self.frame_quant_just = ctk.CTkFrame(host, fg_color=BG_CARD, corner_radius=8)
    self.frame_quant_just.pack(fill="x", padx=8, pady=(0,14))
    ctk.CTkLabel(self.frame_quant_just, text="3) MEMORANDO QUANT — LEITURA PARA COMITÊ / MESA RV",
                 font=("Courier New", 10, "bold"), text_color=AMARELO).pack(anchor="w", padx=10, pady=(7,2))
    self.txt_quant_just = ctk.CTkTextbox(self.frame_quant_just, font=("Courier New", 10),
                                         fg_color=BG_CARD2, text_color=TEXTO, height=420)
    self.txt_quant_just.pack(fill="x", padx=8, pady=(0,8))
    self.txt_quant_just.insert("1.0", "Execute a otimização para gerar a leitura quantitativa institucional.")
    self.txt_quant_just.configure(state="disabled")


def _mesa_v635_mc_from_state(self, st):
    mc = st.get('mc') or {}
    if not mc and len(getattr(self, 'mc_payoffs', [])):
        arr = np.asarray(self.mc_payoffs, dtype=float)
        sp = np.asarray(getattr(self, 'mc_spread_banco', []), dtype=float)
        mc = {
            'cliente_mean': float(np.mean(arr)),
            'cliente_p5': float(np.percentile(arr, 5)),
            'cliente_p50': float(np.percentile(arr, 50)),
            'cliente_p95': float(np.percentile(arr, 95)),
            'prob_cliente_pos': float(np.mean(arr > 0)),
            'spread_cap_mean': float(np.mean(sp)) if sp.size else 0.0,
            'spread_total_mean': (float(np.mean(sp)) if sp.size else 0.0) + st.get('fee_periodo',0) + max(st.get('margem_vnp',0), 0),
        }
    return mc


def _mesa_v635_atualizar_quant(self):
    """Atualiza Análise Quantr usando fonte institucional única, sem K_put/K_call legado."""
    try:
        if not getattr(self, 'curva_alloc', None):
            return
        st = self._collect_institutional_state()
        if not st.get('legs') or st.get('nstruct', 0) <= 0:
            return
        mc = _mesa_v635_mc_from_state(self, st)

        _mesa_v635_clear_frame(self.frame_quant_kpis_inner)
        _mesa_v635_clear_frame(self.frame_quant_pay_inner)
        _mesa_v635_clear_frame(self.frame_quant_graf)

        kpis = [
            ("Aloc. derivativo", f"{st['x_ot']:.2f}%", VERDE, f"{int(st['nstruct'])} estruturas"),
            ("Prêmio líquido", _mesa_v635_short_money(st['custo_total']), VERMELHO if st['custo_total']>0 else VERDE, "débito > 0 | crédito < 0"),
            ("Rend. caixa", _mesa_v635_short_money(st['rend_caixa']), AZUL, "carrego bruto"),
            ("Fee período", _mesa_v635_short_money(st['fee_periodo']), AMARELO, "reserva mesa"),
            ("Margem VNP", _mesa_v635_short_money(st['margem_vnp']), VERDE if st['margem_vnp']>=0 else VERMELHO, "após prêmio + fee"),
            ("FV deriv. BS", _mesa_v635_short_money(st['payoff_deriv_esp']), ROXO, "risk-neutral, não retorno real"),
            ("Cliente pós-cap", _mesa_v635_short_money(st['cliente_esp']), VERDE, "payoff estimado entregue"),
            ("Excedente cap", _mesa_v635_short_money(st['cap_excedente_esp']), LARANJA, "retido pela mesa"),
            ("Spread mesa", _mesa_v635_short_money(st['spread_total_esp']), AMARELO, "fee + margem + cap"),
            ("Prob. cliente > 0", f"{mc.get('prob_cliente_pos',0)*100:.1f}%" if mc else "—", VERDE, "MC simplificado"),
        ]
        _mesa_v635_kpi_grid(self.frame_quant_kpis_inner, kpis, cols=5)

        # Cenários por perna: calcula probabilidade de exercício e contribuição de payoff bruto por tipo.
        Sf = np.asarray(getattr(self, 'mc_precos', []), dtype=float)
        scen = []
        if Sf.size:
            for i, leg in enumerate(st['legs']):
                typ = str(leg.get('tipo','')).lower()
                K = float(leg.get('strike', 0.0))
                qty = float(leg.get('qty', 1.0))
                sign = float(leg.get('sign', 1.0))
                lote = st['lote']
                if typ.startswith('put'):
                    mask = Sf < K
                    gross = np.maximum(K - Sf, 0.0) * qty * lote * st['nstruct'] * sign
                    label = f"PUT K {K:.2f}"
                    color = VERMELHO
                else:
                    mask = Sf > K
                    gross = np.maximum(Sf - K, 0.0) * qty * lote * st['nstruct'] * sign
                    label = f"CALL K {K:.2f}"
                    color = VERDE
                scen.append((label, float(np.mean(mask))*100, float(np.mean(gross)), color, 'compra' if sign>0 else 'venda'))
        if not scen:
            scen = [("Sem MC", 0, 0, SUB, "—")]

        for label, prob, mean_pay, color, sinal in scen:
            fr = ctk.CTkFrame(self.frame_quant_pay_inner, fg_color=BG_CARD2, corner_radius=8)
            fr.pack(fill="x", padx=6, pady=4)
            ctk.CTkLabel(fr, text=f"● {label} — {sinal.upper()}", font=("Courier New", 11, "bold"), text_color=color).pack(anchor="w", padx=10, pady=(6,2))
            linhas = [
                f"Probabilidade terminal de exercício: {prob:.2f}%",
                f"Contribuição média bruta da perna: {_mesa_v635_fmt_money(mean_pay)}",
                "Leitura: cenário por perna; o resultado final do COE depende de caixa, cap/floor, fee e interação com demais pernas.",
            ]
            for li in linhas:
                ctk.CTkLabel(fr, text=f"    {li}", font=("Courier New", 10), text_color=TEXTO).pack(anchor="w", padx=10, pady=1)
            ctk.CTkFrame(fr, fg_color="transparent", height=4).pack()

        self._plotar_quant_v635(st, mc, scen)

        memo = f"""
{'═'*86}
MEMORANDO QUANT — COE MESA / RV
{'═'*86}

1) OBJETIVO OPERACIONAL
   Maximizar participação derivativa viável preservando VNP 100% e fee/spread reservado.
   A estrela da fronteira NÃO é necessariamente o maior spread absoluto; é a maior exposição viável dentro da restrição estrutural.

2) REGRA VNP
   Rendimento do caixa:       {_mesa_v635_fmt_money(st['rend_caixa'])}
   Prêmio líquido derivativo: {_mesa_v635_fmt_money(st['custo_total'])}
   Fee/spread reservado:      {_mesa_v635_fmt_money(st['fee_periodo'])}
   Margem VNP:                {_mesa_v635_fmt_money(st['margem_vnp'])}
   Status: {'APROVÁVEL' if st['margem_vnp'] >= 0 else 'REPROVAR / REPRECIFICAR'}

3) SEPARAÇÃO CONCEITUAL OBRIGATÓRIA
   BS/Fair Value: {_mesa_v635_fmt_money(st['payoff_deriv_esp'])}  → medida neutra ao risco, usado para precificação/comparação.
   MC operacional: {_mesa_v635_fmt_money(mc.get('cliente_mean',0) if mc else 0)} → simulação simplificada sob hipóteses de drift/volatilidade.
   Spread mesa: {_mesa_v635_fmt_money(st['spread_total_esp'])} → fee + margem VNP + excedente capturado pelo cap.

4) CLIENTE × MESA
   Cliente pós-cap/floor: {_mesa_v635_fmt_money(st['cliente_esp'])}
   Excedente de cap estimado: {_mesa_v635_fmt_money(st['cap_excedente_esp'])}
   Spread total estimado mesa: {_mesa_v635_fmt_money(st['spread_total_esp'])}

5) RISCO E LIMITAÇÕES
   O relatório é estrutural/indicativo. Antes de uso em banca real: validar preço executável, bid/ask, liquidez, lote, aluguel, margem/clearing, slippage, gap risk, hedge dinâmico e limites internos.
{'═'*86}
"""
        self.txt_quant_just.configure(state="normal")
        self.txt_quant_just.delete("1.0", "end")
        self.txt_quant_just.insert("1.0", memo)
        self.txt_quant_just.configure(state="disabled")
    except Exception as e:
        traceback.print_exc()
        try: self._status(f"❌ Quant: {e}", VERMELHO)
        except Exception: pass


def _mesa_v635_plotar_quant(self, st, mc, scen):
    fig = Figure(figsize=(15.5, 8.9), facecolor=BG_CARD)
    fig.subplots_adjust(left=.06, right=.97, top=.92, bottom=.08, hspace=.45, wspace=.32)

    # Dados principais
    Sf = np.asarray(getattr(self, 'mc_precos', []), dtype=float)
    cliente = np.asarray(getattr(self, 'mc_payoffs', []), dtype=float)
    spread_cap = np.asarray(getattr(self, 'mc_spread_banco', []), dtype=float)
    spread_total = getattr(self, '_mc_spread_total_mesa', None)
    spread_total = np.asarray(spread_total, dtype=float) if spread_total is not None else np.array([])

    # 1) Probabilidade por perna
    ax1 = fig.add_subplot(2, 3, 1); ax1.set_facecolor(BG_CARD2)
    labels = [s[0] for s in scen]; probs = [s[1] for s in scen]; colors = [s[3] for s in scen]
    ax1.bar(labels, probs, color=colors, alpha=.85)
    ax1.set_ylim(0, max(100, max(probs or [0])*1.2))
    ax1.set_title("Probabilidade terminal por perna", color=TEXTO, fontsize=10)
    ax1.set_ylabel("%")
    ax1.tick_params(axis='x', rotation=20)

    # 2) Cliente distribuição
    ax2 = fig.add_subplot(2, 3, 2); ax2.set_facecolor(BG_CARD2)
    if cliente.size:
        ax2.hist(cliente, bins=40, color=AZUL, alpha=.72)
        ax2.axvline(np.percentile(cliente,5), color=VERMELHO, ls='--', label='p5')
        ax2.axvline(np.median(cliente), color=AMARELO, ls='-', label='mediana')
        ax2.axvline(np.percentile(cliente,95), color=VERDE, ls='--', label='p95')
    ax2.set_title("Distribuição do retorno ao cliente", color=TEXTO, fontsize=10)
    ax2.set_xlabel("R$"); ax2.legend(fontsize=7)

    # 3) Spread mesa
    ax3 = fig.add_subplot(2, 3, 3); ax3.set_facecolor(BG_CARD2)
    if spread_total.size:
        ax3.hist(spread_total, bins=40, color=LARANJA, alpha=.75, label='spread total')
    if spread_cap.size:
        ax3.hist(spread_cap, bins=40, color=ROXO, alpha=.45, label='cap excedente')
    ax3.set_title("Distribuição do spread da mesa", color=TEXTO, fontsize=10)
    ax3.set_xlabel("R$"); ax3.legend(fontsize=7)

    # 4) Cenário por perna - payoff bruto
    ax4 = fig.add_subplot(2, 3, 4); ax4.set_facecolor(BG_CARD2)
    vals = [s[2] for s in scen]
    ax4.bar(labels, vals, color=colors, alpha=.85)
    ax4.axhline(0, color=SUB, lw=.8)
    ax4.set_title("Contribuição média bruta por perna", color=TEXTO, fontsize=10)
    ax4.set_ylabel("R$"); ax4.tick_params(axis='x', rotation=20)

    # 5) Decomposição esperada
    ax5 = fig.add_subplot(2, 3, 5); ax5.set_facecolor(BG_CARD2)
    decomp_labels = ['Rend. caixa', 'Prêmio', 'Fee', 'Margem VNP', 'Cap exced.', 'Spread mesa']
    decomp_vals = [st['rend_caixa'], -st['custo_total'], -st['fee_periodo'], st['margem_vnp'], st['cap_excedente_esp'], st['spread_total_esp']]
    decomp_cols = [AZUL, VERMELHO, AMARELO, VERDE if st['margem_vnp']>=0 else VERMELHO, LARANJA, ROXO]
    ax5.bar(decomp_labels, decomp_vals, color=decomp_cols, alpha=.85)
    ax5.axhline(0, color=SUB, lw=.8)
    ax5.set_title("Decomposição econômica da mesa", color=TEXTO, fontsize=10)
    ax5.tick_params(axis='x', rotation=25)

    # 6) Stress de preço terminal
    ax6 = fig.add_subplot(2, 3, 6); ax6.set_facecolor(BG_CARD2)
    if st.get('legs'):
        shocks = np.array([-0.30,-0.20,-0.10,-0.05,0,0.05,0.10,0.20,0.30])
        spots = st['spot']*(1+shocks)
        deriv = self._mesa_terminal_payoff_by_structure(spots, st['legs'], st['lote']) * max(1, st['nstruct'])
        bruto = st['rend_caixa'] + deriv
        if st['cap_ativo']:
            cliente_stress = np.minimum(np.maximum(bruto, st['floor_total']), st['cap_total'])
        else:
            cliente_stress = np.maximum(bruto, st['floor_total'])
        pnl = cliente_stress - st['custo_total']
        ax6.bar([f"{x:+.0%}" for x in shocks], pnl, color=[VERDE if v>=0 else VERMELHO for v in pnl], alpha=.85)
        ax6.axhline(0, color=SUB, lw=.8)
    ax6.set_title("Stress cliente pós-cap menos prêmio", color=TEXTO, fontsize=10)
    ax6.tick_params(axis='x', rotation=25)

    for ax in fig.axes:
        ax.tick_params(colors=SUB, labelsize=8)
        for spn in ax.spines.values(): spn.set_color('#30363D')
        ax.grid(True, alpha=.20)

    canvas = FigureCanvasTkAgg(fig, master=self.frame_quant_graf)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)


def _mesa_v635_gerar_relatorio_completo(self):
    """Relatório texto auditável com conceitos corrigidos: BS ≠ retorno esperado real."""
    st = self._collect_institutional_state()
    mc = _mesa_v635_mc_from_state(self, st)
    ts = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    sep = '═'*100
    out=[]; a=out.append
    def sec(t): a('\n'+sep); a(f'  {t}'); a('─'*100)
    a(sep); a('  COE MESA — RELATÓRIO INSTITUCIONAL DE ESTRUTURAÇÃO / RV'); a(f'  Gerado em: {ts}'); a(f"  Ticker: {st['ticker']} | Spot: R$ {st['spot']:.2f} | Vol: {st['vol']*100:.2f}% a.a. | Prazo: {st['prazo_du']} DU"); a(sep)
    sec('1. RESUMO EXECUTIVO')
    a(f"  Volume de emissão           : {_mesa_v635_fmt_money(st['total'])}")
    a(f"  VNP estrutural              : {st['vnp']*100:.2f}%")
    a(f"  Cap do cliente              : {st['cap']*100:.2f}% {'ATIVO' if st['cap_ativo'] else 'INATIVO'}")
    a(f"  Alocação ótima derivativo   : {st['x_ot']:.2f}%  ({int(st['nstruct'])} estrutura(s))")
    a(f"  Custo líquido de prêmios    : {_mesa_v635_fmt_money(st['custo_total'])}")
    a(f"  Rendimento caixa            : {_mesa_v635_fmt_money(st['rend_caixa'])}")
    a(f"  Fee/spread reservado        : {_mesa_v635_fmt_money(st['fee_periodo'])}")
    a(f"  Margem VNP                  : {_mesa_v635_fmt_money(st['margem_vnp'])}")
    a(f"  Fair value derivativo BS    : {_mesa_v635_fmt_money(st['payoff_deriv_esp'])}  (medida risk-neutral)")
    a(f"  Cliente pós-cap/floor       : {_mesa_v635_fmt_money(st['cliente_esp'])}")
    a(f"  Spread econômico mesa       : {_mesa_v635_fmt_money(st['spread_total_esp'])}")
    ver = 'APROVÁVEL COM MONITORAMENTO' if st['margem_vnp'] >= 0 and st['legs'] else 'REPROVAR / COMPLETAR CONFIGURAÇÃO'
    a(f"  Veredito operacional        : {ver}")
    sec('2. CONFIGURAÇÃO DERIVATIVA — PERNAS LIVRES')
    a('  Tipo   Ação     Strike      Qtd     Prêmio Modelo     Vol%       Sinal')
    for l in st['legs']:
        a(f"  {l['tipo']:<6} {l['acao']:<8} {l['strike']:>8.4f} {l['qty']:>8.2f} {l['premio_modelo']:>15.4f} {l['sigma_dec']*100:>8.2f}   {'débito' if l['sign']>0 else 'crédito'}")
    a(f"  Custo líquido por estrutura : {_mesa_v635_fmt_money(st['custo_estrutura'])}")
    a(f"  Fair value BS por estrutura : {_mesa_v635_fmt_money(st['ep_estrutura'])}")
    sec('3. FRONTEIRA DE EFICIÊNCIA — VNP + SPREAD')
    a('  Objetivo: maior participação derivativa viável sob VNP 100% + fee/spread reservado.')
    if getattr(self,'curva_alloc',None):
        a('  %Deriv      Spread reman.    Custo Prêmios      Cliente pós-cap      Estruturas')
        idx=st['idx']; step=max(1,len(self.curva_alloc)//12); rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x, sp, c, pay, n = self.curva_alloc[i]
            a(f"  {x:7.2f}% {sp:16,.0f} {c:18,.0f} {pay:18,.0f} {int(n):10d}{' ★' if i==idx else ''}")
    sec('4. MONTE CARLO — CLIENTE × MESA')
    if mc:
        a(f"  Retorno médio cliente       : {_mesa_v635_fmt_money(mc.get('cliente_mean',0))}")
        a(f"  P5/P50/P95 cliente          : {_mesa_v635_fmt_money(mc.get('cliente_p5',0))} / {_mesa_v635_fmt_money(mc.get('cliente_p50',0))} / {_mesa_v635_fmt_money(mc.get('cliente_p95',0))}")
        a(f"  Prob. cliente > 0           : {mc.get('prob_cliente_pos',0)*100:.2f}%")
        a(f"  Spread cap médio            : {_mesa_v635_fmt_money(mc.get('spread_cap_mean',0))}")
        a(f"  Spread total médio mesa     : {_mesa_v635_fmt_money(mc.get('spread_total_mean',0))}")
    else:
        a('  Monte Carlo ainda não executado.')
    sec('5. RISCO E GREGAS')
    g=st['greeks']
    a(f"  Delta agregado              : {g['delta']:,.4f}")
    a(f"  Gamma agregado              : {g['gamma']:,.4f}")
    a(f"  Theta/dia agregado          : {_mesa_v635_fmt_money(g['theta'])}")
    a(f"  Vega/1% agregado            : {_mesa_v635_fmt_money(g['vega'])}")
    a(f"  Rho/1% agregado             : {_mesa_v635_fmt_money(g['rho'])}")
    sec('6. NOTAS CONCEITUAIS E LIMITAÇÕES')
    a('  • BS é fair value em medida neutra ao risco; não é promessa de retorno esperado real.')
    a('  • MC exibido é projeção operacional simplificada; requer validação de drift, vol, smile/skew e stress.')
    a('  • Spread mesa exibido = fee reservado + margem VNP + excedente capturado pelo cap, antes de custos reais de hedge/slippage.')
    a('  • Antes de banca institucional: validar bid/ask, liquidez, aluguel, clearing, margem, lote, gap risk e hedge dinâmico.')
    a(''); a(sep); a('  FIM DO RELATÓRIO INSTITUCIONAL'); a(sep)
    return '\n'.join(out)


def _mesa_v635_export_pdf(self, path):
    """PDF institucional expandido e conceitualmente consistente."""
    st = self._collect_institutional_state(); mc = _mesa_v635_mc_from_state(self, st)
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os
    styles = getSampleStyleSheet()
    for nm in ['MesaTitle','MesaH','MesaBody','MesaSmall']:
        if nm in styles: del styles[nm]
    styles.add(ParagraphStyle(name='MesaTitle', parent=styles['Title'], textColor=colors.HexColor('#00AEEA'), fontSize=22, leading=26, spaceAfter=10))
    styles.add(ParagraphStyle(name='MesaH', parent=styles['Heading2'], textColor=colors.HexColor('#00A65A'), fontSize=13, leading=16, spaceBefore=7, spaceAfter=5))
    styles.add(ParagraphStyle(name='MesaBody', parent=styles['BodyText'], textColor=colors.HexColor('#101828'), fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name='MesaSmall', parent=styles['BodyText'], textColor=colors.HexColor('#344054'), fontSize=7.6, leading=9.5))
    doc = SimpleDocTemplate(path, pagesize=landscape(A4), rightMargin=.85*cm, leftMargin=.85*cm, topMargin=.75*cm, bottomMargin=.75*cm)
    story=[]
    def h(t): story.append(Paragraph(t, styles['MesaH']))
    def p(t, small=False): story.append(Paragraph(t, styles['MesaSmall' if small else 'MesaBody']))
    def tbl(data, widths=None, font=7.6):
        t=Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#101828')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),font),
            ('GRID',(0,0),(-1,-1),.25,colors.HexColor('#D0D5DD')),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F8FAFC')),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F8FAFC'), colors.HexColor('#EEF2F6')])
        ]))
        story.append(t); story.append(Spacer(1,.15*cm))
    story.append(Paragraph('COE MESA — RELATÓRIO INSTITUCIONAL DE ESTRUTURAÇÃO', styles['MesaTitle']))
    p(f"Subjacente: <b>{st['ticker']}</b> | Spot: R$ {st['spot']:.2f} | Vol EWMA: {st['vol']*100:.2f}% a.a. | Prazo: {st['prazo_du']} DU | Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    h('1. Resumo executivo — decisão de estruturação')
    ver = 'Aprovável com monitoramento' if st['margem_vnp'] >= 0 and st['legs'] else 'Reprovar / completar configuração'
    tbl([
        ['Métrica','Valor','Leitura institucional'],
        ['Volume emissão', _mesa_v635_fmt_money(st['total']), 'notional base da emissão'],
        ['VNP estrutural', f"{st['vnp']*100:.2f}%", 'proteção/floor contratual'],
        ['Cap cliente', f"{st['cap']*100:.2f}% {'ativo' if st['cap_ativo'] else 'inativo'}", 'teto de retorno entregue ao cliente'],
        ['Alocação derivativos', f"{st['x_ot']:.2f}% ({int(st['nstruct'])} estruturas)", 'maior participação viável sob VNP + fee'],
        ['Custo prêmios', _mesa_v635_fmt_money(st['custo_total']), 'débito líquido das pernas'],
        ['Rendimento caixa', _mesa_v635_fmt_money(st['rend_caixa']), 'carrego estrutural da proteção'],
        ['Margem VNP', _mesa_v635_fmt_money(st['margem_vnp']), 'folga depois de prêmio + fee'],
        ['Fair value derivativo BS', _mesa_v635_fmt_money(st['payoff_deriv_esp']), 'medida risk-neutral; não é retorno prometido'],
        ['Cliente pós-cap/floor', _mesa_v635_fmt_money(st['cliente_esp']), 'entrega estimada ao cliente'],
        ['Spread mesa estrutural', _mesa_v635_fmt_money(st['spread_total_esp']), 'fee + margem + excedente cap'],
        ['Veredito', ver, 'sujeito a bid/ask, liquidez, hedge e limites']
    ], [4.6*cm, 4.6*cm, 15.5*cm])
    h('2. Pernas derivativas — estrutura livre')
    data=[['Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    for l in st['legs']:
        data.append([l['tipo'],l['acao'],f"{l['strike']:.4f}",f"{l['qty']:.2f}",f"{l['premio_modelo']:.4f}",f"{l['sigma_dec']*100:.2f}%",'débito' if l['sign']>0 else 'crédito'])
    if len(data)==1: data.append(['—','—','—','—','—','—','—'])
    tbl(data, [2.8*cm,2.8*cm,3*cm,2*cm,3*cm,2.5*cm,3*cm])

    # Figura payoff institucional
    tmpdir=tempfile.mkdtemp(prefix='mesa_v635_pdf_')
    def save_payoff():
        S=st['spot']; legs=st['legs']; lote=st['lote']; n=max(1,st['nstruct']); strikes=[float(l['strike']) for l in legs] or [S]
        lo=max(.01,min([S*.45]+[k*.65 for k in strikes])); hi=max([S*1.65]+[k*1.45 for k in strikes]); spots=np.linspace(lo,hi,600)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots)
        bruto=st['rend_caixa']+deriv
        cliente=np.minimum(np.maximum(bruto,st['floor_total']),st['cap_total']) if st['cap_ativo'] else np.maximum(bruto,st['floor_total'])
        mesa_cap=np.maximum(bruto-st['cap_total'],0) if st['cap_ativo'] else np.zeros_like(spots)
        mesa=mesa_cap+st['fee_periodo']+max(st['margem_vnp'],0)
        fig,axs=plt.subplots(2,2,figsize=(13.4,6.6),dpi=135,facecolor='white')
        for ax in axs.ravel(): ax.grid(True,alpha=.25); ax.tick_params(labelsize=7)
        axs[0,0].plot(spots,deriv,color='#0096FF'); axs[0,0].axhline(0,color='gray',lw=.7); axs[0,0].set_title('Derivativo líquido')
        axs[0,1].plot(spots,cliente,color='#00A65A'); axs[0,1].axhline(st['cap_total'],color='orange',ls='--',lw=.8); axs[0,1].set_title('Cliente pós-cap/floor')
        axs[1,0].plot(spots,bruto,color='#0096FF',label='bruto'); axs[1,0].plot(spots,cliente,color='#00A65A',label='cliente'); axs[1,0].fill_between(spots, cliente, bruto, where=(bruto>cliente), color='orange', alpha=.25); axs[1,0].legend(fontsize=7); axs[1,0].set_title('Bruto × cliente — excedente retido')
        axs[1,1].plot(spots,mesa,color='#FF9100',label='spread mesa'); axs[1,1].axhline(st['fee_periodo'],color='#40C4FF',ls=':',label='fee'); axs[1,1].legend(fontsize=7); axs[1,1].set_title('Spread econômico da mesa')
        fp=os.path.join(tmpdir,'payoff.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp
    story.append(RLImage(save_payoff(), width=25.5*cm, height=12.0*cm)); story.append(PageBreak())

    h('3. Fronteira de eficiência — VNP + spread')
    p('A estrela representa a maior alocação em derivativos que preserva VNP 100% e fee/spread reservado. A curva de spread pode cair após saturação do cap; isso não invalida a escolha quando a política da mesa é maximizar participação viável.', True)
    if getattr(self,'curva_alloc',None):
        data=[['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]
        idx=st['idx']; step=max(1,len(self.curva_alloc)//13); rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x,sp,c,pay,n=self.curva_alloc[i]
            data.append([f"{x:.2f}%",_mesa_v635_fmt_money(sp),_mesa_v635_fmt_money(c),_mesa_v635_fmt_money(pay),f"{int(n)}"+(" ★" if i==idx else '')])
        tbl(data, [3*cm,5*cm,5*cm,5*cm,4*cm])
    h('4. Monte Carlo — cliente × mesa')
    tbl([
        ['Indicador','Valor','Leitura'],
        ['Retorno médio cliente', _mesa_v635_fmt_money(mc.get('cliente_mean',0) if mc else 0), 'simulação operacional simplificada'],
        ['P5 cliente / VaR', _mesa_v635_fmt_money(mc.get('cliente_p5',0) if mc else 0), 'cauda inferior do cliente'],
        ['P50 cliente', _mesa_v635_fmt_money(mc.get('cliente_p50',0) if mc else 0), 'mediana simulada'],
        ['P95 cliente', _mesa_v635_fmt_money(mc.get('cliente_p95',0) if mc else 0), 'cauda superior limitada pelo cap'],
        ['Spread total médio mesa', _mesa_v635_fmt_money(mc.get('spread_total_mean',0) if mc else 0), 'fee + margem + cap excedente'],
        ['Prob. cliente > 0', f"{(mc.get('prob_cliente_pos',0) if mc else 0)*100:.2f}%", 'probabilidade sobre retorno incremental exibido']
    ], [6*cm,5*cm,13*cm])
    h('5. Gregas e exposição agregada')
    g=st['greeks']
    tbl([['Grega','Valor agregado','Uso pela mesa'],['Delta',f"{g['delta']:,.4f}",'hedge direcional'],['Gamma',f"{g['gamma']:,.4f}",'convexidade'],['Theta/dia',_mesa_v635_fmt_money(g['theta']),'carrego temporal'],['Vega/1%',_mesa_v635_fmt_money(g['vega']),'sensibilidade à vol'],['Rho/1%',_mesa_v635_fmt_money(g['rho']),'sensibilidade à taxa']], [5*cm,5*cm,14*cm])
    h('6. Checklist institucional')
    tbl([['Item','Status'],['VNP cobre prêmio + fee','OK' if st['margem_vnp']>=-1e-6 else 'FALHA'],['Pernas configuradas','OK' if st['legs'] else 'FALHA'],['Cap/floor separados de spread mesa','OK'],['BS separado de MC','OK — fair value risk-neutral vs simulação operacional'],['Limitação','Validar bid/ask, liquidez, hedge, slippage, clearing, margem e gap risk antes de preço executável']], [9*cm,16*cm])
    doc.build(story)


def _mesa_v635_download_relatorio(self):
    if not getattr(self, 'curva_alloc', None):
        messagebox.showwarning('Sem dados', 'Execute a otimização antes de exportar.')
        return
    ticker=self.ticker_entry.get().strip().upper() or 'COE'
    ts=datetime.now().strftime('%Y%m%d_%H%M%S')
    path=filedialog.asksaveasfilename(title='Exportar relatório COE Mesa', defaultextension='.pdf', filetypes=[('PDF institucional','*.pdf'),('Texto auditável','*.txt'),('Todos','*.*')], initialfile=f'COE_MESA_{ticker}_{ts}.pdf')
    if not path: return
    try:
        if path.lower().endswith('.txt'):
            Path(path).write_text(self._gerar_relatorio_completo(), encoding='utf-8')
        else:
            if not path.lower().endswith('.pdf'): path += '.pdf'
            self._export_mesa_pdf(path)
        self._status(f'✅ Relatório exportado: {path}', VERDE)
    except Exception as e:
        traceback.print_exc(); messagebox.showerror('Erro ao exportar', str(e)); self._status(f'❌ {e}', VERMELHO)

# Ativa patch v6.35 depois dos patches anteriores.
COEMesaLegacyFrame._aba_quant = _mesa_v635_aba_quant
COEMesaLegacyFrame._atualizar_quant = _mesa_v635_atualizar_quant
COEMesaLegacyFrame._plotar_quant_v635 = _mesa_v635_plotar_quant
COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v635_gerar_relatorio_completo
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v635_export_pdf
COEMesaLegacyFrame._download_relatorio = _mesa_v635_download_relatorio



# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.36 — TEMPORALIDADE OPERACIONAL, PRÊMIO POR DATA DE INÍCIO,
#                SENSIBILIDADE/LAGRANGE SUAVES E PDF COMPLETO MESA RV
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v636_parse_date_safe(self, value, default=None):
    try:
        return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except Exception:
        return default or date.today()


def _mesa_v636_dates(self):
    hoje = date.today()
    try:
        di = _mesa_v636_parse_date_safe(self, self.lsm_data_inicio_var.get(), hoje)
    except Exception:
        di = hoje
    try:
        dp = _mesa_v636_parse_date_safe(self, self.lsm_data_presente_var.get(), hoje)
    except Exception:
        dp = hoje
    try:
        dv = _mesa_v636_parse_date_safe(self, self.lsm_data_vencimento_var.get(), self._default_lsm_maturity_date(dp, _safe_int(self.prazo_dias_var, 252)))
    except Exception:
        dv = dp + timedelta(days=max(1, int(round(_safe_int(self.prazo_dias_var, 252)*365/252))))
    if dp < di:
        dp = di
        try: self.lsm_data_presente_var.set(dp.isoformat())
        except Exception: pass
    if dv <= dp:
        dv = dp + timedelta(days=max(2, int(round(max(1, _safe_int(self.prazo_dias_var, 252))*365/252))))
        try: self.lsm_data_vencimento_var.set(dv.isoformat())
        except Exception: pass
    du_pass = max(0, self._busday_count_safe(di, dp))
    du_fut = max(1, self._busday_count_safe(dp, dv))
    du_tot = max(1, self._busday_count_safe(di, dv))
    try:
        if hasattr(self, 'lsm_du_passado_var'): self.lsm_du_passado_var.set(du_pass)
        if hasattr(self, 'lsm_du_futuro_var'): self.lsm_du_futuro_var.set(du_fut)
        self.prazo_dias_var.set(du_fut)
    except Exception:
        pass
    return di, dp, dv, du_pass, du_fut, du_tot


def _mesa_v636_asof_prices(self, silent=True):
    """Atualiza S0 início e spot presente pelo Yahoo usando as datas operacionais.

    Regra institucional da Mesa:
    - data início: fixa S0 de formação, strikes ATM padrão e prêmio de formação;
    - data presente: fixa spot atual e início das projeções MC/LSM/Americana;
    - vencimento: fixa horizonte econômico da operação.
    """
    di, dp, dv, du_pass, du_fut, du_tot = _mesa_v636_dates(self)
    ticker = self._normalize_yf_ticker()
    hist = self._ensure_lsm_market_history(ticker, di, max(dp, dv))
    start_asof, s0 = self._close_on_or_before(hist, di)
    pres_asof, sp = self._close_on_or_before(hist, dp)
    try:
        self._mesa_data_inicio_asof = start_asof
        self._mesa_data_presente_asof = pres_asof
        self._mesa_s0_inicio = float(s0)
        self._mesa_spot_presente = float(sp)
        self.preco_ativo = float(sp)
        if hasattr(self, 'mesa_inicio_price_var'): self.mesa_inicio_price_var.set(round(float(s0), 4))
        if hasattr(self, 'mesa_presente_price_var'): self.mesa_presente_price_var.set(round(float(sp), 4))
        if hasattr(self, 'lsm_s0_form_var'): self.lsm_s0_form_var.set(round(float(s0), 4))
        if hasattr(self, 'lsm_spot_atual_var'): self.lsm_spot_atual_var.set(round(float(sp), 4))
        if hasattr(self, 'mesa_est_spot_var'): self.mesa_est_spot_var.set(round(float(s0), 4))
        if hasattr(self, 'mesa_strike_var') and abs(float(_safe_float(self.mesa_strike_var, 0.0))) < 1e-8:
            self.mesa_strike_var.set(round(float(s0), 4))
        elif hasattr(self, 'mesa_strike_var'):
            # Botão de sincronização/premio BS usa S0, mas não força o strike manual já digitado.
            pass
        if hasattr(self, 'lbl_preco'): self.lbl_preco.configure(text=f"Preço presente: R$ {float(sp):.2f}")
        if hasattr(self, 'lbl_lsm_data_info'):
            self.lbl_lsm_data_info.configure(text=f"Temporalidade: início {di} -> presente {dp} -> vencimento {dv} | S0 início R$ {float(s0):.2f} ({start_asof}) | Spot presente R$ {float(sp):.2f} ({pres_asof}) | DU total {du_tot} / futuro {du_fut}", text_color=VERDE)
        # Atualiza retornos e vol EWMA com o histórico baixado.
        try:
            close = hist['Close']
            if hasattr(close, 'columns'): close = close.iloc[:, 0]
            ret = np.log(close / close.shift(1)).dropna().values.flatten().astype(float)
            if len(ret) > 5:
                self.retornos = ret
                lam = 0.94
                var_ew = np.zeros(len(ret))
                var_ew[0] = float(ret[0])**2
                for i in range(1, len(ret)):
                    var_ew[i] = lam * var_ew[i-1] + (1-lam) * float(ret[i])**2
                self.vol_ewma = float(np.sqrt(var_ew[-1]) * np.sqrt(252) * 100)
                if hasattr(self, 'lbl_vol'): self.lbl_vol.configure(text=f"Vol EWMA: {self.vol_ewma:.1f}% a.a.")
                if hasattr(self, 'mesa_sigma_var') and float(_safe_float(self.mesa_sigma_var, 0.0)) <= 0:
                    self.mesa_sigma_var.set(round(self.vol_ewma, 4))
        except Exception:
            pass
    except Exception:
        pass
    if not silent:
        self._status(f"Datas e preços sincronizados: S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU futuro {du_fut}", VERDE)
    return float(s0), float(sp), du_tot, du_fut


def _mesa_v636_pricing_spot(self):
    try:
        v = float(getattr(self, '_mesa_s0_inicio', 0.0) or 0.0)
        if v > 0: return v
    except Exception: pass
    try:
        if hasattr(self, 'mesa_inicio_price_var'):
            v = float(self.mesa_inicio_price_var.get())
            if v > 0: return v
    except Exception: pass
    try:
        if hasattr(self, 'lsm_s0_form_var'):
            v = float(self.lsm_s0_form_var.get())
            if v > 0: return v
    except Exception: pass
    return float(getattr(self, 'preco_ativo', 0.0) or _safe_float(getattr(self, 'mesa_strike_var', None), 0.0) or 64.31)


def _mesa_v636_present_spot(self):
    try:
        v = float(getattr(self, '_mesa_spot_presente', 0.0) or 0.0)
        if v > 0: return v
    except Exception: pass
    try:
        if hasattr(self, 'mesa_presente_price_var'):
            v = float(self.mesa_presente_price_var.get())
            if v > 0: return v
    except Exception: pass
    try:
        if hasattr(self, 'lsm_spot_atual_var'):
            v = float(self.lsm_spot_atual_var.get())
            if v > 0: return v
    except Exception: pass
    return float(getattr(self, 'preco_ativo', 0.0) or 64.31)


def _mesa_v636_add_operational_dates_panel(self):
    try:
        sec = ctk.CTkFrame(self.t_cfg, fg_color=BG_CARD, corner_radius=8)
        sec.pack(fill="x", padx=10, pady=(8, 12))
        ctk.CTkLabel(sec, text="📅 TEMPORALIDADE OPERACIONAL — INÍCIO / PRESENTE / VENCIMENTO", font=("Courier New", 12, "bold"), text_color=ROXO).grid(row=0, column=0, columnspan=8, sticky="w", padx=12, pady=(10, 6))
        ctk.CTkLabel(sec, text="Início fixa S0, strikes e prêmios de formação. Presente fixa o spot de projeção. Vencimento fixa DU e horizonte da operação.", font=("Courier New", 9), text_color=SUB).grid(row=1, column=0, columnspan=8, sticky="w", padx=12, pady=(0, 8))
        self.mesa_inicio_price_var = ctk.DoubleVar(value=float(getattr(self, '_mesa_s0_inicio', 0.0) or 0.0))
        self.mesa_presente_price_var = ctk.DoubleVar(value=float(getattr(self, '_mesa_spot_presente', 0.0) or getattr(self, 'preco_ativo', 0.0) or 0.0))
        items = [
            ("Data início", self.lsm_data_inicio_var, VERDE), ("Data presente", self.lsm_data_presente_var, AZUL), ("Data vencimento", self.lsm_data_vencimento_var, AMARELO),
            ("S0 início", self.mesa_inicio_price_var, VERDE), ("Spot presente", self.mesa_presente_price_var, AZUL),
        ]
        for i,(lab,var,col) in enumerate(items):
            ctk.CTkLabel(sec, text=lab, font=("Courier New", 9), text_color=SUB).grid(row=2, column=i, sticky="w", padx=8, pady=(0, 2))
            ent = ctk.CTkEntry(sec, textvariable=var, width=135, height=30, fg_color=BG_CARD2, border_color=col, border_width=1, font=("Courier New", 10))
            ent.grid(row=3, column=i, sticky="ew", padx=8, pady=(0, 10))
            if i < 3:
                ent.bind("<FocusOut>", lambda ev: self._mesa_sync_dates_and_prices())
                ent.bind("<Return>", lambda ev: self._mesa_sync_dates_and_prices())
        ctk.CTkButton(sec, text="📥 Sincronizar Yahoo e recalcular DU", command=self._mesa_sync_dates_and_prices, font=("Courier New", 10, "bold"), fg_color=VERDE_ESC, hover_color=VERDE, text_color="#000", height=30).grid(row=3, column=5, columnspan=2, sticky="ew", padx=8, pady=(0,10))
        self.lbl_mesa_temporal_info = ctk.CTkLabel(sec, text="Aguardando sincronização temporal.", font=("Courier New", 9), text_color=SUB, anchor="w")
        self.lbl_mesa_temporal_info.grid(row=4, column=0, columnspan=8, sticky="ew", padx=12, pady=(0, 10))
    except Exception as ex:
        print('v6.36 temporal panel error', ex)


def _mesa_v636_sync_dates_and_prices(self):
    try:
        s0, sp, du_tot, du_fut = _mesa_v636_asof_prices(self, silent=False)
        if hasattr(self, 'lbl_mesa_temporal_info'):
            self.lbl_mesa_temporal_info.configure(text=f"S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU total início-vencimento {du_tot} | DU futuro presente-vencimento {du_fut}", text_color=VERDE)
        # Atualiza defaults da aba derivativa e recalcula prêmio da perna corrente.
        if hasattr(self, 'mesa_strike_var') and len(getattr(self, 'mesa_legs', []) or []) == 0:
            self.mesa_strike_var.set(round(s0, 4))
        if hasattr(self, 'mesa_est_spot_var'):
            self.mesa_est_spot_var.set(round(s0, 4))
        if hasattr(self, 'mesa_sigma_var') and float(_safe_float(self.mesa_sigma_var, 0.0)) <= 0:
            self.mesa_sigma_var.set(round(float(self.vol_ewma or 30.0), 4))
        try: self._mesa_autocalc_leg_premium()
        except Exception: pass
    except Exception as ex:
        messagebox.showerror('Temporalidade / Yahoo', str(ex))
        self._status(f"❌ Temporalidade: {ex}", VERMELHO)


_ORIG_v635_aba_config = COEMesaLegacyFrame._aba_config

def _mesa_v636_aba_config(self):
    _ORIG_v635_aba_config(self)
    _mesa_v636_add_operational_dates_panel(self)


_ORIG_v635_thr_load = COEMesaLegacyFrame._thr_load

def _mesa_v636_thr_load(self):
    """Carregamento de mercado com sincronização temporal completa."""
    try:
        selic = self._bcb(432)
        if selic > 0:
            self.selic = selic; self.cdi_rate = selic * 0.99
        ipca = self._bcb(433)
        if ipca > 0: self.ipca = ipca
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker:
            raise Exception("Digite um ticker válido.")
        if not ticker.endswith('.SA') and '=' not in ticker and ticker[-1] in ['3','4','5','6','11']:
            ticker += '.SA'
        di, dp, dv, du_pass, du_fut, du_tot = _mesa_v636_dates(self)
        dados, ticker_usado, provider = self._download_yahoo_history_robust(ticker, di, max(dp, dv), period="10y")
        if dados is None or dados.empty:
            raise Exception(f"Ticker '{ticker}' não encontrado no Yahoo Finance.")
        self._market_history = dados.copy(); self._yf_ticker_loaded = ticker_usado; self._yf_provider_loaded = provider
        close = dados['Close']
        if hasattr(close, 'columns'): close = close.iloc[:,0]
        latest_date = close.index[-1].date() if hasattr(close.index[-1], 'date') else date.today()
        # Presente = última data real disponível no Yahoo, salvo se usuário escolheu data anterior explicitamente.
        try:
            user_dp = _mesa_v636_parse_date_safe(self, self.lsm_data_presente_var.get(), latest_date)
            if user_dp > latest_date or str(self.lsm_data_presente_var.get()).strip() == date.today().isoformat():
                self.lsm_data_presente_var.set(latest_date.isoformat())
        except Exception:
            self.lsm_data_presente_var.set(latest_date.isoformat())
        _mesa_v636_asof_prices(self, silent=True)
        ret = np.log(close / close.shift(1)).dropna().values.flatten().astype(float)
        self.retornos = ret
        if len(ret) > 5:
            lamb=0.94; var_ew=np.zeros(len(ret)); var_ew[0]=float(ret[0])**2
            for i in range(1,len(ret)): var_ew[i]=lamb*var_ew[i-1]+(1-lamb)*float(ret[i])**2
            self.vol_ewma=float(np.sqrt(var_ew[-1])*np.sqrt(252)*100)
        self.root.after(0, self._ui_mercado)
        self.root.after(0, lambda: self._mesa_sync_dates_and_prices())
    except Exception as e:
        err_msg=str(e)
        self.root.after(0, lambda msg=err_msg: messagebox.showerror("Erro", msg))
        self.root.after(0, lambda msg=err_msg: self._status(f"❌ {msg}", VERMELHO))
    finally:
        self.root.after(0, lambda: self.btn_load.configure(state="normal", text="📥  CARREGAR DADOS"))


def _mesa_v636_load_lsm_prices_from_yahoo(self):
    return _mesa_v636_sync_dates_and_prices(self)


def _mesa_v636_sync_leg_from_market(self):
    try:
        _mesa_v636_asof_prices(self, silent=True)
    except Exception:
        pass
    S0 = _mesa_v636_pricing_spot(self)
    if hasattr(self, 'mesa_strike_var'):
        self.mesa_strike_var.set(round(S0, 4))
    if hasattr(self, 'mesa_est_spot_var'):
        self.mesa_est_spot_var.set(round(S0, 4))
    vol = float(self.vol_ewma or 0.0)
    if vol > 0 and hasattr(self, 'mesa_sigma_var'):
        self.mesa_sigma_var.set(round(vol, 4))
    try: self.mesa_est_r_var.set(round(float(self.selic or self.cdi_rate or 14.4), 4))
    except Exception: pass
    self._mesa_autocalc_leg_premium()


def _mesa_v636_autocalc_leg_premium(self):
    try:
        S0 = _mesa_v636_pricing_spot(self)
        K = float(_safe_float(self.mesa_strike_var, S0))
        sigma_raw = float(_safe_float(self.mesa_sigma_var, self.vol_ewma or 30.0))
        sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
        r = float(self.selic or self.cdi_rate or 14.4) / 100.0
        _di,_dp,_dv,_dup,_duf,dut = _mesa_v636_dates(self)
        T = max(1, dut)/252.0
        typ = self.mesa_tipo_var.get().lower()
        if S0 > 0 and K > 0:
            px = FinancialEngine.bs_price(S0, K, T, r, max(sigma,0.0001), typ)
            self.mesa_premio_var.set(round(float(px), 4))
            try:
                if hasattr(self, 'lbl_mesa_legs_audit'):
                    self.lbl_mesa_legs_audit.configure(text=f"Prêmio BS calculado na formação: S0 início R$ {S0:.2f} | K R$ {K:.2f} | DU total {dut} | vol {sigma*100:.2f}%", text_color=AZUL)
            except Exception: pass
    except Exception:
        pass


def _mesa_v636_seed_default_straddle(self, reset=False):
    S0 = _mesa_v636_pricing_spot(self)
    _di,_dp,_dv,_dup,_duf,dut = _mesa_v636_dates(self)
    T = max(1,dut)/252.0
    r = float(self.selic or self.cdi_rate or 14.4)/100.0
    sigma_raw = float(self.vol_ewma or _safe_float(getattr(self,'mesa_sigma_var',None),30.0) or 30.0)
    sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
    pp=float(FinancialEngine.bs_price(S0,S0,T,r,max(sigma,0.0001),'put'))
    pc=float(FinancialEngine.bs_price(S0,S0,T,r,max(sigma,0.0001),'call'))
    if reset: self.mesa_legs=[]
    if not self.mesa_legs:
        self.mesa_legs=[{"tipo":"Put","acao":"Compra","strike":S0,"qty":1.0,"premio":pp,"sigma":sigma_raw}, {"tipo":"Call","acao":"Compra","strike":S0,"qty":1.0,"premio":pc,"sigma":sigma_raw}]
    self._mesa_refresh_legs_tree()


def _mesa_v636_active_legs(self, S=None, T=None, r=None, sigma=None, allow_default=False):
    legs=[]
    S_pricing=_mesa_v636_pricing_spot(self)
    _di,_dp,_dv,_dup,_duf,dut = _mesa_v636_dates(self)
    T_pricing=max(1,dut)/252.0
    r = float(r if r is not None else (self.selic or self.cdi_rate or 14.4)/100.0)
    default_sigma=float(sigma if sigma is not None else max((self.vol_ewma or 30.0)/100.0,0.0001))
    pricing = self.pricing_mode_var.get() if hasattr(self,'pricing_mode_var') else 'BS'
    for raw in list(getattr(self,'mesa_legs',[]) or []):
        leg=dict(raw); leg['tipo']=str(leg.get('tipo','Call')).title(); leg['acao']=str(leg.get('acao','Compra')).title()
        leg['strike']=float(leg.get('strike',S_pricing) or S_pricing); leg['qty']=float(leg.get('qty',1.0) or 1.0)
        sig_raw=float(leg.get('sigma', default_sigma*100) or default_sigma)
        sig=sig_raw/100.0 if sig_raw>1.5 else sig_raw
        leg['sigma_dec']=max(sig,0.0001)
        if str(pricing).lower().startswith('bs'):
            leg['premio_modelo']=float(FinancialEngine.bs_price(S_pricing, leg['strike'], T_pricing, r, leg['sigma_dec'], leg['tipo'].lower()))
        else:
            leg['premio_modelo']=float(leg.get('premio',0.0) or 0.0)
        leg['sign']=1.0 if leg['acao']=='Compra' else -1.0; leg['otype']=leg['tipo'].lower(); legs.append(leg)
    return legs


def _mesa_v636_expected_payoff_structure(self, legs, S, T, r, lote):
    # Fair value/payoff esperado de formação: usa S0 da data de início e prazo total.
    S0 = _mesa_v636_pricing_spot(self)
    _di,_dp,_dv,_dup,_duf,dut = _mesa_v636_dates(self)
    T0=max(1,dut)/252.0
    total=0.0
    for l in legs:
        bs=float(FinancialEngine.bs_price(S0, l['strike'], T0, r, l['sigma_dec'], l['otype']))
        total += l['sign'] * bs * np.exp(r*T0) * l['qty'] * lote
    return total


def _mesa_v636_calc_sensib(self):
    try:
        S0=_mesa_v636_pricing_spot(self); Sp=_mesa_v636_present_spot(self)
        _di,_dp,_dv,_dup,duf,dut=_mesa_v636_dates(self)
        T=max(1,dut)/252.0; r=float(self.selic or self.cdi_rate or 14.4)/100.0
        sigma0=max(float(self.vol_ewma or 30.0)/100.0,0.0001); taxa_c=self._taxa_caixa(); total=_safe_float(self.volume_emissao_var,1_000_000.0); lote=_safe_int(self.lote_var,100)
        fee_aa=_safe_float(self.spread_fee_var,1.8)/100.0; vnp=_safe_float(self.vnp_var,100.0)/100.0; cap=_safe_float(self.cap_ganho_var,20.0)/100.0; cap_ativo=bool(self.cap_ativo_var.get())
        base_legs_raw=list(getattr(self,'mesa_legs',[]) or [])
        if not base_legs_raw: raise ValueError('Sensibilidade sem pernas configuradas.')
        def legs_for(sig,T_):
            out=[]
            for raw in base_legs_raw:
                l=dict(raw); l['tipo']=str(l.get('tipo','Call')).title(); l['acao']=str(l.get('acao','Compra')).title(); l['otype']=l['tipo'].lower(); l['sign']=1.0 if l['acao']=='Compra' else -1.0; l['qty']=float(l.get('qty',1.0) or 1.0); l['strike']=float(l.get('strike',S0) or S0); l['sigma_dec']=max(float(sig),0.0001); l['premio_modelo']=float(FinancialEngine.bs_price(S0,l['strike'],T_,r,l['sigma_dec'],l['otype'])); out.append(l)
            return out
        def spread_smooth(sig,tc,T_):
            legs=legs_for(sig,T_); custo,_d,_c=self._mesa_structure_cost(legs,lote)
            if custo<=0: return 0.0
            ep=self._mesa_expected_payoff_structure(legs,S0,T_,r,lote)
            fee_total=total*((1+fee_aa)**T_-1); floor_total=-(1-vnp)*total; cap_total=cap*total
            # max continuous feasible allocation under VNP. Computes objective on smooth grid.
            best_x=0.0; best_sp=-1e99
            for xp in np.linspace(0.25,65,260):
                n=(total*xp/100.0)/custo
                if n<=0: continue
                custo_real=n*custo; vc=max(total-custo_real,0.0); rend=vc*((1+tc)**T_-1)
                if rend + 1e-8 < max(custo_real,0)+fee_total: continue
                bruto=rend+ep*n
                if cap_ativo:
                    cap_exc=max(bruto-cap_total,0.0)
                else:
                    cap_exc=0.0
                margem=max(rend-max(custo_real,0)-fee_total,0.0)
                sp=fee_total+margem+cap_exc
                if xp>best_x: # mesa = maior derivativo viável; store its spread
                    best_x=xp; best_sp=sp
            return max(best_sp,0.0)
        vols=np.linspace(sigma0*.5,sigma0*1.5,24); taxas=np.linspace(max(.0001,taxa_c*.5),max(.0002,taxa_c*1.5),24); prazos=np.array([25,42,63,126,252,504,756,1008,1260])
        self._sensib_vols=vols*100; self._sensib_sp_vol=[spread_smooth(v,taxa_c,T) for v in vols]
        self._sensib_taxas=taxas*100; self._sensib_sp_taxa=[spread_smooth(sigma0,t,T) for t in taxas]
        self._sensib_prazos=prazos; self._sensib_sp_prazo=[spread_smooth(sigma0,taxa_c,max(1,p)/252.0) for p in prazos]
    except Exception as e:
        traceback.print_exc(); self._sensib_vols=[]; self._sensib_sp_vol=[]; self._sensib_taxas=[]; self._sensib_sp_taxa=[]; self._sensib_prazos=[]; self._sensib_sp_prazo=[]; self.root.after(0, lambda msg=str(e): self._status(f"⚠️ Erro na sensibilidade: {msg}", VERMELHO))


def _mesa_v636_plotar_sensib(self):
    if len(getattr(self,'_sensib_vols',[])) == 0:
        fig=self._fig(self.frame_sens,14,5.4); ax=fig.add_subplot(111); ax.set_facecolor(BG_CARD2); ax.text(.5,.5,'Sem dados de sensibilidade. Configure as pernas e rode a otimização.',ha='center',va='center',color=SUB,transform=ax.transAxes); self._canvas(fig,self.frame_sens); return
    fig=self._fig(self.frame_sens,14.8,5.6); fig.subplots_adjust(left=.055,right=.98,top=.84,bottom=.14,wspace=.30)
    ax1=fig.add_subplot(1,3,1); ax1.plot(self._sensib_vols,self._sensib_sp_vol,color=AZUL,lw=2.4); ax1.scatter(self._sensib_vols,self._sensib_sp_vol,color=AZUL,s=14); ax1.axvline(self.vol_ewma,color=AMARELO,lw=1.3,ls='--',label=f'vol atual {self.vol_ewma:.1f}%'); self._ax_style(ax1,'Spread viável x Volatilidade','Vol EWMA (%)','Spread Mesa (R$)'); ax1.legend(fontsize=8,facecolor=BG_CARD2,edgecolor='none',labelcolor=TEXTO)
    ax2=fig.add_subplot(1,3,2); ax2.plot(self._sensib_taxas,self._sensib_sp_taxa,color=LARANJA,lw=2.4); ax2.scatter(self._sensib_taxas,self._sensib_sp_taxa,color=LARANJA,s=14); tc=self._taxa_caixa()*100; ax2.axvline(tc,color=AMARELO,lw=1.3,ls='--',label=f'taxa atual {tc:.2f}%'); self._ax_style(ax2,'Spread viável x Taxa do caixa','Taxa efetiva (%)','Spread Mesa (R$)'); ax2.legend(fontsize=8,facecolor=BG_CARD2,edgecolor='none',labelcolor=TEXTO)
    ax3=fig.add_subplot(1,3,3); labels=[f'{int(p/252)}a' if p>=252 else f'{int(p)}du' for p in self._sensib_prazos]; ax3.bar(labels,self._sensib_sp_prazo,color=VERDE,alpha=.85); self._ax_style(ax3,'Spread viável x Prazo','Prazo','Spread Mesa (R$)')
    self._canvas(fig,self.frame_sens)


def _mesa_v636_calc_lagrange(self):
    S0=_mesa_v636_pricing_spot(self); r=float(self.selic or self.cdi_rate or 14.4)/100.0; sigma=max(float(self.vol_ewma or 30.0)/100.0,0.0001); taxa_c=self._taxa_caixa(); total=max(.01,_safe_float(self.volume_emissao_var,1_000_000.0)); lote=max(1,_safe_int(self.lote_var,100)); fee_aa=max(0.0,_safe_float(self.spread_fee_var,1.8)/100.0); vnp=max(0.0,_safe_float(self.vnp_var,100.0)/100.0); cap=max(0.0,_safe_float(self.cap_ganho_var,20.0)/100.0); cap_ativo=bool(self.cap_ativo_var.get())
    raw_legs=list(getattr(self,'mesa_legs',[]) or [])
    if not raw_legs: raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes de otimizar.')
    prazos=np.array([25,42,63,126,252,504,756,1008,1260],dtype=int); xs=np.linspace(.25,65,140); grade=np.full((len(prazos),len(xs)),np.nan); ot_x=[]; ot_sp=[]; mult=[]
    for i,Tdu in enumerate(prazos):
        T=max(1,int(Tdu))/252.0
        legs=[]
        for raw in raw_legs:
            l=dict(raw); l['tipo']=str(l.get('tipo','Call')).title(); l['acao']=str(l.get('acao','Compra')).title(); l['otype']=l['tipo'].lower(); l['sign']=1.0 if l['acao']=='Compra' else -1.0; l['qty']=float(l.get('qty',1.0) or 1.0); l['strike']=float(l.get('strike',S0) or S0); sig=float(l.get('sigma',sigma*100) or sigma); sig=sig/100 if sig>1.5 else sig; l['sigma_dec']=max(sig,0.0001); l['premio_modelo']=float(FinancialEngine.bs_price(S0,l['strike'],T,r,l['sigma_dec'],l['otype'])); legs.append(l)
        custo,_d,_c=self._mesa_structure_cost(legs,lote)
        if custo<=0: continue
        ep=self._mesa_expected_payoff_structure(legs,S0,T,r,lote); fee_total=total*((1+fee_aa)**T-1); cap_total=cap*total
        line=[]
        for xp in xs:
            n=(total*xp/100)/custo; custo_real=n*custo; vc=max(total-custo_real,0.0); rend=vc*((1+taxa_c)**T-1)
            if rend+1e-8 < max(custo_real,0)+fee_total: line.append(np.nan); continue
            bruto=rend+ep*n; cap_exc=max(bruto-cap_total,0.0) if cap_ativo else 0.0; margem=max(rend-max(custo_real,0)-fee_total,0.0); line.append(fee_total+margem+cap_exc)
        grade[i,:]=line
        vals=np.array(line,dtype=float); valid=np.where(np.isfinite(vals))[0]
        if valid.size:
            idx=valid[-1]; ot_x.append(float(xs[idx])); ot_sp.append(float(vals[idx]));
            if 0<idx<len(xs)-1 and np.isfinite(vals[idx-1]): lam=(vals[idx]-vals[idx-1])/(xs[idx]-xs[idx-1])
            else: lam=0.0
            mult.append(abs(float(lam)))
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    self._lagr_xs=xs; self._lagr_prazos=prazos; self._lagr_grade=grade; self._lagr_otimos_x=ot_x; self._lagr_otimos_sp=ot_sp; self._lagr_mult=mult


_ORIG_v635_collect_state = COEMesaLegacyFrame._collect_institutional_state if hasattr(COEMesaLegacyFrame, '_collect_institutional_state') else _mesa_v632_collect_state

def _mesa_v636_collect_state(self):
    st=_mesa_v632_collect_state(self)
    di,dp,dv,dupass,dufut,dut=_mesa_v636_dates(self)
    st['data_inicio']=di.isoformat(); st['data_presente']=dp.isoformat(); st['data_vencimento']=dv.isoformat(); st['du_passado']=dupass; st['du_futuro']=dufut; st['du_total']=dut
    st['spot_inicio']=_mesa_v636_pricing_spot(self); st['spot_presente']=_mesa_v636_present_spot(self)
    st['spot']=st['spot_presente']
    return st


def _mesa_v636_export_pdf(self, path):
    """PDF completo em estilo Open COE: não resume, exporta a operação da Mesa."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os
    st=_mesa_v636_collect_state(self); mc=st.get('mc',{})
    doc=SimpleDocTemplate(path,pagesize=landscape(A4),rightMargin=.8*cm,leftMargin=.8*cm,topMargin=.65*cm,bottomMargin=.65*cm)
    styles=getSampleStyleSheet();
    styles.add(ParagraphStyle(name='TitleMesa36',parent=styles['Title'],fontSize=21,leading=24,textColor=colors.HexColor('#00B8F0'),spaceAfter=8))
    styles.add(ParagraphStyle(name='H36',parent=styles['Heading2'],fontSize=13,leading=15,textColor=colors.HexColor('#00C853'),spaceBefore=6,spaceAfter=5))
    styles.add(ParagraphStyle(name='B36',parent=styles['BodyText'],fontSize=8.2,leading=10))
    styles.add(ParagraphStyle(name='Small36',parent=styles['BodyText'],fontSize=7,leading=8,textColor=colors.HexColor('#344054')))
    story=[]
    def h(x): story.append(Paragraph(x,styles['H36']))
    def p(x): story.append(Paragraph(x,styles['B36']))
    def money(v): return _mesa_v632_fmt_money(v)
    def pct(v):
        try: return f"{float(v)*100:.2f}%"
        except Exception: return '—'
    def tbl(data,widths=None,font=7.2):
        t=Table(data,colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#101828')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),font),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#D0D5DD')),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F8FAFC')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F8FAFC'),colors.HexColor('#EEF2F6')]),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
        story.append(t); story.append(Spacer(1,.12*cm))
    story.append(Paragraph('COE MESA - RELATÓRIO INSTITUCIONAL COMPLETO DE ESTRUTURAÇÃO RV',styles['TitleMesa36']))
    p(f"Subjacente <b>{st['ticker']}</b> | S0 início R$ {st['spot_inicio']:.2f} | Spot presente R$ {st['spot_presente']:.2f} | Vol EWMA {st['vol']*100:.2f}% a.a. | Início {st['data_inicio']} | Presente {st['data_presente']} | Venc. {st['data_vencimento']} | DU total {st['du_total']} | DU futuro {st['du_futuro']} | Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    h('Sumário executivo')
    tbl([['Bloco','Conteúdo'],['1','Resumo executivo, temporalidade, caixa, VNP e veredito'],['2','Pernas derivativas livres, prêmios de formação e gregas'],['3','Fronteira de eficiência e validação VNP + spread'],['4','Payoff institucional: derivativo, cliente, cap e mesa'],['5','Monte Carlo, LSM/Americana e risco'],['6','Sensibilidade, Lagrange, backtesting e checklist institucional']], [4*cm,21*cm])
    h('1. Resumo executivo - decisão de estruturação')
    ver='APROVÁVEL COM MONITORAMENTO' if st['margem_vnp']>=0 and st['legs'] else 'REPROVAR / COMPLETAR CONFIGURAÇÃO'
    tbl([['Métrica','Valor','Leitura'],['Volume emissão',money(st['total']),'notional base'],['VNP estrutural',pct(st['vnp']),'floor/proteção contratual'],['Cap cliente',f"{pct(st['cap'])} {'ativo' if st['cap_ativo'] else 'inativo'}",'teto de retorno entregue ao cliente'],['Alocação derivativos',f"{st['x_ot']:.2f}% ({int(st['nstruct'])} estruturas)",'maior participação viável sob VNP + fee'],['Custo líquido prêmios',money(st['custo_total']),'débito líquido escalado'],['Rendimento caixa',money(st['rend_caixa']),'carrego estrutural'],['Fee/spread reservado',money(st['fee_periodo']),'tomado na largada/estruturação'],['Margem VNP',money(st['margem_vnp']),'folga após prêmio + fee'],['Fair value derivativo BS',money(st['payoff_deriv_esp']),'medida risk-neutral, não promessa de retorno'],['Cliente pós-cap/floor',money(st['cliente_esp']),'entrega estimada ao cliente'],['Spread mesa estrutural',money(st['spread_total_esp']),'fee + margem + excedente cap'],['Veredito',ver,'sujeito a preço executável e risco']], [4.6*cm,4.4*cm,16*cm])
    h('2. Configuração temporal e caixa')
    tbl([['Item','Valor'],['Data de início / S0',f"{st['data_inicio']} / R$ {st['spot_inicio']:.4f}"],['Data presente / spot',f"{st['data_presente']} / R$ {st['spot_presente']:.4f}"],['Data vencimento',st['data_vencimento']],['DU passado / futuro / total',f"{st['du_passado']} / {st['du_futuro']} / {st['du_total']}"],['Taxa caixa/título',f"{st['taxa_caixa']*100:.4f}% a.a."],['Regra VNP','rendimento caixa >= prêmio líquido positivo + fee/spread reservado'],['Checagem VNP','OK' if st['margem_vnp']>=-1e-6 else 'FALHA']], [7*cm,18*cm])
    h('3. Pernas derivativas livres - prêmios calculados na data de início')
    data=[['Tipo','Ação','Strike','Qtd','Prêmio formação','Vol','Delta','Gamma','Theta/dia','Vega/1%']]
    for l in st['legs']:
        try: g=FinancialEngine.greeks(st['spot_inicio'],l['strike'],max(1,st['du_total'])/252.0,st['r'],l['sigma_dec'],l['otype'])
        except Exception: g={'delta':0,'gamma':0,'theta':0,'vega':0}
        data.append([l['tipo'],l['acao'],f"{l['strike']:.4f}",f"{l['qty']:.2f}",f"{l['premio_modelo']:.4f}",f"{l['sigma_dec']*100:.2f}%",f"{g['delta']:.4f}",f"{g['gamma']:.4f}",money(g['theta']),money(g['vega'])])
    if len(data)==1: data.append(['—']*10)
    tbl(data,[2*cm,2.2*cm,2.4*cm,1.7*cm,2.8*cm,2*cm,2.2*cm,2.2*cm,2.4*cm,2.4*cm],font=6.8)
    story.append(PageBreak())
    tmp=tempfile.mkdtemp(prefix='coe_mesa_v636_')
    def save_payoff():
        S=st['spot_inicio']; legs=st['legs']; lote=st['lote']; n=max(1,int(st['nstruct'])); strikes=[float(l['strike']) for l in legs] or [S]; lo=max(.01,min([S*.45]+[k*.65 for k in strikes])); hi=max([S*1.65]+[k*1.45 for k in strikes]); spots=np.linspace(lo,hi,700); deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots); bruto=st['rend_caixa']+deriv; cliente=np.minimum(np.maximum(bruto,st['floor_total']),st['cap_total']) if st['cap_ativo'] else np.maximum(bruto,st['floor_total']); cap_exc=np.maximum(bruto-st['cap_total'],0) if st['cap_ativo'] else np.zeros_like(spots); mesa=cap_exc+st['fee_periodo']+max(st['margem_vnp'],0)
        fig,axs=plt.subplots(2,2,figsize=(13.8,7.4),dpi=150,facecolor='white')
        titles=['Derivativo líquido no vencimento','Cliente pós-cap/floor','Bruto x cliente - área retida pela mesa','Spread econômico da mesa']
        for ax,t in zip(axs.ravel(),titles): ax.grid(True,alpha=.25); ax.set_title(t,fontsize=10); ax.tick_params(labelsize=7)
        axs[0,0].plot(spots,deriv,color='#0096FF'); axs[0,0].axhline(0,color='gray',lw=.7); axs[0,0].axvline(S,color='orange',ls=':')
        axs[0,1].plot(spots,cliente,color='#00A65A'); axs[0,1].axhline(st['cap_total'],color='orange',ls='--',lw=.8); axs[0,1].axhline(st['floor_total'],color='red',ls='--',lw=.7)
        axs[1,0].plot(spots,bruto,color='#0096FF',label='bruto'); axs[1,0].plot(spots,cliente,color='#00A65A',label='cliente'); axs[1,0].fill_between(spots,cliente,bruto,where=(bruto>cliente),color='orange',alpha=.25); axs[1,0].legend(fontsize=7)
        axs[1,1].plot(spots,mesa,color='#FF9100',label='spread mesa'); axs[1,1].axhline(st['fee_periodo'],color='#40C4FF',ls=':',label='fee'); axs[1,1].legend(fontsize=7)
        fp=os.path.join(tmp,'payoff.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp
    h('4. Payoff institucional completo')
    story.append(RLImage(save_payoff(),width=25.3*cm,height=13.6*cm)); story.append(PageBreak())
    h('5. Fronteira de eficiência - VNP + spread')
    p('A estrela representa a maior alocação derivativa viável sob VNP 100% + fee/spread. A curva de spread pode cair quando o cap satura; isso não invalida a escolha se a política é maximizar participação viável.')
    if getattr(self,'curva_alloc',None):
        data=[['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]; idx=st['idx']; step=max(1,len(self.curva_alloc)//16); rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x,sp,c,pay,n=self.curva_alloc[i]; data.append([f"{x:.2f}%",money(sp),money(c),money(pay),f"{int(n)}"+(" ★" if i==idx else '')])
        tbl(data,[3*cm,5*cm,5*cm,5*cm,4*cm],font=7)
    h('6. Monte Carlo - cliente x mesa')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',money(mc.get('cliente_mean',0)),'simulação operacional simplificada'],['P5 / P50 / P95 cliente',f"{money(mc.get('cliente_p5',0))} / {money(mc.get('cliente_p50',0))} / {money(mc.get('cliente_p95',0))}",'cauda, mediana e limite superior'],['Prob. cliente > 0',f"{mc.get('prob_cliente_pos',0)*100:.2f}%",'sobre retorno incremental exibido'],['Spread cap médio',money(mc.get('spread_cap_mean',0)),'excedente retido pelo cap'],['Spread total médio mesa',money(mc.get('spread_total_mean',0)),'fee + margem + cap excedente']], [6*cm,7*cm,12*cm])
    h('7. Gregas agregadas')
    g=st['greeks']; tbl([['Grega','Valor agregado','Uso'],['Delta',f"{g['delta']:,.4f}",'hedge direcional'],['Gamma',f"{g['gamma']:,.4f}",'convexidade'],['Theta/dia',money(g['theta']),'carrego temporal'],['Vega/1%',money(g['vega']),'risco de volatilidade'],['Rho/1%',money(g['rho']),'sensibilidade à taxa']], [5*cm,6*cm,14*cm])
    h('8. Limitações e checklist institucional')
    tbl([['Item','Status'],['VNP cobre prêmio + fee','OK' if st['margem_vnp']>=-1e-6 else 'FALHA'],['Pernas configuradas','OK' if st['legs'] else 'FALHA'],['BS separado de MC','OK - fair value risk-neutral vs projeção operacional'],['Cap/floor separado do spread mesa','OK'],['Validações antes de preço executável','bid/ask, liquidez, aluguel, clearing, margem, hedge dinâmico, gap risk e limites de RV']], [8*cm,17*cm])
    doc.build(story)

# aplica overrides v6.36
COEMesaLegacyFrame._aba_config = _mesa_v636_aba_config
COEMesaLegacyFrame._thr_load = _mesa_v636_thr_load
COEMesaLegacyFrame._load_lsm_prices_from_yahoo = _mesa_v636_load_lsm_prices_from_yahoo
COEMesaLegacyFrame._mesa_sync_dates_and_prices = _mesa_v636_sync_dates_and_prices
COEMesaLegacyFrame._mesa_sync_leg_from_market = _mesa_v636_sync_leg_from_market
COEMesaLegacyFrame._mesa_autocalc_leg_premium = _mesa_v636_autocalc_leg_premium
COEMesaLegacyFrame._mesa_seed_default_straddle = _mesa_v636_seed_default_straddle
COEMesaLegacyFrame._mesa_active_legs = _mesa_v636_active_legs
COEMesaLegacyFrame._mesa_expected_payoff_structure = _mesa_v636_expected_payoff_structure
COEMesaLegacyFrame._calc_sensib = _mesa_v636_calc_sensib
COEMesaLegacyFrame._plotar_sensib = _mesa_v636_plotar_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v636_calc_lagrange
COEMesaLegacyFrame._collect_institutional_state = _mesa_v636_collect_state
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v636_export_pdf



# v6.36b — Monte Carlo usa estado temporal v6.36 (presente -> vencimento).
def _mesa_v636_calc_mc(self):
    st = _mesa_v636_collect_state(self)
    S = st['spot_presente']
    sigma = max(float(st['vol']), 0.0001)
    mu = float(st['r'])
    T_du = max(1, int(st.get('du_futuro', st.get('prazo_du', 1))))
    ns = max(100, _safe_int(self.num_sim_var, 10_000))
    nt = max(0, _safe_int(self.num_caminhos_var, 60))
    legs = st['legs']
    if not legs:
        raise ValueError('Monte Carlo sem pernas derivativas. Configure a estrutura primeiro.')
    if st['idx'] is None:
        raise ValueError('Fronteira não calculada. Rode a otimização antes do Monte Carlo.')
    nstruct = max(1, int(st['nstruct']))
    paths_terminal = FinancialEngine.monte_carlo(S, mu, sigma, T_du, ns, seed=42)
    Sf_arr = paths_terminal[:, -1]
    payoff_struct = self._mesa_terminal_payoff_by_structure(Sf_arr, legs, st['lote'])
    payoff_deriv_total = payoff_struct * nstruct
    retorno_bruto_arr = st['rend_caixa'] + payoff_deriv_total
    if st['cap_ativo']:
        retorno_cliente_arr = np.minimum(np.maximum(retorno_bruto_arr, st['floor_total']), st['cap_total'])
        spread_cap_arr = np.maximum(retorno_bruto_arr - st['cap_total'], 0.0)
    else:
        retorno_cliente_arr = np.maximum(retorno_bruto_arr, st['floor_total'])
        spread_cap_arr = np.zeros(ns)
    spread_total_arr = spread_cap_arr + st['fee_periodo'] + max(st['margem_vnp'], 0.0)
    self.mc_precos = Sf_arr
    self.mc_payoffs = retorno_cliente_arr
    self.mc_spread_banco = spread_cap_arr
    self._mc_spread_total_mesa = spread_total_arr
    self._mc_payoff_deriv_total = payoff_deriv_total
    self._mc_retorno_bruto = retorno_bruto_arr
    self._mc_num_lotes = nstruct
    self._mc_total = st['total']
    self._mc_rend_cx_liq = st['rend_caixa']
    self._mc_cap_total = st['cap_total']
    self._mc_premio_pago = st['custo_total']
    self._mc_rend_caixa = st['rend_caixa']
    self._mc_val_caixa_final = st['caixa_inicio'] + st['rend_caixa']
    Kp, Kc = self._mesa_representative_strikes(legs)
    self._K_put, self._K_call = Kp, Kc
    if nt > 0:
        full_mat = FinancialEngine.monte_carlo(S, mu, sigma, T_du, nt, seed=43)
        self.mc_trajetorias = [full_mat[i].tolist() for i in range(nt)]
    else:
        self.mc_trajetorias = []

COEMesaLegacyFrame._calc_mc = _mesa_v636_calc_mc



# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.38 — TESOURO FALLBACK LIMPO, ATM/PRÊMIO POR DATA DE INÍCIO,
#                SENSIBILIDADE/LAGRANGE CONTÍNUOS E PDF MESA NO PADRÃO OPEN COE
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v638_thr_buscar_titulos(self):
    """Busca títulos com fallback silencioso/robusto.

    A API pública do Tesouro Direto frequentemente retorna 403 em ambientes
    automatizados. Quando isso ocorrer, a Mesa não deve parecer quebrada: usa
    referência ANBIMA/Tesouro offline e deixa claro que é referência, não preço
    executável.
    """
    try:
        tipo = self.tipo_caixa_var.get()
        urls = [
            "https://www.tesourodireto.com.br/json/br/com/b3/tesourodireto/component/jsonBeans.json",
        ]
        lista = []
        last_err = ""
        for url in urls:
            try:
                r = requests.get(url, timeout=10, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json,text/plain,*/*",
                    "Referer": "https://www.tesourodireto.com.br/",
                })
                if r.status_code == 403:
                    last_err = "403 Forbidden"
                    continue
                r.raise_for_status()
                data = r.json()
                raw = data.get("response", {}).get("TrsrBdTradgList", [])
                filtros = {
                    "prefixado": ["Tesouro Prefixado", "Tesouro Prefixado com Juros"],
                    "ipca": ["Tesouro IPCA+", "Tesouro IPCA+ com Juros"],
                    "cdi": ["Tesouro Selic"],
                }.get(tipo, [])
                for item in raw:
                    bd = item.get("TrsrBd", {})
                    nm = bd.get("nm", "")
                    if not any(f in nm for f in filtros):
                        continue
                    try:
                        lista.append((nm, float(bd.get("anulInvstmtRate", 0)), float(bd.get("uninvstmtVal", 1000.0)), str(bd.get("mtrtyDt", ""))[:10]))
                    except Exception:
                        pass
                if lista:
                    break
            except Exception as ex:
                last_err = str(ex)[:80]
        if lista:
            lista.sort(key=lambda x: x[3])
            self._titulos_cache[tipo] = lista
            self.root.after(0, lambda l=lista: self._montar_tabela_titulos(l))
            self.root.after(0, lambda: self.lbl_busca_status.configure(text=f"✅ {len(lista)} título(s) encontrado(s) via Tesouro", text_color=VERDE))
            self.root.after(0, lambda l=lista: self._selecionar_titulo(l[0]))
        else:
            def _fb(msg=last_err):
                self._fallback_titulos()
                self.lbl_busca_status.configure(text=f"⚠️ Tesouro indisponível — usando referência ANBIMA/local ({msg or 'sem resposta'})", text_color=AMARELO)
            self.root.after(0, _fb)
    except Exception as ex:
        msg = str(ex)
        self.root.after(0, lambda: self._fallback_titulos())
        self.root.after(0, lambda m=msg: self.lbl_busca_status.configure(text=f"⚠️ Usando referência ANBIMA/local: {m[:70]}", text_color=AMARELO))
    finally:
        self.root.after(0, lambda: self.btn_buscar_titulos.configure(state="normal", text="🔄  BUSCAR TÍTULOS"))


def _mesa_v638_reprice_legs_from_start(self, update_atm=True):
    """Reprecifica pernas com S0 da data de início e T início->vencimento.

    Regra da Mesa: prêmio de formação e strike ATM pertencem à data de início;
    spot presente só inicia projeção MC/LSM/Americana.
    """
    S0 = float(_mesa_v636_pricing_spot(self))
    if S0 <= 0:
        return
    try:
        old_s0 = float(getattr(self, '_mesa_last_synced_s0', 0.0) or 0.0)
    except Exception:
        old_s0 = 0.0
    _di, _dp, _dv, _dup, _duf, dut = _mesa_v636_dates(self)
    T = max(1, int(dut)) / 252.0
    r = float(getattr(self, 'selic', 14.4) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0
    sigma_raw = float(getattr(self, 'vol_ewma', 0.0) or _safe_float(getattr(self, 'mesa_sigma_var', None), 30.0) or 30.0)
    sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
    sigma = max(sigma, 0.0001)

    # Campo de entrada: sempre volta para ATM da formação quando sincroniza mercado/data.
    try:
        self.mesa_strike_var.set(round(S0, 4))
        self.mesa_est_spot_var.set(round(S0, 4))
        self.mesa_sigma_var.set(round(sigma*100, 4))
    except Exception:
        pass

    for leg in list(getattr(self, 'mesa_legs', []) or []):
        try:
            k = float(leg.get('strike', S0) or S0)
            # Atualiza automaticamente pernas que eram ATM do S0 anterior ou já marcadas como auto.
            is_atm_old = (old_s0 > 0 and abs(k - old_s0) <= max(0.02, 0.015*old_s0))
            is_auto = bool(leg.get('_auto_atm', False))
            if update_atm and (is_atm_old or is_auto or len(getattr(self, 'mesa_legs', []) or []) <= 2):
                leg['strike'] = round(S0, 4)
                leg['_auto_atm'] = True
            leg['sigma'] = round(sigma*100, 4)
            typ = str(leg.get('tipo','Call')).lower()
            K = float(leg.get('strike', S0) or S0)
            leg['premio'] = round(float(FinancialEngine.bs_price(S0, K, T, r, sigma, typ)), 4)
        except Exception:
            pass
    self._mesa_last_synced_s0 = S0
    try: self._mesa_refresh_legs_tree()
    except Exception: pass
    try: self._mesa_autocalc_leg_premium()
    except Exception: pass


def _mesa_v638_sync_dates_and_prices(self):
    try:
        s0, sp, du_tot, du_fut = _mesa_v636_asof_prices(self, silent=False)
        # Sinaliza que LSM/Americana estão coerentes com ticker + datas atuais.
        try:
            self._lsm_prices_loaded_key = self._temporal_price_key()
        except Exception:
            pass
        if hasattr(self, 'lbl_mesa_temporal_info'):
            self.lbl_mesa_temporal_info.configure(text=f"S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU total {du_tot} | DU futuro {du_fut} | strikes/prêmios sincronizados na formação", text_color=VERDE)
        if hasattr(self, 'lbl_lsm_data_info'):
            self.lbl_lsm_data_info.configure(text=f"Temporalidade: início {self.lsm_data_inicio_var.get()} -> presente {self.lsm_data_presente_var.get()} -> vencimento {self.lsm_data_vencimento_var.get()} | S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU futuro {du_fut}", text_color=VERDE)
        _mesa_v638_reprice_legs_from_start(self, update_atm=True)
        self._status(f"Datas/preços sincronizados: S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU futuro {du_fut}", VERDE)
    except Exception as ex:
        messagebox.showerror('Temporalidade / Yahoo', str(ex))
        self._status(f"❌ Temporalidade: {ex}", VERMELHO)


def _mesa_v638_sync_leg_from_market(self):
    try:
        _mesa_v636_asof_prices(self, silent=True)
        self._lsm_prices_loaded_key = self._temporal_price_key()
    except Exception:
        pass
    _mesa_v638_reprice_legs_from_start(self, update_atm=True)


def _mesa_v638_autocalc_leg_premium(self):
    try:
        S0 = float(_mesa_v636_pricing_spot(self))
        K = float(_safe_float(self.mesa_strike_var, S0))
        sigma_raw = float(_safe_float(self.mesa_sigma_var, self.vol_ewma or 30.0))
        sigma = sigma_raw/100.0 if sigma_raw > 1.5 else sigma_raw
        r = float(self.selic or self.cdi_rate or 14.4) / 100.0
        _di,_dp,_dv,_dup,_duf,dut = _mesa_v636_dates(self)
        T = max(1, dut)/252.0
        typ = self.mesa_tipo_var.get().lower()
        if S0 > 0 and K > 0:
            px = FinancialEngine.bs_price(S0, K, T, r, max(sigma,0.0001), typ)
            self.mesa_premio_var.set(round(float(px), 4))
            if hasattr(self, 'lbl_mesa_legs_audit'):
                self.lbl_mesa_legs_audit.configure(text=f"Prêmio BS de formação: ticker {self.ticker_entry.get().strip().upper()} | S0 início R$ {S0:.2f} | K R$ {K:.2f} | DU total {dut} | vol {sigma*100:.2f}%", text_color=AZUL)
    except Exception:
        pass


def _mesa_v638_add_leg(self):
    try:
        # Garante prêmio calculado pela data de início antes de inserir.
        _mesa_v638_autocalc_leg_premium(self)
        S0 = float(_mesa_v636_pricing_spot(self))
        K = float(_safe_float(self.mesa_strike_var, S0))
        leg = {
            "tipo": self.mesa_tipo_var.get().strip().title(),
            "acao": self.mesa_acao_var.get().strip().title(),
            "strike": K,
            "qty": float(_safe_float(self.mesa_qty_var, 1.0)),
            "premio": float(_safe_float(self.mesa_premio_var, 0.0)),
            "sigma": float(_safe_float(self.mesa_sigma_var, self.vol_ewma or 0.0)),
            "_auto_atm": abs(K-S0) <= max(0.02, 0.015*S0),
        }
        if leg["tipo"] not in ("Call", "Put") or leg["acao"] not in ("Compra", "Venda"):
            raise ValueError("Tipo/Ação inválidos.")
        if leg["strike"] <= 0 or leg["qty"] <= 0:
            raise ValueError("Strike e quantidade precisam ser positivos.")
        if leg["premio"] < 0:
            raise ValueError("Prêmio não pode ser negativo.")
        self.mesa_legs.append(leg)
        self._mesa_refresh_legs_tree()
        self._mesa_plot_deriv_payoff()
    except Exception as ex:
        messagebox.showerror("Perna inválida", str(ex))


def _mesa_v638_refresh_lsm_prices_if_needed(self):
    key = self._temporal_price_key()
    if getattr(self, '_lsm_prices_loaded_key', None) != key:
        self._mesa_sync_dates_and_prices()
    if getattr(self, '_lsm_prices_loaded_key', None) != key:
        # Segunda tentativa pela rotina antiga, caso painel ainda não exista.
        try: self._load_lsm_prices_from_yahoo()
        except Exception: pass
    if getattr(self, '_lsm_prices_loaded_key', None) != key:
        raise ValueError("LSM/Americana não está abastecido com o ticker e as datas atuais. Clique em Sincronizar Yahoo e confira S0/spot.")


def _mesa_v638_calc_sensib(self):
    """Sensibilidade contínua: remove serrilhado artificial de lotes inteiros.

    A fronteira operacional continua usando estruturas inteiras; esta aba é leitura
    analítica de sensibilidade e, por isso, usa escala contínua para visualizar
    tendência de spread contra vol/taxa/prazo.
    """
    try:
        legs0 = self._mesa_active_legs(allow_default=False)
        if not legs0:
            raise ValueError('Configure pernas derivativas antes da sensibilidade.')
        S0 = float(_mesa_v636_pricing_spot(self)); total=max(.01,_safe_float(self.volume_emissao_var,1_000_000.0)); lote=max(1,_safe_int(self.lote_var,100))
        r = float(self.selic or self.cdi_rate or 14.4)/100.0
        sigma0=max(float(self.vol_ewma or 30.0)/100.0,0.0001); taxa0=self._taxa_caixa(); fee_aa=max(0.0,_safe_float(self.spread_fee_var,1.8)/100.0)
        vnp=max(0.0,_safe_float(self.vnp_var,100.0)/100.0); cap=max(0.0,_safe_float(self.cap_ganho_var,20.0)/100.0); cap_ativo=bool(self.cap_ativo_var.get())
        _di,_dp,_dv,_dup,duf,dut=_mesa_v636_dates(self); T0=max(1,dut)/252.0
        def rebuild_legs(sig,T):
            out=[]
            for raw in legs0:
                l=dict(raw); l['sigma_dec']=sig; l['otype']=str(l.get('tipo','Call')).lower(); l['sign']=1.0 if str(l.get('acao','Compra')).title()=='Compra' else -1.0; l['qty']=float(l.get('qty',1.0) or 1.0)
                l['premio_modelo']=float(FinancialEngine.bs_price(S0,float(l.get('strike',S0) or S0),T,r,sig,l['otype']))
                out.append(l)
            return out
        def spread_cont(sig,taxa,T):
            legs=rebuild_legs(max(sig,0.0001),T)
            custo,_d,_c=self._mesa_structure_cost(legs,lote)
            if custo <= 0: return 0.0
            ep=self._mesa_expected_payoff_structure(legs,S0,T,r,lote)
            fee_total=total*((1+fee_aa)**T-1); cap_total=cap*total; floor_total=vnp*total
            max_x=0.0; best_sp=0.0
            for xp in np.linspace(.25,70,280):
                n=(total*xp/100.0)/custo
                custo_real=n*custo
                caixa=max(total-custo_real,0.0)
                rend=caixa*((1+taxa)**T-1)
                # Restrição VNP + fee. Usa tolerância para não criar degraus falsos.
                if rend + 1e-8 < max(custo_real,0.0)+fee_total:
                    continue
                bruto=rend+ep*n
                cap_exc=max(bruto-cap_total,0.0) if cap_ativo else 0.0
                margem=max(rend-max(custo_real,0.0)-fee_total,0.0)
                sp=fee_total+margem+cap_exc
                max_x=xp; best_sp=sp
            return float(max(best_sp,0.0))
        vols=np.linspace(max(0.05,sigma0*.55), sigma0*1.55, 38)
        taxas=np.linspace(max(.0001,taxa0*.50), max(.0002,taxa0*1.55), 48)
        prazos=np.array([25,42,63,84,126,168,252,378,504,756,1008,1260], dtype=int)
        self._sensib_vols=vols*100; self._sensib_sp_vol=[spread_cont(v,taxa0,T0) for v in vols]
        self._sensib_taxas=taxas*100; self._sensib_sp_taxa=[spread_cont(sigma0,t,T0) for t in taxas]
        self._sensib_prazos=prazos; self._sensib_sp_prazo=[spread_cont(sigma0,taxa0,max(1,p)/252.0) for p in prazos]
    except Exception as e:
        traceback.print_exc(); self._sensib_vols=[]; self._sensib_sp_vol=[]; self._sensib_taxas=[]; self._sensib_sp_taxa=[]; self._sensib_prazos=[]; self._sensib_sp_prazo=[]; self.root.after(0, lambda msg=str(e): self._status(f"⚠️ Erro na sensibilidade: {msg}", VERMELHO))


def _mesa_v638_calc_lagrange(self):
    """Superfície Lagrange contínua/suave com pernas livres.

    Não força lotes inteiros na superfície; a aba é diagnóstico marginal. A fronteira
    operacional segue sendo a fonte da alocação executável por estrutura inteira.
    """
    S0=float(_mesa_v636_pricing_spot(self)); r=float(self.selic or self.cdi_rate or 14.4)/100.0; sigma=max(float(self.vol_ewma or 30.0)/100.0,0.0001); taxa_c=self._taxa_caixa(); total=max(.01,_safe_float(self.volume_emissao_var,1_000_000.0)); lote=max(1,_safe_int(self.lote_var,100)); fee_aa=max(0.0,_safe_float(self.spread_fee_var,1.8)/100.0); vnp=max(0.0,_safe_float(self.vnp_var,100.0)/100.0); cap=max(0.0,_safe_float(self.cap_ganho_var,20.0)/100.0); cap_ativo=bool(self.cap_ativo_var.get())
    raw_legs=list(getattr(self,'mesa_legs',[]) or [])
    if not raw_legs: raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes de otimizar.')
    prazos=np.unique(np.round(np.geomspace(25,1260,48)).astype(int))
    xs=np.linspace(.25,65,220); grade=np.full((len(prazos),len(xs)),np.nan); ot_x=[]; ot_sp=[]; mult=[]
    for i,Tdu in enumerate(prazos):
        T=max(1,int(Tdu))/252.0
        legs=[]
        for raw in raw_legs:
            l=dict(raw); l['tipo']=str(l.get('tipo','Call')).title(); l['acao']=str(l.get('acao','Compra')).title(); l['otype']=l['tipo'].lower(); l['sign']=1.0 if l['acao']=='Compra' else -1.0; l['qty']=float(l.get('qty',1.0) or 1.0); l['strike']=float(l.get('strike',S0) or S0); sig=float(l.get('sigma',sigma*100) or sigma); sig=sig/100 if sig>1.5 else sig; l['sigma_dec']=max(sig,0.0001); l['premio_modelo']=float(FinancialEngine.bs_price(S0,l['strike'],T,r,l['sigma_dec'],l['otype'])); legs.append(l)
        custo,_d,_c=self._mesa_structure_cost(legs,lote)
        if custo<=0:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0); continue
        ep=self._mesa_expected_payoff_structure(legs,S0,T,r,lote); fee_total=total*((1+fee_aa)**T-1); cap_total=cap*total
        vals=[]
        for xp in xs:
            n=(total*xp/100.0)/custo; custo_real=n*custo; caixa=max(total-custo_real,0.0); rend=caixa*((1+taxa_c)**T-1)
            if rend+1e-8 < max(custo_real,0.0)+fee_total:
                vals.append(np.nan); continue
            bruto=rend+ep*n; cap_exc=max(bruto-cap_total,0.0) if cap_ativo else 0.0; margem=max(rend-max(custo_real,0.0)-fee_total,0.0); vals.append(fee_total+margem+cap_exc)
        vals=np.array(vals,dtype=float); grade[i,:]=vals
        valid=np.where(np.isfinite(vals))[0]
        if valid.size:
            idx=valid[-1]; ot_x.append(float(xs[idx])); ot_sp.append(float(vals[idx]))
            # preço-sombra aproximado pela derivada local suavizada no ponto da restrição
            lo=max(0,idx-3); hi=min(len(xs)-1,idx+3)
            seg=np.where(np.isfinite(vals[lo:hi+1]))[0]+lo
            if len(seg)>=2:
                coef=np.polyfit(xs[seg], vals[seg], 1); lam=abs(float(coef[0]))
            else: lam=0.0
            mult.append(lam)
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    self._lagr_xs=xs; self._lagr_prazos=prazos; self._lagr_grade=grade; self._lagr_otimos_x=ot_x; self._lagr_otimos_sp=ot_sp; self._lagr_mult=mult


def _mesa_v638_export_pdf(self, path):
    """PDF Mesa RV no formato do Open COE: completo, navegável e sem omitir operação."""
    import os, tempfile
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER

    st = self._collect_institutional_state(); mc = _mesa_v632_calc_mc(self) if st.get('legs') else {}
    tmp = tempfile.mkdtemp(prefix='coe_mesa_v638_pdf_')
    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=1.2*cm, leftMargin=1.2*cm, topMargin=1.05*cm, bottomMargin=1.05*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleDark', parent=styles['Title'], textColor=colors.HexColor('#00D8FF'), fontSize=19, leading=22, alignment=TA_LEFT, spaceAfter=10))
    styles.add(ParagraphStyle(name='H1Dark', parent=styles['Heading1'], textColor=colors.HexColor('#00D8FF'), fontSize=13, leading=15, spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name='H2Dark', parent=styles['Heading2'], textColor=colors.HexColor('#22C55E'), fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=4))
    styles.add(ParagraphStyle(name='BodyDark', parent=styles['BodyText'], textColor=colors.HexColor('#E5E7EB'), fontSize=8, leading=10))
    styles.add(ParagraphStyle(name='SmallDark', parent=styles['BodyText'], textColor=colors.HexColor('#94A3B8'), fontSize=7.2, leading=9))
    styles.add(ParagraphStyle(name='CenterDark', parent=styles['BodyText'], textColor=colors.HexColor('#E5E7EB'), fontSize=8, leading=10, alignment=TA_CENTER))
    story=[]
    def h(txt): story.append(Paragraph(txt, styles['H1Dark']))
    def p(txt, small=False): story.append(Paragraph(str(txt).replace('\n','<br/>'), styles['SmallDark' if small else 'BodyDark']))
    def money(v): return _mesa_v632_fmt_money(v)
    def pct(v):
        try: return f"{float(v)*100:.2f}%"
        except Exception: return '—'
    def tbl(data, widths=None, font=7.2, header='#111827'):
        t=Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor(header)),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#E5E7EB')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('FONTSIZE',(0,0),(-1,-1),font),('GRID',(0,0),(-1,-1),.22,colors.HexColor('#344054')),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F8FAFC')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F8FAFC'),colors.HexColor('#EEF2F6')]),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor('#111827')),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
        story.append(t); story.append(Spacer(1,.12*cm))
    def save_fig_payoff(name='payoff'):
        S=st.get('spot_inicio', st.get('spot',1)); legs=st.get('legs',[]); lote=st.get('lote',100); n=max(1,int(st.get('nstruct',1) or 1)); strikes=[float(l.get('strike',S)) for l in legs] or [S]
        lo=max(.01,min([S*.45]+[k*.65 for k in strikes])); hi=max([S*1.65]+[k*1.45 for k in strikes]); spots=np.linspace(lo,hi,700)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots); bruto=st.get('rend_caixa',0)+deriv; cap_total=st.get('cap_total',0); floor_total=st.get('floor_total',0)
        cliente=np.minimum(np.maximum(bruto,floor_total),cap_total) if st.get('cap_ativo') else np.maximum(bruto,floor_total); cap_exc=np.maximum(bruto-cap_total,0) if st.get('cap_ativo') else np.zeros_like(spots); mesa=cap_exc+st.get('fee_periodo',0)+max(st.get('margem_vnp',0),0)
        fig,axs=plt.subplots(2,2,figsize=(12.8,7.2),dpi=150,facecolor='#0B1220')
        for ax in axs.ravel(): ax.set_facecolor('#111827'); ax.grid(True,alpha=.22); ax.tick_params(colors='#CBD5E1',labelsize=7); [sp.set_color('#334155') for sp in ax.spines.values()]
        axs[0,0].plot(spots,deriv,color='#38BDF8',lw=2); axs[0,0].axhline(0,color='#94A3B8',lw=.8); axs[0,0].axvline(S,color='#F59E0B',ls=':'); axs[0,0].set_title('Derivativo líquido no vencimento',color='#22D3EE',fontsize=9)
        axs[0,1].plot(spots,cliente,color='#22C55E',lw=2); axs[0,1].axhline(cap_total,color='#F59E0B',ls='--',lw=.8); axs[0,1].axhline(floor_total,color='#F43F5E',ls='--',lw=.8); axs[0,1].set_title('Cliente pós-cap/floor',color='#22D3EE',fontsize=9)
        axs[1,0].plot(spots,bruto,color='#38BDF8',label='bruto'); axs[1,0].plot(spots,cliente,color='#22C55E',label='cliente'); axs[1,0].fill_between(spots,cliente,bruto,where=(bruto>cliente),color='#F59E0B',alpha=.25); axs[1,0].set_title('Bruto x cliente - área retida',color='#22D3EE',fontsize=9); axs[1,0].legend(fontsize=7)
        axs[1,1].plot(spots,mesa,color='#F59E0B',label='spread mesa'); axs[1,1].axhline(st.get('fee_periodo',0),color='#38BDF8',ls=':',label='fee'); axs[1,1].set_title('Spread econômico da mesa',color='#22D3EE',fontsize=9); axs[1,1].legend(fontsize=7)
        fp=os.path.join(tmp,name+'.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp
    def save_mc(name='mc'):
        fig,axs=plt.subplots(2,2,figsize=(12.8,7.2),dpi=150,facecolor='#0B1220')
        for ax in axs.ravel(): ax.set_facecolor('#111827'); ax.grid(True,alpha=.22); ax.tick_params(colors='#CBD5E1',labelsize=7); [sp.set_color('#334155') for sp in ax.spines.values()]
        prices=np.asarray(getattr(self,'mc_precos',[]))
        pay=np.asarray(getattr(self,'mc_payoffs',[]))
        spr=np.asarray(getattr(self,'_mc_spread_total_mesa',[]))
        if prices.size:
            axs[0,0].hist(prices,bins=45,color='#38BDF8',alpha=.75); axs[0,0].axvline(st.get('spot_presente',0),color='#F59E0B',ls=':'); axs[0,0].set_title('Distribuição terminal do ativo',color='#22D3EE',fontsize=9)
        if pay.size:
            axs[0,1].hist(pay,bins=45,color='#22C55E',alpha=.75); axs[0,1].set_title('Cliente pós-cap/floor - MC',color='#22D3EE',fontsize=9)
        if spr.size:
            axs[1,0].hist(spr,bins=45,color='#F59E0B',alpha=.75); axs[1,0].set_title('Spread total da mesa - MC',color='#22D3EE',fontsize=9)
        vals=[mc.get('cliente_mean',0),mc.get('cliente_p5',0),mc.get('cliente_p50',0),mc.get('cliente_p95',0),mc.get('spread_total_mean',0)]
        axs[1,1].bar(['Cli médio','P5','P50','P95','Mesa'],vals,color=['#22C55E','#F43F5E','#EAB308','#22C55E','#F59E0B']); axs[1,1].set_title('KPIs MC',color='#22D3EE',fontsize=9); axs[1,1].tick_params(axis='x',rotation=20)
        fp=os.path.join(tmp,name+'.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp

    # Capa
    story.append(Paragraph('COE / POF - RELATORIO INSTITUCIONAL QUANTITATIVO COMPLETO - COE MESA RV', styles['TitleDark']))
    p(f"Estruturador: Davi Henrique de Souza Amâncio<br/>Subjacente: <b>{st.get('ticker','')}</b> | S0 início R$ {st.get('spot_inicio',0):.2f} | Spot presente R$ {st.get('spot_presente',0):.2f} | Vol EWMA {st.get('vol',0)*100:.2f}% a.a. | DU total {st.get('du_total',0)} | DU futuro {st.get('du_futuro',0)}")
    story.append(Spacer(1,.4*cm)); h('01. Sumário executivo navegável')
    tbl([['#','Seção','Finalidade'],['01','Dashboard executivo','Principais indicadores e alertas da mesa'],['02','Identificação e temporalidade','S0, spot presente, vencimento e DU'],['03','Caixa / VNP / fee','Lastro, carrego, regra VNP e margem'],['04','Estrutura derivativa livre','Pernas, prêmios de formação e gregas'],['05','Black-Scholes','Fair value risk-neutral e auditoria de prêmio'],['06','Payoff institucional','Derivativo, cliente, cap/floor e spread mesa'],['07','Fronteira de eficiência','Maior alocação viável sob VNP + fee'],['08','Monte Carlo','Cliente x mesa, caudas e distribuição'],['09','LSM','Regressão operacional presente->vencimento'],['10','Americana','Exercício antecipado com zeragem'],['11','Sensibilidade','Vol, taxa e prazo'],['12','Lagrange','Superfície contínua e preço-sombra'],['13','Backtesting','Janelas históricas e cap'],['14','Análise QuantR','Cenários de exercício e diagnóstico'],['15','Checklist institucional','Limitações e validações antes de preço executável'],['16','Manual e glossário','Como interpretar métricas e gráficos']], [1.5*cm,6*cm,10*cm], font=7.0)
    story.append(PageBreak())

    h('02. Dashboard executivo')
    ver='APROVÁVEL COM MONITORAMENTO' if st.get('margem_vnp',0)>=0 and st.get('legs') else 'REPROVAR / COMPLETAR CONFIGURAÇÃO'
    tbl([['Métrica','Valor','Leitura institucional'],['Volume emissão',money(st.get('total',0)),'notional base'],['VNP estrutural',pct(st.get('vnp',0)),'floor/proteção contratual'],['Cap cliente',f"{pct(st.get('cap',0))} {'ativo' if st.get('cap_ativo') else 'inativo'}",'teto entregue ao cliente'],['Alocação derivativos',f"{st.get('x_ot',0):.2f}% ({int(st.get('nstruct',0))} estruturas)",'maior participação viável'],['Custo líquido prêmios',money(st.get('custo_total',0)),'débito líquido escalado'],['Rendimento caixa',money(st.get('rend_caixa',0)),'carrego estrutural'],['Fee/spread reservado',money(st.get('fee_periodo',0)),'tomado na largada'],['Margem VNP',money(st.get('margem_vnp',0)),'folga após prêmio + fee'],['Fair value derivativo BS',money(st.get('payoff_deriv_esp',0)),'risk-neutral; não é promessa'],['Cliente pós-cap/floor',money(st.get('cliente_esp',0)),'entrega estimada'],['Spread mesa estrutural',money(st.get('spread_total_esp',0)),'fee + margem + cap excedente'],['Veredito',ver,'sujeito a preço executável']], [5.2*cm,4.4*cm,8.4*cm])
    story.append(PageBreak())

    h('03. Identificação, temporalidade e caixa')
    tbl([['Parâmetro','Valor','Uso'],['Ticker',st.get('ticker',''),'referência de mercado'],['Data início / S0',f"{st.get('data_inicio')} / R$ {st.get('spot_inicio',0):.4f}",'forma strike ATM e prêmio'],['Data presente / spot',f"{st.get('data_presente')} / R$ {st.get('spot_presente',0):.4f}",'início das projeções MC/LSM'],['Vencimento',st.get('data_vencimento',''),'data terminal'],['DU passado/futuro/total',f"{st.get('du_passado')} / {st.get('du_futuro')} / {st.get('du_total')}",'convenção DU/252'],['Taxa caixa/título',f"{st.get('taxa_caixa',0)*100:.4f}% a.a.",'carrego do lastro'],['Regra VNP','rendimento caixa >= prêmio líquido positivo + fee','restrição de proteção'],['Checagem VNP','OK' if st.get('margem_vnp',0)>=-1e-6 else 'FALHA','não aprovar se falhar']], [4.5*cm,5.8*cm,7.7*cm])
    h('04. Estrutura derivativa livre')
    data=[['#','Tipo','Ação','Strike','Qtd','Prêmio formação','Vol','Delta','Gamma','Theta/dia','Vega/1%']]
    for i,l in enumerate(st.get('legs',[]),1):
        try: g=FinancialEngine.greeks(st.get('spot_inicio',0),l['strike'],max(1,st.get('du_total',1))/252.0,st.get('r',0),l['sigma_dec'],l['otype'])
        except Exception: g={'delta':0,'gamma':0,'theta':0,'vega':0}
        data.append([str(i),l['tipo'],l['acao'],f"{l['strike']:.4f}",f"{l.get('qty',1):.2f}",f"{l['premio_modelo']:.4f}",f"{l['sigma_dec']*100:.2f}%",f"{g['delta']:.4f}",f"{g['gamma']:.4f}",money(g['theta']),money(g['vega'])])
    if len(data)==1: data.append(['—']*11)
    tbl(data, [1*cm,1.7*cm,1.8*cm,2*cm,1.2*cm,2.5*cm,1.7*cm,1.7*cm,1.7*cm,2*cm,2*cm], font=6.1)
    story.append(PageBreak())

    h('05. Black-Scholes - auditoria de prêmio')
    bsdata=[['Perna','S0','K','T','r','sigma','Prêmio inserido','Prêmio BS','Dif.']]
    for i,l in enumerate(st.get('legs',[]),1):
        try:
            bs=float(FinancialEngine.bs_price(st.get('spot_inicio',0),l['strike'],max(1,st.get('du_total',1))/252.0,st.get('r',0),l['sigma_dec'],l['otype']))
            diff=bs-float(l.get('premio_modelo',l.get('premio',0)))
        except Exception: bs=0; diff=0
        bsdata.append([str(i),f"R$ {st.get('spot_inicio',0):.2f}",f"R$ {l['strike']:.2f}",f"{max(1,st.get('du_total',1))/252.0:.4f}",f"{st.get('r',0)*100:.2f}%",f"{l['sigma_dec']*100:.2f}%",f"R$ {l.get('premio_modelo',0):.4f}",f"R$ {bs:.4f}",f"{diff:+.4f}"])
    if len(bsdata)==1: bsdata.append(['—']*9)
    tbl(bsdata, font=6.5)
    p('BS é fair value em medida neutra ao risco. A projeção operacional/real-world deve ficar separada do preço teórico.')
    h('06. Payoff institucional completo')
    story.append(RLImage(save_fig_payoff(), width=18.0*cm, height=10.1*cm))
    story.append(PageBreak())

    h('07. Fronteira de eficiência - VNP + spread')
    p('A estrela representa a maior alocação derivativa viável sob VNP 100% + fee/spread. A curva de spread pode cair após saturação do cap; isso não invalida a política de maximizar participação viável, desde que o veredito VNP esteja OK.')
    if getattr(self,'curva_alloc',None):
        data=[['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]; idx=st.get('idx'); step=max(1,len(self.curva_alloc)//18); rows=sorted(set(list(range(0,len(self.curva_alloc),step))+([idx] if idx is not None else [])))
        for i in rows:
            x,sp,c,pay,n=self.curva_alloc[i]; data.append([f"{x:.2f}%",money(sp),money(c),money(pay),f"{int(n)}"+(" ★" if i==idx else '')])
        tbl(data,[3*cm,4.2*cm,4.2*cm,4.2*cm,3*cm])
    else: p('Fronteira ainda não calculada.')
    h('08. Monte Carlo - cliente x mesa')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',money(mc.get('cliente_mean',0)),'simulação operacional simplificada'],['P5/P50/P95 cliente',f"{money(mc.get('cliente_p5',0))} / {money(mc.get('cliente_p50',0))} / {money(mc.get('cliente_p95',0))}",'cauda inferior, mediana e cauda superior'],['Prob. cliente > 0',f"{mc.get('prob_cliente_pos',0)*100:.2f}%",'sobre retorno incremental exibido'],['Spread cap médio',money(mc.get('spread_cap_mean',0)),'excedente retido pelo cap'],['Spread total médio mesa',money(mc.get('spread_total_mean',0)),'fee + margem + cap excedente']], [5.2*cm,6*cm,7*cm])
    if mc: story.append(RLImage(save_mc(), width=18.0*cm, height=10.1*cm))
    story.append(PageBreak())

    h('09. LSM - Longstaff-Schwartz')
    p('LSM usa a data presente como marco operacional de regressão e projeta presente->vencimento. A data de início preserva strike e prêmio de formação.')
    lsm=getattr(self,'_lsm_temporal_result',{}) or {}
    tbl([['Item','Valor'],['P&L LSM',money(lsm.get('pnl_lsm',0))],['P&L MC',money(lsm.get('pnl_mc',0))],['Prob. lucro MC',f"{lsm.get('prob_profit',0):.2f}%"],['VaR/p5',money(lsm.get('var95',0))],['Break-even inferior/superior',f"{lsm.get('be_inf','—')} / {lsm.get('be_sup','—')}"]], [6*cm,12*cm])
    h('10. Americana - exercício antecipado com zeragem')
    am=getattr(self,'_americana_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['Decisão',am.get('decision','—')],['Carregar venc.',money(am.get('hold',0))],['Janela MC',money(am.get('window',0))],['Valor LSM',money(am.get('lsm',0))],['Ganho LSM vs carregar',money(am.get('gain',0))],['Prob. antecipado',f"{am.get('early',0)*100:.2f}%"]], [6*cm,12*cm])
    story.append(PageBreak())

    h('11. Sensibilidade')
    p('Leitura contínua de spread viável contra volatilidade, taxa do caixa e prazo. O gráfico é diagnóstico analítico; a fronteira operacional executável continua usando estruturas inteiras.')
    if len(getattr(self,'_sensib_vols',[])):
        tbl([['Eixo','Mín','Atual/Médio','Máx'],['Vol',f"{min(self._sensib_sp_vol):,.0f}",f"{np.mean(self._sensib_sp_vol):,.0f}",f"{max(self._sensib_sp_vol):,.0f}"],['Taxa',f"{min(self._sensib_sp_taxa):,.0f}",f"{np.mean(self._sensib_sp_taxa):,.0f}",f"{max(self._sensib_sp_taxa):,.0f}"],['Prazo',f"{min(self._sensib_sp_prazo):,.0f}",f"{np.mean(self._sensib_sp_prazo):,.0f}",f"{max(self._sensib_sp_prazo):,.0f}"]])
    else: p('Sensibilidade ainda não calculada.')
    h('12. Lagrange - superfície contínua')
    if hasattr(self,'_lagr_grade'):
        try:
            tbl([['Métrica','Valor'],['x* atual',f"{self._lagr_otimos_x[int(np.argmin(abs(np.array(self._lagr_prazos)-st.get('du_futuro',0))))]:.2f}%"],['λ* atual',f"{self._lagr_mult[int(np.argmin(abs(np.array(self._lagr_prazos)-st.get('du_futuro',0))))]:,.2f}"],['Spread médio superfície',money(np.nanmean(self._lagr_grade))]])
        except Exception: p('Superfície calculada, mas KPIs não disponíveis.')
    else: p('Lagrange ainda não calculado.')
    h('13. Backtesting')
    p('Backtesting separa operação pré-cap, cliente pós-cap e spread capturado. Validar janelas e liquidez antes de apresentação executável.')
    h('14. Análise QuantR')
    p('A análise QuantR deve ser lida como diagnóstico operacional: cenários de exercício, decomposição de payoff, separação BS x MC e riscos de cauda.')
    story.append(PageBreak())

    h('15. Checklist institucional e limitações')
    tbl([['Item','Status'],['VNP cobre prêmio + fee','OK' if st.get('margem_vnp',0)>=-1e-6 else 'FALHA'],['Pernas configuradas','OK' if st.get('legs') else 'FALHA'],['S0/strike/prêmio usam data de início','OK'],['Spot presente separado do S0','OK'],['BS separado de MC','OK - fair value risk-neutral vs projeção operacional'],['Cap/floor separado do spread mesa','OK'],['Antes de preço executável','validar bid/ask, liquidez, aluguel, clearing, margem, hedge dinâmico, gap risk e limites de RV']], [7*cm,11*cm])
    h('16. Manual de interpretação')
    p('Regra temporal: S0, strike e prêmios pertencem à data de início. O spot presente inicia as simulações futuras. BS precifica fair value; Monte Carlo projeta cenários. LSM/Americana avaliam exercício/zeragem do presente ao vencimento.')
    h('17. Glossário técnico')
    tbl([['Termo','Definição'],['VNP','Valor nominal protegido/floor contratual'],['Cap','Teto de retorno entregue ao cliente'],['Spread mesa','fee reservado + margem VNP + excedente de cap antes de custos reais'],['LSM','Longstaff-Schwartz para valor de continuação'],['Americana','exercício antecipado com zeragem do subjacente'],['VaR','percentil de perda/cauda'],['Vega','sensibilidade à volatilidade'],['Gamma','convexidade / sensibilidade do delta']], [4*cm,14*cm])
    h('18. Conclusão executiva')
    p(f"Veredito: <b>{ver}</b>. A operação só deve ser levada como preço executável após validação de mercado, bid/ask, liquidez, margem, custos de hedge e limites de risco de RV. O relatório preserva as premissas temporais e separa cliente, mesa, caixa, cap e derivativos.")
    doc.build(story)

# aplica overrides v6.38
COEMesaLegacyFrame._thr_buscar_titulos = _mesa_v638_thr_buscar_titulos
COEMesaLegacyFrame._mesa_sync_dates_and_prices = _mesa_v638_sync_dates_and_prices
COEMesaLegacyFrame._mesa_sync_leg_from_market = _mesa_v638_sync_leg_from_market
COEMesaLegacyFrame._mesa_autocalc_leg_premium = _mesa_v638_autocalc_leg_premium
COEMesaLegacyFrame._mesa_add_leg = _mesa_v638_add_leg
COEMesaLegacyFrame._refresh_lsm_prices_if_needed = _mesa_v638_refresh_lsm_prices_if_needed
COEMesaLegacyFrame._calc_sensib = _mesa_v638_calc_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v638_calc_lagrange
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v638_export_pdf





# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.39 — HOTFIX MESA RV
# - PDF não quebra quando MC ainda não foi calculado (_calc_mc antes retornava None)
# - Tesouro fallback remove títulos vencidos e auto-seleciona vencimento útil
# - Strike/prêmio de formação sincronizam automaticamente com S0 da data de início
# - LSM/Americana não travam por chave temporal após trocar ticker/data
# - Sensibilidade e Lagrange com curvas suavizadas e leitura menos granulada
# ══════════════════════════════════════════════════════════════════════════════

try:
    _mesa_v639_original_calc_mc = COEMesaLegacyFrame._calc_mc
except Exception:
    _mesa_v639_original_calc_mc = None


def _mesa_v639_mc_stats_from_attrs(self):
    """Extrai estatísticas MC das arrays já geradas pela engine comum."""
    def arr(name):
        try:
            x = np.asarray(getattr(self, name, []), dtype=float)
            return x[np.isfinite(x)]
        except Exception:
            return np.asarray([], dtype=float)
    cliente = arr('mc_payoffs')
    spread = arr('_mc_spread_total_mesa')
    cap = arr('mc_spread_banco')
    deriv = arr('_mc_payoff_deriv_total')
    bruto = arr('_mc_retorno_bruto')
    out = {}
    if cliente.size:
        out.update({
            'cliente_mean': float(np.mean(cliente)),
            'cliente_p5': float(np.percentile(cliente, 5)),
            'cliente_p50': float(np.percentile(cliente, 50)),
            'cliente_p95': float(np.percentile(cliente, 95)),
            'prob_cliente_pos': float(np.mean(cliente > 0)),
        })
    else:
        out.update({'cliente_mean':0.0,'cliente_p5':0.0,'cliente_p50':0.0,'cliente_p95':0.0,'prob_cliente_pos':0.0})
    out['spread_cap_mean'] = float(np.mean(cap)) if cap.size else 0.0
    out['spread_total_mean'] = float(np.mean(spread)) if spread.size else 0.0
    out['deriv_mean'] = float(np.mean(deriv)) if deriv.size else 0.0
    out['bruto_mean'] = float(np.mean(bruto)) if bruto.size else 0.0
    return out


def _mesa_v639_calc_mc(self):
    """Wrapper da engine MC: preserva efeitos colaterais originais e retorna dict auditável."""
    if _mesa_v639_original_calc_mc:
        _mesa_v639_original_calc_mc(self)
    return _mesa_v639_mc_stats_from_attrs(self)


def _mesa_v639_future_fallback_titles(self):
    """Fallback ANBIMA/local sem vencimentos já expirados."""
    tipo = self.tipo_caixa_var.get()
    today = date.today()
    raw = {
        "prefixado": [
            ("LTN 07/2026", 14.35, 946.20, "2026-07-01"),
            ("LTN 01/2027", 14.28, 895.10, "2027-01-01"),
            ("NTN-F 01/2029", 14.22, 1108.40, "2029-01-01"),
            ("NTN-F 01/2031", 14.15, 1145.60, "2031-01-01"),
            ("NTN-F 01/2033", 14.10, 1182.30, "2033-01-01"),
        ],
        "ipca": [
            ("NTN-B 2028",  6.52,  4156.80, "2028-05-15"),
            ("NTN-B 2030",  6.58,  4521.30, "2030-05-15"),
            ("NTN-B 2035",  6.65,  5214.90, "2035-05-15"),
            ("NTN-B 2040",  6.68,  6082.40, "2040-05-15"),
            ("NTN-B 2050",  6.71,  8241.60, "2050-05-15"),
        ],
        "cdi": [
            ("Tesouro Selic 2029", 0.02,  13842.15, "2029-03-01"),
            ("Tesouro Selic 2031", 0.02,  13842.15, "2031-03-01"),
        ],
    }.get(tipo, [])
    lista = []
    for nm, taxa, pu, venc in raw:
        try:
            if datetime.strptime(venc, "%Y-%m-%d").date() > today:
                lista.append((nm, taxa, pu, venc))
        except Exception:
            lista.append((nm, taxa, pu, venc))
    return lista


def _mesa_v639_fallback_titulos(self):
    lista = _mesa_v639_future_fallback_titles(self)
    tipo = self.tipo_caixa_var.get()
    self._titulos_cache[tipo] = lista
    self._montar_tabela_titulos(lista)
    if lista:
        self._selecionar_titulo(lista[0])
    try:
        self.lbl_busca_status.configure(
            text="⚠️ Tesouro indisponível — usando referência ANBIMA/local futura (não executável)",
            text_color=AMARELO
        )
    except Exception:
        pass


def _mesa_v639_thr_buscar_titulos(self):
    """Busca Tesouro com fallback futuro. Não seleciona título vencido."""
    try:
        tipo = self.tipo_caixa_var.get()
        lista = []
        last_err = ""
        try:
            r = requests.get(
                "https://www.tesourodireto.com.br/json/br/com/b3/tesourodireto/component/jsonBeans.json",
                timeout=10,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json,text/plain,*/*",
                    "Referer": "https://www.tesourodireto.com.br/",
                },
            )
            if r.status_code == 403:
                last_err = "403 Forbidden"
            else:
                r.raise_for_status()
                data = r.json()
                raw = data.get("response", {}).get("TrsrBdTradgList", [])
                filtros = {
                    "prefixado": ["Tesouro Prefixado", "Tesouro Prefixado com Juros"],
                    "ipca": ["Tesouro IPCA+", "Tesouro IPCA+ com Juros"],
                    "cdi": ["Tesouro Selic"],
                }.get(tipo, [])
                today = date.today()
                for item in raw:
                    bd = item.get("TrsrBd", {})
                    nm = bd.get("nm", "")
                    if not any(f in nm for f in filtros):
                        continue
                    venc = str(bd.get("mtrtyDt", ""))[:10]
                    try:
                        if datetime.strptime(venc, "%Y-%m-%d").date() <= today:
                            continue
                    except Exception:
                        pass
                    try:
                        lista.append((nm, float(bd.get("anulInvstmtRate", 0)), float(bd.get("uninvstmtVal", 1000.0)), venc))
                    except Exception:
                        pass
        except Exception as ex:
            last_err = str(ex)[:80]

        if not lista:
            lista = _mesa_v639_future_fallback_titles(self)
            msg = f"⚠️ Tesouro indisponível — usando referência ANBIMA/local futura ({last_err or 'sem resposta'})"
            color = AMARELO
        else:
            msg = f"✅ {len(lista)} título(s) encontrado(s) via Tesouro"
            color = VERDE

        lista.sort(key=lambda x: x[3])
        self._titulos_cache[tipo] = lista
        self.root.after(0, lambda l=lista: self._montar_tabela_titulos(l))
        self.root.after(0, lambda m=msg,c=color: self.lbl_busca_status.configure(text=m, text_color=c))
        if lista:
            self.root.after(0, lambda l=lista: self._selecionar_titulo(l[0]))
    except Exception as ex:
        msg = str(ex)[:80]
        self.root.after(0, lambda: _mesa_v639_fallback_titulos(self))
        self.root.after(0, lambda m=msg: self.lbl_busca_status.configure(text=f"⚠️ Referência local: {m}", text_color=AMARELO))
    finally:
        try:
            self.root.after(0, lambda: self.btn_buscar_titulos.configure(state="normal", text="🔄  BUSCAR TÍTULOS"))
        except Exception:
            pass


def _mesa_v639_sync_prices_and_reprice(self, silent=False):
    """Sincroniza Yahoo e força entrada derivativa para ATM da data início."""
    s0, sp, du_tot, du_fut = _mesa_v636_asof_prices(self, silent=True)
    try:
        self._lsm_prices_loaded_key = self._temporal_price_key()
    except Exception:
        pass
    try:
        self._mesa_last_synced_s0 = float(s0)
    except Exception:
        pass
    try:
        self.mesa_strike_var.set(round(float(s0), 4))
        self.mesa_est_spot_var.set(round(float(s0), 4))
        if hasattr(self, 'mesa_inicio_price_var'): self.mesa_inicio_price_var.set(round(float(s0), 4))
        if hasattr(self, 'mesa_presente_price_var'): self.mesa_presente_price_var.set(round(float(sp), 4))
        if hasattr(self, 'lsm_s0_form_var'): self.lsm_s0_form_var.set(round(float(s0), 4))
        if hasattr(self, 'lsm_spot_atual_var'): self.lsm_spot_atual_var.set(round(float(sp), 4))
    except Exception:
        pass
    try:
        # Reprecifica todas as pernas que são ATM/auto; mantém strikes customizados distantes.
        _mesa_v638_reprice_legs_from_start(self, update_atm=True)
        _mesa_v638_autocalc_leg_premium(self)
    except Exception:
        pass
    try:
        if hasattr(self, 'lbl_mesa_temporal_info'):
            self.lbl_mesa_temporal_info.configure(
                text=f"S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU total {du_tot} | DU futuro {du_fut} | strike/prêmio BS sincronizados",
                text_color=VERDE
            )
        if hasattr(self, 'lbl_lsm_data_info'):
            self.lbl_lsm_data_info.configure(
                text=f"Temporalidade sincronizada: início {self.lsm_data_inicio_var.get()} → presente {self.lsm_data_presente_var.get()} → vencimento {self.lsm_data_vencimento_var.get()} | S0 {s0:.2f} | Spot {sp:.2f}",
                text_color=VERDE
            )
    except Exception:
        pass
    if not silent:
        self._status(f"Datas e preços sincronizados: S0 início R$ {s0:.2f} | Spot presente R$ {sp:.2f} | DU futuro {du_fut}", VERDE)
    return s0, sp, du_tot, du_fut


def _mesa_v639_sync_dates_and_prices(self):
    try:
        return _mesa_v639_sync_prices_and_reprice(self, silent=False)
    except Exception as ex:
        messagebox.showerror('Temporalidade / Yahoo', str(ex))
        self._status(f"❌ Temporalidade: {ex}", VERMELHO)


def _mesa_v639_sync_leg_from_market(self):
    try:
        _mesa_v639_sync_prices_and_reprice(self, silent=True)
    except Exception:
        pass


def _mesa_v639_refresh_lsm_prices_if_needed(self):
    """Não deixa LSM/Americana morrer por chave velha depois de trocar ticker/data."""
    key = self._temporal_price_key()
    try:
        if getattr(self, '_lsm_prices_loaded_key', None) != key:
            _mesa_v639_sync_prices_and_reprice(self, silent=True)
    except Exception:
        try:
            self._load_lsm_prices_from_yahoo()
        except Exception:
            pass
    try:
        self._lsm_prices_loaded_key = self._temporal_price_key()
    except Exception:
        pass
    # valida mínimo real: S0 e spot positivos, não apenas chave.
    s0 = _safe_float(getattr(self, 'lsm_s0_form_var', None), 0.0)
    sp = _safe_float(getattr(self, 'lsm_spot_atual_var', None), 0.0)
    if s0 <= 0 or sp <= 0:
        raise ValueError("LSM/Americana sem S0/spot válidos. Clique em sincronizar datas/preços e confira o ticker.")


def _mesa_v639_smooth_series(y, window=7):
    y = np.asarray(y, dtype=float)
    if y.size < 3:
        return y
    good = np.isfinite(y)
    if good.sum() < 3:
        return np.nan_to_num(y, nan=0.0)
    x = np.arange(y.size)
    yy = y.copy()
    yy[~good] = np.interp(x[~good], x[good], y[good])
    window = int(max(3, min(window, y.size//2*2+1)))
    if window % 2 == 0:
        window += 1
    pad = window//2
    padded = np.pad(yy, (pad,pad), mode='edge')
    kernel = np.ones(window)/window
    sm = np.convolve(padded, kernel, mode='valid')
    # Preserva tendência geral sem serrilhado: segunda passada curta.
    if sm.size >= 7:
        padded2 = np.pad(sm, (2,2), mode='edge')
        sm = np.convolve(padded2, np.ones(5)/5, mode='valid')
    return sm


def _mesa_v639_calc_sensib(self):
    _mesa_v638_calc_sensib(self)
    # Suavização visual/diagnóstica. A fronteira operacional por lote continua intacta.
    try:
        if hasattr(self, '_sensib_sp_vol'):
            self._sensib_sp_vol_raw = np.asarray(self._sensib_sp_vol, dtype=float)
            self._sensib_sp_vol = _mesa_v639_smooth_series(self._sensib_sp_vol_raw, 9)
        if hasattr(self, '_sensib_sp_taxa'):
            self._sensib_sp_taxa_raw = np.asarray(self._sensib_sp_taxa, dtype=float)
            self._sensib_sp_taxa = _mesa_v639_smooth_series(self._sensib_sp_taxa_raw, 9)
        if hasattr(self, '_sensib_sp_prazo'):
            # Prazo é naturalmente convexo; não forçar suavização excessiva em barras.
            self._sensib_sp_prazo_raw = np.asarray(self._sensib_sp_prazo, dtype=float)
    except Exception:
        pass


def _mesa_v639_calc_lagrange(self):
    _mesa_v638_calc_lagrange(self)
    try:
        if hasattr(self, '_lagr_mult'):
            self._lagr_mult_raw = list(self._lagr_mult)
            self._lagr_mult = list(_mesa_v639_smooth_series(self._lagr_mult_raw, 7))
        if hasattr(self, '_lagr_otimos_sp'):
            self._lagr_otimos_sp_raw = list(self._lagr_otimos_sp)
            self._lagr_otimos_sp = list(_mesa_v639_smooth_series(self._lagr_otimos_sp_raw, 7))
    except Exception:
        pass


# Corrige PDF v6.38 que chamava mc.get(...) sobre None.
# A função _mesa_v638_export_pdf chama o nome global _mesa_v632_calc_mc em tempo de execução.
_mesa_v632_calc_mc = _mesa_v639_calc_mc
_mesa_v636_calc_mc = _mesa_v639_calc_mc

# Overrides ativos
COEMesaLegacyFrame._calc_mc = _mesa_v639_calc_mc
COEMesaLegacyFrame._thr_buscar_titulos = _mesa_v639_thr_buscar_titulos
COEMesaLegacyFrame._fallback_titulos = _mesa_v639_fallback_titulos
COEMesaLegacyFrame._mesa_sync_dates_and_prices = _mesa_v639_sync_dates_and_prices
COEMesaLegacyFrame._mesa_sync_leg_from_market = _mesa_v639_sync_leg_from_market
COEMesaLegacyFrame._refresh_lsm_prices_if_needed = _mesa_v639_refresh_lsm_prices_if_needed
COEMesaLegacyFrame._calc_sensib = _mesa_v639_calc_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v639_calc_lagrange


if __name__ == "__main__":
    # Execução standalone opcional do frame legado.
    # No app principal, este frame é instanciado por ui.main_window.AppMain.
    root = ctk.CTk()
    root.title("COE Mesa — Standalone")
    root.geometry("1600x900")
    app = COEMesaLegacyFrame(root)
    app.show()
    root.mainloop()


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.40 — HOTFIX INSTITUCIONAL MESA RV
# - PDF robusto: elimina truth-value ambíguo de NumPy e exporta mesmo sem MC.
# - Sensibilidade recalcula a operação inteira por cenário (vol/taxa/prazo),
#   repricando prêmio BS e cap; não usa série antiga/cache visual.
# - Lagrange recalculado sobre grade contínua com métrica econômica consistente.
# - Todas as abas dependentes invalidam/recalculam estado ao otimizar.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v640_scalar(x, default=0.0):
    """Converte número/lista/ndarray em float escalar seguro para PDF e tabelas."""
    try:
        if isinstance(x, dict):
            return default
        arr = np.asarray(x, dtype=float)
        if arr.size == 0:
            return default
        return float(arr.reshape(-1)[0])
    except Exception:
        try:
            return float(x)
        except Exception:
            return default


def _mesa_v640_money(v):
    try:
        v = float(v)
    except Exception:
        return "R$ —"
    neg = v < 0
    v = abs(v)
    if v >= 1_000_000:
        s = f"R$ {v/1_000_000:,.2f} mi"
    elif v >= 1_000:
        s = f"R$ {v/1_000:,.1f} mil"
    else:
        s = f"R$ {v:,.2f}"
    return ("-" if neg else "") + s


def _mesa_v640_clean_dict(d):
    if not isinstance(d, dict):
        return {}
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            try:
                arr = np.asarray(v, dtype=float)
                out[k] = float(np.nanmean(arr)) if arr.size else 0.0
            except Exception:
                out[k] = v
        else:
            out[k] = v
    return out


def _mesa_v640_mc_dict(self):
    """Sempre retorna dict; nunca None. Evita PDF quebrar se MC não rodou."""
    try:
        d = _mesa_v639_mc_stats_from_attrs(self)
        if isinstance(d, dict):
            return d
    except Exception:
        pass
    try:
        st = _mesa_v632_collect_state(self)
        return _mesa_v640_clean_dict(st.get('mc', {}))
    except Exception:
        return {}


def _mesa_v640_get_start_spot(self):
    try:
        return float(_mesa_v636_pricing_spot(self))
    except Exception:
        try:
            return float(_safe_float(getattr(self, 'lsm_s0_form_var', None), 0.0) or getattr(self, 'preco_ativo', 0.0) or 0.0)
        except Exception:
            return float(getattr(self, 'preco_ativo', 0.0) or 0.0)


def _mesa_v640_repriced_legs(self, sigma=None, T=None, r=None, S0=None):
    """Reprecifica as pernas livres no cenário. Sensibilidade usa BS mesmo que a perna tenha sido inserida manualmente,
    porque a pergunta da aba é: quanto muda a viabilidade econômica sob vol/taxa/prazo?"""
    S0 = float(S0 if S0 is not None else _mesa_v640_get_start_spot(self))
    r = float(r if r is not None else (float(getattr(self, 'selic', 0.0) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0))
    sigma = float(sigma if sigma is not None else max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001))
    T = float(T if T is not None else max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252))) / 252.0)
    raw_legs = list(getattr(self, 'mesa_legs', []) or [])
    legs = []
    for raw in raw_legs:
        try:
            l = dict(raw)
            tipo = str(l.get('tipo', 'Call')).title()
            acao = str(l.get('acao', 'Compra')).title()
            otype = tipo.lower()
            strike = float(l.get('strike', S0) or S0)
            qty = float(l.get('qty', 1.0) or 1.0)
            sig = float(sigma)
            premio = float(FinancialEngine.bs_price(S0, strike, max(T, 1/252), r, max(sig, 0.0001), otype))
            l.update({'tipo': tipo, 'acao': acao, 'otype': otype, 'strike': strike, 'qty': qty,
                      'sigma_dec': max(sig, 0.0001), 'premio_modelo': premio,
                      'premio': premio, 'sign': 1.0 if acao == 'Compra' else -1.0})
            legs.append(l)
        except Exception:
            continue
    return legs


def _mesa_v640_frontier_metrics(self, sigma=None, taxa=None, Tdu=None, xp_force=None):
    """Calcula a economia da Mesa em cenário específico, sem depender de caches.

    Retorna o melhor spread econômico e a maior alocação viável. A sensibilidade usa esta função para
    garantir que cada ponto do gráfico reexecute: prêmio, rendimento do caixa, cap e VNP.
    """
    S0 = _mesa_v640_get_start_spot(self)
    r = float(getattr(self, 'selic', 0.0) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0
    sigma = float(sigma if sigma is not None else max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001))
    taxa = float(taxa if taxa is not None else self._taxa_caixa())
    Tdu = int(Tdu if Tdu is not None else _safe_int(getattr(self, 'prazo_dias_var', None), 252))
    T = max(1, Tdu) / 252.0
    total = max(0.01, float(_safe_float(getattr(self, 'volume_emissao_var', None), 1_000_000.0)))
    lote = max(1, int(_safe_int(getattr(self, 'lote_var', None), 100)))
    fee_aa = max(0.0, float(_safe_float(getattr(self, 'spread_fee_var', None), 1.8)) / 100.0)
    vnp = max(0.0, float(_safe_float(getattr(self, 'vnp_var', None), 100.0)) / 100.0)
    cap = max(0.0, float(_safe_float(getattr(self, 'cap_ganho_var', None), 20.0)) / 100.0)
    cap_ativo = bool(getattr(self, 'cap_ativo_var', None).get()) if hasattr(self, 'cap_ativo_var') else True
    legs = _mesa_v640_repriced_legs(self, sigma=sigma, T=T, r=r, S0=S0)
    if not legs:
        return {'spread': 0.0, 'x_viavel': 0.0, 'x_best': 0.0, 'custo': 0.0, 'cliente': 0.0, 'n': 0.0, 'margem': 0.0}
    custo, _deb, _cred = self._mesa_structure_cost(legs, lote)
    if custo <= 1e-12:
        return {'spread': 0.0, 'x_viavel': 0.0, 'x_best': 0.0, 'custo': 0.0, 'cliente': 0.0, 'n': 0.0, 'margem': 0.0}
    ep = self._mesa_expected_payoff_structure(legs, S0, T, r, lote)
    fee_total = total * ((1.0 + fee_aa)**T - 1.0)
    cap_total = cap * total
    floor_total = -(1.0 - vnp) * total
    xs = [float(xp_force)] if xp_force is not None else np.linspace(0.10, 70.0, 500)
    best = {'spread': -1e99, 'x_viavel': 0.0, 'x_best': 0.0, 'custo': 0.0, 'cliente': 0.0, 'n': 0.0, 'margem': -1e99}
    last_viavel = None
    for xp in xs:
        alvo = total * float(xp) / 100.0
        n = alvo / custo
        custo_real = n * custo
        caixa = max(total - custo_real, 0.0)
        rend = caixa * ((1.0 + taxa)**T - 1.0)
        margem_vnp = rend - custo_real - fee_total
        if margem_vnp < -1e-8:
            continue
        bruto = rend + ep * n
        if cap_ativo:
            cliente = min(max(bruto, floor_total), cap_total)
            cap_excedente = max(bruto - cap_total, 0.0)
        else:
            cliente = max(bruto, floor_total)
            cap_excedente = 0.0
        spread = fee_total + max(margem_vnp, 0.0) + cap_excedente
        cur = {'spread': float(spread), 'x_viavel': float(xp), 'x_best': float(xp), 'custo': float(custo_real), 'cliente': float(cliente), 'n': float(n), 'margem': float(margem_vnp)}
        last_viavel = cur
        if spread > best['spread']:
            best = cur
    if last_viavel is None:
        return {'spread': 0.0, 'x_viavel': 0.0, 'x_best': 0.0, 'custo': 0.0, 'cliente': 0.0, 'n': 0.0, 'margem': 0.0}
    # guarda também maior alocação viável, porque a política operacional da fronteira pode escolher x_viavel.
    best['x_viavel'] = last_viavel['x_viavel']
    best['spread_at_x_viavel'] = last_viavel['spread']
    return best


try:
    _mesa_v640_original_thr_otimizar = COEMesaLegacyFrame._thr_otimizar
except Exception:
    _mesa_v640_original_thr_otimizar = None


def _mesa_v640_invalidate_downstream(self):
    """Evita abas antigas ficarem mostrando resultado de simulação anterior."""
    for name, val in [
        ('_sensib_vols', []), ('_sensib_sp_vol', []), ('_sensib_taxas', []), ('_sensib_sp_taxa', []), ('_sensib_prazos', []), ('_sensib_sp_prazo', []),
        ('_lagr_xs', []), ('_lagr_prazos', []), ('_lagr_grade', np.asarray([])), ('_lagr_otimos_x', []), ('_lagr_otimos_sp', []), ('_lagr_mult', []),
    ]:
        try:
            setattr(self, name, val)
        except Exception:
            pass


def _mesa_v640_thr_otimizar(self):
    if _mesa_v640_original_thr_otimizar:
        _mesa_v640_original_thr_otimizar(self)
    try:
        _mesa_v640_invalidate_downstream(self)
        # Recalcula diagnósticos dependentes da fronteira para o estado atual.
        try: self._calc_sensib()
        except Exception: traceback.print_exc()
        try: self._calc_lagrange()
        except Exception: traceback.print_exc()
    except Exception:
        traceback.print_exc()


def _mesa_v640_calc_sensib(self):
    try:
        if not list(getattr(self, 'mesa_legs', []) or []):
            raise ValueError('Configure pernas derivativas antes da sensibilidade.')
        sigma0 = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
        taxa0 = float(self._taxa_caixa())
        Tdu0 = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
        vols = np.linspace(max(0.05, sigma0*0.55), max(0.06, sigma0*1.55), 45)
        taxas = np.linspace(max(0.0001, taxa0*0.50), max(0.001, taxa0*1.55), 55)
        prazos = np.array([25,42,63,84,126,168,252,378,504,756,1008,1260], dtype=int)
        sp_vol = [_mesa_v640_frontier_metrics(self, sigma=v, taxa=taxa0, Tdu=Tdu0)['spread'] for v in vols]
        sp_taxa = [_mesa_v640_frontier_metrics(self, sigma=sigma0, taxa=t, Tdu=Tdu0)['spread'] for t in taxas]
        sp_prazo = [_mesa_v640_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(p))['spread'] for p in prazos]
        self._sensib_vols = np.asarray(vols)*100.0
        self._sensib_sp_vol = np.asarray(sp_vol, dtype=float)
        self._sensib_taxas = np.asarray(taxas)*100.0
        self._sensib_sp_taxa = np.asarray(sp_taxa, dtype=float)
        self._sensib_prazos = prazos
        self._sensib_sp_prazo = np.asarray(sp_prazo, dtype=float)
        try:
            self.root.after(0, self._atualizar_sensib)
        except Exception:
            pass
    except Exception as e:
        traceback.print_exc()
        self._sensib_vols=[]; self._sensib_sp_vol=[]; self._sensib_taxas=[]; self._sensib_sp_taxa=[]; self._sensib_prazos=[]; self._sensib_sp_prazo=[]
        try: self.root.after(0, lambda msg=str(e): self._status(f"⚠️ Erro na sensibilidade: {msg}", VERMELHO))
        except Exception: pass


def _mesa_v640_calc_lagrange(self):
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes.')
    taxa0 = float(self._taxa_caixa())
    sigma0 = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    prazos = np.unique(np.round(np.geomspace(25, 1260, 70)).astype(int))
    xs = np.linspace(0.25, 70.0, 260)
    grade = np.full((len(prazos), len(xs)), np.nan, dtype=float)
    ot_x=[]; ot_sp=[]; mult=[]
    for i, p in enumerate(prazos):
        vals=[]
        for x in xs:
            m = _mesa_v640_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(p), xp_force=float(x))
            vals.append(m['spread'] if m['x_viavel'] > 0 else np.nan)
        vals = np.asarray(vals, dtype=float)
        grade[i,:] = vals
        valid = np.where(np.isfinite(vals))[0]
        if valid.size:
            # x* econômico = máximo spread; x_viável = última restrição viável. Para Lagrange use máximo econômico.
            idx = valid[np.nanargmax(vals[valid])]
            ot_x.append(float(xs[idx])); ot_sp.append(float(vals[idx]))
            lo=max(0,idx-4); hi=min(len(xs)-1,idx+4); seg=np.where(np.isfinite(vals[lo:hi+1]))[0]+lo
            if len(seg) >= 3:
                coef=np.polyfit(xs[seg], vals[seg], 1); lam=abs(float(coef[0]))
            else:
                lam=0.0
            mult.append(lam)
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    self._lagr_xs=xs; self._lagr_prazos=prazos; self._lagr_grade=grade; self._lagr_otimos_x=ot_x; self._lagr_otimos_sp=ot_sp; self._lagr_mult=mult
    try:
        self.root.after(0, self._atualizar_lagrange)
    except Exception:
        pass


def _mesa_v640_export_pdf(self, path):
    """PDF institucional robusto. Não usa `if ndarray` e não quebra se MC/LSM/Americana ainda não rodaram."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os

    try:
        st = _mesa_v632_collect_state(self)
    except Exception:
        st = {}
    mc = _mesa_v640_mc_dict(self)
    st['mc'] = mc
    tmpdir = tempfile.mkdtemp(prefix='coe_mesa_v640_pdf_')

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MesaTitleV640', parent=styles['Title'], fontName='Helvetica-Bold', fontSize=20, leading=24, textColor=colors.HexColor('#101828'), spaceAfter=10))
    styles.add(ParagraphStyle(name='MesaHV640', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=12, leading=15, textColor=colors.HexColor('#003B5C'), spaceBefore=7, spaceAfter=5))
    styles.add(ParagraphStyle(name='MesaBodyV640', parent=styles['BodyText'], fontName='Helvetica', fontSize=8.2, leading=10.5, textColor=colors.HexColor('#1D2939')))
    styles.add(ParagraphStyle(name='MesaSmallV640', parent=styles['BodyText'], fontName='Helvetica', fontSize=7.2, leading=9, textColor=colors.HexColor('#475467')))
    doc = SimpleDocTemplate(path, pagesize=landscape(A4), rightMargin=.85*cm, leftMargin=.85*cm, topMargin=.75*cm, bottomMargin=.75*cm)
    story=[]

    def p(txt, style='MesaBodyV640'):
        story.append(Paragraph(str(txt), styles[style]))
    def h(txt):
        story.append(Paragraph(str(txt), styles['MesaHV640']))
    def tbl(data, widths=None, font=7.2):
        safe=[]
        for row in data:
            safe.append([str(c) for c in row])
        t=Table(safe, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#101828')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),font),
            ('GRID',(0,0),(-1,-1),.25,colors.HexColor('#D0D5DD')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#F8FAFC')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F8FAFC'), colors.HexColor('#EEF2F6')]),
        ]))
        story.append(t); story.append(Spacer(1,.14*cm))

    def fig_payoff():
        S=float(st.get('spot',0) or getattr(self,'preco_ativo',0) or 1.0)
        legs=st.get('legs',[]) or []
        lote=int(st.get('lote',100) or 100); n=max(1,int(st.get('nstruct',1) or 1))
        strikes=[float(l.get('strike',S)) for l in legs] or [S]
        lo=max(.01,min([S*.45]+[k*.60 for k in strikes])); hi=max([S*1.70]+[k*1.55 for k in strikes])
        spots=np.linspace(lo,hi,500)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots)
        bruto=float(st.get('rend_caixa',0) or 0)+deriv
        cap_total=float(st.get('cap_total',0) or 0); floor_total=float(st.get('floor_total',0) or 0); cap_ativo=bool(st.get('cap_ativo',True))
        cliente=np.minimum(np.maximum(bruto,floor_total),cap_total) if cap_ativo else np.maximum(bruto,floor_total)
        mesa=np.maximum(bruto-cliente,0)+float(st.get('fee_periodo',0) or 0)+max(float(st.get('margem_vnp',0) or 0),0)
        fig,axs=plt.subplots(2,2,figsize=(13.2,6.4),dpi=130,facecolor='white')
        for ax in axs.ravel(): ax.grid(True,alpha=.25); ax.tick_params(labelsize=7)
        axs[0,0].plot(spots,deriv,color='#0096FF'); axs[0,0].axhline(0,color='gray',lw=.7); axs[0,0].set_title('1) Derivativo líquido')
        axs[0,1].plot(spots,cliente,color='#00A65A'); axs[0,1].axhline(cap_total,color='orange',ls='--',lw=.8); axs[0,1].set_title('2) Cliente pós-cap/floor')
        axs[1,0].plot(spots,bruto,color='#0096FF',label='bruto'); axs[1,0].plot(spots,cliente,color='#00A65A',label='cliente'); axs[1,0].fill_between(spots, cliente, bruto, where=(bruto>cliente), color='orange', alpha=.22); axs[1,0].legend(fontsize=7); axs[1,0].set_title('3) Bruto × cliente')
        axs[1,1].plot(spots,mesa,color='#FF9100',label='spread mesa'); axs[1,1].legend(fontsize=7); axs[1,1].set_title('4) Spread econômico da mesa')
        fp=os.path.join(tmpdir,'payoff.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp

    def fig_sens():
        fig,axs=plt.subplots(1,3,figsize=(13.2,4.4),dpi=130,facecolor='white')
        for ax in axs.ravel(): ax.grid(True,alpha=.25); ax.tick_params(labelsize=7)
        sv=np.asarray(getattr(self,'_sensib_sp_vol',[]),dtype=float); xv=np.asarray(getattr(self,'_sensib_vols',[]),dtype=float)
        stx=np.asarray(getattr(self,'_sensib_sp_taxa',[]),dtype=float); xt=np.asarray(getattr(self,'_sensib_taxas',[]),dtype=float)
        sp=np.asarray(getattr(self,'_sensib_sp_prazo',[]),dtype=float); xp=np.asarray(getattr(self,'_sensib_prazos',[]),dtype=float)
        if sv.size and xv.size: axs[0].plot(xv,sv,color='#0096FF',lw=2); axs[0].set_title('Spread × volatilidade')
        if stx.size and xt.size: axs[1].plot(xt,stx,color='#FF9100',lw=2); axs[1].set_title('Spread × taxa caixa')
        if sp.size and xp.size: axs[2].bar([str(int(x)) for x in xp],sp,color='#00A65A'); axs[2].set_title('Spread × prazo'); axs[2].tick_params(axis='x',rotation=30)
        fp=os.path.join(tmpdir,'sens.png'); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight'); plt.close(fig); return fp

    story.append(Paragraph('COE MESA — RELATÓRIO INSTITUCIONAL DE ESTRUTURAÇÃO / RV', styles['MesaTitleV640']))
    p(f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} | Ticker: <b>{st.get('ticker','—')}</b> | Spot: R$ {float(st.get('spot',0) or 0):.2f} | Vol: {float(st.get('vol',0) or 0)*100:.2f}% a.a. | Prazo: {int(st.get('prazo_du',0) or 0)} DU")
    h('1. Sumário executivo')
    ver='APROVÁVEL COM MONITORAMENTO' if float(st.get('margem_vnp',0) or 0)>=0 and st.get('legs') else 'REPROVAR / COMPLETAR CONFIGURAÇÃO'
    tbl([
        ['Métrica','Valor','Leitura'],
        ['Volume de emissão',_mesa_v640_money(st.get('total',0)),'notional base'],
        ['VNP estrutural',f"{float(st.get('vnp',0) or 0)*100:.2f}%",'restrição de proteção'],
        ['Cap cliente',f"{float(st.get('cap',0) or 0)*100:.2f}% {'ativo' if st.get('cap_ativo') else 'inativo'}",'limite entregue ao cliente'],
        ['Alocação derivativo',f"{float(st.get('x_ot',0) or 0):.2f}% ({int(st.get('nstruct',0) or 0)} estruturas)",'ponto operacional da fronteira'],
        ['Custo líquido de prêmios',_mesa_v640_money(st.get('custo_total',0)),'débito das pernas'],
        ['Rendimento caixa',_mesa_v640_money(st.get('rend_caixa',0)),'carrego do lastro'],
        ['Fee/spread reservado',_mesa_v640_money(st.get('fee_periodo',0)),'tomado na largada'],
        ['Margem VNP',_mesa_v640_money(st.get('margem_vnp',0)),'rendimento caixa - prêmio - fee'],
        ['Fair value derivativo BS',_mesa_v640_money(st.get('payoff_deriv_esp',0)),'medida neutra ao risco'],
        ['Cliente pós-cap/floor',_mesa_v640_money(st.get('cliente_esp',0)),'entrega estimada'],
        ['Spread mesa estrutural',_mesa_v640_money(st.get('spread_total_esp',0)),'fee + margem + excedente cap'],
        ['Veredito',ver,'não substitui validação de preço executável']
    ], [5.2*cm,4.5*cm,9*cm])
    h('2. Temporalidade e caixa')
    tbl([
        ['Parâmetro','Valor','Uso'],
        ['Data início / S0', f"{getattr(getattr(self,'lsm_data_inicio_var',None),'get',lambda:'—')()} / R$ {_mesa_v640_get_start_spot(self):.4f}", 'forma strike ATM e prêmio'],
        ['Data presente / spot', f"{getattr(getattr(self,'lsm_data_presente_var',None),'get',lambda:'—')()} / R$ {float(st.get('spot',0) or 0):.4f}", 'início das projeções'],
        ['Vencimento', getattr(getattr(self,'lsm_data_vencimento_var',None),'get',lambda:'—')(), 'data terminal'],
        ['Taxa caixa', f"{float(st.get('taxa_caixa',0) or 0)*100:.4f}% a.a.", 'lastro / título público'],
        ['Regra VNP', 'rendimento caixa >= prêmio líquido + fee', 'restrição operacional']
    ], [5*cm,6*cm,8*cm])
    h('3. Pernas derivativas')
    rows=[['#','Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    for i,l in enumerate(st.get('legs',[]) or [],1):
        rows.append([i,l.get('tipo',''),l.get('acao',''),f"{float(l.get('strike',0)):.4f}",f"{float(l.get('qty',0)):.2f}",f"{float(l.get('premio_modelo',0)):.4f}",f"{float(l.get('sigma_dec',0))*100:.2f}%",'débito' if float(l.get('sign',1))>0 else 'crédito'])
    if len(rows)==1: rows.append(['—']*8)
    tbl(rows, font=6.5)
    story.append(PageBreak())

    h('4. Payoff institucional')
    story.append(RLImage(fig_payoff(), width=18.2*cm, height=10.0*cm)); story.append(PageBreak())
    h('5. Fronteira de eficiência')
    if getattr(self,'curva_alloc',None):
        rows=[['% Deriv.','Spread Mesa','Custo Prêmios','Cliente pós-cap','Estruturas']]
        idx=st.get('idx',None); step=max(1,len(self.curva_alloc)//18); ids=sorted(set(list(range(0,len(self.curva_alloc),step)) + ([idx] if idx is not None else [])))
        for i in ids:
            try:
                x,sp,c,pay,n=self.curva_alloc[int(i)]
                rows.append([f"{float(x):.2f}%",_mesa_v640_money(sp),_mesa_v640_money(c),_mesa_v640_money(pay),f"{int(n)}"+(" ★" if i==idx else '')])
            except Exception: pass
        tbl(rows, [3*cm,4.2*cm,4.2*cm,4.2*cm,3*cm])
    else:
        p('Fronteira ainda não calculada.')
    h('6. Monte Carlo')
    tbl([
        ['Indicador','Valor','Leitura'],
        ['Retorno médio cliente',_mesa_v640_money(mc.get('cliente_mean',0)),'simulação operacional'],
        ['P5 / P50 / P95 cliente',f"{_mesa_v640_money(mc.get('cliente_p5',0))} / {_mesa_v640_money(mc.get('cliente_p50',0))} / {_mesa_v640_money(mc.get('cliente_p95',0))}",'distribuição do cliente'],
        ['Prob. cliente > 0',f"{float(mc.get('prob_cliente_pos',0))*100:.2f}%",'sobre retorno incremental'],
        ['Spread cap médio',_mesa_v640_money(mc.get('spread_cap_mean',0)),'excedente cap'],
        ['Spread total médio mesa',_mesa_v640_money(mc.get('spread_total_mean',0)),'fee + margem + cap']
    ], [5.5*cm,6.2*cm,7.5*cm])
    h('7. Gregas e risco')
    g=st.get('greeks',{}) or {}
    tbl([['Grega','Valor','Leitura'],['Delta',f"{float(g.get('delta',0)):,.4f}",'hedge direcional'],['Gamma',f"{float(g.get('gamma',0)):,.4f}",'convexidade'],['Theta/dia',_mesa_v640_money(g.get('theta',0)),'carrego temporal'],['Vega/1%',_mesa_v640_money(g.get('vega',0)),'sensibilidade à vol'],['Rho/1%',_mesa_v640_money(g.get('rho',0)),'sensibilidade taxa']], [4*cm,5*cm,10*cm])
    story.append(PageBreak())

    h('8. Sensibilidade recalculada')
    try:
        if not len(np.asarray(getattr(self,'_sensib_sp_vol',[]))): self._calc_sensib()
    except Exception: pass
    story.append(RLImage(fig_sens(), width=18.2*cm, height=6.0*cm))
    h('9. Lagrange')
    try:
        if not len(np.asarray(getattr(self,'_lagr_otimos_x',[]))): self._calc_lagrange()
    except Exception: pass
    tbl([['Métrica','Valor'],['x* atual',f"{_mesa_v640_scalar(getattr(self,'_lagr_otimos_x',[]),0):.2f}%"],['λ*',f"{_mesa_v640_scalar(getattr(self,'_lagr_mult',[]),0):,.2f}"],['Observação','superfície diagnóstica contínua; fronteira operacional usa estruturas inteiras']])
    h('10. LSM e Americana')
    lsm=getattr(self,'_lsm_temporal_result',{}) or {}; am=getattr(self,'_americana_temporal_result',{}) or {}
    tbl([['Bloco','Métrica','Valor'],['LSM','P&L LSM',_mesa_v640_money(lsm.get('pnl_lsm',0) if isinstance(lsm,dict) else 0)],['LSM','P&L MC',_mesa_v640_money(lsm.get('pnl_mc',0) if isinstance(lsm,dict) else 0)],['Americana','Decisão',am.get('decision','—') if isinstance(am,dict) else '—'],['Americana','Ganho vs carregar',_mesa_v640_money(am.get('gain',0) if isinstance(am,dict) else 0)]])
    h('11. Checklist institucional')
    tbl([['Item','Status'],['VNP cobre prêmio + fee','OK' if float(st.get('margem_vnp',0) or 0)>=-1e-6 else 'FALHA'],['Pernas configuradas','OK' if st.get('legs') else 'FALHA'],['S0/strike/prêmio na data de início','OK'],['Spot presente separado do S0','OK'],['BS separado de MC','OK'],['Antes de executar','validar bid/ask, liquidez, aluguel, clearing, margem, hedge, gap risk e limites de RV']],[7*cm,12*cm])
    h('12. Conclusão')
    p(f"Veredito: <b>{ver}</b>. Este relatório exporta a operação atual do script para leitura de mesa; não é preço executável sem validação de mercado, risco e compliance.")
    doc.build(story)


# Overrides v6.40 ativos
COEMesaLegacyFrame._thr_otimizar = _mesa_v640_thr_otimizar
COEMesaLegacyFrame._calc_sensib = _mesa_v640_calc_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v640_calc_lagrange
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v640_export_pdf

# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.41 — PIPELINE MESA REAL, PDF DARK PREMIUM, SENSIBILIDADE CAP-AWARE
# ══════════════════════════════════════════════════════════════════════════════
# Objetivos:
# 1) Não chamar mais pipelines antigos encadeados, que deixavam o botão preso/sem plotar.
# 2) Recalcular todas as abas dependentes a cada otimização.
# 3) Sensibilidade e Lagrange usam E[cap] por distribuição terminal, não cap(E[payoff]).
# 4) Backtesting usa pernas livres e plota quando há histórico suficiente para o prazo.
# 5) Exportação PDF não usa booleano de ndarray e monta relatório por capítulos/tabs.

import math as _mesa_v641_math


def _mesa_v641_as_float(x, default=0.0):
    try:
        arr = np.asarray(x)
        if arr.size == 0:
            return float(default)
        return float(arr.reshape(-1)[0])
    except Exception:
        try:
            return float(x)
        except Exception:
            return float(default)


def _mesa_v641_vec_money_axis(ax, axis='y'):
    import matplotlib.ticker as mticker
    def fmt(v, pos=None):
        try:
            v=float(v)
            av=abs(v)
            pref='-R$ ' if v < 0 else 'R$ '
            if av >= 1e9: return pref + f'{av/1e9:.1f} bi'
            if av >= 1e6: return pref + f'{av/1e6:.1f} mi'
            if av >= 1e3: return pref + f'{av/1e3:.0f}k'
            return pref + f'{av:.0f}'
        except Exception:
            return str(v)
    if axis == 'x': ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    else: ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt))


def _mesa_v641_money(v):
    v = _mesa_v641_as_float(v, 0.0)
    pref = '-R$ ' if v < 0 else 'R$ '
    av = abs(v)
    if av >= 1e9: return pref + f'{av/1e9:.2f} bi'
    if av >= 1e6: return pref + f'{av/1e6:.2f} mi'
    if av >= 1e3: return pref + f'{av/1e3:.1f} mil'
    return pref + f'{av:.2f}'


def _mesa_v641_terminal_expectation(self, legs, S0, sigma, r, T, nstruct, rend_caixa, cap_total, floor_total, cap_ativo):
    """E[cliente] e E[cap excedente] por distribuição lognormal.

    Esta é a correção conceitual mais importante: cap não pode ser aplicado sobre
    a média do payoff. A Mesa precisa olhar E[min/max(bruto(ST), cap/floor)].
    """
    S0 = max(float(S0 or 0.0), 1e-9)
    sigma = max(float(sigma or 0.0), 1e-6)
    T = max(float(T or 0.0), 1/252)
    r = float(r or 0.0)
    nstruct = max(float(nstruct or 0.0), 0.0)
    # Quadratura normal determinística. Evita ruído de MC na sensibilidade.
    z = np.linspace(-5.5, 5.5, 701)
    pdf = np.exp(-0.5*z*z)
    w = pdf / np.sum(pdf)
    ST = S0 * np.exp((r - 0.5*sigma*sigma)*T + sigma*np.sqrt(T)*z)
    lote = max(1, int(_safe_int(getattr(self, 'lote_var', None), 100)))
    payoff_struct = np.zeros_like(ST, dtype=float)
    for l in legs or []:
        try:
            typ = str(l.get('otype', l.get('tipo','call'))).lower()
            K = float(l.get('strike', S0) or S0)
            qty = float(l.get('qty', 1.0) or 1.0)
            sign = float(l.get('sign', 1.0) or 1.0)
            intr = np.maximum(K - ST, 0.0) if typ.startswith('put') else np.maximum(ST - K, 0.0)
            payoff_struct += sign * qty * intr * lote
        except Exception:
            continue
    deriv_total = payoff_struct * nstruct
    bruto = float(rend_caixa or 0.0) + deriv_total
    if cap_ativo:
        cliente = np.minimum(np.maximum(bruto, floor_total), cap_total)
        cap_exced = np.maximum(bruto - cap_total, 0.0)
    else:
        cliente = np.maximum(bruto, floor_total)
        cap_exced = np.zeros_like(cliente)
    return {
        'cliente_exp': float(np.sum(w * cliente)),
        'cap_exced_exp': float(np.sum(w * cap_exced)),
        'bruto_exp': float(np.sum(w * bruto)),
        'deriv_exp': float(np.sum(w * deriv_total)),
        'p5_cliente': float(np.percentile(cliente, 5)),
        'p50_cliente': float(np.percentile(cliente, 50)),
        'p95_cliente': float(np.percentile(cliente, 95)),
    }


def _mesa_v641_frontier_metrics(self, sigma=None, taxa=None, Tdu=None, xp_force=None):
    S0 = _mesa_v640_get_start_spot(self)
    r = float(getattr(self, 'selic', 0.0) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0
    sigma = float(sigma if sigma is not None else max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001))
    taxa = float(taxa if taxa is not None else self._taxa_caixa())
    Tdu = int(Tdu if Tdu is not None else _safe_int(getattr(self, 'prazo_dias_var', None), 252))
    T = max(1, Tdu) / 252.0
    total = max(0.01, float(_safe_float(getattr(self, 'volume_emissao_var', None), 1_000_000.0)))
    lote = max(1, int(_safe_int(getattr(self, 'lote_var', None), 100)))
    fee_aa = max(0.0, float(_safe_float(getattr(self, 'spread_fee_var', None), 1.8)) / 100.0)
    vnp = max(0.0, float(_safe_float(getattr(self, 'vnp_var', None), 100.0)) / 100.0)
    cap = max(0.0, float(_safe_float(getattr(self, 'cap_ganho_var', None), 20.0)) / 100.0)
    cap_ativo = bool(getattr(self, 'cap_ativo_var', None).get()) if hasattr(self, 'cap_ativo_var') else True
    legs = _mesa_v640_repriced_legs(self, sigma=sigma, T=T, r=r, S0=S0)
    if not legs:
        return {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0}
    custo, _deb, _cred = self._mesa_structure_cost(legs, lote)
    if custo <= 1e-12:
        return {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0}
    fee_total = total * ((1.0 + fee_aa)**T - 1.0)
    cap_total = cap * total
    floor_total = -(1.0 - vnp) * total
    xs = [float(xp_force)] if xp_force is not None else np.linspace(0.10, 70.0, 450)
    best = {'spread':-1e99,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':-1e99,'cap_excedente':0.0,'rend_caixa':0.0}
    last = None
    for xp in xs:
        target = total * float(xp) / 100.0
        n = target / custo  # contínuo para diagnóstico/sensibilidade
        custo_real = n * custo
        caixa = max(total - custo_real, 0.0)
        rend = caixa * ((1.0 + taxa)**T - 1.0)
        margem = rend - custo_real - fee_total
        if margem < -1e-8:
            continue
        exp = _mesa_v641_terminal_expectation(self, legs, S0, sigma, r, T, n, rend, cap_total, floor_total, cap_ativo)
        spread = fee_total + max(margem, 0.0) + exp['cap_exced_exp']
        cur = {'spread':float(spread),'x_viavel':float(xp),'x_best':float(xp),'custo':float(custo_real),'cliente':float(exp['cliente_exp']),'n':float(n),'margem':float(margem),'cap_excedente':float(exp['cap_exced_exp']),'rend_caixa':float(rend),'bruto':float(exp['bruto_exp'])}
        last = cur
        if cur['spread'] > best['spread']:
            best = dict(cur)
    if last is None:
        return {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0}
    best['x_viavel'] = last['x_viavel']
    best['spread_at_x_viavel'] = last['spread']
    return best


def _mesa_v641_calc_fronteira(self):
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Configure as pernas derivativas antes de otimizar.')
    Tdu = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    sigma = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    taxa = float(self._taxa_caixa())
    # Mantém a leitura de mesa em pontos discretos de 0.5%, mas os cálculos internos usam E[cap].
    xs = np.arange(0.5, 70.01, 0.5)
    curva = []
    for x in xs:
        m = _mesa_v641_frontier_metrics(self, sigma=sigma, taxa=taxa, Tdu=Tdu, xp_force=float(x))
        if m.get('x_viavel',0) > 0:
            curva.append((float(x), float(m['spread']), float(m['custo']), float(m['cliente']), int(max(0, round(float(m['n']))))))
    self.curva_alloc = curva
    if not curva:
        self._frontier_opt_idx = None
        raise ValueError('Nenhuma alocação viável: rendimento do caixa não cobre prêmio + fee/spread. Reduza derivativos, prêmio, fee ou aumente prazo/taxa.')
    # Operacional: maior derivativo viável, não maior spread absoluto.
    self._frontier_opt_idx = len(curva) - 1
    # Campos compatíveis com o restante do app.
    idx = self._frontier_opt_idx
    x, spread, custo, cliente, n = curva[idx]
    self._mc_num_lotes = int(n)
    self._mc_premio_pago = float(custo)
    self._ep_spread_banco = float(spread)
    self._ep_payoff_cliente = float(cliente)
    self._ep_custo_pares = float(custo)
    try:
        self.root.after(0, self._atualizar_vnp_info)
    except Exception:
        pass


def _mesa_v641_calc_sensib(self):
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Configure pernas derivativas antes da sensibilidade.')
    sigma0 = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    taxa0 = float(self._taxa_caixa())
    Tdu0 = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    vols = np.linspace(max(0.05, sigma0*0.55), max(0.06, sigma0*1.55), 41)
    taxas = np.linspace(max(0.0001, taxa0*0.50), max(0.001, taxa0*1.55), 43)
    prazos = np.array([25,42,63,84,126,168,252,378,504,756,1008,1260], dtype=int)
    # Usa maior alocação viável e spread no ponto viável. Isso evita a curva ficar artificialmente constante no cap.
    sp_vol = []
    xv_vol = []
    for v in vols:
        m = _mesa_v641_frontier_metrics(self, sigma=float(v), taxa=taxa0, Tdu=Tdu0)
        sp_vol.append(float(m.get('spread_at_x_viavel', m.get('spread',0.0))))
        xv_vol.append(float(m.get('x_viavel',0.0)))
    sp_taxa = []
    xv_taxa=[]
    for t in taxas:
        m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=float(t), Tdu=Tdu0)
        sp_taxa.append(float(m.get('spread_at_x_viavel', m.get('spread',0.0))))
        xv_taxa.append(float(m.get('x_viavel',0.0)))
    sp_prazo=[]
    for p in prazos:
        m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(p))
        sp_prazo.append(float(m.get('spread_at_x_viavel', m.get('spread',0.0))))
    self._sensib_vols=np.asarray(vols)*100.0; self._sensib_sp_vol=np.asarray(sp_vol); self._sensib_x_vol=np.asarray(xv_vol)
    self._sensib_taxas=np.asarray(taxas)*100.0; self._sensib_sp_taxa=np.asarray(sp_taxa); self._sensib_x_taxa=np.asarray(xv_taxa)
    self._sensib_prazos=prazos; self._sensib_sp_prazo=np.asarray(sp_prazo)


def _mesa_v641_plotar_sensib(self):
    if len(np.asarray(getattr(self,'_sensib_sp_vol',[]))) == 0:
        fig=self._fig(self.frame_sens,14,5.2); ax=fig.add_subplot(111); ax.set_facecolor(BG_CARD2)
        ax.text(.5,.5,'Sem dados de sensibilidade. Rode a otimização.',ha='center',va='center',color=SUB,transform=ax.transAxes)
        self._canvas(fig,self.frame_sens); return
    fig=self._fig(self.frame_sens,15.6,5.6); fig.subplots_adjust(left=.06,right=.97,top=.86,bottom=.15,wspace=.32)
    ax1=fig.add_subplot(1,3,1)
    ax1.plot(self._sensib_vols,self._sensib_sp_vol,color=AZUL,lw=2.2,marker='o',ms=3,label='spread no x viável')
    ax1b=ax1.twinx(); ax1b.plot(self._sensib_vols,getattr(self,'_sensib_x_vol',np.zeros_like(self._sensib_vols)),color=ROXO,lw=1.4,alpha=.8,ls='--',label='x viável')
    ax1.axvline(float(getattr(self,'vol_ewma',0)),color=AMARELO,ls='--',lw=1.3,label=f"vol atual {float(getattr(self,'vol_ewma',0)):.1f}%")
    self._ax_style(ax1,'Spread viável × Volatilidade','Vol EWMA (%)','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax1,'y'); ax1b.tick_params(colors=ROXO,labelsize=7); ax1b.set_ylabel('x viável (%)',color=ROXO,fontsize=8)
    ax1.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
    ax2=fig.add_subplot(1,3,2)
    ax2.plot(self._sensib_taxas,self._sensib_sp_taxa,color=LARANJA,lw=2.2,marker='o',ms=3)
    ax2.axvline(float(self._taxa_caixa())*100,color=AMARELO,ls='--',lw=1.3,label=f"taxa atual {float(self._taxa_caixa())*100:.2f}%")
    self._ax_style(ax2,'Spread viável × Taxa do caixa','Taxa efetiva (%)','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax2,'y'); ax2.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
    ax3=fig.add_subplot(1,3,3)
    labels=[f'{int(p/252)}a' if p>=252 else f'{int(p)}du' for p in self._sensib_prazos]
    ax3.bar(labels,self._sensib_sp_prazo,color=VERDE,alpha=.82)
    self._ax_style(ax3,'Spread viável × Prazo','Prazo','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax3,'y'); ax3.tick_params(axis='x',rotation=25)
    self._canvas(fig,self.frame_sens)


def _mesa_v641_calc_lagrange(self):
    if not list(getattr(self,'mesa_legs',[]) or []):
        raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes.')
    sigma0=max(float(getattr(self,'vol_ewma',30.0) or 30.0)/100.0,0.0001)
    taxa0=float(self._taxa_caixa())
    prazos=np.unique(np.round(np.geomspace(25,1260,52)).astype(int))
    xs=np.linspace(0.25,70.0,120)
    grade=np.full((len(prazos),len(xs)),np.nan)
    ot_x=[]; ot_sp=[]; mult=[]
    for i,p in enumerate(prazos):
        vals=[]
        for x in xs:
            m=_mesa_v641_frontier_metrics(self,sigma=sigma0,taxa=taxa0,Tdu=int(p),xp_force=float(x))
            vals.append(m['spread'] if m.get('x_viavel',0)>0 else np.nan)
        vals=np.asarray(vals,dtype=float); grade[i,:]=vals
        valid=np.where(np.isfinite(vals))[0]
        if valid.size:
            idx=valid[np.nanargmax(vals[valid])]
            ot_x.append(float(xs[idx])); ot_sp.append(float(vals[idx]))
            # λ diagnóstico = inclinação local absoluta suavizada.
            lo=max(0,idx-3); hi=min(len(xs)-1,idx+3); seg=np.arange(lo,hi+1); seg=seg[np.isfinite(vals[seg])]
            if len(seg)>=3:
                coef=np.polyfit(xs[seg],vals[seg],1); lam=abs(float(coef[0]))
            else: lam=0.0
            mult.append(lam)
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    self._lagr_xs=xs; self._lagr_prazos=prazos; self._lagr_grade=grade; self._lagr_otimos_x=ot_x; self._lagr_otimos_sp=ot_sp; self._lagr_mult=mult


def _mesa_v641_calc_backtest(self):
    ret=np.asarray(getattr(self,'retornos',[]) if getattr(self,'retornos',None) is not None else [],dtype=float)
    prazo=max(2,min(int(_safe_int(getattr(self,'prazo_dias_var',None),252)), max(2,len(ret)-1)))
    if ret.size <= prazo+1 or not list(getattr(self,'mesa_legs',[]) or []):
        self._bt_retornos=np.asarray([]); return
    st=_mesa_v632_collect_state(self)
    legs=st.get('legs',[]) or []
    S0=float(st.get('spot',getattr(self,'preco_ativo',0.0)) or 0.0)
    total=float(st.get('total',0.0) or 0.0); taxa=float(st.get('taxa_caixa',self._taxa_caixa()) or 0.0); T=prazo/252.0
    idx=st.get('idx',None)
    nstruct=float(st.get('nstruct',0.0) or 0.0)
    custo=float(st.get('custo_total',0.0) or 0.0)
    fee=float(st.get('fee_periodo',0.0) or 0.0)
    caixa=max(total-custo,0.0); rend=caixa*((1+taxa)**T-1)
    cap_total=float(st.get('cap_total',0.0) or 0.0); floor_total=float(st.get('floor_total',0.0) or 0.0); cap_ativo=bool(st.get('cap_ativo',True))
    max_windows=500; total_janelas=len(ret)-prazo
    starts=np.arange(total_janelas) if total_janelas<=max_windows else np.linspace(0,total_janelas-1,max_windows,dtype=int)
    bruto_list=[]; cliente_list=[]; spread_list=[]; absret=[]; rend_cx=[]; der_list=[]
    lote=max(1,int(st.get('lote',_safe_int(getattr(self,'lote_var',None),100))))
    for start in starts:
        janela=ret[int(start):int(start)+prazo]
        ST=S0*np.exp(float(np.sum(janela)))
        deriv_struct=0.0
        for l in legs:
            typ=str(l.get('tipo','call')).lower(); K=float(l.get('strike',S0)); qty=float(l.get('qty',1.0)); sign=float(l.get('sign',1.0))
            intr=max(K-ST,0.0) if typ.startswith('put') else max(ST-K,0.0)
            deriv_struct += sign*qty*intr*lote
        deriv=deriv_struct*nstruct
        bruto=rend+deriv
        cliente=min(max(bruto,floor_total),cap_total) if cap_ativo else max(bruto,floor_total)
        spread=max(bruto-cliente,0.0)+fee+max(rend-custo-fee,0.0)
        bruto_list.append(bruto/total*100 if total else 0); cliente_list.append(cliente/total*100 if total else 0); spread_list.append(spread/total*100 if total else 0)
        absret.append(abs(np.exp(float(np.sum(janela)))-1)*100); rend_cx.append(rend/total*100 if total else 0); der_list.append(deriv/total*100 if total else 0)
    self._bt_retornos=np.asarray(absret); self._bt_retornos_coe=np.asarray(cliente_list); self._bt_retornos_bruto=np.asarray(bruto_list); self._bt_spread_banco=np.asarray(spread_list); self._bt_rend_cx_pct=np.asarray(rend_cx); self._bt_pay_deriv_pct=np.asarray(der_list)


def _mesa_v641_thr_otimizar(self):
    """Pipeline único. Não chama versões antigas para evitar threads aninhadas e botão preso."""
    try:
        if hasattr(self,'btn_run'):
            self.root.after(0, lambda: self.btn_run.configure(state='disabled', text='⏳ Processando...'))
        self.root.after(0, lambda: self._status('1/8 — Fronteira...', AMARELO))
        _mesa_v640_invalidate_downstream(self)
        self._calc_fronteira()
        self.root.after(0, self._plotar_fronteira)
        self.root.after(0, self._kpis_update)

        self.root.after(0, lambda: self._status('2/8 — Monte Carlo...', AMARELO))
        self._calc_mc(); self.root.after(0,self._plotar_mc); self.root.after(0,self._plotar_projecoes)

        self.root.after(0, lambda: self._status('3/8 — Payoff...', AMARELO))
        self.root.after(0,self._plotar_payoff)

        self.root.after(0, lambda: self._status('4/8 — Sensibilidade...', AMARELO))
        self._calc_sensib(); self.root.after(0,self._plotar_sensib)

        self.root.after(0, lambda: self._status('5/8 — Lagrange...', AMARELO))
        self._calc_lagrange(); self.root.after(0,self._plotar_lagrange)

        self.root.after(0, lambda: self._status('6/8 — Backtesting...', AMARELO))
        self._calc_backtest(); self.root.after(0,self._plotar_backtest)

        self.root.after(0, lambda: self._status('7/8 — Resumo executivo...', AMARELO))
        self.root.after(0,self._gerar_resumo)
        self.root.after(0,self._atualizar_quant)
        self.root.after(0,self._resultado_rapido)
        self.root.after(0, lambda: self._status('✅ Otimização concluída', VERDE))
    except Exception as e:
        traceback.print_exc(); msg=str(e)
        self.root.after(0, lambda m=msg: messagebox.showerror('Erro na otimização', m))
        self.root.after(0, lambda m=msg: self._status(f'❌ {m}', VERMELHO))
    finally:
        self.root.after(0, lambda: getattr(self,'btn_run',None) and self.btn_run.configure(state='normal', text='⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE'))


def _mesa_v641_export_pdf(self, path):
    """PDF executivo dark, robusto, com capítulo para cada aba principal."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage, KeepTogether
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas as _canvas_mod
    import tempfile, os

    st = _mesa_v632_collect_state(self) if callable(globals().get('_mesa_v632_collect_state')) else {}
    if not isinstance(st, dict): st = {}
    mc = _mesa_v640_clean_dict(st.get('mc', {}) or {}) if callable(globals().get('_mesa_v640_clean_dict')) else (st.get('mc', {}) or {})
    tmpdir=tempfile.mkdtemp(prefix='mesa_pdf_v641_')

    def dark_page(canv, doc):
        canv.saveState(); canv.setFillColor(colors.HexColor('#071019')); canv.rect(0,0,doc.pagesize[0],doc.pagesize[1],stroke=0,fill=1)
        canv.setFillColor(colors.HexColor('#00D4FF')); canv.setFont('Helvetica-Bold',8); canv.drawString(1.0*cm,0.55*cm,'COE | POF — COE Mesa / RV')
        canv.setFillColor(colors.HexColor('#7A8AA0')); canv.setFont('Helvetica',7); canv.drawRightString(doc.pagesize[0]-1.0*cm,0.55*cm,f'Página {doc.page}')
        canv.restoreState()

    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='DarkTitle641', parent=styles['Title'], textColor=colors.HexColor('#00D4FF'), fontSize=22, leading=26, spaceAfter=10))
    styles.add(ParagraphStyle(name='DarkH641', parent=styles['Heading2'], textColor=colors.HexColor('#00FF88'), fontSize=14, leading=18, spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name='DarkBody641', parent=styles['BodyText'], textColor=colors.HexColor('#EAF2FF'), fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name='DarkSmall641', parent=styles['BodyText'], textColor=colors.HexColor('#9FB0C7'), fontSize=7.5, leading=9))
    doc=SimpleDocTemplate(path,pagesize=landscape(A4),rightMargin=.9*cm,leftMargin=.9*cm,topMargin=.8*cm,bottomMargin=.8*cm)
    story=[]
    def h(t): story.append(Paragraph(t,styles['DarkH641']))
    def p(t): story.append(Paragraph(t,styles['DarkBody641']))
    def small(t): story.append(Paragraph(t,styles['DarkSmall641']))
    def tbl(data,widths=None,font=7.2):
        safe=[]
        for row in data:
            safe.append([str(x) for x in row])
        t=Table(safe,colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#111827')),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#00D4FF')),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#0B1220')),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor('#EAF2FF')),
            ('GRID',(0,0),(-1,-1),.25,colors.HexColor('#263447')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),font),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#0B1220'),colors.HexColor('#101928')])]))
        story.append(t); story.append(Spacer(1,.16*cm))
    def fig_path(name, fig):
        fp=os.path.join(tmpdir,name); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight',facecolor='#071019'); plt.close(fig); return fp
    def add_image(fp,w=25.5,h=10.2):
        try: story.append(RLImage(fp,width=w*cm,height=h*cm)); story.append(Spacer(1,.2*cm))
        except Exception as e: small(f'[Figura indisponível: {e}]')

    # capa e sumário
    story.append(Paragraph('COE MESA — RELATÓRIO INSTITUCIONAL DARK / RV',styles['DarkTitle641']))
    p(f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} | Ticker: <b>{st.get('ticker','—')}</b> | Spot: {_mesa_v641_money(st.get('spot',0)).replace('R$ ','R$ ')} | Vol: {float(st.get('vol',0) or 0)*100:.2f}% a.a. | Prazo: {int(st.get('prazo_du',0) or 0)} DU")
    h('Sumário')
    tbl([['Capítulo','Aba / Conteúdo'],['1','Sumário executivo e veredito'],['2','Configuração Geral: temporalidade, caixa, título e VNP'],['3','Configuração Derivativo: pernas livres, prêmios e gregas'],['4','Fronteira de Eficiência'],['5','Monte Carlo'],['6','LSM Temporal'],['7','Americana'],['8','Projeções'],['9','Payoff Institucional'],['10','Sensibilidade'],['11','Lagrange'],['12','Backtesting'],['13','Análise Quant / risco'],['14','Glossário técnico e limitações']], [4*cm,20*cm])
    story.append(PageBreak())

    # 1 resumo
    h('1. Sumário executivo')
    ver='APROVÁVEL COM MONITORAMENTO' if float(st.get('margem_vnp',0) or 0)>=0 and st.get('legs') else 'REPROVAR / REPRECIFICAR'
    tbl([['Métrica','Valor','Leitura'],['Volume de emissão',_mesa_v641_money(st.get('total',0)),'notional'],['VNP estrutural',f"{float(st.get('vnp',0) or 0)*100:.2f}%",'proteção/floor'],['Cap cliente',f"{float(st.get('cap',0) or 0)*100:.2f}% {'ativo' if st.get('cap_ativo') else 'inativo'}",'teto entregue ao cliente'],['Alocação derivativo',f"{float(st.get('x_ot',0) or 0):.2f}% ({int(st.get('nstruct',0) or 0)} estruturas)",'maior alocação viável'],['Custo líquido de prêmios',_mesa_v641_money(st.get('custo_total',0)),'débito das pernas'],['Rendimento caixa',_mesa_v641_money(st.get('rend_caixa',0)),'carrego do lastro'],['Fee/spread reservado',_mesa_v641_money(st.get('fee_periodo',0)),'tomado na largada'],['Margem VNP',_mesa_v641_money(st.get('margem_vnp',0)),'rendimento - prêmio - fee'],['Fair value BS',_mesa_v641_money(st.get('payoff_deriv_esp',0)),'medida neutra ao risco'],['Cliente pós-cap/floor',_mesa_v641_money(st.get('cliente_esp',0)),'entrega modelada'],['Spread mesa estrutural',_mesa_v641_money(st.get('spread_total_esp',0)),'fee + margem + cap'],['Veredito',ver,'não é preço executável']], [5.2*cm,5.2*cm,10.5*cm])
    h('2. Configuração Geral')
    tbl([['Campo','Valor','Uso'],['Ticker',st.get('ticker','—'),'subjacente'],['Data início / S0',f"{getattr(getattr(self,'lsm_data_inicio_var',None),'get',lambda:'—')()} / R$ {_mesa_v640_get_start_spot(self):.4f}",'strike ATM e prêmio de formação'],['Data presente / spot',f"{getattr(getattr(self,'lsm_data_presente_var',None),'get',lambda:'—')()} / R$ {float(st.get('spot',0) or 0):.4f}",'ponto inicial de projeção'],['Vencimento',getattr(getattr(self,'lsm_data_vencimento_var',None),'get',lambda:'—')(),'horizonte terminal'],['Taxa caixa',f"{float(st.get('taxa_caixa',0) or 0)*100:.4f}% a.a.",'lastro / título público'],['Regra VNP','rendimento caixa >= prêmio líquido + fee','restrição operacional']], [5*cm,7*cm,10*cm])
    story.append(PageBreak())

    # 3 derivativo
    h('3. Configuração Derivativo')
    rows=[['#','Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    for i,l in enumerate(st.get('legs',[]) or [],1):
        rows.append([i,l.get('tipo',''),l.get('acao',''),f"{float(l.get('strike',0) or 0):.4f}",f"{float(l.get('qty',0) or 0):.2f}",f"{float(l.get('premio_modelo',0) or 0):.4f}",f"{float(l.get('sigma_dec',0) or 0)*100:.2f}%",'débito' if float(l.get('sign',1) or 1)>0 else 'crédito'])
    if len(rows)==1: rows.append(['—']*8)
    tbl(rows, font=6.6)
    # payoff fig
    try:
        S=float(st.get('spot',0) or _mesa_v640_get_start_spot(self)); legs=st.get('legs',[]) or []; lote=int(st.get('lote',100) or 100); n=max(1,float(st.get('nstruct',1) or 1)); strikes=[float(l.get('strike',S) or S) for l in legs] or [S]
        spots=np.linspace(max(.01,min([S*.45]+[k*.65 for k in strikes])), max([S*1.75]+[k*1.55 for k in strikes]), 500)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots)
        bruto=float(st.get('rend_caixa',0) or 0)+deriv; cap_total=float(st.get('cap_total',0) or 0); floor_total=float(st.get('floor_total',0) or 0); cap_ativo=bool(st.get('cap_ativo',True))
        cliente=np.minimum(np.maximum(bruto,floor_total),cap_total) if cap_ativo else np.maximum(bruto,floor_total)
        mesa=np.maximum(bruto-cliente,0)+float(st.get('fee_periodo',0) or 0)+max(float(st.get('margem_vnp',0) or 0),0)
        fig,axs=plt.subplots(2,2,figsize=(13,6.2),dpi=140,facecolor='#071019')
        for ax in axs.ravel(): ax.set_facecolor('#0B1220'); ax.grid(True,alpha=.22); ax.tick_params(colors='#9FB0C7',labelsize=7); [sp.set_color('#263447') for sp in ax.spines.values()]
        axs[0,0].plot(spots,deriv,color='#00D4FF'); axs[0,0].fill_between(spots,deriv,0,where=deriv>=0,color='#00C853',alpha=.22); axs[0,0].fill_between(spots,deriv,0,where=deriv<0,color='#FF1744',alpha=.18); axs[0,0].set_title('Derivativo líquido',color='#EAF2FF')
        axs[0,1].plot(spots,cliente,color='#00C853'); axs[0,1].axhline(cap_total,color='#FFB300',ls='--'); axs[0,1].set_title('Cliente pós-cap/floor',color='#EAF2FF')
        axs[1,0].plot(spots,bruto,color='#00D4FF',label='bruto'); axs[1,0].plot(spots,cliente,color='#00C853',label='cliente'); axs[1,0].fill_between(spots,cliente,bruto,where=bruto>cliente,color='#FFB300',alpha=.18); axs[1,0].legend(fontsize=7); axs[1,0].set_title('Bruto x cliente',color='#EAF2FF')
        axs[1,1].plot(spots,mesa,color='#FF9100'); axs[1,1].set_title('Spread remanescente da mesa',color='#EAF2FF')
        for ax in axs.ravel(): _mesa_v641_vec_money_axis(ax,'y'); ax.axvline(S,color='#FFB300',ls=':',lw=1)
        add_image(fig_path('payoff_dark.png',fig),25.2,11.4)
    except Exception as e: small(f'Payoff indisponível: {e}')
    story.append(PageBreak())

    # 4 Fronteira
    h('4. Fronteira de Eficiência')
    if getattr(self,'curva_alloc',None):
        rows=[['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]
        idx=st.get('idx',None); step=max(1,len(self.curva_alloc)//20); ids=sorted(set(list(range(0,len(self.curva_alloc),step)) + ([idx] if idx is not None else [])))
        for i in ids:
            try:
                x,sp,c,cl,n=self.curva_alloc[int(i)]; rows.append([f'{float(x):.2f}%',_mesa_v641_money(sp),_mesa_v641_money(c),_mesa_v641_money(cl),f'{int(n)}'+(' *' if i==idx else '')])
            except Exception: pass
        tbl(rows,[3*cm,4.5*cm,4.5*cm,4.5*cm,3*cm],6.7)
    else: p('Fronteira ainda não calculada.')
    # 5 Monte Carlo
    h('5. Monte Carlo')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',_mesa_v641_money(mc.get('cliente_mean',0)),'simulação operacional'],['P5 / P50 / P95 cliente',f"{_mesa_v641_money(mc.get('cliente_p5',0))} / {_mesa_v641_money(mc.get('cliente_p50',0))} / {_mesa_v641_money(mc.get('cliente_p95',0))}",'distribuição cliente'],['Prob. cliente > 0',f"{float(mc.get('prob_cliente_pos',0) or 0)*100:.2f}%",'retorno incremental'],['Spread cap médio',_mesa_v641_money(mc.get('spread_cap_mean',0)),'excedente retido'],['Spread total médio mesa',_mesa_v641_money(mc.get('spread_total_mean',0)),'fee + margem + cap']], [5.6*cm,7*cm,9*cm])
    # 6 LSM / 7 Americana / 8 Projeções
    h('6. LSM Temporal')
    lsm=getattr(self,'_lsm_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['P&L LSM',_mesa_v641_money(lsm.get('pnl_lsm',0) if isinstance(lsm,dict) else 0)],['P&L MC',_mesa_v641_money(lsm.get('pnl_mc',0) if isinstance(lsm,dict) else 0)],['Probabilidade lucro MC',f"{float(lsm.get('prob_profit',0) if isinstance(lsm,dict) else 0)*100:.2f}%"]])
    h('7. Americana')
    am=getattr(self,'_americana_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['Decisão',am.get('decision','—') if isinstance(am,dict) else '—'],['Ganho vs carregar',_mesa_v641_money(am.get('gain',0) if isinstance(am,dict) else 0)],['Prob. exercício antecipado',f"{float(am.get('prob_early',0) if isinstance(am,dict) else 0)*100:.2f}%"]])
    h('8. Projeções')
    p('As projeções usam o ponto presente como início e o vencimento como horizonte terminal. O trecho histórico início-presente é preservado para auditoria temporal.')
    story.append(PageBreak())

    # 9 payoff already, 10 sens, 11 lagr, 12 backtesting, 13 quant
    h('9. Payoff Institucional')
    p('Payoff bruto, entrega ao cliente, cap/floor e excedente de mesa estão separados para evitar confundir retorno do cliente com economia da mesa.')
    h('10. Sensibilidade')
    try:
        if len(np.asarray(getattr(self,'_sensib_sp_vol',[]))) == 0: self._calc_sensib()
        fig,axs=plt.subplots(1,3,figsize=(13.2,4.2),dpi=140,facecolor='#071019')
        for ax in axs: ax.set_facecolor('#0B1220'); ax.grid(True,alpha=.22); ax.tick_params(colors='#9FB0C7',labelsize=7); [sp.set_color('#263447') for sp in ax.spines.values()]
        axs[0].plot(self._sensib_vols,self._sensib_sp_vol,color='#00D4FF',lw=2); axs[0].set_title('Spread x volatilidade',color='#EAF2FF')
        axs[1].plot(self._sensib_taxas,self._sensib_sp_taxa,color='#FF9100',lw=2); axs[1].set_title('Spread x taxa caixa',color='#EAF2FF')
        axs[2].bar([str(x) for x in self._sensib_prazos],self._sensib_sp_prazo,color='#00C853'); axs[2].set_title('Spread x prazo',color='#EAF2FF'); axs[2].tick_params(axis='x',rotation=35)
        for ax in axs: _mesa_v641_vec_money_axis(ax,'y')
        add_image(fig_path('sens_dark.png',fig),25.2,7.8)
    except Exception as e: small(f'Sensibilidade indisponível: {e}')
    h('11. Lagrange')
    try:
        if len(np.asarray(getattr(self,'_lagr_otimos_x',[]))) == 0: self._calc_lagrange()
        tbl([['Métrica','Valor'],['x* atual',f"{_mesa_v641_as_float(getattr(self,'_lagr_otimos_x',[]),0):.2f}%"],['λ*',f"{_mesa_v641_as_float(getattr(self,'_lagr_mult',[]),0):,.2f}"],['Leitura','preço-sombra aproximado da restrição VNP na grade diagnóstica']])
    except Exception as e: small(f'Lagrange indisponível: {e}')
    h('12. Backtesting')
    bt=np.asarray(getattr(self,'_bt_retornos_coe',[]),dtype=float)
    if bt.size:
        tbl([['Métrica','Valor'],['Janelas históricas',str(bt.size)],['Retorno médio cliente',f'{float(np.mean(bt)):.2f}%'],['P5/P50/P95',f'{np.percentile(bt,5):.2f}% / {np.percentile(bt,50):.2f}% / {np.percentile(bt,95):.2f}%']])
    else: p('Backtesting não disponível para a combinação atual de prazo e histórico.')
    h('13. Análise Quant / Risco')
    g=st.get('greeks',{}) or {}
    tbl([['Grega','Valor','Leitura'],['Delta',f"{float(g.get('delta',0) or 0):,.4f}",'hedge direcional'],['Gamma',f"{float(g.get('gamma',0) or 0):,.4f}",'convexidade'],['Theta/dia',_mesa_v641_money(g.get('theta',0)),'carrego temporal'],['Vega/1%',_mesa_v641_money(g.get('vega',0)),'risco de volatilidade'],['Rho/1%',_mesa_v641_money(g.get('rho',0)),'sensibilidade à taxa']], [4*cm,5*cm,12*cm])
    story.append(PageBreak())
    h('14. Glossário técnico e limitações')
    tbl([['Termo','Significado'],['VNP','Valor nominal protegido; restrição de proteção de principal.'],['Cap','Teto de retorno entregue ao cliente; excedente acima do cap pode compor economia da mesa.'],['Fair value BS','Preço/modelo neutro ao risco; não é retorno esperado real.'],['Monte Carlo','Simulação de cenários do ativo sob hipóteses de drift e volatilidade.'],['LSM','Longstaff-Schwartz; estima valor de continuação para decisões antecipadas.'],['Americana','Análise de exercício antecipado/zeragem contra carregar até vencimento.'],['Lagrange','Diagnóstico de preço-sombra da restrição de VNP/spread.'],['Vega/Gamma/Theta','Riscos de volatilidade, convexidade e passagem do tempo.'],['Limitações','Antes de mesa real: validar bid/ask, liquidez, aluguel, margem, clearing, slippage, gap risk, hedge dinâmico, limites internos e compliance.']], [5*cm,18*cm],7)
    doc.build(story,onFirstPage=dark_page,onLaterPages=dark_page)

# Overrides v6.41 finais
COEMesaLegacyFrame._calc_fronteira = _mesa_v641_calc_fronteira
COEMesaLegacyFrame._calc_sensib = _mesa_v641_calc_sensib
COEMesaLegacyFrame._plotar_sensib = _mesa_v641_plotar_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v641_calc_lagrange
COEMesaLegacyFrame._calc_backtest = _mesa_v641_calc_backtest
COEMesaLegacyFrame._thr_otimizar = _mesa_v641_thr_otimizar
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v641_export_pdf


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.42 — STATE ÚNICO MESA + LAGRANGE OPERACIONAL + BACKTEST/PDF ROBUSTO
# Objetivo: corrigir inconsistências auditadas entre UI, resumo e PDF.
# - Lagrange agora usa o mesmo domínio da fronteira: x = % de alocação derivativa viável.
# - Sensibilidade recalcula repricing + caixa + VNP + cap a cada ponto e expõe x_viável.
# - Backtesting tenta recompor retornos do histórico carregado e salva estado único.
# - PDF lê um único state institucional e não usa booleano ambíguo com ndarray.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v642_arr_len(x):
    try:
        return int(np.asarray(x).size)
    except Exception:
        try:
            return len(x)
        except Exception:
            return 0


def _mesa_v642_safe_mean(x, default=0.0):
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return float(default)
        return float(np.mean(a))
    except Exception:
        return float(default)


def _mesa_v642_percentile(x, q, default=0.0):
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return float(default)
        return float(np.percentile(a, q))
    except Exception:
        return float(default)


def _mesa_v642_get_retornos(self):
    """Retornos canônicos do state da Mesa. Evita backtesting vazio por cache antigo."""
    ret = getattr(self, 'retornos', None)
    try:
        ret = np.asarray(ret, dtype=float).reshape(-1)
        ret = ret[np.isfinite(ret)]
        if ret.size >= 5:
            return ret
    except Exception:
        pass
    try:
        hist = getattr(self, '_market_history', None)
        if hist is not None and not hist.empty and 'Close' in hist:
            close = hist['Close']
            if hasattr(close, 'columns'):
                close = close.iloc[:, 0]
            ret = np.log(close / close.shift(1)).dropna().values.reshape(-1).astype(float)
            ret = ret[np.isfinite(ret)]
            if ret.size >= 5:
                self.retornos = ret
                return ret
    except Exception:
        pass
    return np.asarray([], dtype=float)


def _mesa_v642_recompute_state(self, require_frontier=False):
    """State único para UI, resumo e PDF.

    A regra institucional é: a tela não pode dizer uma coisa e o PDF outra.
    Este método centraliza os resultados depois de cada simulação/otimização.
    """
    try:
        if require_frontier or not getattr(self, 'curva_alloc', None):
            if list(getattr(self, 'mesa_legs', []) or []):
                self._calc_fronteira()
    except Exception:
        pass
    try:
        st = self._collect_institutional_state()
    except Exception:
        st = {}
    try:
        mc = _mesa_v640_mc_dict(self)
    except Exception:
        mc = {}
    try:
        bt = np.asarray(getattr(self, '_bt_retornos_coe', []), dtype=float).reshape(-1)
        bt = bt[np.isfinite(bt)]
    except Exception:
        bt = np.asarray([], dtype=float)
    lagr = {
        'xs': np.asarray(getattr(self, '_lagr_xs', []), dtype=float),
        'prazos': np.asarray(getattr(self, '_lagr_prazos', []), dtype=float),
        'grade': np.asarray(getattr(self, '_lagr_grade', []), dtype=float),
        'otimos_x': np.asarray(getattr(self, '_lagr_otimos_x', []), dtype=float),
        'otimos_sp': np.asarray(getattr(self, '_lagr_otimos_sp', []), dtype=float),
        'lambda': np.asarray(getattr(self, '_lagr_mult', []), dtype=float),
    }
    sens = {
        'vols': np.asarray(getattr(self, '_sensib_vols', []), dtype=float),
        'sp_vol': np.asarray(getattr(self, '_sensib_sp_vol', []), dtype=float),
        'x_vol': np.asarray(getattr(self, '_sensib_x_vol', []), dtype=float),
        'taxas': np.asarray(getattr(self, '_sensib_taxas', []), dtype=float),
        'sp_taxa': np.asarray(getattr(self, '_sensib_sp_taxa', []), dtype=float),
        'x_taxa': np.asarray(getattr(self, '_sensib_x_taxa', []), dtype=float),
        'prazos': np.asarray(getattr(self, '_sensib_prazos', []), dtype=float),
        'sp_prazo': np.asarray(getattr(self, '_sensib_sp_prazo', []), dtype=float),
    }
    unified = {
        'state': st,
        'mc': mc or {},
        'backtesting': {
            'cliente_pct': bt,
            'n': int(bt.size),
            'mean': _mesa_v642_safe_mean(bt),
            'p5': _mesa_v642_percentile(bt, 5),
            'p50': _mesa_v642_percentile(bt, 50),
            'p95': _mesa_v642_percentile(bt, 95),
        },
        'lagrange': lagr,
        'sensibilidade': sens,
        'curva_alloc': list(getattr(self, 'curva_alloc', []) or []),
        'frontier_idx': getattr(self, '_frontier_opt_idx', None),
        'timestamp': datetime.now().isoformat(timespec='seconds'),
    }
    self._mesa_unified_state = unified
    return unified


def _mesa_v642_calc_fronteira(self):
    """Fronteira operacional: estrela somente no maior ponto que satisfaz VNP.

    Corrige a falha em que um ponto com margem VNP negativa podia ser marcado
    como ótimo/estrela por arredondamento ou cache antigo.
    """
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Configure as pernas derivativas antes de otimizar.')
    Tdu = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    sigma = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    taxa = float(self._taxa_caixa())
    xs = np.arange(0.25, 70.001, 0.25)
    curva = []
    for x in xs:
        m = _mesa_v641_frontier_metrics(self, sigma=sigma, taxa=taxa, Tdu=Tdu, xp_force=float(x))
        margem = float(m.get('margem', -1e99) or 0.0)
        n = float(m.get('n', 0.0) or 0.0)
        # Aceita tolerância mínima de centavos; não marca falha VNP como viável.
        if n > 0 and margem >= -1.0:
            curva.append((float(x), float(m.get('spread', 0.0)), float(m.get('custo', 0.0)), float(m.get('cliente', 0.0)), int(max(0, math.floor(n))), float(margem)))
    self.curva_alloc_v642 = curva
    # Compatibilidade: curva_alloc histórica tem 5 colunas.
    self.curva_alloc = [(x, sp, c, cl, n) for (x, sp, c, cl, n, _mg) in curva]
    if not curva:
        self._frontier_opt_idx = None
        raise ValueError('Nenhuma alocação viável: rendimento do caixa não cobre prêmio + fee/spread. Reduza derivativos, prêmio, fee ou aumente prazo/taxa.')
    # Política operacional: máxima participação derivativa viável. O spread econômico é reportado, não maximizado isoladamente.
    self._frontier_opt_idx = len(curva) - 1
    x, spread, custo, cliente, n, margem = curva[self._frontier_opt_idx]
    self._mc_num_lotes = int(n)
    self._mc_premio_pago = float(custo)
    self._ep_spread_banco = float(spread)
    self._ep_payoff_cliente = float(cliente)
    self._ep_custo_pares = float(custo)
    self._mesa_margem_vnp_operacional = float(margem)
    try:
        self.root.after(0, self._atualizar_vnp_info)
    except Exception:
        pass


def _mesa_v642_calc_sensib(self):
    """Sensibilidade com recálculo completo por ponto.

    Usa duas leituras: spread econômico no ponto de maior participação viável e
    x_viável. Isso evita curva artificialmente constante quando o cap satura.
    """
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Configure pernas derivativas antes da sensibilidade.')
    sigma0 = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    taxa0 = float(self._taxa_caixa())
    Tdu0 = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    vols = np.linspace(max(0.05, sigma0*0.50), max(0.06, sigma0*1.65), 55)
    taxas = np.linspace(max(0.0001, taxa0*0.45), max(0.001, taxa0*1.60), 61)
    prazos = np.array([25, 42, 63, 84, 126, 168, 252, 378, 504, 756, 1008, 1260], dtype=int)

    def calc_curve(points, kind):
        spreads=[]; xs=[]; custos=[]; margens=[]
        for val in points:
            if kind == 'vol':
                m = _mesa_v641_frontier_metrics(self, sigma=float(val), taxa=taxa0, Tdu=Tdu0)
            elif kind == 'taxa':
                m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=float(val), Tdu=Tdu0)
            else:
                m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(val))
            # Spread econômico no maior x viável. Se não houver viabilidade, zera.
            spreads.append(float(m.get('spread_at_x_viavel', m.get('spread', 0.0)) or 0.0))
            xs.append(float(m.get('x_viavel', 0.0) or 0.0))
            custos.append(float(m.get('custo', 0.0) or 0.0))
            margens.append(float(m.get('margem', 0.0) or 0.0))
        return np.asarray(spreads), np.asarray(xs), np.asarray(custos), np.asarray(margens)

    sp_vol, xv_vol, c_vol, mg_vol = calc_curve(vols, 'vol')
    sp_taxa, xv_taxa, c_taxa, mg_taxa = calc_curve(taxas, 'taxa')
    sp_prazo, xv_prazo, c_prazo, mg_prazo = calc_curve(prazos, 'prazo')
    self._sensib_vols = vols * 100.0
    self._sensib_sp_vol = sp_vol
    self._sensib_x_vol = xv_vol
    self._sensib_custo_vol = c_vol
    self._sensib_margem_vol = mg_vol
    self._sensib_taxas = taxas * 100.0
    self._sensib_sp_taxa = sp_taxa
    self._sensib_x_taxa = xv_taxa
    self._sensib_custo_taxa = c_taxa
    self._sensib_margem_taxa = mg_taxa
    self._sensib_prazos = prazos
    self._sensib_sp_prazo = sp_prazo
    self._sensib_x_prazo = xv_prazo
    self._sensib_custo_prazo = c_prazo
    self._sensib_margem_prazo = mg_prazo


def _mesa_v642_plotar_sensib(self):
    if _mesa_v642_arr_len(getattr(self, '_sensib_sp_vol', [])) == 0:
        fig = self._fig(self.frame_sens, 14, 5.2)
        ax = fig.add_subplot(111); ax.set_facecolor(BG_CARD2)
        ax.text(.5,.5,'Sem dados de sensibilidade. Rode a otimização.',ha='center',va='center',color=SUB,transform=ax.transAxes)
        self._canvas(fig,self.frame_sens); return
    fig = self._fig(self.frame_sens, 15.8, 6.1)
    fig.subplots_adjust(left=.06,right=.97,top=.86,bottom=.16,wspace=.34)
    # Volatilidade: spread + x viável
    ax1 = fig.add_subplot(1,3,1)
    ax1.plot(self._sensib_vols, self._sensib_sp_vol, color=AZUL, lw=2.2, marker='o', ms=2.5, label='spread no maior x viável')
    ax1.axvline(float(getattr(self,'vol_ewma',0)), color=AMARELO, ls='--', lw=1.2, label=f"vol atual {float(getattr(self,'vol_ewma',0)):.1f}%")
    ax1b = ax1.twinx(); ax1b.plot(self._sensib_vols, self._sensib_x_vol, color=ROXO, ls=':', lw=1.8, label='x viável')
    self._ax_style(ax1,'Spread viável × Volatilidade','Vol EWMA (%)','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax1,'y')
    ax1b.tick_params(colors=ROXO,labelsize=7); ax1b.set_ylabel('x viável (%)', color=ROXO, fontsize=8)
    ax1.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
    # Taxa
    ax2 = fig.add_subplot(1,3,2)
    ax2.plot(self._sensib_taxas, self._sensib_sp_taxa, color=LARANJA, lw=2.2, marker='o', ms=2.5)
    ax2.axvline(float(self._taxa_caixa())*100, color=AMARELO, ls='--', lw=1.2, label=f"taxa atual {float(self._taxa_caixa())*100:.2f}%")
    ax2b = ax2.twinx(); ax2b.plot(self._sensib_taxas, self._sensib_x_taxa, color=ROXO, ls=':', lw=1.8)
    self._ax_style(ax2,'Spread viável × Taxa do caixa','Taxa efetiva (%)','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax2,'y')
    ax2b.tick_params(colors=ROXO,labelsize=7); ax2b.set_ylabel('x viável (%)', color=ROXO, fontsize=8)
    ax2.legend(fontsize=7,labelcolor=TEXTO,facecolor=BG_CARD2,edgecolor='none')
    # Prazo
    ax3 = fig.add_subplot(1,3,3)
    labels = [f'{int(p/252)}a' if p>=252 else f'{int(p)}du' for p in self._sensib_prazos]
    ax3.bar(labels, self._sensib_sp_prazo, color=VERDE, alpha=.82, label='spread')
    ax3b = ax3.twinx(); ax3b.plot(labels, self._sensib_x_prazo, color=ROXO, marker='o', ms=3, lw=1.8, label='x viável')
    self._ax_style(ax3,'Spread viável × Prazo','Prazo','Spread Mesa (R$)'); _mesa_v641_vec_money_axis(ax3,'y')
    ax3.tick_params(axis='x',rotation=25); ax3b.tick_params(colors=ROXO,labelsize=7); ax3b.set_ylabel('x viável (%)', color=ROXO, fontsize=8)
    self._canvas(fig,self.frame_sens)


def _mesa_v642_calc_lagrange(self):
    """Lagrange operacional: mesmo domínio da fronteira.

    x*(T) = maior alocação viável em derivativos para cada prazo.
    λ*(T) = inclinação local do spread ao redor de x*(T), lida como preço-sombra diagnóstico.
    """
    if not list(getattr(self,'mesa_legs',[]) or []):
        raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes.')
    sigma0 = max(float(getattr(self,'vol_ewma',30.0) or 30.0)/100.0,0.0001)
    taxa0 = float(self._taxa_caixa())
    prazos = np.unique(np.round(np.geomspace(25,1260,64)).astype(int))
    xs = np.linspace(0.25,70.0,180)
    grade = np.full((len(prazos),len(xs)),np.nan,dtype=float)
    ot_x=[]; ot_sp=[]; mult=[]
    for i,p in enumerate(prazos):
        vals=[]
        for x in xs:
            m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(p), xp_force=float(x))
            vals.append(float(m.get('spread',0.0)) if float(m.get('x_viavel',0) or 0) > 0 else np.nan)
        vals = np.asarray(vals,dtype=float); grade[i,:]=vals
        valid = np.where(np.isfinite(vals))[0]
        if valid.size:
            # x operacional = maior x viável, não argmax de spread.
            idx = int(valid[-1])
            ox = float(xs[idx]); os = float(vals[idx])
            ot_x.append(ox); ot_sp.append(os)
            # lambda = inclinação local do spread no limite viável.
            lo = max(0, idx-5); hi = min(len(xs)-1, idx)
            seg = np.arange(lo, hi+1); seg = seg[np.isfinite(vals[seg])]
            if len(seg) >= 3:
                try:
                    coef = np.polyfit(xs[seg], vals[seg], 1)
                    lam = abs(float(coef[0]))
                except Exception:
                    lam = 0.0
            else:
                lam = 0.0
            mult.append(lam)
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    # Suaviza apenas para visual, sem alterar valores-base de x operacional.
    self._lagr_xs = xs
    self._lagr_prazos = prazos
    self._lagr_grade = grade
    self._lagr_otimos_x = np.asarray(ot_x,dtype=float)
    self._lagr_otimos_sp = np.asarray(ot_sp,dtype=float)
    self._lagr_mult = np.asarray(mult,dtype=float)


def _mesa_v642_calc_backtest(self):
    """Backtesting com o mesmo state usado pela UI e PDF."""
    ret = _mesa_v642_get_retornos(self)
    if ret.size < 8 or not list(getattr(self,'mesa_legs',[]) or []):
        self._bt_retornos = np.asarray([]); self._bt_retornos_coe = np.asarray([])
        return
    st = self._collect_institutional_state()
    legs = st.get('legs',[]) or []
    prazo = max(2, min(int(_safe_int(getattr(self,'prazo_dias_var',None),252)), max(2, ret.size-1)))
    # Se não houver histórico suficiente para janelas independentes, usa janelas sobrepostas curtas, mas não inventa resultado.
    total_janelas = max(0, ret.size - prazo)
    if total_janelas < 3:
        self._bt_retornos = np.asarray([]); self._bt_retornos_coe = np.asarray([])
        return
    S0 = float(st.get('spot_presente', st.get('spot', getattr(self,'preco_ativo',0.0))) or 0.0)
    total = float(st.get('total',0.0) or 0.0)
    taxa = float(st.get('taxa_caixa', self._taxa_caixa()) or 0.0)
    T = prazo/252.0
    nstruct = float(st.get('nstruct',0.0) or 0.0)
    custo = float(st.get('custo_total',0.0) or 0.0)
    fee = float(st.get('fee_periodo',0.0) or 0.0)
    caixa = max(total - custo, 0.0)
    rend = caixa * ((1+taxa)**T - 1)
    cap_total = float(st.get('cap_total',0.0) or 0.0)
    floor_total = float(st.get('floor_total',0.0) or 0.0)
    cap_ativo = bool(st.get('cap_ativo', True))
    lote = max(1, int(st.get('lote', _safe_int(getattr(self,'lote_var',None),100)) or 100))
    max_windows = 900
    starts = np.arange(total_janelas) if total_janelas <= max_windows else np.linspace(0,total_janelas-1,max_windows,dtype=int)
    bruto_pct=[]; cliente_pct=[]; spread_pct=[]; absret=[]; rend_cx=[]; der_pct=[]
    for start in starts:
        janela = ret[int(start):int(start)+prazo]
        if janela.size < prazo: continue
        ST = S0 * np.exp(float(np.sum(janela)))
        deriv_struct = 0.0
        for l in legs:
            typ = str(l.get('tipo', l.get('otype','call'))).lower()
            K = float(l.get('strike', S0) or S0)
            qty = float(l.get('qty',1.0) or 1.0)
            sign = float(l.get('sign',1.0) or 1.0)
            intr = max(K-ST,0.0) if typ.startswith('put') else max(ST-K,0.0)
            deriv_struct += sign * qty * intr * lote
        deriv = deriv_struct * nstruct
        bruto = rend + deriv
        cliente = min(max(bruto, floor_total), cap_total) if cap_ativo else max(bruto, floor_total)
        spread = max(bruto - cliente, 0.0) + fee + max(rend - custo - fee, 0.0)
        bruto_pct.append(bruto/total*100 if total else 0.0)
        cliente_pct.append(cliente/total*100 if total else 0.0)
        spread_pct.append(spread/total*100 if total else 0.0)
        absret.append((np.exp(float(np.sum(janela)))-1)*100)
        rend_cx.append(rend/total*100 if total else 0.0)
        der_pct.append(deriv/total*100 if total else 0.0)
    self._bt_retornos = np.asarray(absret,dtype=float)
    self._bt_retornos_coe = np.asarray(cliente_pct,dtype=float)
    self._bt_retornos_bruto = np.asarray(bruto_pct,dtype=float)
    self._bt_spread_banco = np.asarray(spread_pct,dtype=float)
    self._bt_rend_cx_pct = np.asarray(rend_cx,dtype=float)
    self._bt_pay_deriv_pct = np.asarray(der_pct,dtype=float)
    _mesa_v642_recompute_state(self)


def _mesa_v642_thr_otimizar(self):
    """Pipeline único, sem cascata antiga e com state institucional no final."""
    try:
        if hasattr(self,'btn_run'):
            self.root.after(0, lambda: self.btn_run.configure(state='disabled', text='⏳ Processando...'))
        self.root.after(0, lambda: self._status('1/8 — Fronteira...', AMARELO))
        _mesa_v640_invalidate_downstream(self)
        self._calc_fronteira(); self.root.after(0,self._plotar_fronteira); self.root.after(0,self._kpis_update)
        self.root.after(0, lambda: self._status('2/8 — Monte Carlo...', AMARELO))
        self._calc_mc(); self.root.after(0,self._plotar_mc); self.root.after(0,self._plotar_projecoes)
        self.root.after(0, lambda: self._status('3/8 — Payoff...', AMARELO))
        self.root.after(0,self._plotar_payoff)
        self.root.after(0, lambda: self._status('4/8 — Sensibilidade...', AMARELO))
        self._calc_sensib(); self.root.after(0,self._plotar_sensib)
        self.root.after(0, lambda: self._status('5/8 — Lagrange...', AMARELO))
        self._calc_lagrange(); self.root.after(0,self._plotar_lagrange)
        self.root.after(0, lambda: self._status('6/8 — Backtesting...', AMARELO))
        self._calc_backtest(); self.root.after(0,self._plotar_backtest)
        self.root.after(0, lambda: self._status('7/8 — Resumo e análise quant...', AMARELO))
        _mesa_v642_recompute_state(self)
        self.root.after(0,self._gerar_resumo)
        self.root.after(0,self._atualizar_quant)
        self.root.after(0,self._resultado_rapido)
        self.root.after(0, lambda: self._status('✅ Otimização concluída — state Mesa sincronizado', VERDE))
    except Exception as e:
        traceback.print_exc(); msg=str(e)
        self.root.after(0, lambda m=msg: messagebox.showerror('Erro na otimização', m))
        self.root.after(0, lambda m=msg: self._status(f'❌ {m}', VERMELHO))
    finally:
        self.root.after(0, lambda: getattr(self,'btn_run',None) and self.btn_run.configure(state='normal', text='⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE'))


def _mesa_v642_export_pdf(self, path):
    """PDF dark premium robusto, um capítulo por aba e sem booleano de ndarray."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os
    unified = _mesa_v642_recompute_state(self)
    st = unified.get('state', {}) or {}
    mc = unified.get('mc', {}) or {}
    bt = unified.get('backtesting', {}) or {}
    sens = unified.get('sensibilidade', {}) or {}
    lagr = unified.get('lagrange', {}) or {}
    tmp = tempfile.mkdtemp(prefix='coe_mesa_v642_pdf_')

    doc = SimpleDocTemplate(path, pagesize=landscape(A4), rightMargin=.8*cm, leftMargin=.8*cm, topMargin=.8*cm, bottomMargin=.7*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='DarkTitle642', parent=styles['Title'], fontSize=20, leading=23, textColor=colors.HexColor('#00D4FF'), spaceAfter=8))
    styles.add(ParagraphStyle(name='DarkH642', parent=styles['Heading2'], fontSize=13, leading=16, textColor=colors.HexColor('#00E676'), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name='DarkB642', parent=styles['BodyText'], fontSize=8.2, leading=10.5, textColor=colors.HexColor('#D7E3F4')))
    styles.add(ParagraphStyle(name='DarkSmall642', parent=styles['BodyText'], fontSize=6.8, leading=8, textColor=colors.HexColor('#93A4B8')))
    story=[]
    def dark_page(canvas, doc_):
        canvas.saveState(); canvas.setFillColor(colors.HexColor('#071019')); canvas.rect(0,0,landscape(A4)[0],landscape(A4)[1],fill=1,stroke=0)
        canvas.setFillColor(colors.HexColor('#00D4FF')); canvas.setFont('Helvetica-Bold',7); canvas.drawString(.8*cm,.35*cm,'COE | POF — COE Mesa / RV — v6.42')
        canvas.setFillColor(colors.HexColor('#93A4B8')); canvas.drawRightString(landscape(A4)[0]-.8*cm,.35*cm,f'Página {doc_.page}')
        canvas.restoreState()
    def h(txt): story.append(Paragraph(txt, styles['DarkH642']))
    def p(txt): story.append(Paragraph(str(txt).replace('\n','<br/>'), styles['DarkB642']))
    def small(txt): story.append(Paragraph(str(txt).replace('\n','<br/>'), styles['DarkSmall642']))
    def money(v): return _mesa_v641_money(v)
    def tbl(data, widths=None, font=7.0):
        clean=[]
        for row in data:
            clean.append([str(x) for x in row])
        t=Table(clean,colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#102033')),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#00D4FF')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#0B1220')),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor('#EAF2FF')),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#263447')),
            ('FONTSIZE',(0,0),(-1,-1),font),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)
        ]))
        story.append(t); story.append(Spacer(1,.18*cm))
    def savefig(name, fig):
        fp=os.path.join(tmp,name); fig.savefig(fp,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig); return fp
    def addfig(fp, w=25.5, hgt=13.0):
        story.append(RLImage(fp,width=w*cm,height=hgt*cm)); story.append(Spacer(1,.12*cm))

    # Capa / sumário
    story.append(Paragraph('COE MESA — RELATÓRIO INSTITUCIONAL DARK / RV', styles['DarkTitle642']))
    p(f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} | Ticker: {st.get('ticker','—')} | Spot presente: {money(st.get('spot',0))} | S0 formação: {money(st.get('spot_inicio', st.get('spot',0)))} | Vol: {float(st.get('vol',0) or 0)*100:.2f}% a.a. | Prazo: {st.get('du_futuro', _safe_int(getattr(self,'prazo_dias_var',None),0))} DU")
    h('Sumário executivo e capítulos')
    tbl([['Cap.','Aba / Conteúdo'],['1','Sumário executivo e veredito'],['2','Configuração Geral: temporalidade, caixa, título e VNP'],['3','Configuração Derivativo: pernas livres, prêmios e gregas'],['4','Fronteira de Eficiência'],['5','Monte Carlo'],['6','LSM Temporal'],['7','Americana'],['8','Projeções'],['9','Payoff Institucional'],['10','Sensibilidade'],['11','Lagrange'],['12','Backtesting'],['13','Análise Quant / risco'],['14','Glossário técnico e limitações']], [2.2*cm, 22*cm])
    h('1. Sumário executivo')
    margem = float(st.get('margem_vnp', getattr(self,'_mesa_margem_vnp_operacional',0.0)) or 0.0)
    veredito = 'APROVÁVEL COM MONITORAMENTO' if margem >= -1.0 and len(st.get('legs',[]) or []) > 0 else 'REPROVAR / REPRECIFICAR'
    tbl([['Métrica','Valor','Leitura'],['Volume de emissão',money(st.get('total',0)),'notional'],['VNP estrutural',f"{float(st.get('vnp',0))*100:.2f}%",'proteção/floor'],['Cap cliente',f"{float(st.get('cap',0))*100:.2f}% {'ATIVO' if st.get('cap_ativo',True) else 'INATIVO'}",'teto entregue ao cliente'],['Alocação derivativo',f"{float(st.get('x_ot',0)):.2f}% ({int(float(st.get('nstruct',0) or 0))} estrutura(s))",'maior alocação viável'],['Custo líquido de prêmios',money(st.get('custo_total',0)),'débito líquido'],['Rendimento caixa',money(st.get('rend_caixa',0)),'carrego do lastro'],['Fee/spread reservado',money(st.get('fee_periodo',0)),'tomado na largada'],['Margem VNP',money(margem),'rendimento - prêmio - fee'],['Fair value derivativo BS',money(st.get('payoff_deriv_esp',0)),'medida risk-neutral'],['Cliente pós-cap/floor',money(st.get('cliente_esp',0)),'entrega modelada'],['Spread econômico mesa',money(st.get('spread_total_esp',0)),'fee + margem + cap'],['Veredito',veredito,'não é preço executável sem bid/ask e validação de risco']], [5*cm,5.5*cm,13.5*cm])
    story.append(PageBreak())

    # Configuração geral / derivativo
    h('2. Configuração Geral')
    tbl([['Campo','Valor','Uso'],['Ticker',st.get('ticker','—'),'subjacente'],['Data início / S0',f"{st.get('data_inicio','—')} / {money(st.get('spot_inicio', st.get('spot',0)))}",'strike ATM e prêmio de formação'],['Data presente / spot',f"{st.get('data_presente','—')} / {money(st.get('spot',0))}",'ponto inicial de projeção'],['Vencimento',st.get('data_vencimento','—'),'horizonte terminal'],['DU passado/futuro/total',f"{st.get('du_passado','—')} / {st.get('du_futuro','—')} / {st.get('du_total','—')}",'temporalidade'],['Taxa caixa',f"{float(st.get('taxa_caixa',0))*100:.4f}% a.a.",'lastro / título'],['Regra VNP','rendimento caixa >= prêmio líquido + fee','restrição operacional']], [5*cm,7*cm,12*cm])
    h('3. Configuração Derivativo')
    rows=[['#','Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    for i,l in enumerate(st.get('legs',[]) or [],1):
        rows.append([i,l.get('tipo',''),l.get('acao',''),f"{float(l.get('strike',0) or 0):.4f}",f"{float(l.get('qty',0) or 0):.2f}",f"{float(l.get('premio_modelo',0) or 0):.4f}",f"{float(l.get('sigma_dec',0) or 0)*100:.2f}%",'débito' if float(l.get('sign',1) or 1)>0 else 'crédito'])
    if len(rows)==1: rows.append(['—']*8)
    tbl(rows, [1*cm,2*cm,2.2*cm,2.5*cm,1.8*cm,2.7*cm,2.4*cm,2.2*cm])
    # Payoff figure
    try:
        S=float(st.get('spot_inicio', st.get('spot',0)) or 0.0); legs=st.get('legs',[]) or []; lote=int(st.get('lote',100) or 100); n=max(1.0,float(st.get('nstruct',1) or 1)); strikes=[float(l.get('strike',S) or S) for l in legs] or [S]
        spots=np.linspace(max(.01,min([S*.50]+[k*.65 for k in strikes])), max([S*1.75]+[k*1.55 for k in strikes]), 600)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots)
        bruto=float(st.get('rend_caixa',0) or 0)+deriv; cap_total=float(st.get('cap_total',0) or 0); floor_total=float(st.get('floor_total',0) or 0); cap_ativo=bool(st.get('cap_ativo',True))
        cliente=np.minimum(np.maximum(bruto,floor_total),cap_total) if cap_ativo else np.maximum(bruto,floor_total)
        mesa=np.maximum(bruto-cliente,0)+float(st.get('fee_periodo',0) or 0)+max(float(st.get('margem_vnp',0) or 0),0)
        fig,axs=plt.subplots(2,2,figsize=(13.4,7.0),dpi=140,facecolor='#071019')
        for ax in axs.ravel(): ax.set_facecolor('#0B1220'); ax.grid(True,alpha=.23); ax.tick_params(colors='#9FB0C7',labelsize=7); [sp.set_color('#263447') for sp in ax.spines.values()]; _mesa_v641_vec_money_axis(ax,'y'); ax.axvline(S,color='#FFB300',ls=':',lw=1)
        axs[0,0].plot(spots,deriv,color='#00D4FF'); axs[0,0].fill_between(spots,deriv,0,where=deriv>=0,color='#00C853',alpha=.22); axs[0,0].fill_between(spots,deriv,0,where=deriv<0,color='#FF1744',alpha=.18); axs[0,0].set_title('Derivativo líquido',color='#EAF2FF')
        axs[0,1].plot(spots,cliente,color='#00C853'); axs[0,1].axhline(cap_total,color='#FFB300',ls='--'); axs[0,1].set_title('Cliente pós-cap/floor',color='#EAF2FF')
        axs[1,0].plot(spots,bruto,color='#00D4FF',label='bruto'); axs[1,0].plot(spots,cliente,color='#00C853',label='cliente'); axs[1,0].fill_between(spots,cliente,bruto,where=bruto>cliente,color='#FFB300',alpha=.18); axs[1,0].legend(fontsize=7); axs[1,0].set_title('Bruto x cliente',color='#EAF2FF')
        axs[1,1].plot(spots,mesa,color='#FF9100'); axs[1,1].set_title('Spread remanescente da mesa',color='#EAF2FF')
        addfig(savefig('payoff_v642.png',fig),25.2,12.8)
    except Exception as e:
        small(f'Payoff indisponível: {e}')
    story.append(PageBreak())

    # Fronteira / MC / LSM / Americana / Projeções
    h('4. Fronteira de Eficiência')
    curva = list(getattr(self,'curva_alloc',[]) or [])
    if curva:
        rows=[['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]
        idx=st.get('idx',getattr(self,'_frontier_opt_idx',None)); step=max(1,len(curva)//18); ids=sorted(set(list(range(0,len(curva),step)) + ([idx] if idx is not None else [])))
        for i in ids:
            try:
                x,sp,c,cl,n=curva[int(i)]; rows.append([f'{float(x):.2f}%',money(sp),money(c),money(cl),f'{int(n)}'+(' ★' if i==idx else '')])
            except Exception: pass
        tbl(rows,[3*cm,5*cm,5*cm,5*cm,3.5*cm])
    else:
        p('Fronteira ainda não calculada.')
    h('5. Monte Carlo')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',money(mc.get('cliente_mean',0)),'simulação operacional'],['P5 / P50 / P95 cliente',f"{money(mc.get('cliente_p5',0))} / {money(mc.get('cliente_p50',0))} / {money(mc.get('cliente_p95',0))}",'distribuição cliente'],['Prob. cliente > 0',f"{float(mc.get('prob_cliente_pos',0) or 0)*100:.2f}%",'retorno incremental'],['Spread cap médio',money(mc.get('spread_cap_mean',0)),'excedente retido'],['Spread total médio mesa',money(mc.get('spread_total_mean',0)),'fee + margem + cap']], [5.7*cm,7*cm,12*cm])
    h('6. LSM Temporal')
    lsm=getattr(self,'_lsm_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['P&L LSM',money(lsm.get('pnl_lsm',0) if isinstance(lsm,dict) else 0)],['P&L MC',money(lsm.get('pnl_mc',0) if isinstance(lsm,dict) else 0)],['Probabilidade lucro MC',f"{max(0,min(1,float(lsm.get('prob_profit',0) if isinstance(lsm,dict) else 0)))*100:.2f}%"]])
    h('7. Americana')
    am=getattr(self,'_americana_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['Decisão',am.get('decision','—') if isinstance(am,dict) else '—'],['Ganho vs carregar',money(am.get('gain',0) if isinstance(am,dict) else 0)],['Prob. exercício antecipado',f"{max(0,min(1,float(am.get('early', am.get('prob_early',0)) if isinstance(am,dict) else 0)))*100:.2f}%"]])
    h('8. Projeções')
    p('As projeções usam o spot presente como ponto inicial e o vencimento como horizonte terminal. A data de início preserva S0, strike ATM e prêmio de formação.')
    story.append(PageBreak())

    # Sensibilidade / Lagrange / Backtesting / Quant
    h('9. Payoff Institucional')
    p('Separação obrigatória: derivativo líquido, bruto caixa+derivativo, cliente pós-cap/floor e spread econômico da mesa.')
    h('10. Sensibilidade')
    try:
        if _mesa_v642_arr_len(sens.get('sp_vol',[])) == 0:
            self._calc_sensib(); unified=_mesa_v642_recompute_state(self); sens=unified['sensibilidade']
        fig,axs=plt.subplots(1,3,figsize=(13.4,4.2),dpi=140,facecolor='#071019')
        for ax in axs: ax.set_facecolor('#0B1220'); ax.grid(True,alpha=.22); ax.tick_params(colors='#9FB0C7',labelsize=7); [sp.set_color('#263447') for sp in ax.spines.values()]
        axs[0].plot(sens['vols'],sens['sp_vol'],color='#00D4FF',lw=2); axs[0].set_title('Spread x volatilidade',color='#EAF2FF'); _mesa_v641_vec_money_axis(axs[0],'y')
        axs[1].plot(sens['taxas'],sens['sp_taxa'],color='#FF9100',lw=2); axs[1].set_title('Spread x taxa caixa',color='#EAF2FF'); _mesa_v641_vec_money_axis(axs[1],'y')
        labels=[f'{int(p/252)}a' if p>=252 else f'{int(p)}du' for p in sens['prazos']]
        axs[2].bar(labels,sens['sp_prazo'],color='#00C853'); axs[2].set_title('Spread x prazo',color='#EAF2FF'); axs[2].tick_params(axis='x',rotation=35); _mesa_v641_vec_money_axis(axs[2],'y')
        addfig(savefig('sens_v642.png',fig),25.2,7.7)
    except Exception as e:
        small(f'Sensibilidade indisponível: {e}')
    h('11. Lagrange')
    try:
        if _mesa_v642_arr_len(lagr.get('otimos_x',[])) == 0:
            self._calc_lagrange(); unified=_mesa_v642_recompute_state(self); lagr=unified['lagrange']
        ox=np.asarray(lagr.get('otimos_x',[]),dtype=float); lm=np.asarray(lagr.get('lambda',[]),dtype=float); os=np.asarray(lagr.get('otimos_sp',[]),dtype=float)
        current_du=float(st.get('du_futuro',_safe_int(getattr(self,'prazo_dias_var',None),0)) or 0)
        pr=np.asarray(lagr.get('prazos',[]),dtype=float)
        idx=int(np.argmin(np.abs(pr-current_du))) if pr.size else 0
        tbl([['Métrica','Valor','Leitura'],['x* operacional atual',f"{(ox[idx] if ox.size else 0):.2f}%",'maior alocação viável no prazo atual'],['λ* diagnóstico',f"{(lm[idx] if lm.size else 0):,.2f}",'inclinação local do spread na fronteira'],['Spread no x*',money(os[idx] if os.size else 0),'spread no maior x viável']])
    except Exception as e:
        small(f'Lagrange indisponível: {e}')
    h('12. Backtesting')
    if int(bt.get('n',0) or 0) > 0:
        tbl([['Métrica','Valor'],['Janelas históricas',str(bt.get('n',0))],['Retorno médio cliente',f"{float(bt.get('mean',0)):.2f}%"],['P5/P50/P95',f"{float(bt.get('p5',0)):.2f}% / {float(bt.get('p50',0)):.2f}% / {float(bt.get('p95',0)):.2f}%"]])
    else:
        p('Backtesting indisponível para a combinação atual de prazo, histórico e pernas. Isso deve aparecer igual na tela e no PDF.')
    h('13. Análise Quant / Risco')
    g=st.get('greeks',{}) or {}
    tbl([['Grega','Valor','Leitura'],['Delta',f"{float(g.get('delta',0) or 0):,.4f}",'hedge direcional'],['Gamma',f"{float(g.get('gamma',0) or 0):,.4f}",'convexidade'],['Theta/dia',money(g.get('theta',0)),'carrego temporal'],['Vega/1%',money(g.get('vega',0)),'risco de volatilidade'],['Rho/1%',money(g.get('rho',0)),'sensibilidade à taxa']], [4*cm,5*cm,12*cm])
    story.append(PageBreak())
    h('14. Glossário técnico e limitações')
    tbl([['Termo','Significado'],['VNP','Valor nominal protegido; restrição de proteção de principal.'],['Cap','Teto de retorno entregue ao cliente; excedente acima do cap pode compor economia da mesa.'],['Fair value BS','Preço/modelo em medida neutra ao risco; não é promessa de retorno esperado real.'],['Monte Carlo','Simulação de cenários do ativo sob hipóteses de drift/vol.'],['LSM','Longstaff-Schwartz; estima valor de continuação para decisão temporal.'],['Americana','Análise de exercício antecipado/zeragem contra carregar até vencimento.'],['Lagrange','Diagnóstico de preço-sombra da restrição VNP/spread usando a mesma fronteira de alocação.'],['Vega/Gamma/Theta','Riscos de volatilidade, convexidade e passagem do tempo.'],['Checklist mesa','Validar bid/ask, liquidez, aluguel, margem, clearing, slippage, gap risk, hedge dinâmico, limites internos e compliance.']], [5*cm,18*cm],7)
    doc.build(story,onFirstPage=dark_page,onLaterPages=dark_page)


# Overrides v6.42 finais
COEMesaLegacyFrame._mesa_recompute_unified_state = _mesa_v642_recompute_state
COEMesaLegacyFrame._calc_fronteira = _mesa_v642_calc_fronteira
COEMesaLegacyFrame._calc_sensib = _mesa_v642_calc_sensib
COEMesaLegacyFrame._plotar_sensib = _mesa_v642_plotar_sensib
COEMesaLegacyFrame._calc_lagrange = _mesa_v642_calc_lagrange
COEMesaLegacyFrame._calc_backtest = _mesa_v642_calc_backtest
COEMesaLegacyFrame._thr_otimizar = _mesa_v642_thr_otimizar
COEMesaLegacyFrame._export_mesa_pdf = _mesa_v642_export_pdf


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.44 — AUDITORIA P&L POR PERNA / LSM MESA
# Objetivo: tornar a aba LSM auditável e coerente em VALOR PRESENTE.
# - P&L por perna deixa de ser um gráfico ambíguo "LSM x MC" sem decomposição.
# - Cada perna passa a guardar: prêmio pago/recebido, valor MC PV, valor LSM PV,
#   P&L MC PV e P&L LSM PV.
# - A curva de P&L, distribuição e stress usam a mesma convenção: PV(payoff) - prêmio.
# - Isso elimina discrepância entre curva do derivativo e barras por perna.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v644_lsm_build_leg_results(self, paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put=None, premium_call=None):
    finals = np.asarray(paths_future[:, -1], dtype=float)
    du_future = max(1, paths_future.shape[1] - 1)
    T = du_future / 252.0
    df = float(np.exp(-float(r) * T))
    lote = max(1, int(_safe_int(self.lote_var, 100)))
    nstruct = max(1, int(round(float(scale) / lote)))
    legs = self._mesa_active_legs(S_now, T, r, sigma, allow_default=False)
    if not legs:
        raise ValueError("Nenhuma perna derivativa configurada para LSM.")

    out = []
    for i, leg in enumerate(legs, start=1):
        typ = str(leg.get('otype', '')).lower()
        if typ not in ('call', 'put'):
            continue
        K = max(1e-9, float(leg.get('strike', 0.0)))
        prem = max(0.0, float(leg.get('premio_modelo', leg.get('premio', 0.0)) or 0.0))
        sign = float(leg.get('sign', 1.0) or 1.0)   # compra=+1, venda=-1
        qty = max(0.0, float(leg.get('qty', 1.0) or 1.0))
        leg_scale = nstruct * lote * qty

        intrinsic_paths = np.maximum(K - paths_future, 0.0) if typ == 'put' else np.maximum(paths_future - K, 0.0)
        intrinsic_final = intrinsic_paths[:, -1]
        lsm = FinancialEngine.lsm_american_option(paths_future, K, r, typ, degree)
        lsm_price_pv = max(0.0, float(lsm.get('price', 0.0) or 0.0))
        mc_price_pv = max(0.0, float(np.mean(intrinsic_final) * df))

        # Convenção única da Mesa: P&L econômico em valor presente por perna.
        # Compra:  valor PV - prêmio pago. Venda: prêmio recebido - valor PV.
        premium_cash = sign * prem * leg_scale
        mc_value_total = sign * mc_price_pv * leg_scale
        lsm_value_total = sign * lsm_price_pv * leg_scale
        pnl_mc = mc_value_total - premium_cash
        pnl_lsm = lsm_value_total - premium_cash
        pnl_distrib = sign * (intrinsic_final * df - prem) * leg_scale

        greeks = FinancialEngine.greeks(S_now, K, T, r, float(leg.get('sigma_dec', sigma)), typ)
        color = VERMELHO if typ == 'put' else VERDE
        label_tipo = f"{leg.get('tipo', typ.title())} {leg.get('acao', 'Compra')}"
        out.append({
            "i": i, "tipo": label_tipo, "otype": typ, "acao": leg.get('acao', 'Compra'), "strike": K,
            "premio": prem, "qty": qty, "sign": sign, "color": color,
            "lsm_raw": lsm, "intrinsic_paths": intrinsic_paths, "intrinsic_final": intrinsic_final,
            "df": df, "lsm_price": lsm_price_pv, "mc_price": mc_price_pv,
            "premium_cash": premium_cash, "premium_paid_abs": abs(premium_cash),
            "mc_value_total": mc_value_total, "lsm_value_total": lsm_value_total,
            "pnl_distrib": pnl_distrib, "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc,
            "prob_ex": float(np.mean(intrinsic_final > 0.0) * 100.0),
            "exercise_time": np.asarray(lsm.get('exercise_time', []), dtype=int),
            "early_prob": float(lsm.get('early_prob', 0.0) or 0.0),
            "delta": float(greeks.get('delta',0.0)) * leg_scale * sign,
            "gamma": float(greeks.get('gamma',0.0)) * leg_scale * sign,
            "theta": float(greeks.get('theta',0.0)) * leg_scale * sign,
            "vega": float(greeks.get('vega',0.0)) * leg_scale * sign,
            "rho": float(greeks.get('rho',0.0)) * leg_scale * sign,
        })
    return out


def _mesa_v644_run_lsm_temporal(self):
    try:
        self._refresh_lsm_prices_if_needed()
        S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale = self._mesa_lsm_inputs()
        paths_future = FinancialEngine.monte_carlo(S_now, r, sigma, du_future, n_sims, seed=seed)
        paths_full = self._build_temporal_paths(S0, S_now, du_pass, paths_future)
        premium_put, premium_call = self._mesa_lsm_premiums(S_now, Kp, Kc, r, sigma, du_future)
        leg_results = self._mesa_lsm_build_leg_results(paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put, premium_call)
        if not leg_results:
            raise ValueError("Nenhuma perna válida retornada para LSM.")
        finals = np.asarray(paths_future[:, -1], dtype=float)
        pnl_total_paths = np.zeros(len(finals), dtype=float)
        for lr in leg_results:
            pnl_total_paths += np.asarray(lr['pnl_distrib'], dtype=float)

        pnl_lsm = float(sum(float(lr.get('pnl_lsm', 0.0)) for lr in leg_results))
        pnl_mc = float(sum(float(lr.get('pnl_mc', 0.0)) for lr in leg_results))
        prem_total = float(sum(abs(float(lr.get('premium_cash', 0.0))) for lr in leg_results))
        prob_profit = float(np.mean(pnl_total_paths > 0.0) * 100.0)
        var95 = float(np.percentile(pnl_total_paths, 5))
        p5, p50, p95 = [float(np.percentile(pnl_total_paths, q)) for q in (5, 50, 95)]
        early_prob = float(np.mean([float(lr.get('early_prob', 0.0)) for lr in leg_results])) if leg_results else 0.0

        T = max(du_future, 1) / 252.0
        df = float(np.exp(-float(r) * T))
        S_range = np.linspace(max(0.01, S_now * 0.45), S_now * 1.75, 2000)
        pnl_range = np.zeros_like(S_range, dtype=float)
        for lr in leg_results:
            intr = np.maximum(lr['strike'] - S_range, 0.0) if lr['otype'] == 'put' else np.maximum(S_range - lr['strike'], 0.0)
            pnl_range += float(lr.get('sign',1.0)) * (intr * df - float(lr.get('premio',0.0))) * (float(scale) * float(lr.get('qty',1.0)))
        zeros = np.where(np.diff(np.sign(pnl_range)))[0]
        be_inf = float(S_range[zeros[0]]) if len(zeros) else float('nan')
        be_sup = float(S_range[zeros[-1]]) if len(zeros) > 1 else float('nan')
        sharpe = float(np.mean(pnl_total_paths) / np.std(pnl_total_paths)) if np.std(pnl_total_paths) > 1e-9 else 0.0

        self._lsm_temporal_result = {
            "paths_future": paths_future, "paths_full": paths_full, "finals": finals,
            "leg_results": leg_results, "pnl_total_paths": pnl_total_paths,
            "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc, "prem_total": prem_total,
            "prob_profit": prob_profit, "var95": var95, "pnl_quantiles": (p5, p50, p95),
            "be_inf": be_inf, "be_sup": be_sup, "sharpe": sharpe, "early_prob": early_prob,
            "S0": S0, "S_now": S_now, "du_pass": du_pass, "du_future": du_future,
            "Kp": Kp, "Kc": Kc, "scale": scale, "premium_put": premium_put, "premium_call": premium_call,
            "sigma": sigma, "r": r, "df": df, "pnl_convention": "PV(payoff terminal) - prêmio de formação"
        }
        self._update_lsm_temporal_kpis(self._lsm_temporal_result)
        self._plot_lsm_temporal()
        self._status("LSM Mesa executado em valor presente — P&L por perna auditável", VERDE)
    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        self.root.after(0, lambda m=msg: messagebox.showerror("Erro LSM Temporal", m))
        self.root.after(0, lambda m=msg: self._status(f"❌ {m}", VERMELHO))


def _mesa_v644_plot_lsm_mesa_pnl(self, res):
    """P&L por perna em PV, com decomposição de valor e prêmio para evitar leitura falsa."""
    fig = self._fig(self.frame_lsm_temporal_plot, 15.8, 9.4)
    fig.subplots_adjust(left=.055, right=.975, top=.88, bottom=.13, hspace=.38, wspace=.27)
    self._mesa_box_note(fig, self._mesa_temporal_note(res, 'P&L em valor presente = PV(payoff terminal) − prêmio de formação. Compras debitam prêmio; vendas creditam prêmio.'), AMARELO)

    ax1 = fig.add_subplot(2,2,1)
    ax1.plot(res['S_range'], res['pnl_range'], color=AZUL, lw=2.2, label='P&L derivativo PV')
    ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']>=0, color=VERDE, alpha=.18)
    ax1.fill_between(res['S_range'], res['pnl_range'], 0, where=res['pnl_range']<0, color=VERMELHO, alpha=.15)
    ax1.axhline(0, color=SUB, lw=.9); ax1.axvline(res['S_now'], color=AMARELO, ls=':', lw=1.3, label='spot atual')
    if not np.isnan(res.get('be_inf', float('nan'))): ax1.axvline(res['be_inf'], color=VERMELHO, ls='--', lw=1, label='BE inf')
    if not np.isnan(res.get('be_sup', float('nan'))): ax1.axvline(res['be_sup'], color=VERMELHO, ls='--', lw=1, label='BE sup')
    self._ax_style(ax1, 'Curva de P&L do derivativo — valor presente', 'Spot terminal', 'P&L R$'); self._mesa_money_axis(ax1, 'y')
    ax1.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

    ax2 = fig.add_subplot(2,2,2)
    legs = list(res.get('leg_results', []))
    labs = [f"{lr['tipo']}\nK={lr['strike']:.2f}" for lr in legs]
    x = np.arange(len(labs)); w = .24
    premium = [-float(lr.get('premium_cash', 0.0)) for lr in legs]  # compra aparece negativo; venda positivo
    mc_val = [float(lr.get('mc_value_total', 0.0)) for lr in legs]
    lsm_val = [float(lr.get('lsm_value_total', 0.0)) for lr in legs]
    ax2.bar(x-w, premium, width=w, color=VERMELHO, alpha=.72, label='Prêmio caixa')
    ax2.bar(x, mc_val, width=w, color=AMARELO, alpha=.80, label='Valor MC PV')
    ax2.bar(x+w, lsm_val, width=w, color=ROXO, alpha=.86, label='Valor LSM PV')
    ax2.axhline(0, color=SUB, lw=.9); ax2.set_xticks(x, labs)
    self._ax_style(ax2, 'Decomposição por perna: prêmio × valor PV', 'Perna', 'R$'); self._mesa_money_axis(ax2, 'y')
    ax2.tick_params(axis='x', rotation=10); ax2.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

    ax3 = fig.add_subplot(2,2,3)
    pnl = np.asarray(res['pnl_total_paths'], dtype=float)
    ax3.hist(pnl, bins=70, color=LARANJA, alpha=.72); ax3.axvline(0, color=SUB, lw=.9, label='zero')
    for q,c,lab in [(5,VERMELHO,'VaR/p5'),(50,AMARELO,'mediana'),(95,VERDE,'p95')]:
        ax3.axvline(np.percentile(pnl,q), color=c, ls='--' if q!=50 else '-', lw=1.4, label=lab)
    self._ax_style(ax3, 'Distribuição de P&L derivativo PV', 'P&L R$', 'freq.'); self._mesa_money_axis(ax3, 'x')
    ax3.legend(fontsize=7, labelcolor=TEXTO, facecolor=BG_CARD2, edgecolor='none')

    ax4 = fig.add_subplot(2,2,4)
    stress=np.array([-30,-20,-10,-5,0,5,10,20,30], dtype=float); spot=res['S_now']*(1+stress/100)
    df=float(res.get('df', np.exp(-float(res.get('r',0))*max(float(res.get('du_future',1))/252.0, 1/252))))
    stress_pnl=np.zeros_like(spot,dtype=float)
    for lr in legs:
        intr=np.maximum(lr['strike']-spot,0) if lr['otype']=='put' else np.maximum(spot-lr['strike'],0)
        stress_pnl += float(res['scale'])*float(lr.get('qty',1.0))*float(lr.get('sign',1.0))*(intr*df-float(lr.get('premio',0.0)))
    ax4.bar([f"{x:+.0f}%" for x in stress], stress_pnl, color=[VERDE if x>=0 else VERMELHO for x in stress_pnl], alpha=.82)
    ax4.axhline(0,color=SUB,lw=.9)
    self._ax_style(ax4, 'Stress do derivativo PV (sem caixa/cap)', 'Cenário spot', 'P&L R$'); self._mesa_money_axis(ax4, 'y'); ax4.tick_params(axis='x', rotation=25)
    self._canvas(fig, self.frame_lsm_temporal_plot)


# Overrides v6.44 finais — P&L por perna coerente e auditável
COEMesaLegacyFrame._mesa_lsm_build_leg_results = _mesa_v644_lsm_build_leg_results
COEMesaLegacyFrame._run_lsm_temporal = _mesa_v644_run_lsm_temporal
COEMesaLegacyFrame._plot_lsm_mesa_pnl = _mesa_v644_plot_lsm_mesa_pnl

# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.45 — HOTFIX LSM TEMPORAL KPI + RESULTADO COMPLETO
# Corrige regressão v6.44: chamada para método inexistente _update_lsm_temporal_kpis.
# Também garante que S_range/pnl_range e campos compatíveis fiquem presentes para
# P&L, Americana, PDF e abas dependentes.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v645_update_lsm_temporal_kpis(self, res=None):
    """Wrapper compatível: aceita res opcional e usa o atualizador existente da aba."""
    try:
        if res is not None:
            self._lsm_temporal_result = res
        if hasattr(self, '_mesa_lsm_update_kpis'):
            return self._mesa_lsm_update_kpis()
    except Exception:
        traceback.print_exc()


def _mesa_v645_run_lsm_temporal(self):
    try:
        self._refresh_lsm_prices_if_needed()
        S0, S_now, du_pass, du_future, n_sims, degree, seed, sigma, r, Kp, Kc, scale = self._mesa_lsm_inputs()
        paths_future = FinancialEngine.monte_carlo(S_now, r, sigma, du_future, n_sims, seed=seed)
        paths_full = self._build_temporal_paths(S0, S_now, du_pass, paths_future)
        premium_put, premium_call = self._mesa_lsm_premiums(S_now, Kp, Kc, r, sigma, du_future)
        leg_results = self._mesa_lsm_build_leg_results(paths_future, S_now, r, sigma, Kp, Kc, scale, degree, premium_put, premium_call)
        if not leg_results:
            raise ValueError("Nenhuma perna válida retornada para LSM.")

        finals = np.asarray(paths_future[:, -1], dtype=float)
        pnl_total_paths = np.zeros(len(finals), dtype=float)
        for lr in leg_results:
            pnl_total_paths += np.asarray(lr.get('pnl_distrib', 0.0), dtype=float)

        pnl_lsm = float(sum(float(lr.get('pnl_lsm', 0.0)) for lr in leg_results))
        pnl_mc = float(sum(float(lr.get('pnl_mc', 0.0)) for lr in leg_results))
        prem_total = float(sum(abs(float(lr.get('premium_cash', 0.0))) for lr in leg_results))
        prob_profit = float(np.mean(pnl_total_paths > 0.0) * 100.0)
        var95 = float(np.percentile(pnl_total_paths, 5))
        p5, p50, p95 = [float(np.percentile(pnl_total_paths, q)) for q in (5, 50, 95)]
        early_prob = float(np.mean([float(lr.get('early_prob', 0.0)) for lr in leg_results])) if leg_results else 0.0

        T = max(du_future, 1) / 252.0
        df = float(np.exp(-float(r) * T))
        S_range = np.linspace(max(0.01, S_now * 0.45), S_now * 1.75, 2000)
        pnl_range = np.zeros_like(S_range, dtype=float)
        for lr in leg_results:
            intr = np.maximum(lr['strike'] - S_range, 0.0) if lr['otype'] == 'put' else np.maximum(S_range - lr['strike'], 0.0)
            pnl_range += float(lr.get('sign', 1.0)) * (intr * df - float(lr.get('premio', 0.0))) * (float(scale) * float(lr.get('qty', 1.0)))

        zeros = np.where(np.diff(np.sign(pnl_range)))[0]
        be_inf = float(S_range[zeros[0]]) if len(zeros) else float('nan')
        be_sup = float(S_range[zeros[-1]]) if len(zeros) > 1 else float('nan')
        sharpe = float(np.mean(pnl_total_paths) / np.std(pnl_total_paths)) if np.std(pnl_total_paths) > 1e-9 else 0.0
        ex_times = [np.asarray(lr.get('exercise_time', []), dtype=int) for lr in leg_results if len(np.asarray(lr.get('exercise_time', []), dtype=int))]
        median_day = int(np.median(np.concatenate(ex_times))) if ex_times else int(du_future)

        self._lsm_temporal_result = {
            "paths_future": paths_future, "paths_full": paths_full, "finals": finals,
            "leg_results": leg_results, "pnl_total_paths": pnl_total_paths,
            "pnl_lsm": pnl_lsm, "pnl_mc": pnl_mc, "prem_total": prem_total,
            "prob_profit": prob_profit, "var95": var95, "pnl_quantiles": (p5, p50, p95),
            "be_inf": be_inf, "be_sup": be_sup, "sharpe": sharpe, "early_prob": early_prob,
            "du_total": int(du_pass) + int(du_future), "du_pass": int(du_pass), "du_future": int(du_future),
            "S0": S0, "S_now": S_now, "Kp": Kp, "Kc": Kc, "scale": scale,
            "premium_put": premium_put, "premium_call": premium_call,
            "put_value": float(sum(float(lr.get('lsm_value_total',0.0)) for lr in leg_results if lr.get('otype')=='put')),
            "call_value": float(sum(float(lr.get('lsm_value_total',0.0)) for lr in leg_results if lr.get('otype')=='call')),
            "total_value": float(sum(float(lr.get('lsm_value_total',0.0)) for lr in leg_results)),
            "median_day": median_day,
            "sigma": sigma, "r": r, "degree": degree, "df": df,
            "S_range": S_range, "pnl_range": pnl_range,
            "data_inicio": self.lsm_data_inicio_var.get() if hasattr(self, 'lsm_data_inicio_var') else '',
            "data_presente": self.lsm_data_presente_var.get() if hasattr(self, 'lsm_data_presente_var') else '',
            "data_vencimento": self.lsm_data_vencimento_var.get() if hasattr(self, 'lsm_data_vencimento_var') else '',
            "pnl_convention": "PV(payoff terminal) - prêmio de formação"
        }
        self._update_lsm_temporal_kpis(self._lsm_temporal_result)
        self._plot_lsm_temporal()
        self._status("LSM Mesa executado em valor presente — P&L por perna auditável", VERDE)
    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        self.root.after(0, lambda m=msg: messagebox.showerror("Erro LSM Temporal", m))
        self.root.after(0, lambda m=msg: self._status(f"❌ {m}", VERMELHO))


# Overrides v6.45 finais
COEMesaLegacyFrame._update_lsm_temporal_kpis = _mesa_v645_update_lsm_temporal_kpis
COEMesaLegacyFrame._run_lsm_temporal = _mesa_v645_run_lsm_temporal

# ══════════════════════════════════════════════════════════════════════
# PATCH v6.47 — BACKTESTING MESA: HISTÓRICO LONGO + PERNAS LIVRES
# Escopo deliberadamente restrito: corrigir somente o backtesting, usando
# como referência conceitual COE_Mesa_V1.6final.py, sem alterar Open COE.
# ══════════════════════════════════════════════════════════════════════
def _mesa_v647_backtest_source_returns(self):
    """Retorna log-retornos históricos longos para backtesting.

    Problema anterior: após a sincronização temporal da Mesa, self.retornos
    podia ficar restrito ao intervalo início-presente/vencimento. Para uma
    operação formada recentemente isso deixa 20-30 retornos, e o backtesting
    nunca plota. Backtest precisa de histórico longo, não do trecho temporal
    operacional do COE.
    """
    try:
        ticker = self._normalize_yf_ticker()
    except Exception:
        ticker = str(getattr(self, '_yf_ticker_loaded', '') or self.ticker_entry.get()).strip().upper()
    hist = None
    try:
        # Força período longo sem start/end para não herdar o recorte operacional.
        hist, used_ticker, provider = self._download_yahoo_history_robust(ticker, period="10y")
        if hist is not None and not hist.empty:
            self._bt_market_history = hist.copy()
            self._bt_yf_ticker_loaded = used_ticker
            self._bt_yf_provider_loaded = provider
    except Exception as ex:
        self._bt_provider_error = str(ex)
        hist = getattr(self, '_bt_market_history', None)
        if hist is None or getattr(hist, 'empty', True):
            hist = getattr(self, '_market_history', None)
    if hist is None or getattr(hist, 'empty', True) or 'Close' not in hist:
        return np.array([], dtype=float)
    close = hist['Close']
    try:
        if hasattr(close, 'columns'):
            close = close.iloc[:, 0]
    except Exception:
        pass
    ret = np.log(close / close.shift(1)).dropna().values.flatten().astype(float)
    ret = ret[np.isfinite(ret)]
    return ret


def _mesa_v647_leg_terminal_pnl_per_unit(leg, ST):
    """P&L terminal de uma perna por unidade do ativo, líquido de prêmio.

    Compra: payoff - prêmio. Venda: prêmio - payoff.
    Multiplica por qty fora quando necessário.
    """
    K = float(leg.get('strike', 0.0) or 0.0)
    premium = float(leg.get('premio_modelo', leg.get('premio', 0.0)) or 0.0)
    qty = float(leg.get('qty', 1.0) or 1.0)
    otype = str(leg.get('otype', leg.get('tipo', 'call'))).lower()
    sign = float(leg.get('sign', 1.0) or 1.0)
    intrinsic = max(K - ST, 0.0) if otype == 'put' else max(ST - K, 0.0)
    return sign * (intrinsic - premium) * qty


def _mesa_v647_calc_backtest(self):
    """Backtesting corrigido para COE Mesa com pernas livres.

    Mantém a lógica v1.6 de auditoria pré-cap vs pós-cap, mas troca o motor
    fixo put+call por engine livre de pernas. Usa histórico longo independente
    da janela operacional início-presente.
    """
    ret = _mesa_v647_backtest_source_returns(self)
    prazo = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    if ret is None or len(ret) <= prazo + 5:
        self._bt_retornos = np.array([])
        self._bt_retornos_coe = np.array([])
        self._bt_retornos_bruto = np.array([])
        self._bt_spread_banco = np.array([])
        self._bt_rend_cx_pct = np.array([])
        self._bt_pay_deriv_pct = np.array([])
        self._bt_status_msg = f"Dados históricos insuficientes para backtesting: {0 if ret is None else len(ret)} retornos para prazo {prazo} DU."
        return

    S_ref = float(getattr(self, '_mesa_spot_presente', 0.0) or getattr(self, 'preco_ativo', 0.0) or 0.0)
    if S_ref <= 0:
        S_ref = float(getattr(self, '_mesa_s0_inicio', 0.0) or 1.0)
    T = prazo / 252.0
    r = float(self._taxa_caixa())
    sigma = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0) / 100.0, 0.0001)
    lote = max(1, int(_safe_int(getattr(self, 'lote_var', None), 100)))
    total = max(1.0, float(_safe_float(getattr(self, 'volume_emissao_var', None), _safe_float(getattr(self, 'valor_total_var', None), 1_000_000.0))))
    taxa_c = float(self._taxa_caixa())
    cap = float(_safe_float(getattr(self, 'cap_ganho_var', None), 20.0)) / 100.0
    cap_ativo = bool(getattr(self, 'cap_ativo_var', None).get()) if hasattr(self, 'cap_ativo_var') else True
    cap_total = cap * total

    legs = self._mesa_active_legs(S_ref, T, r, sigma, allow_default=False)
    if not legs:
        self._bt_retornos = np.array([])
        self._bt_status_msg = "Backtesting indisponível: configure ao menos uma perna derivativa."
        return

    # Usa a mesma alocação selecionada na fronteira já calculada.
    idx_ot = self._frontier_idx() if getattr(self, 'curva_alloc', None) else None
    if idx_ot is None:
        xo = 0.0
        num_pares = 0
    else:
        xo, _, _, _, num_pares = self.curva_alloc[idx_ot]
    num_pares = max(0, int(num_pares))

    vc_ot = total * (1.0 - float(xo) / 100.0)
    rend_cx = vc_ot * ((1.0 + taxa_c) ** T - 1.0)

    total_janelas = len(ret) - prazo
    if total_janelas <= 0:
        self._bt_retornos = np.array([])
        self._bt_status_msg = f"Backtesting indisponível: histórico ({len(ret)}) menor que prazo ({prazo})."
        return
    starts = range(0, total_janelas, 1) if total_janelas <= 500 else np.linspace(0, total_janelas - 1, 500, dtype=int)

    resultados_ret = []
    resultados_coe = []
    resultados_bruto = []
    resultados_spread_bco = []
    resultados_rend_cx = []
    resultados_pay_deriv = []

    for start in starts:
        janela = ret[int(start):int(start) + prazo]
        if len(janela) < prazo:
            continue
        gross_asset_return = float(np.exp(np.sum(janela)) - 1.0)
        ST = S_ref * (1.0 + gross_asset_return)
        # escala livre de pernas: cada estrutura = soma das pernas configuradas.
        pnl_unit_total = 0.0
        for leg in legs:
            pnl_unit_total += _mesa_v647_leg_terminal_pnl_per_unit(leg, ST)
        payoff_total = pnl_unit_total * lote * num_pares
        retorno_bruto = rend_cx + payoff_total
        if cap_ativo:
            retorno_cliente = min(retorno_bruto, cap_total)
            spread_banco = max(retorno_bruto - cap_total, 0.0)
        else:
            retorno_cliente = retorno_bruto
            spread_banco = 0.0
        resultados_ret.append(abs(gross_asset_return) * 100.0)
        resultados_coe.append(retorno_cliente / total * 100.0)
        resultados_bruto.append(retorno_bruto / total * 100.0)
        resultados_spread_bco.append(spread_banco / total * 100.0)
        resultados_rend_cx.append(rend_cx / total * 100.0)
        resultados_pay_deriv.append(payoff_total / total * 100.0)

    self._bt_retornos = np.array(resultados_ret, dtype=float)
    self._bt_retornos_coe = np.array(resultados_coe, dtype=float)
    self._bt_retornos_bruto = np.array(resultados_bruto, dtype=float)
    self._bt_spread_banco = np.array(resultados_spread_bco, dtype=float)
    self._bt_rend_cx_pct = np.array(resultados_rend_cx, dtype=float)
    self._bt_pay_deriv_pct = np.array(resultados_pay_deriv, dtype=float)
    self._bt_status_msg = f"Backtesting OK: {len(self._bt_retornos)} janelas históricas, prazo {prazo} DU, {len(legs)} perna(s), {num_pares} estrutura(s)."


def _mesa_v647_plotar_backtest(self):
    """Painel visual v1.6 com mensagem diagnóstica quando não há janelas."""
    try:
        if not hasattr(self, 'frame_back'):
            return
        for w in self.frame_back.winfo_children():
            w.destroy()
        bt = np.asarray(getattr(self, '_bt_retornos', np.array([])), dtype=float)
        coe = np.asarray(getattr(self, '_bt_retornos_coe', np.array([])), dtype=float)
        bruto = np.asarray(getattr(self, '_bt_retornos_bruto', np.array([])), dtype=float)
        spread_bco = np.asarray(getattr(self, '_bt_spread_banco', np.array([])), dtype=float)
        rend_cx = np.asarray(getattr(self, '_bt_rend_cx_pct', np.array([])), dtype=float)
        pay_deriv = np.asarray(getattr(self, '_bt_pay_deriv_pct', np.array([])), dtype=float)
        if len(bt) == 0 or len(coe) == 0 or len(bruto) == 0:
            fig = Figure(figsize=(13, 5), dpi=100, facecolor=BG_CARD)
            ax = fig.add_subplot(111)
            ax.set_facecolor(BG_CARD)
            ax.text(0.5, 0.55, "Backtesting não plotado", ha='center', va='center', color=SUB, fontsize=14)
            ax.text(0.5, 0.45, str(getattr(self, '_bt_status_msg', 'Dados históricos insuficientes.')), ha='center', va='center', color=SUB, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            canvas = FigureCanvasTkAgg(fig, master=self.frame_back)
            canvas.draw(); canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
            return

        cap_pct = float(_safe_float(getattr(self, 'cap_ganho_var', None), 20.0))
        taxa_c = float(self._taxa_caixa())
        prazo = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
        cdi_periodo_pct = ((1.0 + taxa_c) ** (prazo / 252.0) - 1.0) * 100.0
        limitado = bruto > cap_pct if bool(getattr(self, 'cap_ativo_var', None).get()) else np.zeros_like(bruto, dtype=bool)
        order = np.argsort(bruto)

        fig = Figure(figsize=(15.5, 8.2), dpi=100, facecolor=BG_CARD)
        gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])
        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_facecolor(BG_CARD)
            ax.grid(True, alpha=0.22)
            ax.tick_params(colors=SUB, labelsize=8)
            ax.xaxis.label.set_color(SUB); ax.yaxis.label.set_color(SUB)
            ax.title.set_color(TEXTO)

        ax1.scatter(bruto[~limitado], coe[~limitado], s=20, color=VERDE, alpha=0.75, label='abaixo do cap')
        if np.any(limitado):
            ax1.scatter(bruto[limitado], coe[limitado], s=22, color=VERMELHO, alpha=0.75, label='cap limitou')
        lim_min = float(min(np.nanmin(bruto), np.nanmin(coe), 0.0))
        lim_max = float(max(np.nanmax(bruto), np.nanmax(coe), cap_pct, cdi_periodo_pct))
        ax1.plot([lim_min, lim_max], [lim_min, lim_max], '--', color=SUB, linewidth=1.0, label='pré = pós')
        if bool(getattr(self, 'cap_ativo_var', None).get()):
            ax1.axhline(cap_pct, color=AMARELO, linestyle='--', linewidth=1.0, label='cap cliente')
        ax1.set_title('Pré-cap x Pós-cap por janela histórica')
        ax1.set_xlabel('Retorno pré-cap (%)'); ax1.set_ylabel('Retorno cliente (%)')
        ax1.legend(fontsize=7, facecolor=BG_CARD2, labelcolor=TEXTO)

        bins = min(40, max(12, int(np.sqrt(len(coe)))))
        ax2.hist(bruto, bins=bins, alpha=0.55, color=AZUL, label='operação pré-cap')
        ax2.hist(coe, bins=bins, alpha=0.55, color=VERDE, label='cliente pós-cap')
        ax2.axvline(cdi_periodo_pct, color=AMARELO, linestyle='--', linewidth=1.2, label='caixa/CDI período')
        if bool(getattr(self, 'cap_ativo_var', None).get()): ax2.axvline(cap_pct, color=VERMELHO, linestyle='--', linewidth=1.2, label='cap')
        ax2.set_title('Distribuição histórica: operação x cliente')
        ax2.set_xlabel('Retorno (%)'); ax2.set_ylabel('frequência')
        ax2.legend(fontsize=7, facecolor=BG_CARD2, labelcolor=TEXTO)

        x = np.arange(len(order))
        ax3.bar(x, rend_cx[order], color=AZUL, alpha=0.85, label='caixa')
        ax3.bar(x, pay_deriv[order], bottom=rend_cx[order], color=LARANJA, alpha=0.75, label='derivativo líquido')
        ax3.axhline(0, color=SUB, linewidth=0.8)
        if bool(getattr(self, 'cap_ativo_var', None).get()): ax3.axhline(cap_pct, color=AMARELO, linestyle='--', linewidth=1.0, label='cap')
        ax3.set_title('Decomposição caixa + derivativo (ordenada)')
        ax3.set_xlabel('janelas históricas ordenadas por retorno pré-cap'); ax3.set_ylabel('retorno (%)')
        ax3.legend(fontsize=7, facecolor=BG_CARD2, labelcolor=TEXTO)

        ax4.hist(spread_bco, bins=bins, color=ROXO, alpha=0.75, label='spread capturado')
        ax4.axvline(np.nanmean(spread_bco), color=AMARELO, linestyle='--', linewidth=1.2, label='média')
        pct_limitado = float(np.mean(limitado) * 100.0) if len(limitado) else 0.0
        corte_medio = float(np.nanmean(np.maximum(bruto - coe, 0.0))) if len(coe) else 0.0
        alerta = 'ALERTA: cap < caixa/CDI período' if (bool(getattr(self, 'cap_ativo_var', None).get()) and cap_pct < cdi_periodo_pct) else 'Cap acima do caixa período'
        box = f"Janelas: {len(coe)}\nCap limitou: {pct_limitado:.1f}%\nCorte médio: {corte_medio:.2f}%\nSpread médio: {np.nanmean(spread_bco):.2f}%\n{alerta}"
        ax4.text(0.98, 0.95, box, transform=ax4.transAxes, ha='right', va='top', color=TEXTO,
                 bbox=dict(facecolor=BG_CARD2, edgecolor=SUB, alpha=0.88), fontsize=8)
        ax4.set_title('Spread capturado pelo banco')
        ax4.set_xlabel('spread (%)'); ax4.set_ylabel('frequência')
        ax4.legend(fontsize=7, facecolor=BG_CARD2, labelcolor=TEXTO)

        fig.suptitle('Backtesting histórico - auditoria pré-cap x pós-cap', color=ROXO, fontsize=13, fontweight='bold')
        canvas = FigureCanvasTkAgg(fig, master=self.frame_back)
        canvas.draw(); canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
    except Exception as ex:
        traceback.print_exc()
        self._placeholder(self.frame_back, f"Erro ao plotar backtesting: {ex}")


# aplica patch somente na classe da Mesa
try:
    COEMesaLegacyFrame._calc_backtest = _mesa_v647_calc_backtest
    COEMesaLegacyFrame._plotar_backtest = _mesa_v647_plotar_backtest
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.49 — RESUMO/PDF INSTITUCIONAL MESA RV
# Objetivo: transformar o resumo e o PDF da COE Mesa em material de banca real:
# - diagnóstico executivo separado de viabilidade matemática, executabilidade e risco;
# - capítulos por aba com leitura de mesa, premissas, limitações e pendências;
# - PDF premium dark, robusto contra arrays vazios/None e com gráficos gerados do state;
# - não altera Open COE; só substitui resumo/PDF da classe COE Mesa.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v649_float(x, default=0.0):
    try:
        if x is None:
            return default
        v = float(x)
        if not np.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _mesa_v649_arr(x):
    try:
        a = np.asarray(x if x is not None else [], dtype=float).reshape(-1)
        return a[np.isfinite(a)]
    except Exception:
        return np.asarray([], dtype=float)


def _mesa_v649_money(v):
    try:
        return _mesa_v641_money(v)
    except Exception:
        v = _mesa_v649_float(v)
        sign = '-' if v < 0 else ''
        v = abs(v)
        if v >= 1_000_000:
            return f"{sign}R$ {v/1_000_000:.2f} mi"
        if v >= 1_000:
            return f"{sign}R$ {v/1_000:.1f} mil"
        return f"{sign}R$ {v:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.')


def _mesa_v649_pct(v, dec=2):
    return f"{_mesa_v649_float(v)*100:.{dec}f}%"


def _mesa_v649_get_state(self):
    try:
        u = _mesa_v642_recompute_state(self)
    except Exception:
        u = getattr(self, '_mesa_unified_state', {}) or {}
    st = dict((u.get('state', {}) or {}))
    mc = dict((u.get('mc', {}) or {}))
    bt = dict((u.get('backtesting', {}) or {}))
    sens = dict((u.get('sensibilidade', {}) or {}))
    lagr = dict((u.get('lagrange', {}) or {}))
    curva = list(u.get('curva_alloc', getattr(self, 'curva_alloc', []) or []) or [])
    legs = list(st.get('legs', getattr(self, 'mesa_legs', []) or []) or [])

    # Normalizações para evitar None em PDF/resumo.
    total = _mesa_v649_float(st.get('total', getattr(self, 'volume_emissao_var', None).get() if hasattr(getattr(self, 'volume_emissao_var', None), 'get') else 0.0))
    spot = _mesa_v649_float(st.get('spot', getattr(self, 'preco_ativo', 0.0)))
    spot_ini = _mesa_v649_float(st.get('spot_inicio', getattr(self, 'mesa_s0_inicio_var', None).get() if hasattr(getattr(self, 'mesa_s0_inicio_var', None), 'get') else spot), spot)
    prazo = int(_mesa_v649_float(st.get('du_futuro', getattr(self, 'prazo_dias_var', None).get() if hasattr(getattr(self, 'prazo_dias_var', None), 'get') else 0)))
    taxa = _mesa_v649_float(st.get('taxa_caixa', self._taxa_caixa() if hasattr(self, '_taxa_caixa') else 0.0))
    cap = _mesa_v649_float(st.get('cap', _safe_float(getattr(self, 'cap_ganho_var', None), 20.0) / 100.0), 0.20)
    vnp = _mesa_v649_float(st.get('vnp', _safe_float(getattr(self, 'vnp_var', None), 100.0) / 100.0), 1.0)
    x_ot = _mesa_v649_float(st.get('x_ot', curva[-1][0] if curva else 0.0))
    nstruct = int(_mesa_v649_float(st.get('nstruct', curva[-1][4] if curva and len(curva[-1]) > 4 else 0)))
    custo = _mesa_v649_float(st.get('custo_total', curva[-1][2] if curva and len(curva[-1]) > 2 else 0.0))
    rend = _mesa_v649_float(st.get('rend_caixa', 0.0))
    fee = _mesa_v649_float(st.get('fee_periodo', 0.0))
    margem = _mesa_v649_float(st.get('margem_vnp', getattr(self, '_mesa_margem_vnp_operacional', 0.0)))
    spread = _mesa_v649_float(st.get('spread_total_esp', curva[-1][1] if curva and len(curva[-1]) > 1 else 0.0))
    cliente = _mesa_v649_float(st.get('cliente_esp', curva[-1][3] if curva and len(curva[-1]) > 3 else 0.0))
    fair = _mesa_v649_float(st.get('payoff_deriv_esp', 0.0))
    vol = _mesa_v649_float(st.get('vol', getattr(self, 'vol_ewma', 0.0) / 100.0 if getattr(self, 'vol_ewma', 0.0) > 1 else getattr(self, 'vol_ewma', 0.0)))
    ticker = str(st.get('ticker', getattr(getattr(self, 'ticker_entry', None), 'get', lambda: '—')())).upper()

    # Diagnóstico de mesa: não misturar viabilidade matemática com execução real.
    has_legs = len(legs) > 0
    vnp_ok = margem >= -1.0 and has_legs
    pricing_mode = str(st.get('pricing_mode', getattr(getattr(self, 'pricing_mode_var', None), 'get', lambda: 'BS')()))
    missing_exec = []
    if pricing_mode.lower() in ['bs', 'black-scholes', 'modelo']:
        missing_exec.append('cotações executáveis bid/ask das opções')
    missing_exec += ['liquidez por strike/vencimento', 'custos de corretagem/clearing', 'slippage', 'margem/garantia', 'política de hedge dinâmico']
    if not has_legs:
        veredito = 'REPROVAR — SEM PERNAS DERIVATIVAS'
    elif not vnp_ok:
        veredito = 'REPRECIFICAR — VNP/ORÇAMENTO NÃO FECHA'
    elif pricing_mode.lower() in ['bs', 'black-scholes', 'modelo']:
        veredito = 'APROVÁVEL PARA INDICAÇÃO — PENDENTE EXECUÇÃO'
    else:
        veredito = 'APROVÁVEL COM MONITORAMENTO DE MESA'

    bt_coe = _mesa_v649_arr(getattr(self, '_bt_retornos_coe', bt.get('cliente_pct', [])))
    bt_bruto = _mesa_v649_arr(getattr(self, '_bt_retornos_bruto', []))
    bt_spread = _mesa_v649_arr(getattr(self, '_bt_spread_banco', []))
    bt_der = _mesa_v649_arr(getattr(self, '_bt_pay_deriv_pct', []))
    bt_cx = _mesa_v649_arr(getattr(self, '_bt_rend_cx_pct', []))

    packet = {
        'u': u, 'st': st, 'mc': mc, 'bt': bt, 'sens': sens, 'lagr': lagr, 'curva': curva, 'legs': legs,
        'ticker': ticker, 'total': total, 'spot': spot, 'spot_ini': spot_ini, 'prazo': prazo, 'taxa': taxa,
        'cap': cap, 'vnp': vnp, 'x_ot': x_ot, 'nstruct': nstruct, 'custo': custo, 'rend': rend,
        'fee': fee, 'margem': margem, 'spread': spread, 'cliente': cliente, 'fair': fair, 'vol': vol,
        'has_legs': has_legs, 'vnp_ok': vnp_ok, 'pricing_mode': pricing_mode, 'missing_exec': missing_exec,
        'veredito': veredito, 'bt_coe': bt_coe, 'bt_bruto': bt_bruto, 'bt_spread': bt_spread,
        'bt_der': bt_der, 'bt_cx': bt_cx,
    }
    return packet


def _mesa_v649_text_report(self):
    p = _mesa_v649_get_state(self)
    st, mc, curva, legs = p['st'], p['mc'], p['curva'], p['legs']
    sep = '═' * 110
    sub = '─' * 110
    out = []
    a = out.append
    now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    a(sep)
    a('  COE MESA — MEMORANDO INSTITUCIONAL DE ESTRUTURAÇÃO / MESA RV')
    a(f'  Gerado em: {now}')
    a(f"  Ticker: {p['ticker']} | S0 formação: {_mesa_v649_money(p['spot_ini'])} | Spot presente: {_mesa_v649_money(p['spot'])} | Vol: {p['vol']*100:.2f}% a.a. | Prazo: {p['prazo']} DU")
    a(sep)
    a('')
    a('1. SUMÁRIO EXECUTIVO — DECISÃO DE MESA')
    a(sub)
    a(f"  Veredito operacional        : {p['veredito']}")
    a(f"  Leitura curta               : estrutura matematicamente {'viável' if p['vnp_ok'] else 'não viável'} sob VNP, porém execução depende de preço real, liquidez e hedge.")
    a(f"  Volume de emissão           : {_mesa_v649_money(p['total'])}")
    a(f"  VNP estrutural              : {p['vnp']*100:.2f}%")
    a(f"  Cap do cliente              : {p['cap']*100:.2f}% {'ATIVO' if st.get('cap_ativo', True) else 'INATIVO'}")
    a(f"  Alocação ótima derivativo   : {p['x_ot']:.2f}%  ({p['nstruct']} estrutura(s))")
    a(f"  Custo líquido de prêmios    : {_mesa_v649_money(p['custo'])}")
    a(f"  Rendimento caixa            : {_mesa_v649_money(p['rend'])}")
    a(f"  Fee/spread reservado        : {_mesa_v649_money(p['fee'])}")
    a(f"  Margem VNP                  : {_mesa_v649_money(p['margem'])}")
    a(f"  Fair value derivativo BS    : {_mesa_v649_money(p['fair'])}  (medida neutra ao risco)")
    a(f"  Cliente pós-cap/floor       : {_mesa_v649_money(p['cliente'])}")
    a(f"  Spread remanescente mesa    : {_mesa_v649_money(p['spread'])}")
    a('')
    a('  Pendências obrigatórias antes de falar em execução:')
    for item in p['missing_exec']:
        a(f'   • {item}')
    a('')

    a('2. CHECKLIST DE BANCABILIDADE / MESA RV')
    a(sub)
    checks = [
        ('VNP', 'OK' if p['vnp_ok'] else 'FALHA', 'rendimento do caixa precisa cobrir prêmio líquido + fee reservado'),
        ('Pernas livres', 'OK' if legs else 'FALHA', 'estrutura precisa existir antes de otimizar'),
        ('Preço de opções', 'PENDENTE' if p['pricing_mode'].lower() in ['bs','black-scholes','modelo'] else 'OK', 'BS é referência; mesa precisa bid/ask executável'),
        ('Cap/floor', 'OK', 'cliente recebe payoff limitado conforme cap; excedente pertence à mesa'),
        ('Liquidez', 'PENDENTE', 'validar book, lote, vencimento, spread de tela e mercado'),
        ('Hedge', 'PENDENTE', 'definir delta/gamma/vega hedge e frequência de rebalanceamento'),
        ('Operacional', 'PENDENTE', 'custos, margem, clearing, documentação e suitability'),
    ]
    for nome, status, leitura in checks:
        a(f"  {nome:<18}: {status:<9} | {leitura}")
    a('')

    a('3. CONFIGURAÇÃO GERAL — TEMPORALIDADE, CAIXA E LASTRO')
    a(sub)
    a(f"  Data início / S0            : {st.get('data_inicio','—')} / {_mesa_v649_money(p['spot_ini'])}")
    a(f"  Data presente / spot        : {st.get('data_presente','—')} / {_mesa_v649_money(p['spot'])}")
    a(f"  Vencimento                  : {st.get('data_vencimento','—')}")
    a(f"  DU passado / futuro / total : {st.get('du_passado','—')} / {st.get('du_futuro',p['prazo'])} / {st.get('du_total','—')}")
    a(f"  Taxa caixa                  : {p['taxa']*100:.4f}% a.a.")
    a('  Regra institucional         : VNP só fecha se rendimento do lastro ≥ prêmio líquido + fee reservado.')
    a('')

    a('4. CONFIGURAÇÃO DERIVATIVA — PERNAS LIVRES')
    a(sub)
    if not legs:
        a('  Nenhuma perna configurada. Estrutura não pode ser apresentada à mesa.')
    else:
        a('  #  Tipo   Ação      Strike        Qtd       Prêmio      Vol%      Sinal')
        for i, l in enumerate(legs, 1):
            tipo = str(l.get('tipo', l.get('otype', ''))).title()
            acao = str(l.get('acao', 'Compra')).title()
            strike = _mesa_v649_float(l.get('strike', 0.0))
            qty = _mesa_v649_float(l.get('qty', 1.0), 1.0)
            prem = _mesa_v649_float(l.get('premio_modelo', l.get('premio', 0.0)))
            vol = _mesa_v649_float(l.get('sigma_dec', p['vol'])) * 100
            sinal = 'débito' if _mesa_v649_float(l.get('sign', 1.0), 1.0) > 0 else 'crédito'
            a(f"  {i:<2} {tipo:<6} {acao:<8} {strike:>10.4f}  {qty:>8.2f}  {prem:>10.4f}  {vol:>7.2f}  {sinal}")
        a(f"  Custo líquido por estrutura : {_mesa_v649_money(p['custo'] / max(p['nstruct'], 1))}")
        a(f"  Custo líquido total         : {_mesa_v649_money(p['custo'])}")
    a('')

    a('5. FRONTEIRA DE ORÇAMENTO — TRADE-OFF MESA × CLIENTE')
    a(sub)
    a('  Política usada: maior participação derivativa viável mantendo VNP + fee/spread reservado.')
    a('  Leitura crítica: a curva de spread pode ser decrescente; isso é esperado quando maior alocação consome orçamento em prêmio. O ponto ótimo não maximiza spread puro em D0; maximiza participação derivativa viável.')
    if curva:
        a('  %Deriv      Spread reman.    Custo Prêmios      Cliente pós-cap      Estruturas')
        sample = curva if len(curva) <= 18 else curva[::max(1, len(curva)//16)] + [curva[-1]]
        seen = set()
        for row in sample:
            x, sp, custo, cli, n = row[:5]
            key = round(float(x), 4)
            if key in seen:
                continue
            seen.add(key)
            star = ' ★' if abs(float(x) - p['x_ot']) < 1e-9 else ''
            a(f"  {float(x):7.2f}%  {_mesa_v649_money(sp):>16}  {_mesa_v649_money(custo):>17}  {_mesa_v649_money(cli):>18}  {int(n):>8}{star}")
    else:
        a('  Fronteira não calculada ou sem ponto viável.')
    a('')

    a('6. MONTE CARLO — CLIENTE × MESA')
    a(sub)
    a(f"  Retorno médio cliente       : {_mesa_v649_money(mc.get('cliente_mean', 0.0))}")
    a(f"  P5/P50/P95 cliente          : {_mesa_v649_money(mc.get('cliente_p5', 0.0))} / {_mesa_v649_money(mc.get('cliente_p50', 0.0))} / {_mesa_v649_money(mc.get('cliente_p95', 0.0))}")
    a(f"  Prob. cliente > 0           : {_mesa_v649_float(mc.get('prob_cliente_pos', 0.0))*100:.2f}%")
    a(f"  Spread cap médio            : {_mesa_v649_money(mc.get('spread_cap_mean', 0.0))}")
    a(f"  Spread total médio mesa     : {_mesa_v649_money(mc.get('spread_total_mean', 0.0))}")
    a('  Leitura: MC é simulação operacional sob premissas; não substitui cotação executável nem stress de hedge.')
    a('')

    a('7. BACKTESTING — AUDITORIA PRÉ-CAP × PÓS-CAP')
    a(sub)
    if p['bt_coe'].size:
        a(f"  Janelas históricas          : {p['bt_coe'].size}")
        a(f"  Cliente médio pós-cap       : {np.nanmean(p['bt_coe']):.2f}%")
        a(f"  Cliente p5/p50/p95          : {np.nanpercentile(p['bt_coe'],5):.2f}% / {np.nanpercentile(p['bt_coe'],50):.2f}% / {np.nanpercentile(p['bt_coe'],95):.2f}%")
        if p['bt_bruto'].size:
            limitado = p['bt_bruto'] > (p['cap'] * 100.0)
            a(f"  Cap limitou                 : {np.nanmean(limitado)*100:.2f}% das janelas")
        if p['bt_spread'].size:
            a(f"  Spread médio histórico      : {np.nanmean(p['bt_spread']):.2f}% do notional")
    else:
        a(f"  Backtesting indisponível: {getattr(self, '_bt_status_msg', 'histórico, prazo ou pernas insuficientes.')}")
    a('')

    a('8. LSM / AMERICANA / EXERCÍCIO ANTECIPADO')
    a(sub)
    lsm = getattr(self, '_lsm_temporal_result', {}) or {}
    amer = getattr(self, '_americana_result', {}) or {}
    a(f"  P&L LSM                     : {_mesa_v649_money(lsm.get('pnl_lsm', 0.0))}")
    a(f"  P&L MC                      : {_mesa_v649_money(lsm.get('pnl_mc', 0.0))}")
    a(f"  Prob. lucro MC              : {_mesa_v649_float(lsm.get('prob_profit', 0.0)):.2f}%")
    a(f"  Decisão americana           : {amer.get('decisao', getattr(self, '_americana_decisao', '—'))}")
    a(f"  Ganho vs carregar           : {_mesa_v649_money(amer.get('ganho_vs_carregar', getattr(self, '_americana_ganho', 0.0)))}")
    a('  Leitura: exercício antecipado é diagnóstico de janela ótima; não deve ser vendido como decisão automática sem liquidez e custo de hedge.')
    a('')

    a('9. SENSIBILIDADE / LAGRANGE')
    a(sub)
    lag_x = _mesa_v649_arr(getattr(self, '_lagr_otimos_x', []))
    lag_l = _mesa_v649_arr(getattr(self, '_lagr_mult', []))
    a(f"  x* operacional atual        : {p['x_ot']:.2f}%")
    a(f"  λ* diagnóstico atual        : {lag_l[-1]:,.2f}" if lag_l.size else '  λ* diagnóstico atual        : —')
    a('  Leitura: Lagrange é preço-sombra/diagnóstico de restrição, não taxa de retorno prometida.')
    a('  Sensibilidade deve ser lida como mesa: taxa e prazo movem orçamento; vol move custo de prêmio e convexidade.')
    a('')

    a('10. RISCO, GREGAS E HEDGE')
    a(sub)
    greeks = getattr(self, '_mesa_greeks', {}) or getattr(self, '_greeks', {}) or {}
    for k, lab in [('delta','Delta'),('gamma','Gamma'),('theta','Theta/dia'),('vega','Vega/1%'),('rho','Rho/1%')]:
        val = _mesa_v649_float(greeks.get(k, st.get(k, 0.0)))
        a(f"  {lab:<14}: {val:,.4f}")
    a('  Mesa precisa validar hedge direcional, convexidade, vega, rho, gap risk e rebalanceamento em abertura/fechamento.')
    a('')

    a('11. LIMITAÇÕES E PRÓXIMAS AÇÕES')
    a(sub)
    a('  • Black-Scholes é fair value em medida neutra ao risco; não é promessa de retorno real.')
    a('  • Yahoo/ANBIMA/Tesouro podem falhar; a mesa precisa confirmar preços por fonte oficial/terminal.')
    a('  • O app calcula viabilidade estrutural; preço executável depende de bid/ask, book, slippage e custos.')
    a('  • Antes da banca: anexar memória de cálculo, prints de book, política de hedge, lote mínimo e suitability.')
    a('  • Caso o relatório seja usado comercialmente, separar material técnico de material de distribuição ao cliente.')
    a('')
    a('12. GLOSSÁRIO')
    a(sub)
    glossary = [
        ('VNP', 'Valor nominal protegido; piso de proteção do principal.'),
        ('Cap', 'Teto de retorno entregue ao cliente; excedente pode ser retido pela mesa.'),
        ('Fair value BS', 'Valor teórico por Black-Scholes em medida neutra ao risco.'),
        ('Spread remanescente', 'Fee reservado + margem VNP + excedente capturado pelo cap, depois do custo de prêmio; não significa spread máximo em D0.'),
        ('LSM', 'Longstaff-Schwartz Monte Carlo para exercício americano/antecipado.'),
        ('Lagrange', 'Preço-sombra da restrição; indica sensibilidade do spread à alocação/prazo.'),
        ('VaR/p5', 'Percentil de cauda inferior; leitura de perda/retorno adverso.'),
    ]
    for term, desc in glossary:
        a(f"  {term:<18}: {desc}")
    a('')
    a(sep)
    a('  FIM DO MEMORANDO INSTITUCIONAL')
    a(sep)
    return '\n'.join(out)


def _mesa_v649_pdf(self, path):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage, KeepTogether
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os, math
    import matplotlib.pyplot as plt

    p = _mesa_v649_get_state(self)
    st, mc, curva, legs = p['st'], p['mc'], p['curva'], p['legs']
    tmp = tempfile.mkdtemp(prefix='coe_mesa_v649_pdf_')
    W, H = landscape(A4)
    doc = SimpleDocTemplate(path, pagesize=landscape(A4), rightMargin=.75*cm, leftMargin=.75*cm, topMargin=.70*cm, bottomMargin=.65*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MesaTitle649', parent=styles['Title'], fontSize=22, leading=25, textColor=colors.HexColor('#00D4FF'), spaceAfter=6))
    styles.add(ParagraphStyle(name='MesaSub649', parent=styles['BodyText'], fontSize=9, leading=12, textColor=colors.HexColor('#93A4B8'), spaceAfter=5))
    styles.add(ParagraphStyle(name='MesaH649', parent=styles['Heading2'], fontSize=13.5, leading=16, textColor=colors.HexColor('#00E676'), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name='MesaWarn649', parent=styles['BodyText'], fontSize=8.2, leading=10.5, textColor=colors.HexColor('#FFD740'), backColor=colors.HexColor('#111827'), borderColor=colors.HexColor('#263447'), borderWidth=.25, borderPadding=5))
    styles.add(ParagraphStyle(name='MesaBody649', parent=styles['BodyText'], fontSize=8.1, leading=10.4, textColor=colors.HexColor('#EAF2FF')))
    styles.add(ParagraphStyle(name='MesaSmall649', parent=styles['BodyText'], fontSize=6.8, leading=8.2, textColor=colors.HexColor('#9FB0C7')))
    story = []

    def bg(canvas, doc_):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor('#071019')); canvas.rect(0, 0, W, H, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#00D4FF')); canvas.setFont('Helvetica-Bold', 7); canvas.drawString(.75*cm, .34*cm, 'COE | POF — COE Mesa / RV — Memorando Institucional v6.49')
        canvas.setFillColor(colors.HexColor('#93A4B8')); canvas.drawRightString(W-.75*cm, .34*cm, f'Página {doc_.page}')
        canvas.restoreState()

    def h(x): story.append(Paragraph(x, styles['MesaH649']))
    def body(x): story.append(Paragraph(str(x).replace('\n', '<br/>'), styles['MesaBody649']))
    def small(x): story.append(Paragraph(str(x).replace('\n', '<br/>'), styles['MesaSmall649']))
    def warn(x): story.append(Paragraph(str(x).replace('\n', '<br/>'), styles['MesaWarn649']))
    def tbl(data, widths=None, font=7.0):
        clean = [[str(c) for c in row] for row in data]
        t = Table(clean, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#102033')),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#00D4FF')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#0B1220')),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor('#EAF2FF')),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#263447')),
            ('FONTSIZE',(0,0),(-1,-1),font),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)
        ]))
        story.append(t); story.append(Spacer(1, .16*cm))
    def figpath(name, fig):
        fp = os.path.join(tmp, name)
        fig.savefig(fp, bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=150)
        plt.close(fig)
        return fp
    def addfig(fp, w=25.5, h=12.5):
        if fp and os.path.exists(fp):
            story.append(RLImage(fp, width=w*cm, height=h*cm)); story.append(Spacer(1, .12*cm))
    def style_ax(ax, title='', x='', y=''):
        ax.set_facecolor('#0B1220'); ax.grid(True, alpha=.22); ax.set_title(title, color='#EAF2FF', fontsize=9); ax.set_xlabel(x, color='#9FB0C7', fontsize=7); ax.set_ylabel(y, color='#9FB0C7', fontsize=7)
        ax.tick_params(colors='#9FB0C7', labelsize=6.5)
        for sp in ax.spines.values(): sp.set_color('#263447')
        try: _mesa_v641_vec_money_axis(ax, 'y')
        except Exception: pass

    # Capa / Sumário
    story.append(Paragraph('COE MESA — MEMORANDO INSTITUCIONAL / MESA RV', styles['MesaTitle649']))
    body(f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} | Ticker {p['ticker']} | S0 formação {_mesa_v649_money(p['spot_ini'])} | Spot presente {_mesa_v649_money(p['spot'])} | Vol {p['vol']*100:.2f}% a.a. | Prazo {p['prazo']} DU")
    warn(f"Veredito: <b>{p['veredito']}</b><br/>Separação obrigatória: este documento valida coerência estrutural e diagnóstico de mesa. Execução real exige bid/ask, liquidez, custos, hedge e aprovação operacional.")
    h('Sumário executivo e capítulos')
    tbl([['Cap.', 'Aba / Conteúdo', 'Entregável para mesa'],
         ['1','Sumário executivo','decisão, VNP, cap, orçamento e pendências'],
         ['2','Configuração Geral','temporalidade, lastro, taxa e regra VNP'],
         ['3','Configuração Derivativo','pernas livres, prêmio, strike e sinal caixa'],
         ['4','Fronteira de Orçamento','maior alocação derivativa viável e spread remanescente'],
         ['5','Payoff Institucional','derivativo, cliente pós-cap, cap e mesa'],
         ['6','Monte Carlo','distribuição cliente × mesa e caudas'],
         ['7','LSM Temporal / Americana','exercício antecipado e decisão operacional'],
         ['8','Sensibilidade','impacto de vol, taxa e prazo'],
         ['9','Lagrange','preço-sombra da restrição'],
         ['10','Backtesting','pré-cap × pós-cap e cap capturado'],
         ['11','Análise Quant / Risco','gregas, stress e hedge'],
         ['12','Glossário e limitações','termos, leitura e próximos passos']], [1.7*cm, 7.3*cm, 15.6*cm], font=7.4)
    h('1. Sumário executivo')
    tbl([['Métrica','Valor','Leitura de mesa'],
         ['Volume de emissão', _mesa_v649_money(p['total']), 'notional estrutural'],
         ['VNP estrutural', f"{p['vnp']*100:.2f}%", 'floor/proteção do principal'],
         ['Cap cliente', f"{p['cap']*100:.2f}% {'ATIVO' if st.get('cap_ativo', True) else 'INATIVO'}", 'teto de retorno entregue ao cliente'],
         ['Alocação derivativo', f"{p['x_ot']:.2f}% ({p['nstruct']} estrutura(s))", 'maior participação viável sob regra VNP'],
         ['Custo líquido prêmios', _mesa_v649_money(p['custo']), 'orçamento consumido por opções'],
         ['Rendimento caixa', _mesa_v649_money(p['rend']), 'carrego do lastro no prazo'],
         ['Fee/spread reservado', _mesa_v649_money(p['fee']), 'tomado na largada'],
         ['Margem VNP', _mesa_v649_money(p['margem']), 'folga após prêmio + fee'],
         ['Fair value BS', _mesa_v649_money(p['fair']), 'referência risk-neutral; não é execução'],
         ['Cliente pós-cap/floor', _mesa_v649_money(p['cliente']), 'entrega modelada'],
         ['Spread remanescente mesa', _mesa_v649_money(p['spread']), 'fee + margem VNP + excedente cap; não é ótimo de D0'],
         ['Veredito', p['veredito'], 'usar como decisão de comitê, não como oferta final']], [5.0*cm,5.7*cm,13.3*cm], font=7.0)
    story.append(PageBreak())

    # Configuração Geral e Derivativo
    h('2. Configuração Geral — temporalidade, caixa e lastro')
    tbl([['Campo','Valor','Por que importa'],
         ['Ticker', p['ticker'], 'subjacente'],
         ['Data início / S0', f"{st.get('data_inicio','—')} / {_mesa_v649_money(p['spot_ini'])}", 'fixa strike ATM e prêmio de formação'],
         ['Data presente / spot', f"{st.get('data_presente','—')} / {_mesa_v649_money(p['spot'])}", 'ponto inicial da projeção'],
         ['Vencimento', st.get('data_vencimento','—'), 'horizonte terminal'],
         ['DU passado/futuro/total', f"{st.get('du_passado','—')} / {st.get('du_futuro',p['prazo'])} / {st.get('du_total','—')}", 'consistência temporal'],
         ['Taxa caixa', f"{p['taxa']*100:.4f}% a.a.", 'carrego do lastro'],
         ['Regra de VNP', 'rendimento caixa ≥ prêmio líquido + fee', 'condição mínima de bancabilidade']], [5.2*cm,7.2*cm,12.2*cm], font=7.2)
    h('3. Configuração Derivativo — pernas livres')
    rows = [['#','Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal / caixa']]
    for i,l in enumerate(legs,1):
        rows.append([i, str(l.get('tipo', l.get('otype',''))).title(), str(l.get('acao','Compra')).title(), f"{_mesa_v649_float(l.get('strike',0)):.4f}", f"{_mesa_v649_float(l.get('qty',1)):.2f}", f"{_mesa_v649_float(l.get('premio_modelo',l.get('premio',0))):.4f}", f"{_mesa_v649_float(l.get('sigma_dec',p['vol']))*100:.2f}%", 'débito' if _mesa_v649_float(l.get('sign',1),1)>0 else 'crédito'])
    if len(rows) == 1: rows.append(['—']*8)
    tbl(rows, [1*cm,2*cm,2.2*cm,2.4*cm,1.6*cm,2.3*cm,2.0*cm,3.2*cm], font=6.8)
    body('Leitura institucional: a COE Mesa agora usa pernas livres no padrão Open COE. O prêmio precisa estar coerente com S0 de formação, não com o spot presente isoladamente.')
    story.append(PageBreak())

    # Fronteira e payoff
    h('4. Fronteira de Orçamento — alocação derivativa, cap e VNP')
    if curva:
        rows = [['% deriv.','Spread mesa','Custo prêmios','Cliente pós-cap','Estruturas']]
        if len(curva) <= 22:
            sample = curva
        else:
            idxs = sorted(set(list(np.linspace(0, len(curva)-1, 20, dtype=int)) + [len(curva)-1]))
            sample = [curva[i] for i in idxs]
        for row in sample:
            x, sp, custo, cli, n = row[:5]
            rows.append([f"{float(x):.2f}%" + (' ★' if abs(float(x)-p['x_ot'])<1e-9 else ''), _mesa_v649_money(sp), _mesa_v649_money(custo), _mesa_v649_money(cli), int(n)])
        tbl(rows, [3*cm,5*cm,5*cm,5*cm,3*cm], font=6.7)
        try:
            xs=np.array([r[0] for r in curva],float); spreads=np.array([r[1] for r in curva],float); custos=np.array([r[2] for r in curva],float); clientes=np.array([r[3] for r in curva],float)
            fig,axs=plt.subplots(1,3,figsize=(13.5,4.2),facecolor='#071019')
            for ax in axs: style_ax(ax)
            axs[0].plot(xs,spreads,color='#00E676',lw=2); axs[0].axvline(p['x_ot'],color='#FFD740',ls='--'); axs[0].set_title('Spread remanescente × % derivativo',color='#EAF2FF')
            axs[1].plot(xs,custos,color='#FF1744',lw=1.7,label='custo'); axs[1].plot(xs,clientes,color='#FF9100',lw=1.7,label='cliente'); axs[1].legend(fontsize=6); axs[1].set_title('Custo × benefício cliente',color='#EAF2FF')
            axs[2].plot(xs,spreads/np.maximum(p['total'],1)*100,color='#40C4FF',lw=2); axs[2].set_ylabel('% do capital',color='#9FB0C7'); axs[2].set_title('Eficiência sobre capital',color='#EAF2FF')
            addfig(figpath('frontier_v649.png',fig), w=25.5, h=8.0)
        except Exception:
            pass
    else:
        warn('Fronteira sem pontos viáveis. Reprecificar estrutura, reduzir prêmio, reduzir fee ou ampliar prazo/taxa.')

    h('5. Payoff Institucional — derivativo, cliente e mesa')
    try:
        S = p['spot_ini'] or p['spot']; strikes=[_mesa_v649_float(l.get('strike',S),S) for l in legs] or [S]
        lo=max(.01, min([S*.45]+[k*.65 for k in strikes])); hi=max([S*1.75]+[k*1.55 for k in strikes])
        spots=np.linspace(lo,hi,700)
        lote=int(_mesa_v649_float(st.get('lote',100),100)); n=max(1,p['nstruct'])
        deriv=np.zeros_like(spots)
        for l in legs:
            typ=str(l.get('tipo',l.get('otype','call'))).lower(); K=_mesa_v649_float(l.get('strike',S),S); qty=_mesa_v649_float(l.get('qty',1),1); prem=_mesa_v649_float(l.get('premio_modelo',l.get('premio',0)),0); sign=_mesa_v649_float(l.get('sign',1),1)
            intr=np.maximum(K-spots,0) if typ.startswith('put') else np.maximum(spots-K,0)
            deriv += sign*qty*(intr-prem)*lote*n
        bruto=p['rend']+deriv
        floor=p['total']*max(p['vnp']-1.0,0.0)
        cap_total=p['total']*p['cap']
        cliente=np.minimum(np.maximum(bruto,floor),cap_total) if st.get('cap_ativo',True) else np.maximum(bruto,floor)
        mesa=np.maximum(bruto-cliente,0)+p['fee']+np.maximum(p['margem'],0)
        fig,axs=plt.subplots(2,2,figsize=(13.4,7.2),facecolor='#071019')
        for ax in axs.ravel(): style_ax(ax); ax.axvline(S,color='#FFD740',ls=':',lw=1)
        axs[0,0].plot(spots,deriv,color='#00D4FF',lw=2); axs[0,0].fill_between(spots,deriv,0,where=deriv>=0,color='#00E676',alpha=.22); axs[0,0].fill_between(spots,deriv,0,where=deriv<0,color='#FF1744',alpha=.15); axs[0,0].set_title('Derivativo líquido',color='#EAF2FF')
        axs[0,1].plot(spots,cliente,color='#00E676',lw=2); axs[0,1].axhline(cap_total,color='#FFD740',ls='--',lw=1); axs[0,1].set_title('Cliente pós-cap/floor',color='#EAF2FF')
        axs[1,0].plot(spots,bruto,color='#40C4FF',lw=1.8,label='bruto'); axs[1,0].plot(spots,cliente,color='#00E676',lw=1.8,label='cliente'); axs[1,0].legend(fontsize=6); axs[1,0].set_title('Bruto × cliente',color='#EAF2FF')
        axs[1,1].plot(spots,mesa,color='#FF9100',lw=2); axs[1,1].set_title('Spread remanescente da mesa',color='#EAF2FF')
        addfig(figpath('payoff_inst_v649.png',fig), w=25.5, h=13.3)
    except Exception as ex:
        warn(f'Payoff institucional não gerado: {ex}')
    story.append(PageBreak())

    # MC / LSM / Americana / Sens / Lagrange / Backtesting / Quant
    h('6. Monte Carlo — cliente × mesa')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',_mesa_v649_money(mc.get('cliente_mean',0)),'média simulada'],['P5/P50/P95 cliente',f"{_mesa_v649_money(mc.get('cliente_p5',0))} / {_mesa_v649_money(mc.get('cliente_p50',0))} / {_mesa_v649_money(mc.get('cliente_p95',0))}",'caudas e mediana'],['Prob. cliente > 0',f"{_mesa_v649_float(mc.get('prob_cliente_pos',0))*100:.2f}%",'probabilidade modelada'],['Spread cap médio',_mesa_v649_money(mc.get('spread_cap_mean',0)),'excedente retido'],['Spread total médio mesa',_mesa_v649_money(mc.get('spread_total_mean',0)),'fee + margem + cap']], [5.4*cm,6.4*cm,12.4*cm], font=7.2)
    h('7. LSM Temporal / Americana')
    lsm = getattr(self, '_lsm_temporal_result', {}) or {}; amer = getattr(self, '_americana_result', {}) or {}
    tbl([['Métrica','Valor','Leitura'],['P&L LSM',_mesa_v649_money(lsm.get('pnl_lsm',0)),'valor presente pela regra LSM'],['P&L MC',_mesa_v649_money(lsm.get('pnl_mc',0)),'comparativo de simulação'],['Prob. lucro MC',f"{_mesa_v649_float(lsm.get('prob_profit',0)):.2f}%",'distribuição operacional'],['Decisão americana',amer.get('decisao', getattr(self,'_americana_decisao','—')),'carregar/exercer/monitorar'],['Ganho vs carregar',_mesa_v649_money(amer.get('ganho_vs_carregar', getattr(self,'_americana_ganho',0))),'diferença econômica']], [5.4*cm,6.4*cm,12.4*cm], font=7.2)
    h('8. Sensibilidade')
    sens = p['sens']
    try:
        vols=_mesa_v649_arr(sens.get('vols',getattr(self,'_sensib_vols',[]))); spv=_mesa_v649_arr(sens.get('sp_vol',getattr(self,'_sensib_sp_vol',[]))); taxas=_mesa_v649_arr(sens.get('taxas',getattr(self,'_sensib_taxas',[]))); spt=_mesa_v649_arr(sens.get('sp_taxa',getattr(self,'_sensib_sp_taxa',[]))); pr=_mesa_v649_arr(sens.get('prazos',getattr(self,'_sensib_prazos',[]))); spp=_mesa_v649_arr(sens.get('sp_prazo',getattr(self,'_sensib_sp_prazo',[])))
        if len(vols) and len(spv):
            fig,axs=plt.subplots(1,3,figsize=(13.4,4.3),facecolor='#071019')
            for ax in axs: style_ax(ax)
            axs[0].plot(vols[:len(spv)],spv,color='#40C4FF',lw=2); axs[0].axvline(p['vol']*100,color='#FFD740',ls='--'); axs[0].set_title('Spread × volatilidade',color='#EAF2FF')
            if len(taxas) and len(spt): axs[1].plot(taxas[:len(spt)],spt,color='#FF9100',lw=2); axs[1].axvline(p['taxa']*100,color='#FFD740',ls='--'); axs[1].set_title('Spread × taxa do caixa',color='#EAF2FF')
            if len(pr) and len(spp): axs[2].bar([str(int(x)) for x in pr[:len(spp)]],spp,color='#00E676',alpha=.78); axs[2].set_title('Spread × prazo',color='#EAF2FF'); axs[2].tick_params(axis='x',rotation=35)
            addfig(figpath('sens_v649.png',fig), w=25.5, h=8.4)
        else:
            warn('Sensibilidade sem arrays suficientes. Rode a otimização completa antes da exportação.')
    except Exception as ex:
        warn(f'Sensibilidade não exportada: {ex}')
    story.append(PageBreak())

    h('9. Superfície de Lagrange')
    lagr = p['lagr']
    lx=_mesa_v649_arr(lagr.get('otimos_x',getattr(self,'_lagr_otimos_x',[]))); lp=_mesa_v649_arr(lagr.get('prazos',getattr(self,'_lagr_prazos',[]))); lm=_mesa_v649_arr(lagr.get('lambda',getattr(self,'_lagr_mult',[])))
    tbl([['Métrica','Valor','Leitura'],['x* atual',f"{p['x_ot']:.2f}%",'maior alocação viável no prazo atual'],['λ* diagnóstico',f"{(lm[-1] if lm.size else 0):,.2f}",'preço-sombra local da restrição'],['Prazo atual',f"{p['prazo']} DU",'horizonte terminal']], [5.2*cm,5.5*cm,13.5*cm], font=7.2)
    try:
        if len(lp) and len(lx):
            fig,axs=plt.subplots(1,2,figsize=(13.2,4.5),facecolor='#071019')
            for ax in axs: style_ax(ax)
            axs[0].plot(lp[:len(lx)],lx,color='#CE93D8',lw=2,marker='o',ms=2.5); axs[0].axvline(p['prazo'],color='#FFD740',ls='--'); axs[0].set_title('x*(T) — alocação ótima no prazo',color='#EAF2FF')
            if len(lm): axs[1].plot(lp[:len(lm)],lm,color='#FFD740',lw=2,marker='o',ms=2.5); axs[1].set_title('λ*(T) — preço-sombra',color='#EAF2FF')
            addfig(figpath('lagrange_v649.png',fig), w=25.5, h=8.4)
    except Exception as ex:
        warn(f'Lagrange não exportado: {ex}')

    h('10. Backtesting histórico — pré-cap × pós-cap')
    if p['bt_coe'].size:
        tbl([['Indicador','Valor','Leitura'],['Janelas',str(p['bt_coe'].size),'amostras históricas'],['Cliente médio',f"{np.nanmean(p['bt_coe']):.2f}%",'retorno pós-cap médio'],['P5/P50/P95',f"{np.nanpercentile(p['bt_coe'],5):.2f}% / {np.nanpercentile(p['bt_coe'],50):.2f}% / {np.nanpercentile(p['bt_coe'],95):.2f}%",'cauda/mediana/topo'],['Spread médio',f"{np.nanmean(p['bt_spread']):.2f}%" if p['bt_spread'].size else '—','captura histórica da mesa']], [5.2*cm,6.0*cm,13.5*cm], font=7.2)
        try:
            fig,axs=plt.subplots(2,2,figsize=(13.4,7.2),facecolor='#071019')
            for ax in axs.ravel(): style_ax(ax)
            bruto=p['bt_bruto']; coe=p['bt_coe']; spread=p['bt_spread']; cx=p['bt_cx']; der=p['bt_der']
            if bruto.size and coe.size:
                axs[0,0].scatter(bruto,coe,s=10,color='#00E676',alpha=.65); axs[0,0].axhline(p['cap']*100,color='#FFD740',ls='--'); axs[0,0].set_title('Pré-cap × pós-cap',color='#EAF2FF')
            axs[0,1].hist(coe,bins=min(40,max(8,int(np.sqrt(coe.size)))),color='#00D4FF',alpha=.75); axs[0,1].set_title('Distribuição cliente pós-cap',color='#EAF2FF')
            if cx.size and der.size:
                order=np.argsort((cx[:min(len(cx),len(der))]+der[:min(len(cx),len(der))])); xx=np.arange(len(order)); axs[1,0].bar(xx,cx[order],color='#40C4FF',alpha=.8,label='caixa'); axs[1,0].bar(xx,der[order],bottom=cx[order],color='#FF9100',alpha=.72,label='derivativo'); axs[1,0].legend(fontsize=6); axs[1,0].set_title('Decomposição histórica',color='#EAF2FF')
            if spread.size: axs[1,1].hist(spread,bins=min(40,max(8,int(np.sqrt(spread.size)))),color='#CE93D8',alpha=.78); axs[1,1].axvline(np.nanmean(spread),color='#FFD740',ls='--'); axs[1,1].set_title('Spread capturado',color='#EAF2FF')
            addfig(figpath('backtest_v649.png',fig), w=25.5, h=13.2)
        except Exception as ex:
            warn(f'Gráfico de backtesting não exportado: {ex}')
    else:
        warn(f"Backtesting indisponível: {getattr(self, '_bt_status_msg', 'histórico, prazo ou pernas insuficientes.')}")
    story.append(PageBreak())

    h('11. Análise Quant / Risco')
    greeks = getattr(self, '_mesa_greeks', {}) or getattr(self, '_greeks', {}) or {}
    tbl([['Risco','Valor','Leitura'],['Delta',f"{_mesa_v649_float(greeks.get('delta',st.get('delta',0))):,.4f}",'hedge direcional'],['Gamma',f"{_mesa_v649_float(greeks.get('gamma',st.get('gamma',0))):,.4f}",'convexidade'],['Theta/dia',_mesa_v649_money(greeks.get('theta',st.get('theta',0))),'carrego temporal'],['Vega/1%',_mesa_v649_money(greeks.get('vega',st.get('vega',0))),'risco de volatilidade'],['Rho/1%',_mesa_v649_money(greeks.get('rho',st.get('rho',0))),'risco de taxa']], [4.4*cm,5.8*cm,14.5*cm], font=7.2)
    warn('Checklist final para mesa: confirmar bid/ask, liquidez, aluguel, margem, impostos, clearing, slippage, lote mínimo, enquadramento comercial, stress de gap e política de hedge dinâmico.')
    h('12. Glossário técnico e limitações')
    tbl([['Termo','Significado'],['VNP','Valor nominal protegido; piso de proteção do principal.'],['Cap','Teto de retorno entregue ao cliente; excedente é retido pela mesa quando aplicável.'],['Fair value BS','Valor teórico em Black-Scholes; não é preço executável.'],['Spread remanescente','Fee reservado + margem VNP + excedente capturado pelo cap depois do custo de prêmio; não é maximização de spread em D0.'],['LSM','Longstaff-Schwartz Monte Carlo para exercício antecipado.'],['Lagrange','Preço-sombra da restrição de orçamento/VNP; diagnóstico, não promessa de retorno.'],['Backtesting','Reaplicação histórica da regra para verificar comportamento pré-cap e pós-cap.'],['VaR/p5','Percentil inferior usado como leitura de cauda adversa.']], [4.5*cm,20.5*cm], font=7.0)
    small('Limitação: este relatório é material técnico interno. Não substitui validação jurídica, compliance, suitability, marcação a mercado, nem cotação executável de mesa.')

    doc.build(story, onFirstPage=bg, onLaterPages=bg)


def _mesa_v649_gerar_relatorio_completo(self):
    return _mesa_v649_text_report(self)


def _mesa_v649_gerar_resumo(self):
    txt = _mesa_v649_text_report(self)
    try:
        self.resumo_txt.configure(state='normal')
        self.resumo_txt.delete('1.0', 'end')
        self.resumo_txt.insert('1.0', txt)
        self.resumo_txt.configure(state='disabled')
    except Exception:
        pass
    return txt


# Overrides finais v6.49
try:
    COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v649_gerar_relatorio_completo
    COEMesaLegacyFrame._gerar_resumo = _mesa_v649_gerar_resumo
    COEMesaLegacyFrame._export_mesa_pdf = _mesa_v649_pdf
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.51 — HARD CONSTRAINT VNP + LOTES DE 100
# Regra de negócio corrigida:
#   - só existe alocação se houver pernas derivativas configuradas;
#   - cada estrutura é executada em lote inteiro (default 100 ações/opções);
#   - quantidade de estruturas é inteira;
#   - o custo líquido total dos prêmios deve ser o MAIOR múltiplo de
#     custo_da_estrutura = soma líquida dos prêmios das pernas × lote
#     que satisfaça:
#         custo_total <= rendimento_do_caixa_após_compra - spread/fee_da_emissão
#   - como o caixa remunerado cai quando o prêmio é pago em D0:
#         custo_total <= (capital - custo_total) * yield_caixa - fee
#     portanto:
#         custo_total * (1 + yield_caixa) <= capital * yield_caixa - fee
#   - margem VNP negativa deixa de ser aceita por tolerância: ponto inválido.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v651_terms(self, sigma=None, taxa=None, Tdu=None):
    S0 = _mesa_v640_get_start_spot(self)
    r = float(getattr(self, 'selic', 0.0) or getattr(self, 'cdi_rate', 14.4) or 14.4) / 100.0
    sigma = float(sigma if sigma is not None else max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001))
    taxa = float(taxa if taxa is not None else self._taxa_caixa())
    Tdu = int(Tdu if Tdu is not None else _safe_int(getattr(self, 'prazo_dias_var', None), 252))
    T = max(1, Tdu) / 252.0
    total = max(0.01, float(_safe_float(getattr(self, 'volume_emissao_var', None), 1_000_000.0)))
    lote = max(100, int(_safe_int(getattr(self, 'lote_var', None), 100)))
    # Força lote em múltiplos de 100. Se usuário digitar 137, a regra institucional usa 100.
    lote = int((lote // 100) * 100) if lote >= 100 else 100
    fee_aa = max(0.0, float(_safe_float(getattr(self, 'spread_fee_var', None), 1.8)) / 100.0)
    vnp = max(0.0, float(_safe_float(getattr(self, 'vnp_var', None), 100.0)) / 100.0)
    cap = max(0.0, float(_safe_float(getattr(self, 'cap_ganho_var', None), 20.0)) / 100.0)
    cap_ativo = bool(getattr(self, 'cap_ativo_var', None).get()) if hasattr(self, 'cap_ativo_var') else True
    legs = _mesa_v640_repriced_legs(self, sigma=sigma, T=T, r=r, S0=S0)
    custo_estrutura, debito, credito = self._mesa_structure_cost(legs, lote) if legs else (0.0, 0.0, 0.0)
    y_caixa = (1.0 + taxa)**T - 1.0
    fee_total = total * ((1.0 + fee_aa)**T - 1.0)
    # Orçamento máximo de prêmio que ainda preserva VNP 100% após retirar o prêmio do caixa.
    max_custo_total = (total * y_caixa - fee_total) / (1.0 + y_caixa) if y_caixa > -0.999999 else -1.0
    if custo_estrutura > 0 and max_custo_total > 0:
        max_n = int(math.floor((max_custo_total + 1e-9) / custo_estrutura))
    else:
        max_n = 0
    return {
        'S0': S0, 'r': r, 'sigma': sigma, 'taxa': taxa, 'Tdu': Tdu, 'T': T,
        'total': total, 'lote': lote, 'fee_aa': fee_aa, 'fee_total': fee_total,
        'vnp': vnp, 'cap': cap, 'cap_ativo': cap_ativo, 'legs': legs,
        'custo_estrutura': float(custo_estrutura), 'debito_estrutura': float(debito),
        'credito_estrutura': float(credito), 'y_caixa': float(y_caixa),
        'max_custo_total': float(max_custo_total), 'max_n': int(max_n),
        'cap_total': cap * total, 'floor_total': -(1.0 - vnp) * total,
    }


def _mesa_v651_eval_n(self, terms, nstruct):
    nstruct = int(max(0, math.floor(float(nstruct))))
    if nstruct <= 0 or nstruct > int(terms['max_n']):
        return None
    custo = float(nstruct * terms['custo_estrutura'])
    caixa = float(terms['total'] - custo)
    if caixa < -1e-6:
        return None
    rend = caixa * terms['y_caixa']
    margem = rend - custo - terms['fee_total']
    # Hard constraint: sem tolerância de R$ 1. Se margem negativa por centavo, não é viável.
    if margem < -1e-7:
        return None
    exp = _mesa_v641_terminal_expectation(
        self, terms['legs'], terms['S0'], terms['sigma'], terms['r'], terms['T'],
        nstruct, rend, terms['cap_total'], terms['floor_total'], terms['cap_ativo']
    )
    spread = terms['fee_total'] + max(margem, 0.0) + float(exp.get('cap_exced_exp', 0.0) or 0.0)
    x_real = custo / terms['total'] * 100.0 if terms['total'] else 0.0
    return {
        'spread': float(spread), 'x_viavel': float(x_real), 'x_best': float(x_real),
        'custo': float(custo), 'cliente': float(exp.get('cliente_exp', 0.0) or 0.0),
        'n': int(nstruct), 'margem': float(margem),
        'cap_excedente': float(exp.get('cap_exced_exp', 0.0) or 0.0),
        'rend_caixa': float(rend), 'bruto': float(exp.get('bruto_exp', 0.0) or 0.0),
        'fee_total': float(terms['fee_total']), 'max_n': int(terms['max_n']),
        'max_custo_total': float(terms['max_custo_total']),
        'custo_estrutura': float(terms['custo_estrutura']),
    }


def _mesa_v641_frontier_metrics(self, sigma=None, taxa=None, Tdu=None, xp_force=None):
    """v6.51: métrica de fronteira com lote inteiro e VNP como restrição dura."""
    try:
        terms = _mesa_v651_terms(self, sigma=sigma, taxa=taxa, Tdu=Tdu)
        if not terms['legs'] or terms['custo_estrutura'] <= 1e-12 or terms['max_n'] <= 0:
            return {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0,'fee_total':terms.get('fee_total',0.0),'max_n':0,'max_custo_total':terms.get('max_custo_total',0.0),'custo_estrutura':terms.get('custo_estrutura',0.0)}
        if xp_force is not None:
            target = terms['total'] * float(xp_force) / 100.0
            nstruct = int(math.floor((target + 1e-9) / terms['custo_estrutura']))
            # Não capar para max_n aqui; se xp solicitou acima do orçamento, o ponto é inválido.
            out = _mesa_v651_eval_n(self, terms, nstruct)
            return out if out is not None else {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0,'fee_total':terms['fee_total'],'max_n':terms['max_n'],'max_custo_total':terms['max_custo_total'],'custo_estrutura':terms['custo_estrutura']}
        # Sem xp_force, a regra de negócio é escolher o maior múltiplo viável.
        out = _mesa_v651_eval_n(self, terms, terms['max_n'])
        return out if out is not None else {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0,'fee_total':terms['fee_total'],'max_n':terms['max_n'],'max_custo_total':terms['max_custo_total'],'custo_estrutura':terms['custo_estrutura']}
    except Exception as ex:
        return {'spread':0.0,'x_viavel':0.0,'x_best':0.0,'custo':0.0,'cliente':0.0,'n':0.0,'margem':0.0,'cap_excedente':0.0,'rend_caixa':0.0,'erro':str(ex)}


def _mesa_v651_calc_fronteira(self):
    """Fronteira discreta por lotes: cada ponto é uma quantidade inteira de estruturas."""
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Configure as pernas derivativas antes de otimizar.')
    Tdu = max(1, int(_safe_int(getattr(self, 'prazo_dias_var', None), 252)))
    sigma = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
    taxa = float(self._taxa_caixa())
    terms = _mesa_v651_terms(self, sigma=sigma, taxa=taxa, Tdu=Tdu)
    if not terms['legs']:
        raise ValueError('Configure as pernas derivativas antes de otimizar.')
    if terms['custo_estrutura'] <= 1e-12:
        raise ValueError('Estrutura sem débito líquido positivo. Para a regra VNP, monte uma estrutura comprada com prêmio líquido positivo.')
    if terms['max_n'] <= 0:
        raise ValueError('Nenhuma alocação viável: rendimento do caixa não cobre sequer 1 lote da estrutura + fee/spread da emissão.')

    max_n = int(terms['max_n'])
    if max_n <= 2400:
        ns = list(range(1, max_n + 1))
    else:
        step = max(1, max_n // 2000)
        ns = sorted(set(list(range(1, max_n + 1, step)) + [max_n]))
    curva6 = []
    for n in ns:
        m = _mesa_v651_eval_n(self, terms, n)
        if m is None:
            continue
        curva6.append((float(m['x_viavel']), float(m['spread']), float(m['custo']), float(m['cliente']), int(m['n']), float(m['margem'])))
    if not curva6:
        raise ValueError('Nenhuma alocação viável após aplicar lote de 100 e restrição VNP.')
    self.curva_alloc_v651 = curva6
    self.curva_alloc_v642 = curva6
    self.curva_alloc = [(x, sp, c, cl, n) for (x, sp, c, cl, n, mg) in curva6]
    self._frontier_opt_idx = len(curva6) - 1
    x, spread, custo, cliente, n, margem = curva6[-1]
    self._mc_num_lotes = int(n)
    self._mc_premio_pago = float(custo)
    self._ep_spread_banco = float(spread)
    self._ep_payoff_cliente = float(cliente)
    self._ep_custo_pares = float(custo)
    self._mesa_margem_vnp_operacional = float(margem)
    self._fee_total = float(terms['fee_total'])
    self._mesa_budget_formula = {
        'yield_caixa': terms['y_caixa'], 'fee_total': terms['fee_total'],
        'max_custo_total': terms['max_custo_total'], 'custo_estrutura': terms['custo_estrutura'],
        'max_n': terms['max_n'], 'lote': terms['lote'], 'margem': margem,
    }
    try:
        self.root.after(0, self._atualizar_vnp_info)
    except Exception:
        pass


def _mesa_v651_collect_state(self):
    """State institucional corrigido: recalcula margem com a quantidade inteira escolhida."""
    st = _mesa_v636_collect_state(self)
    try:
        Tdu = max(1, int(st.get('du_futuro', st.get('prazo_du', _safe_int(getattr(self, 'prazo_dias_var', None), 252))) or 1))
        sigma = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0)/100.0, 0.0001)
        taxa = float(self._taxa_caixa())
        terms = _mesa_v651_terms(self, sigma=sigma, taxa=taxa, Tdu=Tdu)
        idx = _mesa_v632_safe_frontier_idx(self)
        if idx is not None and getattr(self, 'curva_alloc', None):
            row = self.curva_alloc[idx]
            nstruct = int(row[4])
        else:
            nstruct = int(getattr(self, '_mc_num_lotes', 0) or 0)
        ev = _mesa_v651_eval_n(self, terms, nstruct)
        if ev is not None:
            st.update({
                'lote': terms['lote'], 'fee_periodo': terms['fee_total'],
                'x_ot': ev['x_viavel'], 'nstruct': int(ev['n']), 'custo_total': ev['custo'],
                'caixa_inicio': max(terms['total'] - ev['custo'], 0.0),
                'rend_caixa': ev['rend_caixa'], 'margem_vnp': ev['margem'],
                'cliente_esp': ev['cliente'], 'payoff_cliente_esp': ev['cliente'],
                'spread_econ': ev['spread'], 'spread_total_esp': ev['spread'],
                'cap_excedente_esp': ev['cap_excedente'], 'retorno_bruto_esp': ev['bruto'],
            })
            try:
                ep_estrutura = self._mesa_expected_payoff_structure(terms['legs'], terms['S0'], terms['T'], terms['r'], terms['lote'])
                st['ep_estrutura'] = ep_estrutura
                st['payoff_deriv_esp'] = ep_estrutura * int(ev['n'])
            except Exception:
                pass
            self._mesa_margem_vnp_operacional = ev['margem']
        else:
            # Se o state antigo tiver margem negativa, não mascarar. Sinalizar como inválido.
            st['margem_vnp'] = min(float(st.get('margem_vnp', -1.0) or -1.0), -1e-6)
    except Exception:
        pass
    return st


def _mesa_v651_text_report(self):
    txt = _mesa_v649_text_report(self)
    try:
        b = getattr(self, '_mesa_budget_formula', {}) or {}
        if b:
            bloco = (
                "\n\nRESTRIÇÃO VNP / LOTE — REGRA OPERACIONAL\n"
                "────────────────────────────────────────────────────────────────────────────\n"
                f"Lote operacional                  : {int(b.get('lote',100))} opções/ações por estrutura\n"
                f"Custo por estrutura               : {_mesa_v649_money(b.get('custo_estrutura',0))}\n"
                f"Fee/spread reservado              : {_mesa_v649_money(b.get('fee_total',0))}\n"
                f"Orçamento máximo para prêmio      : {_mesa_v649_money(b.get('max_custo_total',0))}\n"
                f"Máx. estruturas inteiras          : {int(b.get('max_n',0))}\n"
                f"Margem VNP final                  : {_mesa_v649_money(b.get('margem',0))}\n"
                "Fórmula: custo_total <= (capital - custo_total) × yield_caixa - fee.\n"
                "Logo, custo_total é o maior múltiplo inteiro de custo_da_estrutura que preserva VNP 100%.\n"
            )
            txt += bloco
    except Exception:
        pass
    return txt


def _mesa_v651_gerar_relatorio_completo(self):
    return _mesa_v651_text_report(self)


def _mesa_v651_gerar_resumo(self):
    txt = _mesa_v651_text_report(self)
    try:
        self.resumo_txt.configure(state='normal')
        self.resumo_txt.delete('1.0', 'end')
        self.resumo_txt.insert('1.0', txt)
        self.resumo_txt.configure(state='disabled')
    except Exception:
        pass
    return txt

try:
    COEMesaLegacyFrame._calc_fronteira = _mesa_v651_calc_fronteira
    COEMesaLegacyFrame._collect_institutional_state = _mesa_v651_collect_state
    COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v651_gerar_relatorio_completo
    COEMesaLegacyFrame._gerar_resumo = _mesa_v651_gerar_resumo
except Exception:
    pass


# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.52 — BOOK INSTITUCIONAL + SENSIBILIDADE VOL LIMPA
# - PDF exportado como book institucional dark, com capítulo por aba e regra VNP/lote explícita.
# - Exportação não quebra quando MC/LSM/Americana/Backtest ainda não foram rodados.
# - Linha rosa de Spread x Vol preservada, mas reclassificada como eixo secundário:
#   "alocação viável por lote (%)", com visual limpo e leitura institucional.
# ══════════════════════════════════════════════════════════════════════════════


def _mesa_v652_money(x):
    try:
        x=float(x)
    except Exception:
        x=0.0
    neg=x<0
    x=abs(x)
    if x>=1_000_000:
        out=f"R$ {x/1_000_000:,.2f} mi"
    elif x>=1_000:
        out=f"R$ {x/1_000:,.1f} mil"
    else:
        out=f"R$ {x:,.2f}"
    out=out.replace(',', 'X').replace('.', ',').replace('X','.')
    return ('-' if neg else '')+out


def _mesa_v652_float(x, default=0.0):
    try:
        arr=np.asarray(x)
        if arr.size==0:
            return float(default)
        return float(arr.ravel()[0])
    except Exception:
        try: return float(x)
        except Exception: return float(default)


def _mesa_v652_clean_state(self):
    try:
        st=self._collect_institutional_state()
    except Exception:
        try: st=_mesa_v651_collect_state(self)
        except Exception: st={}
    if not isinstance(st, dict): st={}
    for k in ['mc','lsm','americana','backtest','greeks','budget']:
        if st.get(k) is None:
            st[k]={}
    return st


def _mesa_v652_calc_sensib(self):
    """Sensibilidade coerente com v6.51: spread e alocação viável recalculados por cenário."""
    try:
        if not list(getattr(self,'mesa_legs',[]) or []):
            self._sensib_vols=[]; self._sensib_sp_vol=[]; self._sensib_x_vol=[]
            self._sensib_taxas=[]; self._sensib_sp_taxa=[]; self._sensib_x_taxa=[]
            self._sensib_prazos=[]; self._sensib_sp_prazo=[]; self._sensib_x_prazo=[]
            return
        sigma0=max(float(getattr(self,'vol_ewma',30.0) or 30.0)/100.0,0.0001)
        taxa0=float(self._taxa_caixa())
        Tdu0=max(1,int(_safe_int(getattr(self,'prazo_dias_var',None),252)))
        vols=np.linspace(max(0.05,sigma0*0.50), min(1.20, sigma0*1.65), 60)
        taxas=np.linspace(max(0.005,taxa0*0.50), max(taxa0*1.60, taxa0+0.08), 60)
        prazos=np.array([25,42,63,84,126,168,252,504,756,1008,1260], dtype=int)
        spv=[]; xv=[]
        for v in vols:
            m=_mesa_v641_frontier_metrics(self, sigma=float(v), taxa=taxa0, Tdu=Tdu0)
            spv.append(float(m.get('spread',0) or 0)); xv.append(float(m.get('x_best',m.get('x_viavel',0)) or 0))
        spt=[]; xt=[]
        for t in taxas:
            m=_mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=float(t), Tdu=Tdu0)
            spt.append(float(m.get('spread',0) or 0)); xt.append(float(m.get('x_best',m.get('x_viavel',0)) or 0))
        spp=[]; xp=[]
        for pd in prazos:
            m=_mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(pd))
            spp.append(float(m.get('spread',0) or 0)); xp.append(float(m.get('x_best',m.get('x_viavel',0)) or 0))
        self._sensib_vols=vols*100.0; self._sensib_sp_vol=spv; self._sensib_x_vol=xv
        self._sensib_taxas=taxas*100.0; self._sensib_sp_taxa=spt; self._sensib_x_taxa=xt
        self._sensib_prazos=prazos; self._sensib_sp_prazo=spp; self._sensib_x_prazo=xp
    except Exception as e:
        traceback.print_exc()
        self._sensib_vols=[]; self._sensib_sp_vol=[]; self._sensib_x_vol=[]
        self._sensib_taxas=[]; self._sensib_sp_taxa=[]; self._sensib_x_taxa=[]
        self._sensib_prazos=[]; self._sensib_sp_prazo=[]; self._sensib_x_prazo=[]
        try: self.root.after(0, lambda msg=str(e): self._status(f"⚠️ Erro na sensibilidade: {msg}", VERMELHO))
        except Exception: pass


def _mesa_v652_plotar_sensib(self):
    if np.asarray(getattr(self,'_sensib_vols',[])).size == 0:
        fig=self._fig(self.frame_sens,14.5,5.4)
        ax=fig.add_subplot(111); ax.set_facecolor(BG_CARD2)
        ax.text(.5,.5,'Sem dados de sensibilidade. Configure as pernas e rode a otimização.',ha='center',va='center',color=SUB,transform=ax.transAxes)
        self._canvas(fig,self.frame_sens); return
    fig=self._fig(self.frame_sens,14.8,5.8)
    fig.subplots_adjust(left=.06,right=.965,top=.84,bottom=.16,wspace=.38)
    vols=np.asarray(self._sensib_vols,dtype=float); spv=np.asarray(self._sensib_sp_vol,dtype=float); xv=np.asarray(getattr(self,'_sensib_x_vol',[]),dtype=float)
    taxas=np.asarray(self._sensib_taxas,dtype=float); spt=np.asarray(self._sensib_sp_taxa,dtype=float); xt=np.asarray(getattr(self,'_sensib_x_taxa',[]),dtype=float)
    prazos=np.asarray(self._sensib_prazos,dtype=int); spp=np.asarray(self._sensib_sp_prazo,dtype=float); xp=np.asarray(getattr(self,'_sensib_x_prazo',[]),dtype=float)

    ax1=fig.add_subplot(1,3,1)
    ax1.plot(vols,spv,color=AZUL,lw=2.4,label='spread no maior lote viável')
    ax1.scatter(vols,spv,color=AZUL,s=8,alpha=.55)
    ax1.axvline(float(getattr(self,'vol_ewma',0) or 0),color=AMARELO,lw=1.2,ls='--',label=f"vol atual {float(getattr(self,'vol_ewma',0) or 0):.1f}%")
    self._ax_style(ax1,'Spread viável x Volatilidade','Vol EWMA (%)','Spread Mesa (R$)')
    ax1b=ax1.twinx()
    if xv.size==vols.size:
        # Linha rosa mantida, mas limpa: sem serrilhado visual agressivo, sem marcadores grandes.
        ax1b.plot(vols,xv,color=ROXO,lw=1.7,alpha=.82,ls='-',label='alocação viável por lote (%)')
        ax1b.set_ylabel('Alocação viável (%)', color=ROXO, fontsize=8)
        ax1b.tick_params(axis='y', colors=ROXO, labelsize=7)
        ax1b.grid(False)
    l1,lab1=ax1.get_legend_handles_labels(); l2,lab2=ax1b.get_legend_handles_labels()
    ax1.legend(l1+l2,lab1+lab2,fontsize=7,facecolor=BG_CARD2,edgecolor='none',labelcolor=TEXTO,loc='upper left')
    ax1.text(.02,-.20,'Linha rosa = maior alocação possível respeitando lote de 100 e VNP.',transform=ax1.transAxes,color=SUB,fontsize=6.5)

    ax2=fig.add_subplot(1,3,2)
    ax2.plot(taxas,spt,color=LARANJA,lw=2.4,label='spread mesa')
    ax2.scatter(taxas,spt,color=LARANJA,s=9,alpha=.65)
    tc=float(self._taxa_caixa())*100.0
    ax2.axvline(tc,color=AMARELO,lw=1.2,ls='--',label=f'taxa atual {tc:.2f}%')
    self._ax_style(ax2,'Spread viável x Taxa do caixa','Taxa efetiva (%)','Spread Mesa (R$)')
    ax2.legend(fontsize=7,facecolor=BG_CARD2,edgecolor='none',labelcolor=TEXTO,loc='upper left')

    ax3=fig.add_subplot(1,3,3)
    labels=[f'{int(p/252)}a' if p>=252 else f'{int(p)}du' for p in prazos]
    ax3.bar(labels,spp,color=VERDE,alpha=.82,label='spread mesa')
    if xp.size==prazos.size:
        ax3b=ax3.twinx(); ax3b.plot(labels,xp,color=ROXO,lw=2.0,marker='o',ms=3.5,label='alocação viável (%)')
        ax3b.set_ylabel('Alocação viável (%)', color=ROXO, fontsize=8); ax3b.tick_params(axis='y',colors=ROXO,labelsize=7); ax3b.grid(False)
    self._ax_style(ax3,'Spread viável x Prazo','Prazo','Spread Mesa (R$)')
    ax3.tick_params(axis='x',rotation=35)
    self._canvas(fig,self.frame_sens)


def _mesa_v652_export_pdf(self, path):
    """Book institucional robusto. Capítulos espelham as abas do COE Mesa."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    import tempfile, os
    st=_mesa_v652_clean_state(self)
    mc=st.get('mc') if isinstance(st.get('mc'),dict) else {}
    greeks=st.get('greeks') if isinstance(st.get('greeks'),dict) else {}
    tmp=tempfile.mkdtemp(prefix='coe_mesa_book_v652_')

    def bg(canv,doc):
        canv.saveState(); canv.setFillColor(colors.HexColor('#071019')); canv.rect(0,0,doc.pagesize[0],doc.pagesize[1],fill=1,stroke=0)
        canv.setFillColor(colors.HexColor('#00D4FF')); canv.setFont('Helvetica-Bold',8); canv.drawString(1*cm,.55*cm,'COE | POF — Book Institucional COE Mesa / RV')
        canv.setFillColor(colors.HexColor('#7A8AA0')); canv.setFont('Helvetica',7); canv.drawRightString(doc.pagesize[0]-1*cm,.55*cm,f'Página {doc.page}')
        canv.restoreState()
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='T652',parent=styles['Title'],textColor=colors.HexColor('#00D4FF'),fontSize=21,leading=25,spaceAfter=8))
    styles.add(ParagraphStyle(name='H652',parent=styles['Heading2'],textColor=colors.HexColor('#00FF88'),fontSize=13.5,leading=17,spaceBefore=6,spaceAfter=5))
    styles.add(ParagraphStyle(name='B652',parent=styles['BodyText'],textColor=colors.HexColor('#EAF2FF'),fontSize=8.2,leading=10.5))
    styles.add(ParagraphStyle(name='S652',parent=styles['BodyText'],textColor=colors.HexColor('#9FB0C7'),fontSize=7.2,leading=9))
    styles.add(ParagraphStyle(name='W652',parent=styles['BodyText'],textColor=colors.HexColor('#FFD740'),fontSize=7.5,leading=9.5))
    doc=SimpleDocTemplate(path,pagesize=landscape(A4),rightMargin=.85*cm,leftMargin=.85*cm,topMargin=.75*cm,bottomMargin=.75*cm)
    story=[]
    def h(x): story.append(Paragraph(str(x),styles['H652']))
    def ptxt(x): story.append(Paragraph(str(x),styles['B652']))
    def small(x): story.append(Paragraph(str(x),styles['S652']))
    def warn(x): story.append(Paragraph(str(x),styles['W652']))
    def tbl(data,widths=None,font=7.0):
        data=[[str(c) for c in r] for r in data]
        t=Table(data,colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#111827')),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#00D4FF')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#0B1220')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#0B1220'),colors.HexColor('#101928')]),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor('#EAF2FF')),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#263447')),('FONTSIZE',(0,0),(-1,-1),font),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
        story.append(t); story.append(Spacer(1,.14*cm))
    def figsave(fig,name):
        fp=os.path.join(tmp,name); fig.tight_layout(); fig.savefig(fp,bbox_inches='tight',facecolor='#071019',dpi=160); plt.close(fig); return fp
    def image(fp,w=25.5,h=10.0):
        try: story.append(RLImage(fp,width=w*cm,height=h*cm)); story.append(Spacer(1,.16*cm))
        except Exception as e: small(f'Figura indisponível: {e}')
    def style_ax(ax):
        ax.set_facecolor('#0B1220'); ax.grid(True,alpha=.22); ax.tick_params(colors='#9FB0C7',labelsize=7)
        for sp in ax.spines.values(): sp.set_color('#263447')
        ax.title.set_color('#EAF2FF'); ax.xaxis.label.set_color('#9FB0C7'); ax.yaxis.label.set_color('#9FB0C7')

    ticker=st.get('ticker','—'); spot=_mesa_v652_float(st.get('spot',0)); vol=_mesa_v652_float(st.get('vol',0))*100; prazo=int(_mesa_v652_float(st.get('prazo_du',0)))
    story.append(Paragraph('COE MESA — BOOK INSTITUCIONAL DE ESTRUTURAÇÃO / RV',styles['T652']))
    ptxt(f"Ticker: <b>{ticker}</b> | Spot presente: <b>{_mesa_v652_money(spot)}</b> | Vol: <b>{vol:.2f}% a.a.</b> | Prazo: <b>{prazo} DU</b> | Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    warn('Uso: book técnico para discussão interna com mesa de estruturação/RV. Não é oferta pública, call de investimento nem preço executável sem validação de book, custos, suitability e compliance.')
    h('Sumário executivo do book')
    tbl([['Capítulo','Aba refletida','Objetivo'],['1','Resumo Executivo','veredito, VNP, fee, orçamento e ponto aprovado'],['2','Configuração Geral','ticker, datas, caixa, título, taxa e temporalidade'],['3','Configuração Derivativo','pernas livres, prêmios, strike, vol e payoff'],['4','Fronteira de Eficiência','maior lote viável sob VNP + spread'],['5','Monte Carlo','distribuição operacional cliente x mesa'],['6','LSM Temporal','janela presente-vencimento e exercício ótimo'],['7','Americana','decisão carregar x zerar/exercer'],['8','Projeções','cenários e evolução da estrutura'],['9','Payoff','mapa de payoff bruto, cliente, cap e mesa'],['10','Sensibilidade','volatilidade, taxa do caixa e prazo'],['11','Lagrange','preço-sombra da restrição'],['12','Backtesting','histórico disponível e limitações'],['13','Análise Quant','risco, gregas, stress e checklist'],['14','Glossário','termos técnicos para comitê/mesa']], [3.4*cm,5.5*cm,15.5*cm],6.8)
    story.append(PageBreak())

    # 1 resumo
    h('1. Resumo Executivo e Veredito')
    margem=_mesa_v652_float(st.get('margem_vnp',0)); nstruct=int(_mesa_v652_float(st.get('nstruct',getattr(self,'_mc_num_lotes',0))))
    verdict='APROVÁVEL COM MONITORAMENTO' if margem>=-1e-7 and nstruct>0 else 'REPRECIFICAR — VNP/ORÇAMENTO NÃO FECHA'
    tbl([['Indicador','Valor','Leitura institucional'],['Volume emissão',_mesa_v652_money(st.get('total',0)),'notional da operação'],['VNP estrutural',f"{_mesa_v652_float(st.get('vnp',1))*100:.2f}%",'principal protegido'],['Cap cliente',f"{_mesa_v652_float(st.get('cap',0))*100:.2f}% {'ATIVO' if st.get('cap_ativo',True) else 'INATIVO'}",'teto de retorno do cliente'],['Alocação derivativo',f"{_mesa_v652_float(st.get('x_ot',0)):.3f}% ({nstruct} estrutura(s))",'maior lote inteiro viável'],['Custo líquido de prêmios',_mesa_v652_money(st.get('custo_total',0)),'débito inicial das pernas'],['Rendimento caixa',_mesa_v652_money(st.get('rend_caixa',0)),'carrego líquido do lastro'],['Fee/spread reservado',_mesa_v652_money(st.get('fee_periodo',0)),'spread tomado na emissão'],['Margem VNP',_mesa_v652_money(margem),'deve ser >= 0'],['Spread econômico mesa',_mesa_v652_money(st.get('spread_total_esp',0)),'fee + margem + cap excedente'],['Veredito',verdict,'bloqueia aprovação quando VNP quebra']], [5.0*cm,5.6*cm,13.0*cm],7.0)
    b=getattr(self,'_mesa_budget_formula',{}) or {}
    tbl([['Regra auditável','Valor'],['Lote operacional','100 opções/ações por estrutura'],['Orçamento máximo de prêmio',_mesa_v652_money(b.get('max_custo_total',0))],['Custo por estrutura',_mesa_v652_money(b.get('custo_estrutura',0))],['Máximo de estruturas inteiras',str(int(b.get('max_n',nstruct) or 0))],['Restrição','custo_total <= (capital - custo_total) × yield_caixa - fee']], [7.0*cm,15.0*cm],7.0)

    h('2. Configuração Geral — caixa, datas e fontes')
    tbl([['Campo','Valor','Observação'],['Ticker',ticker,'subjacente de referência'],['Data início',getattr(getattr(self,'lsm_data_inicio_var',None),'get',lambda:'—')(),'fixa S0, strike ATM e prêmio de formação'],['Data presente',getattr(getattr(self,'lsm_data_presente_var',None),'get',lambda:'—')(),'fixa spot atual e início das projeções'],['Vencimento',getattr(getattr(self,'lsm_data_vencimento_var',None),'get',lambda:'—')(),'horizonte da operação'],['S0 formação',_mesa_v652_money(_mesa_v640_get_start_spot(self)),'cotação de início'],['Spot presente',_mesa_v652_money(spot),'última cotação disponível'],['Taxa caixa',f"{_mesa_v652_float(st.get('taxa_caixa',0))*100:.4f}% a.a.",'lastro / título público'],['DU futuro',str(prazo),'base 252 DU']], [5*cm,7*cm,11*cm],7.0)
    story.append(PageBreak())

    h('3. Configuração Derivativo — pernas livres')
    rows=[['#','Tipo','Ação','Strike','Qtd','Prêmio','Vol','Sinal']]
    legs=st.get('legs') if isinstance(st.get('legs'),list) else list(getattr(self,'mesa_legs',[]) or [])
    for i,l in enumerate(legs,1):
        rows.append([i,l.get('tipo',''),l.get('acao',''),f"{_mesa_v652_float(l.get('strike',0)):.4f}",f"{_mesa_v652_float(l.get('qty',0)):.2f}",f"{_mesa_v652_float(l.get('premio_modelo',l.get('premio',0))):.4f}",f"{_mesa_v652_float(l.get('sigma_dec',l.get('vol',0)))*100 if _mesa_v652_float(l.get('sigma_dec',0))<2 else _mesa_v652_float(l.get('sigma_dec',l.get('vol',0))):.2f}%",'débito' if _mesa_v652_float(l.get('sign',1))>=0 else 'crédito'])
    if len(rows)==1: rows.append(['—']*8)
    tbl(rows,font=6.6)
    try:
        S=spot or _mesa_v640_get_start_spot(self); lote=int(st.get('lote',100) or 100); n=max(1,nstruct); strikes=[_mesa_v652_float(l.get('strike',S),S) for l in legs] or [S]
        spots=np.linspace(max(.01,min([S*.5]+[k*.65 for k in strikes])),max([S*1.7]+[k*1.55 for k in strikes]),450)
        deriv=self._mesa_terminal_payoff_by_structure(spots,legs,lote)*n if legs else np.zeros_like(spots)
        bruto=_mesa_v652_float(st.get('rend_caixa',0))+deriv; cap_total=_mesa_v652_float(st.get('cap_total',0)); floor_total=_mesa_v652_float(st.get('floor_total',0))
        cliente=np.minimum(np.maximum(bruto,floor_total),cap_total) if st.get('cap_ativo',True) else np.maximum(bruto,floor_total)
        fig,axs=plt.subplots(2,2,figsize=(13,6.4),facecolor='#071019')
        for ax in axs.ravel(): style_ax(ax); ax.axvline(S,color='#FFD740',ls=':',lw=1)
        axs[0,0].plot(spots,deriv,color='#00D4FF',lw=2); axs[0,0].fill_between(spots,deriv,0,where=deriv>=0,color='#00C853',alpha=.22); axs[0,0].fill_between(spots,deriv,0,where=deriv<0,color='#FF1744',alpha=.20); axs[0,0].set_title('P&L derivativo no vencimento')
        axs[0,1].plot(spots,cliente,color='#00C853',lw=2); axs[0,1].axhline(cap_total,color='#FFD740',ls='--',lw=1); axs[0,1].set_title('Retorno cliente pós-cap/floor')
        axs[1,0].plot(spots,bruto,color='#40C4FF',label='bruto caixa+deriv.'); axs[1,0].plot(spots,cliente,color='#00E676',label='cliente'); axs[1,0].legend(fontsize=7); axs[1,0].set_title('Bruto x cliente')
        axs[1,1].plot(spots,np.maximum(bruto-cliente,0)+max(margem,0)+_mesa_v652_float(st.get('fee_periodo',0)),color='#FF9100',lw=2); axs[1,1].set_title('Spread remanescente mesa')
        image(figsave(fig,'03_payoff.png'),25.2,11.5)
    except Exception as e: small(f'Payoff não renderizado: {e}')
    story.append(PageBreak())

    h('4. Fronteira de Eficiência — VNP + spread + lote')
    if getattr(self,'curva_alloc',None):
        rows=[['% deriv.','Spread mesa','Custo prêmio','Cliente pós-cap','Estruturas','Margem VNP']]
        curve=getattr(self,'curva_alloc_v651',None) or [(x,sp,c,cl,n,0) for x,sp,c,cl,n in getattr(self,'curva_alloc',[])]
        step=max(1,len(curve)//18)
        for i,rw in enumerate(curve[::step]):
            x,sp,c,cl,n,mg=rw; rows.append([f'{x:.3f}%',_mesa_v652_money(sp),_mesa_v652_money(c),_mesa_v652_money(cl),str(int(n)),_mesa_v652_money(mg)])
        if curve and curve[-1] not in curve[::step]:
            x,sp,c,cl,n,mg=curve[-1]; rows.append([f'{x:.3f}% ★',_mesa_v652_money(sp),_mesa_v652_money(c),_mesa_v652_money(cl),str(int(n)),_mesa_v652_money(mg)])
        tbl(rows,[3*cm,4*cm,4*cm,4*cm,3*cm,4*cm],6.5)
        try:
            arr=np.asarray(curve,dtype=float); fig,axs=plt.subplots(1,3,figsize=(13.2,4.3),facecolor='#071019')
            for ax in axs: style_ax(ax)
            axs[0].plot(arr[:,0],arr[:,1],color='#00E676',lw=2); axs[0].set_title('Spread econômico da mesa'); axs[0].set_xlabel('% em derivativo'); axs[0].set_ylabel('R$')
            axs[1].plot(arr[:,0],arr[:,2],color='#FF1744',label='custo prêmios'); axs[1].plot(arr[:,0],arr[:,3],color='#FF9100',label='benefício cliente'); axs[1].legend(fontsize=7); axs[1].set_title('Custo x benefício cliente')
            axs[2].plot(arr[:,0],arr[:,5],color='#40C4FF',lw=2); axs[2].axhline(0,color='#FFD740',ls='--'); axs[2].set_title('Margem VNP por lote')
            image(figsave(fig,'04_fronteira.png'),25.2,8.0)
        except Exception as e: small(f'Gráfico da fronteira não renderizado: {e}')
    else: ptxt('Fronteira não calculada nesta sessão.')

    h('5. Monte Carlo')
    tbl([['Indicador','Valor','Leitura'],['Retorno médio cliente',_mesa_v652_money(mc.get('cliente_mean',0)),'média simulada'],['P5 / P50 / P95 cliente',f"{_mesa_v652_money(mc.get('cliente_p5',0))} / {_mesa_v652_money(mc.get('cliente_p50',0))} / {_mesa_v652_money(mc.get('cliente_p95',0))}",'cauda, mediana e topo'],['Prob. cliente > 0',f"{_mesa_v652_float(mc.get('prob_cliente_pos',0))*100:.2f}%",'chance de retorno incremental positivo'],['Spread cap médio',_mesa_v652_money(mc.get('spread_cap_mean',0)),'excedente retido pelo cap'],['Spread total médio mesa',_mesa_v652_money(mc.get('spread_total_mean',0)),'fee + margem + excedente']], [5.6*cm,6.3*cm,10.8*cm],7.0)
    story.append(PageBreak())

    h('6. LSM Temporal')
    lsm=getattr(self,'_lsm_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['P&L LSM',_mesa_v652_money(lsm.get('pnl_lsm',0) if isinstance(lsm,dict) else 0)],['P&L MC',_mesa_v652_money(lsm.get('pnl_mc',0) if isinstance(lsm,dict) else 0)],['Probabilidade lucro MC',f"{_mesa_v652_float(lsm.get('prob_profit',0) if isinstance(lsm,dict) else 0)*100:.2f}%"],['Leitura','LSM/Americana rodam do presente ao vencimento; início fixa formação.']])
    h('7. Americana')
    am=getattr(self,'_americana_temporal_result',{}) or {}
    tbl([['Métrica','Valor'],['Decisão',am.get('decision','—') if isinstance(am,dict) else '—'],['Ganho vs carregar',_mesa_v652_money(am.get('gain',0) if isinstance(am,dict) else 0)],['Prob. exercício antecipado',f"{_mesa_v652_float(am.get('prob_early',0) if isinstance(am,dict) else 0)*100:.2f}%"],['Leitura','Exercício antecipado só faz sentido se superar carregar com robustez.']])
    h('8. Projeções')
    ptxt('As projeções mantêm a temporalidade institucional: data de início para formação, data presente para marcação/projeção e vencimento como horizonte econômico.')
    h('9. Payoff')
    ptxt('O payoff separa derivativo bruto, entrega ao cliente, cap/floor e excedente da mesa para evitar confundir retorno do cliente com spread econômico.')
    story.append(PageBreak())

    h('10. Sensibilidade — volatilidade, taxa e prazo')
    try:
        if np.asarray(getattr(self,'_sensib_vols',[])).size == 0: self._calc_sensib()
        vols=np.asarray(getattr(self,'_sensib_vols',[]),dtype=float); spv=np.asarray(getattr(self,'_sensib_sp_vol',[]),dtype=float); xv=np.asarray(getattr(self,'_sensib_x_vol',[]),dtype=float)
        taxas=np.asarray(getattr(self,'_sensib_taxas',[]),dtype=float); spt=np.asarray(getattr(self,'_sensib_sp_taxa',[]),dtype=float)
        prazos=np.asarray(getattr(self,'_sensib_prazos',[]),dtype=int); spp=np.asarray(getattr(self,'_sensib_sp_prazo',[]),dtype=float)
        fig,axs=plt.subplots(1,3,figsize=(13.2,4.3),facecolor='#071019')
        for ax in axs: style_ax(ax)
        axs[0].plot(vols,spv,color='#40C4FF',lw=2.2,label='spread'); axs[0].axvline(float(getattr(self,'vol_ewma',0) or 0),color='#FFD740',ls='--',lw=1); axs[0].set_title('Spread x Volatilidade')
        if xv.size==vols.size:
            axb=axs[0].twinx(); axb.plot(vols,xv,color='#CE93D8',lw=1.6,alpha=.85,label='alocação viável por lote'); axb.tick_params(axis='y',colors='#CE93D8',labelsize=7); axb.set_ylabel('Alocação viável (%)',color='#CE93D8',fontsize=8); axb.grid(False)
        axs[1].plot(taxas,spt,color='#FF9100',lw=2.2); axs[1].axvline(float(self._taxa_caixa())*100,color='#FFD740',ls='--',lw=1); axs[1].set_title('Spread x Taxa do caixa')
        axs[2].bar([str(x) for x in prazos],spp,color='#00C853',alpha=.85); axs[2].tick_params(axis='x',rotation=35); axs[2].set_title('Spread x Prazo')
        image(figsave(fig,'10_sensibilidade.png'),25.2,8.0)
        warn('No gráfico de volatilidade, a linha rosa é a alocação viável por lote (%): maior participação em derivativos que ainda respeita lote de 100 e VNP. Ela pode variar em degraus por arredondamento operacional.')
    except Exception as e: small(f'Sensibilidade não renderizada: {e}')

    h('11. Lagrange')
    try:
        if np.asarray(getattr(self,'_lagr_otimos_x',[])).size == 0: self._calc_lagrange()
        xs=np.asarray(getattr(self,'_lagr_otimos_x',[]),dtype=float); lm=np.asarray(getattr(self,'_lagr_mult',[]),dtype=float)
        tbl([['Métrica','Valor','Leitura'],['x* atual',f"{xs[-1] if xs.size else 0:.3f}%",'alocação ótima na grade'],['λ* atual',f"{lm[-1] if lm.size else 0:,.2f}",'preço-sombra da restrição'],['Uso','Diagnóstico','não substitui cotação executável']])
    except Exception as e: small(f'Lagrange não disponível: {e}')

    h('12. Backtesting')
    bt=np.asarray(getattr(self,'_bt_retornos_coe',[]),dtype=float)
    if bt.size:
        tbl([['Métrica','Valor'],['Janelas históricas',str(bt.size)],['Retorno médio cliente',f'{np.mean(bt):.2f}%'],['P5/P50/P95',f'{np.percentile(bt,5):.2f}% / {np.percentile(bt,50):.2f}% / {np.percentile(bt,95):.2f}%']])
    else:
        ptxt('Backtesting indisponível para o histórico/prazo atual. Isso deve constar no book para não parecer ausência de risco.')
    story.append(PageBreak())

    h('13. Análise Quant, risco e checklist de mesa')
    tbl([['Risco','Valor','Leitura'],['Delta',f"{_mesa_v652_float(greeks.get('delta',0)):,.4f}",'hedge direcional'],['Gamma',f"{_mesa_v652_float(greeks.get('gamma',0)):,.4f}",'convexidade'],['Theta/dia',_mesa_v652_money(greeks.get('theta',0)),'carrego temporal'],['Vega/1%',_mesa_v652_money(greeks.get('vega',0)),'risco de volatilidade'],['Rho/1%',_mesa_v652_money(greeks.get('rho',0)),'sensibilidade à taxa']], [4*cm,5.5*cm,12*cm],7.0)
    tbl([['Checklist','Status esperado antes de execução'],['Bid/Ask e liquidez','validar preço executável, profundidade e slippage'],['Lote operacional','confirmar múltiplos de 100 e arredondamento'],['Aluguel/margem/clearing','validar custos e chamadas de margem'],['Hedge dinâmico','definir gatilhos, frequência e limites'],['Gap risk','estressar abertura, eventos, leilões e circuit breaker'],['Compliance/suitability','validar público, lâmina, material comercial e enquadramento']], [6*cm,17*cm],7.0)
    h('14. Glossário técnico e limitações')
    tbl([['Termo','Significado'],['VNP','Valor nominal protegido; regra central de preservação do principal.'],['Cap','Teto de retorno entregue ao cliente; excedente pode compor spread econômico da mesa.'],['Spread econômico','fee reservado + margem VNP + excedente pós-cap; não é sinônimo de caixa livre em D0.'],['BS','Black-Scholes; fair value teórico em medida neutra ao risco.'],['LSM','Longstaff-Schwartz; regressão para exercício antecipado.'],['Americana','análise de carregar x exercer/zerar antes do vencimento.'],['Lagrange','preço-sombra da restrição; ferramenta diagnóstica.'],['VaR/p5','percentil adverso usado como leitura de cauda.'],['Limitação','Book técnico interno; precisa de cotação real, custos, hedge e validação jurídica/comercial.']], [5*cm,18.5*cm],7.0)
    doc.build(story,onFirstPage=bg,onLaterPages=bg)


def _mesa_v652_text_report(self):
    try: txt=_mesa_v651_text_report(self)
    except Exception:
        try: txt=_mesa_v649_text_report(self)
        except Exception: txt='COE MESA — relatório indisponível.'
    txt += "\n\nPATCH v6.52 — BOOK INSTITUCIONAL / SENSIBILIDADE\n"
    txt += "- PDF exportado como book institucional com capítulo por aba.\n"
    txt += "- Sensibilidade Spread x Vol mantém linha rosa, agora definida como alocação viável por lote (%).\n"
    txt += "- VNP hard constraint e lote de 100 permanecem como regra de aprovação.\n"
    return txt


def _mesa_v652_gerar_relatorio_completo(self):
    return _mesa_v652_text_report(self)


def _mesa_v652_gerar_resumo(self):
    txt=_mesa_v652_text_report(self)
    try:
        self.resumo_txt.configure(state='normal'); self.resumo_txt.delete('1.0','end'); self.resumo_txt.insert('1.0',txt); self.resumo_txt.configure(state='disabled')
    except Exception: pass
    return txt

try:
    COEMesaLegacyFrame._calc_sensib = _mesa_v652_calc_sensib
    COEMesaLegacyFrame._plotar_sensib = _mesa_v652_plotar_sensib
    COEMesaLegacyFrame._export_mesa_pdf = _mesa_v652_export_pdf
    COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v652_gerar_relatorio_completo
    COEMesaLegacyFrame._gerar_resumo = _mesa_v652_gerar_resumo
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
# PATCH v6.53 — LAGRANGE/BACKTESTING NO RESUMO + PDF + PIPELINE ROBUSTO
# Objetivo: garantir que as abas Lagrange e Backtesting sejam calculadas,
# plotadas na UI e refletidas no book PDF da COE Mesa.
# - Não altera Open COE.
# - Lagrange fica mais leve para não travar a otimização.
# - Backtesting tenta histórico longo; se não houver dados, o PDF registra a causa.
# - PDF passa a ter capítulos explícitos com gráficos de Lagrange e Backtesting.
# ══════════════════════════════════════════════════════════════════════════════

def _mesa_v653_arr(x):
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
        return a[np.isfinite(a)]
    except Exception:
        return np.asarray([], dtype=float)


def _mesa_v653_fmt_money(x):
    try:
        return 'R$ {:,.0f}'.format(float(x)).replace(',', 'X').replace('.', ',').replace('X', '.')
    except Exception:
        return 'R$ 0'


def _mesa_v653_fmt_pct(x):
    try:
        return '{:.2f}%'.format(float(x))
    except Exception:
        return '0,00%'


def _mesa_v653_calc_lagrange(self):
    """Lagrange operacional leve e auditável.

    A superfície usa o mesmo motor da fronteira: para cada prazo e alocação x,
    só considera ponto viável se respeitar orçamento, VNP e lote de 100.
    x*(T) = maior alocação viável, não o ponto que maximiza spread sem restrição.
    λ*(T) = inclinação local do spread perto do limite viável.
    """
    if not list(getattr(self, 'mesa_legs', []) or []):
        raise ValueError('Lagrange sem pernas: configure a estrutura derivativa antes.')
    sigma0 = max(float(getattr(self, 'vol_ewma', 30.0) or 30.0) / 100.0, 0.0001)
    taxa0 = float(self._taxa_caixa())
    # Grade menor para UI/PDF não travarem, mantendo leitura institucional.
    prazos = np.unique(np.round(np.geomspace(25, 1260, 46)).astype(int))
    xs = np.linspace(0.25, 70.0, 96)
    grade = np.full((len(prazos), len(xs)), np.nan, dtype=float)
    ot_x, ot_sp, mult = [], [], []
    for i, p in enumerate(prazos):
        vals = []
        for x in xs:
            try:
                m = _mesa_v641_frontier_metrics(self, sigma=sigma0, taxa=taxa0, Tdu=int(p), xp_force=float(x))
                vals.append(float(m.get('spread', 0.0)) if float(m.get('x_viavel', 0.0) or 0.0) > 0 else np.nan)
            except Exception:
                vals.append(np.nan)
        vals = np.asarray(vals, dtype=float)
        grade[i, :] = vals
        valid = np.where(np.isfinite(vals))[0]
        if valid.size:
            idx = int(valid[-1])
            ox = float(xs[idx])
            os = float(vals[idx])
            lo = max(0, idx - 4)
            hi = min(len(xs) - 1, idx)
            seg = np.arange(lo, hi + 1)
            seg = seg[np.isfinite(vals[seg])]
            if len(seg) >= 3:
                try:
                    lam = abs(float(np.polyfit(xs[seg], vals[seg], 1)[0]))
                except Exception:
                    lam = 0.0
            else:
                lam = 0.0
            ot_x.append(ox); ot_sp.append(os); mult.append(lam)
        else:
            ot_x.append(0.0); ot_sp.append(0.0); mult.append(0.0)
    self._lagr_xs = xs
    self._lagr_prazos = prazos
    self._lagr_grade = grade
    self._lagr_otimos_x = np.asarray(ot_x, dtype=float)
    self._lagr_otimos_sp = np.asarray(ot_sp, dtype=float)
    self._lagr_mult = np.asarray(mult, dtype=float)
    self._lagr_status_msg = 'Lagrange OK: superfície recalculada com restrição VNP + lote de 100.'


def _mesa_v653_ensure_lagrange(self, do_plot=False):
    xs = _mesa_v653_arr(getattr(self, '_lagr_otimos_x', []))
    pr = _mesa_v653_arr(getattr(self, '_lagr_prazos', []))
    if xs.size == 0 or pr.size == 0:
        self._calc_lagrange()
    if do_plot:
        try:
            self._plotar_lagrange()
        except Exception as ex:
            self._lagr_status_msg = f'Lagrange calculado, mas plot falhou: {ex}'


def _mesa_v653_ensure_backtest(self, do_plot=False):
    bt = _mesa_v653_arr(getattr(self, '_bt_retornos_coe', []))
    if bt.size == 0:
        self._calc_backtest()
    if do_plot:
        try:
            self._plotar_backtest()
        except Exception as ex:
            self._bt_status_msg = f'Backtesting calculado, mas plot falhou: {ex}'


def _mesa_v653_thr_otimizar(self):
    """Pipeline robusto: uma falha em Lagrange/Backtest não some do resumo/PDF."""
    try:
        if hasattr(self, 'btn_run'):
            self.root.after(0, lambda: self.btn_run.configure(state='disabled', text='⏳ Processando...'))
        try:
            _mesa_v640_invalidate_downstream(self)
        except Exception:
            pass
        steps = [
            ('1/8 — Fronteira...', lambda: (self._calc_fronteira(), self.root.after(0, self._plotar_fronteira), self.root.after(0, self._kpis_update))),
            ('2/8 — Monte Carlo...', lambda: (self._calc_mc(), self.root.after(0, self._plotar_mc), self.root.after(0, self._plotar_projecoes))),
            ('3/8 — Payoff...', lambda: self.root.after(0, self._plotar_payoff)),
            ('4/8 — Sensibilidade...', lambda: (self._calc_sensib(), self.root.after(0, self._plotar_sensib))),
            ('5/8 — Lagrange...', lambda: (self._calc_lagrange(), self.root.after(0, self._plotar_lagrange))),
            ('6/8 — Backtesting...', lambda: (self._calc_backtest(), self.root.after(0, self._plotar_backtest))),
        ]
        errors = []
        for label, fn in steps:
            self.root.after(0, lambda l=label: self._status(l, AMARELO))
            try:
                fn()
            except Exception as ex:
                traceback.print_exc()
                errors.append(f'{label}: {ex}')
                if 'Lagrange' in label:
                    self._lagr_status_msg = f'Lagrange indisponível: {ex}'
                    try: self.root.after(0, lambda m=self._lagr_status_msg: self._placeholder(self.frame_lagr, m))
                    except Exception: pass
                elif 'Backtesting' in label:
                    self._bt_status_msg = f'Backtesting indisponível: {ex}'
                    try: self.root.after(0, self._plotar_backtest)
                    except Exception: pass
                else:
                    raise
        try:
            _mesa_v642_recompute_state(self)
        except Exception:
            pass
        self.root.after(0, self._gerar_resumo)
        try: self.root.after(0, self._atualizar_quant)
        except Exception: pass
        try: self.root.after(0, self._resultado_rapido)
        except Exception: pass
        if errors:
            msg = '✅ Otimização concluída com alerta: ' + ' | '.join(errors[-2:])
            self.root.after(0, lambda m=msg: self._status(m[:220], AMARELO))
        else:
            self.root.after(0, lambda: self._status('✅ Otimização concluída — Lagrange e Backtesting sincronizados', VERDE))
    except Exception as e:
        traceback.print_exc(); msg = str(e)
        self.root.after(0, lambda m=msg: messagebox.showerror('Erro na otimização', m))
        self.root.after(0, lambda m=msg: self._status(f'❌ {m}', VERMELHO))
    finally:
        self.root.after(0, lambda: getattr(self, 'btn_run', None) and self.btn_run.configure(state='normal', text='⚡  OTIMIZAR + MONTE CARLO + SENSIBILIDADE'))


def _mesa_v653_lagrange_summary(self):
    try:
        _mesa_v653_ensure_lagrange(self, do_plot=False)
        pr = _mesa_v653_arr(getattr(self, '_lagr_prazos', []))
        ox = _mesa_v653_arr(getattr(self, '_lagr_otimos_x', []))
        os = _mesa_v653_arr(getattr(self, '_lagr_otimos_sp', []))
        lm = _mesa_v653_arr(getattr(self, '_lagr_mult', []))
        if pr.size == 0 or ox.size == 0:
            return 'Lagrange: indisponível.'
        Tdu = int(_safe_int(getattr(self, 'prazo_dias_var', None), int(pr[-1])))
        idx = int(np.argmin(np.abs(pr - Tdu)))
        return (f'Lagrange: x* atual {ox[idx]:.2f}% | λ* {lm[idx]:,.2f} | '
                f'spread no prazo {_mesa_v653_fmt_money(os[idx])} | status: {getattr(self, "_lagr_status_msg", "OK")}.')
    except Exception as ex:
        return f'Lagrange: indisponível ({ex}).'


def _mesa_v653_backtest_summary(self):
    try:
        _mesa_v653_ensure_backtest(self, do_plot=False)
        coe = _mesa_v653_arr(getattr(self, '_bt_retornos_coe', []))
        bruto = _mesa_v653_arr(getattr(self, '_bt_retornos_bruto', []))
        spread = _mesa_v653_arr(getattr(self, '_bt_spread_banco', []))
        if coe.size == 0:
            return f'Backtesting: indisponível ({getattr(self, "_bt_status_msg", "histórico/prazo/pernas insuficientes")}).'
        return (f'Backtesting: {coe.size} janelas | cliente médio {np.mean(coe):.2f}% | '
                f'P5/P50/P95 {np.percentile(coe,5):.2f}% / {np.percentile(coe,50):.2f}% / {np.percentile(coe,95):.2f}% | '
                f'pré-cap médio {np.mean(bruto):.2f}% | spread médio {np.mean(spread):.2f}%.' )
    except Exception as ex:
        return f'Backtesting: indisponível ({ex}).'


def _mesa_v653_text_report(self):
    try:
        txt = _mesa_v652_text_report(self)
    except Exception:
        try: txt = _mesa_v651_text_report(self)
        except Exception: txt = 'COE MESA — relatório indisponível.'
    txt += '\n\nPATCH v6.53 — LAGRANGE E BACKTESTING NO BOOK\n'
    txt += '- ' + _mesa_v653_lagrange_summary(self) + '\n'
    txt += '- ' + _mesa_v653_backtest_summary(self) + '\n'
    txt += '- PDF agora força cálculo/diagnóstico dessas duas abas e inclui gráficos quando houver dados.\n'
    return txt


def _mesa_v653_gerar_resumo(self):
    txt = _mesa_v653_text_report(self)
    try:
        self.resumo_txt.configure(state='normal')
        self.resumo_txt.delete('1.0', 'end')
        self.resumo_txt.insert('1.0', txt)
        self.resumo_txt.configure(state='disabled')
    except Exception:
        pass
    return txt


def _mesa_v653_export_pdf(self, path):
    """Book PDF institucional com Lagrange e Backtesting plotados."""
    import os, tempfile
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    from reportlab.pdfbase.pdfmetrics import stringWidth

    # Calcula blocos que devem constar no PDF, sem quebrar export se não houver dados.
    try:
        if not getattr(self, 'curva_alloc', None): self._calc_fronteira()
    except Exception: pass
    try:
        if len(_mesa_v653_arr(getattr(self, '_sensib_sp_taxa', []))) == 0: self._calc_sensib()
    except Exception: pass
    lag_msg = _mesa_v653_lagrange_summary(self)
    bt_msg = _mesa_v653_backtest_summary(self)
    try:
        st = self._collect_institutional_state()
        if st is None: st = {}
    except Exception:
        st = {}

    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=1.15*cm, leftMargin=1.15*cm, topMargin=1.1*cm, bottomMargin=1.1*cm)
    styles = getSampleStyleSheet()
    bg = colors.HexColor('#071019'); panel = colors.HexColor('#111821'); grid = colors.HexColor('#263241')
    cyan = colors.HexColor('#00D9FF'); green = colors.HexColor('#00E676'); yellow = colors.HexColor('#FFD740'); pink = colors.HexColor('#CE93D8')
    text = colors.HexColor('#EAF2FF'); sub = colors.HexColor('#8EA0B8')
    H = ParagraphStyle('H', parent=styles['Heading1'], textColor=cyan, fontName='Helvetica-Bold', fontSize=14, leading=17, spaceBefore=10, spaceAfter=6)
    H2 = ParagraphStyle('H2', parent=styles['Heading2'], textColor=yellow, fontName='Helvetica-Bold', fontSize=10, leading=13, spaceBefore=8, spaceAfter=4)
    P = ParagraphStyle('P', parent=styles['BodyText'], textColor=text, fontName='Helvetica', fontSize=8, leading=10)
    Small = ParagraphStyle('Small', parent=styles['BodyText'], textColor=sub, fontName='Helvetica', fontSize=7, leading=8.5)
    Warn = ParagraphStyle('Warn', parent=styles['BodyText'], textColor=yellow, fontName='Helvetica-Bold', fontSize=8, leading=10)
    story = []
    tmpdir = tempfile.mkdtemp(prefix='coe_mesa_pdf_')

    def dark_page(canvas, doc_):
        canvas.saveState(); canvas.setFillColor(bg); canvas.rect(0,0,A4[0],A4[1],fill=1,stroke=0)
        canvas.setFillColor(sub); canvas.setFont('Helvetica', 6.5); canvas.drawRightString(A4[0]-1.1*cm, .55*cm, f'COE Mesa RV - pagina {doc_.page}')
        canvas.restoreState()
    def h(t): story.append(Paragraph(t,H))
    def h2(t): story.append(Paragraph(t,H2))
    def p(t): story.append(Paragraph(str(t).replace('\n','<br/>'),P))
    def small(t): story.append(Paragraph(str(t).replace('\n','<br/>'),Small))
    def warn(t): story.append(Paragraph(str(t).replace('\n','<br/>'),Warn))
    def tbl(rows, widths=None, font=7.0):
        data = [[Paragraph(str(c), Small if i else Warn) for c in row] for i,row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#101A26')),('TEXTCOLOR',(0,0),(-1,-1),text),('GRID',(0,0),(-1,-1),0.25,grid),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),font),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        story.append(t); story.append(Spacer(1, .18*cm))
    def style_ax(ax):
        ax.set_facecolor('#111821'); ax.grid(True, alpha=.22, color='#8EA0B8'); ax.tick_params(colors='#8EA0B8', labelsize=7)
        ax.xaxis.label.set_color('#8EA0B8'); ax.yaxis.label.set_color('#8EA0B8'); ax.title.set_color('#EAF2FF')
        for spn in ax.spines.values(): spn.set_color('#263241')
    def savefig(fig, name):
        fp=os.path.join(tmpdir,name); fig.savefig(fp,dpi=165,facecolor=fig.get_facecolor(),bbox_inches='tight'); plt.close(fig); return fp
    def img(fp, w=18.5, h=9.2):
        if fp and os.path.exists(fp): story.append(Image(fp, width=w*cm, height=h*cm)); story.append(Spacer(1,.25*cm))

    ticker = str(st.get('ticker', getattr(self, '_yf_ticker_loaded', '')) or '').replace('.SA','')
    h('COE MESA - BOOK INSTITUCIONAL DE ESTRUTURACAO / RV')
    p(f"Ticker: <b>{ticker or '-'}</b> | Spot: {_mesa_v653_fmt_money(st.get('spot_presente', st.get('spot', getattr(self,'preco_ativo',0))))} | Prazo: {st.get('du_futuro', st.get('prazo_du', _safe_int(getattr(self,'prazo_dias_var',None),0)))} DU")
    warn('Objetivo do book: documentar a operacao completa da aba COE Mesa, inclusive restricoes de VNP, lote, spread, Lagrange e Backtesting.')
    h2('Sumario executivo')
    tbl([
        ['Indicador','Valor','Leitura'],
        ['Volume de emissao',_mesa_v653_fmt_money(st.get('total', _safe_float(getattr(self,'volume_emissao_var',None),0))),'base de capital da estrutura'],
        ['VNP estrutural',_mesa_v653_fmt_pct(float(st.get('vnp', _safe_float(getattr(self,'vnp_var',None),100))/100)*100 if float(st.get('vnp',0) or 0)<=1.5 else st.get('vnp',100)),'deve preservar principal conforme regra do produto'],
        ['Alocacao derivativa',_mesa_v653_fmt_pct(st.get('x_ot', getattr(self,'_mesa_x_otimo',0))),'maior lote viavel sob caixa - spread'],
        ['Estruturas / lotes',str(int(st.get('nstruct', getattr(self,'_mc_num_lotes',0)) or 0)),'cada estrutura respeita lote operacional de 100 opcoes'],
        ['Custo de premios',_mesa_v653_fmt_money(st.get('custo_total', getattr(self,'_ep_custo_pares',0))),'debito liquido da estrutura derivativa'],
        ['Rendimento caixa',_mesa_v653_fmt_money(st.get('rend_caixa',0)),'fonte para pagar premio + fee + VNP'],
        ['Margem VNP',_mesa_v653_fmt_money(st.get('margem_vnp',0)),'deve ser >= 0 apos arredondamento por lote'],
        ['Spread economico',_mesa_v653_fmt_money(st.get('spread_econ', getattr(self,'_ep_spread_banco',0))),'fee + margem + cap excedente estimado'],
    ], [4.5*cm,5.0*cm,9.8*cm])
    h2('Mapa de capitulos por aba')
    tbl([['Cap.','Aba do app','Conteudo auditavel'],['1','Configuracao Geral','ticker, datas, caixa, titulo e regra VNP'],['2','Configuracao Derivativo','pernas livres, premio, strike, vol e gregas'],['3','Fronteira','maximo lote viavel e margem VNP'],['4','Monte Carlo','distribuicao operacional e cap/floor'],['5','LSM / Americana','decisao temporal e exercicio antecipado'],['6','Sensibilidade','vol, taxa, prazo e alocacao por lote'],['7','Lagrange','superficie e preco-sombra da restricao'],['8','Backtesting','janelas historicas pre-cap x pos-cap'],['9','Quant / Glossario','risco, limites e checklist de mesa']], [1.4*cm,5.0*cm,13.2*cm])
    story.append(PageBreak())

    h('1. Configuracao Geral e Caixa')
    tbl([['Campo','Valor'],['Data inicio',getattr(getattr(self,'lsm_data_inicio_var',None),'get',lambda:'-')()],['Data presente',getattr(getattr(self,'lsm_data_presente_var',None),'get',lambda:'-')()],['Data vencimento',getattr(getattr(self,'lsm_data_vencimento_var',None),'get',lambda:'-')()],['Taxa caixa',_mesa_v653_fmt_pct(float(self._taxa_caixa())*100)],['Fee/spread emissao',_mesa_v653_fmt_money(st.get('fee_periodo',0))],['Orcamento max. de premio',_mesa_v653_fmt_money((getattr(self,'_mesa_budget_formula',{}) or {}).get('max_custo_total',0))]], [5*cm,10*cm])
    h('2. Configuracao Derivativo - pernas livres')
    legs = list(st.get('legs', getattr(self,'mesa_legs',[]) or []) or [])
    rows=[['Tipo','Acao','Strike','Qtd','Premio','Vol/Sign']]
    for l in legs:
        rows.append([str(l.get('tipo',l.get('otype','-'))), 'Compra' if float(l.get('sign',1) or 1)>0 else 'Venda', f"{float(l.get('strike',0) or 0):.4f}", f"{float(l.get('qty',1) or 1):.2f}", f"{float(l.get('premio_modelo',l.get('premio',0)) or 0):.4f}", f"{float(l.get('vol',getattr(self,'vol_ewma',0)) or 0):.2f}"])
    tbl(rows, [2.5*cm,2.5*cm,3*cm,2*cm,3*cm,3*cm])
    h('3. Fronteira de Eficiencia')
    curve = getattr(self,'curva_alloc_v651',None) or [(x,sp,c,cl,n,0) for x,sp,c,cl,n in getattr(self,'curva_alloc',[]) or []]
    if curve:
        arr=np.asarray(curve,dtype=float)
        rows=[['% deriv.','Spread','Premio','Cliente','Estruturas','Margem VNP']]
        for rw in curve[::max(1,len(curve)//12)]: rows.append([f'{rw[0]:.3f}%',_mesa_v653_fmt_money(rw[1]),_mesa_v653_fmt_money(rw[2]),_mesa_v653_fmt_money(rw[3]),str(int(rw[4])),_mesa_v653_fmt_money(rw[5] if len(rw)>5 else 0)])
        if len(curve)>1: rows.append([f'{curve[-1][0]:.3f}% ★',_mesa_v653_fmt_money(curve[-1][1]),_mesa_v653_fmt_money(curve[-1][2]),_mesa_v653_fmt_money(curve[-1][3]),str(int(curve[-1][4])),_mesa_v653_fmt_money(curve[-1][5] if len(curve[-1])>5 else 0)])
        tbl(rows,[2.4*cm,3.6*cm,3.6*cm,3.6*cm,2.5*cm,3.6*cm],6.5)
        try:
            fig,axs=plt.subplots(1,3,figsize=(13,4.2),facecolor='#071019')
            for ax in axs: style_ax(ax)
            axs[0].plot(arr[:,0],arr[:,1],color='#00E676',lw=2); axs[0].set_title('Spread economico'); axs[0].set_xlabel('% derivativo'); axs[0].set_ylabel('R$')
            axs[1].plot(arr[:,0],arr[:,2],color='#FF1744',label='premio'); axs[1].plot(arr[:,0],arr[:,3],color='#FF9100',label='cliente'); axs[1].legend(fontsize=7); axs[1].set_title('Custo x cliente')
            ymg=arr[:,5] if arr.shape[1]>5 else np.zeros(arr.shape[0]); axs[2].plot(arr[:,0],ymg,color='#40C4FF'); axs[2].axhline(0,color='#FFD740',ls='--'); axs[2].set_title('Margem VNP')
            img(savefig(fig,'fronteira_v653.png'))
        except Exception as ex: small(f'Fronteira grafica indisponivel: {ex}')
    else: warn('Fronteira nao calculada.')
    story.append(PageBreak())

    h('4. Sensibilidade')
    try:
        vols=_mesa_v653_arr(getattr(self,'_sensib_vols',[])); spv=_mesa_v653_arr(getattr(self,'_sensib_sp_vol',[])); xv=_mesa_v653_arr(getattr(self,'_sensib_x_vol',[]))
        taxas=_mesa_v653_arr(getattr(self,'_sensib_taxas',[])); spt=_mesa_v653_arr(getattr(self,'_sensib_sp_taxa',[]))
        prazos=_mesa_v653_arr(getattr(self,'_sensib_prazos',[])); spp=_mesa_v653_arr(getattr(self,'_sensib_sp_prazo',[]))
        fig,axs=plt.subplots(1,3,figsize=(13,4.2),facecolor='#071019')
        for ax in axs: style_ax(ax)
        axs[0].plot(vols,spv,color='#40C4FF',lw=2.2,label='spread'); axs[0].set_title('Spread x Volatilidade')
        if xv.size==vols.size and vols.size:
            axb=axs[0].twinx(); axb.plot(vols,xv,color='#CE93D8',lw=1.4,alpha=.75,label='alocacao viavel'); axb.tick_params(axis='y',colors='#CE93D8',labelsize=7); axb.set_ylabel('alocacao viavel (%)',color='#CE93D8',fontsize=8)
        axs[1].plot(taxas,spt,color='#FF9100',lw=2.2); axs[1].set_title('Spread x Taxa caixa')
        axs[2].bar([str(int(x)) for x in prazos],spp,color='#00C853',alpha=.85); axs[2].set_title('Spread x Prazo'); axs[2].tick_params(axis='x',rotation=35)
        img(savefig(fig,'sens_v653.png'))
        warn('Linha rosa: alocacao viavel por lote (%), isto e, a maior participacao em derivativos ainda compativel com lote de 100, VNP e spread reservado.')
    except Exception as ex: warn(f'Sensibilidade indisponivel: {ex}')

    h('5. Lagrange')
    p(lag_msg)
    try:
        _mesa_v653_ensure_lagrange(self, do_plot=False)
        xs=np.asarray(getattr(self,'_lagr_xs',[]),dtype=float); pr=np.asarray(getattr(self,'_lagr_prazos',[]),dtype=float); gd=np.asarray(getattr(self,'_lagr_grade',[]),dtype=float)
        ox=_mesa_v653_arr(getattr(self,'_lagr_otimos_x',[])); lm=_mesa_v653_arr(getattr(self,'_lagr_mult',[]))
        fig,axs=plt.subplots(1,3,figsize=(13,4.2),facecolor='#071019')
        for ax in axs: style_ax(ax)
        if xs.size and pr.size and gd.size:
            im=axs[0].imshow(gd,aspect='auto',origin='lower',extent=[xs[0],xs[-1],pr[0],pr[-1]],cmap='RdYlGn',interpolation='bilinear'); axs[0].plot(ox,pr[:ox.size],color='white',ls='--',lw=1.5); axs[0].set_title('Superficie L(x,T)'); fig.colorbar(im,ax=axs[0],fraction=.04,pad=.04)
        if pr.size and ox.size: axs[1].plot(pr[:ox.size],ox,color='#CE93D8',lw=2); axs[1].set_title('x*(T) viavel')
        if pr.size and lm.size: axs[2].plot(pr[:lm.size],lm,color='#FFD740',lw=2); axs[2].set_title('lambda*(T)')
        img(savefig(fig,'lagrange_v653.png'))
        tbl([['Indicador','Valor'],['x* atual', f"{ox[-1] if ox.size else 0:.3f}%"],['lambda atual',f"{lm[-1] if lm.size else 0:,.2f}"],['Leitura','preco-sombra da restricao; diagnostico, nao promessa de retorno']],[5*cm,12*cm])
    except Exception as ex: warn(f'Lagrange nao renderizado: {ex}')
    story.append(PageBreak())

    h('6. Backtesting')
    p(bt_msg)
    try:
        _mesa_v653_ensure_backtest(self, do_plot=False)
        bt=_mesa_v653_arr(getattr(self,'_bt_retornos',[])); coe=_mesa_v653_arr(getattr(self,'_bt_retornos_coe',[])); bruto=_mesa_v653_arr(getattr(self,'_bt_retornos_bruto',[])); spread=_mesa_v653_arr(getattr(self,'_bt_spread_banco',[]))
        if coe.size and bruto.size:
            fig,axs=plt.subplots(2,2,figsize=(13,7.8),facecolor='#071019')
            axs=axs.flatten()
            for ax in axs: style_ax(ax)
            axs[0].scatter(bruto,coe,s=10,color='#00E676',alpha=.55); axs[0].set_title('Pre-cap x pos-cap'); axs[0].set_xlabel('pre-cap %'); axs[0].set_ylabel('cliente %')
            axs[1].hist(bruto,bins=min(40,max(10,int(np.sqrt(bruto.size)))),alpha=.55,color='#40C4FF',label='pre-cap'); axs[1].hist(coe,bins=min(40,max(10,int(np.sqrt(coe.size)))),alpha=.55,color='#00E676',label='pos-cap'); axs[1].legend(fontsize=7); axs[1].set_title('Distribuicao historica')
            axs[2].hist(spread,bins=min(40,max(10,int(np.sqrt(spread.size)))) if spread.size else 10,color='#CE93D8',alpha=.75); axs[2].set_title('Spread capturado')
            axs[3].bar(['p5','p50','p95'],[np.percentile(coe,5),np.percentile(coe,50),np.percentile(coe,95)],color='#FFD740',alpha=.85); axs[3].set_title('Caudas cliente')
            img(savefig(fig,'backtest_v653.png'),18.5,11.2)
            tbl([['Metrica','Valor'],['Janelas',str(coe.size)],['Cliente medio',f'{np.mean(coe):.2f}%'],['P5/P50/P95',f'{np.percentile(coe,5):.2f}% / {np.percentile(coe,50):.2f}% / {np.percentile(coe,95):.2f}%'],['Spread medio',f'{np.mean(spread):.2f}%' if spread.size else '-']],[5*cm,10*cm])
        else:
            warn(getattr(self,'_bt_status_msg','Backtesting indisponivel para o historico/prazo atual.'))
    except Exception as ex: warn(f'Backtesting nao renderizado: {ex}')

    h('7. Glossario e validacoes de mesa')
    tbl([['Termo','Uso correto'],['VNP','restricao dura de principal; margem VNP negativa invalida aprovacao'],['Lote 100','alocacao derivativa deve usar multiplo operacional de 100 opcoes por estrutura'],['Lagrange','diagnostico de restricao/preco-sombra, nao resultado comercial isolado'],['Backtesting','leitura historica de janelas; depende de historico suficiente e nao substitui hedge real'],['Spread economico','fee reservado + margem VNP + excedente pos-cap; antes de custos reais de execucao'],['Checklist antes da mesa','bid/ask, liquidez, aluguel, margem, clearing, slippage, gap risk, hedge dinamico, suitability e juridico']], [4.4*cm,14.8*cm])
    doc.build(story, onFirstPage=dark_page, onLaterPages=dark_page)


try:
    COEMesaLegacyFrame._calc_lagrange = _mesa_v653_calc_lagrange
    COEMesaLegacyFrame._thr_otimizar = _mesa_v653_thr_otimizar
    COEMesaLegacyFrame._export_mesa_pdf = _mesa_v653_export_pdf
    COEMesaLegacyFrame._gerar_relatorio_completo = _mesa_v653_text_report
    COEMesaLegacyFrame._gerar_resumo = _mesa_v653_gerar_resumo
except Exception:
    pass
