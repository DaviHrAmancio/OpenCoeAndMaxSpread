"""Interface COE Mesa integrada ao aplicativo principal.

A janela fica separada do Open COE para não contaminar a operação CPF/open.
O motor está em core.mesa_engine e pode ser testado sem interface.
"""
from __future__ import annotations

import customtkinter as ctk
from tkinter import messagebox
import numpy as np
from matplotlib.figure import Figure

from core.mesa_engine import MesaEngine, MesaParams, MesaResult
from ui.theme import P
from ui.helpers import lbl, h1, h2, caption, entry, card, btn, embed_chart, divider


class MesaWindow(ctk.CTkToplevel):
    def __init__(self, master=None):
        super().__init__(master)
        self.title("COE Mesa — Otimizador de Spread e Emissão")
        self.geometry("1540x920")
        self.minsize(1280, 780)
        self.configure(fg_color=P["bg"])
        self.engine = MesaEngine()
        self.result: MesaResult | None = None
        self._build_header()
        self._build_tabs()

    def _build_header(self):
        hdr = ctk.CTkFrame(self, fg_color=P["panel"], height=58, corner_radius=0)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        lbl(hdr, "◇  COE MESA", size=18, weight="bold", color=P["green"]).pack(side="left", padx=18)
        lbl(hdr, "otimização de spread · emissão · VNP · cap · sensibilidade", size=12, color=P["muted"]).pack(side="left")
        btn(hdr, "⚡ Rodar Mesa", self.run_all, width=150, color=P["green"]).pack(side="right", padx=18, pady=10)

    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(self, fg_color=P["bg"], segmented_button_fg_color=P["panel"],
                                   segmented_button_selected_color=P["green"],
                                   segmented_button_unselected_color=P["panel"], text_color=P["text"])
        self.tabs.pack(fill="both", expand=True, padx=10, pady=8)
        for name in ["⚙️ Configuração", "🎯 Fronteira", "🎲 Monte Carlo", "📉 Payoff", "🔬 Sensibilidade", "∇ Lagrange", "📋 Resumo"]:
            self.tabs.add(name)
        self._tab_config(self.tabs.tab("⚙️ Configuração"))
        self._tab_plot(self.tabs.tab("🎯 Fronteira"), "frame_fronteira", "Execute a mesa para ver a fronteira de eficiência.")
        self._tab_plot(self.tabs.tab("🎲 Monte Carlo"), "frame_mc", "Execute a mesa para ver Monte Carlo.")
        self._tab_plot(self.tabs.tab("📉 Payoff"), "frame_payoff", "Execute a mesa para ver payoff.")
        self._tab_plot(self.tabs.tab("🔬 Sensibilidade"), "frame_sens", "Execute a mesa para ver sensibilidade.")
        self._tab_plot(self.tabs.tab("∇ Lagrange"), "frame_lagrange", "Execute a mesa para ver multiplicador/superfície.")
        self._tab_resumo(self.tabs.tab("📋 Resumo"))

    def _tab_config(self, parent):
        parent.columnconfigure((0,1), weight=1)
        parent.rowconfigure(0, weight=1)
        left = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        right = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(8,4), pady=8)
        right.grid(row=0, column=1, sticky="nsew", padx=(4,8), pady=8)

        b1 = card(left); b1.pack(fill="x", padx=4, pady=4)
        h2(b1, "1. Mercado e emissão").pack(anchor="w", padx=14, pady=(14,4))
        self.ticker = self._field(b1, "Ticker", "PRIO3")
        self.spot = self._field(b1, "Spot/S0", "69.32")
        self.vol = self._field(b1, "Vol anual (%)", "37.34")
        self.taxa_caixa = self._field(b1, "Taxa caixa (% a.a.)", "14.40")
        self.taxa_risco = self._field(b1, "Taxa risco BS/MC (% a.a.)", "14.40")
        self.prazo_du = self._field(b1, "Prazo (dias úteis)", "252")
        self.volume = self._field(b1, "Volume emissão (R$)", "100000000")
        self.valor_cota = self._field(b1, "Valor da cota (R$)", "1000")
        self.lote = self._field(b1, "Lote padrão", "100")

        b2 = card(right); b2.pack(fill="x", padx=4, pady=4)
        h2(b2, "2. Mesa: spread, VNP e cap").pack(anchor="w", padx=14, pady=(14,4))
        self.spread_alvo = self._field(b2, "Spread alvo sobre emissão (%)", "5.00")
        self.vnp = self._field(b2, "VNP protegido (%)", "100")
        self.cap = self._field(b2, "Cap ganho cliente (%)", "20")
        self.cap_ativo = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(b2, text="Aplicar cap ao cliente", variable=self.cap_ativo, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=14, pady=8)
        self.strike_mode = ctk.StringVar(value="ATM")
        ctk.CTkSegmentedButton(b2, values=["ATM", "OTM"], variable=self.strike_mode).pack(anchor="w", padx=14, pady=8)
        self.put_pct = self._field(b2, "OTM Put abaixo do spot (%)", "20")
        self.call_pct = self._field(b2, "OTM Call acima do spot (%)", "20")
        self.pricing_mode = ctk.StringVar(value="BS")
        ctk.CTkSegmentedButton(b2, values=["BS", "Manual"], variable=self.pricing_mode).pack(anchor="w", padx=14, pady=8)
        self.preco_put = self._field(b2, "Preço manual Put", "0")
        self.preco_call = self._field(b2, "Preço manual Call", "0")
        self.n_sims = self._field(b2, "Monte Carlo — simulações", "10000")
        btn(b2, "⚡ Rodar COE Mesa", self.run_all, width=260, color=P["green"]).pack(anchor="w", padx=14, pady=14)

    def _field(self, parent, label, default):
        caption(parent, label).pack(anchor="w", padx=14, pady=(8,0))
        e = entry(parent, default, 220)
        e.pack(anchor="w", padx=14, pady=(0,4))
        return e

    def _tab_plot(self, parent, attr, placeholder):
        frame = ctk.CTkFrame(parent, fg_color=P["panel"], corner_radius=10)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        setattr(self, attr, frame)
        lbl(frame, placeholder, size=13, color=P["muted"]).pack(pady=40)

    def _tab_resumo(self, parent):
        self.resumo = ctk.CTkTextbox(parent, fg_color=P["panel"], text_color=P["text"], font=ctk.CTkFont(family="Courier New", size=12))
        self.resumo.pack(fill="both", expand=True, padx=8, pady=8)
        self.resumo.insert("end", "Execute a mesa para gerar o resumo técnico.\n")

    def _float(self, widget, default=0.0):
        try: return float(widget.get().replace(".", "").replace(",", ".")) if "," in widget.get() and "." in widget.get() else float(widget.get().replace(",", "."))
        except Exception: return default

    def _int(self, widget, default=0):
        try: return int(float(widget.get().replace(",", ".")))
        except Exception: return default

    def params(self) -> MesaParams:
        return MesaParams(
            ticker=self.ticker.get().strip() or "PRIO3",
            spot=self._float(self.spot, 69.32),
            vol=self._float(self.vol, 37.34) / 100,
            taxa_caixa=self._float(self.taxa_caixa, 14.4) / 100,
            taxa_risco=self._float(self.taxa_risco, 14.4) / 100,
            prazo_du=self._int(self.prazo_du, 252),
            volume_emissao=self._float(self.volume, 100_000_000),
            valor_cota=self._float(self.valor_cota, 1000),
            lote=self._int(self.lote, 100),
            spread_alvo_pct=self._float(self.spread_alvo, 5),
            vnp_pct=self._float(self.vnp, 100),
            cap_ganho_pct=self._float(self.cap, 20),
            cap_ativo=bool(self.cap_ativo.get()),
            strike_mode=self.strike_mode.get(),
            put_pct_abaixo=self._float(self.put_pct, 20),
            call_pct_acima=self._float(self.call_pct, 20),
            pricing_mode=self.pricing_mode.get(),
            preco_put_manual=self._float(self.preco_put, 0),
            preco_call_manual=self._float(self.preco_call, 0),
            n_sims=self._int(self.n_sims, 10000),
        )

    def run_all(self):
        try:
            self.result = self.engine.calculate(self.params())
            self._plot_fronteira(); self._plot_mc(); self._plot_payoff(); self._plot_sens(); self._plot_lagrange(); self._write_resumo()
            self.tabs.set("🎯 Fronteira")
        except Exception as e:
            messagebox.showerror("Erro COE Mesa", str(e))

    def _clear(self, frame):
        for w in frame.winfo_children(): w.destroy()

    def _plot_fronteira(self):
        r = self.result; self._clear(self.frame_fronteira)
        fig = Figure(figsize=(10,5), dpi=100, facecolor=P["panel"]); ax = fig.add_subplot(111)
        ax.set_facecolor(P["bg"])
        if r and r.curva_alloc:
            xs = [c[0] for c in r.curva_alloc]; ys = [c[1]/1_000_000 for c in r.curva_alloc]
            ax.plot(xs, ys, marker="o")
            ax.axhline(r.spread_alvo_reais/1_000_000, linestyle="--", label="Spread alvo")
            ax.axvline(r.otimo["alloc_pct"], linestyle="--", label="Ótimo")
            ax.set_title("Fronteira: spread esperado × alocação em derivativos")
            ax.set_xlabel("% da emissão em derivativos"); ax.set_ylabel("Spread esperado (R$ mi)"); ax.legend()
        embed_chart(fig, self.frame_fronteira)

    def _plot_mc(self):
        r = self.result; self._clear(self.frame_mc)
        fig = Figure(figsize=(10,5), dpi=100, facecolor=P["panel"]); ax = fig.add_subplot(111); ax.set_facecolor(P["bg"])
        if r and r.mc:
            ax.hist(r.mc["retorno_cliente"]/r.params.volume_emissao*100, bins=60, alpha=.75, label="Retorno cliente")
            ax.hist(r.mc["spread_banco"]/r.params.volume_emissao*100, bins=60, alpha=.55, label="Spread banco")
            ax.axvline(r.params.cap_ganho_pct, linestyle="--", label="Cap")
            ax.set_title("Monte Carlo — retorno cliente e spread banco")
            ax.set_xlabel("% da emissão"); ax.legend()
        embed_chart(fig, self.frame_mc)

    def _plot_payoff(self):
        r = self.result; self._clear(self.frame_payoff)
        fig = Figure(figsize=(10,5), dpi=100, facecolor=P["panel"]); ax = fig.add_subplot(111); ax.set_facecolor(P["bg"])
        if r and r.otimo:
            s = np.linspace(r.params.spot*0.45, r.params.spot*1.65, 300); kp,kc = r.strikes; pares = r.otimo["n_pares"]
            payoff = (np.maximum(kp-s,0)+np.maximum(s-kc,0))*r.params.lote*pares - r.otimo["custo_derivativo"]
            ax.plot(s, payoff/1_000_000); ax.axhline(0, linestyle="--"); ax.axvline(r.params.spot, linestyle=":")
            ax.set_title("Payoff líquido dos derivativos na alocação ótima"); ax.set_xlabel("Spot no vencimento"); ax.set_ylabel("R$ mi")
        embed_chart(fig, self.frame_payoff)

    def _plot_sens(self):
        r = self.result; self._clear(self.frame_sens)
        fig = Figure(figsize=(10,5), dpi=100, facecolor=P["panel"]); ax = fig.add_subplot(111); ax.set_facecolor(P["bg"])
        if r and r.sensibilidade:
            ax.plot([v*100 for v in r.sensibilidade["vols"]], [x/1_000_000 for x in r.sensibilidade["spread_vol"]], marker="o", label="Vol")
            ax.set_title("Sensibilidade do spread ótimo à volatilidade"); ax.set_xlabel("Vol anual (%)"); ax.set_ylabel("Spread (R$ mi)"); ax.legend()
        embed_chart(fig, self.frame_sens)

    def _plot_lagrange(self):
        r = self.result; self._clear(self.frame_lagrange)
        fig = Figure(figsize=(10,5), dpi=100, facecolor=P["panel"]); ax = fig.add_subplot(111); ax.set_facecolor(P["bg"])
        if r and r.lagrange:
            ax.plot(r.lagrange["xs"], r.lagrange["lambda"], marker="o")
            ax.axvline(r.lagrange["x_otimo"], linestyle="--")
            ax.set_title("Multiplicador aproximado de Lagrange / preço-sombra")
            ax.set_xlabel("% em derivativos"); ax.set_ylabel("dSpread/dAlocação")
        embed_chart(fig, self.frame_lagrange)

    def _write_resumo(self):
        r = self.result; self.resumo.delete("1.0", "end")
        if not r: return
        if not r.otimo:
            self.resumo.insert("end", "SEM OTIMIZAÇÃO VÁLIDA\n\n" + "\n".join(r.alertas)); return
        txt = f"""
COE MESA — RESUMO TÉCNICO
=========================
Ticker: {r.params.ticker}
Spot: R$ {r.params.spot:,.2f}
Vol: {r.params.vol*100:.2f}% a.a.
Prazo: {r.params.prazo_du} DU
Volume emissão: R$ {r.params.volume_emissao:,.2f}
Valor cota: R$ {r.params.valor_cota:,.2f}
Nº cotas: {r.otimo['num_cotas']:,.0f}

SPREAD / VNP / CAP
------------------
Spread alvo: {r.params.spread_alvo_pct:.2f}% = R$ {r.spread_alvo_reais:,.2f}
VNP: {r.params.vnp_pct:.2f}%
Cap cliente: {r.params.cap_ganho_pct:.2f}% {'ATIVO' if r.params.cap_ativo else 'INATIVO'}
VP proteção: R$ {r.vp_protecao:,.2f}
VP spread alvo: R$ {r.vp_spread_alvo:,.2f}
Budget máximo derivativo: R$ {r.budget_derivativo_max:,.2f}

OPÇÕES
------
Strike Put: R$ {r.strikes[0]:,.2f}
Strike Call: R$ {r.strikes[1]:,.2f}
Preço Put: R$ {r.preco_put:,.4f}
Preço Call: R$ {r.preco_call:,.4f}
Custo por par/lote: R$ {r.custo_par:,.2f}

ÓTIMO
-----
Alocação ótima: {r.otimo['alloc_pct']:.2f}% da emissão
Custo real derivativos: R$ {r.otimo['custo_derivativo']:,.2f}
Pares comprados: {r.otimo['n_pares']:,.0f}
Caixa alocado: R$ {r.otimo['caixa_alocado']:,.2f}
Rendimento caixa: R$ {r.otimo['rend_caixa']:,.2f}
E[payoff derivativo]: R$ {r.otimo['ep_payoff_total']:,.2f}
E[retorno cliente]: R$ {r.otimo['retorno_cliente_esperado']:,.2f}
E[spread banco]: R$ {r.otimo['spread_esperado_banco']:,.2f}

MONTE CARLO
-----------
Prob. Put exercida: {r.mc.get('prob_put',0)*100:.2f}%
Prob. Call exercida: {r.mc.get('prob_call',0)*100:.2f}%
Prob. cap acionado: {r.mc.get('prob_cap',0)*100:.2f}%
Retorno cliente médio: R$ {r.mc.get('ret_cliente_medio',0):,.2f}
Spread banco médio: R$ {r.mc.get('spread_medio',0):,.2f}
P95 spread banco: R$ {r.mc.get('p95_spread',0):,.2f}
"""
        self.resumo.insert("end", txt.strip())
