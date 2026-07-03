"""Helpers de UI reutilizáveis."""

import customtkinter as ctk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ui.theme import P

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
