"""Tema visual centralizado para UI e gráficos."""

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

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
