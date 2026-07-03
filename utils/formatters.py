"""Formatadores numéricos e financeiros."""

def brl(value: float) -> str:
    return f"R$ {value:,.2f}"

def pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"
