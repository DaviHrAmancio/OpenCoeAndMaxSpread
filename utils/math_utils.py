"""Utilidades matemáticas futuras."""

def safe_div(num: float, den: float, default: float = 0.0) -> float:
    return default if den == 0 else num / den
