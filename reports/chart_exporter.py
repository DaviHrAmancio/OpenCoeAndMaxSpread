"""Utilidades futuras para exportação de gráficos em alta resolução."""

from pathlib import Path


def save_figure(fig, output_path: str | Path, dpi: int = 300, transparent: bool = False) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", transparent=transparent)
    return output_path
