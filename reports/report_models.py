"""Modelos de dados futuros para relatórios."""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ReportMetadata:
    title: str
    ticker: str = ""
    version: str = "3.1-modular"
    generated_at: datetime = datetime.now()
