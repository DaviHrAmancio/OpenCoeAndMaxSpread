"""Utilidades de data."""

from datetime import datetime

def parse_date_yyyy_mm_dd(value: str):
    return datetime.strptime(value, "%Y-%m-%d").date()
