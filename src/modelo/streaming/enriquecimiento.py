"""Datos con los que se enriquece cada lectura del flujo: tipo de cambio EUR/USD en tiempo
real (yfinance) y el momento en que se recibe (fecha, hora y día de la semana)."""
from datetime import datetime

import yfinance as yf


# Usado en: P4 Ej1
def tipo_cambio_eurusd(ticker="EURUSD=X"):
    """Tipo de cambio EUR/USD en tiempo real: último precio del par en Yahoo Finance
    (dólares por cada euro)."""
    # Herramienta IA usada: Claude
    return yf.Ticker(ticker).fast_info["last_price"]


# Usado en: P4 Ej1
def momento_lectura():
    """Fecha, hora y día de la semana del momento actual (el de la lectura).
    dia_semana: 0 = lunes, 1 = martes, ..., 6 = domingo."""
    # Herramienta IA usada: Claude
    now = datetime.now()
    return {"fecha": now.strftime("%Y-%m-%d"),   # YYYY-MM-DD
            "hora": now.strftime("%H:%M:%S"),    # HH:MM:SS
            "dia_semana": now.weekday()}
