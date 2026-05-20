"""
TradePre — Flet desktop shell (login + NavigationRail dashboard).

Marshaling rule (threading / watchdog / long jobs):
  Flet 0.8x does not expose ``page.run_thread_safe``. Background threads must schedule
  UI work with ``page.run_task(async_fn, ...)``, which posts coroutines onto the page's
  asyncio loop — the supported pattern for non-blocking updates from watchdog workers.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import csv
import io
import json
import logging
import math
import os
import sys
import threading
import traceback
from datetime import date, datetime, timedelta, time as dtime, timezone
from pathlib import Path
from typing import Any, Callable

import flet as ft
from dotenv import dotenv_values, load_dotenv, set_key

import backtester
import config
import debug_tool
import kite_auth
import run_daily

logger = logging.getLogger("tradepre")
_APP_ID = "TradePre"

try:
    import data_collector
    import feature_engineer
    import label_creator
    import model_trainer
except Exception:  # pragma: no cover
    data_collector = None  # type: ignore[assignment]
    feature_engineer = None  # type: ignore[assignment]
    label_creator = None  # type: ignore[assignment]
    model_trainer = None  # type: ignore[assignment]

_PIPELINE_MODULES_OK = (
    data_collector is not None
    and feature_engineer is not None
    and label_creator is not None
    and model_trainer is not None
)


def _debug_signal_read(symbol: str) -> None:
    """Debug function to see what's actually in JSONL files."""
    import json
    
    print(f"\n{'='*60}")
    print(f"DEBUG SIGNAL READ FOR: '{symbol}'")
    print(f"{'='*60}")
    
    pred_files = [
        Path(config.OUTPUTS_DIR) / "predictions_5min.jsonl",
        Path(config.OUTPUTS_DIR) / "predictions.jsonl"
    ]
    
    for path in pred_files:
        if not path.exists():
            print(f"FILE MISSING: {path}")
            continue
        
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        
        print(f"\nFILE: {path} ({len(lines)} lines)")
        
        for i, line in enumerate(lines[-3:]):  # last 3 lines
            try:
                d = json.loads(line)
                print(f"  Line {len(lines)-3+i}: symbol={d.get('symbol')} "
                      f"signal={d.get('ensemble',{}).get('signal')} "
                      f"ts={str(d.get('timestamp',''))[:16]}")
            except Exception as ex:
                print(f"  Line {len(lines)-3+i}: PARSE ERROR {ex}")
        
        print(f"Looking for: '{symbol}'")
    print(f"{'='*60}\n")
try:
    from utils import is_trading_day, calculate_pivot_levels
except ImportError as _e:
    print(f"utils import failed: {_e}")
    def is_trading_day(*a, **kw):
        return True
    def calculate_pivot_levels(*a, **kw):
        return {}
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# --- Timezone (IST): prefer pytz if installed; else zoneinfo -----------------------------
try:
    import pytz

    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    from zoneinfo import ZoneInfo

    IST = ZoneInfo("Asia/Kolkata")

try:
    from kiteconnect.exceptions import TokenException as KiteTokenException
except Exception:  # pragma: no cover

    class KiteTokenException(Exception):
        """Fallback if kiteconnect is not installed."""

        pass

# --- Absolute paths (avoid cwd surprises) ---------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
_ENV_PATH = Path(config.ENV_PATH).resolve()
_PREDICTIONS_DAILY = (_PROJECT_ROOT / config.PREDICTIONS_JSONL).resolve()
_PREDICTIONS_5MIN = (_PROJECT_ROOT / config.PREDICTIONS_5MIN_JSONL).resolve()
_LOGS_DIR = (_PROJECT_ROOT / config.LOGS_DIR).resolve()
_BACKTEST_DAILY = (_PROJECT_ROOT / config.BACKTEST_SUMMARY_JSON).resolve()
_BACKTEST_5MIN = (_PROJECT_ROOT / config.BACKTEST_SUMMARY_5MIN_JSON).resolve()
_LIVE_ACCURACY = (_PROJECT_ROOT / config.LIVE_ACCURACY_CSV).resolve()
_PREDICTION_HISTORY_CSV = (
    _PROJECT_ROOT / config.OUTPUTS_DIR / "prediction_history.csv"
).resolve()
_FEATURE_IMPORTANCE_DAILY = (_PROJECT_ROOT / config.FEATURE_IMPORTANCE_CSV).resolve()
_VALIDATION_DAILY = (_PROJECT_ROOT / config.VALIDATION_RESULTS_JSON).resolve()

# Tracker outcomes (same file tracker.py appends to)
_TRACKER_CSV = Path(
    getattr(config, "TRACKER_LOG", _LIVE_ACCURACY),
).resolve()

_ASSETS_DIR = _PROJECT_ROOT / "assets"
_CHART_HTML_PATH = _ASSETS_DIR / "chart.html"
_CHART_HTML_SEED_B64 = (
    "PCFET0NUWVBFIGh0bWw+CjxodG1sIGxhbmc9ImVuIj4KPGhlYWQ+CiAgPG1ldGEgY2hhcnNldD0idXRmLTgiIC8+CiAgPG1ldGEgbmFtZT0idmlld3BvcnQiIGNvbnRlbnQ9IndpZHRoPWRldmljZS13aWR0aCwgaW5pdGlhbC1zY2FsZT0xIiAvPgogIDx0aXRsZT5UcmFkZVByZSBjaGFydDwvdGl0bGU+CiAgPHN0eWxlPgogICAgaHRtbCwgYm9keSB7CiAgICAgIG1hcmdpbjogMDsKICAgICAgcGFkZGluZzogMDsKICAgICAgd2lkdGg6IDEwMCU7CiAgICAgIGhlaWdodDogMTAwJTsKICAgICAgYmFja2dyb3VuZDogIzBkMTExNzsKICAgICAgb3ZlcmZsb3c6IGhpZGRlbjsKICAgIH0KICAgICNjaGFydCB7CiAgICAgIHdpZHRoOiAxMDAlOwogICAgICBoZWlnaHQ6IF9fQ0hBUlRfSEVJR0hUX19weDsKICAgIH0KICA8L3N0eWxlPgogIDxzY3JpcHQgc3JjPSJodHRwczovL3VucGtnLmNvbS9saWdodHdlaWdodC1jaGFydHMvZGlzdC9saWdodHdlaWdodC1jaGFydHMuc3RhbmRhbG9uZS5wcm9kdWN0aW9uLmpzIj48L3NjcmlwdD4KPC9oZWFkPgo8Ym9keT4KICA8ZGl2IGlkPSJjaGFydCI+PC9kaXY+CiAgPHNjcmlwdD4KICAgIChmdW5jdGlvbiAoKSB7CiAgICAgIHZhciBDQU5ETEVTID0gX19DQU5ETEVfREFUQV9fOwogICAgICB2YXIgVk9MVU1FUyA9IF9fVk9MVU1FX0RBVEFfXzsKICAgICAgdmFyIFIxID0gX19SMV9fOwogICAgICB2YXIgUElWID0gX19QSVZPVF9fOwogICAgICB2YXIgUzEgPSBfX1MxX187CiAgICAgIHZhciBNQVJLRVJTID0gX19TSUdOQUxfTUFSS0VSU19fOwogICAgICB2YXIgZWwgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgiY2hhcnQiKTsKICAgICAgdmFyIExDID0gd2luZG93LkxpZ2h0d2VpZ2h0Q2hhcnRzOwogICAgICBpZiAoIUxDIHx8ICFlbCkgcmV0dXJuOwogICAgICB2YXIgTGluZVN0eWxlID0gKExDLkxpbmVTdHlsZSAmJiBMQy5MaW5lU3R5bGUuRGFzaGVkKSAhPT0gdW5kZWZpbmVkID8gTEMuTGluZVN0eWxlLkRhc2hlZCA6IDI7CiAgICAgIHZhciBjaGFydCA9IExDLmNyZWF0ZUNoYXJ0KGVsLCB7CiAgICAgICAgbGF5b3V0OiB7CiAgICAgICAgICBiYWNrZ3JvdW5kOiB7IGNvbG9yOiAiIzBkMTExNyIgfSwKICAgICAgICAgIHRleHRDb2xvcjogIiM4Yjk0OWUiCiAgICAgICAgfSwKICAgICAgICBncmlkOiB7CiAgICAgICAgICB2ZXJ0TGluZXM6IHsgY29sb3I6ICIjMjEyNjJkIiB9LAogICAgICAgICAgaG9yekxpbmVzOiB7IGNvbG9yOiAiIzIxMjYyZCIgfQogICAgICAgIH0sCiAgICAgICAgcmlnaHRQcmljZVNjYWxlOiB7CiAgICAgICAgICBib3JkZXJDb2xvcjogIiMzMDM2M2QiCiAgICAgICAgfSwKICAgICAgICB0aW1lU2NhbGU6IHsKICAgICAgICAgIGJvcmRlckNvbG9yOiAiIzMwMzYzZCIsCiAgICAgICAgICB0aW1lVmlzaWJsZTogdHJ1ZSwKICAgICAgICAgIHNlY29uZHNWaXNpYmxlOiBmYWxzZQogICAgICAgIH0sCiAgICAgICAgY3Jvc3NoYWlyOiB7CiAgICAgICAgICBtb2RlOiAxCiAgICAgICAgfQogICAgICB9KTsKICAgICAgZnVuY3Rpb24gYWRkQ2FuZGxlU2VyaWVzKGMsIG9wdHMpIHsKICAgICAgICBpZiAodHlwZW9mIGMuYWRkQ2FuZGxlc3RpY2tTZXJpZXMgPT09ICJmdW5jdGlvbiIpIHJldHVybiBjLmFkZENhbmRsZXN0aWNrU2VyaWVzKG9wdHMpOwogICAgICAgIHJldHVybiBjLmFkZFNlcmllcyhMQy5DYW5kbGVzdGlja1Nlcmllcywgb3B0cyk7CiAgICAgIH0KICAgICAgZnVuY3Rpb24gYWRkSGlzdFNlcmllcyhjLCBvcHRzKSB7CiAgICAgICAgaWYgKHR5cGVvZiBjLmFkZEhpc3RvZ3JhbVNlcmllcyA9PT0gImZ1bmN0aW9uIikgcmV0dXJuIGMuYWRkSGlzdG9ncmFtU2VyaWVzKG9wdHMpOwogICAgICAgIHJldHVybiBjLmFkZFNlcmllcyhMQy5IaXN0b2dyYW1TZXJpZXMsIG9wdHMpOwogICAgICB9CiAgICAgIHZhciBjYW5kbGVTZXJpZXMgPSBhZGRDYW5kbGVTZXJpZXMoY2hhcnQsIHsKICAgICAgICB1cENvbG9yOiAiIzNmYjk1MCIsCiAgICAgICAgZG93bkNvbG9yOiAiI2Y4NTE0OSIsCiAgICAgICAgYm9yZGVyVmlzaWJsZTogZmFsc2UsCiAgICAgICAgd2lja1VwQ29sb3I6ICIjM2ZiOTUwIiwKICAgICAgICB3aWNrRG93bkNvbG9yOiAiI2Y4NTE0OSIKICAgICAgfSk7CiAgICAgIHZhciB2b2x1bWVTZXJpZXMgPSBhZGRIaXN0U2VyaWVzKGNoYXJ0LCB7CiAgICAgICAgcHJpY2VGb3JtYXQ6IHsgdHlwZTogInZvbHVtZSIgfSwKICAgICAgICBwcmljZVNjYWxlSWQ6ICIiLAogICAgICAgIHNjYWxlTWFyZ2luczogeyB0b3A6IDAuOCwgYm90dG9tOiAwIH0KICAgICAgfSk7CiAgICAgIGNhbmRsZVNlcmllcy5wcmljZVNjYWxlKCkuYXBwbHlPcHRpb25zKHsKICAgICAgICBzY2FsZU1hcmdpbnM6IHsgdG9wOiAwLjEsIGJvdHRvbTogMC4yIH0KICAgICAgfSk7CiAgICAgIGNhbmRsZVNlcmllcy5zZXREYXRhKENBTkRMRVMpOwogICAgICB2b2x1bWVTZXJpZXMuc2V0RGF0YShWT0xVTUVTKTsKICAgICAgaWYgKFIxID4gMCkgewogICAgICAgIGNhbmRsZVNlcmllcy5jcmVhdGVQcmljZUxpbmUoewogICAgICAgICAgcHJpY2U6IFIxLAogICAgICAgICAgY29sb3I6ICIjM2ZiOTUwIiwKICAgICAgICAgIGxpbmVXaWR0aDogMSwKICAgICAgICAgIGxpbmVTdHlsZTogTGluZVN0eWxlLAogICAgICAgICAgYXhpc0xhYmVsVmlzaWJsZTogdHJ1ZSwKICAgICAgICAgIHRpdGxlOiAiUjEiCiAgICAgICAgfSk7CiAgICAgIH0KICAgICAgaWYgKFBJViA+IDApIHsKICAgICAgICBjYW5kbGVTZXJpZXMuY3JlYXRlUHJpY2VMaW5lKHsKICAgICAgICAgIHByaWNlOiBQSVYsCiAgICAgICAgICBjb2xvcjogIiM1OGE2ZmYiLAogICAgICAgICAgbGluZVdpZHRoOiAxLAogICAgICAgICAgbGluZVN0eWxlOiBMaW5lU3R5bGUsCiAgICAgICAgICBheGlzTGFiZWxWaXNpYmxlOiB0cnVlLAogICAgICAgICAgdGl0bGU6ICJQIgogICAgICAgIH0pOwogICAgICB9CiAgICAgIGlmIChTMSA+IDApIHsKICAgICAgICBjYW5kbGVTZXJpZXMuY3JlYXRlUHJpY2VMaW5lKHsKICAgICAgICAgIHByaWNlOiBTMSwKICAgICAgICAgIGNvbG9yOiAiI2Y4NTE0OSIsCiAgICAgICAgICBsaW5lV2lkdGg6IDEsCiAgICAgICAgICBsaW5lU3R5bGU6IExpbmVTdHlsZSwKICAgICAgICAgIGF4aXNMYWJlbFZpc2libGU6IHRydWUsCiAgICAgICAgICB0aXRsZTogIlMxIgogICAgICAgIH0pOwogICAgICB9CiAgICAgIGlmIChNQVJLRVJTICYmIE1BUktFUlMubGVuZ3RoKSB7CiAgICAgICAgY2FuZGxlU2VyaWVzLnNldE1hcmtlcnMoTUFSS0VSUyk7CiAgICAgIH0KICAgICAgY2hhcnQudGltZVNjYWxlKCkuZml0Q29udGVudCgpOwogICAgfSkoKTsKICA8L3NjcmlwdD4KPC9ib2R5Pgo8L2h0bWw+Cg=="
)
_CHART_HTML_SEED = base64.b64decode(_CHART_HTML_SEED_B64).decode("utf-8")


def _chart_html_template_str() -> str:
    if _CHART_HTML_PATH.is_file():
        try:
            t = _CHART_HTML_PATH.read_text(encoding="utf-8")
        except OSError:
            t = ""
        if "__CANDLE_DATA__" in t:
            return t
    return _CHART_HTML_SEED


def _render_mpl_chart(
    candles: list[dict],
    r1: float,
    pivot: float, 
    s1: float,
    signal: str | None = None,
    width_px: int = None,
    height_px: int = None
) -> str | None:
    width_px = width_px or config.DETAIL_CHART_WIDTH_PX
    height_px = height_px or config.DETAIL_CHART_HEIGHT_PX
    """
    Renders candlestick chart to PNG using 
    mplfinance. Returns base64 data URI string
    or None on failure.
    """
    try:
        import mplfinance as mpf
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import io, base64

        if not candles or len(candles) < 2:
            return None

        df = pd.DataFrame(candles)
        df["time"] = pd.to_datetime(
            df["time"], unit="s", utc=True
        ).dt.tz_convert("Asia/Kolkata")
        df.set_index("time", inplace=True)
        df = df.rename(columns={
            "open": "Open", "high": "High",
            "low": "Low", "close": "Close",
            "volume": "Volume"
        })
        
        # BUG 3 FIX: Ensure Volume column exists and has no NaN/zero values
        if "Volume" not in df.columns or df["Volume"].isna().all():
            df["Volume"] = 0.0
        else:
            df["Volume"] = df["Volume"].fillna(0.0)
        df["Volume"] = df["Volume"].astype(float)
        
        df = df[["Open","High","Low",
                 "Close","Volume"]].dropna(subset=["Open","High","Low","Close"])

        today_ist = datetime.now(IST).date()
        df = df[df.index.date == today_ist]
        
        # BUG 5 FIX: Filter candles to start at/after 9:15 AM
        df = df[df.index.time >= dtime(9, 15)]
        
        if len(df) < 2:
            return None
        
        # BUG 5 FIX: Remove first candle if it has abnormal range (>3x average)
        avg_range = (df["High"] - df["Low"]).mean()
        if avg_range > 0:
            df = df[(df["High"] - df["Low"]) <= avg_range * 3]
        
        if len(df) < 2:
            return None

        dpi = 90
        fig_w = width_px / dpi
        fig_h = height_px / dpi

        mc = mpf.make_marketcolors(
            up="#3fb950", down="#f85149",
            wick={"up":"#3fb950","down":"#f85149"},
            edge={"up":"#3fb950","down":"#f85149"},
            volume={"up":"#3fb95040",
                    "down":"#f8514940"}
        )
        style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mc,
            facecolor="#0d1117",
            figcolor="#0d1117",
            gridcolor="#21262d",
            gridstyle="--",
            gridaxis="both",
            y_on_right=True,
            rc={
                "axes.labelcolor": "#8b949e",
                "xtick.color": "#8b949e",
                "ytick.color": "#8b949e",
                "font.size": 9
            }
        )

        # BUG 4 FIX: Pivot horizontal lines with proper filtering and parallel lists
        hlines_data = []
        hlines_colors = []
        hlines_styles = []
        hlines_widths = []
        
        if r1 and r1 > 0:
            hlines_data.append(float(r1))
            hlines_colors.append("#3fb950")
            hlines_styles.append("--")
            hlines_widths.append(1.0)
        
        if pivot and pivot > 0:
            hlines_data.append(float(pivot))
            hlines_colors.append("#58a6ff")
            hlines_styles.append("--")
            hlines_widths.append(1.0)
        
        if s1 and s1 > 0:
            hlines_data.append(float(s1))
            hlines_colors.append("#f85149")
            hlines_styles.append("--")
            hlines_widths.append(1.0)
        
        hline_kwargs = {}
        if len(hlines_data) >= 1:
            hline_kwargs["hlines"] = dict(
                hlines=hlines_data,
                colors=hlines_colors,
                linestyle=hlines_styles,
                linewidths=hlines_widths
            )

        # Signal marker
        apds = []
        if signal in ("BULLISH", "BEARISH") \
            and len(df) > 0:
            marker_data = [float("nan")] * len(df)
            marker_data[-1] = float(
                df["Low"].iloc[-1] * 0.998
                if signal == "BULLISH"
                else df["High"].iloc[-1] * 1.002
            )
            apds.append(mpf.make_addplot(
                marker_data,
                type="scatter",
                markersize=80,
                marker="^" if signal=="BULLISH" 
                       else "v",
                color="#3fb950" if signal=="BULLISH"
                     else "#f85149"
            ))

        buf = io.BytesIO()
        plot_kwargs = dict(
            type="candle",
            style=style,
            volume=True,
            figsize=(fig_w, fig_h),
            tight_layout=True,
        )

        if apds:
            plot_kwargs["addplot"] = apds

        if hline_kwargs:
            plot_kwargs.update(hline_kwargs)

        fig, axes = mpf.plot(df, **plot_kwargs, returnfig=True)

        for ax in (axes if isinstance(axes, (list, tuple)) else [axes]):
            ax.set_ylabel("")
            ax.yaxis.set_label_text("")

        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0,
            facecolor="#0d1117",
        )
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(
            buf.read()
        ).decode()
        return f"data:image/png;base64,{b64}"

    except Exception as ex:
        print(f"Chart render failed: {ex}")
        return None


def _hist_row_to_lwc_candle(r: dict[str, Any]) -> dict[str, Any] | None:
    d = r.get("date")
    if isinstance(d, datetime):
        if d.tzinfo is None:
            if hasattr(IST, "localize"):
                dt = IST.localize(d)  # type: ignore[union-attr]
            else:
                dt = d.replace(tzinfo=IST)
        else:
            dt = d.astimezone(IST)
    elif isinstance(d, date):
        naive_dt = datetime.combine(d, dtime.min)
        if hasattr(IST, "localize"):
            dt = IST.localize(naive_dt)  # type: ignore[union-attr]
        else:
            dt = naive_dt.replace(tzinfo=IST)
    else:
        return None
    t = int(dt.timestamp())
    o = float(r.get("open") or 0.0)
    hi = float(r.get("high") or 0.0)
    lo = float(r.get("low") or 0.0)
    c = float(r.get("close") or 0.0)
    if not (o and hi and lo and c):
        return None
    v = float(r.get("volume") or 0.0)
    return {"time": t, "open": o, "high": hi, "low": lo, "close": c, "volume": v}


def generate_chart_html(
    candles: list[dict[str, Any]],
    r1: float,
    pivot: float,
    s1: float,
    signal: str | None = None,
    height: int = None,
) -> str:
    height = height or config.DETAIL_CHART_HEIGHT_PX
    """Write ``assets/chart.html`` from the Lightweight Charts template; return absolute path."""
    os.makedirs(_ASSETS_DIR, exist_ok=True)
    tpl = _chart_html_template_str()
    vols: list[dict[str, Any]] = []
    candle_js: list[dict[str, Any]] = []
    for c in candles:
        t = int(c["time"])
        o = float(c["open"])
        hi = float(c["high"])
        lo = float(c["low"])
        cl = float(c["close"])
        v = float(c.get("volume", 0.0))
        col = "#3fb950" if cl >= o else "#f85149"
        vols.append({"time": t, "value": v, "color": col})
        candle_js.append({"time": t, "open": o, "high": hi, "low": lo, "close": cl})
    markers: list[dict[str, Any]] = []
    if signal in ("BULLISH", "BEARISH") and candle_js:
        last_t = int(candle_js[-1]["time"])
        if signal == "BULLISH":
            markers.append(
                {
                    "time": last_t,
                    "position": "belowBar",
                    "color": "#3fb950",
                    "shape": "arrowUp",
                    "text": "BUL",
                }
            )
        else:
            markers.append(
                {
                    "time": last_t,
                    "position": "aboveBar",
                    "color": "#f85149",
                    "shape": "arrowDown",
                    "text": "BEA",
                }
            )
    out = tpl
    out = out.replace("__CANDLE_DATA__", json.dumps(candle_js))
    out = out.replace("__VOLUME_DATA__", json.dumps(vols))
    out = out.replace("__R1__", str(float(r1)))
    out = out.replace("__PIVOT__", str(float(pivot)))
    out = out.replace("__S1__", str(float(s1)))
    out = out.replace("__SIGNAL_MARKERS__", json.dumps(markers))
    out = out.replace("__CHART_HEIGHT__", str(int(height)))
    _CHART_HTML_PATH.write_text(out, encoding="utf-8")
    return str(_CHART_HTML_PATH.resolve())


def _seconds_until_next_5min_wall() -> int:
    now = datetime.now(IST)
    sec = now.second + now.microsecond / 1e6
    elapsed = (now.minute % 5) * 60 + sec
    return int(max(1.0, 5 * 60 - elapsed))


# --- User overrides (app-only persistence; config.py unchanged) -------------------------
_USER_SETTINGS_JSON = _PROJECT_ROOT / "user_settings.json"
_STOCKS_JSON = _PROJECT_ROOT / "stocks.json"

# Merged symbol universe (config + ``stocks.json``); same list object as ``st["all_symbols"]`` after ``main`` boots.
_APP_SYMBOLS: list[str] = []

# --- Watchlist UI + Zerodha instrument cache (session) ----------------------------------
_WATCHLIST_JSON = _PROJECT_ROOT / "watchlist.json"
_INSTRUMENTS_CACHE: list[dict[str, Any]] = []
_INSTRUMENTS_CACHE_LOCK = threading.Lock()
_LTP_LAST_SNAPSHOT: dict[int, float] = {}


def _load_watchlist_file() -> list[dict[str, Any]]:
    """``watchlist.json`` at project root (same dir as ``__file__``): list of stock dicts."""
    try:
        raw = _read_json(_WATCHLIST_JSON)
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        for x in raw:
            if not isinstance(x, dict):
                continue
            sym = str(x.get("symbol", "")).strip().upper()
            if not sym:
                continue
            try:
                tok = int(x.get("instrument_token"))
            except (TypeError, ValueError):
                continue
            ex = str(x.get("exchange", "NSE")).strip().upper() or "NSE"
            tsym = str(x.get("tradingsymbol") or sym).strip().upper()
            out.append({"symbol": sym, "instrument_token": tok, "exchange": ex, "tradingsymbol": tsym})
        return out
    except Exception:
        traceback.print_exc()
        return []


def _save_watchlist_file(rows: list[dict[str, Any]]) -> None:
    _WATCHLIST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(_WATCHLIST_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


_SETTINGS_KEYS: tuple[str, ...] = (
    "LABEL_HORIZON",
    "LEVEL_TOUCH_BUFFER",
    "CONFIDENCE_THRESHOLD",
    "HIGH_CONFIDENCE",
    "ENSEMBLE_AGREEMENT_MIN",
    "WALK_FORWARD_FOLDS",
    "WALK_FORWARD_FOLDS_INTRADAY",
    "TEST_SPLIT_DAYS",
    "WARMUP_ROWS",
)

# --- Token cache + API key sidecar (app.py only) ----------------------------------------
TOKEN_TTL_HOURS = 24
TOKEN_SAFETY_BUFFER_HOURS = 1
_USER_API_KEYS_JSON = _PROJECT_ROOT / "user_api_keys.json"
_TOKEN_CACHE_JSON = _PROJECT_ROOT / "token_cache.json"

# App state dict for notifications (set from ``main()`` after ``st`` is created)
_NOTIFY_ST: dict[str, Any] | None = None


def _load_user_settings_raw() -> dict[str, Any]:
    j = _read_json(_USER_SETTINGS_JSON)
    return dict(j) if isinstance(j, dict) else {}


def get_effective_param(name: str) -> Any:
    """Effective value: ``user_settings.json`` entry if set, else ``config`` constant."""
    user = _load_user_settings_raw()
    if name in user and user[name] is not None and str(user[name]).strip() != "":
        return user[name]
    return getattr(config, name, None)


def _load_initial_universe() -> list[str]:
    """
    Symbols for dropdown: ``config.SYMBOLS`` if set, else ``[config.STOCK_SYMBOL]``,
    plus optional ``config.STOCKS``, then rows from ``stocks.json`` (deduped).
    """
    seen: set[str] = set()
    out: list[str] = []
    sym_cfg = getattr(config, "SYMBOLS", None)
    if isinstance(sym_cfg, (list, tuple)) and len(sym_cfg) > 0:
        for s in sym_cfg:
            u = str(s).upper().strip()
            if u and u not in seen:
                seen.add(u)
                out.append(u)
    else:
        u = str(getattr(config, "STOCK_SYMBOL", "AVALON")).upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    stocks_cfg = getattr(config, "STOCKS", None)
    if isinstance(stocks_cfg, (list, tuple)):
        for s in stocks_cfg:
            u = str(s).upper().strip()
            if u and u not in seen:
                seen.add(u)
                out.append(u)
    for ent in _stocks_entries_from_file():
        sym = ent.get("symbol") or ent.get("name")
        u = str(sym or "").upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out or ["AVALON"]


def _load_stock_entries() -> list[dict[str, Any]]:
    return _stocks_entries_from_file()


def _apply_runtime_symbol_and_overrides(symbol: str, overrides: dict[str, Any] | None) -> None:
    """
    Patch ``config`` in-process so ``run_daily`` / ``backtester`` use the dashboard symbol
    and JSON overrides (their signatures are unchanged).
    """
    ovr = {k: v for k, v in (overrides or {}).items() if v is not None and str(v).strip() != ""}
    # Inline _stock_meta lookup
    meta = {}
    u = symbol.upper().strip()
    for ent in _load_stock_entries():
        if str(ent.get("symbol", "")).upper().strip() == u:
            meta = ent
            break
    ex = str(meta.get("exchange") or getattr(config, "EXCHANGE", "NSE")).strip() or "NSE"
    tok_raw = meta.get("instrument_token")
    sym = str(symbol).upper().strip()
    config.apply_symbol_context(sym)
    config.EXCHANGE = ex
    config.TRADING_SYMBOL = f"{ex}:{sym}"
    try:
        config.INSTRUMENT_TOKEN = int(tok_raw) if tok_raw not in (None, "", "None") else None
    except (TypeError, ValueError):
        config.INSTRUMENT_TOKEN = None
    casters = {
        "LABEL_HORIZON": int,
        "LEVEL_TOUCH_BUFFER": float,
        "CONFIDENCE_THRESHOLD": float,
        "HIGH_CONFIDENCE": float,
        "ENSEMBLE_AGREEMENT_MIN": int,
        "WALK_FORWARD_FOLDS": int,
        "WALK_FORWARD_FOLDS_INTRADAY": int,
        "TEST_SPLIT_DAYS": int,
        "WARMUP_ROWS": int,
    }
    for key, caster in casters.items():
        if key not in ovr:
            continue
        try:
            setattr(config, key, caster(ovr[key]))
        except (TypeError, ValueError, KeyError):
            pass


def _save_user_settings_json(data: dict[str, Any]) -> None:
    with open(_USER_SETTINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _parse_debug_summary_lines(captured: str) -> list[str]:
    out: list[str] = []
    for ln in (captured or "").splitlines():
        s = ln.strip()
        if "CHECK" in s and len(s) < 140 and any(x in s for x in ("PASS", "FAIL", "SKIP", "WARN")):
            out.append(s)
    return out[-12:]


def _fold_accuracy_bars(val_json: dict | None) -> list[ft.Control]:
    """Walk-forward fold accuracies as simple horizontal ``ft.Container`` bars."""
    rows: list[ft.Control] = []
    if not val_json or "results" not in val_json:
        rows.append(ft.Text("(No fold data in validation JSON.)", size=12))
        return rows
    xgb = val_json["results"].get("xgboost") or []
    for i, fold in enumerate(xgb, start=1):
        acc = min(100.0, max(0.0, float(fold.get("accuracy", 0) or 0) * 100.0))
        w = max(6.0, acc * 2.2)
        rows.append(
            ft.Row(
                [
                    ft.Text(f"Fold {i}", width=48, size=12),
                    ft.Container(width=w, height=14, bgcolor=ft.Colors.TEAL_700, border_radius=4),
                    ft.Text(f"{acc:.1f}%", size=12),
                ],
                spacing=8,
            )
        )
    if not rows:
        rows.append(ft.Text("(No folds.)", size=12))
    return rows


def _excepthook(exc_type, value, tb) -> None:
    print("Unhandled exception:", file=sys.stderr)
    traceback.print_exception(exc_type, value, tb)


sys.excepthook = _excepthook


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _load_user_api_keys_raw() -> dict[str, Any]:
    j = _read_json(_USER_API_KEYS_JSON)
    return dict(j) if isinstance(j, dict) else {}


def _hydrate_api_keys_into_process() -> None:
    """Load ``.env`` then overlay ``user_api_keys.json`` into ``os.environ`` and ``config``."""
    load_dotenv(_ENV_PATH, override=True)
    raw = _load_user_api_keys_raw()
    for key in ("KITE_API_KEY", "KITE_API_SECRET", "OPENAI_API_KEY"):
        if key not in raw:
            continue
        val = str(raw.get(key) or "").strip()
        if not val:
            continue
        os.environ[key] = val
        if hasattr(config, key):
            setattr(config, key, val)


def _save_user_api_keys_file(api_key: str, api_secret: str, openai_key: str) -> None:
    """Merge into ``user_api_keys.json`` and mirror non-empty values into ``.env``."""
    cur = _load_user_api_keys_raw()
    nk = str(api_key or "").strip()
    if nk:
        cur["KITE_API_KEY"] = nk
    ns = str(api_secret or "").strip()
    if ns:
        cur["KITE_API_SECRET"] = ns
    noai = str(openai_key or "").strip()
    if noai:
        cur["OPENAI_API_KEY"] = noai
    _USER_API_KEYS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(_USER_API_KEYS_JSON, "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=2)
    for k in ("KITE_API_KEY", "KITE_API_SECRET", "OPENAI_API_KEY"):
        v = str(cur.get(k) or "").strip()
        if v:
            set_key(str(_ENV_PATH), k, v, quote_mode="always")
    load_dotenv(_ENV_PATH, override=True)
    _hydrate_api_keys_into_process()


def save_token_cache(access_token: str, expires_in_seconds: int = 86400) -> None:
    """Persist access token + timestamp for auto-login (best-effort)."""
    try:
        payload = {
            "access_token": str(access_token or "").strip(),
            "obtained_at": datetime.now(timezone.utc).isoformat(),
            "expires_in": int(expires_in_seconds),
        }
        _TOKEN_CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(_TOKEN_CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception:
        traceback.print_exc()


def load_valid_token() -> str | None:
    """
    Return cached access token if younger than ``TOKEN_TTL_HOURS - TOKEN_SAFETY_BUFFER_HOURS``.
    Returns ``None`` if missing, corrupt, or stale.
    """
    try:
        raw = _read_json(_TOKEN_CACHE_JSON)
        if not isinstance(raw, dict):
            return None
        tok = str(raw.get("access_token") or "").strip()
        if not tok or tok in ("your_access_token", "your_access_token_here"):
            return None
        ob = raw.get("obtained_at")
        if not ob:
            return None
        ts = datetime.fromisoformat(str(ob).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        max_age = timedelta(hours=float(TOKEN_TTL_HOURS - TOKEN_SAFETY_BUFFER_HOURS))
        if now - ts > max_age:
            return None
        return tok
    except Exception:
        return None


def clear_token_cache() -> None:
    """Remove token cache file (logout / invalid session)."""
    try:
        if _TOKEN_CACHE_JSON.is_file():
            _TOKEN_CACHE_JSON.unlink()
    except OSError:
        traceback.print_exc()


def _verify_kite_profile(api_key: str, access_token: str) -> tuple[bool, str]:
    """Validate Kite session token via ``profile()``."""
    try:
        from kiteconnect import KiteConnect

        k = KiteConnect(api_key=api_key.strip())
        k.set_access_token(access_token.strip())
        k.profile()
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _stocks_entries_from_file() -> list[dict[str, Any]]:
    """
    Load stock rows from ``stocks.json``.
    Supports a root JSON array ``[{symbol, instrument_token, exchange}, ...]`` or a legacy object
    with ``holdings`` / ``symbols`` / ``entries`` lists.
    """
    data = _read_json(_STOCKS_JSON)
    if data is None:
        return []
    out: list[dict[str, Any]] = []
    if isinstance(data, list):
        for ent in data:
            if isinstance(ent, dict) and str(ent.get("symbol", "")).strip():
                out.append(dict(ent))
        return out
    if isinstance(data, dict):
        for key in ("holdings", "symbols", "entries"):
            arr = data.get(key)
            if not isinstance(arr, list):
                continue
            for ent in arr:
                if isinstance(ent, dict) and str(ent.get("symbol", "")).strip():
                    out.append(dict(ent))
    return out


def _save_stocks_entries(entries: list[dict[str, Any]]) -> None:
    """Persist as a root-level JSON array (see README / Add Stock dialog)."""
    _STOCKS_JSON.parent.mkdir(parents=True, exist_ok=True)
    clean: list[dict[str, Any]] = []
    for e in entries:
        sym = str(e.get("symbol", "")).upper().strip()
        if not sym:
            continue
        ex = str(e.get("exchange", "NSE")).strip().upper() or "NSE"
        tok_raw = e.get("instrument_token")
        it: int | None
        try:
            it = int(tok_raw) if tok_raw not in (None, "", "None") else None
        except (TypeError, ValueError):
            it = None
        row = {"symbol": sym, "exchange": ex, "instrument_token": it}
        clean.append(row)
    with open(_STOCKS_JSON, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


def _append_stock_entry(symbol: str, exchange: str, instrument_token: int) -> str | None:
    """
    Append one row to ``stocks.json``. Returns ``None`` on success, else an error message.
    """
    sym_u = symbol.upper().strip()
    try:
        rows = list(_stocks_entries_from_file())
        if any(str(r.get("symbol", "")).upper().strip() == sym_u for r in rows):
            return "Symbol already exists in stocks.json."
        rows.append(
            {
                "symbol": sym_u,
                "exchange": (exchange or "NSE").strip().upper(),
                "instrument_token": int(instrument_token),
            }
        )
        _save_stocks_entries(rows)
        return None
    except OSError as e:
        return f"Could not save stocks.json: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def _read_jsonl_tail(path: Path, max_lines: int = 1200) -> list[dict]:
    """Load up to the last ``max_lines`` JSON objects from a JSONL file."""
    if not path.is_file():
        return []
    try:
        from collections import deque
        with open(path, encoding="utf-8", errors="replace") as f:
            lines_dq: deque[str] = deque(maxlen=max_lines)
            for line in f:
                lines_dq.append(line)
            lines = list(lines_dq)
    except OSError:
        return []
    rows: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _read_last_jsonl_line(path: Path) -> dict | None:
    """Read the last complete JSON object line from a JSONL file (best-effort)."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        CHUNK = 4096
        buf = b""
        with open(path, "rb") as f:
            f.seek(0, 2)
            pos = f.tell()
            while pos > 0 and b"\n" not in buf[:-1]:
                chunk_size = min(CHUNK, pos)
                pos -= chunk_size
                f.seek(pos)
                buf = f.read(chunk_size) + buf
        lines = buf.splitlines()
        for line in reversed(lines):
            line = line.strip()
            if line:
                try:
                    return json.loads(line.decode("utf-8", errors="replace"))
                except Exception:
                    continue
        return None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _ensure_table_has_visible_column(table: ft.DataTable) -> None:
    """Guarantee at least one column is visible to satisfy Flet."""
    cols = list(table.columns or [])
    if not cols:
        table.columns = [
            ft.DataColumn(ft.Text("Symbol", size=12, weight=ft.FontWeight.W_600))
        ]
        return
    if not any(getattr(c, "visible", True) for c in cols):
        table.columns[0].visible = True


def _screener_overview_columns(*, with_tooltips: bool = True) -> list[ft.DataColumn]:
    sym_col = ft.DataColumn(
        ft.Text("Symbol", size=12, weight=ft.FontWeight.W_600),
        tooltip=(
            "Tap symbol — detail chart & quote (also sets History / Backtest symbol)"
            if with_tooltips
            else None
        ),
    )
    day_col = ft.DataColumn(
        ft.Text("Day %", size=12, weight=ft.FontWeight.W_600),
        tooltip="(Last − prev close) / prev close from Kite quote" if with_tooltips else None,
    )
    tick_col = ft.DataColumn(
        ft.Text("Tick Δ%", size=12, weight=ft.FontWeight.W_600),
        tooltip="Change since previous quote refresh" if with_tooltips else None,
    )
    rr_col = ft.DataColumn(
        ft.Text(
            "R:R",
            size=12,
            weight=ft.FontWeight.W_600,
            tooltip="Risk:Reward ratio. Good = 2.0+",
        )
    )
    return [
        sym_col,
        ft.DataColumn(ft.Text("Exch", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Last", size=12, weight=ft.FontWeight.W_600)),
        day_col,
        tick_col,
        ft.DataColumn(ft.Text("Volume", size=12, weight=ft.FontWeight.W_600)),
        rr_col,
        ft.DataColumn(ft.Text("Signal", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("", width=8)),
    ]


def _screener_liquidity_columns() -> list[ft.DataColumn]:
    return [
        ft.DataColumn(ft.Text("Symbol", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Exch", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Last", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Volume", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Open", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("High", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Low", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Prev Cl", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("Signal", size=12, weight=ft.FontWeight.W_600)),
        ft.DataColumn(ft.Text("", width=8)),
    ]


def _screener_columns_for_tab(tab: int) -> list[ft.DataColumn]:
    if int(tab) == 0:
        return _screener_overview_columns()
    return _screener_liquidity_columns()


def _read_last_jsonl_for_symbol(path: Path, symbol: str) -> dict | None:
    """Last JSONL row whose ``symbol`` matches (case-insensitive)."""
    sym_u = (symbol or "").strip().upper()
    if not sym_u:
        return None
    rows = _read_jsonl_tail(path, max_lines=2000)
    for d in reversed(rows):
        if not isinstance(d, dict):
            continue
        ds = str(d.get("symbol", "")).strip().upper()
        if ds == sym_u:
            return d
    return None


def _is_index_symbol(
    symbol: str,
    exchange: str = "",
    volume: Any = None,
) -> bool:
    """True for indices (NIFTY 50, etc.) — no ML pipeline / zero volume."""
    sym_u = (symbol or "").strip().upper()
    ex_u = (exchange or "").strip().upper()
    if any(k in sym_u for k in ("NIFTY", "SENSEX", "BANKNIFTY", "FINNIFTY", "INDEX")):
        return True
    if sym_u in ("NIFTY 50", "NIFTY50", "NIFTY_50"):
        return True
    if volume is not None:
        vs = str(volume).strip()
        if vs in ("", "—", "-", "0", "0.0"):
            if ex_u == "NSE" and ("NIFTY" in sym_u or "SENSEX" in sym_u):
                return True
        try:
            if float(volume) == 0 and ("NIFTY" in sym_u or "SENSEX" in sym_u):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _symbol_has_trained_models(symbol: str) -> bool:
    """True if daily xgboost model file exists for symbol."""
    sym_u = (symbol or "").strip().upper()
    if not sym_u:
        return False
    try:
        return Path(config.get_model_path(sym_u, "xgboost")).is_file()
    except Exception:
        return sym_u == str(getattr(config, "PRIMARY_SYMBOL", "AVALON")).upper()


def _live_accuracy_banner_state() -> dict[str, Any]:
    """Context-aware live-accuracy strip text and background color."""
    if not _LIVE_ACCURACY.is_file():
        return {
            "text": (
                "No live accuracy data yet — "
                "run tracker.py after market close"
            ),
            "bgcolor": ft.Colors.with_opacity(0.08, ft.Colors.GREY_500),
            "status": "NONE",
        }
    try:
        import pandas as pd

        df = pd.read_csv(_LIVE_ACCURACY)
        if df.empty or "correct" not in df.columns:
            return {
                "text": "No live accuracy data yet — run tracker.py after market close",
                "bgcolor": ft.Colors.with_opacity(0.08, ft.Colors.GREY_500),
                "status": "NONE",
            }
        mask = df["correct"].apply(lambda x: str(x) in ("0", "1"))
        sub = df[mask]
        if sub.empty:
            return {
                "text": "No live accuracy data yet — run tracker.py after market close",
                "bgcolor": ft.Colors.with_opacity(0.08, ft.Colors.GREY_500),
                "status": "NONE",
            }
        n = len(sub)
        ok = int(sub["correct"].astype(int).sum())
        pct = 100.0 * ok / n
        backtest_acc = 59.4
        drift = pct - backtest_acc
        streak = 0
        try:
            from tracker import get_consecutive_count

            streak = get_consecutive_count()
        except Exception:
            pass
        if abs(drift) < config.DRIFT_WARN_THRESHOLD:
            status = "TRACKING"
        elif drift < -config.DRIFT_WARN_THRESHOLD and drift >= -config.DRIFT_PAUSED_THRESHOLD:
            status = "DEGRADED"
        elif drift < -config.DRIFT_PAUSED_THRESHOLD or streak <= -config.CIRCUIT_BREAKER_LOSS_COUNT:
            status = "PAUSED"
        else:
            status = "TRACKING"
        text = f"Live accuracy: {pct:.1f}% ({n} trades · {status})"
        if status == "TRACKING":
            bgcolor = ft.Colors.with_opacity(0.10, ft.Colors.GREEN_400)
        elif status == "DEGRADED":
            bgcolor = ft.Colors.with_opacity(0.12, ft.Colors.ORANGE_400)
        else:
            bgcolor = ft.Colors.with_opacity(0.12, ft.Colors.RED_400)
        return {"text": text, "bgcolor": bgcolor, "status": status}
    except Exception:
        return {
            "text": "Live accuracy: unavailable",
            "bgcolor": ft.Colors.with_opacity(0.08, ft.Colors.GREY_500),
            "status": "NONE",
        }


def _live_accuracy_snippet() -> str:
    """One-line live accuracy summary from outputs/live_accuracy.csv."""
    return _live_accuracy_banner_state()["text"]


def _load_tracker_by_date() -> dict[str, dict[str, Any]]:
    """Map ISO date string -> {correct, actual_outcome, signal, ...} from live accuracy CSV."""
    out: dict[str, dict[str, Any]] = {}
    if not _TRACKER_CSV.is_file():
        return out
    try:
        with open(_TRACKER_CSV, encoding="utf-8", errors="replace") as f:
            r = csv.DictReader(f)
            for row in r:
                dkey = str(row.get("date", "")).strip()[:10]
                if dkey:
                    out[dkey] = dict(row)
    except OSError:
        pass
    return out


def _normalize_prediction_row(raw: dict, default_signal_type: str) -> dict[str, Any]:
    """
    Normalize daily/intraday prediction dicts to a common shape for UI.
    Supports flat keys (spec) and legacy nested ``ensemble`` structure.
    """
    stype = str(raw.get("signal_type") or default_signal_type).lower()
    sym = str(raw.get("symbol") or getattr(config, "STOCK_SYMBOL", "")).strip().upper()

    if isinstance(raw.get("prediction"), str) and raw["prediction"] in (
        "BULLISH",
        "BEARISH",
        "NO_TRADE",
    ):
        pred = str(raw["prediction"])
        conf = str(raw.get("confidence") or "—")
        agreed = raw.get("models_agreed")
        if agreed is None:
            agreed = 3 if pred in ("BULLISH", "BEARISH") else 0
        avg_p = raw.get("avg_probability")
        r1 = raw.get("r1_level", raw.get("r1"))
        s1 = raw.get("s1_level", raw.get("s1"))
        reasoning = raw.get("claude_reasoning") or raw.get("reasoning") or ""
        ts = str(raw.get("timestamp") or raw.get("date") or "—")
        levels = raw.get("levels") if isinstance(raw.get("levels"), dict) else {}
        if r1 is None:
            r1 = levels.get("r1")
        if s1 is None:
            s1 = levels.get("s1")
        return {
            "prediction": pred,
            "confidence": conf,
            "models_agreed": int(agreed) if agreed is not None else 0,
            "avg_probability": avg_p,
            "r1": r1,
            "s1": s1,
            "reasoning": str(reasoning),
            "timestamp": ts,
            "symbol": sym,
            "signal_type": stype,
            "raw": raw,
        }

    ens = raw.get("ensemble") or {}
    pred = str(ens.get("signal") or "NO_TRADE")
    conf = str(ens.get("confidence") or "—")
    votes = int(ens.get("bullish_votes", 0) or 0)
    if pred == "BULLISH" and votes == 3:
        agreed = 3
    elif pred == "BEARISH" and votes == 0:
        agreed = 3
    else:
        agreed = max(votes, 3 - votes)
    avg_p = ens.get("avg_probability")
    levels = raw.get("levels") if isinstance(raw.get("levels"), dict) else {}
    r1 = levels.get("r1", raw.get("r1_level", raw.get("r1")))
    s1 = levels.get("s1", raw.get("s1_level", raw.get("s1")))
    syn = raw.get("claude_synthesis") if isinstance(raw.get("claude_synthesis"), dict) else {}
    reasoning = str(syn.get("reasoning") or raw.get("claude_reasoning") or "")
    ts = str(raw.get("timestamp") or raw.get("date") or "—")
    return {
        "prediction": pred,
        "confidence": conf,
        "models_agreed": agreed,
        "avg_probability": avg_p,
        "r1": r1,
        "s1": s1,
        "reasoning": reasoning,
        "timestamp": ts,
        "symbol": sym,
        "signal_type": stype,
        "raw": raw,
    }


def _format_num(v: Any) -> str:
    if v is None or v == "":
        return "—"
    try:
        return f"{float(v):,.2f}"
    except (TypeError, ValueError):
        return str(v)


def _models_line(norm: dict[str, Any]) -> str:
    pred = norm["prediction"]
    if pred == "BULLISH":
        return f"Models: {norm['models_agreed']}/3 agreed (bullish)"
    if pred == "BEARISH":
        return f"Models: {norm['models_agreed']}/3 agreed (bearish)"
    return "Models: no unanimous direction (NO_TRADE or split vote)"


def _prediction_banner_color(pred: str) -> str:
    if pred == "BULLISH":
        return ft.Colors.GREEN_700
    if pred == "BEARISH":
        return ft.Colors.RED_700
    return ft.Colors.BLUE_GREY_700


def _market_status_text() -> str:
    """Rough NSE cash session indicator (IST, Mon–Fri, 09:15–15:30)."""
    now = datetime.now(IST)
    if not is_trading_day(now.replace(tzinfo=None) if now.tzinfo else now):
        return "Market: CLOSED (non-trading day)"
    t = now.timetz().replace(tzinfo=None) if now.tzinfo else now.time()
    open_t = dtime(9, 15)
    close_t = dtime(15, 30)
    if open_t <= t <= close_t:
        return "Market: OPEN (NSE cash session, IST)"
    return "Market: CLOSED (outside 09:15–15:30 IST)"


def _parse_hhmm(s: str) -> tuple[int, int]:
    parts = str(s).strip().split(":")
    if len(parts) < 2:
        return 9, 15
    try:
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return 9, 15


def _next_weekday(from_d: date, step: int = 1) -> date:
    d = from_d + timedelta(days=step)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _combine_ist(d: date, hh: int, mm: int, ss: int = 0) -> datetime:
    """Build naive or aware datetime matching ``IST`` kind."""
    base = datetime(d.year, d.month, d.day, hh, mm, ss)
    if hasattr(IST, "localize"):
        return IST.localize(base)  # type: ignore[union-attr]
    return base.replace(tzinfo=IST)


def _market_schedule_message(now: datetime) -> str:
    """
    Dashboard schedule line next to market status.
    - Before 8:00 IST (trading day): countdown to 8:00 daily signal window.
    - During 9:15–15:30: intraday-active note.
    - After 15:30: next daily signal message.
    """
    local = now.astimezone(IST) if now.tzinfo else now.replace(tzinfo=IST)
    today = local.date()
    t = local.timetz().replace(tzinfo=None) if local.tzinfo else local.time()
    d8 = dtime(8, 0)
    o_15, o_m = _parse_hhmm(getattr(config, "MARKET_OPEN", "09:15"))
    c_15, c_m = _parse_hhmm(getattr(config, "MARKET_CLOSE", "15:30"))
    open_t = dtime(o_15, o_m)
    close_t = dtime(c_15, c_m)

    if not is_trading_day(local.replace(tzinfo=None)):
        nd = _next_weekday(today, 1)
        target = _combine_ist(nd, 8, 0, 0)
        delta = target - local
        h, rem = divmod(int(max(0, delta.total_seconds())), 3600)
        m, s = divmod(rem, 60)
        return f"Next daily signal (next session): {h:02d}:{m:02d}:{s:02d} until 8:00 AM IST"

    if t < d8:
        target = _combine_ist(today, 8, 0, 0)
        if local >= target:
            return "Daily signal window — pre-open"
        delta = target - local
        h, rem = divmod(int(max(0, delta.total_seconds())), 3600)
        m, s = divmod(rem, 60)
        return f"Next daily signal in: {h:02d}:{m:02d}:{s:02d}"

    if open_t <= t <= close_t:
        return "Market open – intraday active"

    if t > close_t:
        nd = today + timedelta(days=1)
        if nd.weekday() >= 5:
            nd = _next_weekday(today, 1)
        return f"Market closed. Next daily signal {nd.isoformat()} at 8:00 AM IST"

    # 08:00–09:15 pre-open
    target = _combine_ist(today, o_15, o_m, 0)
    delta = target - local
    h, rem = divmod(int(max(0, delta.total_seconds())), 3600)
    m, s = divmod(rem, 60)
    return f"Pre-open — cash session starts in {h:02d}:{m:02d}:{s:02d}"


def _seconds_until_next_5min_candle(now: datetime) -> int | None:
    """Seconds until next 5-minute boundary after ``MARKET_OPEN``; ``None`` if outside session."""
    local = now.astimezone(IST) if now.tzinfo else now.replace(tzinfo=IST)
    if not is_trading_day(local.replace(tzinfo=None)):
        return None
    o_h, o_m = _parse_hhmm(getattr(config, "MARKET_OPEN", "09:15"))
    c_h, c_m = _parse_hhmm(getattr(config, "MARKET_CLOSE", "15:30"))
    start_secs = o_h * 3600 + o_m * 60
    end_secs = c_h * 3600 + c_m * 60
    cur_secs = local.hour * 3600 + local.minute * 60 + local.second
    if cur_secs < start_secs or cur_secs > end_secs:
        return None
    idx = math.floor((cur_secs - start_secs) / 300.0) + 1
    next_secs = start_secs + idx * 300
    if next_secs > end_secs:
        return None
    nh, rem = divmod(next_secs, 3600)
    nm, ns = divmod(rem, 60)
    nxt = local.replace(hour=nh, minute=nm, second=ns, microsecond=0)
    if nxt <= local:
        nxt += timedelta(minutes=5)
    return max(0, int((nxt - local).total_seconds()))


def _init_winotify_listener(st: dict[str, Any]) -> None:
    """Register winotify; failures (e.g. PermissionError on named pipe) are non-fatal."""
    if sys.platform != "win32":
        st["notifier"] = None
        return
    try:
        from winotify import Notifier, Registry

        reg = Registry(
            _APP_ID,
            str(Path(__file__).resolve()),
            force_override=True,
        )
        notifier = Notifier(reg)
        if hasattr(notifier, "start"):
            notifier.start()
        st["notifier"] = notifier
        logger.info("Windows notifications: active")
    except PermissionError:
        st["notifier"] = None
        logger.warning(
            "Windows notifications disabled "
            "(PermissionError on named pipe). "
            "Run app as administrator or "
            "ignore — all features work without it."
        )
    except Exception as ex:
        st["notifier"] = None
        logger.warning(f"Windows notifications disabled: {ex}")


def _winotify_poll() -> None:
    """Drain winotify main-thread callback queue (call from UI/async tick)."""
    st = _NOTIFY_ST
    if not st:
        return
    notifier = st.get("notifier")
    if notifier is None:
        return
    try:
        if hasattr(notifier, "update"):
            notifier.update()
    except Exception:
        pass


def _safe_notify(title: str, message: str, **kwargs) -> None:
    """Windows toast — never let failures break the UI thread."""
    if sys.platform != "win32":
        return
    st = _NOTIFY_ST or {}
    notifier = st.get("notifier")
    if notifier is None:
        return
    try:
        if hasattr(notifier, "show"):
            notifier.show(title=title, msg=message, **kwargs)
        elif hasattr(notifier, "create_notification"):
            toast = notifier.create_notification(title, message)
            toast.show()
        else:
            from winotify import Notification

            Notification(
                app_id=_APP_ID, title=title, msg=message, duration="short"
            ).show()
    except Exception as ex:
        logger.warning(f"Notification failed: {ex}")


def _is_auth_failure(exc: BaseException) -> bool:
    if isinstance(exc, KiteTokenException):
        return True
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if code == 401:
        return True
    low = str(exc).lower()
    return "401" in low or "token is invalid" in low or "incorrect api key" in low


def _run_oauth_safe() -> tuple[bool, str]:
    """
    Run Zerodha OAuth without killing the interpreter.
    ``kite_auth.run_oauth_login`` calls ``sys.exit`` on some failure paths.
    """
    try:
        token = kite_auth.run_oauth_login()
        if token:
            return True, f"Token saved ({kite_auth._mask_token(str(token))})."
        return False, "OAuth finished without a token."
    except SystemExit as e:
        return False, f"Login aborted or failed (exit code {getattr(e, 'code', e)})."
    except BaseException as e:
        return False, f"{type(e).__name__}: {e}"


def _verify_access_token() -> tuple[bool, str]:
    """Validate ``KITE_ACCESS_TOKEN`` against Kite profile() without starting OAuth."""
    _hydrate_api_keys_into_process()
    load_dotenv(_ENV_PATH, override=True)
    api_key = os.getenv("KITE_API_KEY", "").strip()
    token = os.getenv("KITE_ACCESS_TOKEN", "").strip()
    if not api_key or not token or token in (
        "your_access_token",
        "your_access_token_here",
    ):
        return False, "Missing API key or access token in .env."
    try:
        from kiteconnect import KiteConnect

        k = KiteConnect(api_key=api_key)
        k.set_access_token(token)
        k.profile()
        return True, "Access token is valid."
    except Exception as e:
        return False, f"Token check failed: {e}"


def _write_env_keys(api_key: str, api_secret: str, access_token: str, openai_key: str) -> None:
    """Persist editable keys to ``.env`` (creates file if needed)."""
    _ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if api_key:
        set_key(str(_ENV_PATH), "KITE_API_KEY", api_key, quote_mode="always")
    if api_secret:
        set_key(str(_ENV_PATH), "KITE_API_SECRET", api_secret, quote_mode="always")
    if access_token:
        set_key(str(_ENV_PATH), "KITE_ACCESS_TOKEN", access_token, quote_mode="always")
    if openai_key:
        set_key(str(_ENV_PATH), "OPENAI_API_KEY", openai_key, quote_mode="always")
    load_dotenv(_ENV_PATH, override=True)


def _run_debug_check(fn: Callable[[], str]) -> tuple[str, str, str]:
    """Returns (status_token, detail, captured_stdout)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = fn()
    except Exception as e:
        return "FAIL", f"{type(e).__name__}: {e}", buf.getvalue()
    s = (res or "").strip()
    up = s.upper()
    if up.startswith("PASS"):
        token = "PASS"
    elif up.startswith("SKIP"):
        token = "SKIP"
    elif up.startswith("WARN"):
        token = "WARN"
    else:
        token = "FAIL"
    return token, s, buf.getvalue()


def _top_feature_importance(path: Path, n: int = 10) -> list[tuple[str, float]]:
    if not path.is_file():
        return []
    rows: list[tuple[str, float]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            r = csv.reader(f)
            header = next(r, None)
            for parts in r:
                if len(parts) < 2:
                    continue
                name = (parts[0] or "").strip() or "feature"
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                rows.append((name, abs(val)))
        rows.sort(key=lambda x: -x[1])
        return [(a, b) for a, b in rows[:n]]
    except OSError:
        return []


def _fold_accuracy_lines(val_json: dict | None) -> list[str]:
    """Human-readable walk-forward fold lines from validation_results JSON."""
    if not val_json or "results" not in val_json:
        return ["(No validation_results JSON found.)"]
    res = val_json["results"]
    xgb = res.get("xgboost") or []
    lines = []
    for i, fold in enumerate(xgb, start=1):
        acc = float(fold.get("accuracy", 0) or 0) * 100.0
        bar = "█" * max(1, int(acc / 5))
        lines.append(f"Fold {i:>2}: {acc:5.1f}%  {bar}")
    if not lines:
        lines.append("(No fold entries.)")
    return lines


class _JsonlWatch(FileSystemEventHandler):
    """Watchdog: one watched file; on change, notify app via callback (runs in watchdog thread)."""

    def __init__(self, target: Path, on_change: Callable[[Path], None]) -> None:
        super().__init__()
        self._target = target.resolve()
        self._on_change = on_change

    def on_created(self, event):  # noqa: N802
        self.on_modified(event)

    def on_modified(self, event):  # noqa: N802
        if getattr(event, "is_directory", False):
            return
        try:
            p = Path(event.src_path).resolve()
        except OSError:
            return
        if p != self._target:
            return
        try:
            self._on_change(self._target)
        except Exception:
            traceback.print_exc()


# ============================================================================
# VIEW BUILDERS
# ============================================================================


def _build_screener_view(
    page: ft.Page,
    st: dict,
    screener_hdr_list: ft.Control,
    screener_hdr_detail: ft.Control,
    screener_body_list: ft.Control,
    screener_body_detail: ft.Control,
    rebuild_watchlist_ui: Callable[[], None],
    sync_screener_mode_visibility: Callable[[], None],
    refresh_market_lines: Callable[[], None],
) -> ft.Container:
    """Build the screener (watchlist + detail) view."""
    st["watchlist_ltp_next"] = 0.0
    st["screener_mode"] = "list"
    rebuild_watchlist_ui()
    refresh_market_lines()
    container = ft.Container(
        content=ft.Column(
            [
                screener_hdr_list,
                screener_hdr_detail,
                screener_body_list,
                screener_body_detail,
            ],
            expand=True,
            spacing=8,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        padding=ft.Padding(20, 12, 20, 16),
        expand=True,
    )
    sync_screener_mode_visibility()
    return container


def _build_history_view(
    page: ft.Page,
    st: dict,
    hist_summary_bar: ft.Control,
    hist_filter_row: ft.Control,
    hist_table: ft.Control,
    hist_detail_panel: ft.Control,
    hist_empty_label: ft.Control,
    rebuild_history_table: Callable[[], None],
    refresh_market_lines: Callable[[], None],
) -> ft.Column:
    """Build prediction history view from outputs/prediction_history.csv."""
    rebuild_history_table()
    refresh_market_lines()
    return ft.Column(
        [
            ft.Text("Prediction history", size=22, weight=ft.FontWeight.W_600),
            hist_summary_bar,
            hist_filter_row,
            hist_empty_label,
            ft.Container(
                content=ft.Column(
                    [hist_table, hist_detail_panel],
                    scroll=ft.ScrollMode.AUTO,
                    expand=True,
                ),
                expand=True,
            ),
        ],
        expand=True,
        spacing=10,
    )


def _build_backtest_view(
    page: ft.Page,
    st: dict,
    backtest_btn: ft.Control,
    backtest_prog: ft.Control,
    backtest_summary_col: ft.Control,
    backtest_folds_col: ft.Control,
    backtest_feat_col: ft.Control,
    rebuild_backtest_view: Callable[[], None],
    refresh_market_lines: Callable[[], None],
) -> ft.Column:
    """Build the backtest results view."""
    rebuild_backtest_view()
    refresh_market_lines()
    feat_box = ft.Container(
        content=backtest_feat_col,
        height=config.FEATURE_BOX_HEIGHT_PX,
        padding=8,
        border=ft.Border.all(width=1, color=ft.Colors.GREY_800),
        border_radius=8,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )
    return ft.Column(
        [
            ft.Text("Backtest results", size=22, weight=ft.FontWeight.W_600),
            ft.Row([backtest_btn, backtest_prog], spacing=12),
            backtest_summary_col,
            ft.Divider(),
            backtest_folds_col,
            ft.Divider(),
            ft.Text("Feature importance (top 10, scrollable)", weight=ft.FontWeight.W_600),
            feat_box,
        ],
        expand=True,
        scroll=ft.ScrollMode.AUTO,
    )


def _build_debug_view(
    page: ft.Page,
    st: dict,
    debug_rerun: ft.Control,
    debug_checks_col: ft.Control,
    debug_diag: ft.Control,
    run_diagnostics_async: Callable,
) -> ft.Column:
    """Build the debug / diagnostics view."""
    debug_body = ft.Text("", size=12, selectable=True, expand=True)

    def _debug_static() -> None:
        lines = [
            f"Python: {sys.version.split()[0]}",
            f"Flet: {getattr(ft, '__version__', '?')}",
            f"Project root: {_PROJECT_ROOT}",
            f".env path: {_ENV_PATH} (exists={_ENV_PATH.is_file()})",
            f"Daily JSONL: {_PREDICTIONS_DAILY} (exists={_PREDICTIONS_DAILY.is_file()})",
            f"5m JSONL: {_PREDICTIONS_5MIN} (exists={_PREDICTIONS_5MIN.is_file()})",
            "",
            "--- Diagnostics log (tail) ---",
            st["diag_log"] or "(empty)",
        ]
        debug_body.value = "\n".join(lines)

    _debug_static()
    return ft.Column(
        [
            ft.Text("Debug / diagnostics", size=22, weight=ft.FontWeight.W_600),
            ft.Row(
                [
                    ft.FilledButton(
                        content=ft.Row([
                            ft.Icon(ft.Icons.BUG_REPORT, size=16),
                            ft.Text("Run diagnostics", size=13)
                        ], tight=True, spacing=6),
                        on_click=lambda e: page.run_task(run_diagnostics_async, e),
                    ),
                    debug_rerun,
                ],
                spacing=8,
            ),
            debug_checks_col,
            ft.Divider(),
            debug_diag,
            ft.Divider(),
            ft.Text("Environment snapshot", weight=ft.FontWeight.W_600),
            debug_body,
        ],
        expand=True,
        scroll=ft.ScrollMode.AUTO,
    )


def _build_settings_view(
    page: ft.Page,
    st: dict,
    rail_k: ft.Control,
    rail_s: ft.Control,
    rail_o: ft.Control,
    rail_param_flds: dict,
    refresh_settings_inputs: Callable,
    save_settings_bundle: Callable,
    snack: Callable,
) -> ft.Column:
    """Build the settings (API keys + model parameters) view."""
    refresh_settings_inputs(rail_k, rail_s, rail_o, rail_param_flds)

    def on_load_settings_rail(_: ft.ControlEvent) -> None:
        refresh_settings_inputs(rail_k, rail_s, rail_o, rail_param_flds)
        page.update()

    def on_save_settings_rail(_: ft.ControlEvent) -> None:
        if save_settings_bundle(rail_k, rail_s, rail_o, rail_param_flds):
            snack(
                "Saved API keys and model settings. Restart login if you changed Kite credentials; "
                "restart pipelines after changing numeric parameters.",
                err=False,
            )
            page.update()

    settings_children: list[ft.Control] = [
        ft.Text("Settings", size=22, weight=ft.FontWeight.W_600),
        ft.Text(
            "Kite Connect credentials, OpenAI key, and model parameters. "
            "API keys are stored in user_api_keys.json and mirrored to .env for compatibility.",
            size=12,
            color=ft.Colors.GREY_400,
        ),
        ft.Text("Kite Connect", size=16, weight=ft.FontWeight.W_600),
        rail_k,
        rail_s,
        ft.Divider(),
        ft.Text("OpenAI", size=16, weight=ft.FontWeight.W_600),
        rail_o,
        ft.Divider(),
        ft.Text("Model / pipeline parameters", size=16, weight=ft.FontWeight.W_600),
        *list(rail_param_flds.values()),
        ft.Row(
            [
                ft.OutlinedButton(
                    content=ft.Row([
                        ft.Icon(ft.Icons.DOWNLOAD, size=16),
                        ft.Text("Load current values", size=13)
                    ], tight=True, spacing=6),
                    on_click=on_load_settings_rail
                ),
                ft.FilledButton(
                    content=ft.Row([
                        ft.Icon(ft.Icons.SAVE, size=16),
                        ft.Text("Save", size=13)
                    ], tight=True, spacing=6),
                    on_click=on_save_settings_rail
                ),
            ],
            spacing=12,
        ),
        ft.Text(
            f"Files: {_USER_API_KEYS_JSON.name}, {_USER_SETTINGS_JSON.name}, {_TOKEN_CACHE_JSON.name}, "
            f"{_STOCKS_JSON.name} (under {_PROJECT_ROOT})",
            size=11,
            color=ft.Colors.GREY_500,
            selectable=True,
        ),
    ]
    return ft.Column(settings_children, expand=True, scroll=ft.ScrollMode.AUTO)


def main(page: ft.Page) -> None:
    page.title = "TradePre - Screener"
    page.theme_mode = ft.ThemeMode.DARK
    page.window_min_width = 1100
    page.window_min_height = 720
    page.window_width = 1280
    page.window_height = 860
    try:
        page.window.maximized = True
    except Exception:
        pass

    _hydrate_api_keys_into_process()

    _init_u = _load_initial_universe()
    _APP_SYMBOLS.clear()
    _APP_SYMBOLS.extend(_init_u)
    _wl_init = _load_watchlist_file()
    # --- App state (mutable containers for closures) -------------------------
    st: dict[str, Any] = {
        "logged_in": False,
        "rail_index": 0,
        "observer": None,
        "notifier": None,
        "last_notify_key": None,
        "diag_log": "",
        "all_symbols": _APP_SYMBOLS,
        "selected_symbol": (
            str(_wl_init[0]["symbol"]).upper()
            if _wl_init
            else (_init_u[0] if _init_u else getattr(config, "STOCK_SYMBOL", "AVALON"))
        ),
        "watchlist": list(_wl_init),
        "instruments_ready": False,
        "instruments_loading": False,
        "watchlist_ltp_next": 0.0,
        "periodic_started": False,
        "wl_last_banner": "",
        "wl_spinner_timer": None,
        "wl_screener_tab": 0,
        "wl_exchange_filter": "All",
        "screener_mode": "list",
        "detail_token": 0,
        "detail_sym": "",
        "detail_exch": "NSE",
        "detail_trading": "",
        "detail_tf": "",
        "detail_load_id": 0,
        "rail_expanded": True,
        "detail_chart_live_gen": 0,
        "detail_chart_auto": True,
        "detail_live_started": False,
        "detail_pivot_levels": {},
        "detail_refresh_active": False,
        "detail_is_index": False,
        "detail_volume": None,
        "live_accuracy_banner": _live_accuracy_banner_state(),
        "intraday_loop_running": False,
        "detail_chart_rev": 0,
        "detail_next_candle_secs": 300,
        "detail_last_hist": [],
        "detail_last_pivot": {},
        "pipeline_step": 0,
        "pipeline_total": 5,
        "pipeline_running": False,
        "hist_filter": "All",
        "hist_selected_id": None,
        "hist_scoring_id": None,
    }

    global _NOTIFY_ST
    _NOTIFY_ST = st
    _init_winotify_listener(st)

    def _current_symbol() -> str:
        """Symbol for History / Backtest / pipelines (watchlist selection or fallback)."""
        s = str(st.get("selected_symbol") or "").strip().upper()
        if s:
            return s
        for w in st.get("watchlist") or []:
            u = str(w.get("symbol", "")).strip().upper()
            if u:
                return u
        if _APP_SYMBOLS:
            return str(_APP_SYMBOLS[0]).upper()
        return str(getattr(config, "STOCK_SYMBOL", "AVALON")).upper()

    def _rail_page_title(idx: int) -> str:
        names = {
            0: "Screener",
            1: "History",
            2: "Backtest",
            3: "Debug",
            4: "Settings",
        }
        return f"TradePre - {names.get(idx, 'TradePre')}"

    def log_diag(msg: str) -> None:
        st["diag_log"] = (msg + "\n" + st["diag_log"])[:8000]

    # --- Snackbar helper -----------------------------------------------------
    def snack(msg: str, err: bool = False, action_label: str | None = None, on_action=None) -> None:
        action = None
        if action_label and on_action:
            action = ft.SnackBarAction(label=action_label, on_click=on_action)
        page.snack_bar = ft.SnackBar(
            ft.Text(msg, color=ft.Colors.WHITE),
            bgcolor=ft.Colors.RED_700 if err else ft.Colors.GREEN_700,
            action=action,
        )
        page.snack_bar.open = True

    async def snack_async(
        msg: str,
        err: bool = False,
        action_label: str | None = None,
        on_action=None,
    ) -> None:
        snack(msg, err=err, action_label=action_label, on_action=on_action)
        page.update()

    def post_snack(msg: str, err: bool = False, action_label: str | None = None, on_action=None) -> None:
        """Schedule snack on UI loop from any thread."""
        try:
            page.run_task(snack_async, msg, err, action_label, on_action)
        except RuntimeError:
            # Page / session already torn down (e.g. after a fatal UI error).
            pass

    def logout_to_login(_: ft.ControlEvent | None = None) -> None:
        """Clear session UI and return to login (token recovery)."""
        obs = st.get("observer")
        if obs is not None:
            try:
                obs.stop()
                obs.join(timeout=2.0)
            except Exception:
                traceback.print_exc()
            st["observer"] = None
        try:
            run_daily.request_intraday_loop_stop()
        except Exception:
            pass
        st["logged_in"] = False
        st["rail_index"] = 0
        st["periodic_started"] = False
        t = st.get("wl_spinner_timer")
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass
        st["wl_spinner_timer"] = None
        clear_token_cache()
        try:
            set_key(str(_ENV_PATH), "KITE_ACCESS_TOKEN", "your_access_token", quote_mode="always")
        except Exception:
            pass
        load_dotenv(_ENV_PATH, override=True)
        os.environ["KITE_ACCESS_TOKEN"] = os.getenv("KITE_ACCESS_TOKEN", "your_access_token")
        if hasattr(config, "KITE_ACCESS_TOKEN"):
            config.KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "your_access_token")
        root.content = login_view
        login_status.value = ""
        page.update()

    def on_token_expired() -> None:
        post_snack(
            "Access token expired. Please re-login.",
            err=True,
            action_label="Re-login",
            on_action=logout_to_login,
        )

    # --- Login status + settings field bundles (rail vs pre-login) ------------
    login_status = ft.Text("", color=ft.Colors.AMBER_200, width=480, text_align=ft.TextAlign.CENTER)

    rail_k = ft.TextField(label="Kite API key", width=420, dense=True)
    rail_s = ft.TextField(label="Kite API secret", password=True, can_reveal_password=True, width=420, dense=True)
    rail_o = ft.TextField(label="OpenAI API key", password=True, can_reveal_password=True, width=420, dense=True)
    rail_param_flds: dict[str, ft.TextField] = {
        k: ft.TextField(label=k, width=420, dense=True) for k in _SETTINGS_KEYS
    }

    pre_k = ft.TextField(label="Kite API key", width=420, dense=True)
    pre_s = ft.TextField(label="Kite API secret", password=True, can_reveal_password=True, width=420, dense=True)
    pre_o = ft.TextField(label="OpenAI API key", password=True, can_reveal_password=True, width=420, dense=True)
    pre_param_flds: dict[str, ft.TextField] = {
        k: ft.TextField(label=k, width=420, dense=True) for k in _SETTINGS_KEYS
    }

    def _refresh_settings_inputs(
        k_tf: ft.TextField, s_tf: ft.TextField, o_tf: ft.TextField, pf: dict[str, ft.TextField]
    ) -> None:
        """Populate fields from ``user_api_keys.json``, ``.env``, and effective model params."""
        _hydrate_api_keys_into_process()
        vals = dotenv_values(str(_ENV_PATH))
        jk = _load_user_api_keys_raw()
        k_tf.value = (jk.get("KITE_API_KEY") or vals.get("KITE_API_KEY") or "").strip()
        s_tf.value = (jk.get("KITE_API_SECRET") or vals.get("KITE_API_SECRET") or "").strip()
        o_tf.value = (jk.get("OPENAI_API_KEY") or vals.get("OPENAI_API_KEY") or "").strip()
        for key in _SETTINGS_KEYS:
            pf[key].value = str(get_effective_param(key))

    def _save_settings_bundle(
        k_tf: ft.TextField, s_tf: ft.TextField, o_tf: ft.TextField, pf: dict[str, ft.TextField]
    ) -> bool:
        """Persist API keys + model overrides. Returns False if validation failed."""
        casters = {
            "LABEL_HORIZON": int,
            "LEVEL_TOUCH_BUFFER": float,
            "CONFIDENCE_THRESHOLD": float,
            "HIGH_CONFIDENCE": float,
            "ENSEMBLE_AGREEMENT_MIN": int,
            "WALK_FORWARD_FOLDS": int,
            "WALK_FORWARD_FOLDS_INTRADAY": int,
            "TEST_SPLIT_DAYS": int,
            "WARMUP_ROWS": int,
        }
        merged = dict(_load_user_settings_raw())
        for k, tf in pf.items():
            raw = str(tf.value or "").strip()
            if raw == "":
                merged.pop(k, None)
                continue
            fn = casters.get(k)
            if fn is None:
                continue
            try:
                merged[k] = int(round(float(raw))) if fn is int else float(raw)
            except (TypeError, ValueError):
                snack(f"Invalid value for {k}", err=True)
                return False
        try:
            _save_user_api_keys_file(str(k_tf.value or ""), str(s_tf.value or ""), str(o_tf.value or ""))
            _save_user_settings_json(merged)
        except Exception as e:
            snack(f"Save failed: {e}", err=True)
            return False
        page.update()
        return True

    # -------------------------------------------------------------------------
    # --- Watchlist (rail index 0): search + live LTP ------------------------
    # -------------------------------------------------------------------------
    wl_market_banner = ft.Text(_market_schedule_message(datetime.now(IST)), size=13, color=ft.Colors.CYAN_200)
    wl_ltp_spinner = ft.ProgressRing(visible=False, width=22, height=22)
    ins_cache_spinner = ft.ProgressRing(visible=False, width=18, height=18)
    watch_search = ft.TextField(
        label="Search NSE / BSE (symbol or partial)",
        hint_text="Press Enter or the search icon to run",
        width=340,
        dense=True,
        on_submit=lambda e: run_watch_search(e),
    )
    watch_search_btn = ft.IconButton(
        icon=ft.Icons.SEARCH,
        tooltip="Search instruments",
        on_click=lambda e: run_watch_search(e),
    )
    watch_results_rows = ft.Column(spacing=4, tight=True)

    def on_close_search_results(_: ft.ControlEvent | None = None) -> None:
        _hide_search_results()
        page.update()

    watch_results_header = ft.Row(
        [
            ft.Text("Search results", size=12, weight=ft.FontWeight.W_600, color=ft.Colors.GREY_300),
            ft.Container(expand=True),
            ft.IconButton(
                icon=ft.Icons.CLOSE,
                icon_size=20,
                tooltip="Close results",
                style=ft.ButtonStyle(padding=4),
                on_click=on_close_search_results,
            ),
        ],
        tight=True,
    )
    watch_results_hint = ft.Text(
        "Tap a row or + to add. NSE and BSE are separate listings.",
        size=11,
        color=ft.Colors.GREY_500,
    )
    watch_results_inner = ft.Column(
        [
            watch_results_header,
            watch_results_hint,
            watch_results_rows,
        ],
        spacing=8,
        tight=True,
        scroll=ft.ScrollMode.AUTO,
    )
    watch_results_wrap = ft.Container(
        content=watch_results_inner,
        bgcolor=ft.Colors.GREY_900,
        border=ft.Border.all(1, ft.Colors.GREY_700),
        border_radius=8,
        visible=False,
        height=0,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )
    screener_empty_label = ft.Text(
        "No stocks in watchlist. Use search above to add NSE/BSE equities.",
        color=ft.Colors.GREY_500,
        size=14,
    )
    screener_empty_strip = ft.Container(content=screener_empty_label, padding=8, visible=False)
    screener_count_lbl = ft.Text("0 symbols", size=12, color=ft.Colors.GREY_400)
    wl_exchange_dd = ft.Dropdown(
        label="Exchange",
        width=120,
        dense=True,
        value="All",
        options=[ft.dropdown.Option("All"), ft.dropdown.Option("NSE"), ft.dropdown.Option("BSE")],
        tooltip="Limit the table to symbols on one exchange. Your saved watchlist can include both NSE and BSE.",
    )

    def on_wl_exchange_change(e: ft.ControlEvent) -> None:
        # Web: ``wl_exchange_dd.value`` can still be the previous value inside ``on_change``;
        # read the dropdown instance attached to this event so the filter matches the UI.
        c = e.control
        v = getattr(c, "value", None) if c is not None else None
        if v is None and getattr(e, "data", None) is not None:
            v = e.data
        if v is None:
            v = wl_exchange_dd.value
        fx = str(v or "All").strip() or "All"
        st["wl_exchange_filter"] = fx
        if str(wl_exchange_dd.value or "") != fx:
            wl_exchange_dd.value = fx
        rebuild_watchlist_ui()

    wl_exchange_dd.on_change = on_wl_exchange_change

    tab_overview = ft.TextButton("Overview")
    tab_liquidity = ft.TextButton("Liquidity")

    def _style_screener_tabs() -> None:
        o = st.get("wl_screener_tab", 0) == 0
        active_bg = ft.Colors.TEAL_900
        active_fg = ft.Colors.TEAL_50
        idle_bg = ft.Colors.with_opacity(0.55, ft.Colors.BLUE_GREY_900)
        idle_fg = ft.Colors.GREY_500
        tab_overview.style = ft.ButtonStyle(
            color=active_fg if o else idle_fg,
            bgcolor=active_bg if o else idle_bg,
        )
        tab_liquidity.style = ft.ButtonStyle(
            color=active_fg if not o else idle_fg,
            bgcolor=active_bg if not o else idle_bg,
        )

    def on_tab_overview(_: ft.ControlEvent) -> None:
        st["wl_screener_tab"] = 0
        _style_screener_tabs()
        screener_dt.columns = _screener_overview_columns()
        rebuild_watchlist_ui()
        _page_update()

    def on_tab_liquidity(_: ft.ControlEvent) -> None:
        st["wl_screener_tab"] = 1
        _style_screener_tabs()
        screener_dt.columns = _screener_liquidity_columns()
        rebuild_watchlist_ui()
        _page_update()

    tab_overview.on_click = on_tab_overview
    tab_liquidity.on_click = on_tab_liquidity
    _style_screener_tabs()

    def on_screener_refresh(_: ft.ControlEvent) -> None:
        st["watchlist_ltp_next"] = 0.0
        _fetch_watchlist_ltp_bg(silent=True)
        page.update()

    screener_refresh_btn = ft.IconButton(
        icon=ft.Icons.REFRESH,
        tooltip="Refresh quotes",
        on_click=on_screener_refresh,
    )

    screener_dt = ft.DataTable(
        columns=_screener_overview_columns(),
        rows=[],
        border=ft.Border.all(1, ft.Colors.GREY_800),
        heading_row_color=ft.Colors.BLACK54,
        heading_row_height=40,
        data_row_min_height=38,
        horizontal_lines=ft.BorderSide(1, ft.Colors.GREY_900),
        vertical_lines=ft.BorderSide(1, ft.Colors.GREY_900),
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
        expand=True,
    )

    def _guard_screener_table() -> None:
        _ensure_table_has_visible_column(screener_dt)

    def _page_update() -> None:
        _guard_screener_table()
        page.update()

    def refresh_market_lines() -> None:
        base = _market_schedule_message(datetime.now(IST))
        if st.get("rail_index") == 0 and not _ist_regular_session_open():
            wl_market_banner.value = f"{base} · Market closed"
        else:
            wl_market_banner.value = base

    def _ist_regular_session_open() -> bool:
        return _seconds_until_next_5min_candle(datetime.now(IST)) is not None

    def _kick_instrument_cache_load() -> None:
        """Background load of NSE+BSE instrument master (once per session)."""
        if st.get("instruments_ready") or st.get("instruments_loading"):
            return

        def worker() -> None:
            loaded_ok = False
            try:
                load_dotenv(_ENV_PATH, override=True)
                from kiteconnect import KiteConnect

                ak = os.getenv("KITE_API_KEY", "").strip()
                tok = os.getenv("KITE_ACCESS_TOKEN", "").strip()
                if not ak or not tok:
                    pass
                else:
                    k = KiteConnect(api_key=ak)
                    k.set_access_token(tok)
                    nse = k.instruments("NSE")
                    bse = k.instruments("BSE")
                    merged = list(nse) + list(bse)
                    with _INSTRUMENTS_CACHE_LOCK:
                        _INSTRUMENTS_CACHE.clear()
                        _INSTRUMENTS_CACHE.extend(merged)
                    loaded_ok = len(merged) > 0
            except BaseException as e:
                log_diag(f"instrument cache load: {e}\n{traceback.format_exc()}")

            async def _done() -> None:
                st["instruments_loading"] = False
                ins_cache_spinner.visible = False
                if loaded_ok:
                    st["instruments_ready"] = True
                _page_update()

            page.run_task(_done)

        st["instruments_loading"] = True
        ins_cache_spinner.visible = True
        _page_update()
        threading.Thread(target=worker, daemon=True).start()

    def _hide_search_results() -> None:
        watch_results_wrap.visible = False
        watch_results_wrap.height = 0
        watch_results_rows.controls.clear()
        watch_results_inner.height = None

    def _build_search_result_row(ins: dict[str, Any]) -> ft.Control:
        ts = str(ins.get("tradingsymbol", ""))
        ex = str(ins.get("exchange", ""))
        nm = str(ins.get("name", ""))[:52]

        def add(_: ft.ControlEvent | None = None, _ins=ins) -> None:
            add_from_instrument(_ins)

        inner = ft.Container(
            content=ft.Row(
                [
                    ft.Column(
                        [
                            ft.Text(f"{ts} ({ex})", size=13, weight=ft.FontWeight.W_600),
                            ft.Text(nm or "—", size=11, color=ft.Colors.GREY_400),
                        ],
                        spacing=2,
                        tight=True,
                        expand=True,
                    ),
                    ft.IconButton(
                        icon=ft.Icons.ADD_CIRCLE_OUTLINE,
                        tooltip="Add to watchlist",
                        on_click=add,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            padding=ft.padding.Padding(left=8, top=6, right=8, bottom=6),
            border_radius=6,
            bgcolor=ft.Colors.GREY_800,
        )
        return ft.GestureDetector(
            mouse_cursor=ft.MouseCursor.CLICK,
            on_tap=add,
            content=inner,
        )

    def _skip_noise_instrument(tsym: str, q: str) -> bool:
        """Hide bonds/debt tickers when query is short alphabetic substring (e.g. ``TCS`` vs ``835TCSL27``)."""
        if q == tsym:
            return False
        if len(q) > 6 or not q.isalpha():
            return False
        if any(ch.isdigit() for ch in tsym) or "-" in tsym:
            return True
        return False

    def _symbol_matches_query(tsym: str, q: str) -> bool:
        """Match tradingsymbol to query; short alphabetic queries use prefix-only (avoids ``TCS`` → ``WSTCSTPAPR``)."""
        if q == tsym:
            return True
        if len(q) <= 5 and q.isalpha():
            return tsym.startswith(q)
        return q in tsym

    def _gather_search_hits(q: str, cache: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for ins in cache:
            ex = str(ins.get("exchange", "")).upper()
            if ex not in ("NSE", "BSE"):
                continue
            if str(ins.get("instrument_type", "")).upper() != "EQ":
                continue
            tsym = str(ins.get("tradingsymbol", "")).upper()
            if not tsym:
                continue
            if not _symbol_matches_query(tsym, q):
                continue
            if _skip_noise_instrument(tsym, q):
                continue
            if q == tsym:
                rank = 0
            elif tsym.startswith(q):
                rank = 1
            else:
                rank = 2
            scored.append((rank, tsym, ins))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [t[2] for t in scored[:50]]

    def run_watch_search(_: ft.ControlEvent | None = None) -> None:
        q = str(watch_search.value or "").strip().upper()
        if len(q) < 1:
            snack("Enter a symbol or partial name.", err=True)
            page.update()
            return
        with _INSTRUMENTS_CACHE_LOCK:
            cache = list(_INSTRUMENTS_CACHE)
        if not cache:
            snack("Instrument list still loading — try again in a few seconds.", err=True)
            page.update()
            return
        hits = _gather_search_hits(q, cache)
        watch_results_rows.controls.clear()
        if not hits:
            snack("No matching instruments.", err=True)
            _hide_search_results()
            page.update()
            return

        for ins in hits[:40]:
            watch_results_rows.controls.append(_build_search_result_row(ins))
        n = len(watch_results_rows.controls)
        watch_results_inner.height = min(120 + n * 64, 260)
        watch_results_wrap.height = None
        watch_results_wrap.visible = True
        page.update()

    def add_from_instrument(ins: dict[str, Any]) -> None:
        tsym = str(ins.get("tradingsymbol", "")).strip().upper()
        ex = str(ins.get("exchange", "NSE")).strip().upper()
        try:
            tok = int(ins.get("instrument_token") or 0)
        except (TypeError, ValueError):
            snack("Invalid instrument.", err=True)
            page.update()
            return
        if not tsym or not tok:
            return
        sym = tsym
        for w in st["watchlist"]:
            if int(w.get("instrument_token", 0)) == tok:
                snack("Already in watchlist", err=True)
                page.update()
                return
            if str(w.get("symbol", "")).upper() == sym and str(w.get("exchange", "")).upper() == ex:
                snack("Already in watchlist", err=True)
                page.update()
                return
        row = {"symbol": sym, "instrument_token": tok, "exchange": ex, "tradingsymbol": tsym}
        st["watchlist"].append(row)
        try:
            _save_watchlist_file(list(st["watchlist"]))
        except OSError as e:
            st["watchlist"].pop()
            snack(f"Could not save watchlist: {e}", err=True)
            page.update()
            return
        st["selected_symbol"] = sym
        _hide_search_results()
        watch_search.value = ""
        rebuild_watchlist_ui()
        _page_update()

    def remove_watch_by_token(token: int) -> None:
        wl = list(st.get("watchlist") or [])
        for i, w in enumerate(wl):
            if int(w.get("instrument_token", 0)) == token:
                remove_watch_at(i)
                return

    def remove_watch_at(idx: int) -> None:
        try:
            wl = list(st.get("watchlist") or [])
            if 0 <= idx < len(wl):
                removed = wl.pop(idx)
                rem_tok = int(removed.get("instrument_token", 0))
                st["watchlist"] = wl
                _save_watchlist_file(wl)
                if st.get("screener_mode") == "detail" and rem_tok == int(st.get("detail_token", 0)):
                    st["screener_mode"] = "list"
                    st["detail_chart_live_gen"] = int(st.get("detail_chart_live_gen", 0)) + 1
                    page.title = _rail_page_title(0)
                    screener_hdr_list.visible = True
                    screener_body_list.visible = True
                    screener_hdr_detail.visible = False
                    screener_body_detail.visible = False
            if st["watchlist"]:
                st["selected_symbol"] = str(st["watchlist"][0]["symbol"]).upper()
            else:
                st["selected_symbol"] = str(
                    _init_u[0] if _init_u else getattr(config, "STOCK_SYMBOL", "AVALON")
                ).upper()
            rebuild_watchlist_ui()
            _page_update()
        except Exception as e:
            snack(f"Remove failed: {e}", err=True)
            _page_update()

    _detail_open_ref: dict[str, Any] = {"fn": None}

    def _filtered_watchlist() -> list[dict[str, Any]]:
        wl = list(st.get("watchlist") or [])
        fx = str(st.get("wl_exchange_filter") or wl_exchange_dd.value or "All")
        if fx == "All":
            return wl
        return [w for w in wl if str(w.get("exchange", "NSE")).upper() == fx]

    def rebuild_watchlist_ui(*, kick_quotes: bool = True) -> None:
        if st.get("screener_mode") == "detail":
            return
        tab = int(st.get("wl_screener_tab", 0))
        screener_dt.columns = _screener_columns_for_tab(tab)
        screener_dt.rows = []
        wl_all = list(st.get("watchlist") or [])
        filtered = _filtered_watchlist()
        fx = str(st.get("wl_exchange_filter") or wl_exchange_dd.value or "All")
        screener_count_lbl.value = f"Table: {len(filtered)} visible · {len(wl_all)} saved (Exchange: {fx})"

        # Read signals once for all symbols
        signal_map: dict[str, dict] = {}
        try:
            _preds_5min_all = _read_jsonl_tail(_PREDICTIONS_5MIN, max_lines=500)
            _preds_daily_all = _read_jsonl_tail(_PREDICTIONS_DAILY, max_lines=500)
            _pred_by_sym: dict[str, dict] = {}
            for _p in reversed((*_preds_5min_all, *_preds_daily_all)):
                _s = str(_p.get("symbol", "")).upper()
                if _s and _s not in _pred_by_sym:
                    _pred_by_sym[_s] = _p
            for sym_entry in wl_all:
                sym = str(sym_entry.get("symbol", "")).upper()
                pred = _pred_by_sym.get(sym)
                if pred:
                    signal_map[sym] = pred
        except Exception:
            pass  # Fail silently

        if not wl_all:
            screener_empty_label.value = (
                "No stocks in watchlist. Use search above to add NSE/BSE equities, then refresh."
            )
            screener_empty_strip.visible = True
            st["wl_row_cells"] = {}
            _page_update()
            return

        screener_empty_strip.visible = len(filtered) == 0
        if len(filtered) == 0:
            st["wl_row_cells"] = {}
            screener_empty_label.value = (
                f'No rows match Exchange "{fx}". You still have {len(wl_all)} saved symbol(s) — '
                f'set Exchange to All, or add listings on {fx}.'
            )
            screener_dt.rows = []
            _page_update()
            return

        sel = str(st.get("selected_symbol") or "").upper()

        def _cell(s: str) -> ft.Text:
            return ft.Text(s, size=11, color=ft.Colors.GREY_300)
        
        def _rr_cell(sym: str) -> ft.Control:
            pred = signal_map.get(sym)
            if not pred:
                return _cell("—")
            pred_sym = str(pred.get("symbol", "")).strip().upper()
            if pred_sym and pred_sym != sym:
                return _cell("—")
            risk = pred.get("risk") if isinstance(pred.get("risk"), dict) else {}
            rr = risk.get("risk_reward")
            if rr is None:
                ens = pred.get("ensemble") or {}
                if str(ens.get("signal") or pred.get("signal")) == "PAUSED":
                    return _cell("—")
                return _cell("—")
            try:
                rv = float(rr)
                col = ft.Colors.GREEN_400 if rv >= 1.5 else ft.Colors.AMBER_400 if rv >= 1.0 else ft.Colors.RED_400
                return ft.Text(f"{rv:.2f}", size=11, color=col, weight=ft.FontWeight.W_600)
            except (TypeError, ValueError):
                return _cell("—")

        def _signal_badge(sym: str, exch: str = "", vol_hint: Any = None) -> ft.Control:
            """Create signal badge for symbol."""
            if _is_index_symbol(sym, exch, vol_hint):
                return ft.Container(
                    content=ft.Text("INDEX", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.GREY_400),
                    bgcolor=ft.Colors.with_opacity(0.12, ft.Colors.GREY_600),
                    border=ft.Border.all(0.5, ft.Colors.with_opacity(0.35, ft.Colors.GREY_500)),
                    border_radius=4,
                    padding=ft.Padding(8, 3, 8, 3),
                )
            pred = signal_map.get(sym)
            if not pred:
                return _cell("—")
            pred_sym = str(pred.get("symbol", "")).strip().upper()
            if pred_sym and pred_sym != sym:
                return _cell("—")
            ens = pred.get("ensemble") or {}
            sig = str(
                ens.get("signal") or pred.get("signal") or pred.get("prediction") or "NO_TRADE"
            ).upper()
            if sig == "PAUSED":
                return ft.Container(
                    content=ft.Text("PAUSED", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.AMBER_200),
                    bgcolor=ft.Colors.with_opacity(0.2, ft.Colors.AMBER_400),
                    border_radius=4,
                    padding=ft.Padding(6, 2, 6, 2),
                )
            if sig == "BULLISH":
                dot_color = ft.Colors.GREEN_400
                text = "BULL"
            elif sig == "BEARISH":
                dot_color = ft.Colors.RED_400
                text = "BEAR"
            else:
                dot_color = ft.Colors.GREY_500
                text = "—"

            return ft.Container(
                content=ft.Row(
                    [
                        ft.Container(
                            width=6,
                            height=6,
                            border_radius=3,
                            bgcolor=dot_color,
                        ),
                        ft.Text(text, size=11, weight=ft.FontWeight.W_600, color=ft.Colors.GREY_300),
                    ],
                    spacing=4,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                bgcolor=ft.Colors.with_opacity(0.15, dot_color),
                border=ft.Border.all(0.5, ft.Colors.with_opacity(0.4, dot_color)),
                border_radius=4,
                padding=ft.Padding(8, 3, 8, 3),
            )

        cells: dict[int, dict[str, ft.Text]] = {}
        for w in filtered:
            sym = str(w["symbol"]).upper()
            ex = str(w.get("exchange", "NSE")).upper()
            tok = int(w["instrument_token"])
            last_t = _cell("—")
            with _ltp_snapshot_lock:
                snap_lp = _LTP_LAST_SNAPSHOT.get(tok)
            if snap_lp is not None and math.isfinite(snap_lp) and snap_lp > 0:
                last_t.value = f"{snap_lp:.2f}"
                last_t.color = ft.Colors.GREY_500
            day_t = _cell("—")
            tick_t = _cell("—")
            vol_t = _cell("—")
            o_t = _cell("—")
            h_t = _cell("—")
            lo_t = _cell("—")
            p_t = _cell("—")
            sig_badge = _signal_badge(sym, ex, vol_t.value if hasattr(vol_t, "value") else None)

            sym_ctrl = ft.GestureDetector(
                mouse_cursor=ft.MouseCursor.CLICK,
                on_tap=lambda e, fw=dict(w): _detail_open_ref["fn"](fw) if _detail_open_ref["fn"] is not None else None,
                content=ft.Text(sym, size=12, weight=ft.FontWeight.W_700),
            )
            rr_t = _rr_cell(sym)
            if tab == 0:
                row_ctrls: list[ft.Control] = [
                    sym_ctrl, _cell(ex), last_t, day_t, tick_t, vol_t, rr_t, sig_badge,
                ]
            else:
                row_ctrls = [sym_ctrl, _cell(ex), last_t, vol_t, o_t, h_t, lo_t, p_t, sig_badge]

            rm = ft.IconButton(
                icon=ft.Icons.CLOSE,
                icon_size=18,
                tooltip="Remove",
                on_click=lambda e, t=tok: remove_watch_by_token(t),
            )
            dcells = [ft.DataCell(c) for c in row_ctrls] + [ft.DataCell(rm)]
            is_sel = sym == sel
            row_bg = (
                ft.Colors.with_opacity(0.18, ft.Colors.INDIGO_200)
                if is_sel
                else ft.Colors.with_opacity(0.04, ft.Colors.WHITE)
            )
            screener_dt.rows.append(
                ft.DataRow(
                    cells=dcells,
                    selected=is_sel,
                    color=row_bg,
                )
            )
            if tab == 0:
                cells[tok] = {"last": last_t, "day": day_t, "tick": tick_t, "vol": vol_t}
            else:
                cells[tok] = {"last": last_t, "vol": vol_t, "o": o_t, "h": h_t, "low": lo_t, "prev": p_t}

        st["wl_row_cells"] = cells
        if filtered and kick_quotes:
            _fetch_watchlist_ltp_bg(silent=True)
        _page_update()

    def _cancel_wl_spinner_timer() -> None:
        t = st.get("wl_spinner_timer")
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass
            st["wl_spinner_timer"] = None

    def _arm_delayed_wl_spinner() -> None:
        def fire() -> None:
            async def a() -> None:
                if not st.get("logged_in") or int(st.get("rail_index", -1)) != 0:
                    return
                wl_ltp_spinner.visible = True
                _page_update()

            try:
                page.run_task(a)
            except RuntimeError:
                pass

        _cancel_wl_spinner_timer()
        tm = threading.Timer(0.32, fire)
        tm.daemon = True
        st["wl_spinner_timer"] = tm
        tm.start()

    def _fetch_watchlist_ltp_bg(*, silent: bool = False) -> None:
        wl = list(st.get("watchlist") or [])

        async def fin() -> None:
            _cancel_wl_spinner_timer()
            wl_ltp_spinner.visible = False
            _page_update()

        if not wl:
            page.run_task(fin)
            return

        def worker() -> None:
            if not silent:
                _arm_delayed_wl_spinner()
            try:
                load_dotenv(_ENV_PATH, override=True)
                from kiteconnect import KiteConnect

                ak = os.getenv("KITE_API_KEY", "").strip()
                tok = os.getenv("KITE_ACCESS_TOKEN", "").strip()
                if not ak or not tok:
                    raise RuntimeError("Kite credentials missing")
                k = KiteConnect(api_key=ak)
                k.set_access_token(tok)
                keys = [f"{w['exchange']}:{w.get('tradingsymbol') or w['symbol']}" for w in wl]
                raw: dict[str, Any] = {}
                try:
                    raw = k.quote(keys) or {}
                except Exception:
                    raw = {}
                if not raw:
                    raw = k.ltp(keys) or {}

                quotes: dict[int, dict[str, Any]] = {}
                for w in wl:
                    qk = f"{w['exchange']}:{w.get('tradingsymbol') or w['symbol']}"
                    blk = raw.get(qk) if isinstance(raw, dict) else None
                    if not isinstance(blk, dict):
                        continue
                    itok = int(w["instrument_token"])
                    lp = float(blk.get("last_price") or 0.0)
                    ohlc = blk.get("ohlc") if isinstance(blk.get("ohlc"), dict) else {}
                    prev = float(ohlc.get("close") or 0.0)
                    o_ = float(ohlc.get("open") or 0.0)
                    hi = float(ohlc.get("high") or 0.0)
                    lo = float(ohlc.get("low") or 0.0)
                    vol = blk.get("volume")
                    vi: int | None
                    try:
                        vi = int(vol) if vol is not None else None
                    except (TypeError, ValueError):
                        vi = None
                    day_pct: float | None = None
                    if prev > 0 and lp > 0:
                        day_pct = (lp - prev) / prev * 100.0
                    quotes[itok] = {
                        "last": lp,
                        "day_pct": day_pct,
                        "vol": vi,
                        "o": o_,
                        "h": hi,
                        "low": lo,
                        "prev": prev,
                    }

                async def apply() -> None:
                    _cancel_wl_spinner_timer()
                    wl_ltp_spinner.visible = False
                    tab = int(st.get("wl_screener_tab", 0))
                    cmap: dict[int, dict[str, ft.Text]] = st.get("wl_row_cells") or {}

                    def _set(t: ft.Text, s: str) -> None:
                        if t.value != s:
                            t.value = s
                        t.color = ft.Colors.GREY_300

                    def _set_col(t: ft.Text, s: str, pos: bool | None) -> None:
                        """Always assign text + color so value/sign never get out of sync."""
                        t.value = s
                        if pos is True:
                            t.color = ft.Colors.GREEN_400
                        elif pos is False:
                            t.color = ft.Colors.RED_400
                        else:
                            t.color = ft.Colors.GREY_400

                    def _sign_bucket(x: float | None) -> bool | None:
                        if x is None:
                            return None
                        try:
                            xf = float(x)
                        except (TypeError, ValueError):
                            return None
                        if not math.isfinite(xf):
                            return None
                        if xf > 1e-9:
                            return True
                        if xf < -1e-9:
                            return False
                        return None

                    def _set_last(t: ft.Text, s: str) -> None:
                        t.value = s
                        if s == "—":
                            t.color = ft.Colors.GREY_400
                        else:
                            t.color = ft.Colors.GREY_200

                    for itok, q in quotes.items():
                        c = cmap.get(itok)
                        if not c:
                            continue
                        lp = float(q.get("last") or 0.0)
                        _set_last(c["last"], f"{lp:.2f}" if lp else "—")

                        with _ltp_snapshot_lock:
                            prev_snap = _LTP_LAST_SNAPSHOT.get(itok)
                            _LTP_LAST_SNAPSHOT[itok] = lp

                        if tab == 0:
                            dp = q.get("day_pct")
                            if dp is not None and math.isfinite(float(dp)):
                                dpf = float(dp)
                                _set_col(c["day"], f"{dpf:+.2f}%", _sign_bucket(dpf))
                            else:
                                _set_col(c["day"], "—", None)
                            if prev_snap is None:
                                _set_col(c["tick"], "—", None)
                            elif abs(lp - prev_snap) < 1e-9:
                                _set_col(c["tick"], "—", None)
                            else:
                                dlt = lp - prev_snap
                                pct = (dlt / prev_snap * 100.0) if (prev_snap is not None and abs(prev_snap) > 1e-9) else 0.0
                                _set_col(
                                    c["tick"],
                                    f"{dlt:+.2f} ({pct:+.4f}%)",
                                    _sign_bucket(dlt),
                                )
                            vi = q.get("vol")
                            if vi is not None and vi >= 0:
                                _set(c["vol"], f"{vi:,}")
                            else:
                                _set(c["vol"], "—")
                        else:
                            vi = q.get("vol")
                            if vi is not None and vi >= 0:
                                _set(c["vol"], f"{vi:,}")
                            else:
                                _set(c["vol"], "—")
                            pv = float(q.get("prev") or 0.0)
                            _set_col(c["prev"], f"{pv:.2f}" if pv else "—", None)
                            if lp and pv > 0:
                                day_pct = (lp - pv) / pv * 100.0
                                _set_col(c["last"], f"{lp:.2f}", _sign_bucket(day_pct))
                            else:
                                _set_last(c["last"], f"{lp:.2f}" if lp else "—")
                            o_ = float(q.get("o") or 0.0)
                            hi = float(q.get("h") or 0.0)
                            lo = float(q.get("low") or 0.0)
                            if q.get("o") and pv > 0:
                                _set_col(c["o"], f"{o_:.2f}", _sign_bucket((o_ - pv) / pv * 100.0))
                            elif q.get("o"):
                                _set_col(c["o"], f"{o_:.2f}", None)
                            else:
                                _set_col(c["o"], "—", None)
                            if q.get("h") and pv > 0:
                                _set_col(c["h"], f"{hi:.2f}", _sign_bucket((hi - pv) / pv * 100.0))
                            elif q.get("h"):
                                _set_col(c["h"], f"{hi:.2f}", None)
                            else:
                                _set_col(c["h"], "—", None)
                            if q.get("low") and pv > 0:
                                _set_col(c["low"], f"{lo:.2f}", _sign_bucket((lo - pv) / pv * 100.0))
                            elif q.get("low"):
                                _set_col(c["low"], f"{lo:.2f}", None)
                            else:
                                _set_col(c["low"], "—", None)

                    refresh_market_lines()
                    _page_update()

                page.run_task(apply)
            except BaseException as e:

                async def err() -> None:
                    _cancel_wl_spinner_timer()
                    wl_ltp_spinner.visible = False
                    post_snack(f"Quote update failed: {e}", err=True)
                    _page_update()

                page.run_task(err)

        threading.Thread(target=worker, daemon=True).start()

    # --- Screener list vs symbol detail (chart + quote) ----------------------
    _screener_title_col = ft.Column(
        [
            ft.Text("Stock Screener", size=22, weight=ft.FontWeight.W_600),
            ft.Text("Your watchlist — quotes from Kite", size=12, color=ft.Colors.GREY_500),
        ],
        spacing=2,
        tight=True,
    )
    _screener_top_toolbar = ft.Row(
        [
            _screener_title_col,
            ft.Container(expand=True),
            screener_refresh_btn,
            ft.Row(
                [watch_search, watch_search_btn, ins_cache_spinner],
                spacing=4,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
    )
    _screener_filter_toolbar = ft.Row(
        [
            wl_exchange_dd,
            screener_count_lbl,
            ft.Container(width=12),
            ft.Text("View", size=12, color=ft.Colors.GREY_500),
            tab_overview,
            tab_liquidity,
        ],
        spacing=8,
        wrap=True,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    _screener_banner_toolbar = ft.Row(
        [wl_market_banner, wl_ltp_spinner],
        spacing=12,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    screener_hdr_list = ft.Column(
        [_screener_top_toolbar, _screener_filter_toolbar, _screener_banner_toolbar],
        spacing=8,
    )
    screener_body_list = ft.Column(
        [
            watch_results_wrap,
            ft.Divider(),
            screener_empty_strip,
            ft.Container(
                alignment=ft.Alignment(-1, -1),
                expand=True,
                clip_behavior=ft.ClipBehavior.HARD_EDGE,
                content=ft.Row(
                    [ft.Container(content=screener_dt, expand=True)],
                    expand=True,
                    scroll=ft.ScrollMode.AUTO,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
            ),
        ],
        expand=True,
        spacing=8,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )

    detail_sym_title = ft.Text("", size=26, weight=ft.FontWeight.W_600)
    detail_bc = ft.Text("", size=11, color=ft.Colors.GREY_600)
    detail_exch_txt = ft.Text("", size=12, weight=ft.FontWeight.W_600)
    detail_exch_chip = ft.Container(
        content=detail_exch_txt,
        padding=8,
        bgcolor=ft.Colors.BLUE_GREY_900,
        border_radius=20,
    )
    detail_sess_lbl = ft.Text("", size=11, color=ft.Colors.GREY_500)
    detail_price_big = ft.Text("", size=32, weight=ft.FontWeight.W_600)
    detail_inr_txt = ft.Text(" INR", size=14, color=ft.Colors.GREY_400)
    detail_chg = ft.Text("", size=16)
    detail_asof = ft.Text("", size=11, color=ft.Colors.GREY_500)
    detail_refresh_dot = ft.Container(
        width=8,
        height=8,
        border_radius=5,
        bgcolor=ft.Colors.GREEN_400,
        visible=False,
        animate_opacity=ft.Animation(2000, ft.AnimationCurve.EASE_IN_OUT),
        opacity=1.0,
    )
    detail_asof_row = ft.Row(
        [detail_asof, detail_refresh_dot],
        spacing=8,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    


    _pipeline_tooltip = None if _PIPELINE_MODULES_OK else "Pipeline modules not found"
    _pipeline_dis = not _PIPELINE_MODULES_OK

    pipeline_signal_body = ft.Column([], spacing=6)
    pipeline_empty_actions = ft.Row([], spacing=8, wrap=True, visible=True)
    pipeline_retrain_ring = ft.ProgressRing(width=16, height=16, visible=False)
    pipeline_retrain_lbl = ft.Text("", size=12, color=ft.Colors.GREY_400)
    pipeline_retrain_row = ft.Row(
        [pipeline_retrain_ring, pipeline_retrain_lbl],
        spacing=8,
        visible=False,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    pipeline_loop_dot = ft.Container(
        width=8,
        height=8,
        border_radius=8,
        bgcolor=ft.Colors.GREEN_400,
        animate_opacity=ft.Animation(900, ft.AnimationCurve.EASE_IN_OUT),
        opacity=1.0,
    )
    pipeline_loop_status = ft.Text("", size=11, color=ft.Colors.GREEN_400)
    pipeline_loop_row = ft.Row(
        [pipeline_loop_dot, pipeline_loop_status],
        spacing=8,
        visible=False,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )

    detail_intraday_loop_btn = ft.OutlinedButton(
        content=ft.Row([
            ft.Icon(ft.Icons.PLAY_ARROW, size=16),
            ft.Text("Start 5-min Loop", size=13)
        ], tight=True, spacing=6),
        disabled=_pipeline_dis,
        tooltip=_pipeline_tooltip,
    )
    # STEP 3: Nuclear fix - button factory function
    def _make_pipeline_run_btn(symbol: str) -> ft.ElevatedButton:
        def _on_run_pipeline_click(e, sym=symbol):
            _on_run_pipeline(e)
        
        return ft.ElevatedButton(
            content=ft.Row(
                controls=[
                    ft.Icon(
                        ft.Icons.PLAY_ARROW,
                        size=16
                    ),
                    ft.Text(
                        f"Run for {symbol}",
                        size=13
                    ),
                ],
                tight=True,
                spacing=6,
            ),
            disabled=_pipeline_dis,
            tooltip=_pipeline_tooltip,
            on_click=_on_run_pipeline_click,
        )
    
    detail_pipeline_run_btn = _make_pipeline_run_btn(config.PRIMARY_SYMBOL)
    detail_pipeline_run_btn_container = ft.Container(content=detail_pipeline_run_btn)
    pipeline_run_ring = ft.ProgressRing(width=14, height=14, visible=False)
    pipeline_status_txt = ft.Text("", size=12, color=ft.Colors.GREY_300)
    pipeline_step_lbl = ft.Text("", size=11, color=ft.Colors.GREY_500)
    pipeline_progress_bar = ft.ProgressBar(value=0, height=6, bgcolor=ft.Colors.GREY_800)
    pipeline_progress_panel = ft.Container(
        visible=False,
        content=ft.Column(
            [
                pipeline_status_txt,
                pipeline_progress_bar,
                pipeline_step_lbl,
            ],
            spacing=6,
        ),
        padding=ft.Padding(12, 8, 12, 8),
        border=ft.Border.all(1, ft.Colors.with_opacity(0.25, ft.Colors.GREY_600)),
        border_radius=8,
        bgcolor=ft.Colors.with_opacity(0.04, ft.Colors.WHITE),
    )
    detail_pipeline_refresh_btn = ft.OutlinedButton(
        content=ft.Row([
            ft.Icon(ft.Icons.REFRESH, size=16),
            ft.Text("Refresh Signal", size=13)
        ], tight=True, spacing=6),
        style=ft.ButtonStyle(padding=6),
    )
    detail_refresh_ring = ft.ProgressRing(width=14, height=14, visible=False)
    detail_pipeline_retrain_btn = ft.OutlinedButton(
        content=ft.Row([
            ft.Icon(ft.Icons.AUTORENEW, size=16),
            ft.Text("Retrain Models", size=13)
        ], tight=True, spacing=6),
        disabled=_pipeline_dis,
        tooltip=_pipeline_tooltip,
        style=ft.ButtonStyle(padding=6),
    )
    detail_index_signal_note = ft.Container(
        content=ft.Text(
            "Index — no ML prediction available",
            size=13,
            color=ft.Colors.GREY_500,
            text_align=ft.TextAlign.CENTER,
        ),
        padding=16,
        visible=False,
    )
    pipeline_signal_outer = ft.Container(
        content=pipeline_signal_body,
        border_radius=10,
        padding=10,
        border=ft.Border.all(1, ft.Colors.with_opacity(0.35, ft.Colors.GREY_600)),
        visible=True,
    )
    pipeline_quick_row = ft.Row(
        [
            ft.Row(
                [detail_pipeline_refresh_btn, detail_refresh_ring],
                spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Row(
                [detail_pipeline_retrain_btn, pipeline_retrain_ring],
                spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
        spacing=8,
        wrap=True,
    )

    def _detail_tf_intraday_selected() -> bool:
        return str(st.get("detail_tf") or "") in ("1min", "5min")

    def _detail_is_index() -> bool:
        return bool(st.get("detail_is_index")) or _is_index_symbol(
            str(st.get("detail_sym") or ""),
            str(st.get("detail_exch") or ""),
            st.get("detail_volume"),
        )

    def _last_prediction_for_detail(sym_u: str) -> dict | None:
        if not sym_u:
            return None
        paths: list[Path] = []
        if _detail_tf_intraday_selected():
            paths = [_PREDICTIONS_5MIN, _PREDICTIONS_DAILY]
        else:
            paths = [_PREDICTIONS_DAILY, _PREDICTIONS_5MIN]
        for path in paths:
            r = _read_last_jsonl_for_symbol(path, sym_u)
            if r is None:
                continue
            
            # Hard assertion: symbol must match exactly
            pred_symbol = str(r.get("symbol", "")).upper().strip()
            detail_symbol = str(sym_u).upper().strip()
            
            if pred_symbol != detail_symbol:
                logger.debug(
                    f"Signal symbol mismatch: "
                    f"pred={pred_symbol} "
                    f"detail={detail_symbol} → None"
                )
                continue
            
            return r
        return None

    def _format_signal_time(ts_raw: Any) -> str:
        if not ts_raw:
            return "—"
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            if dt.tzinfo:
                dt = dt.astimezone(IST)
            if dt.date() == datetime.now(IST).date():
                return dt.strftime("%I:%M %p") + " today"
            return dt.strftime("%d %b %Y, %I:%M %p")
        except Exception:
            return str(ts_raw)

    def _trunc_reason(text: str, max_len: int = 140) -> str:
        t = " ".join((text or "").split())
        if len(t) > max_len:
            return t[: max_len - 3] + "..."
        return t

    def _update_loop_status_bar() -> None:
        sym = str(st.get("detail_sym") or "").strip().upper()
        raw = _last_prediction_for_detail(sym)
        last_part = "—"
        if raw and raw.get("timestamp"):
            last_part = _format_signal_time(raw.get("timestamp"))
        sec = max(0, int(st.get("detail_next_candle_secs", 0)))
        mm, ss = sec // 60, sec % 60
        pipeline_loop_status.value = (
            f"5-min loop running · last signal {last_part} · next candle in {mm}m {ss:02d}s"
        )

    def _update_intraday_btn() -> None:
        alive = False
        try:
            alive = bool(run_daily.intraday_loop_is_running())
        except Exception:
            pass
        st["intraday_loop_running"] = alive
        if alive:
            detail_intraday_loop_btn.text = "Stop Loop"
            detail_intraday_loop_btn.icon = ft.Icons.STOP
        else:
            detail_intraday_loop_btn.text = "Start 5-min Loop"
            detail_intraday_loop_btn.icon = ft.Icons.PLAY_ARROW
        if alive and st.get("screener_mode") == "detail":
            pipeline_loop_row.visible = True
            _update_loop_status_bar()
        else:
            pipeline_loop_row.visible = False

    def _refresh_pipeline_panel(symbol: str) -> None:
        sym_u = (symbol or "").strip().upper()
        pipeline_signal_body.controls.clear()
        pipeline_empty_actions.controls.clear()

        if _detail_is_index():
            detail_index_signal_note.visible = True
            pipeline_signal_outer.visible = False
            pipeline_run_row.visible = False
            pipeline_progress_panel.visible = False
            pipeline_empty_actions.visible = False
            pipeline_quick_row.visible = False
            _update_intraday_btn()
            return

        pipeline_run_row.visible = True

        detail_index_signal_note.visible = False
        pipeline_signal_outer.visible = True
        pipeline_quick_row.visible = True

        # STEP 1: Debug - see what's in JSONL files
        _debug_signal_read(sym_u)

        raw = _last_prediction_for_detail(sym_u) if sym_u else None
        
        # STEP 2: NUCLEAR FIX - Hard guard to never show wrong symbol
        if raw is not None:
            _current = str(st.get("detail_sym", "")).upper().strip()
            _pred_sym = str(raw.get("symbol", "UNKNOWN")).upper().strip()
            
            # Also check common variations
            _match = (
                _pred_sym == _current or
                _pred_sym.replace(" ", "") == _current.replace(" ", "")
            )
            
            if not _match:
                print(f"HARD GUARD ACTIVATED: Blocking signal mismatch - "
                      f"pred_sym='{_pred_sym}' vs current='{_current}'")
                raw = None  # Force no-signal state
        
        if raw is not None:
            rs = str(raw.get("symbol", "")).strip().upper()
            if rs and rs != sym_u:
                raw = None

        if raw is None:
            pipeline_empty_actions.visible = True
            msg = f"No prediction for {sym_u}" if sym_u else "No prediction yet"
            pipeline_signal_body.controls.append(
                ft.Container(
                    content=ft.Text(
                        msg,
                        size=13,
                        color=ft.Colors.GREY_500,
                        text_align=ft.TextAlign.CENTER,
                    ),
                    alignment=ft.Alignment.CENTER,
                    padding=16,
                )
            )
            if sym_u and _symbol_has_trained_models(sym_u):
                detail_intraday_loop_btn.text = f"Start 5-min Loop for {sym_u}"
                pipeline_empty_actions.controls.append(detail_intraday_loop_btn)
            else:
                primary = str(getattr(config, "PRIMARY_SYMBOL", "AVALON"))
                pipeline_signal_body.controls.append(
                    ft.Text(
                        f"No trained models for {sym_u}. "
                        f"Click ▶ Run for {sym_u} to collect data and train, "
                        f"or use {primary} after running the full pipeline.",
                        size=11,
                        color=ft.Colors.GREY_600,
                        italic=True,
                    )
                )
        else:
            pipeline_empty_actions.visible = False
            norm = _normalize_prediction_row(
                raw,
                "intraday" if _detail_tf_intraday_selected() else "daily",
            )
            pred = str(norm.get("prediction") or "NO_TRADE").upper()
            if str(raw.get("signal") or "").upper() == "PAUSED":
                pred = "PAUSED"
            reason = str(
                raw.get("reason")
                or raw.get("openai_reasoning")
                or raw.get("reasoning")
                or norm.get("reasoning")
                or ""
            ).strip()
            if isinstance(raw.get("openai_synthesis"), dict):
                reason = reason or str((raw["openai_synthesis"] or {}).get("reasoning") or "").strip()
            if isinstance(raw.get("claude_synthesis"), dict):
                reason = reason or str((raw["claude_synthesis"] or {}).get("reasoning") or "").strip()
            reason = _trunc_reason(reason)

            if pred == "BULLISH":
                bg = ft.Colors.with_opacity(0.08, ft.Colors.GREEN_400)
                bd = ft.Colors.with_opacity(0.25, ft.Colors.GREEN_400)
                sig_col = ft.Colors.GREEN_400
                arr = "▲"
                bar_col = ft.Colors.GREEN_400
            elif pred == "BEARISH":
                bg = ft.Colors.with_opacity(0.08, ft.Colors.RED_400)
                bd = ft.Colors.with_opacity(0.25, ft.Colors.RED_400)
                sig_col = ft.Colors.RED_400
                arr = "▼"
                bar_col = ft.Colors.RED_400
            elif pred == "PAUSED":
                bg = ft.Colors.with_opacity(0.08, ft.Colors.AMBER_400)
                bd = ft.Colors.with_opacity(0.25, ft.Colors.AMBER_400)
                sig_col = ft.Colors.AMBER_400
                arr = "⏸"
                bar_col = ft.Colors.AMBER_400
            else:
                bg = ft.Colors.with_opacity(0.05, ft.Colors.GREY_500)
                bd = ft.Colors.with_opacity(0.15, ft.Colors.GREY_500)
                sig_col = ft.Colors.GREY_400
                arr = "◆"
                bar_col = ft.Colors.GREY_500

            conf = str(norm.get("confidence") or "—").upper()
            votes = int(norm.get("models_agreed", 0) or 0)
            prob_v = norm.get("avg_probability")
            try:
                prob_f = float(prob_v) if prob_v is not None else 0.5
            except (TypeError, ValueError):
                prob_f = 0.5
            prob_s = f"{prob_f:.2f}"

            conf_col = {
                "HIGH": ft.Colors.GREEN_400,
                "MEDIUM": ft.Colors.ORANGE_400,
                "LOW": ft.Colors.GREY_500,
            }.get(conf, ft.Colors.GREY_500)

            row1 = ft.Row(
                [
                    ft.Text(f"{arr} {pred}", size=22, weight=ft.FontWeight.W_700, color=sig_col),
                    ft.Container(
                        content=ft.Text(conf, size=10, weight=ft.FontWeight.W_600, color=conf_col),
                        padding=ft.Padding(8, 4, 8, 4),
                        bgcolor=ft.Colors.with_opacity(0.15, conf_col),
                        border_radius=12,
                    ),
                    ft.Text(f"{votes}/3 agree", size=14, color=ft.Colors.GREY_400),
                ],
                spacing=10,
                wrap=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

            row2 = ft.Row(
                [
                    ft.ProgressBar(
                        value=max(0.0, min(1.0, prob_f)),
                        color=bar_col,
                        bgcolor=ft.Colors.with_opacity(0.15, ft.Colors.GREY_700),
                        height=4,
                        expand=True,
                    ),
                    ft.Text(f"prob {prob_s}", size=12, color=ft.Colors.GREY_400),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

            risk = raw.get("risk") if isinstance(raw.get("risk"), dict) else {}
            r1_tgt = risk.get("target") or norm.get("r1")
            s1_stp = risk.get("stop") or norm.get("s1")
            try:
                rr_v = float(risk.get("risk_reward", 0) or 0)
            except (TypeError, ValueError):
                rr_v = 0.0
            if rr_v >= 2.0:
                rr_lbl, rr_col = "GOOD", ft.Colors.GREEN_400
            elif rr_v >= 1.0:
                rr_lbl, rr_col = "OK", ft.Colors.ORANGE_400
            else:
                rr_lbl, rr_col = "POOR", ft.Colors.RED_400

            row3 = ft.Row(
                [
                    ft.Column(
                        [
                            ft.Text("R1 target", size=10, color=ft.Colors.GREY_500),
                            ft.Text(_format_num(r1_tgt), size=13, weight=ft.FontWeight.W_600, color=ft.Colors.GREEN_400),
                        ],
                        spacing=2,
                        expand=True,
                    ),
                    ft.Column(
                        [
                            ft.Text(f"R:R {rr_v:.2f}", size=10, color=ft.Colors.GREY_500),
                            ft.Container(
                                content=ft.Text(rr_lbl, size=10, weight=ft.FontWeight.W_600, color=rr_col),
                                padding=ft.Padding(6, 2, 6, 2),
                                bgcolor=ft.Colors.with_opacity(0.15, rr_col),
                                border_radius=4,
                            ),
                        ],
                        spacing=2,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Column(
                        [
                            ft.Text("S1 stop", size=10, color=ft.Colors.GREY_500),
                            ft.Text(_format_num(s1_stp), size=13, weight=ft.FontWeight.W_600, color=ft.Colors.RED_400),
                        ],
                        spacing=2,
                        expand=True,
                        horizontal_alignment=ft.CrossAxisAlignment.END,
                    ),
                ],
                spacing=8,
            )

            row4 = (
                ft.Text(
                    reason,
                    size=12,
                    color=ft.Colors.GREY_500,
                    italic=True,
                    max_lines=2,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
                if reason
                else ft.Container(height=0)
            )
            ts_line = _format_signal_time(norm.get("timestamp"))
            row5 = ft.Row(
                [ft.Container(expand=True), ft.Text(ts_line, size=11, color=ft.Colors.GREY_600)],
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
            extra: list[ft.Control] = []
            if raw.get("risk_override"):
                extra.append(
                    ft.Text(
                        str(raw.get("risk_override_reason") or "Risk gate applied"),
                        size=11,
                        color=ft.Colors.AMBER_300,
                        italic=True,
                    )
                )
            card_col = ft.Column(
                [row1, row2, row3, row4, *extra, row5],
                spacing=8,
                tight=True,
            )
            pipeline_signal_body.controls.append(
                ft.Container(
                    content=card_col,
                    bgcolor=bg,
                    border=ft.Border.all(1, bd),
                    border_radius=10,
                    padding=ft.Padding(16, 12, 16, 12),
                )
            )
        _sync_pipeline_run_btn_label(sym_u)
        _update_intraday_btn()

    def _sync_pipeline_run_btn_label(sym_u: str = "") -> None:
        """STEP 3: Nuclear approach - completely replace button with new instance."""
        sym = (sym_u or str(st.get("detail_sym") or "")).strip().upper()
        
        if sym and not _detail_is_index():
            # Create brand new button with correct symbol
            new_btn = _make_pipeline_run_btn(sym)
            detail_pipeline_run_btn_container.content = new_btn
            detail_pipeline_run_btn_container.visible = True
            try:
                detail_pipeline_run_btn_container.update()
            except Exception:
                pass  # May not be attached to page yet
        else:
            detail_pipeline_run_btn_container.visible = not _detail_is_index()

    def _update_pipeline_status(
        msg: str, *, error: bool = False, done: bool = False
    ) -> None:
        pipeline_status_txt.value = msg
        pipeline_status_txt.color = (
            ft.Colors.RED_400 if error else ft.Colors.GREEN_400 if done else ft.Colors.GREY_300
        )
        step = int(st.get("pipeline_step") or 0)
        total = int(st.get("pipeline_total") or 5)
        pipeline_step_lbl.value = f"Step {step} of {total}" if step else ""
        pipeline_progress_bar.value = (step / total) if total else 0

        async def _ui() -> None:
            page.update()

        try:
            page.run_task(_ui)
        except RuntimeError:
            pass

    def _run_full_pipeline(symbol: str) -> None:
        sym = symbol.strip().upper()
        if not sym:
            return
        if any(
            m is None
            for m in [data_collector, feature_engineer, label_creator, model_trainer]
        ):
            _update_pipeline_status("Failed: pipeline modules not loaded", error=True)
            return

        overrides = _load_user_settings_raw()

        def _step(fn: Callable[[], Any]) -> Callable[[], None]:
            def _run() -> None:
                _apply_runtime_symbol_and_overrides(sym, overrides)
                fn()

            return _run

        steps: list[tuple[str, Callable[[], None]]] = [
            ("Collecting data...", _step(lambda: data_collector.collect_data(sym))),
            (
                "Building features...",
                _step(lambda: feature_engineer.engineer_features(symbol=sym)),
            ),
            (
                "Creating labels...",
                _step(lambda: label_creator.create_labels(symbol=sym)),
            ),
            (
                "Training models...",
                _step(lambda: model_trainer.train_all_models(symbol=sym)),
            ),
            (
                "Generating prediction...",
                _step(lambda: run_daily.run_prediction_pipeline()),
            ),
        ]

        st["pipeline_total"] = len(steps)
        for i, (step_name, step_fn) in enumerate(steps, start=1):
            st["pipeline_step"] = i
            _update_pipeline_status(f"⟳ {step_name}")
            try:
                step_fn()
            except Exception as ex:
                _update_pipeline_status(f"Failed: {ex}", error=True)

                async def _fail_ui() -> None:
                    detail_pipeline_run_btn.disabled = False
                    pipeline_run_ring.visible = False
                    st["pipeline_running"] = False
                    page.update()

                try:
                    page.run_task(_fail_ui)
                except RuntimeError:
                    pass
                return

        _update_pipeline_status("Done ✓", done=True)

        async def _done_ui() -> None:
            sym_now = str(st.get("detail_sym") or sym).strip().upper()
            _refresh_pipeline_panel(sym_now)
            hist = st.get("detail_last_hist") or []
            piv = st.get("detail_last_pivot") or {}
            rr = _last_prediction_for_detail(sym_now)
            sig: str | None = None
            if rr:
                ens = rr.get("ensemble") or {}
                p = str(
                    ens.get("signal") or rr.get("signal") or rr.get("prediction") or ""
                ).upper()
                if p in ("BULLISH", "BEARISH"):
                    sig = p
            if hist:
                _detail_update_lwc_chart(hist, piv, sig)
            detail_pipeline_run_btn.disabled = False
            pipeline_run_ring.visible = False
            st["pipeline_running"] = False
            page.update()
            await asyncio.sleep(5)
            pipeline_progress_panel.visible = False
            page.update()

        try:
            page.run_task(_done_ui)
        except RuntimeError:
            pass

    def _on_run_pipeline(_: ft.ControlEvent | None) -> None:
        if _pipeline_dis:
            post_snack("Pipeline modules not found", err=True)
            return
        if st.get("pipeline_running"):
            return
        sym = str(st.get("detail_sym") or "").strip().upper()
        if not sym:
            post_snack("No symbol selected", err=True)
            return
        if _detail_is_index():
            post_snack("Indices cannot run the ML pipeline", err=True)
            return

        st["pipeline_running"] = True
        st["pipeline_step"] = 0
        st["pipeline_total"] = 5
        detail_pipeline_run_btn.disabled = True
        pipeline_run_ring.visible = True
        pipeline_progress_panel.visible = True
        pipeline_progress_bar.value = 0
        page.update()

        def worker() -> None:
            _run_full_pipeline(sym)

        threading.Thread(target=worker, daemon=True).start()

    def _on_intraday_loop_click(_: ft.ControlEvent) -> None:
        if _pipeline_dis:
            post_snack("Pipeline modules not found", err=True)
            return
        if st.get("intraday_loop_running"):
            try:
                run_daily.request_intraday_loop_stop()
            except Exception as ex:
                post_snack(str(ex), err=True)
            st["intraday_loop_running"] = False
            pipeline_loop_row.visible = False
            _update_intraday_btn()
            page.update()
            return

        def worker() -> None:
            try:
                run_daily.clear_intraday_loop_stop()
                run_daily.run_intraday_loop()
            except Exception as ex:
                post_snack(str(ex), err=True)
            finally:
                async def _sync() -> None:
                    _update_intraday_btn()
                    page.update()

                try:
                    page.run_task(_sync)
                except RuntimeError:
                    pass

        threading.Thread(target=worker, daemon=True).start()
        st["intraday_loop_running"] = True
        st["detail_next_candle_secs"] = _seconds_until_next_5min_wall()
        _update_intraday_btn()
        page.update()

    def _detail_update_lwc_chart(
        hist: list[dict[str, Any]],
        pivot_levels: dict[str, Any] | None,
        signal: str | None,
    ) -> None:
        candles: list[dict[str, Any]] = []
        for row in hist:
            c = _hist_row_to_lwc_candle(row)
            if c:
                candles.append(c)
        if len(candles) < 1:
            detail_chart_msg.value = "Not enough intraday bars for chart."
            return
        pl = pivot_levels or {}
        r1 = float(pl.get("r1") or 0.0)
        piv = float(pl.get("pivot") or 0.0)
        s1v = float(pl.get("s1") or 0.0)
        try:
            new_src = _render_mpl_chart(
                candles=candles,
                r1=r1,
                pivot=piv,
                s1=s1v,
                signal=signal,
            )
            if new_src:
                detail_chart_img.src = new_src
                detail_chart_img.visible = True
                detail_chart_wrap.visible = True
                detail_chart_placeholder.visible = False
                detail_chart_msg.value = ""
            else:
                detail_chart_img.visible = False
                detail_chart_wrap.visible = False
                detail_chart_placeholder.visible = True
                detail_chart_msg.value = "No chart data available"
        except Exception as ex:
            detail_chart_msg.value = f"Chart error: {ex}"
            detail_chart_img.visible = False
            detail_chart_wrap.visible = False
            detail_chart_placeholder.visible = True
            post_snack(str(ex), err=True)

    def _on_refresh_signal(_: ft.ControlEvent) -> None:
        sym = str(st.get("detail_sym") or "").strip().upper()
        if not sym:
            return
        detail_pipeline_refresh_btn.disabled = True
        detail_pipeline_refresh_btn.text = "Refreshing..."
        detail_refresh_ring.visible = True
        page.update()
        try:
            _refresh_pipeline_panel(sym)
            hist = st.get("detail_last_hist") or []
            piv = st.get("detail_last_pivot") or {}
            sig: str | None = None
            rr = _last_prediction_for_detail(sym)
            if rr:
                ens = rr.get("ensemble") or {}
                p = str(
                    ens.get("signal") or rr.get("signal") or rr.get("prediction") or ""
                ).upper()
                if p in ("BULLISH", "BEARISH"):
                    sig = p
            if hist:
                _detail_update_lwc_chart(hist, piv, sig)
        finally:
            detail_pipeline_refresh_btn.disabled = False
            detail_pipeline_refresh_btn.text = "Refresh Signal"
            detail_refresh_ring.visible = False
            page.update()

    def _on_retrain_models(_: ft.ControlEvent) -> None:
        if _pipeline_dis:
            post_snack("Pipeline modules not found", err=True)
            return
        sym = str(st.get("detail_sym") or config.PRIMARY_SYMBOL).strip().upper()
        detail_pipeline_retrain_btn.disabled = True
        detail_pipeline_retrain_btn.text = "Retraining..."
        pipeline_retrain_ring.visible = True
        post_snack(f"Retraining models for {sym}... this takes 1-2 minutes.")
        page.update()

        def _retrain() -> None:
            try:
                if sym:
                    _apply_runtime_symbol_and_overrides(sym, _load_user_settings_raw())
                if any(
                    m is None
                    for m in [data_collector, feature_engineer, label_creator, model_trainer]
                ):
                    raise RuntimeError("Pipeline modules not loaded.")
                data_collector.collect_intraday_data()
                feature_engineer.engineer_intraday_features()
                label_creator.create_intraday_labels()
                model_trainer.train_intraday_models()

                async def _done() -> None:
                    detail_pipeline_retrain_btn.disabled = False
                    detail_pipeline_retrain_btn.text = "Retrain Models"
                    pipeline_retrain_ring.visible = False
                    post_snack("Retraining complete.")
                    page.update()

                try:
                    page.run_task(_done)
                except RuntimeError:
                    pass
            except Exception as ex:
                async def _err() -> None:
                    detail_pipeline_retrain_btn.disabled = False
                    detail_pipeline_retrain_btn.text = "Retrain Models"
                    pipeline_retrain_ring.visible = False
                    post_snack(f"Retrain failed: {ex}", err=True)
                    page.update()

                try:
                    page.run_task(_err)
                except RuntimeError:
                    pass

        threading.Thread(target=_retrain, daemon=True).start()

    detail_pipeline_run_btn.on_click = _on_run_pipeline
    detail_intraday_loop_btn.on_click = _on_intraday_loop_click
    detail_pipeline_refresh_btn.on_click = _on_refresh_signal
    detail_pipeline_retrain_btn.on_click = _on_retrain_models

    pipeline_run_row = ft.Row(
        [detail_pipeline_run_btn_container, pipeline_run_ring],
        spacing=8,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )

    detail_pipeline_column = ft.Column(
        [
            ft.Text("Signal & pipeline", size=13, weight=ft.FontWeight.W_600, color=ft.Colors.GREY_300),
            detail_index_signal_note,
            pipeline_signal_outer,
            pipeline_run_row,
            pipeline_progress_panel,
            pipeline_empty_actions,
            pipeline_quick_row,
            pipeline_retrain_row,
            pipeline_loop_row,
        ],
        spacing=8,
    )

    detail_pivot_zone_tag = ft.Container(
        content=ft.Text("", size=11, weight=ft.FontWeight.W_600),
        border_radius=4,
        padding=ft.Padding(8, 4, 8, 4),
        visible=False,
    )

    detail_pivot_block = ft.Column(
        [],
        spacing=6,
        visible=False,
    )

    detail_chart_ring = ft.ProgressRing(width=30, height=30, stroke_width=3, visible=False)
    detail_chart_msg = ft.Text("", size=12, color=ft.Colors.GREY_500)
    detail_chart_updated_txt = ft.Text("", size=10, color=ft.Colors.GREY_500)
    # Matplotlib-based chart using mplfinance
    detail_chart_img = ft.Image(
        src="",
        fit=ft.BoxFit.FILL,
        width=float("inf"),
        expand=True,
        visible=False,
    )
    detail_chart_wrap = ft.Container(
        content=detail_chart_img,
        expand=True,
        bgcolor="#0d1117",
        border_radius=8,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
        visible=False,
    )

    detail_chart_placeholder = ft.Container(
        visible=True,
        height=config.DETAIL_CHART_HEIGHT_PX,
        content=ft.Text(
            "Loading chart...",
            size=12,
            color=ft.Colors.GREY_600
        ),
        alignment=ft.Alignment.CENTER
    )
    
    detail_chart_stack = ft.Stack(
        [
            detail_chart_placeholder,
            detail_chart_wrap,
            ft.Container(content=detail_chart_ring, alignment=ft.Alignment(0, 0), expand=True),
        ],
        expand=True,
    )
    detail_chart_outer = ft.Container(
        height=config.DETAIL_CHART_HEIGHT_PX,
        border=ft.Border.all(1, ft.Colors.GREY_800),
        border_radius=8,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
        bgcolor=ft.Colors.BLACK,
        content=detail_chart_stack,
    )

    def _on_detail_chart_seg(e: ft.ControlEvent) -> None:
        st["detail_chart_auto"] = int(getattr(e.control, "selected_index", 0) or 0) == 0
        page.update()

    detail_chart_mode_seg = ft.CupertinoSlidingSegmentedButton(
        controls=[ft.Text("Auto"), ft.Text("Pause")],
        selected_index=0,
        visible=True,
        on_change=_on_detail_chart_seg,
    )

    detail_stats_grid = ft.Column([], spacing=8, visible=False)
    detail_stats_md = ft.Text("", size=13, selectable=True, color=ft.Colors.GREY_200, visible=False)
    detail_tf_btns: dict[str, ft.TextButton] = {}
    _DETAIL_TF_LABELS: dict[str, str] = {
        "1min": "1 min",
        "5min": "5 min",
        "H1M": "1 month",
        "H3M": "3 months",
        "H1Y": "1 year",
        "H5Y": "5 years",
    }
    detail_tf_section_lbl = ft.Text("", size=11, color=ft.Colors.GREY_500)
    detail_tf_row = ft.Row([], spacing=6, wrap=True, run_spacing=6)

    _detail_kite_lock = threading.Lock()
    _detail_chart_rev_lock = threading.Lock()
    _st_tick_lock = threading.Lock()
    _ltp_snapshot_lock = threading.Lock()

    def _build_pivot_block(pivot: float, r1: float, s1: float, current_price: float) -> None:
        """Visual price ladder between S1 and R1."""
        detail_pivot_block.controls.clear()
        span = max(float(r1) - float(s1), 0.01)
        cur = float(current_price) if current_price else pivot

        def _pct_dist(level: float) -> str:
            if cur <= 0:
                return "—"
            return f"{100.0 * (level - cur) / cur:+.1f}%"

        def _bar(level: float) -> float:
            return max(0.0, min(1.0, (level - s1) / span))

        def _level_row(name: str, price: float, color: ft.Colors, bar_color: ft.Colors) -> ft.Control:
            return ft.Row(
                [
                    ft.Text(name, size=11, weight=ft.FontWeight.W_600, color=color, width=28),
                    ft.Text(f"{price:,.2f}", size=12, weight=ft.FontWeight.W_600, color=color, width=88),
                    ft.ProgressBar(
                        value=_bar(price),
                        color=bar_color,
                        bgcolor=ft.Colors.with_opacity(0.12, ft.Colors.GREY_700),
                        height=6,
                        expand=True,
                    ),
                    ft.Text(_pct_dist(price), size=11, color=ft.Colors.GREY_500, width=52),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

        detail_pivot_block.controls.append(
            _level_row("R1", r1, ft.Colors.GREEN_400, ft.Colors.GREEN_400)
        )
        detail_pivot_block.controls.append(
            ft.Row(
                [
                    ft.Container(expand=True, height=1, bgcolor=ft.Colors.GREY_700),
                    ft.Text(
                        f"Current: {cur:,.2f}",
                        size=11,
                        color=ft.Colors.GREY_300,
                        weight=ft.FontWeight.W_600,
                    ),
                    ft.Container(expand=True, height=1, bgcolor=ft.Colors.GREY_700),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
        detail_pivot_block.controls.append(
            _level_row("P", pivot, ft.Colors.BLUE_300, ft.Colors.BLUE_300)
        )
        detail_pivot_block.controls.append(
            _level_row("S1", s1, ft.Colors.RED_400, ft.Colors.RED_400)
        )

        if cur > r1:
            zone_text, zone_color = "Price above R1 — extended", ft.Colors.GREEN_600
        elif cur >= pivot:
            zone_text, zone_color = "Bullish zone", ft.Colors.GREEN_400
        elif cur >= s1:
            zone_text, zone_color = "Bearish zone", ft.Colors.RED_400
        else:
            zone_text, zone_color = "Price below S1 — extended", ft.Colors.RED_600

        if detail_pivot_zone_tag.content is not None:
            detail_pivot_zone_tag.content.value = zone_text
            detail_pivot_zone_tag.content.color = ft.Colors.WHITE
        detail_pivot_zone_tag.bgcolor = zone_color
        detail_pivot_zone_tag.visible = True
        detail_pivot_block.controls.append(ft.Container(height=8))
        detail_pivot_block.controls.append(detail_pivot_zone_tag)
        detail_pivot_block.visible = True

    def _build_stats_grid(o: float, h: float, lo: float, prev: float, vol: str, avg: str) -> None:
        """Build 2x3 grid of key stats."""
        def stat_cell(label: str, value: str) -> ft.Container:
            return ft.Container(
                content=ft.Column(
                    [
                        ft.Text(label, size=11, color=ft.Colors.GREY_400),
                        ft.Text(value, size=14, weight=ft.FontWeight.W_600, color=ft.Colors.WHITE),
                    ],
                    spacing=4,
                ),
                bgcolor=ft.Colors.with_opacity(0.05, ft.Colors.WHITE),
                border_radius=6,
                padding=10,
                expand=True,
            )
        
        detail_stats_grid.controls = [
            ft.Row(
                [
                    stat_cell("Open", f"{o:,.2f}" if o else "—"),
                    stat_cell("Prev Close", f"{prev:,.2f}" if prev else "—"),
                ],
                spacing=8,
            ),
            ft.Row(
                [
                    stat_cell("High", f"{h:,.2f}" if h else "—"),
                    stat_cell("Volume", vol),
                ],
                spacing=8,
            ),
            ft.Row(
                [
                    stat_cell("Low", f"{lo:,.2f}" if lo else "—"),
                    stat_cell("Avg Price", avg),
                ],
                spacing=8,
            ),
        ]
        detail_stats_grid.visible = True

    def _detail_hist_series(k: Any, instrument_token: int, tf: str) -> list[dict[str, Any]]:
        now = datetime.now(IST)
        tok = int(instrument_token)
        try:
            if tf == "1min":
                frm = now - timedelta(days=2)
                return list(k.historical_data(tok, frm.replace(tzinfo=None), now.replace(tzinfo=None), config.KITE_INTERVAL_1MIN) or [])
            if tf == "5min":
                frm = now - timedelta(days=config.KITE_RECENT_DAYS_FETCH)
                return list(k.historical_data(tok, frm.replace(tzinfo=None), now.replace(tzinfo=None), config.KITE_INTERVAL_5MIN) or [])
            if tf == "H1M":
                fd = (now - timedelta(days=45)).date()
                return list(k.historical_data(tok, fd, now.date(), config.KITE_INTERVAL_DAILY) or [])
            if tf == "H3M":
                fd = (now - timedelta(days=100)).date()
                return list(k.historical_data(tok, fd, now.date(), config.KITE_INTERVAL_DAILY) or [])
            if tf == "H1Y":
                fd = (now - timedelta(days=380)).date()
                return list(k.historical_data(tok, fd, now.date(), config.KITE_INTERVAL_DAILY) or [])
            if tf == "H5Y":
                fd = (now - timedelta(days=365 * 6)).date()
                return list(k.historical_data(tok, fd, now.date(), config.KITE_INTERVAL_DAILY) or [])
        except Exception:
            return []
        return []

    def _style_detail_tf_bar() -> None:
        cur = str(st.get("detail_tf") or "")
        if cur not in detail_tf_btns and detail_tf_btns:
            cur = next(iter(detail_tf_btns))
            st["detail_tf"] = cur
        for kk, btn in detail_tf_btns.items():
            on = kk == cur
            btn.style = ft.ButtonStyle(
                color=ft.Colors.TEAL_50 if on else ft.Colors.GREY_400,
                bgcolor=ft.Colors.TEAL_900 if on else ft.Colors.with_opacity(0.5, ft.Colors.BLUE_GREY_900),
            )

    def _kick_screener_detail_load(*, silent: bool = False) -> None:
        lid = int(st.get("detail_load_id") or 0)
        tok = int(st.get("detail_token") or 0)
        if tok <= 0:
            return
        ex = str(st.get("detail_exch") or "NSE").upper()
        tr = str(st.get("detail_trading") or "").upper()
        # Always fetch 5-min data for sparkline
        tf = "5min"

        def worker() -> None:
            qblk: dict[str, Any] = {}
            hist: list[dict[str, Any]] = []
            pivot_levels: dict[str, Any] = {}
            err: str | None = None
            with _detail_kite_lock:
                try:
                    load_dotenv(_ENV_PATH, override=True)
                    from kiteconnect import KiteConnect

                    ak = os.getenv("KITE_API_KEY", "").strip()
                    kt = os.getenv("KITE_ACCESS_TOKEN", "").strip()
                    if not ak or not kt:
                        raise RuntimeError("Kite credentials missing")
                    k = KiteConnect(api_key=ak)
                    k.set_access_token(kt)
                    key = f"{ex}:{tr}"
                    raw = k.quote([key]) or {}
                    qblk = raw.get(key) if isinstance(raw, dict) else {}
                    if not isinstance(qblk, dict):
                        qblk = {}
                    if not qblk:
                        ltpd = k.ltp([key]) or {}
                        ent = ltpd.get(key) if isinstance(ltpd, dict) else None
                        lp = float((ent or {}).get("last_price") or 0.0) if isinstance(ent, dict) else 0.0
                        qblk = {"last_price": lp, "ohlc": {}, "volume": None}
                    hist = _detail_hist_series(k, tok, tf)
                    
                    # Calculate pivot levels from yesterday's daily candle for intraday
                    if tf in ("1min", "5min"):
                        try:
                            now_d = datetime.now(IST).date()
                            candidate = now_d - timedelta(days=1)
                            # walk back to last trading weekday
                            while candidate.weekday() >= 5:
                                candidate -= timedelta(days=1)
                            yesterday = candidate
                            # Fetch last 5 days to ensure we get yesterday
                            daily_bars = k.historical_data(tok, yesterday - timedelta(days=config.KITE_RECENT_DAYS_FETCH), now_d, config.KITE_INTERVAL_DAILY)
                            if daily_bars:
                                # Find yesterday's bar
                                yest_bar = None
                                for bar in reversed(daily_bars):
                                    bar_date = bar.get("date")
                                    if isinstance(bar_date, datetime):
                                        bar_d = bar_date.date()
                                    elif isinstance(bar_date, date):
                                        bar_d = bar_date
                                    else:
                                        continue
                                    if bar_d < now_d:
                                        yest_bar = bar
                                        break
                                
                                if yest_bar:
                                    yh = float(yest_bar.get("high") or 0.0)
                                    yl = float(yest_bar.get("low") or 0.0)
                                    yc = float(yest_bar.get("close") or 0.0)
                                    if yh > 0 and yl > 0 and yc > 0:
                                        pivot_levels = calculate_pivot_levels(yh, yl, yc)
                                else:
                                    # Fallback: use today's OHLC as proxy
                                    ohlc = qblk.get("ohlc") if isinstance(qblk.get("ohlc"), dict) else {}
                                    h = float(ohlc.get("high") or 0.0)
                                    l = float(ohlc.get("low") or 0.0)
                                    c = float(qblk.get("last_price") or 0.0)
                                    if h > 0 and l > 0 and c > 0:
                                        pivot_levels = calculate_pivot_levels(h, l, c)
                        except Exception:
                            pivot_levels = {}
                    
                except Exception as e:
                    err = str(e)

            async def apply() -> None:
                ts_ok = f"Last updated: {datetime.now(IST).strftime('%H:%M:%S')} IST"
                ts_fail = f"Last updated: {datetime.now(IST).strftime('%H:%M:%S')} IST (fetch failed)"
                if int(st.get("detail_load_id") or 0) != lid or st.get("screener_mode") != "detail":
                    detail_chart_ring.visible = False
                    st["detail_refresh_active"] = False
                    detail_refresh_dot.visible = False
                    page.update()
                    return
                detail_chart_ring.visible = False
                if err:
                    if silent:
                        detail_chart_updated_txt.value = ts_fail
                        st["detail_refresh_active"] = False
                        detail_refresh_dot.visible = False
                        page.update()
                        return
                    detail_chart_msg.value = f"Could not load: {err}"
                    detail_chart_img.visible = False
                    detail_chart_wrap.visible = False
                    detail_chart_placeholder.visible = True
                    detail_chart_updated_txt.value = ts_fail
                    st["detail_refresh_active"] = False
                    detail_refresh_dot.visible = False
                    page.update()
                    return
                
                # Show pulsing dot for active refresh
                st["detail_refresh_active"] = True
                detail_refresh_dot.visible = True
                _current_opacity = float(detail_refresh_dot.opacity or 1.0)
                detail_refresh_dot.opacity = 1.0 if _current_opacity < 0.5 else 0.3
                
                detail_chart_msg.value = ""
                lp = float(qblk.get("last_price") or 0.0)
                ohlc = qblk.get("ohlc") if isinstance(qblk.get("ohlc"), dict) else {}
                prev = float(ohlc.get("close") or 0.0)
                o_ = float(ohlc.get("open") or 0.0)
                hi = float(ohlc.get("high") or 0.0)
                lo = float(ohlc.get("low") or 0.0)
                vol = qblk.get("volume")
                st["detail_volume"] = vol
                sym_q = str(st.get("detail_sym") or "").upper()
                st["detail_is_index"] = _is_index_symbol(
                    sym_q, str(st.get("detail_exch") or ""), vol
                )
                vi = "—"
                try:
                    if vol is not None:
                        vi = f"{int(vol):,}"
                except (TypeError, ValueError):
                    pass
                avg = qblk.get("average_price")
                avs = "—"
                try:
                    if avg is not None and float(avg) > 0:
                        avs = f"{float(avg):.2f}"
                except (TypeError, ValueError):
                    pass
                detail_price_big.value = f"{lp:,.2f}" if lp else "—"
                chg = (lp - prev if (prev is not None and lp is not None and abs(prev) > 1e-9 and abs(lp) > 1e-9) else None)
                pct = (chg / prev * 100.0) if (chg is not None and prev) else None
                if chg is not None and pct is not None:
                    detail_chg.value = f"{chg:+,.2f}  ({pct:+.2f}%)"
                    detail_chg.color = (
                        ft.Colors.GREEN_400 if chg > 1e-9 else ft.Colors.RED_400 if chg < -1e-9 else ft.Colors.GREY_400
                    )
                else:
                    detail_chg.value = "—"
                    detail_chg.color = ft.Colors.GREY_400
                detail_asof.value = f"As of {datetime.now(IST).strftime('%d %b %Y, %H:%M IST')}"
                
                # Store pivot levels
                if pivot_levels:
                    st["detail_pivot_levels"] = pivot_levels
                else:
                    st["detail_pivot_levels"] = {}
                
                st["detail_last_hist"] = list(hist)
                st["detail_last_pivot"] = dict(pivot_levels or {})
                closes = [float(r.get("close") or 0.0) for r in hist if float(r.get("close") or 0.0) > 0]
                if len(closes) >= 2:
                    sig: str | None = None
                    rr = _last_prediction_for_detail(sym_q)
                    if rr:
                        ens = rr.get("ensemble") or {}
                        p = str(
                            ens.get("signal") or rr.get("signal") or rr.get("prediction") or ""
                        ).upper()
                        if p in ("BULLISH", "BEARISH"):
                            sig = p
                    _detail_update_lwc_chart(hist, st.get("detail_pivot_levels"), sig)
                    detail_chart_msg.value = ""
                else:
                    if not silent:
                        detail_chart_img.visible = False
                        detail_chart_wrap.visible = False
                        detail_chart_placeholder.visible = True
                        detail_chart_msg.value = "No chart points returned for this timeframe."
                detail_chart_updated_txt.value = ts_ok
                
                # Build stats grid (not markdown)
                _build_stats_grid(o_, hi, lo, prev, vi, avs)
                detail_stats_md.visible = False
                
                # Pipeline + signal panel
                sym = str(st.get("detail_sym", "")).upper()
                _refresh_pipeline_panel(sym)
                
                # Build pivot block with zone
                if pivot_levels:
                    _build_pivot_block(
                        pivot_levels.get("pivot", 0),
                        pivot_levels.get("r1", 0),
                        pivot_levels.get("s1", 0),
                        lp,
                    )
                else:
                    detail_pivot_block.visible = False
                
                page.update()

            try:
                page.run_task(apply)
            except RuntimeError:
                pass

        if not silent:
            detail_chart_ring.visible = True
            page.update()
        threading.Thread(target=worker, daemon=True).start()

    def _detail_chart_live_loop() -> None:
        import time as _time

        while st.get("logged_in"):
            if st.get("screener_mode") != "detail" or int(st.get("rail_index", 0)) != 0:
                _time.sleep(0.25)
                continue
            if not st.get("detail_chart_auto", True):
                _time.sleep(0.4)
                continue
            _tf = st.get("detail_tf", "5min")
            if _tf == "1min":
                iv = 60
            elif _tf == "5min":
                iv = 300
            else:
                iv = 86400
            gen = int(st.get("detail_chart_live_gen", 0))
            ticks = max(1, iv * 4)
            for _ in range(ticks):
                _time.sleep(0.25)
                if int(st.get("detail_chart_live_gen", 0)) != gen or st.get("screener_mode") != "detail":
                    break
                if not st.get("detail_chart_auto", True):
                    break
            else:
                if (
                    st.get("screener_mode") == "detail"
                    and int(st.get("detail_chart_live_gen", 0)) == gen
                    and st.get("detail_chart_auto", True)
                ):
                    _kick_screener_detail_load(silent=True)

    def _on_detail_tf(_: ft.ControlEvent, kk: str) -> None:
        st["detail_tf"] = kk
        st["detail_load_id"] = int(st.get("detail_load_id", 0)) + 1
        _style_detail_tf_bar()
        _refresh_pipeline_panel(str(st.get("detail_sym") or ""))
        _kick_screener_detail_load()
        page.update()

    def _rebuild_detail_timeframe_row() -> None:
        detail_tf_btns.clear()
        detail_tf_row.controls.clear()
        live = _ist_regular_session_open()
        if live:
            detail_tf_section_lbl.value = "Intraday — 1 min & 5 min candles (live session)"
            opts = [("1min", "1 min"), ("5min", "5 min")]
            default_tf = "1min"
        else:
            detail_tf_section_lbl.value = "History — daily candles (market closed)"
            opts = [("H1M", "1 month"), ("H3M", "3 months"), ("H1Y", "1 year"), ("H5Y", "5 years")]
            default_tf = "H1M"
        keys = [o[0] for o in opts]
        cur = str(st.get("detail_tf") or "")
        if cur not in keys:
            st["detail_tf"] = default_tf
            cur = default_tf
        for kk, lab in opts:
            b = ft.TextButton(lab, on_click=lambda e, k=kk: _on_detail_tf(e, k))
            detail_tf_btns[kk] = b
            detail_tf_row.controls.append(b)
        _style_detail_tf_bar()

    def _sync_screener_mode_visibility() -> None:
        m = st.get("screener_mode") == "detail"
        screener_hdr_list.visible = not m
        screener_body_list.visible = not m
        screener_hdr_detail.visible = m
        screener_body_detail.visible = m

    def on_detail_back(_: ft.ControlEvent) -> None:
        st["screener_mode"] = "list"
        st["detail_chart_live_gen"] = int(st.get("detail_chart_live_gen", 0)) + 1
        page.title = _rail_page_title(0)
        _sync_screener_mode_visibility()
        rebuild_watchlist_ui(kick_quotes=True)

    def open_screener_detail(w: dict[str, Any]) -> None:
        sym = str(w.get("symbol", "")).strip().upper()
        if not sym:
            return
        ex = str(w.get("exchange", "NSE")).strip().upper()
        tok = int(w.get("instrument_token", 0))
        tr = str(w.get("tradingsymbol") or sym).strip().upper()
        st["selected_symbol"] = sym
        st["screener_mode"] = "detail"
        st["detail_token"] = tok
        st["detail_sym"] = sym
        st["detail_exch"] = ex
        st["detail_trading"] = tr
        st["detail_volume"] = w.get("volume")
        st["detail_is_index"] = _is_index_symbol(sym, ex, w.get("volume"))
        st["detail_load_id"] = int(st.get("detail_load_id", 0)) + 1
        detail_sym_title.value = sym
        detail_bc.value = f"Markets / India / Stocks / {sym}"
        detail_exch_txt.value = ex
        detail_sess_lbl.value = "Market open — session" if _ist_regular_session_open() else "Outside regular session"
        detail_sess_lbl.color = ft.Colors.GREEN_400 if _ist_regular_session_open() else ft.Colors.GREY_500
        _sync_screener_mode_visibility()
        _sync_pipeline_run_btn_label(sym)
        detail_chart_msg.value = ""
        detail_chart_img.visible = False
        detail_chart_wrap.visible = False
        detail_chart_placeholder.visible = True
        st["detail_last_hist"] = []
        st["detail_last_pivot"] = {}
        detail_chart_updated_txt.value = ""
        detail_stats_grid.visible = False
        detail_stats_md.visible = False
        detail_pivot_block.visible = False
        detail_refresh_dot.visible = False
        _refresh_pipeline_panel(sym)
        _sync_pipeline_run_btn_label(sym)
        st["detail_chart_live_gen"] = int(st.get("detail_chart_live_gen", 0)) + 1
        page.title = f"TradePre - {sym}"
        page.update()
        _kick_screener_detail_load()

    detail_back_btn = ft.IconButton(
        icon=ft.Icons.ARROW_BACK,
        tooltip="Back to watchlist",
        style=ft.ButtonStyle(padding=8),
        on_click=on_detail_back,
    )
    screener_hdr_detail = ft.Column(
        [
            ft.Row(
                [detail_back_btn, ft.Container(expand=True)],
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            detail_bc,
            detail_sym_title,
            ft.Row(
                [detail_exch_chip, ft.Container(width=10), detail_sess_lbl],
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Row(
                [detail_price_big, detail_inr_txt],
                spacing=4,
                vertical_alignment=ft.CrossAxisAlignment.END,
            ),
            detail_chg,
            detail_asof_row,
        ],
        spacing=6,
        visible=False,
    )
    screener_body_detail = ft.Column(
        [
            detail_pipeline_column,
            ft.Container(height=8),
            ft.Text("Pivot Levels", size=14, weight=ft.FontWeight.W_600),
            detail_pivot_block,
            ft.Container(height=16),
            ft.Text("Today's Price Action", size=14, weight=ft.FontWeight.W_600),
            ft.Row([detail_chart_mode_seg]),
            detail_chart_outer,
            ft.Container(height=8),
            detail_chart_updated_txt,
            detail_chart_msg,
            ft.Container(height=16),
            ft.Text("Key Stats", size=14, weight=ft.FontWeight.W_600),
            detail_stats_grid,
            detail_stats_md,
        ],
        spacing=8,
        expand=True,
        visible=False,
        scroll=ft.ScrollMode.AUTO,
    )
    _detail_open_ref["fn"] = open_screener_detail
    if not st.get("detail_live_started"):
        st["detail_live_started"] = True
        threading.Thread(target=_detail_chart_live_loop, daemon=True).start()

    # -------------------------------------------------------------------------
    # --- Prediction history (rail index 1) -----------------------------------
    # -------------------------------------------------------------------------
    hist_summary_bar = ft.Text("", size=12, color=ft.Colors.GREY_400)
    hist_empty_label = ft.Text(
        "No predictions yet. Click Run for [Symbol] in the screener detail view to start.",
        size=13,
        color=ft.Colors.GREY_500,
        visible=False,
    )
    hist_filter_row = ft.Row([], spacing=8, wrap=True)
    hist_detail_panel = ft.Container(visible=False, padding=ft.Padding(0, 8, 0, 0))
    hist_table = ft.DataTable(
        columns=[
            ft.DataColumn(ft.Text("Time", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("Symbol", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("Signal", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("Prob", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("R1", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("S1", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("AI", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("Outcome", size=12, weight=ft.FontWeight.W_600)),
            ft.DataColumn(ft.Text("", width=8)),
        ],
        rows=[],
        border=ft.Border.all(width=1, color=ft.Colors.GREY_800),
        vertical_lines=ft.BorderSide(1, ft.Colors.GREY_800),
        horizontal_lines=ft.BorderSide(1, ft.Colors.GREY_800),
    )

    def _load_prediction_history_rows() -> list[dict[str, str]]:
        if not _PREDICTION_HISTORY_CSV.is_file():
            return []
        try:
            with open(_PREDICTION_HISTORY_CSV, encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        except OSError:
            return []

    def _save_prediction_history_rows(rows: list[dict[str, str]]) -> None:
        _PREDICTION_HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
        from utils import HISTORY_CSV_FIELDS

        with open(_PREDICTION_HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def _hist_format_time(ts_raw: str) -> str:
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            return dt.strftime("%H:%M %d/%m")
        except Exception:
            s = str(ts_raw)[:16]
            return s

    def _hist_signal_badge(sig: str) -> ft.Control:
        su = str(sig or "").upper()
        if su == "BULLISH":
            return ft.Container(
                content=ft.Text("BUL", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.GREEN_300),
                bgcolor=ft.Colors.with_opacity(0.15, ft.Colors.GREEN_400),
                border=ft.Border.all(0.5, ft.Colors.with_opacity(0.4, ft.Colors.GREEN_400)),
                border_radius=4,
                padding=ft.Padding(6, 2, 6, 2),
            )
        if su == "BEARISH":
            return ft.Container(
                content=ft.Text("BEA", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.RED_300),
                bgcolor=ft.Colors.with_opacity(0.15, ft.Colors.RED_400),
                border=ft.Border.all(0.5, ft.Colors.with_opacity(0.4, ft.Colors.RED_400)),
                border_radius=4,
                padding=ft.Padding(6, 2, 6, 2),
            )
        if su in ("NO_TRADE", "PAUSED"):
            return ft.Container(
                content=ft.Text("NO", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.GREY_400),
                bgcolor=ft.Colors.with_opacity(0.1, ft.Colors.GREY_500),
                border_radius=4,
                padding=ft.Padding(6, 2, 6, 2),
            )
        return ft.Text("—", size=11, color=ft.Colors.GREY_500)

    def _hist_outcome_badge(row: dict[str, str]) -> ft.Control:
        outcome = str(row.get("outcome") or "").strip()
        correct = str(row.get("correct") or "").strip()
        if not outcome:
            return ft.Text("—", size=11, color=ft.Colors.GREY_500)
        if correct == "1":
            return ft.Text("✓ CORRECT", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.GREEN_400)
        if correct == "0":
            return ft.Text("✗ WRONG", size=10, weight=ft.FontWeight.W_600, color=ft.Colors.RED_400)
        return ft.Text(outcome, size=10, color=ft.Colors.GREY_400)

    def _hist_show_detail(row: dict[str, str]) -> None:
        st["hist_selected_id"] = row.get("id")
        st["hist_scoring_id"] = None
        prob_s = "—"
        try:
            prob_s = f"{float(row.get('avg_prob') or 0) * 100:.0f}%"
        except (TypeError, ValueError):
            pass
        hist_detail_panel.content = ft.Container(
            padding=12,
            border_radius=8,
            bgcolor=ft.Colors.with_opacity(0.05, ft.Colors.WHITE),
            border=ft.Border.all(1, ft.Colors.GREY_800),
            content=ft.Column(
                [
                    ft.Text(str(row.get("timestamp") or ""), size=12, weight=ft.FontWeight.W_600),
                    ft.Text(
                        f"Models: XGB {row.get('model_xgb','—')} · "
                        f"RF {row.get('model_rf','—')} · "
                        f"LR {row.get('model_lr','—')}",
                        size=11,
                        color=ft.Colors.GREY_400,
                    ),
                    ft.Text(
                        f"OpenAI: {row.get('openai_signal','—')} — "
                        f"{row.get('openai_reason','')}",
                        size=11,
                        color=ft.Colors.GREY_500,
                        italic=True,
                    ),
                    ft.Text(
                        f"R1 {_format_num(row.get('r1'))} · "
                        f"S1 {_format_num(row.get('s1'))} · "
                        f"Pivot {_format_num(row.get('pivot'))} · "
                        f"Price {_format_num(row.get('price_at_signal'))} · "
                        f"Prob {prob_s}",
                        size=11,
                        color=ft.Colors.GREY_400,
                    ),
                    ft.Text(
                        f"Outcome: {row.get('outcome') or '—'} "
                        f"(scored {row.get('scored_at') or '—'})",
                        size=11,
                        color=ft.Colors.GREY_500,
                    ),
                ],
                spacing=6,
                tight=True,
            ),
        )
        hist_detail_panel.visible = True

    def _hist_score_row(row_id: str, outcome: str, correct: str) -> None:
        rows = _load_prediction_history_rows()
        updated = False
        for r in rows:
            if str(r.get("id")) == row_id:
                r["outcome"] = outcome
                r["correct"] = correct
                r["scored_at"] = datetime.now().isoformat()
                updated = True
                break
        if not updated:
            post_snack("Row not found in history", err=True)
            return
        _save_prediction_history_rows(rows)
        st["hist_scoring_id"] = None
        rebuild_history_table()
        post_snack("Scored ✓")
        page.update()

    def _hist_build_score_panel(row_id: str) -> ft.Control:
        def _pick(outcome: str, correct: str) -> Callable[[ft.ControlEvent], None]:
            def _h(_: ft.ControlEvent) -> None:
                _hist_score_row(row_id, outcome, correct)

            return _h

        return ft.Container(
            padding=8,
            bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.BLUE_GREY_900),
            border_radius=6,
            content=ft.Column(
                [
                    ft.Text("Did R1 get hit before S1?", size=11, color=ft.Colors.GREY_400),
                    ft.Row(
                        [
                            ft.TextButton("✓ R1 Hit — Correct", on_click=_pick("R1_FIRST", "1")),
                            ft.TextButton("✗ S1 Hit — Wrong", on_click=_pick("S1_FIRST", "0")),
                            ft.TextButton("— Neither Hit", on_click=_pick("NEITHER", "")),
                        ],
                        spacing=8,
                        wrap=True,
                    ),
                ],
                spacing=6,
            ),
        )

    def _hist_set_filter(label: str) -> None:
        st["hist_filter"] = label
        rebuild_history_table()
        page.update()

    def _rebuild_hist_filter_buttons(symbols: list[str]) -> None:
        labels = ["All", *symbols, "Unscored"]
        hist_filter_row.controls.clear()
        active = str(st.get("hist_filter") or "All")
        for lbl in labels:
            on = lbl == active

            def _mk(l: str) -> Callable[[ft.ControlEvent], None]:
                return lambda _: _hist_set_filter(l)

            hist_filter_row.controls.append(
                ft.TextButton(
                    lbl,
                    on_click=_mk(lbl),
                    style=ft.ButtonStyle(
                        bgcolor=ft.Colors.TEAL_900 if on else None,
                        color=ft.Colors.TEAL_50 if on else ft.Colors.GREY_400,
                    ),
                )
            )

    def rebuild_history_table() -> None:
        rows = _load_prediction_history_rows()
        rows.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)

        if not rows:
            hist_empty_label.visible = True
            hist_empty_label.value = (
                "No predictions yet. Click Run for [Symbol] in the screener detail view to start."
            )
            hist_summary_bar.value = ""
            hist_table.rows = []
            hist_detail_panel.visible = False
            _rebuild_hist_filter_buttons([])
            return

        hist_empty_label.visible = False
        all_rows = list(rows)
        symbols = sorted({str(r.get("symbol") or "").upper() for r in all_rows if r.get("symbol")})
        _rebuild_hist_filter_buttons(symbols)

        total_all = len(all_rows)
        correct_all = sum(1 for r in all_rows if str(r.get("correct")) == "1")
        pending_all = sum(1 for r in all_rows if not str(r.get("outcome") or "").strip())
        pct = f"{100.0 * correct_all / total_all:.0f}%" if total_all else "—"
        sym_counts = " · ".join(
            f"{s}: {sum(1 for r in all_rows if str(r.get('symbol','')).upper() == s)}"
            for s in symbols[:6]
        )

        filt = str(st.get("hist_filter") or "All")
        if filt == "Unscored":
            rows = [r for r in all_rows if not str(r.get("outcome") or "").strip()]
        elif filt != "All":
            rows = [r for r in all_rows if str(r.get("symbol") or "").upper() == filt]
        else:
            rows = all_rows
        hist_summary_bar.value = (
            f"Total: {total_all}  |  Correct: {correct_all} ({pct})  |  "
            f"Pending: {pending_all}  |  {sym_counts}"
        )

        hist_table.rows = []
        sel_id = st.get("hist_selected_id")
        score_id = st.get("hist_scoring_id")

        for row in rows:
            rid = str(row.get("id") or "")
            prob_s = "—"
            try:
                prob_s = f"{float(row.get('avg_prob') or 0) * 100:.0f}%"
            except (TypeError, ValueError):
                pass

            score_btn: ft.Control = ft.Container(width=1, height=1)
            if not str(row.get("outcome") or "").strip():

                def _score_click(_: ft.ControlEvent, i=rid) -> None:
                    st["hist_scoring_id"] = i
                    st["hist_selected_id"] = i
                    rebuild_history_table()
                    page.update()

                score_btn = ft.TextButton("Score", on_click=_score_click)

            def _row_tap(_: ft.ControlEvent, r=dict(row)) -> None:
                _hist_show_detail(r)

            hist_table.rows.append(
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(_hist_format_time(row.get("timestamp", "")), size=11)),
                        ft.DataCell(
                            ft.GestureDetector(
                                on_tap=_row_tap,
                                content=ft.Text(str(row.get("symbol") or ""), size=11, weight=ft.FontWeight.W_600),
                            )
                        ),
                        ft.DataCell(_hist_signal_badge(str(row.get("signal") or ""))),
                        ft.DataCell(ft.Text(prob_s, size=11)),
                        ft.DataCell(ft.Text(_format_num(row.get("r1")), size=11)),
                        ft.DataCell(ft.Text(_format_num(row.get("s1")), size=11)),
                        ft.DataCell(_hist_signal_badge(str(row.get("openai_signal") or "NO"))),
                        ft.DataCell(_hist_outcome_badge(row)),
                        ft.DataCell(score_btn),
                    ],
                    selected=rid == sel_id,
                )
            )

        if score_id:
            hist_detail_panel.content = _hist_build_score_panel(str(score_id))
            hist_detail_panel.visible = True
        elif sel_id:
            match = next((r for r in rows if str(r.get("id")) == sel_id), None)
            if match:
                _hist_show_detail(match)
            else:
                hist_detail_panel.visible = False
        else:
            hist_detail_panel.visible = False

    # -------------------------------------------------------------------------
    # --- Backtest results page -----------------------------------------------
    # -------------------------------------------------------------------------
    backtest_summary_col = ft.Column(spacing=4)
    backtest_folds_col = ft.Column(spacing=2)
    backtest_feat_col = ft.Column(spacing=2, scroll=ft.ScrollMode.AUTO)
    backtest_prog = ft.ProgressRing(visible=False, width=26, height=26)
    backtest_btn = ft.FilledButton(
        content=ft.Row([
            ft.Icon(ft.Icons.INSERT_CHART_OUTLINED, size=16),
            ft.Text("Run Backtest", size=13)
        ], tight=True, spacing=6)
    )

    def rebuild_backtest_view() -> None:
        backtest_summary_col.controls.clear()
        jd = _read_json(_BACKTEST_DAILY)
        ji = _read_json(_BACKTEST_5MIN)
        if jd:
            backtest_summary_col.controls.append(
                ft.Text(
                    f"Daily OOS accuracy: {float(jd.get('accuracy', 0))*100:.1f}% "
                    f"(precision {float(jd.get('precision', 0))*100:.1f}%, "
                    f"recall {float(jd.get('recall', 0))*100:.1f}%)",
                    size=14,
                    weight=ft.FontWeight.W_600,
                )
            )
        else:
            backtest_summary_col.controls.append(
                ft.Text("Daily backtest summary missing — run backtester.", color=ft.Colors.AMBER_200)
            )
        if ji:
            backtest_summary_col.controls.append(
                ft.Text(
                    f"Intraday (5m) accuracy: {float(ji.get('accuracy', 0))*100:.1f}% "
                    f"(precision {float(ji.get('precision', 0))*100:.1f}%, "
                    f"recall {float(ji.get('recall', 0))*100:.1f}%)",
                    size=14,
                )
            )
        else:
            backtest_summary_col.controls.append(
                ft.Text("Intraday summary missing (optional).", color=ft.Colors.GREY_500, size=13)
            )

        backtest_folds_col.controls.clear()
        backtest_folds_col.controls.append(
            ft.Text(
                "Walk-forward fold accuracy (summary folds if present, else validation JSON)",
                weight=ft.FontWeight.W_600,
            )
        )
        if isinstance(jd, dict) and isinstance(jd.get("folds"), list) and jd["folds"]:
            for i, fv in enumerate(jd["folds"], start=1):
                if not isinstance(fv, dict):
                    continue
                raw_a = float(fv.get("accuracy", 0) or 0)
                acc = raw_a * 100.0 if raw_a <= 1.0 else min(100.0, raw_a)
                w = max(6.0, acc * 2.2)
                backtest_folds_col.controls.append(
                    ft.Row(
                        [
                            ft.Text(f"Fold {i}", width=48, size=12),
                            ft.Container(width=w, height=14, bgcolor=ft.Colors.INDIGO_700, border_radius=4),
                            ft.Text(f"{acc:.1f}%", size=12),
                        ],
                        spacing=8,
                    )
                )
        else:
            backtest_folds_col.controls.extend(_fold_accuracy_bars(_read_json(_VALIDATION_DAILY)))

        backtest_feat_col.controls.clear()
        backtest_feat_col.controls = [ft.Text("Top 10 feature importance (daily)", weight=ft.FontWeight.W_600)]
        for name, val in _top_feature_importance(_FEATURE_IMPORTANCE_DAILY, 10):
            backtest_feat_col.controls.append(ft.Text(f"  {name}: {val:.4f}", size=12))

    async def on_run_backtest(_: ft.ControlEvent) -> None:
        backtest_btn.disabled = True
        backtest_prog.visible = True
        page.update()
        err: BaseException | None = None
        try:

            def _job():
                sym = _current_symbol()
                _apply_runtime_symbol_and_overrides(sym, _load_user_settings_raw())
                try:
                    td = int(round(float(get_effective_param("TEST_SPLIT_DAYS"))))
                except (TypeError, ValueError):
                    td = int(getattr(config, "TEST_SPLIT_DAYS", 60))
                backtester.run_backtest(test_days=td)

            await asyncio.to_thread(_job)
        except BaseException as e:
            err = e
            if _is_auth_failure(e):
                on_token_expired()
            else:
                await snack_async(f"Backtest failed: {e}", err=True)
        finally:
            backtest_btn.disabled = False
            backtest_prog.visible = False
            rebuild_backtest_view()
            page.update()
        if err is None:
            await snack_async("Backtest run finished.", err=False)

    backtest_btn.on_click = on_run_backtest

    # -------------------------------------------------------------------------
    # --- Debug / diagnostics page -------------------------------------------
    # -------------------------------------------------------------------------
    debug_diag = ft.Text("", size=11, selectable=True, color=ft.Colors.GREY_400)
    debug_checks_col = ft.Column(spacing=8, scroll=ft.ScrollMode.AUTO)
    debug_rerun = ft.OutlinedButton(
        content=ft.Row([
            ft.Icon(ft.Icons.REFRESH, size=16),
            ft.Text("Re-run diagnostics", size=13)
        ], tight=True, spacing=6),
        on_click=lambda e: page.run_task(run_diagnostics_async, e),
    )

    def _check_meta(n: int) -> tuple[str, str, Callable[[], str]]:
        meta = {
            1: ("API keys (Kite/OpenAI connectivity)", debug_tool.check_1_env),
            2: ("Data files (row counts, dates)", debug_tool.check_2_data),
            3: ("Model files on disk", debug_tool.check_3_models),
            4: ("Feature integrity", debug_tool.check_4_features),
            5: ("Pipeline dry run", debug_tool.check_5_pipeline),
            6: ("OpenAI test call", debug_tool.check_6_openai),
            7: ("Intraday leakage scan", debug_tool.check_7_intraday_leakage),
        }
        title, fn = meta[n]
        return title, f"check_{n}", fn

    def _icon_for_status(tok: str) -> ft.Icon:
        if tok == "PASS":
            return ft.Icon(ft.Icons.CHECK_CIRCLE, color=ft.Colors.GREEN)
        if tok == "SKIP":
            return ft.Icon(ft.Icons.REMOVE_CIRCLE, color=ft.Colors.AMBER_400)
        if tok == "WARN":
            return ft.Icon(ft.Icons.WARNING_AMBER, color=ft.Colors.AMBER_200)
        return ft.Icon(ft.Icons.ERROR, color=ft.Colors.RED_400)

    async def run_diagnostics_async(_: ft.ControlEvent | None = None) -> None:
        try:
            sym_dbg = _current_symbol()
            _apply_runtime_symbol_and_overrides(sym_dbg, _load_user_settings_raw())
        except BaseException:
            traceback.print_exc()
        try:
            debug_checks_col.controls.clear()
            page.update()
            lines: list[str] = []
            check_rows: list[tuple[int, str, str, str, str]] = []

            for n in range(1, 8):
                title, _key, fn = _check_meta(n)

                async def _call(f=fn):
                    return await asyncio.to_thread(_run_debug_check, f)

                tok, summary, captured = await _call(fn)
                lines.append(f"CHECK {n}: {tok} — {summary}")
                check_rows.append((n, title, tok, summary, captured))

            quick = ft.Column(spacing=4)
            quick.controls.append(ft.Text("Check summaries", weight=ft.FontWeight.W_600, size=13))
            for n, title, tok, summary, captured in check_rows:
                short = (summary or "").replace("\n", " ")[:120]
                quick.controls.append(ft.Text(f"Check {n} ({title}): {tok} — {short}", size=11, selectable=True))
            debug_checks_col.controls.append(ft.Container(padding=(0, 0, 8, 0), content=quick))

            for n, title, tok, summary, captured in check_rows:
                exp = ft.ExpansionTile(
                    title=ft.Text(f"Check {n}: {title}", size=13),
                    leading=_icon_for_status(tok),
                    subtitle=ft.Text(f"{tok} — {summary[:100]}", size=11, color=ft.Colors.GREY_400),
                    controls=[
                        ft.Container(
                            padding=8,
                            content=ft.Text(captured or "(no stdout)", font_family="Consolas", size=10, selectable=True),
                        )
                    ],
                    expanded=False,
                )
                debug_checks_col.controls.append(exp)

            debug_diag.value = "\n".join(lines)
            page.update()
        except BaseException as e:
            traceback.print_exc()
            await snack_async(f"Diagnostics failed: {e}", err=True)
            page.update()

    content_host = ft.Container(expand=True, padding=16)

    def set_rail_content(idx: int) -> None:
        st["rail_index"] = idx
        page.title = _rail_page_title(idx)
        if idx == 0:
            content_host.content = _build_screener_view(
                page,
                st,
                screener_hdr_list,
                screener_hdr_detail,
                screener_body_list,
                screener_body_detail,
                rebuild_watchlist_ui,
                _sync_screener_mode_visibility,
                refresh_market_lines,
            )
        elif idx == 1:
            content_host.content = _build_history_view(
                page,
                st,
                hist_summary_bar,
                hist_filter_row,
                hist_table,
                hist_detail_panel,
                hist_empty_label,
                rebuild_history_table,
                refresh_market_lines,
            )
        elif idx == 2:
            content_host.content = _build_backtest_view(
                page,
                st,
                backtest_btn,
                backtest_prog,
                backtest_summary_col,
                backtest_folds_col,
                backtest_feat_col,
                rebuild_backtest_view,
                refresh_market_lines,
            )
        elif idx == 3:
            content_host.content = _build_debug_view(
                page,
                st,
                debug_rerun,
                debug_checks_col,
                debug_diag,
                run_diagnostics_async,
            )
        elif idx == 4:
            content_host.content = _build_settings_view(
                page,
                st,
                rail_k,
                rail_s,
                rail_o,
                rail_param_flds,
                _refresh_settings_inputs,
                _save_settings_bundle,
                snack,
            )

    def on_rail_change(e: ft.ControlEvent) -> None:
        rail: ft.NavigationRail = e.control
        set_rail_content(int(rail.selected_index or 0))
        if hasattr(screener_dt, "columns") and screener_dt.columns:
            _guard_screener_table()
        _page_update()

    rail_toggle_btn = ft.IconButton(
        icon=ft.Icons.MENU,
        style=ft.ButtonStyle(padding=4),
    )
    rail = ft.NavigationRail(
        selected_index=0,
        leading=rail_toggle_btn,
        label_type=ft.NavigationRailLabelType.ALL,
        min_width=72,
        min_extended_width=200,
        extended=False,
        group_alignment=-0.9,
        destinations=[
            ft.NavigationRailDestination(icon=ft.Icons.SHOW_CHART, label="Screener"),
            ft.NavigationRailDestination(icon=ft.Icons.HISTORY, label="History"),
            ft.NavigationRailDestination(icon=ft.Icons.ASSESSMENT, label="Backtest"),
            ft.NavigationRailDestination(icon=ft.Icons.BUG_REPORT, label="Debug"),
            ft.NavigationRailDestination(icon=ft.Icons.SETTINGS, label="Settings"),
        ],
        on_change=on_rail_change,
    )
    rail_container = ft.Container(
        content=rail,
        width=120,
        animate_size=ft.Animation(200, ft.AnimationCurve.EASE_IN_OUT),
    )

    def on_rail_width_toggle(_: ft.ControlEvent) -> None:
        st["rail_expanded"] = not st.get("rail_expanded", True)
        exp = st["rail_expanded"]
        rail_container.width = 120 if exp else 72
        rail_toggle_btn.icon = ft.Icons.MENU if exp else ft.Icons.CHEVRON_RIGHT
        rail.label_type = ft.NavigationRailLabelType.ALL if exp else ft.NavigationRailLabelType.NONE
        page.update()

    rail_toggle_btn.on_click = on_rail_width_toggle

    circuit_breaker_banner_txt = ft.Text("", size=13, color=ft.Colors.WHITE)
    circuit_breaker_banner = ft.Container(
        visible=False,
        bgcolor=ft.Colors.RED_900,
        padding=ft.Padding(12, 8, 12, 8),
        border=ft.Border(bottom=ft.BorderSide(1, ft.Colors.RED_700)),
        content=circuit_breaker_banner_txt,
    )
    _la_init = _live_accuracy_banner_state()
    live_accuracy_lbl = ft.Text(
        _la_init["text"],
        size=12,
        color=ft.Colors.GREY_300,
    )
    live_accuracy_bar = ft.Container(
        padding=ft.Padding(12, 4, 12, 4),
        bgcolor=_la_init["bgcolor"],
        content=live_accuracy_lbl,
    )

    def _refresh_status_bars() -> None:
        """Update circuit-breaker banner and live-accuracy strip."""
        try:
            ok, reason = run_daily.check_circuit_breaker()
            if not ok:
                circuit_breaker_banner.visible = True
                circuit_breaker_banner_txt.value = f"Circuit breaker active — {reason}"
                live_accuracy_lbl.value = "⚠ Circuit breaker active"
                live_accuracy_bar.bgcolor = ft.Colors.with_opacity(0.12, ft.Colors.RED_400)
                if run_daily.retrain_is_running():
                    live_accuracy_lbl.value += " · Retrain in progress"
                return
            else:
                circuit_breaker_banner.visible = False
        except Exception:
            circuit_breaker_banner.visible = False
        la = _live_accuracy_banner_state()
        st["live_accuracy_banner"] = la
        live_accuracy_lbl.value = la["text"]
        live_accuracy_bar.bgcolor = la["bgcolor"]
        if run_daily.retrain_is_running():
            live_accuracy_lbl.value += " · Retrain in progress"

    main_shell = ft.Row(
        [
            rail_container,
            ft.VerticalDivider(width=1),
            content_host,
        ],
        expand=True,
    )
    dashboard_shell = ft.Column(
        [circuit_breaker_banner, live_accuracy_bar, main_shell],
        expand=True,
        spacing=0,
    )

    # --- Watchdog: schedule UI refresh on JSONL changes ----------------------
    def on_prediction_files_changed(changed_path: Path) -> None:
        """
        Called from watchdog thread. Do not touch Flet controls here — only
        ``page.run_task`` marshals work onto the UI loop.
        """

        async def _apply() -> None:
            if not st.get("logged_in"):
                return
            try:
                sym0 = st.get("all_symbols") or [getattr(config, "STOCK_SYMBOL", "AVALON")]
                sym = str(st.get("selected_symbol") or sym0[0]).strip().upper()
                path = changed_path.resolve()
                if path == _PREDICTIONS_DAILY.resolve():
                    pred = _read_last_jsonl_for_symbol(_PREDICTIONS_DAILY, sym)
                    if pred:
                        norm = _normalize_prediction_row(pred, "daily")
                        sig = norm["prediction"]
                        conf = norm["confidence"]
                        key = ("d", sig, conf, str(norm["timestamp"]), sym)
                        if sig in ("BULLISH", "BEARISH") and st.get("last_notify_key") != key:
                            st["last_notify_key"] = key
                            title = f"TradePre – {sig} ({conf})"
                            msg = (
                                f"{norm['signal_type']} signal at {norm['timestamp']}. "
                                f"R1: {_format_num(norm.get('r1'))} S1: {_format_num(norm.get('s1'))}"
                            )
                            _safe_notify(title, msg)
                elif path == _PREDICTIONS_5MIN.resolve():
                    pred = _read_last_jsonl_for_symbol(_PREDICTIONS_5MIN, sym)
                    if pred:
                        norm = _normalize_prediction_row(pred, "intraday")
                        sig = norm["prediction"]
                        conf = norm["confidence"]
                        key = ("i", sig, conf, str(norm["timestamp"]), sym)
                        if sig in ("BULLISH", "BEARISH") and st.get("last_notify_key") != key:
                            st["last_notify_key"] = key
                            title = f"TradePre – {sig} ({conf})"
                            msg = (
                                f"{norm['signal_type']} signal at {norm['timestamp']}. "
                                f"R1: {_format_num(norm.get('r1'))} S1: {_format_num(norm.get('s1'))}"
                            )
                            _safe_notify(title, msg)
                if st["rail_index"] == 0 and st.get("screener_mode") != "detail":
                    rebuild_watchlist_ui(kick_quotes=False)
                elif st["rail_index"] == 1:
                    rebuild_history_table()
                refresh_market_lines()
                _page_update()
            except BaseException as e:
                log_diag(traceback.format_exc())
                post_snack(f"Watchdog handler: {e}", err=True)

        page.run_task(_apply)

    def start_watchdog() -> None:
        """Start filesystem observer(s) after login — never block ``main()``."""
        if st["observer"] is not None:
            return
        _LOGS_DIR.mkdir(parents=True, exist_ok=True)
        for p in (_PREDICTIONS_DAILY, _PREDICTIONS_5MIN):
            if not p.exists():
                try:
                    p.touch()
                except OSError:
                    pass
        obs = Observer()
        for path in (_PREDICTIONS_DAILY, _PREDICTIONS_5MIN):
            obs.schedule(_JsonlWatch(path, on_prediction_files_changed), str(path.parent), recursive=False)
        try:
            obs.start()
            st["observer"] = obs
            log_diag("Watchdog observer started on logs/ for prediction JSONL files.")
        except Exception as e:
            log_diag(f"Watchdog failed to start: {e}\n{traceback.format_exc()}")
            post_snack(f"Watchdog start failed: {e}", err=True)

    def _periodic_tick() -> None:
        """1 Hz housekeeping (IST banner, watchlist LTP when tab active). Runs in a daemon thread."""
        import time as _time

        while st.get("logged_in"):
            try:

                async def _pulse() -> None:
                    try:
                        old_b = wl_market_banner.value
                        refresh_market_lines()
                        _refresh_status_bars()
                        banner_changed = wl_market_banner.value != old_b
                        if st["rail_index"] == 0 and _ist_regular_session_open():
                            now_m = _time.monotonic()
                            wl = st.get("watchlist") or []
                            if wl and now_m >= float(st.get("watchlist_ltp_next", 0)):
                                st["watchlist_ltp_next"] = now_m + 2.0
                                _fetch_watchlist_ltp_bg(silent=True)
                        _winotify_poll()
                        detail_tick = False
                        if st.get("screener_mode") == "detail":
                            try:
                                alive = bool(run_daily.intraday_loop_is_running())
                            except Exception:
                                alive = False
                            if alive != bool(st.get("intraday_loop_running")):
                                with _st_tick_lock:
                                    st["intraday_loop_running"] = alive
                                _update_intraday_btn()
                                detail_tick = True
                            if alive:
                                nxt = max(0, int(st.get("detail_next_candle_secs", 0)) - 1)
                                if nxt <= 0:
                                    nxt = _seconds_until_next_5min_wall()
                                with _st_tick_lock:
                                    st["detail_next_candle_secs"] = nxt
                                _update_loop_status_bar()
                                o = float(pipeline_loop_dot.opacity or 1.0)
                                pipeline_loop_dot.opacity = 0.35 if o > 0.6 else 1.0
                                detail_tick = True
                        need = (int(st.get("rail_index", -1)) != 0) or banner_changed or detail_tick
                        if int(st.get("rail_index", -1)) == 0 and not _ist_regular_session_open():
                            need = True
                        if need:
                            _page_update()
                    except BaseException as e:
                        post_snack(f"Background tick: {e}", err=True)

                try:
                    page.run_task(_pulse)
                except RuntimeError:
                    # Session destroyed (window closed or UI crash); stop scheduling.
                    break
            except BaseException as e:
                post_snack(f"Periodic scheduler: {e}", err=True)
                traceback.print_exc()
            _time.sleep(1.0)

    def start_periodic() -> None:
        if st.get("periodic_started"):
            return
        st["periodic_started"] = True
        threading.Thread(target=_periodic_tick, daemon=True).start()

    # --- Login actions (Zerodha OAuth only; keys come from Settings / JSON) --
    busy_login = ft.ProgressRing(visible=False, width=24, height=26)

    async def _set_busy(v: bool) -> None:
        busy_login.visible = v
        page.update()

    def enter_dashboard() -> None:
        st["logged_in"] = True
        _refresh_status_bars()
        root.content = dashboard_shell
        set_rail_content(0)
        start_watchdog()
        start_periodic()
        _kick_instrument_cache_load()
        _refresh_settings_inputs(rail_k, rail_s, rail_o, rail_param_flds)
        _page_update()

    def go_prelogin_settings(_: ft.ControlEvent | None = None) -> None:
        """Open Settings layout before login (API keys required for OAuth)."""
        _refresh_settings_inputs(pre_k, pre_s, pre_o, pre_param_flds)
        root.content = pre_login_view
        page.update()

    def back_to_login_from_pre(_: ft.ControlEvent) -> None:
        root.content = login_view
        page.update()

    def on_prelogin_save(_: ft.ControlEvent) -> None:
        if _save_settings_bundle(pre_k, pre_s, pre_o, pre_param_flds):
            snack(
                "Saved API keys and model settings. Return to Login to run Zerodha OAuth if needed.",
                err=False,
            )
            page.update()

    def on_oauth_login(_: ft.ControlEvent) -> None:
        """OAuth runs in a worker thread (browser + local server)."""

        def worker() -> None:
            page.run_task(_set_busy, True)
            ok, msg = False, ""
            try:
                _hydrate_api_keys_into_process()
                ak = os.getenv("KITE_API_KEY", "").strip()
                sec = os.getenv("KITE_API_SECRET", "").strip()
                bad = (
                    not ak
                    or not sec
                    or "your_kite_api_key" in ak.lower()
                    or "your_kite_api_secret" in sec.lower()
                )

                if bad:

                    async def need_keys() -> None:
                        await _set_busy(False)
                        snack(
                            "API keys not configured. Please set them in Settings first.",
                            err=True,
                            action_label="Open Settings",
                            on_action=go_prelogin_settings,
                        )

                    page.run_task(need_keys)
                    return

                ok, msg = _run_oauth_safe()
                if ok:
                    tok = os.getenv("KITE_ACCESS_TOKEN", "").strip()
                    if tok and tok not in ("your_access_token", "your_access_token_here"):
                        save_token_cache(tok)
            except BaseException as e:
                ok, msg = False, f"{type(e).__name__}: {e}"

            async def done() -> None:
                await _set_busy(False)
                login_status.value = msg
                login_status.color = ft.Colors.GREEN if ok else ft.Colors.RED
                page.update()
                if ok:
                    enter_dashboard()

            page.run_task(done)

        threading.Thread(target=worker, daemon=True).start()

    login_col = ft.Column(
        [
            ft.Text("TradePre – Login with Zerodha", size=28, weight=ft.FontWeight.W_600),
            ft.Text(
                "Configure your Kite API key and secret under Settings, then start OAuth. "
                "If you logged in within the last day, the app may open automatically.",
                width=520,
                text_align=ft.TextAlign.CENTER,
            ),
            login_status,
            ft.Row(
                [
                    ft.FilledButton(
                        content=ft.Row([
                            ft.Icon(ft.Icons.LINK, size=16),
                            ft.Text("Login with Zerodha", size=13)
                        ], tight=True, spacing=6),
                        on_click=on_oauth_login,
                    ),
                    busy_login,
                ],
                spacing=12,
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            ft.OutlinedButton(
                content=ft.Row([
                    ft.Icon(ft.Icons.SETTINGS, size=16),
                    ft.Text("Go to Settings", size=13)
                ], tight=True, spacing=6),
                on_click=go_prelogin_settings,
            ),
        ],
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=16,
    )

    login_view = ft.Container(
        expand=True,
        alignment=ft.Alignment.CENTER,
        content=login_col,
    )

    pre_login_col = ft.Column(
        [
            ft.Text("TradePre — Settings (before login)", size=24, weight=ft.FontWeight.W_600),
            ft.Text(
                "Enter Kite Connect API credentials and optional OpenAI key. "
                "These are saved to user_api_keys.json and mirrored to .env.",
                width=520,
                size=12,
                color=ft.Colors.GREY_400,
            ),
            ft.Text("Kite Connect", size=16, weight=ft.FontWeight.W_600),
            pre_k,
            pre_s,
            ft.Divider(),
            ft.Text("OpenAI", size=16, weight=ft.FontWeight.W_600),
            pre_o,
            ft.Divider(),
            ft.Text("Model / pipeline parameters", size=16, weight=ft.FontWeight.W_600),
            *list(pre_param_flds.values()),
            ft.Row(
                [
                    ft.OutlinedButton(
                        content=ft.Row([
                            ft.Icon(ft.Icons.ARROW_BACK, size=16),
                            ft.Text("Back to login", size=13)
                        ], tight=True, spacing=6),
                        on_click=back_to_login_from_pre
                    ),
                    ft.FilledButton(
                        content=ft.Row([
                            ft.Icon(ft.Icons.SAVE, size=16),
                            ft.Text("Save", size=13)
                        ], tight=True, spacing=6),
                        on_click=on_prelogin_save
                    ),
                ],
                spacing=12,
            ),
        ],
        tight=True,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        scroll=ft.ScrollMode.AUTO,
        spacing=10,
    )

    pre_login_view = ft.Container(
        expand=True,
        alignment=ft.Alignment.CENTER,
        padding=24,
        content=pre_login_col,
    )

    root = ft.Container(expand=True, content=login_view)

    async def try_cached_session() -> None:
        """Auto-login when token_cache.json is fresh and Kite profile succeeds."""
        _hydrate_api_keys_into_process()
        tok = load_valid_token()
        if not tok:
            return
        ak = os.getenv("KITE_API_KEY", "").strip()
        if not ak or "your_kite_api_key" in ak.lower():
            return
        ok, _msg = await asyncio.to_thread(_verify_kite_profile, ak, tok)
        if not ok:
            clear_token_cache()
            login_status.value = "Saved session expired — please log in again."
            login_status.color = ft.Colors.AMBER_200
            page.update()
            return
        os.environ["KITE_ACCESS_TOKEN"] = tok
        if hasattr(config, "KITE_ACCESS_TOKEN"):
            config.KITE_ACCESS_TOKEN = tok
        try:
            set_key(str(_ENV_PATH), "KITE_ACCESS_TOKEN", tok, quote_mode="always")
            load_dotenv(_ENV_PATH, override=True)
        except Exception:
            pass
        enter_dashboard()

    async def initial_paint() -> None:
        page.update()
        await try_cached_session()

    page.add(root)
    page.run_task(initial_paint)


if __name__ == "__main__":
    ft.run(main, assets_dir="assets")
