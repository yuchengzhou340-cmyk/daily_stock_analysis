# -*- coding: utf-8 -*-
"""Intraday KDJ golden-cross watcher with greed index and buy/sell score.

Tracks the configured ``STOCK_LIST`` plus market indices (default: TAIEX,
PHLX Semiconductor, NASDAQ Composite) during their trading sessions. When the
KDJ K line crosses above D on a watched timeframe (live daily bar and/or
60-minute bar), an email is sent through the existing ``EmailSender``
(Gmail SMTP is auto-detected from ``EMAIL_SENDER``).

Every email also carries, for each target:

* Greed index (1-100): composite of RSI, stochastic K, MA20 bias percentile,
  52-week range position, inverse realised-volatility percentile and
  up-volume ratio.
* Buy/sell score (1-100, higher = more bullish): 40% trend structure,
  30% contrarian sentiment (100 - greed), 30% short-term timing (KDJ / MACD).

The scores are rule-based heuristics, not validated trading signals.

Usage::

    python -m src.services.intraday_kdj_watch --once            # one pass (Actions/cron)
    python -m src.services.intraday_kdj_watch --loop            # keep polling locally
    python -m src.services.intraday_kdj_watch --once --report --force   # email full snapshot now
"""

from __future__ import annotations

import argparse
import json
import logging
import time as time_module
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# code -> (yahoo symbol, display name, market)
INDEX_TARGETS: Dict[str, Tuple[str, str, str]] = {
    "TWII": ("^TWII", "台股加權指數", "tw"),
    "SOX": ("^SOX", "費城半導體指數", "us"),
    "IXIC": ("^IXIC", "那斯達克綜合指數", "us"),
}
DEFAULT_INDICES = ("TWII", "SOX", "IXIC")
DEFAULT_INTERVALS = ("1d", "60m")
SUPPORTED_INTERVALS = {"1d": "日線", "60m": "60分K"}

# Regular sessions in exchange-local time; a short grace window after the
# close lets the last pass see the final bar.
_SESSIONS: Dict[str, Tuple[str, time, time]] = {
    "tw": ("Asia/Taipei", time(9, 0), time(13, 30)),
    "us": ("America/New_York", time(9, 30), time(16, 0)),
    "hk": ("Asia/Hong_Kong", time(9, 30), time(16, 0)),
    "cn": ("Asia/Shanghai", time(9, 30), time(15, 0)),
    "jp": ("Asia/Tokyo", time(9, 0), time(15, 30)),
    "kr": ("Asia/Seoul", time(9, 0), time(15, 30)),
}
_CLOSE_GRACE = timedelta(minutes=15)
_STATE_RETENTION = timedelta(days=10)

KDJ_N, KDJ_M1, KDJ_M2 = 9, 3, 3


@dataclass
class WatchTarget:
    code: str
    symbol: str
    name: str
    market: Optional[str]
    is_index: bool = False


@dataclass
class CrossSignal:
    target: WatchTarget
    interval: str
    bar_time: pd.Timestamp
    k: float
    d: float
    j: float


@dataclass
class TargetSnapshot:
    target: WatchTarget
    price: Optional[float] = None
    change_pct: Optional[float] = None
    k: Optional[float] = None
    d: Optional[float] = None
    j: Optional[float] = None
    greed: Optional[int] = None
    greed_components: Dict[str, float] = field(default_factory=dict)
    score: Optional[int] = None
    score_components: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None


# --------------------------------------------------------------------------
# Indicators (pure functions, unit-tested offline)
# --------------------------------------------------------------------------

def compute_kdj(df: pd.DataFrame, n: int = KDJ_N, m1: int = KDJ_M1, m2: int = KDJ_M2) -> pd.DataFrame:
    """Taiwan/China convention KDJ: K = (m1-1)/m1 * K_prev + RSV/m1, seeded at 50."""
    low_n = df["low"].rolling(window=n, min_periods=1).min()
    high_n = df["high"].rolling(window=n, min_periods=1).max()
    span = (high_n - low_n).replace(0, np.nan)
    rsv = ((df["close"] - low_n) / span * 100).fillna(50.0).to_numpy()

    k_vals = np.empty(len(rsv))
    d_vals = np.empty(len(rsv))
    k_prev = d_prev = 50.0
    for i, value in enumerate(rsv):
        k_prev = (m1 - 1) / m1 * k_prev + value / m1
        d_prev = (m2 - 1) / m2 * d_prev + k_prev / m2
        k_vals[i], d_vals[i] = k_prev, d_prev
    out = pd.DataFrame({"k": k_vals, "d": d_vals}, index=df.index)
    out["j"] = 3 * out["k"] - 2 * out["d"]
    return out


def is_golden_cross(kdj: pd.DataFrame) -> bool:
    """True when K crossed above D on the latest bar."""
    if len(kdj) < 2:
        return False
    prev, curr = kdj.iloc[-2], kdj.iloc[-1]
    return bool(prev["k"] <= prev["d"] and curr["k"] > curr["d"])


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    from src.utils.rsi import wilder_rsi

    return wilder_rsi(close, period)


def _pct_rank(series: pd.Series, lookback: int = 250) -> float:
    """Percentile (0-100) of the latest value within the trailing window."""
    window = series.dropna().iloc[-lookback:]
    if len(window) < 2:
        return 50.0
    latest = window.iloc[-1]
    return float((window < latest).sum() + 0.5 * ((window == latest).sum() - 1)) / (len(window) - 1) * 100


def compute_greed_index(daily: pd.DataFrame) -> Tuple[int, Dict[str, float]]:
    """Composite 1-100 greed index from daily OHLCV (latest bar may be live)."""
    close = daily["close"]
    kdj = compute_kdj(daily)

    rsi = float(compute_rsi(close, 14).iloc[-1])
    stoch_k = float(np.clip(kdj["k"].iloc[-1], 0, 100))

    bias = close / close.rolling(20, min_periods=5).mean() - 1
    bias_pct = _pct_rank(bias)

    window = daily.iloc[-250:]
    hi, lo = float(window["high"].max()), float(window["low"].min())
    range_pos = (float(close.iloc[-1]) - lo) / (hi - lo) * 100 if hi > lo else 50.0

    realised_vol = close.pct_change().rolling(20, min_periods=5).std()
    calm = 100 - _pct_rank(realised_vol)

    recent = daily.iloc[-20:]
    up_mask = recent["close"].diff() > 0
    total_vol = float(recent["volume"].fillna(0).sum())
    up_volume = float(recent.loc[up_mask, "volume"].fillna(0).sum()) / total_vol * 100 if total_vol > 0 else 50.0

    components = {
        "rsi14": rsi if np.isfinite(rsi) else 50.0,
        "stoch_k": stoch_k,
        "ma20_bias_pct": bias_pct,
        "range_52w": float(np.clip(range_pos, 0, 100)),
        "calm_volatility": calm,
        "up_volume_ratio": up_volume,
    }
    weights = {
        "rsi14": 0.20,
        "stoch_k": 0.15,
        "ma20_bias_pct": 0.20,
        "range_52w": 0.15,
        "calm_volatility": 0.15,
        "up_volume_ratio": 0.15,
    }
    value = sum(components[key] * weight for key, weight in weights.items())
    return int(np.clip(round(value), 1, 100)), {k: round(v, 1) for k, v in components.items()}


def compute_trade_score(daily: pd.DataFrame, greed: int) -> Tuple[int, Dict[str, float]]:
    """1-100 buy/sell score: 40% trend, 30% contrarian sentiment, 30% timing."""
    close = daily["close"]
    ma20 = close.rolling(20, min_periods=5).mean()
    ma60 = close.rolling(60, min_periods=10).mean()
    last = float(close.iloc[-1])

    trend = 0.0
    trend += 25 if last > ma20.iloc[-1] else 0
    trend += 25 if last > ma60.iloc[-1] else 0
    trend += 25 if ma20.iloc[-1] > ma60.iloc[-1] else 0
    if len(ma60.dropna()) > 10:
        trend += 25 if ma60.iloc[-1] > ma60.iloc[-11] else 0
    else:
        trend += 12.5

    contrarian = 100.0 - greed

    kdj = compute_kdj(daily)
    timing = 50.0
    recent = kdj.iloc[-4:]
    for i in range(1, len(recent)):
        prev, curr = recent.iloc[i - 1], recent.iloc[i]
        if prev["k"] <= prev["d"] and curr["k"] > curr["d"]:
            timing += 25 + (10 if curr["k"] < 30 else 0)
        elif prev["k"] >= prev["d"] and curr["k"] < curr["d"]:
            timing -= 25 + (10 if curr["k"] > 70 else 0)
    j_last = float(kdj["j"].iloc[-1])
    timing += 10 if j_last < 0 else (-10 if j_last > 100 else 0)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    hist = dif - dif.ewm(span=9, adjust=False).mean()
    if len(hist) >= 2:
        timing += 10 if hist.iloc[-1] > hist.iloc[-2] else -10
    timing = float(np.clip(timing, 0, 100))

    value = 0.4 * trend + 0.3 * contrarian + 0.3 * timing
    components = {"trend": trend, "contrarian": contrarian, "timing": timing}
    return int(np.clip(round(value), 1, 100)), {k: round(v, 1) for k, v in components.items()}


def greed_label(value: Optional[int]) -> str:
    if value is None:
        return "-"
    if value <= 20:
        return "極度恐懼"
    if value <= 40:
        return "恐懼"
    if value <= 60:
        return "中性"
    if value <= 80:
        return "貪婪"
    return "極度貪婪"


def score_label(value: Optional[int]) -> str:
    if value is None:
        return "-"
    if value >= 80:
        return "強烈買進"
    if value >= 65:
        return "偏多佈局"
    if value >= 46:
        return "中性觀望"
    if value >= 31:
        return "偏空減碼"
    return "強烈賣出"


# --------------------------------------------------------------------------
# Targets, sessions, data
# --------------------------------------------------------------------------

def build_targets(stock_codes: Iterable[str], index_codes: Iterable[str]) -> List[WatchTarget]:
    from data_provider.yfinance_fetcher import YfinanceFetcher
    from src.core.trading_calendar import get_market_for_stock

    targets: List[WatchTarget] = []
    for code in index_codes:
        key = code.strip().upper().lstrip("^")
        if key not in INDEX_TARGETS:
            logger.warning("Unknown index code skipped: %s", code)
            continue
        symbol, name, market = INDEX_TARGETS[key]
        targets.append(WatchTarget(code=key, symbol=symbol, name=name, market=market, is_index=True))

    fetcher = YfinanceFetcher()
    for raw in stock_codes:
        code = raw.strip().upper()
        if not code:
            continue
        symbol = fetcher._convert_stock_code(code)
        name = fetcher.get_stock_name(code, allow_network=False) or code
        targets.append(WatchTarget(code=code, symbol=symbol, name=name, market=get_market_for_stock(code)))
    return targets


def is_session_active(market: Optional[str], now: Optional[datetime] = None) -> bool:
    from zoneinfo import ZoneInfo

    from src.core.trading_calendar import is_market_open

    if market not in _SESSIONS:
        return True
    tz_name, open_t, close_t = _SESSIONS[market]
    local = (now or datetime.now(ZoneInfo("UTC"))).astimezone(ZoneInfo(tz_name))
    if local.weekday() >= 5 or not is_market_open(market, local.date()):
        return False
    start = local.replace(hour=open_t.hour, minute=open_t.minute, second=0, microsecond=0)
    end = local.replace(hour=close_t.hour, minute=close_t.minute, second=0, microsecond=0) + _CLOSE_GRACE
    return start <= local <= end


def _normalize_history(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    renamed = df.rename(columns={c: str(c).lower() for c in df.columns})
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in renamed.columns]
    out = renamed[cols].apply(pd.to_numeric, errors="coerce").dropna(subset=["high", "low", "close"])
    if "volume" not in out.columns:
        out["volume"] = 0.0
    return out.sort_index()


def fetch_history(symbol: str, interval: str) -> pd.DataFrame:
    """Fetch bars from Yahoo Finance; the latest bar is live during the session."""
    import yfinance as yf

    period = "2y" if interval == "1d" else "60d"
    df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    return _normalize_history(df)


# --------------------------------------------------------------------------
# State (dedupe across passes / Actions runs)
# --------------------------------------------------------------------------

def load_state(path: Path) -> Dict[str, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: Dict[str, str], now: datetime) -> None:
    cutoff = now - _STATE_RETENTION
    kept = {}
    for key, stamp in state.items():
        try:
            if datetime.fromisoformat(stamp) >= cutoff:
                kept[key] = stamp
        except ValueError:
            continue
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


def signal_key(signal: CrossSignal) -> str:
    bar = signal.bar_time.date().isoformat() if signal.interval == "1d" else signal.bar_time.isoformat()
    return f"{signal.target.symbol}|{signal.interval}|{bar}"


# --------------------------------------------------------------------------
# Scan
# --------------------------------------------------------------------------

Fetcher = Callable[[str, str], pd.DataFrame]


def scan(
    targets: Sequence[WatchTarget],
    intervals: Sequence[str],
    fetcher: Fetcher = fetch_history,
) -> Tuple[List[CrossSignal], List[TargetSnapshot]]:
    signals: List[CrossSignal] = []
    snapshots: List[TargetSnapshot] = []
    for target in targets:
        snap = TargetSnapshot(target=target)
        snapshots.append(snap)
        try:
            daily = fetcher(target.symbol, "1d")
        except Exception as exc:  # one bad symbol must not stop the pass
            logger.warning("Daily fetch failed for %s: %s", target.symbol, exc)
            snap.error = "日線資料取得失敗"
            continue
        if len(daily) < 30:
            snap.error = "日線資料不足"
            continue

        snap.price = float(daily["close"].iloc[-1])
        snap.change_pct = float(daily["close"].iloc[-1] / daily["close"].iloc[-2] * 100 - 100)
        daily_kdj = compute_kdj(daily)
        snap.k, snap.d, snap.j = (float(daily_kdj[c].iloc[-1]) for c in ("k", "d", "j"))
        snap.greed, snap.greed_components = compute_greed_index(daily)
        snap.score, snap.score_components = compute_trade_score(daily, snap.greed)

        for interval in intervals:
            try:
                bars = daily if interval == "1d" else fetcher(target.symbol, interval)
            except Exception as exc:
                logger.warning("Fetch %s failed for %s: %s", interval, target.symbol, exc)
                continue
            if len(bars) < KDJ_N + 2:
                continue
            kdj = daily_kdj if interval == "1d" else compute_kdj(bars)
            if is_golden_cross(kdj):
                last = kdj.iloc[-1]
                signals.append(CrossSignal(
                    target=target,
                    interval=interval,
                    bar_time=pd.Timestamp(bars.index[-1]),
                    k=float(last["k"]),
                    d=float(last["d"]),
                    j=float(last["j"]),
                ))
    return signals, snapshots


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:,.{digits}f}"


def build_report(signals: Sequence[CrossSignal], snapshots: Sequence[TargetSnapshot], now: datetime) -> str:
    lines = [f"# 盤中 KDJ 監控（{now:%Y-%m-%d %H:%M} UTC）", ""]
    if signals:
        lines += ["## 🔔 KDJ 黃金交叉", "", "| 標的 | 週期 | K | D | J | 位階 |", "|---|---|---|---|---|---|"]
        for s in signals:
            zone = "低檔交叉（K<20）" if s.k < 20 else ("高檔交叉（K>80，留意鈍化）" if s.k > 80 else "中段交叉")
            lines.append(
                f"| {s.target.name} ({s.target.code}) | {SUPPORTED_INTERVALS.get(s.interval, s.interval)} "
                f"| {s.k:.1f} | {s.d:.1f} | {s.j:.1f} | {zone} |"
            )
        lines += ["", "> 盤中訊號以未收盤K棒計算，收盤前可能反覆；同一根K棒只通知一次。", ""]
    else:
        lines += ["本次掃描無新的 KDJ 黃金交叉。", ""]

    lines += [
        "## 📊 貪婪指數與買賣建議（1-100）",
        "",
        "| 標的 | 現價 | 漲跌% | 日K/D | 貪婪指數 | 買賣分數 | 建議 |",
        "|---|---|---|---|---|---|---|",
    ]
    for snap in snapshots:
        t = snap.target
        if snap.error:
            lines.append(f"| {t.name} ({t.code}) | - | - | - | - | - | {snap.error} |")
            continue
        lines.append(
            f"| {t.name} ({t.code}) | {_fmt(snap.price)} | {_fmt(snap.change_pct)} "
            f"| {_fmt(snap.k, 1)}/{_fmt(snap.d, 1)} | {snap.greed}（{greed_label(snap.greed)}） "
            f"| {snap.score} | {score_label(snap.score)} |"
        )
    lines += [
        "",
        "**貪婪指數**：RSI14 20%、KDJ-K 15%、MA20乖離百分位 20%、52週區間位置 15%、"
        "波動率百分位（反向）15%、20日上漲量能占比 15%。≤20 極度恐懼、≥81 極度貪婪。",
        "",
        "**買賣分數**：趨勢結構 40%（價>MA20/MA60、均線多頭排列、MA60斜率）＋ 逆向情緒 30%（100−貪婪）"
        "＋ 短線時機 30%（KDJ交叉、J值超買超賣、MACD柱體方向）。≥80 強烈買進、65-79 偏多、46-64 觀望、31-45 偏空、≤30 強烈賣出。",
        "",
        "_規則化量化指標，未經回測驗證，僅供研究參考，不構成投資建議。_",
    ]
    return "\n".join(lines)


def send_email(subject: str, content: str) -> bool:
    from src.config import get_config
    from src.notification_sender.email_sender import EmailSender

    sender = EmailSender(get_config())
    if not sender._is_email_configured():
        logger.warning("EMAIL_SENDER / EMAIL_PASSWORD not configured; report not sent")
        return False
    return sender.send_to_email(content, subject=subject)


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run_once(
    targets: Sequence[WatchTarget],
    intervals: Sequence[str],
    state_path: Path,
    *,
    force: bool = False,
    report: bool = False,
    dry_run: bool = False,
    fetcher: Fetcher = fetch_history,
    notifier: Callable[[str, str], bool] = send_email,
    now: Optional[datetime] = None,
) -> List[CrossSignal]:
    from zoneinfo import ZoneInfo

    now = now or datetime.now(ZoneInfo("UTC"))
    active = [t for t in targets if force or is_session_active(t.market, now)]
    if not active:
        logger.info("No watched market is in session; nothing to scan")
        return []

    state = load_state(state_path)
    signals, snapshots = scan(active, intervals, fetcher)
    fresh = [s for s in signals if signal_key(s) not in state]
    logger.info("Scanned %d targets: %d crosses, %d new", len(active), len(signals), len(fresh))

    if not fresh and not report:
        return []

    content = build_report(fresh, snapshots, now)
    if fresh:
        names = "、".join(f"{s.target.name}({SUPPORTED_INTERVALS.get(s.interval, s.interval)})" for s in fresh[:4])
        subject = f"🔔 KDJ 黃金交叉：{names}" + ("…" if len(fresh) > 4 else "")
    else:
        subject = f"📊 盤中貪婪指數與買賣建議 {now:%Y-%m-%d %H:%M} UTC"

    if dry_run:
        print(f"Subject: {subject}\n\n{content}")
        return fresh

    if notifier(subject, content):
        stamp = now.replace(tzinfo=None).isoformat()
        for s in fresh:
            state[signal_key(s)] = stamp
        save_state(state_path, state, now.replace(tzinfo=None))
    else:
        logger.error("Notification failed; crosses will be retried on next pass")
    return fresh


def _split(value: str) -> List[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Intraday KDJ golden-cross watcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="run a single pass (default)")
    mode.add_argument("--loop", action="store_true", help="poll continuously")
    parser.add_argument("--stocks", default="", help="comma list; default STOCK_LIST")
    parser.add_argument("--indices", default=",".join(DEFAULT_INDICES), help="TWII,SOX,IXIC")
    parser.add_argument("--intervals", default=",".join(DEFAULT_INTERVALS), help="1d,60m")
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--state-file", default="data/intraday_kdj_state.json")
    parser.add_argument("--force", action="store_true", help="ignore trading-session filter")
    parser.add_argument("--report", action="store_true", help="email the snapshot even without crosses")
    parser.add_argument("--dry-run", action="store_true", help="print instead of emailing")
    args = parser.parse_args(argv)

    from src.config import get_config
    from src.logging_config import setup_logging

    setup_logging(log_prefix="intraday_kdj")

    stocks = _split(args.stocks) or list(get_config().stock_list)
    intervals = [i for i in _split(args.intervals) if i in SUPPORTED_INTERVALS] or list(DEFAULT_INTERVALS)
    targets = build_targets(stocks, _split(args.indices))
    if not targets:
        logger.error("No targets configured; set STOCK_LIST or --stocks")
        return 1
    state_path = Path(args.state_file)

    while True:
        try:
            run_once(targets, intervals, state_path, force=args.force, report=args.report, dry_run=args.dry_run)
        except Exception:
            logger.exception("Intraday KDJ pass failed")
            if not args.loop:
                return 1
        if not args.loop:
            return 0
        time_module.sleep(max(60, args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
