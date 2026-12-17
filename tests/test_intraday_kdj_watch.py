# -*- coding: utf-8 -*-
"""Offline tests for the intraday KDJ golden-cross watcher."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.services.intraday_kdj_watch import (
    WatchTarget,
    build_report,
    compute_greed_index,
    compute_kdj,
    compute_trade_score,
    is_golden_cross,
    is_session_active,
    run_once,
    scan,
)


def _bars(closes, start="2026-01-01", freq="B"):
    closes = np.asarray(closes, dtype=float)
    index = pd.date_range(start, periods=len(closes), freq=freq)
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(len(closes), 1000.0),
        },
        index=index,
    )


def _golden_cross_series():
    """Long decline then a sharp rebound on the final bar: K crosses above D last."""
    down = list(np.linspace(120, 80, 80))
    for extra in range(0, 40):
        closes = down + [80 + extra * 0.5]
        kdj = compute_kdj(_bars(closes))
        if is_golden_cross(kdj):
            return closes
    raise AssertionError("fixture could not produce a golden cross")


TW_INDEX = WatchTarget(code="TWII", symbol="^TWII", name="台股加權指數", market="tw", is_index=True)


class KdjTest(unittest.TestCase):
    def test_kdj_matches_taiwan_convention(self):
        df = _bars([10, 11, 12, 11, 13, 14, 13, 15, 16, 15])
        kdj = compute_kdj(df)
        # First bar: RSV=50 (single-bar range is the bar itself -> close in middle)
        low, high, close = df["low"].iloc[0], df["high"].iloc[0], df["close"].iloc[0]
        rsv0 = (close - low) / (high - low) * 100
        self.assertAlmostEqual(kdj["k"].iloc[0], 2 / 3 * 50 + rsv0 / 3)
        self.assertAlmostEqual(kdj["d"].iloc[0], 2 / 3 * 50 + kdj["k"].iloc[0] / 3)
        self.assertTrue(np.allclose(kdj["j"], 3 * kdj["k"] - 2 * kdj["d"]))

    def test_golden_cross_only_on_latest_bar(self):
        closes = _golden_cross_series()
        self.assertTrue(is_golden_cross(compute_kdj(_bars(closes))))
        self.assertFalse(is_golden_cross(compute_kdj(_bars(closes[:-1]))))

    def test_steady_decline_has_no_cross(self):
        self.assertFalse(is_golden_cross(compute_kdj(_bars(np.linspace(100, 60, 60)))))


class ScoreTest(unittest.TestCase):
    def test_greed_bounds_and_ordering(self):
        rally = _bars(np.linspace(50, 150, 260) * (1 + 0.002 * np.sin(np.arange(260))))
        crash = _bars(np.linspace(150, 50, 260) * (1 + 0.002 * np.sin(np.arange(260))))
        greed_up, parts = compute_greed_index(rally)
        greed_down, _ = compute_greed_index(crash)
        for value in (greed_up, greed_down):
            self.assertGreaterEqual(value, 1)
            self.assertLessEqual(value, 100)
        self.assertGreater(greed_up, 60)
        self.assertLess(greed_down, 40)
        self.assertEqual(set(parts), {
            "rsi14", "stoch_k", "ma20_bias_pct", "range_52w", "calm_volatility", "up_volume_ratio",
        })

    def test_trade_score_rewards_uptrend(self):
        rally = _bars(np.linspace(50, 150, 260))
        crash = _bars(np.linspace(150, 50, 260))
        up_score, up_parts = compute_trade_score(rally, greed=50)
        down_score, down_parts = compute_trade_score(crash, greed=50)
        self.assertEqual(up_parts["trend"], 100)
        self.assertEqual(down_parts["trend"], 0)
        self.assertGreater(up_score, down_score)
        self.assertTrue(1 <= down_score <= up_score <= 100)


class SessionTest(unittest.TestCase):
    def test_tw_session_window(self):
        # 2026-12-16 is a Wednesday. 10:00 Taipei = 02:00 UTC.
        self.assertTrue(is_session_active("tw", datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)))
        # 15:00 Taipei = 07:00 UTC: after close + grace.
        self.assertFalse(is_session_active("tw", datetime(2026, 12, 16, 7, 0, tzinfo=timezone.utc)))
        # Saturday.
        self.assertFalse(is_session_active("tw", datetime(2026, 12, 19, 2, 0, tzinfo=timezone.utc)))

    def test_us_session_window(self):
        # 10:00 New York (EST) = 15:00 UTC.
        self.assertTrue(is_session_active("us", datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)))
        self.assertFalse(is_session_active("us", datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)))


class RunOnceTest(unittest.TestCase):
    def setUp(self):
        self.daily = _bars(_golden_cross_series())
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state.json"
        self.sent = []

    def tearDown(self):
        self.tmp.cleanup()

    def _fetch(self, symbol, interval):
        return self.daily

    def _notify(self, subject, content):
        self.sent.append((subject, content))
        return True

    def test_cross_is_notified_once_per_bar(self):
        now = datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)
        kwargs = dict(fetcher=self._fetch, notifier=self._notify, now=now)
        first = run_once([TW_INDEX], ["1d"], self.state, **kwargs)
        second = run_once([TW_INDEX], ["1d"], self.state, **kwargs)
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(len(self.sent), 1)
        subject, content = self.sent[0]
        self.assertIn("KDJ 黃金交叉", subject)
        self.assertIn("貪婪指數", content)
        self.assertIn("買賣分數", content)

    def test_failed_notification_is_retried(self):
        now = datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)
        run_once([TW_INDEX], ["1d"], self.state, fetcher=self._fetch, notifier=lambda s, c: False, now=now)
        retried = run_once([TW_INDEX], ["1d"], self.state, fetcher=self._fetch, notifier=self._notify, now=now)
        self.assertEqual(len(retried), 1)

    def test_closed_market_is_skipped_unless_forced(self):
        saturday = datetime(2026, 12, 19, 2, 0, tzinfo=timezone.utc)
        self.assertEqual(
            run_once([TW_INDEX], ["1d"], self.state, fetcher=self._fetch, notifier=self._notify, now=saturday),
            [],
        )
        self.assertEqual(self.sent, [])
        forced = run_once(
            [TW_INDEX], ["1d"], self.state, force=True, fetcher=self._fetch, notifier=self._notify, now=saturday,
        )
        self.assertEqual(len(forced), 1)

    def test_fetch_failure_does_not_stop_scan(self):
        bad = WatchTarget(code="2330.TW", symbol="2330.TW", name="2330.TW", market="tw")

        def fetch(symbol, interval):
            if symbol == "2330.TW":
                raise RuntimeError("boom")
            return self.daily

        signals, snapshots = scan([bad, TW_INDEX], ["1d"], fetch)
        self.assertEqual(len(signals), 1)
        self.assertEqual(snapshots[0].error, "日線資料取得失敗")
        report = build_report(signals, snapshots, datetime(2026, 12, 16, 2, 0))
        self.assertIn("日線資料取得失敗", report)


if __name__ == "__main__":
    unittest.main()
