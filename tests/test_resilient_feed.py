"""Tests for data/resilient_feed.py — resilient WebSocket feed."""
import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import pytest
from data.resilient_feed import ResilientFeed


@pytest.fixture
def feed():
    """ResilientFeed with mocked credentials (no real WebSocket)."""
    with patch("data.resilient_feed.LiveFeed.__init__", return_value=None):
        f = ResilientFeed.__new__(ResilientFeed)
        # Init base class state manually
        import threading
        from collections import defaultdict, deque
        f._api_key = "test"
        f._api_secret = "test"
        f._pairs = ["ETH-USD", "SOL-USD"]
        f._lock = threading.Lock()
        f._connected = threading.Event()
        f._client = None
        f._stop_flag = threading.Event()
        f._callbacks = []
        f._latest = defaultdict(lambda: {
            "price": None, "bid": None, "ask": None,
            "spread_bps": None, "volume_24h": None, "ts": None
        })
        f._spreads = defaultdict(lambda: deque(maxlen=100))
        f._tick_count = defaultdict(int)

        # Init resilient-specific state
        f._res_lock = threading.Lock()
        f._global_seq = 0
        f._gap_events_global = deque(maxlen=1000)
        f._last_heartbeat = None
        f._spread_history = defaultdict(lambda: deque(maxlen=500))
        f._trade_callbacks = []
        f.reconnect_count = 0

        yield f


class TestResilientFeed:
    def test_interface_conformance(self, feed):
        """ResilientFeed has same public API as LiveFeed."""
        assert hasattr(feed, 'add_tick_callback')
        assert hasattr(feed, 'get_latest')
        assert hasattr(feed, 'get_price')
        assert hasattr(feed, 'get_spread_bps')
        assert hasattr(feed, 'is_healthy')
        assert hasattr(feed, 'tick_count')
        assert hasattr(feed, 'start')
        assert hasattr(feed, 'stop')
        assert hasattr(feed, 'subscribe_pair')
        assert hasattr(feed, 'unsubscribe_pair')

    def test_extended_api(self, feed):
        """ResilientFeed has additional resilience methods."""
        assert hasattr(feed, 'gap_rate')
        assert hasattr(feed, 'spread_percentile')
        assert hasattr(feed, 'heartbeat_age')
        assert hasattr(feed, 'connectivity_score')
        assert hasattr(feed, 'add_trade_callback')

    def test_gap_detection(self, feed):
        """Sequence gaps are detected and tracked (global counter)."""
        feed._check_sequence_global(1)
        feed._check_sequence_global(2)
        feed._check_sequence_global(5)  # Gap: 3,4 missing

        rate = feed.gap_rate()
        assert rate > 0  # Should show some gap rate

    def test_no_gaps_zero_rate(self, feed):
        """Sequential messages produce zero gap rate."""
        for i in range(1, 20):
            feed._check_sequence_global(i)
        rate = feed.gap_rate()
        assert rate == 0.0

    def test_spread_percentile(self, feed):
        """Spread percentile calculation works."""
        # Simulate spread data
        for bps in range(1, 21):
            feed._spread_history["ETH-USD"].append(float(bps))

        median = feed.spread_percentile("ETH-USD", 0.5)
        assert 9 <= median <= 11  # Median of 1..20

        p95 = feed.spread_percentile("ETH-USD", 0.95)
        assert p95 >= 18

    def test_spread_percentile_insufficient_data(self, feed):
        """Returns default 10bps with insufficient data."""
        result = feed.spread_percentile("UNKNOWN", 0.5)
        assert result == 10.0

    def test_heartbeat_age_no_heartbeat(self, feed):
        """Infinite age when no heartbeat received."""
        assert feed.heartbeat_age() == float("inf")

    def test_heartbeat_age_after_heartbeat(self, feed):
        """Age is small right after receiving heartbeat."""
        feed._last_heartbeat = datetime.now(timezone.utc)
        assert feed.heartbeat_age() < 1.0

    def test_connectivity_score_range(self, feed):
        """Connectivity score is between 0 and 1."""
        score = feed.connectivity_score()
        assert 0.0 <= score <= 1.0

    def test_trade_callback_registration(self, feed):
        cb = MagicMock(__name__="test_cb")
        feed.add_trade_callback(cb)
        assert cb in feed._trade_callbacks

    def test_handle_market_trades(self, feed):
        """Market trades are dispatched to callbacks."""
        cb = MagicMock(__name__="test_cb")
        feed.add_trade_callback(cb)

        data = {
            "channel": "market_trades",
            "events": [{
                "trades": [{
                    "product_id": "ETH-USD",
                    "side": "BUY",
                    "price": "2000.50",
                    "size": "0.5",
                }]
            }]
        }
        feed._handle_market_trades(data)
        cb.assert_called_once()
        args = cb.call_args[0]
        assert args[0] == "ETH-USD"
        assert args[1] == "BUY"
        assert args[2] == 2000.50

    def test_resilience_stats(self, feed):
        """Stats dict is well-formed."""
        stats = feed.resilience_stats()
        assert "connectivity_score" in stats
        assert "heartbeat_age_s" in stats
        assert "gap_rate" in stats
        assert "reconnect_count" in stats
        assert "per_pair" in stats

    def test_dispatch_tick_tracks_spread(self, feed):
        """_dispatch_tick records spread in extended history."""
        ts = datetime.now(timezone.utc)
        feed._dispatch_tick("ETH-USD", 2000.0, 1999.0, 2001.0, 100.0, ts)
        assert len(feed._spread_history["ETH-USD"]) == 1
