"""Tests for data/stream_registry.py — Data stream registry and health monitoring."""
import time
import pytest
from data.stream_registry import StreamRegistry, StreamStatus


@pytest.fixture
def registry():
    return StreamRegistry()


class TestRegistration:
    def test_default_streams_registered(self, registry):
        status = registry.get_stream_status()
        assert "COINBASE_FEED" in status
        assert "POLYMARKET_FEED" in status
        assert status["COINBASE_FEED"]["status"] == StreamStatus.ACTIVE
        assert status["POLYMARKET_FEED"]["status"] == StreamStatus.PLACEHOLDER

    def test_register_new_stream(self, registry):
        registry.register_stream("CUSTOM_FEED", handler=object(), description="Test feed")
        status = registry.get_stream_status()
        assert "CUSTOM_FEED" in status
        assert status["CUSTOM_FEED"]["status"] == StreamStatus.ACTIVE
        assert status["CUSTOM_FEED"]["has_handler"] is True

    def test_register_updates_existing(self, registry):
        handler = object()
        registry.register_stream("COINBASE_FEED", handler=handler)
        info = registry.get_stream("COINBASE_FEED")
        assert info.handler is handler
        assert info.status == StreamStatus.ACTIVE


class TestActiveStreams:
    def test_get_active_streams(self, registry):
        active = registry.get_active_streams()
        assert "COINBASE_FEED" in active
        # Placeholders should not be in active list
        assert "POLYMARKET_FEED" not in active

    def test_registered_stream_is_active(self, registry):
        registry.register_stream("MY_FEED", handler=object())
        active = registry.get_active_streams()
        assert "MY_FEED" in active


class TestDataRecording:
    def test_record_data_updates_timestamp(self, registry):
        registry.register_stream("TEST", handler=object())
        registry.record_data("TEST")
        status = registry.get_stream_status()
        assert status["TEST"]["age_s"] is not None
        assert status["TEST"]["age_s"] < 2.0

    def test_record_data_recovers_stale(self, registry):
        registry.register_stream("TEST", handler=object())
        info = registry.get_stream("TEST")
        info.status = StreamStatus.STALE
        registry.record_data("TEST")
        info = registry.get_stream("TEST")
        assert info.status == StreamStatus.ACTIVE


class TestHealthCheck:
    def test_stale_detection(self, registry):
        registry.register_stream("TEST", handler=object())
        info = registry.get_stream("TEST")
        # Simulate old data timestamp
        info.last_data_ts = time.monotonic() - 60
        registry._check_all_streams()
        assert info.status == StreamStatus.STALE

    def test_custom_health_check(self, registry):
        healthy = True
        registry.register_stream(
            "TEST", handler=object(),
            health_check_fn=lambda: healthy,
        )
        registry._check_all_streams()
        info = registry.get_stream("TEST")
        assert info.status == StreamStatus.ACTIVE

    def test_failed_health_check_marks_stale(self, registry):
        registry.register_stream(
            "TEST", handler=object(),
            health_check_fn=lambda: False,
        )
        registry._check_all_streams()
        info = registry.get_stream("TEST")
        assert info.status == StreamStatus.STALE

    def test_placeholder_streams_not_checked(self, registry):
        registry._check_all_streams()
        status = registry.get_stream_status()
        assert status["POLYMARKET_FEED"]["status"] == StreamStatus.PLACEHOLDER
