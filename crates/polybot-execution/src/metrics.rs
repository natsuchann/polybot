//! Prometheus metrics for the Polybot execution engine.

use prometheus::{
    Encoder, Gauge, Histogram, HistogramOpts, IntCounter, IntCounterVec, IntGauge, Opts, Registry,
    TextEncoder,
};
use std::sync::LazyLock;

/// Global metrics registry.
static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::new);

/// Total orders placed (labels: side, mode, status).
static ORDERS_TOTAL: LazyLock<IntCounterVec> = LazyLock::new(|| {
    let opts = Opts::new("polybot_orders_total", "Total orders placed").namespace("polybot");
    let counter = IntCounterVec::new(opts, &["side", "mode", "status"]).unwrap();
    REGISTRY.register(Box::new(counter.clone())).unwrap();
    counter
});

/// Order latency histogram.
static ORDER_LATENCY: LazyLock<Histogram> = LazyLock::new(|| {
    let opts = HistogramOpts::new("polybot_order_latency_seconds", "Order execution latency")
        .buckets(vec![0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]);
    let hist = Histogram::with_opts(opts).unwrap();
    REGISTRY.register(Box::new(hist.clone())).unwrap();
    hist
});

/// Current position count.
static POSITIONS_COUNT: LazyLock<IntGauge> = LazyLock::new(|| {
    let gauge = IntGauge::new("polybot_positions_count", "Current open positions").unwrap();
    REGISTRY.register(Box::new(gauge.clone())).unwrap();
    gauge
});

/// Total P&L gauge.
static PNL_TOTAL: LazyLock<Gauge> = LazyLock::new(|| {
    let gauge = Gauge::new("polybot_pnl_total", "Total portfolio P&L in USD").unwrap();
    REGISTRY.register(Box::new(gauge.clone())).unwrap();
    gauge
});

/// WebSocket reconnection counter.
static WS_RECONNECTIONS: LazyLock<IntCounter> = LazyLock::new(|| {
    let counter = IntCounter::new(
        "polybot_ws_reconnections_total",
        "WebSocket reconnection count",
    )
    .unwrap();
    REGISTRY.register(Box::new(counter.clone())).unwrap();
    counter
});

/// Record an order placement.
pub fn record_order(side: &str, mode: &str, status: &str) {
    ORDERS_TOTAL.with_label_values(&[side, mode, status]).inc();
}

/// Record order latency.
pub fn record_latency(seconds: f64) {
    ORDER_LATENCY.observe(seconds);
}

/// Update position count.
pub fn set_positions_count(count: i64) {
    POSITIONS_COUNT.set(count);
}

/// Update total P&L.
pub fn set_pnl_total(pnl: f64) {
    PNL_TOTAL.set(pnl);
}

/// Record a WebSocket reconnection.
pub fn record_ws_reconnection() {
    WS_RECONNECTIONS.inc();
}

/// Encode all metrics in Prometheus text format.
pub fn encode_metrics() -> String {
    let encoder = TextEncoder::new();
    let metric_families = REGISTRY.gather();
    let mut buffer = Vec::new();
    encoder.encode(&metric_families, &mut buffer).unwrap();
    String::from_utf8(buffer).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_record_order() {
        record_order("Buy", "paper", "Filled");
        // Just verify it doesn't panic
    }

    #[test]
    fn test_record_latency() {
        record_latency(0.123);
    }

    #[test]
    fn test_set_positions_count() {
        set_positions_count(5);
    }

    #[test]
    fn test_encode_metrics_returns_text() {
        record_order("Sell", "live", "Open");
        let output = encode_metrics();
        assert!(output.contains("polybot"));
    }
}
