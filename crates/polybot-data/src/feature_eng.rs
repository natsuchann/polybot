//! Feature engineering functions for microstructure and market signals.
//!
//! Ports the Python `feature_eng.py` module: orderbook imbalance, VPIN,
//! Kyle's lambda, momentum, Garman-Klass volatility, VWAP, spread features,
//! and a combined feature builder.

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tracing::debug;

// ---------------------------------------------------------------------------
// Lightweight input types (avoiding circular dependency with polybot-core)
// ---------------------------------------------------------------------------

/// A trade for feature computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureTrade {
    pub price: f64,
    pub quantity: f64,
    /// `true` = buy, `false` = sell.
    pub is_buy: bool,
}

impl FeatureTrade {
    pub fn from_decimal(price: Decimal, quantity: Decimal, is_buy: bool) -> Self {
        Self {
            price: decimal_to_f64(price),
            quantity: decimal_to_f64(quantity),
            is_buy,
        }
    }
}

/// An orderbook level for feature computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureLevel {
    pub price: f64,
    pub quantity: f64,
}

impl FeatureLevel {
    pub fn from_decimal(price: Decimal, quantity: Decimal) -> Self {
        Self {
            price: decimal_to_f64(price),
            quantity: decimal_to_f64(quantity),
        }
    }
}

/// An OHLC bar for volatility estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OhlcBar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

fn decimal_to_f64(d: Decimal) -> f64 {
    use std::str::FromStr;
    f64::from_str(&d.to_string()).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Orderbook imbalance
// ---------------------------------------------------------------------------

/// Compute orderbook imbalance in `[-1, 1]`.
///
/// Positive values indicate more buying pressure.
pub fn orderbook_imbalance(bids: &[FeatureLevel], asks: &[FeatureLevel], depth: usize) -> f64 {
    let bid_vol: f64 = bids.iter().take(depth).map(|b| b.quantity).sum();
    let ask_vol: f64 = asks.iter().take(depth).map(|a| a.quantity).sum();
    let total = bid_vol + ask_vol;
    if total == 0.0 {
        return 0.0;
    }
    (bid_vol - ask_vol) / total
}

// ---------------------------------------------------------------------------
// VPIN (Volume-synchronised Probability of Informed Trading)
// ---------------------------------------------------------------------------

/// Estimate VPIN from a sequence of trades.
///
/// Trades are partitioned into volume buckets of size `bucket_size`.
/// Within each bucket the absolute buy-sell imbalance is measured.
/// VPIN is the rolling mean of those imbalances.
pub fn vpin(trades: &[FeatureTrade], bucket_size: f64) -> f64 {
    if trades.is_empty() {
        return 0.0;
    }

    let mut buckets: Vec<f64> = Vec::new();
    let mut buy_vol = 0.0_f64;
    let mut sell_vol = 0.0_f64;
    let mut bucket_vol = 0.0_f64;

    for t in trades {
        if t.is_buy {
            buy_vol += t.quantity;
        } else {
            sell_vol += t.quantity;
        }
        bucket_vol += t.quantity;

        if bucket_vol >= bucket_size {
            let imbalance = if bucket_vol > 0.0 {
                (buy_vol - sell_vol).abs() / bucket_vol
            } else {
                0.0
            };
            buckets.push(imbalance);
            buy_vol = 0.0;
            sell_vol = 0.0;
            bucket_vol = 0.0;
        }
    }

    if buckets.is_empty() {
        let total_vol = buy_vol + sell_vol;
        return if total_vol > 0.0 {
            (buy_vol - sell_vol).abs() / total_vol
        } else {
            0.0
        };
    }

    let sum: f64 = buckets.iter().sum();
    sum / buckets.len() as f64
}

// ---------------------------------------------------------------------------
// Kyle's lambda (price-impact coefficient)
// ---------------------------------------------------------------------------

/// Estimate Kyle's lambda via OLS regression of price changes on
/// signed order flow within a trailing `window`.
///
/// Lambda = Cov(dP, OFsigned) / Var(OFsigned)
pub fn kyle_lambda(trades: &[FeatureTrade], window: usize) -> f64 {
    let min_len = window.max(3);
    if trades.len() < min_len {
        return 0.0;
    }

    let start = trades.len().saturating_sub(window);
    let recent = &trades[start..];

    let mut price_changes: Vec<f64> = Vec::with_capacity(recent.len() - 1);
    let mut signed_flow: Vec<f64> = Vec::with_capacity(recent.len() - 1);

    for i in 1..recent.len() {
        let dp = recent[i].price - recent[i - 1].price;
        let sign = if recent[i].is_buy { 1.0 } else { -1.0 };
        let sf = sign * recent[i].quantity;
        price_changes.push(dp);
        signed_flow.push(sf);
    }

    let n = signed_flow.len() as f64;
    if n < 2.0 {
        return 0.0;
    }

    let mean_sf: f64 = signed_flow.iter().sum::<f64>() / n;
    let mean_dp: f64 = price_changes.iter().sum::<f64>() / n;

    let var_sf: f64 = signed_flow
        .iter()
        .map(|&x| (x - mean_sf).powi(2))
        .sum::<f64>()
        / n;

    if var_sf == 0.0 {
        return 0.0;
    }

    let cov: f64 = price_changes
        .iter()
        .zip(signed_flow.iter())
        .map(|(&dp, &sf)| (dp - mean_dp) * (sf - mean_sf))
        .sum::<f64>()
        / n;

    cov / var_sf
}

// ---------------------------------------------------------------------------
// Time-to-expiry features
// ---------------------------------------------------------------------------

/// Compute derived features from the time remaining to expiry.
///
/// Returns tau (years), tau^2, log(tau), 1/tau.
pub fn time_to_expiry_features(expiry_time: DateTime<Utc>) -> HashMap<String, f64> {
    let now = Utc::now();
    let delta_secs = (expiry_time - now).num_seconds() as f64;
    let tau = (delta_secs / (365.25 * 86400.0)).max(1e-8);

    let mut features = HashMap::new();
    features.insert("tau".to_string(), tau);
    features.insert("tau_sq".to_string(), tau * tau);
    features.insert(
        "log_tau".to_string(),
        if tau > 0.0 { tau.ln() } else { -20.0 },
    );
    features.insert(
        "inv_tau".to_string(),
        if tau > 1e-8 { 1.0 / tau } else { 1e8 },
    );
    features
}

// ---------------------------------------------------------------------------
// Momentum
// ---------------------------------------------------------------------------

/// Compute simple return momentum over multiple look-back periods.
///
/// Returns a map like `{"mom_5": 0.02, "mom_10": -0.01, ...}`.
pub fn momentum(prices: &[f64], periods: &[usize]) -> HashMap<String, f64> {
    let mut result = HashMap::new();
    for &p in periods {
        let key = format!("mom_{}", p);
        if prices.len() <= p || prices[prices.len() - p - 1] == 0.0 {
            result.insert(key, 0.0);
        } else {
            let current = prices[prices.len() - 1];
            let past = prices[prices.len() - p - 1];
            result.insert(key, (current - past) / past);
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Garman-Klass volatility
// ---------------------------------------------------------------------------

/// Garman-Klass volatility estimator using OHLC data.
///
/// sigma^2 = 0.5 * (log(H/L))^2 - (2*ln2 - 1) * (log(C/O))^2
pub fn garman_klass_volatility(ohlc: &[OhlcBar]) -> f64 {
    if ohlc.is_empty() {
        return 0.0;
    }

    let mut var_sum = 0.0_f64;
    let mut n = 0_u32;

    for bar in ohlc {
        if bar.low <= 0.0 || bar.open <= 0.0 {
            continue;
        }
        let hl = (bar.high / bar.low).ln();
        let co = (bar.close / bar.open).ln();
        var_sum += 0.5 * hl * hl - (2.0 * 2.0_f64.ln() - 1.0) * co * co;
        n += 1;
    }

    if n == 0 {
        return 0.0;
    }
    (var_sum / n as f64).sqrt()
}

// ---------------------------------------------------------------------------
// VWAP (Volume-Weighted Average Price)
// ---------------------------------------------------------------------------

/// Compute Volume-Weighted Average Price from a sequence of trades.
pub fn vwap(trades: &[FeatureTrade]) -> f64 {
    if trades.is_empty() {
        return 0.0;
    }

    let mut total_pq = 0.0_f64;
    let mut total_q = 0.0_f64;
    for t in trades {
        total_pq += t.price * t.quantity;
        total_q += t.quantity;
    }

    if total_q == 0.0 {
        return 0.0;
    }
    total_pq / total_q
}

// ---------------------------------------------------------------------------
// Spread features
// ---------------------------------------------------------------------------

/// Compute bid-ask spread features.
///
/// Returns: spread_abs, spread_pct, mid_price.
pub fn spread_features(bids: &[FeatureLevel], asks: &[FeatureLevel]) -> HashMap<String, f64> {
    let mut result = HashMap::new();

    if bids.is_empty() || asks.is_empty() {
        result.insert("spread_abs".to_string(), 0.0);
        result.insert("spread_pct".to_string(), 0.0);
        result.insert("mid_price".to_string(), 0.0);
        return result;
    }

    let best_bid = bids[0].price;
    let best_ask = asks[0].price;
    let spread_abs = best_ask - best_bid;
    let mid = (best_bid + best_ask) / 2.0;
    let spread_pct = if mid > 0.0 { spread_abs / mid } else { 0.0 };

    result.insert("spread_abs".to_string(), spread_abs);
    result.insert("spread_pct".to_string(), spread_pct);
    result.insert("mid_price".to_string(), mid);
    result
}

// ---------------------------------------------------------------------------
// Volatility features (rolling std of returns)
// ---------------------------------------------------------------------------

/// Compute rolling volatility (standard deviation of returns) over
/// multiple look-back windows.
pub fn volatility_features(prices: &[f64], windows: &[usize]) -> HashMap<String, f64> {
    let mut result = HashMap::new();

    if prices.len() < 2 {
        for &w in windows {
            result.insert(format!("vol_{}", w), 0.0);
        }
        return result;
    }

    // Compute log returns (or simple returns for non-positive prices)
    let all_positive = prices.iter().all(|&p| p > 0.0);
    let returns: Vec<f64> = if all_positive {
        prices.windows(2).map(|w| (w[1] / w[0]).ln()).collect()
    } else {
        prices
            .windows(2)
            .map(|w| (w[1] - w[0]) / (w[0] + 1e-10))
            .collect()
    };

    for &w in windows {
        let key = format!("vol_{}", w);
        if returns.len() < w {
            result.insert(key, 0.0);
        } else {
            let slice = &returns[returns.len() - w..];
            let mean: f64 = slice.iter().sum::<f64>() / w as f64;
            let var: f64 =
                slice.iter().map(|&r| (r - mean).powi(2)).sum::<f64>() / (w as f64 - 1.0);
            result.insert(key, var.sqrt());
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Feature builder — combines all features into a single vector
// ---------------------------------------------------------------------------

/// Build a complete feature vector from raw market data.
///
/// Combines orderbook imbalance, VPIN, Kyle's lambda, spread features,
/// momentum, volatility, VWAP, and time-to-expiry into a single map.
pub fn build_feature_vector(
    trades: &[FeatureTrade],
    bids: &[FeatureLevel],
    asks: &[FeatureLevel],
    prices: &[f64],
    expiry_time: Option<DateTime<Utc>>,
) -> HashMap<String, f64> {
    let mut features = HashMap::new();

    // Orderbook features
    features.insert("obi".to_string(), orderbook_imbalance(bids, asks, 5));
    features.extend(spread_features(bids, asks));

    // Trade-based features
    features.insert("vpin".to_string(), vpin(trades, 1000.0));
    features.insert("kyle_lambda".to_string(), kyle_lambda(trades, 50));
    features.insert("vwap".to_string(), vwap(trades));

    // Price-based features
    features.extend(momentum(prices, &[5, 10, 20]));
    features.extend(volatility_features(prices, &[5, 10, 20]));

    // Time features
    if let Some(expiry) = expiry_time {
        features.extend(time_to_expiry_features(expiry));
    }

    debug!(count = features.len(), "feature_eng.build_feature_vector");
    features
}

// ---------------------------------------------------------------------------
// Book exhaustion rate
// ---------------------------------------------------------------------------

/// Book exhaustion rate -- adverse selection from equilibrium perspective.
/// Measures how fast one side of the book is consumed relative to the other.
///
/// Compares cumulative depth on bids vs asks up to `depth` levels.
/// Returns a value in `[-1, 1]`: positive means asks are exhausted faster
/// (buy pressure), negative means bids are exhausted faster (sell pressure).
pub fn book_exhaustion_rate(bids: &[(f64, f64)], asks: &[(f64, f64)], depth: usize) -> f64 {
    let bid_depth: f64 = bids.iter().take(depth).map(|(_, qty)| qty).sum();
    let ask_depth: f64 = asks.iter().take(depth).map(|(_, qty)| qty).sum();
    let total = bid_depth + ask_depth;
    if total == 0.0 {
        return 0.0;
    }
    // Higher ratio = bids deeper = asks being exhausted = buy pressure
    (bid_depth - ask_depth) / total
}

// ---------------------------------------------------------------------------
// Trade clustering
// ---------------------------------------------------------------------------

/// Trade clustering -- temporal cluster detection in timestamps.
/// Returns a score `[0, 1]` indicating how clustered recent trades are.
///
/// Uses the coefficient of variation of inter-arrival times within `window`.
/// A score near 1.0 means trades are highly clustered (bursty);
/// a score near 0.0 means trades are evenly spaced.
pub fn trade_clustering(timestamps: &[f64], window: f64) -> f64 {
    if timestamps.len() < 3 {
        return 0.0;
    }

    // Filter to timestamps within window of the last timestamp
    let last = timestamps[timestamps.len() - 1];
    let cutoff = last - window;
    let recent: Vec<f64> = timestamps
        .iter()
        .copied()
        .filter(|&t| t >= cutoff)
        .collect();

    if recent.len() < 3 {
        return 0.0;
    }

    // Compute inter-arrival times
    let mut deltas: Vec<f64> = Vec::with_capacity(recent.len() - 1);
    for i in 1..recent.len() {
        deltas.push((recent[i] - recent[i - 1]).max(0.0));
    }

    let n = deltas.len() as f64;
    let mean: f64 = deltas.iter().sum::<f64>() / n;
    if mean <= 0.0 {
        return 1.0; // all at same timestamp => maximally clustered
    }

    let std_dev = (deltas.iter().map(|&d| (d - mean).powi(2)).sum::<f64>() / n).sqrt();
    let cv = std_dev / mean;

    // Normalize: CV of exponential distribution = 1.0 (random arrivals)
    // CV > 1 => clustered, CV < 1 => regular
    // Map to [0, 1] using sigmoid-like transform
    let score = 1.0 - 1.0 / (1.0 + cv);
    score.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Liquidity withdrawal score
// ---------------------------------------------------------------------------

/// Liquidity withdrawal score -- spread widening without trades.
/// Higher score = more liquidity withdrawal = potential adverse selection.
///
/// Compares spread changes against trade activity. Spread widening
/// during low trading activity suggests market makers are pulling quotes.
pub fn liquidity_withdrawal_score(spreads: &[f64], trade_counts: &[u64]) -> f64 {
    if spreads.len() < 2 || spreads.len() != trade_counts.len() {
        return 0.0;
    }

    let mut withdrawal_signals = 0.0_f64;
    let mut total_periods = 0.0_f64;

    for i in 1..spreads.len() {
        let spread_change = spreads[i] - spreads[i - 1];
        let trades = trade_counts[i];

        // Spread widened with few or no trades => liquidity withdrawal
        if spread_change > 0.0 && trades <= 1 {
            withdrawal_signals += 1.0;
        }
        total_periods += 1.0;
    }

    if total_periods == 0.0 {
        return 0.0;
    }

    (withdrawal_signals / total_periods).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Flow imbalance ratio
// ---------------------------------------------------------------------------

/// Flow imbalance ratio -- buy volume / (buy + sell volume).
/// Returns 0.5 for balanced flow, >0.5 for buy pressure, <0.5 for sell pressure.
pub fn flow_imbalance_ratio(buy_volume: f64, sell_volume: f64) -> f64 {
    let total = buy_volume + sell_volume;
    if total <= 0.0 {
        return 0.5;
    }
    buy_volume / total
}

// ---------------------------------------------------------------------------
// Large trade ratio
// ---------------------------------------------------------------------------

/// Large trade ratio -- proportion of volume from large trades.
/// Indicates institutional or informed trading activity.
///
/// `threshold_percentile` should be in `[0, 1]` (e.g. 0.9 for 90th percentile).
pub fn large_trade_ratio(trade_sizes: &[f64], threshold_percentile: f64) -> f64 {
    if trade_sizes.is_empty() {
        return 0.0;
    }

    let mut sorted = trade_sizes.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let idx = ((sorted.len() as f64 * threshold_percentile).ceil() as usize)
        .min(sorted.len())
        .saturating_sub(1);
    let threshold = sorted[idx];

    let total_volume: f64 = trade_sizes.iter().sum();
    if total_volume <= 0.0 {
        return 0.0;
    }

    let large_volume: f64 = trade_sizes.iter().filter(|&&s| s >= threshold).sum();
    large_volume / total_volume
}

// ---------------------------------------------------------------------------
// Wavelet decomposition (Haar) for time-series denoising
// ---------------------------------------------------------------------------

/// Haar wavelet decomposition for time-series denoising.
///
/// Decomposes the input signal into approximation (low-frequency trend)
/// and detail (high-frequency noise) coefficients at the specified level.
///
/// The denoised signal keeps the approximation coefficients and thresholds
/// the detail coefficients using universal thresholding (Donoho & Johnstone).
///
/// # Arguments
/// * `signal` - Input time series (must have length that is a power of 2,
///   or will be zero-padded to the next power of 2)
/// * `levels` - Number of decomposition levels (default 3)
///
/// Returns the denoised signal trimmed to original length.
pub fn wavelet_denoise(signal: &[f64], levels: usize) -> Vec<f64> {
    if signal.is_empty() {
        return Vec::new();
    }
    if signal.len() == 1 {
        return signal.to_vec();
    }

    let orig_len = signal.len();
    let levels = levels.max(1);

    // Zero-pad to next power of 2
    let padded_len = orig_len.next_power_of_two();
    let mut data: Vec<f64> = signal.to_vec();
    data.resize(padded_len, *signal.last().unwrap_or(&0.0));

    let n = data.len();
    let max_levels = (n as f64).log2() as usize;
    let levels = levels.min(max_levels);

    // Forward Haar wavelet transform
    // After transform, data is laid out as:
    //   [approx_at_coarsest | detail_at_coarsest | ... | detail_at_finest]
    let mut temp = vec![0.0_f64; n];
    let mut current_len = n;
    for _ in 0..levels {
        let half = current_len / 2;
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        for j in 0..half {
            temp[j] = (data[2 * j] + data[2 * j + 1]) * inv_sqrt2; // approx
            temp[half + j] = (data[2 * j] - data[2 * j + 1]) * inv_sqrt2; // detail
        }
        data[..current_len].copy_from_slice(&temp[..current_len]);
        current_len = half;
    }

    // Estimate noise sigma from finest-level detail coefficients using MAD/0.6745
    let finest_start = n / 2;
    let finest_end = n;
    let finest_details: Vec<f64> = data[finest_start..finest_end]
        .iter()
        .map(|&d| d.abs())
        .collect();

    let sigma = if finest_details.is_empty() {
        0.0
    } else {
        let mut sorted = finest_details;
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if sorted.len().is_multiple_of(2) {
            (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
        } else {
            sorted[sorted.len() / 2]
        };
        median / 0.6745
    };

    // Universal threshold: sigma * sqrt(2 * ln(n))
    let threshold = if n > 1 {
        sigma * (2.0 * (n as f64).ln()).sqrt()
    } else {
        0.0
    };

    // Soft thresholding of all detail coefficients
    // Detail coefficients are at indices [current_len .. n] after all levels
    // After `levels` decomposition steps, approx coeffs are in [0..current_len]
    // and all detail coeffs are in [current_len..n]
    for d in data[current_len..n].iter_mut() {
        let abs_d = d.abs();
        if abs_d <= threshold {
            *d = 0.0;
        } else {
            *d = d.signum() * (abs_d - threshold);
        }
    }

    // Inverse Haar wavelet transform
    let mut step_len = current_len;
    for _ in 0..levels {
        let full_len = step_len * 2;
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        for j in 0..step_len {
            temp[2 * j] = (data[j] + data[step_len + j]) * inv_sqrt2;
            temp[2 * j + 1] = (data[j] - data[step_len + j]) * inv_sqrt2;
        }
        data[..full_len].copy_from_slice(&temp[..full_len]);
        step_len = full_len;
    }

    data.truncate(orig_len);
    data
}

/// Extract trend from a price series using wavelet decomposition.
/// Returns the smooth (denoised) version of the price series.
pub fn wavelet_trend(prices: &[f64]) -> Vec<f64> {
    wavelet_denoise(prices, 3)
}

/// Compute wavelet energy ratio -- proportion of energy in detail coefficients.
/// Higher ratio = more noise/volatility in the signal.
/// Returns a value in [0, 1].
pub fn wavelet_energy_ratio(signal: &[f64], levels: usize) -> f64 {
    if signal.len() < 2 {
        return 0.0;
    }

    let levels = levels.max(1);

    // Zero-pad to next power of 2
    let padded_len = signal.len().next_power_of_two();
    let mut data: Vec<f64> = signal.to_vec();
    data.resize(padded_len, *signal.last().unwrap_or(&0.0));

    let n = data.len();
    let max_levels = (n as f64).log2() as usize;
    let levels = levels.min(max_levels);

    // Forward Haar wavelet transform
    let mut temp = vec![0.0_f64; n];
    let mut current_len = n;
    for _ in 0..levels {
        let half = current_len / 2;
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        for j in 0..half {
            temp[j] = (data[2 * j] + data[2 * j + 1]) * inv_sqrt2;
            temp[half + j] = (data[2 * j] - data[2 * j + 1]) * inv_sqrt2;
        }
        data[..current_len].copy_from_slice(&temp[..current_len]);
        current_len = half;
    }

    // Total energy
    let total_energy: f64 = data.iter().map(|&x| x * x).sum();
    if total_energy <= 0.0 {
        return 0.0;
    }

    // Detail energy = everything except the approximation coefficients
    let detail_energy: f64 = data[current_len..n].iter().map(|&x| x * x).sum();

    (detail_energy / total_energy).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Transfer entropy for cross-market information flow
// ---------------------------------------------------------------------------

/// Compute transfer entropy from series X to series Y.
///
/// Transfer entropy TE(X->Y) measures how much knowing the past of X
/// reduces uncertainty about the future of Y, beyond what Y's own past
/// provides. It's asymmetric: TE(X->Y) != TE(Y->X).
///
/// Uses a binned/discretized estimator for computational efficiency.
///
/// # Arguments
/// * `x` - Source time series
/// * `y` - Target time series (same length as x)
/// * `lag` - Number of time steps to look back (default 1)
/// * `n_bins` - Number of bins for discretization (default 3: down/flat/up)
///
/// Returns TE(X->Y) in nats. Higher values indicate stronger information flow.
pub fn transfer_entropy(x: &[f64], y: &[f64], lag: usize, n_bins: usize) -> f64 {
    if x.len() != y.len() || x.len() < lag + 2 || n_bins == 0 || lag == 0 {
        return 0.0;
    }

    let n_bins = n_bins.max(2);

    // Discretize: convert to returns and bin them
    let x_returns: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let y_returns: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();

    let x_binned = discretize(&x_returns, n_bins);
    let y_binned = discretize(&y_returns, n_bins);

    let len = x_binned.len().min(y_binned.len());
    if len <= lag {
        return 0.0;
    }

    // Count joint occurrences of (y_t, y_{t-lag}, x_{t-lag})
    // and marginal counts for conditional probabilities
    let mut count_yyx: HashMap<(usize, usize, usize), f64> = HashMap::new();
    let mut count_yy: HashMap<(usize, usize), f64> = HashMap::new();
    let mut count_yx: HashMap<(usize, usize, usize), f64> = HashMap::new(); // (y_past, x_past, y_now) -- same as yyx but re-keyed
    let total = (len - lag) as f64;

    for t in lag..len {
        let y_now = y_binned[t];
        let y_past = y_binned[t - lag];
        let x_past = x_binned[t - lag];

        *count_yyx.entry((y_now, y_past, x_past)).or_insert(0.0) += 1.0;
        *count_yy.entry((y_now, y_past)).or_insert(0.0) += 1.0;
        *count_yx.entry((y_now, y_past, x_past)).or_insert(0.0) += 1.0;
    }

    // Also need marginal counts: p(y_past, x_past) and p(y_past)
    let mut count_past_yx: HashMap<(usize, usize), f64> = HashMap::new();
    let mut count_past_y: HashMap<usize, f64> = HashMap::new();

    for t in lag..len {
        let y_past = y_binned[t - lag];
        let x_past = x_binned[t - lag];
        *count_past_yx.entry((y_past, x_past)).or_insert(0.0) += 1.0;
        *count_past_y.entry(y_past).or_insert(0.0) += 1.0;
    }

    // TE = sum p(y_t, y_{t-1}, x_{t-1}) * ln[ p(y_t | y_{t-1}, x_{t-1}) / p(y_t | y_{t-1}) ]
    //    = sum p(y_t, y_{t-1}, x_{t-1}) * ln[ p(y_t, y_{t-1}, x_{t-1}) * p(y_{t-1}) /
    //                                          (p(y_{t-1}, x_{t-1}) * p(y_t, y_{t-1})) ]
    let mut te = 0.0_f64;
    for (&(y_now, y_past, x_past), &count_joint) in &count_yyx {
        let p_joint = count_joint / total;
        let p_past_yx = count_past_yx.get(&(y_past, x_past)).copied().unwrap_or(0.0);
        let p_past_y = count_past_y.get(&y_past).copied().unwrap_or(0.0);
        let p_yy = count_yy.get(&(y_now, y_past)).copied().unwrap_or(0.0);

        if p_past_yx > 0.0 && p_past_y > 0.0 && p_yy > 0.0 {
            // p(y_t | y_{t-1}, x_{t-1}) = count(y_t, y_{t-1}, x_{t-1}) / count(y_{t-1}, x_{t-1})
            let p_cond_full = count_joint / p_past_yx;
            // p(y_t | y_{t-1}) = count(y_t, y_{t-1}) / count(y_{t-1})
            let p_cond_marginal = p_yy / p_past_y;

            if p_cond_full > 0.0 && p_cond_marginal > 0.0 {
                te += p_joint * (p_cond_full / p_cond_marginal).ln();
            }
        }
    }

    te.max(0.0)
}

/// Discretize a continuous series into `n_bins` equal-width bins.
fn discretize(values: &[f64], n_bins: usize) -> Vec<usize> {
    if values.is_empty() || n_bins == 0 {
        return Vec::new();
    }

    let min_val = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let range = max_val - min_val;
    if range <= 0.0 {
        return vec![0; values.len()];
    }

    values
        .iter()
        .map(|&v| {
            let normalized = (v - min_val) / range; // [0, 1]
            let bin = (normalized * n_bins as f64) as usize;
            bin.min(n_bins - 1) // clamp to valid range
        })
        .collect()
}

/// Net transfer entropy between two series.
/// NTE = TE(X->Y) - TE(Y->X)
/// Positive means X leads Y, negative means Y leads X.
pub fn net_transfer_entropy(x: &[f64], y: &[f64], lag: usize, n_bins: usize) -> f64 {
    let te_xy = transfer_entropy(x, y, lag, n_bins);
    let te_yx = transfer_entropy(y, x, lag, n_bins);
    te_xy - te_yx
}

/// Detect information flow direction between markets.
/// Returns (leader_is_x: bool, strength: f64) where strength is |NTE|.
pub fn detect_info_flow(x: &[f64], y: &[f64], lag: usize) -> (bool, f64) {
    let nte = net_transfer_entropy(x, y, lag, 3);
    (nte >= 0.0, nte.abs())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trade(price: f64, qty: f64, is_buy: bool) -> FeatureTrade {
        FeatureTrade {
            price,
            quantity: qty,
            is_buy,
        }
    }

    fn make_level(price: f64, qty: f64) -> FeatureLevel {
        FeatureLevel {
            price,
            quantity: qty,
        }
    }

    // ======================================================================
    // Orderbook imbalance
    // ======================================================================

    #[test]
    fn test_obi_balanced() {
        let bids = vec![make_level(0.55, 100.0), make_level(0.54, 50.0)];
        let asks = vec![make_level(0.56, 100.0), make_level(0.57, 50.0)];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb).abs() < 1e-9);
    }

    #[test]
    fn test_obi_all_bids() {
        let bids = vec![make_level(0.55, 100.0)];
        let asks: Vec<FeatureLevel> = vec![];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_obi_all_asks() {
        let bids: Vec<FeatureLevel> = vec![];
        let asks = vec![make_level(0.56, 200.0)];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn test_obi_empty() {
        let imb = orderbook_imbalance(&[], &[], 5);
        assert!((imb).abs() < 1e-9);
    }

    #[test]
    fn test_obi_depth_limits() {
        let bids = vec![
            make_level(0.55, 100.0),
            make_level(0.54, 100.0),
            make_level(0.53, 100.0),
        ];
        let asks = vec![make_level(0.56, 100.0)];
        // depth = 1 => only first level
        let imb = orderbook_imbalance(&bids, &asks, 1);
        assert!((imb).abs() < 1e-9); // 100 vs 100
    }

    // ======================================================================
    // VPIN
    // ======================================================================

    #[test]
    fn test_vpin_empty() {
        assert!((vpin(&[], 1000.0)).abs() < 1e-9);
    }

    #[test]
    fn test_vpin_all_buys() {
        let trades = vec![make_trade(0.5, 500.0, true), make_trade(0.5, 500.0, true)];
        let v = vpin(&trades, 1000.0);
        assert!((v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_vpin_balanced_flow() {
        let trades = vec![make_trade(0.5, 500.0, true), make_trade(0.5, 500.0, false)];
        let v = vpin(&trades, 1000.0);
        assert!((v).abs() < 1e-9);
    }

    #[test]
    fn test_vpin_partial_bucket() {
        let trades = vec![make_trade(0.5, 300.0, true)];
        let v = vpin(&trades, 1000.0);
        assert!((v - 1.0).abs() < 1e-9); // all buy, partial bucket
    }

    #[test]
    fn test_vpin_multiple_buckets() {
        let trades = vec![
            make_trade(0.5, 1000.0, true),
            make_trade(0.5, 500.0, true),
            make_trade(0.5, 500.0, false),
        ];
        let v = vpin(&trades, 1000.0);
        // Bucket 1: all buy => imb = 1.0
        // Bucket 2: 500 buy + 500 sell => imb = 0.0
        // Mean = 0.5
        assert!((v - 0.5).abs() < 1e-9);
    }

    // ======================================================================
    // Kyle's lambda
    // ======================================================================

    #[test]
    fn test_kyle_lambda_insufficient_trades() {
        let trades = vec![make_trade(0.5, 100.0, true)];
        assert!((kyle_lambda(&trades, 50)).abs() < 1e-9);
    }

    #[test]
    fn test_kyle_lambda_no_flow_variance() {
        // All same direction + quantity => no variance in signed flow
        let trades: Vec<FeatureTrade> = (0..10)
            .map(|i| make_trade(0.5 + i as f64 * 0.01, 100.0, true))
            .collect();
        let lam = kyle_lambda(&trades, 10);
        assert!((lam).abs() < 1e-9);
    }

    #[test]
    fn test_kyle_lambda_with_impact() {
        // Build a sequence where buys push price up, sells push it down
        // This should give a positive or negative lambda (non-zero)
        let mut trades = Vec::new();
        for i in 0..20 {
            let is_buy = i % 2 == 0;
            // price follows signed flow: rises on buys, falls on sells
            let price = 0.50
                + if is_buy {
                    0.01 * (i as f64 + 1.0)
                } else {
                    -0.005 * i as f64
                };
            let qty = 100.0 + (i as f64) * 10.0;
            trades.push(make_trade(price, qty, is_buy));
        }
        let lam = kyle_lambda(&trades, 20);
        // Just check it computes without panicking and returns a finite value
        assert!(lam.is_finite(), "expected finite lambda, got {}", lam);
    }

    // ======================================================================
    // Momentum
    // ======================================================================

    #[test]
    fn test_momentum_basic() {
        let prices: Vec<f64> = (0..25).map(|i| 100.0 + i as f64).collect();
        let mom = momentum(&prices, &[5, 10, 20]);
        assert!(mom["mom_5"] > 0.0);
        assert!(mom["mom_10"] > 0.0);
        assert!(mom["mom_20"] > 0.0);
    }

    #[test]
    fn test_momentum_insufficient_data() {
        let prices = vec![100.0, 101.0];
        let mom = momentum(&prices, &[5, 10]);
        assert!((mom["mom_5"]).abs() < 1e-9);
        assert!((mom["mom_10"]).abs() < 1e-9);
    }

    #[test]
    fn test_momentum_flat_prices() {
        let prices = vec![100.0; 30];
        let mom = momentum(&prices, &[5, 10, 20]);
        assert!((mom["mom_5"]).abs() < 1e-9);
        assert!((mom["mom_10"]).abs() < 1e-9);
        assert!((mom["mom_20"]).abs() < 1e-9);
    }

    #[test]
    fn test_momentum_zero_past_price() {
        let mut prices = vec![0.0; 10];
        prices.push(100.0);
        let mom = momentum(&prices, &[5]);
        assert!((mom["mom_5"]).abs() < 1e-9);
    }

    // ======================================================================
    // Garman-Klass volatility
    // ======================================================================

    #[test]
    fn test_gk_empty() {
        assert!((garman_klass_volatility(&[])).abs() < 1e-9);
    }

    #[test]
    fn test_gk_flat_bars() {
        let bars = vec![OhlcBar {
            open: 100.0,
            high: 100.0,
            low: 100.0,
            close: 100.0,
            volume: 0.0,
        }];
        let vol = garman_klass_volatility(&bars);
        assert!((vol).abs() < 1e-9);
    }

    #[test]
    fn test_gk_volatile_bars() {
        let bars = vec![
            OhlcBar {
                open: 100.0,
                high: 110.0,
                low: 90.0,
                close: 105.0,
                volume: 1000.0,
            },
            OhlcBar {
                open: 105.0,
                high: 115.0,
                low: 95.0,
                close: 100.0,
                volume: 1000.0,
            },
        ];
        let vol = garman_klass_volatility(&bars);
        assert!(vol > 0.0, "expected positive volatility, got {}", vol);
    }

    #[test]
    fn test_gk_skips_invalid_bars() {
        let bars = vec![
            OhlcBar {
                open: 0.0,
                high: 10.0,
                low: 0.0,
                close: 5.0,
                volume: 100.0,
            }, // invalid (open=0)
            OhlcBar {
                open: 100.0,
                high: 110.0,
                low: 90.0,
                close: 105.0,
                volume: 100.0,
            },
        ];
        let vol = garman_klass_volatility(&bars);
        assert!(vol > 0.0);
    }

    // ======================================================================
    // VWAP
    // ======================================================================

    #[test]
    fn test_vwap_empty() {
        assert!((vwap(&[])).abs() < 1e-9);
    }

    #[test]
    fn test_vwap_single_trade() {
        let trades = vec![make_trade(0.65, 100.0, true)];
        assert!((vwap(&trades) - 0.65).abs() < 1e-9);
    }

    #[test]
    fn test_vwap_weighted() {
        let trades = vec![
            make_trade(0.60, 100.0, true),
            make_trade(0.70, 300.0, false),
        ];
        // VWAP = (0.60 * 100 + 0.70 * 300) / 400 = (60 + 210) / 400 = 0.675
        let v = vwap(&trades);
        assert!((v - 0.675).abs() < 1e-9);
    }

    #[test]
    fn test_vwap_zero_quantity() {
        let trades = vec![make_trade(0.50, 0.0, true)];
        assert!((vwap(&trades)).abs() < 1e-9);
    }

    // ======================================================================
    // Spread features
    // ======================================================================

    #[test]
    fn test_spread_features_basic() {
        let bids = vec![make_level(0.55, 100.0)];
        let asks = vec![make_level(0.57, 100.0)];
        let sf = spread_features(&bids, &asks);
        assert!((sf["spread_abs"] - 0.02).abs() < 1e-9);
        assert!((sf["mid_price"] - 0.56).abs() < 1e-9);
        let expected_pct = 0.02 / 0.56;
        assert!((sf["spread_pct"] - expected_pct).abs() < 1e-6);
    }

    #[test]
    fn test_spread_features_empty_bids() {
        let sf = spread_features(&[], &[make_level(0.55, 100.0)]);
        assert!((sf["spread_abs"]).abs() < 1e-9);
        assert!((sf["spread_pct"]).abs() < 1e-9);
        assert!((sf["mid_price"]).abs() < 1e-9);
    }

    #[test]
    fn test_spread_features_empty_asks() {
        let sf = spread_features(&[make_level(0.55, 100.0)], &[]);
        assert!((sf["spread_abs"]).abs() < 1e-9);
    }

    // ======================================================================
    // Volatility features
    // ======================================================================

    #[test]
    fn test_volatility_features_insufficient_data() {
        let vf = volatility_features(&[100.0], &[5, 10]);
        assert!((vf["vol_5"]).abs() < 1e-9);
        assert!((vf["vol_10"]).abs() < 1e-9);
    }

    #[test]
    fn test_volatility_features_flat_prices() {
        let prices = vec![100.0; 30];
        let vf = volatility_features(&prices, &[5, 10]);
        assert!((vf["vol_5"]).abs() < 1e-9);
        assert!((vf["vol_10"]).abs() < 1e-9);
    }

    #[test]
    fn test_volatility_features_trending() {
        let prices: Vec<f64> = (0..30).map(|i| 100.0 + i as f64 * 0.5).collect();
        let vf = volatility_features(&prices, &[5, 10]);
        // Trending => some vol
        assert!(vf["vol_5"] >= 0.0);
        assert!(vf["vol_10"] >= 0.0);
    }

    #[test]
    fn test_volatility_features_volatile() {
        let prices: Vec<f64> = (0..30)
            .map(|i| 100.0 + if i % 2 == 0 { 5.0 } else { -5.0 })
            .collect();
        let vf = volatility_features(&prices, &[5]);
        assert!(vf["vol_5"] > 0.0);
    }

    // ======================================================================
    // Build feature vector
    // ======================================================================

    #[test]
    fn test_build_feature_vector_basic() {
        let trades = vec![
            make_trade(0.50, 100.0, true),
            make_trade(0.52, 200.0, false),
            make_trade(0.51, 150.0, true),
        ];
        let bids = vec![make_level(0.50, 100.0)];
        let asks = vec![make_level(0.52, 100.0)];
        let prices: Vec<f64> = (0..30).map(|i| 0.5 + i as f64 * 0.001).collect();

        let features = build_feature_vector(&trades, &bids, &asks, &prices, None);

        assert!(features.contains_key("obi"));
        assert!(features.contains_key("vpin"));
        assert!(features.contains_key("kyle_lambda"));
        assert!(features.contains_key("vwap"));
        assert!(features.contains_key("spread_abs"));
        assert!(features.contains_key("spread_pct"));
        assert!(features.contains_key("mid_price"));
        assert!(features.contains_key("mom_5"));
        assert!(features.contains_key("mom_10"));
        assert!(features.contains_key("mom_20"));
        assert!(features.contains_key("vol_5"));
        assert!(features.contains_key("vol_10"));
        assert!(features.contains_key("vol_20"));
        // No tau without expiry
        assert!(!features.contains_key("tau"));
    }

    #[test]
    fn test_build_feature_vector_with_expiry() {
        let trades = vec![make_trade(0.50, 100.0, true)];
        let bids = vec![make_level(0.50, 100.0)];
        let asks = vec![make_level(0.52, 100.0)];
        let prices = vec![0.5; 5];
        let expiry = Utc::now() + chrono::Duration::days(30);

        let features = build_feature_vector(&trades, &bids, &asks, &prices, Some(expiry));
        assert!(features.contains_key("tau"));
        assert!(features.contains_key("tau_sq"));
        assert!(features.contains_key("log_tau"));
        assert!(features.contains_key("inv_tau"));
        assert!(features["tau"] > 0.0);
    }

    #[test]
    fn test_build_feature_vector_empty() {
        let features = build_feature_vector(&[], &[], &[], &[], None);
        assert!(features.contains_key("obi"));
        assert_eq!(features["obi"], 0.0);
        assert_eq!(features["vpin"], 0.0);
        assert_eq!(features["vwap"], 0.0);
    }

    // ======================================================================
    // FeatureTrade / FeatureLevel conversions
    // ======================================================================

    #[test]
    fn test_feature_trade_from_decimal() {
        use rust_decimal_macros::dec;
        let t = FeatureTrade::from_decimal(dec!(0.65), dec!(100), true);
        assert!((t.price - 0.65).abs() < 1e-9);
        assert!((t.quantity - 100.0).abs() < 1e-9);
        assert!(t.is_buy);
    }

    #[test]
    fn test_feature_level_from_decimal() {
        use rust_decimal_macros::dec;
        let l = FeatureLevel::from_decimal(dec!(0.55), dec!(200));
        assert!((l.price - 0.55).abs() < 1e-9);
        assert!((l.quantity - 200.0).abs() < 1e-9);
    }

    // ======================================================================
    // Time-to-expiry
    // ======================================================================

    #[test]
    fn test_time_to_expiry_future() {
        let expiry = Utc::now() + chrono::Duration::days(365);
        let features = time_to_expiry_features(expiry);
        assert!(features["tau"] > 0.9); // roughly 1 year
        assert!(features["tau"] < 1.1);
        assert!(features["tau_sq"] > 0.0);
        assert!(features["inv_tau"] > 0.0);
    }

    #[test]
    fn test_time_to_expiry_past() {
        let expiry = Utc::now() - chrono::Duration::days(1);
        let features = time_to_expiry_features(expiry);
        // Clamped to 1e-8
        assert!(features["tau"] >= 1e-8);
    }

    // ======================================================================
    // Book exhaustion rate
    // ======================================================================

    #[test]
    fn test_book_exhaustion_balanced() {
        let bids = vec![(0.50, 100.0), (0.49, 50.0)];
        let asks = vec![(0.51, 100.0), (0.52, 50.0)];
        let rate = book_exhaustion_rate(&bids, &asks, 5);
        assert!(rate.abs() < 1e-9, "balanced book => zero exhaustion rate");
    }

    #[test]
    fn test_book_exhaustion_buy_pressure() {
        let bids = vec![(0.50, 200.0)];
        let asks = vec![(0.51, 50.0)];
        let rate = book_exhaustion_rate(&bids, &asks, 5);
        assert!(rate > 0.0, "more bids => positive (buy pressure)");
    }

    #[test]
    fn test_book_exhaustion_empty() {
        let rate = book_exhaustion_rate(&[], &[], 5);
        assert!(rate.abs() < 1e-9);
    }

    // ======================================================================
    // Trade clustering
    // ======================================================================

    #[test]
    fn test_trade_clustering_insufficient_data() {
        let score = trade_clustering(&[1.0, 2.0], 10.0);
        assert!(score.abs() < 1e-9, "too few timestamps => 0");
    }

    #[test]
    fn test_trade_clustering_evenly_spaced() {
        // Evenly spaced => low clustering
        let ts: Vec<f64> = (0..20).map(|i| i as f64 * 1.0).collect();
        let score = trade_clustering(&ts, 100.0);
        assert!(
            score < 0.5,
            "evenly spaced => low clustering, got {}",
            score
        );
    }

    #[test]
    fn test_trade_clustering_bursty() {
        // Clustered: many at same time, then a gap, then many more
        let mut ts: Vec<f64> = (0..10).map(|i| i as f64 * 0.01).collect();
        ts.extend((0..10).map(|i| 10.0 + i as f64 * 0.01));
        let score = trade_clustering(&ts, 100.0);
        assert!(
            score > 0.3,
            "bursty trades => high clustering, got {}",
            score
        );
    }

    // ======================================================================
    // Liquidity withdrawal score
    // ======================================================================

    #[test]
    fn test_liquidity_withdrawal_no_withdrawal() {
        let spreads = vec![0.02, 0.02, 0.02, 0.02];
        let trades = vec![10, 15, 12, 8];
        let score = liquidity_withdrawal_score(&spreads, &trades);
        assert!(score.abs() < 1e-9, "stable spread => no withdrawal");
    }

    #[test]
    fn test_liquidity_withdrawal_detected() {
        let spreads = vec![0.02, 0.04, 0.06, 0.08];
        let trades = vec![5, 0, 1, 0];
        let score = liquidity_withdrawal_score(&spreads, &trades);
        assert!(
            score > 0.5,
            "widening spread + no trades => withdrawal, got {}",
            score
        );
    }

    #[test]
    fn test_liquidity_withdrawal_mismatched_lengths() {
        let score = liquidity_withdrawal_score(&[0.02, 0.03], &[1]);
        assert!(score.abs() < 1e-9, "mismatched lengths => 0");
    }

    // ======================================================================
    // Flow imbalance ratio
    // ======================================================================

    #[test]
    fn test_flow_imbalance_balanced() {
        let ratio = flow_imbalance_ratio(100.0, 100.0);
        assert!((ratio - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_flow_imbalance_all_buys() {
        let ratio = flow_imbalance_ratio(100.0, 0.0);
        assert!((ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_flow_imbalance_all_sells() {
        let ratio = flow_imbalance_ratio(0.0, 100.0);
        assert!(ratio.abs() < 1e-9);
    }

    #[test]
    fn test_flow_imbalance_zero_volume() {
        let ratio = flow_imbalance_ratio(0.0, 0.0);
        assert!((ratio - 0.5).abs() < 1e-9, "zero volume => 0.5");
    }

    // ======================================================================
    // Large trade ratio
    // ======================================================================

    #[test]
    fn test_large_trade_ratio_empty() {
        let ratio = large_trade_ratio(&[], 0.9);
        assert!(ratio.abs() < 1e-9);
    }

    #[test]
    fn test_large_trade_ratio_uniform() {
        let sizes = vec![10.0, 10.0, 10.0, 10.0, 10.0];
        let ratio = large_trade_ratio(&sizes, 0.9);
        // All same size, so all are >= threshold => 1.0
        assert!((ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_large_trade_ratio_skewed() {
        let sizes = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0];
        let ratio = large_trade_ratio(&sizes, 0.9);
        // 90th percentile threshold = 100.0, large volume = 100, total = 109
        assert!(
            ratio > 0.9,
            "single whale trade => high ratio, got {}",
            ratio
        );
    }

    // ======================================================================
    // Wavelet decomposition
    // ======================================================================

    #[test]
    fn test_wavelet_denoise_empty() {
        let result = wavelet_denoise(&[], 3);
        assert!(result.is_empty());
    }

    #[test]
    fn test_wavelet_denoise_single_element() {
        let result = wavelet_denoise(&[42.0], 3);
        assert_eq!(result.len(), 1);
        assert!((result[0] - 42.0).abs() < 1e-9);
    }

    #[test]
    fn test_wavelet_denoise_constant_signal() {
        // A constant signal has no noise — should be unchanged
        let signal = vec![5.0; 16];
        let denoised = wavelet_denoise(&signal, 3);
        assert_eq!(denoised.len(), 16);
        for (i, &v) in denoised.iter().enumerate() {
            assert!(
                (v - 5.0).abs() < 1e-6,
                "constant signal should be unchanged at index {}: got {}",
                i,
                v,
            );
        }
    }

    #[test]
    fn test_wavelet_denoise_reduces_noise() {
        // Signal = linear trend + noise
        let n = 64;
        // Deterministic "noise" using a simple pattern
        let noise_pattern = [0.3, -0.5, 0.2, -0.1, 0.4, -0.3, 0.1, -0.2];
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let trend = i as f64 * 0.1;
                trend + noise_pattern[i % noise_pattern.len()]
            })
            .collect();

        let denoised = wavelet_denoise(&signal, 3);
        assert_eq!(denoised.len(), n);

        // Denoised should be smoother: lower variance of differences
        let diff_var_orig: f64 = signal
            .windows(2)
            .map(|w| (w[1] - w[0]).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        let diff_var_denoised: f64 = denoised
            .windows(2)
            .map(|w| (w[1] - w[0]).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;

        assert!(
            diff_var_denoised <= diff_var_orig,
            "denoised signal should be smoother: orig_var={}, denoised_var={}",
            diff_var_orig,
            diff_var_denoised,
        );
    }

    #[test]
    fn test_wavelet_denoise_sine_wave_preserved() {
        // A smooth sine wave should be largely preserved
        let n = 64;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / n as f64).sin())
            .collect();

        let denoised = wavelet_denoise(&signal, 2);
        assert_eq!(denoised.len(), n);

        // Correlation between original and denoised should be high
        let mean_orig: f64 = signal.iter().sum::<f64>() / n as f64;
        let mean_den: f64 = denoised.iter().sum::<f64>() / n as f64;
        let cov: f64 = signal
            .iter()
            .zip(denoised.iter())
            .map(|(&o, &d)| (o - mean_orig) * (d - mean_den))
            .sum::<f64>();
        let var_orig: f64 = signal.iter().map(|&o| (o - mean_orig).powi(2)).sum::<f64>();
        let var_den: f64 = denoised
            .iter()
            .map(|&d| (d - mean_den).powi(2))
            .sum::<f64>();
        let corr = if var_orig > 0.0 && var_den > 0.0 {
            cov / (var_orig.sqrt() * var_den.sqrt())
        } else {
            0.0
        };

        assert!(
            corr > 0.8,
            "sine wave should be mostly preserved, correlation = {}",
            corr,
        );
    }

    #[test]
    fn test_wavelet_denoise_non_power_of_two_length() {
        // Length 10 is not a power of 2 — should pad and return correct length
        let signal: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let denoised = wavelet_denoise(&signal, 2);
        assert_eq!(denoised.len(), 10);
    }

    #[test]
    fn test_wavelet_denoise_preserves_length() {
        for len in [3, 7, 8, 15, 16, 17, 32, 33] {
            let signal: Vec<f64> = (0..len).map(|i| i as f64 * 0.5).collect();
            let denoised = wavelet_denoise(&signal, 3);
            assert_eq!(
                denoised.len(),
                len,
                "output length mismatch for input length {}",
                len,
            );
        }
    }

    #[test]
    fn test_wavelet_trend_returns_smooth() {
        let n = 32;
        let prices: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 0.5).collect();
        let trend = wavelet_trend(&prices);
        assert_eq!(trend.len(), n);
        // Trend of a linear series should remain approximately linear
        // Check it's monotonically increasing (allowing small deviations)
        let mut mostly_increasing = 0;
        for w in trend.windows(2) {
            if w[1] >= w[0] - 0.5 {
                mostly_increasing += 1;
            }
        }
        assert!(
            mostly_increasing > n / 2,
            "trend of linear series should be mostly increasing",
        );
    }

    #[test]
    fn test_wavelet_energy_ratio_constant() {
        // Constant signal => all energy in approximation => ratio near 0
        let signal = vec![3.0; 16];
        let ratio = wavelet_energy_ratio(&signal, 3);
        assert!(
            ratio < 0.01,
            "constant signal should have near-zero energy ratio, got {}",
            ratio,
        );
    }

    #[test]
    fn test_wavelet_energy_ratio_bounds() {
        // Energy ratio should always be in [0, 1]
        let signals: Vec<Vec<f64>> = vec![
            vec![1.0; 8],
            (0..16).map(|i| i as f64).collect(),
            (0..32)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
        ];

        for (idx, signal) in signals.iter().enumerate() {
            let ratio = wavelet_energy_ratio(signal, 3);
            assert!(
                (0.0..=1.0).contains(&ratio),
                "energy ratio out of bounds for signal {}: got {}",
                idx,
                ratio,
            );
        }
    }

    #[test]
    fn test_wavelet_energy_ratio_noisy_vs_smooth() {
        // Alternating signal is very noisy => high energy ratio
        let noisy: Vec<f64> = (0..16)
            .map(|i| if i % 2 == 0 { 10.0 } else { -10.0 })
            .collect();
        let smooth: Vec<f64> = (0..16).map(|i| i as f64).collect();

        let ratio_noisy = wavelet_energy_ratio(&noisy, 3);
        let ratio_smooth = wavelet_energy_ratio(&smooth, 3);

        assert!(
            ratio_noisy > ratio_smooth,
            "noisy signal ({}) should have higher energy ratio than smooth ({})",
            ratio_noisy,
            ratio_smooth,
        );
    }

    #[test]
    fn test_wavelet_energy_ratio_short_signal() {
        assert!((wavelet_energy_ratio(&[], 3)).abs() < 1e-9);
        assert!((wavelet_energy_ratio(&[1.0], 3)).abs() < 1e-9);
    }

    // ======================================================================
    // Transfer entropy
    // ======================================================================

    #[test]
    fn test_transfer_entropy_empty_or_short() {
        assert!((transfer_entropy(&[], &[], 1, 3)).abs() < 1e-9);
        assert!((transfer_entropy(&[1.0, 2.0], &[3.0, 4.0], 1, 3)).abs() < 1e-9);
    }

    #[test]
    fn test_transfer_entropy_mismatched_lengths() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![1.0, 2.0, 3.0];
        let te = transfer_entropy(&x, &y, 1, 3);
        assert!((te).abs() < 1e-9, "mismatched lengths => 0");
    }

    #[test]
    fn test_transfer_entropy_independent_series() {
        // Two independent-looking series should have low TE
        let x: Vec<f64> = (0..100).map(|i| (i as f64 * 0.73).sin()).collect();
        let y: Vec<f64> = (0..100).map(|i| (i as f64 * 1.37).cos()).collect();
        let te = transfer_entropy(&x, &y, 1, 3);
        // TE should be small for independent series
        assert!(
            te < 0.5,
            "independent series should have low TE, got {}",
            te,
        );
    }

    #[test]
    fn test_transfer_entropy_lagged_copy() {
        // Y is a lagged copy of X — TE(X->Y) should be positive
        let n = 200;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 10.0).collect();
        let mut y = vec![0.0; n];
        for i in 1..n {
            y[i] = x[i - 1]; // y follows x with lag 1
        }
        let te_xy = transfer_entropy(&x, &y, 1, 5);
        assert!(
            te_xy > 0.0,
            "X leads Y by one step => TE(X->Y) should be positive, got {}",
            te_xy,
        );
    }

    #[test]
    fn test_transfer_entropy_non_negative() {
        // TE should always be >= 0
        let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.5).collect();
        let y: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin()).collect();
        let te = transfer_entropy(&x, &y, 1, 3);
        assert!(te >= 0.0, "TE should be non-negative, got {}", te);
    }

    #[test]
    fn test_transfer_entropy_constant_series() {
        // If one series is constant, TE should be 0
        let x = vec![1.0; 50];
        let y: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let te = transfer_entropy(&x, &y, 1, 3);
        assert!(te.abs() < 1e-9, "constant source => zero TE, got {}", te,);
    }

    #[test]
    fn test_net_transfer_entropy_sign() {
        // X leads Y => NTE should be positive
        let n = 200;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 10.0).collect();
        let mut y = vec![0.0; n];
        for i in 1..n {
            y[i] = x[i - 1];
        }
        let nte = net_transfer_entropy(&x, &y, 1, 5);
        assert!(nte > 0.0, "X leads Y => positive NTE, got {}", nte,);

        // Flip: Y leads X => negative NTE
        let nte_flipped = net_transfer_entropy(&y, &x, 1, 5);
        assert!(
            nte_flipped < 0.0,
            "Y leads X => negative NTE when args flipped, got {}",
            nte_flipped,
        );
    }

    #[test]
    fn test_net_transfer_entropy_symmetric_zero() {
        // Two identical series => NTE should be near 0
        let x: Vec<f64> = (0..100).map(|i| (i as f64 * 0.2).sin()).collect();
        let nte = net_transfer_entropy(&x, &x, 1, 3);
        assert!(
            nte.abs() < 1e-9,
            "identical series => NTE near zero, got {}",
            nte,
        );
    }

    #[test]
    fn test_detect_info_flow_direction() {
        // X leads Y with lag 1
        let n = 200;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 10.0).collect();
        let mut y = vec![0.0; n];
        for i in 1..n {
            y[i] = x[i - 1];
        }
        let (leader_is_x, strength) = detect_info_flow(&x, &y, 1);
        assert!(leader_is_x, "X should be detected as leader");
        assert!(
            strength > 0.0,
            "strength should be positive, got {}",
            strength
        );
    }

    #[test]
    fn test_detect_info_flow_reverse() {
        // Y leads X with lag 1
        let n = 200;
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 10.0).collect();
        let mut x = vec![0.0; n];
        for i in 1..n {
            x[i] = y[i - 1];
        }
        let (leader_is_x, strength) = detect_info_flow(&x, &y, 1);
        assert!(!leader_is_x, "Y should be detected as leader");
        assert!(
            strength > 0.0,
            "strength should be positive, got {}",
            strength
        );
    }

    #[test]
    fn test_detect_info_flow_independent() {
        let x: Vec<f64> = (0..100).map(|i| (i as f64 * 0.73).sin()).collect();
        let y: Vec<f64> = (0..100).map(|i| (i as f64 * 1.37).cos()).collect();
        let (_leader, strength) = detect_info_flow(&x, &y, 1);
        // Strength should be low for independent series
        assert!(
            strength < 0.5,
            "independent series => low info flow strength, got {}",
            strength,
        );
    }
}
