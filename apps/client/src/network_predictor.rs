//! Network predictor: takes a history of samples, returns the current bandwidth/RTT prediction.

#[derive(Debug, Clone, Copy)]
pub struct NetworkSample {
    pub timestamp_ms: f64,
    pub throughput_mbps: f64,
    pub rtt_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct NetworkCondition {
    pub throughput_mbps: f64,
    pub rtt_ms: f64,
}

pub trait NetworkPredictor: Send + Sync {
    fn predict(&self, history: &[NetworkSample]) -> NetworkCondition;
}

/// Baseline: moving average over the last `window_size` samples.
pub struct MovingAverageNetworkPredictor {
    pub window_size: usize,
}

impl Default for MovingAverageNetworkPredictor {
    fn default() -> Self {
        Self { window_size: 5 }
    }
}

impl NetworkPredictor for MovingAverageNetworkPredictor {
    fn predict(&self, history: &[NetworkSample]) -> NetworkCondition {
        if history.is_empty() {
            // Conservative default with no history, so the budget is neither 0 nor a burst of requests.
            return NetworkCondition { throughput_mbps: 1.0, rtt_ms: 100.0 };
        }
        let n = self.window_size.min(history.len());
        let recent = &history[history.len() - n..];
        let sum_tp: f64 = recent.iter().map(|s| s.throughput_mbps).sum();
        let sum_rtt: f64 = recent.iter().map(|s| s.rtt_ms).sum();
        NetworkCondition {
            throughput_mbps: sum_tp / n as f64,
            rtt_ms: sum_rtt / n as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_history_returns_conservative_default() {
        let p = MovingAverageNetworkPredictor::default();
        let cond = p.predict(&[]);
        assert!(cond.throughput_mbps > 0.0);
    }

    #[test]
    fn averages_recent_window_only() {
        let p = MovingAverageNetworkPredictor { window_size: 2 };
        let history = vec![
            NetworkSample { timestamp_ms: 0.0, throughput_mbps: 100.0, rtt_ms: 10.0 },
            NetworkSample { timestamp_ms: 100.0, throughput_mbps: 10.0, rtt_ms: 20.0 },
            NetworkSample { timestamp_ms: 200.0, throughput_mbps: 20.0, rtt_ms: 30.0 },
        ];
        // window_size=2 averages only the last two (10.0, 20.0), ignoring the earliest 100.0
        let cond = p.predict(&history);
        assert!((cond.throughput_mbps - 15.0).abs() < 1e-6, "got {}", cond.throughput_mbps);
        assert!((cond.rtt_ms - 25.0).abs() < 1e-6, "got {}", cond.rtt_ms);
    }
}