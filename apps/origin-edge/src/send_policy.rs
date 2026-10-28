//! Send policy (`--send-policy`): per track, how the publisher sends it. Select with `--send-policy`.
//!
//! Levers the publisher has today:
//! - `publisher_priority` in the subgroup header. The relay orders its relay → client streams by
//!   (subscriber priority, then publisher priority, then group); see `moqtail-relay`
//!   `subscription.rs::compute_stream_priority`. Lower number = more urgent.
//! - QUIC priority of the publisher → relay stream. This hop is where data queues when the
//!   client subscribes to many tracks at once (cold start), so priorities only take effect if the
//!   publisher applies them here too. The relay forwards the client's SUBSCRIBE parameters
//!   upstream, so the publisher sees the client's subscriber priority.
//!
//! The publisher sees the relay, not the individual clients: one upstream SUBSCRIBE per track
//! serves every subscriber (the first subscriber's priority wins). Per-client server-side
//! decisions belong in the relay.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;

pub struct SendPlan {
    pub publisher_priority: u8,
    /// Send priority of the publisher → relay stream (higher = more urgent): QUIC stream priority,
    /// and order at the publisher's `SendGate`. None = default QUIC priority, no gate (all_at_once).
    pub stream_priority: Option<i32>,
}

/// Admits at most `slots` concurrent track sends, highest priority first (FIFO among equals).
/// QUIC stream priority alone does not order a cold start: every send task keeps writing, the
/// connection send buffer stays full of all streams' data, and they all progress together
/// (observed: 53 MB house tile at priority 0 still took 11 s among 74 base layers).
/// ponytail: a large low-priority send holds its slot to the end (no preemption); add per-object
/// gating if that matters.
pub struct SendGate {
    state: Mutex<GateState>,
    notify: Notify,
}

struct GateState {
    free: usize,
    waiting: BinaryHeap<(i32, Reverse<u64>)>,
    next_ticket: u64,
}

pub struct GateSlot(Arc<SendGate>);

impl SendGate {
    pub fn new(slots: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState { free: slots, waiting: BinaryHeap::new(), next_ticket: 0 }),
            notify: Notify::new(),
        })
    }

    pub async fn acquire(self: &Arc<Self>, priority: i32) -> GateSlot {
        let key = {
            let mut st = self.state.lock().unwrap();
            st.next_ticket += 1;
            let k = (priority, Reverse(st.next_ticket));
            st.waiting.push(k);
            k
        };
        // If this future is dropped while queued (subscriber cancelled), take the ticket out,
        // else it sits at the top of the heap and blocks every other waiter.
        let mut queued = Queued { gate: self, key, admitted: false };
        loop {
            let notified = self.notify.notified(); // created before the check: no lost wakeup
            {
                let mut st = self.state.lock().unwrap();
                if st.free > 0 && st.waiting.peek() == Some(&key) {
                    st.waiting.pop();
                    st.free -= 1;
                    queued.admitted = true;
                    drop(st);
                    self.notify.notify_waiters(); // the next waiter may fit in another free slot
                    return GateSlot(self.clone());
                }
            }
            notified.await;
        }
    }
}

struct Queued<'a> {
    gate: &'a SendGate,
    key: (i32, Reverse<u64>),
    admitted: bool,
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        if !self.admitted {
            self.gate.state.lock().unwrap().waiting.retain(|k| *k != self.key);
            self.gate.notify.notify_waiters();
        }
    }
}

impl Drop for GateSlot {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().free += 1;
        self.0.notify.notify_waiters();
    }
}

pub trait SendPolicy: Send + Sync {
    /// `track` = requested track name (`metadata` or `tile_x_y_z_L`); `subscriber_priority` from
    /// the SUBSCRIBE parameters, if present.
    fn plan(&self, track: &str, subscriber_priority: Option<u8>) -> SendPlan;
}

pub fn from_name(name: &str, publisher_priority: u8) -> Box<dyn SendPolicy> {
    match name {
        "all_at_once" => Box::new(AllAtOnce { publisher_priority }),
        "in_order" => Box::new(InOrder { publisher_priority }),
        "base_first" => Box::new(BaseFirst),
        other => panic!("unknown --send-policy {other} (all_at_once | in_order | base_first)"),
    }
}

/// MoQ ordering on the publisher → relay hop, same as the relay applies downstream:
/// subscriber priority dominates, publisher priority breaks ties (lower = more urgent).
fn moq_stream_priority(subscriber_priority: Option<u8>, publisher_priority: u8) -> i32 {
    let sub = subscriber_priority.unwrap_or(128) as i32;
    -(sub * 256 + publisher_priority as i32)
}

/// The testbed's unchanged behaviour, all tracks sent at the same time: `--publisher-priority` (default 128) on every track, default stream priority.
pub struct AllAtOnce {
    pub publisher_priority: u8,
}

impl SendPolicy for AllAtOnce {
    fn plan(&self, _track: &str, _subscriber_priority: Option<u8>) -> SendPlan {
        SendPlan { publisher_priority: self.publisher_priority, stream_priority: None }
    }
}

/// Honour the client's subscriber priority on the publisher → relay hop.
pub struct InOrder {
    pub publisher_priority: u8,
}

impl SendPolicy for InOrder {
    fn plan(&self, _track: &str, subscriber_priority: Option<u8>) -> SendPlan {
        SendPlan {
            publisher_priority: self.publisher_priority,
            stream_priority: Some(moq_stream_priority(subscriber_priority, self.publisher_priority)),
        }
    }
}

/// Like `InOrder`, with publisher priority = layer index + 1 (metadata 0): base layers win ties
/// against enhancement layers of the same subscriber priority, on both hops.
pub struct BaseFirst;

impl SendPolicy for BaseFirst {
    fn plan(&self, track: &str, subscriber_priority: Option<u8>) -> SendPlan {
        let p = track
            .rsplit('_')
            .next()
            .and_then(|l| l.parse::<u8>().ok())
            .filter(|_| track.starts_with("tile_"))
            .map_or(0, |l| l.saturating_add(1));
        SendPlan { publisher_priority: p, stream_priority: Some(moq_stream_priority(subscriber_priority, p)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn gate_admits_by_priority() {
        let gate = SendGate::new(1);
        let first = gate.acquire(0).await; // holds the only slot
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut tasks = Vec::new();
        for (name, prio) in [("low", -2), ("high", 5), ("mid", 1)] {
            let (g, o) = (gate.clone(), order.clone());
            tasks.push(tokio::spawn(async move {
                let _slot = g.acquire(prio).await;
                o.lock().unwrap().push(name);
            }));
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        drop(first);
        for t in tasks {
            t.await.unwrap();
        }
        assert_eq!(*order.lock().unwrap(), ["high", "mid", "low"]);
    }

    #[tokio::test]
    async fn cancelled_waiter_does_not_block_gate() {
        let gate = SendGate::new(1);
        let first = gate.acquire(0).await;
        let g = gate.clone();
        let cancelled = tokio::spawn(async move { g.acquire(9).await; }); // highest priority, then cancelled
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        cancelled.abort();
        let _ = cancelled.await;
        let g = gate.clone();
        let next = tokio::spawn(async move { g.acquire(1).await; });
        drop(first);
        tokio::time::timeout(std::time::Duration::from_secs(1), next).await.expect("gate blocked").unwrap();
    }

    #[test]
    fn base_first_orders_metadata_base_enhancement() {
        let p = |t: &str| BaseFirst.plan(t, Some(0)).publisher_priority;
        assert_eq!(p("metadata"), 0);
        assert_eq!(p("tile_3_1_0_0"), 1);
        assert_eq!(p("tile_3_1_0_2"), 3);
        assert!(BaseFirst.plan("tile_3_1_0_0", Some(0)).stream_priority > BaseFirst.plan("tile_3_1_0_2", Some(0)).stream_priority);
    }

    #[test]
    fn subscriber_priority_dominates() {
        // visible enhancement layer (sub 0) beats invisible base layer (sub 2)
        assert!(BaseFirst.plan("tile_0_0_0_2", Some(0)).stream_priority > BaseFirst.plan("tile_1_0_0_0", Some(2)).stream_priority);
        let m = from_name("in_order", 128);
        assert!(m.plan("tile_0_0_0_1", Some(0)).stream_priority > m.plan("tile_0_0_0_0", Some(2)).stream_priority);
    }

    #[test]
    fn all_at_once_keeps_cli_priority() {
        let s = from_name("all_at_once", 128);
        assert_eq!(s.plan("tile_0_0_0_1", Some(0)).publisher_priority, 128);
        assert!(s.plan("metadata", None).stream_priority.is_none());
    }
}
