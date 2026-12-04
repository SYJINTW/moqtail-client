//! A client-ranked viewer's logs, the header and the row of each, as the scorers and checkers read them
//! (`edge/eval_scene.py`, `edge/check_priority.py`): one copy for the Rust client, which writes them to files, and the browser
//! (`browser::Ranker` collects them, the page hands them to `e2e.mjs`). A track's alias in these logs is its catalog index.

use crate::buffer::{Eviction, Tick};

pub const TRACKS: &str = "track,name,track_alias,size_bytes";
pub const EVICTIONS: &str = "t_s,track,gaussians,objects,from_object";
pub const BUFFER: &str = "t_s,held_gaussians,held_mb,limit_gaussians,over_limit_gaussians,evicted_tracks,evicted_gaussians,rerequests,dropped_gaussians,evict_ms,evicted_objects";
pub const PRIORITIES: &str = "t_s,track,priority";
pub const SUBSCRIBES: &str = "t_s,request_id,track_alias,track,from_object,held_bytes";

pub fn track_row(track: usize, name: &str, size: u64) -> String {
  format!("{track},{name},{track},{size}")
}

/// `arrivals.csv` of catalog tracks; `kept`: the column a buffer adds.
pub fn arrivals_header(kept: bool) -> String {
  format!("t_s,track_alias,object,bytes,rows{}", if kept { ",kept" } else { "" })
}

/// `rows` None: the object's track is not known yet (its alias not yet named); `kept` None: no buffer.
pub fn arrival_row(t: f64, alias: u64, object: u64, bytes: u64, rows: Option<u64>, kept: Option<bool>) -> String {
  let rows = rows.map_or(String::new(), |r| r.to_string());
  format!("{t:.6},{alias},{object},{bytes},{rows}{}", kept.map_or(String::new(), |k| format!(",{}", k as u8)))
}

pub fn eviction_row(t: f64, ev: &Eviction) -> String {
  format!("{:.6},{},{},{},{}", t, ev.track, ev.gaussians, ev.objects, ev.from_object)
}

/// One buffer tick; `evict_ms` None where the tick's time is not measured (the browser).
pub fn buffer_row(t: f64, tick: &Tick, row_bytes: u64, limit: u64, evict_ms: Option<f64>) -> String {
  format!(
    "{:.6},{},{:.3},{},{},{},{},{},{},{},{}",
    t,
    tick.held,
    (tick.held * row_bytes) as f64 / 1e6,
    limit,
    tick.over,
    tick.evicted.len(),
    tick.evicted.iter().map(|ev| ev.gaussians).sum::<u64>(),
    tick.rerequests,
    tick.dropped,
    evict_ms.map_or(String::new(), |ms| format!("{ms:.3}")),
    tick.evicted.iter().map(|ev| ev.objects).sum::<usize>()
  )
}

pub fn priority_row(t: f64, name: &str, prio: u8) -> String {
  format!("{t:.6},{name},{prio}")
}

/// A request answered: sent at `t`, asking from `from_object` with `held_bytes` of the track held.
pub fn subscribe_row(t: f64, request_id: u64, track: usize, name: &str, from_object: u64, held_bytes: u64) -> String {
  format!("{t:.6},{request_id},{track},{name},{from_object},{held_bytes}")
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn rows_have_their_headers_columns() {
    let ev = Eviction { track: 3, gaussians: 1024, objects: 1, from_object: 7 };
    let tick = Tick { evicted: vec![ev.clone()], held: 2048, over: 0, rerequests: 1, dropped: 0 };
    let cols = |s: &str| s.split(',').count();
    assert_eq!(cols(&eviction_row(1.0, &ev)), cols(EVICTIONS));
    assert_eq!(cols(&buffer_row(1.0, &tick, 236, 4096, None)), cols(BUFFER));
    assert_eq!(cols(&arrival_row(1.0, 3, 7, 100, Some(1024), Some(true))), cols(&arrivals_header(true)));
    assert_eq!(cols(&arrival_row(1.0, 3, 7, 100, None, None)), cols(&arrivals_header(false)));
    assert_eq!(cols(&track_row(3, "tile_3", 10)), cols(TRACKS));
    assert_eq!(cols(&priority_row(1.0, "tile_3", 9)), cols(PRIORITIES));
    assert_eq!(cols(&subscribe_row(1.0, 4, 3, "tile_3", 0, 0)), cols(SUBSCRIBES));
  }
}
