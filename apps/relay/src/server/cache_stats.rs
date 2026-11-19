//! Relay cache hit counts (`--cache-stats-dir DIR`, off by default). Per (subscriber connection, track): objects and
//! payload bytes written to the subscriber from the relay's cache (replayed when it subscribed) vs forwarded live as they
//! arrived from upstream. Per track: objects and bytes received from upstream. Once a second the counts are written as
//! CSV snapshots, DIR/cache_sent.csv and DIR/cache_upstream.csv (written to a temp file, then renamed, so a reader or a
//! killed relay never leaves half a file). Connections are named by the relay port they came in on and the peer address.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

#[derive(Default)]
struct Sent {
  cache_objects: u64,
  cache_bytes: u64,
  live_objects: u64,
  live_bytes: u64,
}

#[derive(Default)]
struct Stats {
  connections: HashMap<usize, (u16, SocketAddr)>,
  track_names: HashMap<u64, String>,
  sent: HashMap<(usize, u64), Sent>,
  upstream: HashMap<u64, (u64, u64)>,
}

static ON: AtomicBool = AtomicBool::new(false);
static STATS: LazyLock<Mutex<Stats>> = LazyLock::new(Mutex::default);

pub fn connection(connection_id: usize, port: u16, remote: SocketAddr) {
  if ON.load(Ordering::Relaxed) {
    STATS.lock().unwrap().connections.insert(connection_id, (port, remote));
  }
}

pub fn track(relay_track_id: u64, name: String) {
  if ON.load(Ordering::Relaxed) {
    STATS.lock().unwrap().track_names.entry(relay_track_id).or_insert(name);
  }
}

pub fn sent(connection_id: usize, relay_track_id: u64, from_cache: bool, bytes: usize) {
  if !ON.load(Ordering::Relaxed) {
    return;
  }
  let mut s = STATS.lock().unwrap();
  let e = s.sent.entry((connection_id, relay_track_id)).or_default();
  if from_cache {
    e.cache_objects += 1;
    e.cache_bytes += bytes as u64;
  } else {
    e.live_objects += 1;
    e.live_bytes += bytes as u64;
  }
}

pub fn upstream(relay_track_id: u64, bytes: usize) {
  if ON.load(Ordering::Relaxed) {
    let mut s = STATS.lock().unwrap();
    let e = s.upstream.entry(relay_track_id).or_default();
    e.0 += 1;
    e.1 += bytes as u64;
  }
}

/// Turns counting on and writes the snapshots into `dir` once a second until the relay exits.
pub fn start(dir: &str) {
  let dir = PathBuf::from(dir);
  std::fs::create_dir_all(&dir).expect("cannot create --cache-stats-dir");
  ON.store(true, Ordering::Relaxed);
  std::thread::spawn(move || {  // not a runtime task: a write that waits for the disk stalls only this thread
    loop {
      std::thread::sleep(Duration::from_secs(1));
      // Copied under the lock and formatted after it: every object write of every viewer takes it (`sent`), and the
      // rows (one per connection and track, 113,000 at 200 viewers) take far longer to format than to copy.
      let (connections, names, counts, upstream) = {
        let s = STATS.lock().unwrap();
        let counts: Vec<_> =
          s.sent.iter().map(|(&k, e)| (k, [e.cache_objects, e.cache_bytes, e.live_objects, e.live_bytes])).collect();
        (s.connections.clone(), s.track_names.clone(), counts, s.upstream.iter().map(|(&t, &v)| (t, v)).collect::<Vec<_>>())
      };
      let name = |t: &u64| names.get(t).map_or("", String::as_str);
      let mut sent =
        String::from("connection_id,relay_port,peer,track,cache_objects,cache_bytes,live_objects,live_bytes\n");
      for ((c, t), [cache_objects, cache_bytes, live_objects, live_bytes]) in &counts {
        let (port, peer) = connections.get(c).map(|(p, a)| (p.to_string(), a.to_string())).unwrap_or_default();
        let _ = writeln!(sent, "{c},{port},{peer},{},{cache_objects},{cache_bytes},{live_objects},{live_bytes}", name(t));
      }
      let mut up = String::from("track,upstream_objects,upstream_bytes\n");
      for (t, (o, b)) in &upstream {
        let _ = writeln!(up, "{},{o},{b}", name(t));
      }
      for (file, text) in [("cache_sent.csv", sent), ("cache_upstream.csv", up)] {
        let tmp = dir.join(format!(".{file}.tmp"));
        if std::fs::write(&tmp, text).is_ok() {
          let _ = std::fs::rename(&tmp, dir.join(file));
        }
      }
    }
  });
}
