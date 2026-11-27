//! Logging whose disk writes run on threads of their own, so a write stalled by a busy disk delays only the log, never
//! the program's loops or the locks they hold. Only creating a `LogFile` and dropping it wait for the disk.
use std::io::Write;
use std::sync::{Arc, OnceLock, mpsc};

/// A file written by its own thread. Each `write!`/`writeln!` is handed over as one chunk; wrap it in a `BufWriter` for
/// many small rows. A write error stops the file (no hole) and is returned by a later `write` or `flush`.
/// Everything written is in the file once the `LogFile` is dropped (not after `std::process::exit` or a fatal signal).
pub struct LogFile {
  tx: Option<mpsc::Sender<Vec<u8>>>,
  writer: Option<std::thread::JoinHandle<()>>,
  failed: Arc<OnceLock<(std::io::ErrorKind, String)>>,
}

impl LogFile {
  pub fn create(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
    let path = path.as_ref().to_path_buf();
    let mut file = std::fs::File::create(&path)?;
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let failed = Arc::new(OnceLock::new());
    let failed_w = failed.clone();
    let writer = std::thread::spawn(move || {
      for chunk in rx {
        if let Err(e) = file.write_all(&chunk) {
          let _ = failed_w.set((e.kind(), format!("{}: {e}", path.display())));
          return;
        }
      }
    });
    Ok(Self { tx: Some(tx), writer: Some(writer), failed })
  }

  fn check(&self) -> std::io::Result<()> {
    match self.failed.get() {
      Some((kind, msg)) => Err(std::io::Error::new(*kind, msg.clone())),
      None => Ok(()),
    }
  }

  fn send(&mut self, chunk: Vec<u8>) -> std::io::Result<()> {
    self.check()?;
    if let Some(tx) = &self.tx {
      let _ = tx.send(chunk);
    }
    Ok(())
  }
}

impl Write for LogFile {
  fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
    self.send(b.to_vec())?;
    Ok(b.len())
  }

  fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) -> std::io::Result<()> {
    self.send(std::fmt::format(args).into_bytes())
  }

  fn flush(&mut self) -> std::io::Result<()> {
    self.check()
  }
}

impl Drop for LogFile {
  fn drop(&mut self) {
    drop(self.tx.take());
    if let Some(w) = self.writer.take() {
      let _ = w.join();
    }
    if let Some((_, msg)) = self.failed.get() {
      eprintln!("log file write failed: {msg}");
    }
  }
}

/// tracing to stdout through a writer thread (INFO unless `RUST_LOG` says otherwise; the `freeze` target always at
/// INFO), and the freeze log (`spawn_freeze_log`, one line a second). Call it inside the tokio runtime. Keep the
/// guard in main: dropping it writes the queued lines (waiting up to about a second). Lines are dropped while 128 000
/// are queued, and lines logged after the guard drops or before `std::process::exit` are lost.
pub fn init_logging() -> tracing_appender::non_blocking::WorkerGuard {
  use tracing_subscriber::{EnvFilter, filter::LevelFilter};
  let (stdout, guard) = tracing_appender::non_blocking(std::io::stdout());
  let filter = EnvFilter::builder().with_default_directive(LevelFilter::INFO.into()).from_env_lossy();
  tracing_subscriber::fmt()
    .with_target(true)
    .with_level(true)
    .with_env_filter(filter.add_directive("freeze=info".parse().expect("static directive")))
    .with_writer(stdout)
    .init();
  spawn_freeze_log(tokio::runtime::Handle::current(), std::time::Duration::from_secs(1), |h| {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    tracing::info!(target: "freeze","worker_stuck_ms_max={:.1} thread_late_ms_max={:.1} tick_late_ms_max={:.1} lock_wait_ms_max={:.1}",
      ms(h.worker_stuck), ms(h.thread_late), ms(h.tick_late), ms(h.lock_wait))
  });
  guard
}

/// One window (`every`) of the freeze log, each the most in that window.
#[derive(Debug, Clone, Copy)]
pub struct Freezes {
  /// How long a tokio worker stayed active without parking or publishing its counters (tokio publishes them when a
  /// worker parks and every 61 scheduler ticks, sampled here every 10 ms): one poll lasting X (a disk write or std lock
  /// on a runtime thread) reads about X; a healthy busy worker reads up to the length of 61 ticks. A worker the
  /// operating system took off its core mid-poll reads as stuck too; `thread_late` tells the two apart.
  pub worker_stuck: std::time::Duration,
  /// How late the freeze-log thread's own 10 ms sleep returned: the operating system's scheduling delay, so machine
  /// load (a woken worker still waiting for a core looks parked to `worker_stuck`).
  pub thread_late: std::time::Duration,
  /// How long a main-thread tick's work ran past the later of its due time and the previous tick's end
  /// (`note_tick_late`; `#[tokio::main]` runs its future there, not on a worker): the client's tick loop, so a stall
  /// of S in its body or in waking it reads S, in the window the stall ends, and a loop behind its period reads one
  /// tick's work, not its backlog. Always 0 in the relay and server, whose main threads only accept connections.
  pub tick_late: std::time::Duration,
  /// The longest wait reported with `note_lock_wait`: in the relay, object ingest's wait for a track's `ingest_lock`
  /// (joining subscribers hold it to read), so a run shows whether ingest waited behind a SUBSCRIBE burst. 0 elsewhere.
  pub lock_wait: std::time::Duration,
}

static TICK_LATE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOCK_WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A caller reports how long it waited for a lock the freeze log watches (`Freezes::lock_wait`).
pub fn note_lock_wait(wait: std::time::Duration) {
  LOCK_WAIT_US.fetch_max(wait.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// A main-thread loop reports how long its tick's work ran past the later of its due time (`Interval::tick` returns
/// it) and the previous tick's end.
pub fn note_tick_late(late: std::time::Duration) {
  TICK_LATE_US.fetch_max(late.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Wall-clock ms since 1970 (0 if the clock is before 1970): the time column of the relay and server logs and
/// client.json's t0.
pub fn epoch_ms() -> u64 {
  std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Runtime freezes in every run's own log (the freezes that spoiled runs, `.claude/docs/fixed_bugs.md`): a thread of its
/// own samples tokio's worker metrics every 10 ms and hands `report` a `Freezes` every `every`. Per worker, because on
/// a multi-threaded runtime a timer checking for lag runs on an idle worker and fires on time, so one blocked worker
/// never shows in a timer.
pub fn spawn_freeze_log(handle: tokio::runtime::Handle, every: std::time::Duration, mut report: impl FnMut(Freezes) + Send + 'static) {
  use std::time::{Duration, Instant};
  let period = Duration::from_millis(10);
  let monitor = move || {
    let m = handle.metrics();
    let snap = |i| (m.worker_park_unpark_count(i), m.worker_total_busy_duration(i));
    let mut workers: Vec<_> = (0..m.num_workers()).map(|i| (snap(i), Instant::now())).collect();
    let mut window = Instant::now();
    let (mut stuck, mut late) = (Duration::ZERO, Duration::ZERO);
    loop {
      let slept = Instant::now();
      std::thread::sleep(period);
      let now = Instant::now();
      late = late.max((now - slept).saturating_sub(period));
      for (i, (prev, since)) in workers.iter_mut().enumerate() {
        let s = snap(i);
        if s != *prev || s.0 % 2 == 1 {
          (*prev, *since) = (s, now); // parked (odd count) or progressing
        }
        stuck = stuck.max(now - *since);
      }
      if now - window >= every {
        let tick_late = Duration::from_micros(TICK_LATE_US.swap(0, std::sync::atomic::Ordering::Relaxed));
        let lock_wait = Duration::from_micros(LOCK_WAIT_US.swap(0, std::sync::atomic::Ordering::Relaxed));
        report(Freezes { worker_stuck: stuck, thread_late: late, tick_late, lock_wait });
        (window, stuck, late) = (now, Duration::ZERO, Duration::ZERO);
      }
    }
  };
  std::thread::Builder::new().name("freeze-log".into()).spawn(monitor).expect("spawn the freeze-log thread");
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn everything_written_is_in_the_file_after_the_drop() {
    let path = std::env::temp_dir().join(format!("logfile_test_{}.csv", std::process::id()));
    {
      let mut f = LogFile::create(&path).unwrap();
      for i in 0..100_000 {
        writeln!(f, "{i},row").unwrap();
      }
    }
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(text.lines().count(), 100_000);
    assert_eq!(text.lines().last(), Some("99999,row"));
  }

  #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
  async fn a_worker_blocked_in_one_poll_shows_in_the_freeze_log() {
    let ms = std::time::Duration::from_millis;
    let (tx, rx) = std::sync::mpsc::channel();
    spawn_freeze_log(tokio::runtime::Handle::current(), ms(200), move |h| {
      let _ = tx.send(h);
    });
    for _ in 0..50 {
      tokio::spawn(async move { loop { tokio::time::sleep(ms(1)).await } }); // other workers stay busy and healthy
    }
    let (idle, rx) = tokio::task::spawn_blocking(move || (rx.recv().unwrap(), rx)).await.unwrap();
    tokio::spawn(async move { std::thread::sleep(ms(300)) }); // one worker blocked, as by a disk write on a runtime thread
    let (blocked, rx) = tokio::task::spawn_blocking(move || ((0..3).map(|_| rx.recv().unwrap().worker_stuck).max().unwrap(), rx)).await.unwrap();
    note_tick_late(ms(120)); // as the client's tick loop on the main thread reports a late tick
    note_lock_wait(ms(90)); // as the relay's ingest reports its wait for a track's ingest_lock
    let (tick, lock) = tokio::task::spawn_blocking(move || {
      let h: Vec<_> = (0..2).map(|_| rx.recv().unwrap()).collect();
      (h.iter().map(|h| h.tick_late).max().unwrap(), h.iter().map(|h| h.lock_wait).max().unwrap())
    })
    .await
    .unwrap();
    assert!(idle.worker_stuck < ms(50) && idle.tick_late == ms(0), "healthy runtime: {idle:?}");
    assert!(blocked >= ms(250), "one worker blocked 300 ms: {blocked:?}");
    assert_eq!(tick, ms(120), "a late main-thread tick");
    assert_eq!(lock, ms(90), "a reported lock wait");
  }

  #[test]
  fn a_write_error_is_returned_by_a_later_call() {
    let mut f = LogFile::create("/dev/full").unwrap();
    writeln!(f, "row").unwrap();
    let t = std::time::Instant::now();
    while f.flush().is_ok() {
      assert!(t.elapsed() < std::time::Duration::from_secs(5), "no error from /dev/full");
      std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(f.flush().unwrap_err().kind(), std::io::ErrorKind::StorageFull);
  }
}
