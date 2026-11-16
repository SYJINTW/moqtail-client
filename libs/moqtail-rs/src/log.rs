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

/// tracing to stdout through a writer thread (INFO unless `RUST_LOG` says otherwise). Keep the guard in main: dropping
/// it writes the queued lines (waiting up to about a second). Lines are dropped while 128 000 are queued, and lines
/// logged after the guard drops or before `std::process::exit` are lost.
pub fn init_logging() -> tracing_appender::non_blocking::WorkerGuard {
  use tracing_subscriber::{EnvFilter, filter::LevelFilter};
  let (stdout, guard) = tracing_appender::non_blocking(std::io::stdout());
  tracing_subscriber::fmt()
    .with_target(true)
    .with_level(true)
    .with_env_filter(EnvFilter::builder().with_default_directive(LevelFilter::INFO.into()).from_env_lossy())
    .with_writer(stdout)
    .init();
  guard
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
