//! What an arriving object carries, as the delivery policy reads it, and the arrival logs written for it.
//!
//! `arrivals.csv` has two layouts, one per kind of object (the scorers read both): `Track` (client-ranked: one object of a
//! catalog track) and `Batch` (server-ranked: Gaussians by flat position). A buffer adds the column `kept`.

use anyhow::Result;
use std::io::Write;

pub enum Units {
  /// One object of catalog track `track` (None: the SUBSCRIBE_OK that names the alias has not been seen yet).
  Track { track: Option<usize>, alias: u64, object: u64, rows: u64, bytes: u64 },
  /// One batch of the server: planned at the pose object `pose_frame`, Gaussians by flat position, `tiles[k]` = tile of
  /// `positions[k]`.
  Batch { pose_frame: u32, positions: Vec<u32>, tiles: Vec<usize>, group: u64, subgroup: u64, object: u64, bytes: u64 },
}

impl Units {
  /// Payload bytes the bandwidth estimate and the pose report count.
  pub fn counted_bytes(&self) -> u64 {
    match self {
      Units::Track { bytes, .. } => *bytes,
      Units::Batch { bytes, .. } => bytes - predictors::BATCH_HEADER_BYTES as u64,
    }
  }
}

/// Which rows of an object the buffer kept (no buffer: all).
pub enum Kept {
  All,
  Track(bool),
  /// per position of a batch
  Batch(Vec<bool>),
}

pub struct ArrivalLog {
  csv: std::io::BufWriter<moqtail::log::LogFile>,
  /// batches only: `arrivals.bin` (t_us u64, count u32, count x u32 positions) and `dropped.bin` (batch u64 = its record
  /// index in arrivals.bin, count u32, count x u32 dropped positions; only batches that dropped any)
  bin: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  dropped_bin: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  batches: u64,
  with_kept: bool,
}

impl ArrivalLog {
  pub fn new(out_dir: &str, batches: bool, with_kept: bool) -> Result<Self> {
    let file = |name: &str| -> Result<std::io::BufWriter<moqtail::log::LogFile>> {
      Ok(std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/{name}"))?))
    };
    let mut csv = file("arrivals.csv")?;
    let kept_col = if with_kept { ",kept" } else { "" };
    if batches {
      writeln!(csv, "t_s,group,subgroup,object,count,bytes{kept_col}")?;
    } else {
      writeln!(csv, "t_s,track_alias,object,bytes,rows{kept_col}")?;
    }
    Ok(Self {
      csv,
      bin: if batches { Some(file("arrivals.bin")?) } else { None },
      dropped_bin: if batches && with_kept { Some(file("dropped.bin")?) } else { None },
      batches: 0,
      with_kept,
    })
  }

  pub fn record(&mut self, t_us: u64, units: &Units, kept: &Kept) {
    let t = t_us as f64 / 1e6;
    let kept_col = |n: usize| if self.with_kept { format!(",{n}") } else { String::new() };
    match units {
      Units::Track { track, alias, object, rows, bytes } => {
        let rows = if track.is_some() { rows.to_string() } else { String::new() };
        let k = match kept {
          Kept::Track(k) => format!(",{}", *k as u8),
          _ if self.with_kept => ",1".to_string(),
          _ => String::new(),
        };
        let _ = writeln!(self.csv, "{t:.6},{alias},{object},{bytes},{rows}{k}");
      }
      Units::Batch { positions, group, subgroup, object, bytes, .. } => {
        let dropped: Vec<u32> = match kept {
          Kept::Batch(k) => positions.iter().zip(k).filter(|(_, k)| !**k).map(|(q, _)| *q).collect(),
          _ => vec![],
        };
        if let Some(b) = &mut self.bin {
          let _ = b.write_all(&t_us.to_le_bytes());
          let _ = b.write_all(&(positions.len() as u32).to_le_bytes());
          for q in positions {
            let _ = b.write_all(&q.to_le_bytes());
          }
        }
        if let (Some(d), false) = (&mut self.dropped_bin, dropped.is_empty()) {
          let _ = d.write_all(&self.batches.to_le_bytes());
          let _ = d.write_all(&(dropped.len() as u32).to_le_bytes());
          for q in &dropped {
            let _ = d.write_all(&q.to_le_bytes());
          }
        }
        self.batches += 1;
        let _ = writeln!(self.csv, "{t:.6},{group},{subgroup},{object},{},{bytes}{}", positions.len(), kept_col(positions.len() - dropped.len()));
      }
    }
  }

  /// The live viewer (`edge/live_viewer.py`) reads `arrivals.csv` while it grows.
  pub fn flush(&mut self) {
    let _ = self.csv.flush();
    for w in [&mut self.bin, &mut self.dropped_bin].into_iter().flatten() {
      let _ = w.flush();
    }
  }
}
