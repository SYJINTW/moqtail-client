//! Encoding runs on the calling thread (the server runs one encode per batch on a thread of its own): with a thread per
//! stream the caller only waits. Its own test binary, so no other test adds to the process's CPU time.
const ROWS_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/bicycle_tile0_rows_2048.f32");

/// utime + stime in seconds of /proc/<which>/stat (USER_HZ 100)
fn cpu_s(which: &str) -> f64 {
  let s = std::fs::read_to_string(format!("/proc/{which}/stat")).unwrap();
  let f: Vec<&str> = s.rsplit_once(')').unwrap().1.split_whitespace().collect();
  (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

#[test]
fn encode_runs_on_the_calling_thread() {
  let f: Vec<f32> = std::fs::read(ROWS_FIXTURE).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
  let (t0, me0, all0) = (std::time::Instant::now(), cpu_s("thread-self"), cpu_s("self"));
  while t0.elapsed().as_secs_f64() < 1.0 {
    spz_sys::encode(&f[..1024 * spz_sys::ROW_FLOATS], 8, 8).unwrap();
  }
  let share = (cpu_s("thread-self") - me0) / (cpu_s("self") - all0);
  assert!(share > 0.9, "the calling thread did {:.0} % of the process's encoding work", share * 100.0);
}
