//! The browser build (wasm) must give the actions the native build gives: the same `Ranker` run over the first 30 poses of a camera
//! path of the Bicycle dataset with bytes received growing, against `testdata/bicycle_actions.json` (written by the native build).
//!   native:  cargo test -p gsmoq-rank-wasm
//!   wasm:    wasm-pack test --node libs/gsmoq-rank-wasm
//!   rewrite: GSMOQ_TRACE=<camera path .json> cargo test -p gsmoq-rank-wasm write_fixture -- --ignored
//! Data: GS-MOQT/data/bicycle_client_tiles_energy_surface_spz8-8/ (catalog.json, tile_model_online_view_margins.json = ours' model, the page's
//! default: ranked without the box test, its inputs the box's angles to the view's sides, so the trigonometry must agree too; and the LightGBM file it names).
//! Needs that data, which is outside this repo: the whole file is compiled only with `--features gsmoq-data` (add it to the commands above),
//! so `cargo test --workspace` builds on a clone without it.

#![cfg(feature = "gsmoq-data")]

use gsmoq_rank_wasm::Ranker;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

const CATALOG: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../data/bicycle_client_tiles_energy_surface_spz8-8/catalog.json"));
const SPEC: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../data/bicycle_client_tiles_energy_surface_spz8-8/tile_model_online_view_margins.json"));
const MODEL: &str = include_str!(concat!(
  env!("CARGO_MANIFEST_DIR"),
  "/../../../data/large_scene_prep/bicycle/tile_model_client_energy_view_margins/surface_area_weight_per_tile.txt"
));
const FIXTURE: &str = include_str!("../testdata/bicycle_actions.json");
const POSES: usize = 30;
/// Camera path in the fixture: image and field of view of the viewer
const VIEW: (u32, u32) = (1600, 1600);

/// Bytes received per track at tick t: nothing for two ticks, then each track a different, growing amount.
fn got(t: usize, n: usize) -> Vec<f64> {
  (0..n).map(|i| (t.saturating_sub(2) * (1 + i % 7) * 30_000) as f64).collect()
}

/// Runs the ticks; a SUBSCRIBE answered at the next tick.
fn run(poses: &[Vec<f64>], fov_x: f64) -> Vec<Vec<i32>> {
  let mut r = Ranker::new(CATALOG, SPEC, MODEL, VIEW.0, VIEW.1, fov_x, None, None).unwrap_or_else(|_| panic!("ranker"));
  let mut out: Vec<Vec<i32>> = vec![];
  for (t, pose) in poses.iter().enumerate() {
    if let Some(prev) = out.last() {
      for a in prev.chunks(3).filter(|a| a[0] == 0) {
        r.subscribed(a[1] as usize, a[2] as u8, t as f64, 0.0);
      }
    }
    out.push(r.tick(t as f64, pose, &got(t, r.n_tracks())).unwrap_or_else(|_| panic!("tick")));
  }
  out
}

fn check() {
  let fx: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
  let poses: Vec<Vec<f64>> = serde_json::from_value(fx["poses"].clone()).unwrap();
  let want: Vec<Vec<i32>> = serde_json::from_value(fx["actions"].clone()).unwrap();
  assert_eq!(poses.len(), POSES);
  assert_eq!(run(&poses, fx["fov_x"].as_f64().unwrap()), want);
  let kinds: Vec<i32> = want.iter().flat_map(|a| a.chunks(3).map(|c| c[0])).collect();
  assert!(kinds.contains(&0) && kinds.contains(&1), "fixture has SUBSCRIBEs and REQUEST_UPDATEs");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_actions_equal_the_fixture() {
  check();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore]
fn write_fixture() {
  let t: serde_json::Value = serde_json::from_reader(std::fs::File::open(std::env::var("GSMOQ_TRACE").unwrap()).unwrap()).unwrap();
  let fov_x = t["camera_angle_x"].as_f64().unwrap();
  let poses: Vec<Vec<f64>> = t["frames"].as_array().unwrap()[..POSES]
    .iter()
    .map(|f| f["transform_matrix"].as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap())).collect())
    .collect();
  let actions = run(&poses, fov_x);
  let fx = serde_json::json!({"trace": std::env::var("GSMOQ_TRACE").unwrap(), "fov_x": fov_x, "poses": poses, "actions": actions});
  std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/bicycle_actions.json"), serde_json::to_string(&fx).unwrap()).unwrap();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm_actions_equal_the_fixture() {
  check();
}
