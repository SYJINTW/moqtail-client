//! JS API of the browser's GS-MoQ ranking (one copy of the logic: `libs/gsmoq-rank`).

use gsmoq_rank::delivery::Delivery;
use gsmoq_rank::browser::Ranker as Inner;
use gsmoq_rank::requests::Action;
use gsmoq_rank::tile_model::VisBox;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Ranker(Inner);

#[wasm_bindgen]
impl Ranker {
  /// `delivery`: "share" (default) or "rank". `vis_box`: "cell" (default) or "extent", the boxes the spec's model was
  /// trained on (`tile_model_online_extent.json`).
  #[wasm_bindgen(constructor)]
  pub fn new(
    catalog_json: &str, spec_json: &str, model_txt: &str, width: u32, height: u32, fov_x: f64, delivery: Option<String>,
    vis_box: Option<String>,
  ) -> Result<Ranker, JsError> {
    let delivery = match delivery.as_deref().unwrap_or("share") {
      "share" => Delivery::Share,
      "rank" => Delivery::Rank,
      d => return Err(JsError::new(&format!("delivery {d}: only share and rank"))),
    };
    let vb = VisBox::parse(vis_box.as_deref().unwrap_or("cell")).map_err(|e| JsError::new(&format!("{e:#}")))?;
    Ok(Ranker(Inner::new(catalog_json, spec_json, model_txt, width, height, fov_x, delivery, vb).map_err(|e| JsError::new(&format!("{e:#}")))?))
  }

  /// Flat triples [kind, track, prio]: kind 0 = SUBSCRIBE, 1 = REQUEST_UPDATE. `t`: s since the session started (the logs' time);
  /// `c2w`: 16 values, row-major 4x4 NeRF camera-to-world; `got`: bytes received per track.
  pub fn tick(&mut self, t: f64, c2w: &[f64], got: &[f64]) -> Result<Vec<i32>, JsError> {
    if c2w.len() != 16 || got.len() != self.0.n_tracks() {
      return Err(JsError::new(&format!("tick: {} pose values (16), {} tracks received (n_tracks {})", c2w.len(), got.len(), self.0.n_tracks())));
    }
    let pose = std::array::from_fn(|r| std::array::from_fn(|c| c2w[4 * r + c]));
    let got: Vec<u64> = got.iter().map(|&b| b as u64).collect();
    Ok(
      self
        .0
        .tick(t, &pose, &got)
        .into_iter()
        .filter_map(|a| match a {
          Action::Subscribe { track, prio } => Some([0, track as i32, prio as i32]),
          Action::Update { track, prio } => Some([1, track as i32, prio as i32]),
          Action::Keep { .. } => None,
        })
        .flatten()
        .collect(),
    )
  }

  /// The SUBSCRIBE of `track` failed: it is asked again.
  pub fn failed(&mut self, track: usize) {
    self.0.failed(track)
  }

  /// At most `n` requests open at once, the most urgent tracks first.
  pub fn set_max_requests(&mut self, n: usize) {
    self.0.set_max_requests(n)
  }

  /// A limit on what the page holds, MB of decoded Gaussians; eviction per MoQ object as ours.
  pub fn set_buffer(&mut self, mb: f64) -> Result<(), JsError> {
    self.0.set_buffer(mb).map_err(|e| JsError::new(&format!("{e:#}")))
  }

  /// An object arrived (`t` s, `rows` Gaussians in `bytes`): false = drop it.
  pub fn object(&mut self, t: f64, track: usize, object: u32, rows: u32, bytes: u32) -> bool {
    self.0.object(t, track, object as u64, rows as u64, bytes as u64)
  }

  /// The viewer's pose at `t` s, for the viewport predictor the buffer's step uses.
  pub fn see(&mut self, t: f64, c2w: &[f64]) -> Result<(), JsError> {
    if c2w.len() != 16 {
      return Err(JsError::new(&format!("see: {} pose values (16)", c2w.len())));
    }
    self.0.see(t, &std::array::from_fn(|r| std::array::from_fn(|c| c2w[4 * r + c])));
    Ok(())
  }

  /// The buffer's step before `tick`. Flat pairs [track, from_object]: the page removes that track's objects from that one on and
  /// ends its SUBSCRIBE.
  pub fn evict(&mut self, t: f64, c2w: &[f64]) -> Result<Vec<i32>, JsError> {
    if c2w.len() != 16 {
      return Err(JsError::new(&format!("evict: {} pose values (16)", c2w.len())));
    }
    let pose = std::array::from_fn(|r| std::array::from_fn(|c| c2w[4 * r + c]));
    Ok(self.0.evict(t, &pose).into_iter().flat_map(|e| [e.track as i32, e.from_object as i32]).collect())
  }

  /// The object a SUBSCRIBE of `track` sent now starts at.
  pub fn first_object(&mut self, track: usize) -> u32 {
    self.0.first_object(track) as u32
  }

  /// The request of `track`, sent at `t_sent` s as request `request_id`, was answered.
  pub fn subscribed(&mut self, track: usize, prio: u8, t_sent: f64, request_id: f64) {
    self.0.subscribed(track, prio, t_sent, request_id as u64);
  }

  /// The Rust client's logs from now on (call after `set_buffer`).
  pub fn enable_logs(&mut self) {
    self.0.enable_logs();
  }

  /// The log rows since the last call: flat pairs [file name, text].
  pub fn take_logs(&mut self) -> Vec<String> {
    self.0.take_logs().into_iter().flat_map(|(f, s)| [f.to_string(), s]).collect()
  }

  pub fn n_tracks(&self) -> usize {
    self.0.n_tracks()
  }
}
