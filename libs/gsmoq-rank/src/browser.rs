//! What the browser runs each frame: the tile quality model at the live pose, `Delivery` priorities, the request decisions.
//! No cap, no client buffer. The Rust client runs the same steps in `policy/client_ranked.rs` `tick`, with a
//! cap, a buffer and `got` read twice (before and after the tick's SUBSCRIBE_OKs; here once for both), and ranks with
//! `TileModel::plan(frame)` when it is not predicting.

use crate::delivery::{Catalog, Delivery, delivery_priorities};
use crate::requests::{Action, Ranking, Requests};
use crate::tile_model::{TileModel, Trace, VisBox};
use anyhow::{Result, bail};

pub struct Ranker {
  model: TileModel,
  cat: Catalog,
  size: Vec<u64>,
  delivery: Delivery,
  requests: Requests,
}

impl Ranker {
  /// `catalog_json`: the dataset's catalog.json; `spec_json`, `model_txt`: its `tile_model_online.json` (or `_extent.json`) and the LightGBM text file that
  /// names; `width`, `height`, `fov_x`: the viewer's image and horizontal field of view (they replace the spec's image size and the
  /// trace). `delivery`: `Rank` or `Share`. `vb`: the boxes of the in-view test, those the model was trained on (`Extent` with
  /// `tile_model_online_extent.json`; a spec that names other boxes is refused).
  pub fn new(
    catalog_json: &str, spec_json: &str, model_txt: &str, width: u32, height: u32, fov_x: f64, delivery: Delivery, vb: VisBox,
  ) -> Result<Self> {
    if !matches!(delivery, Delivery::Rank | Delivery::Share) {
      bail!("{delivery:?}: only rank and share");
    }
    let cat_json: serde_json::Value = serde_json::from_str(catalog_json)?;
    let mut spec: serde_json::Value = serde_json::from_str(spec_json)?;
    spec["width"] = width.into();
    spec["height"] = height.into();
    let model = TileModel::new(spec, model_txt, &cat_json, Trace { camera_angle_x: fov_x, frames: vec![] }, vb)?;
    let cat: Catalog = serde_json::from_value(cat_json)?;
    let n = cat.track_names.len();
    let size = cat.sizes();
    let requests = Requests::new(cat.groups.len(), n, cat.n_layers);
    Ok(Self { model, cat, size, delivery, requests })
  }

  pub fn n_tracks(&self) -> usize {
    self.cat.track_names.len()
  }

  /// SUBSCRIBE_OK arrived for `track`, asked with `prio`.
  pub fn subscribed(&mut self, track: usize, prio: u8) {
    self.requests.subscribed(track, prio);
  }

  /// The actions at camera-to-world pose `c2w` (trace row order, NeRF) with `got[i]` bytes received on track i.
  pub fn tick(&mut self, c2w: &[[f64; 4]; 4], got: &[u64]) -> Vec<Action> {
    let plan = self.model.plan_at(c2w);
    let track = self.requests.tracks(&plan.dir);
    let delivery = match self.delivery {
      Delivery::Rank => None,
      mode => Some(delivery_priorities(mode, 0, &plan.q, &self.cat, &self.size, &track, got, self.requests.asked(), &[])),
    };
    let ranking = Ranking { prio: &plan.prio, dir: &plan.dir, delivery: delivery.as_deref() };
    self.requests.tick(Some(&ranking), |_| unreachable!("a ranking is given"), &self.size, got, self.n_tracks(), |_| true)
  }
}
