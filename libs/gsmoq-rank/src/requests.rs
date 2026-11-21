//! The client-ranked request decisions of one tick: which track gets a SUBSCRIBE, which a REQUEST_UPDATE, with what priority.
//! Pure state machine, no transport: `apps/client` (`policy/client_ranked.rs`) and the browser (`libs/gsmoq-rank-wasm`) drive it
//! and carry the actions out.
//!
//! Per track: missing -> SUBSCRIBE; downloading -> REQUEST_UPDATE when the priority changed; complete -> nothing.

/// One tick's decision for one track, in the order the tracks were visited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
  /// Send SUBSCRIBE with this subscriber priority.
  Subscribe { track: usize, prio: u8 },
  /// Send REQUEST_UPDATE: the priority of a downloading track changed to this.
  Update { track: usize, prio: u8 },
  /// A downloading track keeps this priority (nothing to send; `priorities.csv` logs it).
  Keep { track: usize, prio: u8 },
}

/// The tile ranking of one tick (`TileModel::plan_at`, `Plan`) and, per track, the delivery's priority (`delivery_priorities`).
pub struct Ranking<'a> {
  /// MoQ priority per tile
  pub prio: &'a [u8],
  /// the layer (order) to take per tile
  pub dir: &'a [usize],
  /// priority per track for `--delivery` (None = not requested now); None here: each track takes its tile's `prio`
  pub delivery: Option<&'a [Option<u8>]>,
}

pub struct Requests {
  n_layers: usize,
  /// SUBSCRIBE sent
  asked: Vec<bool>,
  /// layer taken per tile, fixed once subscribed
  chosen: Vec<Option<usize>>,
  /// priority in force per track once SUBSCRIBE_OK arrived (None = not subscribed)
  sub_prio: Vec<Option<u8>>,
}

impl Requests {
  /// `n_tiles` tiles of `n_layers` tracks each; the track of tile g, layer l is `g * n_layers + l`.
  pub fn new(n_tiles: usize, n_tracks: usize, n_layers: usize) -> Self {
    assert_eq!(n_tracks, n_tiles * n_layers);
    Self { n_layers, asked: vec![false; n_tracks], chosen: vec![None; n_tiles], sub_prio: vec![None; n_tracks] }
  }

  /// SUBSCRIBE sent per track.
  pub fn asked(&self) -> &[bool] {
    &self.asked
  }

  /// Layer taken per tile (None = not picked yet).
  pub fn chosen(&self) -> &[Option<usize>] {
    &self.chosen
  }

  /// The track taken per tile: the layer already chosen, else `dir`'s.
  pub fn tracks(&self, dir: &[usize]) -> Vec<usize> {
    (0..self.chosen.len()).map(|g| g * self.n_layers + self.chosen[g].unwrap_or(dir[g])).collect()
  }

  #[cfg(test)]
  fn is_subscribed(&self, track: usize) -> bool {
    self.sub_prio[track].is_some()
  }

  /// SUBSCRIBE_OK arrived for `track`, which was asked with `prio`.
  pub fn subscribed(&mut self, track: usize, prio: u8) {
    self.sub_prio[track] = Some(prio);
  }

  /// `track` was unsubscribed (buffer eviction): it counts as never requested, so its layer is picked again.
  pub fn evicted(&mut self, track: usize) {
    self.sub_prio[track] = None;
    self.asked[track] = false;
    self.chosen[track / self.n_layers] = None;
  }

  /// One request-loop tick. `ranking`: None without a tile ranking, then `fallback(tile)` is each tile's priority (MoQSplat Eq. 1);
  /// `size`, `got`: bytes of each track and bytes received; `cap`: limit on tracks asked and not complete (the track count = no
  /// limit); `admit(track)`: whether the client buffer takes a track about to be asked (true = it will be: the buffer books it
  /// before the next track is looked at). Tracks are visited most urgent tile first.
  pub fn tick(
    &mut self, ranking: Option<&Ranking>, fallback: impl Fn(usize) -> u8, size: &[u64], got: &[u64], cap: usize,
    mut admit: impl FnMut(usize) -> bool,
  ) -> Vec<Action> {
    let n = self.asked.len();
    let complete = |s: &Self, i: usize| s.sub_prio[i].is_some() && got[i] >= size[i];
    let mut slots = if cap >= n { usize::MAX } else { cap.saturating_sub((0..n).filter(|&i| self.asked[i] && !complete(self, i)).count()) };
    let mut order: Vec<usize> = (0..n).collect();
    if let Some(r) = ranking {
      order.sort_by_key(|&i| r.prio[i / self.n_layers]); // most urgent SUBSCRIBE first
    }
    let mut actions = vec![];
    for i in order {
      let (g, l) = (i / self.n_layers, i % self.n_layers);
      if let Some(r) = ranking {
        if *self.chosen[g].get_or_insert(r.dir[g]) != l {
          continue;
        }
      }
      let prio = match ranking {
        Some(Ranking { delivery: Some(d), .. }) => match d[i] {
          Some(p) => p,
          None if self.sub_prio[i].is_none() && !self.asked[i] => {
            self.chosen[g] = None; // not requested yet: the layer is picked when it is
            continue;
          }
          None => 255, // complete
        },
        Some(r) => r.prio[g],
        None => fallback(g),
      };
      match self.sub_prio[i] {
        None if self.asked[i] => {} // waiting for SUBSCRIBE_OK
        None if slots == 0 => {
          self.chosen[g] = None; // over the limit: the layer is picked when it goes out
        }
        None if !admit(i) => {
          self.chosen[g] = None; // buffer full and this track would be the next victim
        }
        None => {
          if slots != usize::MAX {
            slots -= 1; // slots > 0 here
          }
          self.asked[i] = true;
          actions.push(Action::Subscribe { track: i, prio });
        }
        Some(old) => {
          // changed priority on a track still downloading: REQUEST_UPDATE
          if got[i] < size[i] {
            if prio != old {
              self.sub_prio[i] = Some(prio);
              actions.push(Action::Update { track: i, prio });
            } else {
              actions.push(Action::Keep { track: i, prio });
            }
          }
        }
      }
    }
    actions
  }
}

#[cfg(test)]
mod tests {
  use super::{Action::*, Ranking, Requests};

  /// 3 tiles x 2 layers = 6 tracks of 100 bytes; tile 0 is the least urgent (prio 200), tile 2 the most (0).
  const PRIO: [u8; 3] = [200, 100, 0];
  const SIZE: [u64; 6] = [100; 6];
  const NONE: [u64; 6] = [0; 6];

  fn rank<'a>(dir: &'a [usize; 3], delivery: Option<&'a [Option<u8>]>) -> Ranking<'a> {
    Ranking { prio: &PRIO, dir, delivery }
  }

  #[test]
  fn most_urgent_subscribe_first_in_the_layer_the_ranking_names() {
    let mut r = Requests::new(3, 6, 2);
    let a = r.tick(Some(&rank(&[0, 1, 0], None)), |_| 128, &SIZE, &NONE, 6, |_| true);
    assert_eq!(a, vec![Subscribe { track: 4, prio: 0 }, Subscribe { track: 3, prio: 100 }, Subscribe { track: 0, prio: 200 }]);
    assert_eq!(r.asked(), &[true, false, false, true, true, false]);
  }

  #[test]
  fn slots_cap_the_tracks_asked_and_not_complete() {
    let mut r = Requests::new(3, 6, 2);
    let rk = rank(&[0, 0, 0], None);
    // admit is asked only about a track that has a slot and was not asked yet
    let mut admitted = vec![];
    let mut admit = |t: usize| {
      admitted.push(t);
      true
    };
    let a = r.tick(Some(&rk), |_| 128, &SIZE, &NONE, 2, &mut admit);
    assert_eq!(a, vec![Subscribe { track: 4, prio: 0 }, Subscribe { track: 2, prio: 100 }]);
    // both asked, none complete: no slot
    assert!(r.tick(Some(&rk), |_| 128, &SIZE, &NONE, 2, &mut admit).is_empty());
    // the cap is not met while a track is complete: the third goes
    r.subscribed(4, 0);
    let mut got = NONE;
    got[4] = 100;
    assert_eq!(r.tick(Some(&rk), |_| 128, &SIZE, &got, 2, &mut admit), vec![Subscribe { track: 0, prio: 200 }]);
    assert_eq!(admitted, vec![4, 2, 0]);
  }

  #[test]
  fn layer_is_fixed_once_subscribed_and_picked_again_when_not_requested() {
    let mut r = Requests::new(3, 6, 2);
    r.tick(Some(&rank(&[1, 1, 1], None)), |_| 128, &SIZE, &NONE, 1, |_| true); // only tile 2 (layer 1) fits
    assert_eq!(r.chosen()[..2], [None, None]);
    assert_eq!(r.chosen()[2], Some(1));
    // the ranking now names layer 0 everywhere: tile 2 keeps layer 1, tile 1 (over the limit before) follows the new ranking
    let a = r.tick(Some(&rank(&[0, 0, 0], None)), |_| 128, &SIZE, &NONE, 2, |_| true);
    assert_eq!(a, vec![Subscribe { track: 2, prio: 100 }]);
    assert_eq!((r.chosen()[1], r.chosen()[2]), (Some(0), Some(1)));
    // a refused track does not keep its layer either
    let mut r = Requests::new(3, 6, 2);
    r.tick(Some(&rank(&[1, 1, 1], None)), |_| 128, &SIZE, &NONE, 6, |_| false);
    assert_eq!(r.chosen(), &[None, None, None][..]);
    // an evicted track is picked again
    let mut r = Requests::new(3, 6, 2);
    r.tick(Some(&rank(&[0, 0, 0], None)), |_| 128, &SIZE, &NONE, 6, |_| true);
    r.subscribed(4, 0);
    r.evicted(4);
    assert!(!r.asked()[4] && !r.is_subscribed(4) && r.chosen()[2].is_none());
    let a = r.tick(Some(&rank(&[1, 1, 1], None)), |_| 128, &SIZE, &NONE, 6, |_| true);
    assert!(a.contains(&Subscribe { track: 5, prio: 0 }));
  }

  #[test]
  fn update_only_on_change_and_only_while_downloading() {
    let mut r = Requests::new(3, 3, 1);
    let (dir, size) = ([0, 0, 0], [100; 3]);
    let rk = |p: &'static [u8; 3]| Ranking { prio: p, dir: &dir, delivery: None };
    const SWAPPED: [u8; 3] = [0, 100, 200];
    assert_eq!(r.tick(Some(&rk(&PRIO)), |_| 128, &size, &[0; 3], 3, |_| true).len(), 3);
    for (i, p) in PRIO.iter().enumerate() {
      r.subscribed(i, *p);
    }
    // unchanged: kept, nothing to send
    assert!(r.tick(Some(&rk(&PRIO)), |_| 128, &size, &[10; 3], 3, |_| true).iter().all(|a| matches!(a, Keep { .. })));
    // tile 0 now the most urgent, tile 2 the least: REQUEST_UPDATE for both, a keep for tile 1
    let a = r.tick(Some(&rk(&SWAPPED)), |_| 128, &size, &[10; 3], 3, |_| true);
    assert_eq!(a, vec![Update { track: 0, prio: 0 }, Keep { track: 1, prio: 100 }, Update { track: 2, prio: 200 }]);
    // the new priority is the one in force
    assert!(r.tick(Some(&rk(&SWAPPED)), |_| 128, &size, &[10; 3], 3, |_| true).iter().all(|a| matches!(a, Keep { .. })));
    // a complete track: no update, no keep
    assert!(r.tick(Some(&rk(&PRIO)), |_| 128, &size, &[100; 3], 3, |_| true).is_empty());
  }

  #[test]
  fn delivery_priority_none_is_255_for_a_track_already_asked_and_unrequested_otherwise() {
    let mut r = Requests::new(2, 2, 1);
    let dir = [0, 0];
    let prio = [0, 100];
    let d = [Some(7), None];
    let rk = Ranking { prio: &prio, dir: &dir, delivery: Some(&d) };
    // track 1 has no delivery priority and was never asked: skipped, its layer not kept
    assert_eq!(r.tick(Some(&rk), |_| 128, &[100; 2], &[0; 2], 2, |_| true), vec![Subscribe { track: 0, prio: 7 }]);
    assert_eq!(r.chosen(), &[Some(0), None][..]);
    // asked and subscribed, then the delivery drops it (complete on its side): priority 255
    r.subscribed(0, 7);
    let d = [None, None];
    let rk = Ranking { prio: &prio, dir: &dir, delivery: Some(&d) };
    assert_eq!(r.tick(Some(&rk), |_| 128, &[100; 2], &[50; 2], 2, |_| true), vec![Update { track: 0, prio: 255 }]);
  }

  #[test]
  fn without_a_ranking_every_tile_takes_the_fallback_priority_in_track_order() {
    let mut r = Requests::new(2, 2, 1);
    let a = r.tick(None, |g| 10 * g as u8, &[100; 2], &[0; 2], 2, |_| true);
    assert_eq!(a, vec![Subscribe { track: 0, prio: 0 }, Subscribe { track: 1, prio: 10 }]);
  }
}
