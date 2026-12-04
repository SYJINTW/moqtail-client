//! GS-MoQ's client-side ranking, shared by the Rust client (`apps/client`) and the browser (`libs/gsmoq-rank-wasm`): the tile
//! quality model (`tile_model`), the per-track delivery priorities and MoQSplat Eq. 1 (`delivery`), the request decisions of a
//! tick (`requests`), the client buffer's decisions (`buffer`), whole-tile requests (`whole_tile`) and the online ranker the browser
//! drives (`browser`). No transport, no
//! runtime, no disk in the core: it compiles for wasm32-unknown-unknown.

pub mod browser;
pub mod buffer;
pub mod delivery;
pub mod logs;
pub mod requests;
pub mod tile_model;
pub mod whole_tile;
