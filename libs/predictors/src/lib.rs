//! Bandwidth estimate and viewport predictor (L3GS, MobiCom'25, arXiv 2504.05517 §3.3-3.4), shared by the client and
//! the server's edge sender. No I/O.

pub mod bandwidth;
pub mod viewport;
pub mod link_rate;
