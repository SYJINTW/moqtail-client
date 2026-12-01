//! Track namespaces that are GS-MoQ's own, not MoQT's: a MoQT relay and client need none of them to carry the scene's
//! tile tracks. Each is an ordinary MoQT track; what is ours is who answers it and what its objects mean.

/// `rate/<sid>`: the relay itself answers a SUBSCRIBE with its QUIC rate toward viewer `<sid>` (`link_rate::LinkRate`
/// objects), for the server-ranked sender; `rate/self.<id>` is the subscriber's own connection (LTS-like client).
pub const RATE_NAMESPACE: &str = "rate";
/// Track-name prefix in `rate/` for the subscriber's own connection.
pub const RATE_SELF_PREFIX: &str = "self.";
/// `edge/<sid>`: the track the server-ranked sender builds for viewer `<sid>` alone, one group per tick.
pub const EDGE_NAMESPACE: &str = "edge";
/// `pose/<sid>`, track `pose`: viewer `<sid>` publishes its poses there for the server-ranked sender.
pub const POSE_NAMESPACE: &str = "pose";
pub const POSE_TRACK: &str = "pose";
