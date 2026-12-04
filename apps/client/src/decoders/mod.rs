mod raw;
mod gzip;
#[cfg(feature = "draco")]
mod draco;
pub mod ply;

pub use raw::RawDecoder;
pub use gzip::GzipDecoder;
#[cfg(feature = "draco")]
pub use draco::DracoDecoder;
pub use ply::{derive_lmg_gaussians, parse_layer_payload};

use anyhow::Result;
use std::collections::HashMap;

// Decoder: restores the (possibly compressed) bytes from the wire to the format parse_layer_payload takes.
//
// To add a codec: add a file in decoders/ implementing Decoder, declare it with `mod`/`pub use` here,
// register it in DecoderRegistry::new(), and set the layer's `codec` in the metadata JSON to its codec_name().
pub trait Decoder: Send + Sync {
    /// Decodes one payload: wire bytes in, bytes out that parse_layer_payload takes (usually standard PLY).
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>>;

    /// Codec name; must equal the metadata's `codec` string
    fn codec_name(&self) -> &'static str;
}

pub struct DecoderRegistry {
    decoders: HashMap<String, Box<dyn Decoder>>,
}

impl DecoderRegistry {
    pub fn new() -> Self {
        let mut registry = Self { decoders: HashMap::new() };
        registry.register(Box::new(RawDecoder));
        registry.register(Box::new(GzipDecoder));
        #[cfg(feature = "draco")]
        registry.register(Box::new(DracoDecoder));
        registry
    }

    pub fn register(&mut self, decoder: Box<dyn Decoder>) {
        self.decoders.insert(decoder.codec_name().to_string(), decoder);
    }

    pub fn get(&self, codec: &str) -> Option<&dyn Decoder> {
        self.decoders.get(codec).map(|b| b.as_ref())
    }
}