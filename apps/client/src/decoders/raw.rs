use super::Decoder;
use anyhow::Result;

/// Data is not compressed; returned unchanged.
pub struct RawDecoder;

impl Decoder for RawDecoder {
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        Ok(compressed.to_vec())
    }
    fn codec_name(&self) -> &'static str { "raw" }
}