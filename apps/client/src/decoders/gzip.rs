use super::Decoder;
use anyhow::Result;
use flate2::read::GzDecoder;
use std::io::Read;

pub struct GzipDecoder;

impl Decoder for GzipDecoder {
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        let mut decoder = GzDecoder::new(compressed);
        let mut decompressed = Vec::new();
        decoder.read_to_end(&mut decompressed)
            .map_err(|e| anyhow::anyhow!("gzip 解壓縮失敗: {}", e))?;
        Ok(decompressed)
    }
    fn codec_name(&self) -> &'static str { "gzip" }
}