use super::Decoder;
use anyhow::Result;

/// 資料本來就沒壓縮，原封不動傳回去。
pub struct RawDecoder;

impl Decoder for RawDecoder {
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        Ok(compressed.to_vec())
    }
    fn codec_name(&self) -> &'static str { "raw" }
}