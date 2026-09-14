mod raw;
mod gzip;
mod draco;
pub mod ply;

pub use raw::RawDecoder;
pub use gzip::GzipDecoder;
pub use draco::DracoDecoder;
pub use ply::{derive_lmg_gaussians, parse_layer_payload};

use anyhow::Result;
use std::collections::HashMap;

// =========================================================
// Decoder：把線上收到的（可能壓縮過的）bytes 還原成可以直接餵給
// parse_layer_payload 的原始格式 bytes。
//
// 要新增一個 codec，照這個步驟：
//   1. 在 decoders/ 底下新增一個檔案（例如 draco.rs），實作 Decoder trait
//   2. 在這個檔案上面 `mod draco;` `pub use draco::DracoDecoder;`
//   3. 在 DecoderRegistry::new() 裡 register 進去
//   4. metadata JSON 裡把對應 layer 的 `codec` 欄位設成你的 codec_name()
// 不需要碰 network engine、渲染器、gating 任何一層的邏輯。
// =========================================================
pub trait Decoder: Send + Sync {
    /// 解碼一份 payload。輸入是網路收到的原始 bytes，輸出是還原後、
    /// 可以直接交給 parse_layer_payload 的 bytes（通常就是標準 PLY）。
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>>;

    /// 這個 decoder 對應的 codec 名稱，要跟 metadata 裡的 `codec` 欄位字串一致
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