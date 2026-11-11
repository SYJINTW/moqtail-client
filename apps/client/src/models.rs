use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub enum RasterizerType {
    #[serde(rename = "Gaussian")]
    Gaussian,
    #[serde(rename = "LAPISGS")]
    LAPISGS,
    /// Triangle mesh rasterized by wgpu (no CUDA)
    #[serde(rename = "Mesh")]
    Mesh,
    #[serde(rename = "LMG")]
    LMG,
}

#[derive(Deserialize, Debug, Clone)]
pub struct RasterizerConfig {
    pub backend: RasterizerType,
    // all other renderer-specific settings, e.g. LapisGS lod_levels, quantization_bits
    pub parameters: Value, 
}