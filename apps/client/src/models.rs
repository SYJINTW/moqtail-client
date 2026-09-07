use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub enum RasterizerType {
    #[serde(rename = "Gaussian")]
    Gaussian,
    #[serde(rename = "LAPISGS")]
    LAPISGS,
    /// 傳統三角網格，由 wgpu 光柵化 (不需要 CUDA)
    #[serde(rename = "Mesh")]
    Mesh,
    #[serde(rename = "LMG")]
    LMG,
}

#[derive(Deserialize, Debug, Clone)]
pub struct RasterizerConfig {
    pub backend: RasterizerType,
    // 用 serde_json::Value 來接住所有可能的動態設定
    // 例如 LapisGS 可能有 lod_levels, quantization_bits 等特有參數
    pub parameters: Value, 
}