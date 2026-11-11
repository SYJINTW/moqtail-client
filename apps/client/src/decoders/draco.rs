use super::Decoder;
use anyhow::Result;

unsafe extern "C" {
    fn draco_decode_pointcloud_to_ply(
        compressed_data: *const u8,
        compressed_len: usize,
        out_ply: *mut *mut u8,
        out_len: *mut usize,
    ) -> bool;

    fn draco_free_buffer(ptr: *mut u8);
}

pub struct DracoDecoder;

impl Decoder for DracoDecoder {
    fn decode(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;

        let ok = unsafe {
            draco_decode_pointcloud_to_ply(
                compressed.as_ptr(),
                compressed.len(),
                &mut out_ptr,
                &mut out_len,
            )
        };

        if !ok || out_ptr.is_null() {
            anyhow::bail!("Draco 解碼失敗（可能是輸入資料損壞或格式不符）");
        }

        // copy the C++-allocated buffer into a Vec<u8>, then free it
        let result = unsafe { std::slice::from_raw_parts(out_ptr, out_len).to_vec() };
        unsafe { draco_free_buffer(out_ptr); }

        Ok(result)
    }

    fn codec_name(&self) -> &'static str { "draco" }
}