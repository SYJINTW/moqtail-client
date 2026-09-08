// apps/client/librasterizer-draco.cc
//
// FFI wrapper：把 Draco-for-3DGS 的 point cloud decode API
// 包成一個 C 介面，讓 Rust 可以直接呼叫，全程在記憶體裡完成，不碰磁盤。

#include <cstdint>
#include <cstring>
#include <memory>

#include "draco/compression/decode.h"
#include "draco/io/ply_encoder.h"

extern "C" {

// 解碼一份 .drc bytes，還原成標準 PLY bytes。
//
// 成功時回傳 true，*out_ply 指向一塊由這個函式配置的記憶體（呼叫端用完後
// 必須呼叫 draco_free_buffer 釋放），*out_len 是這塊記憶體的長度。
// 失敗時回傳 false，*out_ply 會被設成 nullptr。
bool draco_decode_pointcloud_to_ply(
    const uint8_t* compressed_data,
    size_t compressed_len,
    uint8_t** out_ply,
    size_t* out_len
) {
    *out_ply = nullptr;
    *out_len = 0;

    // 1. 把輸入 bytes 包成 DecoderBuffer（不複製資料）
    draco::DecoderBuffer buffer;
    buffer.Init(reinterpret_cast<const char*>(compressed_data), compressed_len);

    // 2. 解碼成 PointCloud
    draco::Decoder decoder;
    auto statusor = decoder.DecodePointCloudFromBuffer(&buffer);
    if (!statusor.ok()) {
        return false;
    }
    std::unique_ptr<draco::PointCloud> pc = std::move(statusor).value();
    if (!pc) {
        return false;
    }

    // 3. 把 PointCloud 編碼回標準 PLY bytes（全程記憶體，EncodeToBuffer 不碰磁碟）
    draco::EncoderBuffer out_buffer;
    draco::PlyEncoder ply_encoder;
    if (!ply_encoder.EncodeToBuffer(*pc, &out_buffer)) {
        return false;
    }

    // 4. 把結果複製到一塊新配置的記憶體，回傳給 Rust
    //    （EncoderBuffer 內部的記憶體生命週期跟這個函式綁在一起，
    //     不能直接把指標傳出去，必須複製一份）
    size_t len = out_buffer.size();
    uint8_t* result = new uint8_t[len];
    std::memcpy(result, out_buffer.data(), len);

    *out_ply = result;
    *out_len = len;
    return true;
}

// 釋放 draco_decode_pointcloud_to_ply 配置的記憶體
void draco_free_buffer(uint8_t* ptr) {
    delete[] ptr;
}

} // extern "C"