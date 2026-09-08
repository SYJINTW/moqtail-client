// test_draco.cc
#include <cstdio>
#include <cstdint>
#include <vector>
#include <fstream>

extern "C" {
    bool draco_decode_pointcloud_to_ply(
        const uint8_t* compressed_data,
        size_t compressed_len,
        uint8_t** out_ply,
        size_t* out_len
    );
    void draco_free_buffer(uint8_t* ptr);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("用法: %s <path_to_drc_file>\n", argv[0]);
        return 1;
    }

    std::ifstream file(argv[1], std::ios::binary);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    printf("讀入 %zu bytes\n", data.size());

    uint8_t* out_ply = nullptr;
    size_t out_len = 0;

    printf("呼叫 draco_decode_pointcloud_to_ply...\n");
    bool ok = draco_decode_pointcloud_to_ply(data.data(), data.size(), &out_ply, &out_len);
    printf("回傳結果: ok=%d, out_len=%zu\n", ok, out_len);

    if (ok && out_ply) {
        printf("前 100 bytes:\n%.100s\n", out_ply);
        draco_free_buffer(out_ply);
        printf("釋放成功\n");
    }

    return 0;
}