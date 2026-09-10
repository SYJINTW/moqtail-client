#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "cuda_rasterizer/rasterizer.h"

// #define CUDA_CHECK(call) \
//     do { \
//         cudaError_t err = call; \
//         if (err != cudaSuccess) { \
//             std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err) \
//                        << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
//         } \
//     } while (0)

namespace
{
    std::mutex gpu_mutex; // 用來防止「正在拷貝資料」時「又同時去渲染它」
    size_t current_num_points = 0;
    int sh_degree_global = 3;

    // Rust 傳進來的 AoS 原始資料
    float *d_raw_aos_data = nullptr;

    // 官方 Rasterizer 需要的 SoA 獨立陣列
    float *d_means3D = nullptr;
    float *d_shs = nullptr;
    float *d_opacities = nullptr;
    float *d_scales = nullptr;
    float *d_rotations = nullptr;

    // [LMG]：深度背景值
    float *d_depth_background = nullptr;

    // 官方 Rasterizer 需要的額外陣列
    int *d_radii = nullptr;
    float *d_depth = nullptr; // 專門用來接深度圖的陣列

    // 官方 Rasterizer 輸出的 Float 影像 (C, H, W)
    float *d_render_out_float = nullptr;

    // [LMG] 用來接收 mesh 渲染出的 RGB (host 傳進來是 uint8, H,W,C 排列)
    uint8_t *d_mesh_rgb_u8 = nullptr;

    // [LMG] 獨立的 Workspace 記憶體緩衝區 (grow-only，跨幀重複使用，不再每幀 malloc/free)
    char *d_geom_buffer = nullptr;
    size_t geom_buffer_size = 0;
    char *d_bin_buffer = nullptr;
    size_t bin_buffer_size = 0;
    char *d_img_buffer = nullptr;
    size_t img_buffer_size = 0;

    // 每幀固定大小的 Workspace (相機參數 / 背景色 / RGB 輸出)，同樣在 init 時配置一次
    float *d_cam_pos = nullptr;
    float *d_view_matrix = nullptr;
    float *d_full_proj_matrix = nullptr;
    float *d_bg_color = nullptr;
    uint8_t *d_temp_rgb = nullptr;

    // 記錄我們一開始在 init_gpu_memory 申請的最大容量，防止溢位
    size_t max_capacity_points = 0;

    // 只有在需要的空間比目前保留的還大時，才重新配置；否則直接複用舊的 buffer。
    // 對齊官方 3DGS binding 裡 resizeFunctional 的做法。
    char *resize_buffer(char *&buffer, size_t &current_size, size_t required_size)
    {
        if (required_size > current_size)
        {
            if (buffer != nullptr)
            {
                cudaFree(buffer);
            }
            cudaMalloc((void **)&buffer, required_size);
            current_size = required_size;
        }
        return buffer;
    }

    // ==========================================
    // Kernel 1: 將 AoS 解包成 SoA (GPU 平行處理)
    // ==========================================
    __global__ void unpack_aos_to_soa_kernel(
        int start_idx,
        int num_new_points,
        int floats_per_point,
        const float *__restrict__ aos_data,
        float *__restrict__ means3D,
        float *__restrict__ shs,
        float *__restrict__ opacities,
        float *__restrict__ scales,
        float *__restrict__ rotations)
    {
        // 計算這是這次「新進來」的第幾個點
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= num_new_points)
            return;

        // 計算在 SoA 全域陣列中的絕對位置
        int idx = start_idx + tid;

        // 計算從 AoS 讀取時的絕對記憶體偏移量
        int base = idx * floats_per_point;

        // 1. 座標 (3 floats)
        means3D[idx * 3 + 0] = aos_data[base + 0];
        means3D[idx * 3 + 1] = aos_data[base + 1];
        means3D[idx * 3 + 2] = aos_data[base + 2];
        int offset = 3;

        // 2. SH 顏色 (取出 f_dc 與 f_rest)
        // DC 部分 (3個 float: DC_R, DC_G, DC_B)
        shs[idx * 48 + 0] = aos_data[base + offset + 0];
        shs[idx * 48 + 1] = aos_data[base + offset + 1];
        shs[idx * 48 + 2] = aos_data[base + offset + 2];
        offset += 3; // 跳過前 51 個浮點數 (3 pos + 48 SH)

        // Rest 部分 (45個 float)
        // 3 個 order
        for (int i = 0; i < 15; ++i)
        {
            shs[idx * 48 + 3 + i * 3 + 0] = aos_data[base + offset + i];      // R 通道
            shs[idx * 48 + 3 + i * 3 + 1] = aos_data[base + offset + 15 + i]; // G 通道
            shs[idx * 48 + 3 + i * 3 + 2] = aos_data[base + offset + 30 + i]; // B 通道
        }
        offset += 45; // 跳過 45 個浮點數 (f_rest)

        // 3. 透明度 (1 float)
        // opacities[idx] = aos_data[base + offset];
        float raw_opacity = aos_data[base + offset + 0];
        opacities[idx] = 1.0f / (1.0f + expf(-raw_opacity));
        offset += 1;

        // 4. 縮放 (3 floats)
        scales[idx * 3 + 0] = max(expf(aos_data[base + offset + 0]), 1e-5f);
        scales[idx * 3 + 1] = max(expf(aos_data[base + offset + 1]), 1e-5f);
        scales[idx * 3 + 2] = max(expf(aos_data[base + offset + 2]), 1e-5f);
        offset += 3;

        // 5. 旋轉四元數 (4 floats)
        float q0 = aos_data[base + offset + 0];
        float q1 = aos_data[base + offset + 1];
        float q2 = aos_data[base + offset + 2];
        float q3 = aos_data[base + offset + 3];
        float norm = sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        // 避免除以零的保護機制
        if (norm > 0.0f)
        {
            rotations[idx * 4 + 0] = q0 / norm;
            rotations[idx * 4 + 1] = q1 / norm;
            rotations[idx * 4 + 2] = q2 / norm;
            rotations[idx * 4 + 3] = q3 / norm;
        }
        else
        {
            rotations[idx * 4 + 0] = 1.0f; // 預設單位四元數
            rotations[idx * 4 + 1] = 0.0f;
            rotations[idx * 4 + 2] = 0.0f;
            rotations[idx * 4 + 3] = 0.0f;
        }
        offset += 4;
    }

    // ==========================================
    // Kernel 2: 將 Float (C,H,W) 轉為 RGB uint8 (H,W,C)
    // ==========================================
    __global__ void convert_image_format_kernel(
        int width, int height,
        const float *__restrict__ float_in, // [3, H, W]
        uint8_t *__restrict__ rgb_out)      // [H, W, 3]
    {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
            return;

        int area = width * height;

        // 讀取 R, G, B (數值 0.0 ~ 1.0)
        float r = float_in[0 * area + y * width + x];
        float g = float_in[1 * area + y * width + x];
        float b = float_in[2 * area + y * width + x];

        // 寫入 Rust 的 Buffer
        int out_idx = (y * width + x) * 3;
        rgb_out[out_idx + 0] = min(max(int(r * 255.0f), 0), 255);
        rgb_out[out_idx + 1] = min(max(int(g * 255.0f), 0), 255);
        rgb_out[out_idx + 2] = min(max(int(b * 255.0f), 0), 255);
    }

    // 一個用來在純 RGB Array 上畫出七段顯示器數字的輔助函式
    void draw_digit(int digit, int offset_x, int offset_y, int scale, uint8_t *buffer, int width, int height)
    {
        // 定義 0-9 每個數字需要的 7 個線段 (Top, TopLeft, TopRight, Middle, BottomLeft, BottomRight, Bottom)
        // 1 表示該線段要亮
        const int segments[10][7] = {
            {1, 1, 1, 0, 1, 1, 1}, // 0
            {0, 0, 1, 0, 0, 1, 0}, // 1
            {1, 0, 1, 1, 1, 0, 1}, // 2
            {1, 0, 1, 1, 0, 1, 1}, // 3
            {0, 1, 1, 1, 0, 1, 0}, // 4
            {1, 1, 0, 1, 0, 1, 1}, // 5
            {1, 1, 0, 1, 1, 1, 1}, // 6
            {1, 0, 1, 0, 0, 1, 0}, // 7
            {1, 1, 1, 1, 1, 1, 1}, // 8
            {1, 1, 1, 1, 0, 1, 1}  // 9
        };

        if (digit < 0 || digit > 9)
            return;

        // 線段的位置和長寬比例
        int th = 2 * scale;   // 線段粗細 (Thickness)
        int len = 10 * scale; // 線段長度 (Length)

        // 定義 7 個線段的矩形區域 (x, y, w, h)
        int rects[7][4] = {
            {0, 0, len, th},               // Top
            {0, 0, th, len},               // TopLeft
            {len - th, 0, th, len},        // TopRight
            {0, len - th, len, th},        // Middle
            {0, len - th, th, len},        // BottomLeft
            {len - th, len - th, th, len}, // BottomRight
            {0, 2 * len - 2 * th, len, th} // Bottom
        };

        // 將要亮的線段畫到 Buffer 上
        for (int i = 0; i < 7; ++i)
        {
            if (segments[digit][i])
            {
                int rx = offset_x + rects[i][0];
                int ry = offset_y + rects[i][1];
                int rw = rects[i][2];
                int rh = rects[i][3];

                for (int dy = 0; dy < rh; ++dy)
                {
                    for (int dx = 0; dx < rw; ++dx)
                    {
                        int px = rx + dx;
                        int py = ry + dy;
                        if (px >= 0 && px < width && py >= 0 && py < height)
                        {
                            int index = (py * width + px) * 3;
                            // 畫白色數字
                            buffer[index + 0] = 255;
                            buffer[index + 1] = 255;
                            buffer[index + 2] = 255;
                        }
                    }
                }
            }
        }
    }

    // float* d_gaussian_data = nullptr;
    // size_t max_capacity_bytes = 0; // 記錄我們預先申請了多大的 VRAM
    // size_t current_num_points = 0;

    // ==========================================
    // Kernel 3 (LMG)：把 mesh 的 uint8 RGB (H,W,C) 轉成 background 需要的 float (C,H,W)
    // ==========================================
    __global__ void convert_mesh_rgb_to_bg_color_kernel(
        int width, int height,
        const uint8_t *__restrict__ mesh_rgb_in, // [H, W, 3]
        float *__restrict__ bg_color_out)        // [3, H, W]
    {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
            return;

        int idx = (y * width + x) * 3;
        bg_color_out[idx + 0] = mesh_rgb_in[idx + 0] / 255.0f;
        bg_color_out[idx + 1] = mesh_rgb_in[idx + 1] / 255.0f;
        bg_color_out[idx + 2] = mesh_rgb_in[idx + 2] / 255.0f;
    }

}

extern "C"
{

    // 1. 系統初始化時，預先分配一塊巨大的 VRAM (例如夠裝 2000 萬點)
    void lmg_init_gpu_memory(size_t max_points, size_t floats_per_point)
    {
        max_capacity_points = max_points; // 記錄最大容量
        // 除了原本的 raw data，我們還要預先分配 SoA 的陣列
        cudaMalloc((void **)&d_raw_aos_data, max_points * floats_per_point * sizeof(float));
        cudaMalloc((void **)&d_means3D, max_points * 3 * sizeof(float));
        cudaMalloc((void **)&d_shs, max_points * 48 * sizeof(float)); // max SH = 3 (48 coeffs)
        cudaMalloc((void **)&d_opacities, max_points * sizeof(float));
        cudaMalloc((void **)&d_scales, max_points * 3 * sizeof(float));
        cudaMalloc((void **)&d_rotations, max_points * 4 * sizeof(float));

        // [LMG] 深度背景改成整張圖大小 (取代原本 1 個 float)
        cudaMalloc((void **)&d_depth_background, 1920 * 1080 * sizeof(float));

        cudaMalloc((void **)&d_render_out_float, 1920 * 1080 * 3 * sizeof(float));
        cudaMalloc((void **)&d_temp_rgb, 1920 * 1080 * 3 * sizeof(uint8_t));

        cudaMalloc((void **)&d_cam_pos, 3 * sizeof(float));
        cudaMalloc((void **)&d_view_matrix, 16 * sizeof(float));
        cudaMalloc((void **)&d_full_proj_matrix, 16 * sizeof(float));

        // [LMG] 背景色改成整張圖大小 (C,H,W 排列，跟 out_color 一致)
        cudaMalloc((void **)&d_bg_color, 1920 * 1080 * 3 * sizeof(float));

        // [LMG] 接收 mesh 傳進來的 uint8 RGB (H,W,C 排列)
        cudaMalloc((void **)&d_mesh_rgb_u8, 1920 * 1080 * 3 * sizeof(uint8_t));

        // // 立刻印出每個指標的實際位址，確認哪一個是 nullptr
        // std::cerr << "[LMG INIT] d_raw_aos_data=" << (void*)d_raw_aos_data
        //         << " d_mesh_rgb_u8=" << (void*)d_mesh_rgb_u8
        //         << " d_depth_background=" << (void*)d_depth_background
        //         << " d_bg_color=" << (void*)d_bg_color << std::endl;
    }

    // 2. 每 5 秒呼叫一次，只做資料覆蓋 (Zero-copy 從 Host 到 Device)
    void lmg_update_gaussians_on_gpu(const float *host_new_data, size_t new_points, size_t floats_per_point)
    {
        std::lock_guard<std::mutex> lock(gpu_mutex);

        // 0. 安全防護：確保一直追加資料不會把 VRAM 撐爆
        if (current_num_points + new_points > max_capacity_points)
        {
            std::cerr << "[C++] 警告：追加的點數超過了預先分配的 GPU 容量！" << std::endl;
            return;
        }

        // 1. 計算新資料在 GPU 記憶體中的「起始位置」(接在舊資料的尾巴)
        size_t aos_offset = current_num_points * floats_per_point;

        // 2. 拷貝 Rust 傳來的新資料到 GPU 的尾端
        // 注意：目標指標變成了 d_raw_aos_data + aos_offset
        cudaMemcpy(d_raw_aos_data + aos_offset, host_new_data, new_points * floats_per_point * sizeof(float), cudaMemcpyHostToDevice);

        // 3. 啟動 Kernel，只針對這批「新進來」的點進行 AoS -> SoA 轉換
        int threads = 256;
        int blocks = (new_points + threads - 1) / threads;

        // 💡 關鍵改變：傳入 current_num_points 作為 start_idx，傳入 new_points 作為運算數量
        unpack_aos_to_soa_kernel<<<blocks, threads>>>(
            current_num_points, new_points, floats_per_point,
            d_raw_aos_data, d_means3D, d_shs, d_opacities, d_scales, d_rotations);
        cudaDeviceSynchronize();

        // 4. 累加系統總點數！
        // 這樣一來，下一幀 Rasterizer 在 forward 時，就會自動畫出全部 (舊+新) 的高斯球
        current_num_points += new_points;
        std::cout << "[C++] GPU 追加轉換 SoA 完成。新增：" << new_points << "，目前總點數：" << current_num_points << std::endl;
    }

    // 重新設計的渲染迴圈
    void lmg_render_frame_with_camera(
        int frame_index,
        uint8_t *out_rgb_buffer,
        const uint8_t *mesh_rgb_in, // [LMG] 新增：mesh 渲染出的 RGB (H,W,3 uint8)
        const float *mesh_depth_in, // [LMG] 新增：mesh 渲染出的深度 (H,W float)
        int width, int height,
        const float *view_matrix_cpu,      // 16 floats (從 Rust 傳入)
        const float *full_proj_matrix_cpu, // 16 floats (從 Rust 傳入)
        const float *cam_pos_cpu,          // 3 floats (從 Rust 傳入)
        float tan_fovx, float tan_fovy     // 視角參數
    )
    {
        // 取得 Mutex 確保資料安全
        std::lock_guard<std::mutex> lock(gpu_mutex);

        // 如果沒有資料，我們就畫一個暗紅色的錯誤底色，而不是直接 return 導致全黑
        // 修正點：使用 d_raw_aos_data 來判斷是否有資料
        bool has_data = (d_raw_aos_data != nullptr && current_num_points > 0);

        if (!has_data)
        {
            // // ==========================================
            // // 情境 A：沒有資料 (CPU 繪製暗紅色警告底色)
            // // ==========================================
            // for (int y = 0; y < height; ++y)
            // {
            //     for (int x = 0; x < width; ++x)
            //     {
            //         int index = (y * width + x) * 3;
            //         out_rgb_buffer[index + 0] = 50 + (frame_index % 50);
            //         out_rgb_buffer[index + 1] = 0;
            //         out_rgb_buffer[index + 2] = 0;
            //     }
            // }
            // 情境 A：還沒有 3DGS 資料，先顯示 mesh 本身的畫面
            // mesh_rgb_in 已經是這一幀算好的 RGB (H,W,3 uint8)，直接搬過去即可
            std::memcpy(out_rgb_buffer, mesh_rgb_in, width * height * 3 * sizeof(uint8_t));
        }
        else
        {
            // ==========================================
            // 情境 B：有資料 (交給 GPU 進行 3DGS 渲染)
            // ==========================================
            // std::cerr << "[LMG RENDER] about to memcpy, d_mesh_rgb_u8=" << (void*)d_mesh_rgb_u8
            //         << " mesh_rgb_in=" << (const void*)mesh_rgb_in << std::endl;

            // --- 2. 上傳 mesh 背景資料到 GPU ---
            cudaMemcpy(d_mesh_rgb_u8, mesh_rgb_in, width * height * 3 * sizeof(uint8_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_depth_background, mesh_depth_in, width * height * sizeof(float), cudaMemcpyHostToDevice);

            // 把 mesh 的 uint8 RGB 轉成 renderCUDA 需要的 float (C,H,W) 格式
            dim3 conv_threads(16, 16);
            dim3 conv_blocks((width + 15) / 16, (height + 15) / 16);
            convert_mesh_rgb_to_bg_color_kernel<<<conv_blocks, conv_threads>>>(width, height, d_mesh_rgb_u8, d_bg_color);

            // --- 3. 準備 Workspace 分配器 ---
            auto geom_allocator = [](size_t size) -> char *
            { return resize_buffer(d_geom_buffer, geom_buffer_size, size); };
            auto binning_allocator = [](size_t size) -> char *
            { return resize_buffer(d_bin_buffer, bin_buffer_size, size); };
            auto img_allocator = [](size_t size) -> char *
            { return resize_buffer(d_img_buffer, img_buffer_size, size); };

            cudaMemcpy(d_cam_pos, cam_pos_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_view_matrix, view_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_full_proj_matrix, full_proj_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            
            int D = 3;
            int M = 16;
            try
            {
                LMGRasterizer::Rasterizer::forward(
                    geom_allocator, binning_allocator, img_allocator,
                    current_num_points, D, M,
                    d_bg_color, width, height,
                    d_means3D, d_shs, nullptr, d_opacities, d_scales, 1.0f, d_rotations, nullptr,
                    d_view_matrix, d_full_proj_matrix, d_cam_pos,
                    tan_fovx, tan_fovy,
                    false,
                    d_render_out_float,
                    d_depth_background, // 現在是整張圖的深度
                    d_radii,
                    false);
            }
            catch (...)
            {
                std::cerr << "[C++] Rasterizer 執行失敗！" << std::endl;
            }

            dim3 threads(16, 16);
            dim3 blocks((width + 15) / 16, (height + 15) / 16);
            convert_image_format_kernel<<<blocks, threads>>>(width, height, d_render_out_float, d_temp_rgb);

            cudaDeviceSynchronize();

            cudaMemcpy(out_rgb_buffer, d_temp_rgb, width * height * 3, cudaMemcpyDeviceToHost);
        }

        // ==========================================
        // 最後步驟：在算好的畫面上，用 CPU 畫上浮水印
        // ==========================================
        int temp_index = frame_index;
        int digit_offset_x = 10;
        int digit_offset_y = 10;
        int scale = 3;

        if (temp_index == 0)
        {
            draw_digit(0, digit_offset_x, digit_offset_y, scale, out_rgb_buffer, width, height);
        }
        else
        {
            std::vector<int> digits;
            while (temp_index > 0)
            {
                digits.push_back(temp_index % 10);
                temp_index /= 10;
            }
            for (int i = digits.size() - 1; i >= 0; --i)
            {
                draw_digit(digits[i], digit_offset_x, digit_offset_y, scale, out_rgb_buffer, width, height);
                digit_offset_x += 15 * scale;
            }
        }
    }

    void lmg_free_gpu_memory()
    {
        // 💡 修正點：釋放所有新的 SoA 陣列與 Float 影像陣列
        if (d_raw_aos_data != nullptr)
        {
            cudaFree(d_raw_aos_data);
            d_raw_aos_data = nullptr;
            cudaFree(d_means3D);
            d_means3D = nullptr;
            cudaFree(d_shs);
            d_shs = nullptr;
            cudaFree(d_opacities);
            d_opacities = nullptr;
            cudaFree(d_scales);
            d_scales = nullptr;
            cudaFree(d_rotations);
            d_rotations = nullptr;
            cudaFree(d_radii);
            d_radii = nullptr;
            cudaFree(d_depth);
            d_depth = nullptr;
            cudaFree(d_render_out_float);
            d_render_out_float = nullptr;

            // [LMG] 釋放深度背景值
            cudaFree(d_depth_background);
            d_depth_background = nullptr;

            if (d_mesh_rgb_u8 != nullptr)
            { 
                cudaFree(d_mesh_rgb_u8);
                d_mesh_rgb_u8 = nullptr; 
            }

            // [Perf] 釋放 grow-only 的 geom/binning/img workspace
            if (d_geom_buffer != nullptr)
            {
                cudaFree(d_geom_buffer);
                d_geom_buffer = nullptr;
            }
            geom_buffer_size = 0;
            if (d_bin_buffer != nullptr)
            {
                cudaFree(d_bin_buffer);
                d_bin_buffer = nullptr;
            }
            bin_buffer_size = 0;
            if (d_img_buffer != nullptr)
            {
                cudaFree(d_img_buffer);
                d_img_buffer = nullptr;
            }
            img_buffer_size = 0;

            // [Perf] 釋放每幀固定大小的 workspace (相機參數／背景色／RGB 輸出)
            cudaFree(d_cam_pos);
            d_cam_pos = nullptr;
            cudaFree(d_view_matrix);
            d_view_matrix = nullptr;
            cudaFree(d_full_proj_matrix);
            d_full_proj_matrix = nullptr;
            cudaFree(d_bg_color);
            d_bg_color = nullptr;
            cudaFree(d_temp_rgb);
            d_temp_rgb = nullptr;

            current_num_points = 0;
            std::cout << "[C++] 所有 GPU 記憶體已釋放。" << std::endl;
        }
    }

} // extern "C"