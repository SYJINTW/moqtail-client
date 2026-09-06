#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <mutex>
#include <vector>

#include "cuda_rasterizer/rasterizer.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err) \
                       << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        } \
    } while (0)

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

    // 官方 Rasterizer 需要的額外陣列
    int *d_radii = nullptr;
    float *d_depth = nullptr; // 專門用來接深度圖的陣列

    // Only for LapisGS
    float* d_resolutions = nullptr;
    // 新增這個 Kernel：用來把陣列填滿安全數值
    __global__ void fill_float_array_kernel(float* arr, float val, size_t count) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < count) {
            arr[idx] = val;
        }
    }

    // 官方 Rasterizer 輸出的 Float 影像 (C, H, W)
    float *d_render_out_float = nullptr;

    // 記錄我們一開始在 init_gpu_memory 申請的最大容量，防止溢位
    size_t max_capacity_points = 0;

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
        float *__restrict__ rotations,
        float chunk_resolution,
        float* __restrict__ out_resolutions)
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

        if (out_resolutions != nullptr) {
            out_resolutions[idx] = chunk_resolution;
        }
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

}

extern "C"
{

    // 1. 系統初始化時，預先分配一塊巨大的 VRAM (例如夠裝 2000 萬點)
    void lapisgs_init_gpu_memory(size_t max_points, size_t floats_per_point)
    {
        max_capacity_points = max_points; // 記錄最大容量
        // 除了原本的 raw data，我們還要預先分配 SoA 的陣列
        cudaMalloc((void **)&d_raw_aos_data, max_points * floats_per_point * sizeof(float));
        cudaMalloc((void **)&d_means3D, max_points * 3 * sizeof(float));
        cudaMalloc((void **)&d_shs, max_points * 48 * sizeof(float)); // max SH = 3 (48 coeffs)
        cudaMalloc((void **)&d_opacities, max_points * sizeof(float));
        cudaMalloc((void **)&d_scales, max_points * 3 * sizeof(float));
        cudaMalloc((void **)&d_rotations, max_points * 4 * sizeof(float));
        cudaMalloc((void **)&d_radii, max_points * sizeof(int));

        // 配置 resolutions 記憶體 (每個點 1 個 float)
        cudaMalloc((void**)&d_resolutions, max_points * sizeof(float));
        // // 如果初始值需要是 1 或特定數值，可以在這裡 cudaMemset
        // cudaMemset(d_resolutions, 4, max_points * sizeof(float));
        
        // 用 Kernel 把所有點的 resolution 預設填為 1.0f，避免 NaN 崩潰
        int threads = 256;
        int blocks = (max_points + threads - 1) / threads;
        fill_float_array_kernel<<<blocks, threads>>>(d_resolutions, 1.0f, max_points);
        
        // 假設最大解析度是 1920x1080
        cudaMalloc((void **)&d_render_out_float, 1920 * 1080 * 3 * sizeof(float));
    }

    // 2. 每 5 秒呼叫一次，只做資料覆蓋 (Zero-copy 從 Host 到 Device)
    void lapisgs_update_gaussians_on_gpu(const float *host_new_data, size_t new_points, size_t floats_per_point, float resolution)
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
        // CUDA_CHECK(cudaGetLastError());   // ← 加這行 Debug，確認拷貝本身沒問題

        // 3. 啟動 Kernel，只針對這批「新進來」的點進行 AoS -> SoA 轉換
        int threads = 256;
        int blocks = (new_points + threads - 1) / threads;

        // 💡 關鍵改變：傳入 current_num_points 作為 start_idx，傳入 new_points 作為運算數量
        unpack_aos_to_soa_kernel<<<blocks, threads>>>(
            current_num_points, new_points, floats_per_point,
            d_raw_aos_data, d_means3D, d_shs, d_opacities, d_scales, d_rotations,
            resolution, d_resolutions
        );
        // CUDA_CHECK(cudaGetLastError()); // ← 加這行 Debug
        cudaDeviceSynchronize();
        // CUDA_CHECK(cudaGetLastError()); // ← 加這行 Debug

        // 4. 累加系統總點數！
        // 這樣一來，下一幀 Rasterizer 在 forward 時，就會自動畫出全部 (舊+新) 的高斯球
        current_num_points += new_points;
        std::cout << "[C++] GPU 追加轉換 SoA 完成。新增：" << new_points << "，目前總點數：" << current_num_points << std::endl;
    }

    // 重新設計的渲染迴圈
    void lapisgs_render_dummy_frame(int frame_index, uint8_t *out_rgb_buffer, int width, int height)
    {
        // 取得 Mutex 確保資料安全
        std::lock_guard<std::mutex> lock(gpu_mutex);

        // 如果沒有資料，我們就畫一個暗紅色的錯誤底色，而不是直接 return 導致全黑
        // 修正點：使用 d_raw_aos_data 來判斷是否有資料
        bool has_data = (d_raw_aos_data != nullptr && current_num_points > 0);

        if (!has_data)
        {
            // ==========================================
            // 情境 A：沒有資料 (CPU 繪製暗紅色警告底色)
            // ==========================================
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    int index = (y * width + x) * 3;
                    out_rgb_buffer[index + 0] = 50 + (frame_index % 50);
                    out_rgb_buffer[index + 1] = 0;
                    out_rgb_buffer[index + 2] = 0;
                }
            }
        }
        else
        {
            // ==========================================
            // 情境 B：有資料 (交給 GPU 進行 3DGS 渲染)
            // ==========================================

            // --- 1. 建立動態攝影機 ---
            float cam_pos_cpu[3] = {0.0851f, 0.7670f, 3.9566f};

            // View Matrix
            float view_matrix_cpu[16] = {
                -9.9389e-01f, 1.0830e-01f, -2.1122e-02f, 0.0000e+00f,
                1.1034e-01f, 9.7551e-01f, -1.9026e-01f, 0.0000e+00f,
                -9.2089e-10f, -1.9143e-01f, -9.8151e-01f, 0.0000e+00f,
                -4.6897e-09f, -1.5003e-08f, 4.0311e+00f, 1.0000e+00f};

            // 基本的 Perspective Projection Matrix
            float full_proj_matrix_cpu[16] = {
                -2.7608e+00f, 3.0083e-01f, -2.1124e-02f, -2.1122e-02f,
                3.0650e-01f, 2.7098e+00f, -1.9028e-01f, -1.9026e-01f,
                -2.5580e-09f, -5.3174e-01f, -9.8161e-01f, -9.8151e-01f,
                -1.3027e-08f, -4.1675e-08f, 4.0215e+00f, 4.0311e+00f};

            float tan_fovx = 0.36000002589322094f;
            float tan_fovy = 0.36000002589322094f;

            float bg_color_cpu[3] = {0.0f, 0.0f, 0.0f}; // 黑色背景

            // --- 2. 準備 Workspace 分配器 ---
            std::vector<void *> temp_buffers;
            auto allocate_workspace = [&temp_buffers](size_t size)
            {
                void *ptr = nullptr;
                if (size > 0)
                {
                    cudaMalloc(&ptr, size);
                    temp_buffers.push_back(ptr);
                }
                return (char *)ptr;
            };

            // 將 CPU 的參數拷貝到 GPU (這才是正確的指標！)
            float *d_cam_pos = (float *)allocate_workspace(3 * sizeof(float));
            float *d_view_matrix = (float *)allocate_workspace(16 * sizeof(float));
            float *d_full_proj_matrix = (float *)allocate_workspace(16 * sizeof(float));
            float *d_bg_color = (float *)allocate_workspace(3 * sizeof(float));

            cudaMemcpy(d_cam_pos, cam_pos_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_view_matrix, view_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_full_proj_matrix, full_proj_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bg_color, bg_color_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice);

            // --- 3. 呼叫官方 Rasterizer (一幀只呼叫一次！) ---
            int D = 3;
            int M = 16;
            try
            {
                LapisGSRasterizer::Rasterizer::forward(
                    allocate_workspace, allocate_workspace, allocate_workspace,
                    current_num_points, D, M,
                    d_bg_color, width, height, // 使用 GPU 指標
                    d_means3D, d_shs, nullptr, d_opacities, 
                    d_resolutions, // [YC] LapisGS-specific
                    d_scales, 1.0f, d_rotations, nullptr,
                    d_view_matrix, d_full_proj_matrix, d_cam_pos, // 使用 GPU 指標
                    tan_fovx, tan_fovy,
                    false,              // prefiltered
                    d_render_out_float, // out_color
                    // d_depth,            // depth
                    // false,              // antialiasing
                    d_radii,            // radii
                    false               // debug
                );
            }
            catch (...)
            {
                std::cerr << "[C++] Rasterizer 執行失敗！" << std::endl;
            }

            // --- 4. 將 Float (C,H,W) 轉成 RGB (H,W,C) ---
            // 注意：我們必須借用一塊 GPU 記憶體來裝 RGB，因為 out_rgb_buffer 在 CPU 上
            uint8_t *d_temp_rgb = (uint8_t *)allocate_workspace(width * height * 3 * sizeof(uint8_t));

            dim3 threads(16, 16);
            dim3 blocks((width + 15) / 16, (height + 15) / 16);
            convert_image_format_kernel<<<blocks, threads>>>(width, height, d_render_out_float, d_temp_rgb);

            // 等待 GPU 運算全部完成
            cudaDeviceSynchronize();

            // --- 5. 將結果拷貝回 Rust 提供的 CPU 記憶體 ---
            cudaMemcpy(out_rgb_buffer, d_temp_rgb, width * height * 3, cudaMemcpyDeviceToHost);

            // --- 6. 釋放本次 Frame 借用的所有 GPU Workspace ---
            for (void *ptr : temp_buffers)
            {
                cudaFree(ptr);
            }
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

    // 重新設計的渲染迴圈
    void lapisgs_render_frame_with_camera(
        int frame_index,
        uint8_t *out_rgb_buffer,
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
            // ==========================================
            // 情境 A：沒有資料 (CPU 繪製暗紅色警告底色)
            // ==========================================
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    int index = (y * width + x) * 3;
                    out_rgb_buffer[index + 0] = 50 + (frame_index % 50);
                    out_rgb_buffer[index + 1] = 0;
                    out_rgb_buffer[index + 2] = 0;
                }
            }
        }
        else
        {
            // ==========================================
            // 情境 B：有資料 (交給 GPU 進行 3DGS 渲染)
            // ==========================================

            float bg_color_cpu[3] = {0.0f, 0.0f, 0.0f}; // 黑色背景

            // --- 2. 準備 Workspace 分配器 ---
            std::vector<void *> temp_buffers;
            auto allocate_workspace = [&temp_buffers](size_t size)
            {
                void *ptr = nullptr;
                if (size > 0)
                {
                    cudaMalloc(&ptr, size);
                    temp_buffers.push_back(ptr);
                }
                return (char *)ptr;
            };

            // 將 CPU 的參數拷貝到 GPU (這才是正確的指標！)
            // 將本幀的攝影機參數傳至 GPU
            float *d_cam_pos = (float *)allocate_workspace(3 * sizeof(float));
            float *d_view_matrix = (float *)allocate_workspace(16 * sizeof(float));
            float *d_full_proj_matrix = (float *)allocate_workspace(16 * sizeof(float));
            float *d_bg_color = (float *)allocate_workspace(3 * sizeof(float));

            cudaMemcpy(d_cam_pos, cam_pos_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_view_matrix, view_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_full_proj_matrix, full_proj_matrix_cpu, 16 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bg_color, bg_color_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice);

            // 每次畫新的一幀之前，先確保把輸出畫布清空 (0 = 黑色)，這樣就算某個 Tile 沒高斯點，也會是乾淨的背景，不會是彩色雜訊
            cudaMemset(d_render_out_float, 0, width * height * 3 * sizeof(float));

            // --- 3. 呼叫官方 Rasterizer (一幀只呼叫一次！) ---
            int D = 3;
            int M = 16;
            try
            {
                LapisGSRasterizer::Rasterizer::forward(
                    allocate_workspace, allocate_workspace, allocate_workspace,
                    current_num_points, D, M,
                    d_bg_color, width, height, // 使用 GPU 指標
                    d_means3D, d_shs, nullptr, d_opacities, 
                    d_resolutions, // [YC] LapisGS-specific
                    d_scales, 1.0f, d_rotations, nullptr,
                    d_view_matrix, d_full_proj_matrix, d_cam_pos, // 使用 GPU 指標
                    tan_fovx, tan_fovy,
                    false,              // prefiltered
                    d_render_out_float, // out_color
                    // d_depth,            // depth
                    // false,              // antialiasing
                    d_radii,            // radii
                    false               // debug
                );
            }
            catch (...)
            {
                std::cerr << "[C++] Rasterizer 執行失敗！" << std::endl;
            }
            // CUDA_CHECK(cudaGetLastError());   // ← 加這行 Debug，這是最關鍵的一行，之前完全沒有
            // CUDA_CHECK(cudaDeviceSynchronize());  // ← 確認 forward() 內部的 kernel 真的跑完、沒出錯

            // --- 4. 將 Float (C,H,W) 轉成 RGB (H,W,C) ---
            // 注意：我們必須借用一塊 GPU 記憶體來裝 RGB，因為 out_rgb_buffer 在 CPU 上
            uint8_t *d_temp_rgb = (uint8_t *)allocate_workspace(width * height * 3 * sizeof(uint8_t));

            dim3 threads(16, 16);
            dim3 blocks((width + 15) / 16, (height + 15) / 16);
            convert_image_format_kernel<<<blocks, threads>>>(width, height, d_render_out_float, d_temp_rgb);
            // CUDA_CHECK(cudaGetLastError()); // ← 再檢查一次
            
            // 等待 GPU 運算全部完成
            cudaDeviceSynchronize();
            // CUDA_CHECK(cudaGetLastError()); // ← 再檢查一次

            // --- 5. 將結果拷貝回 Rust 提供的 CPU 記憶體 ---
            cudaMemcpy(out_rgb_buffer, d_temp_rgb, width * height * 3, cudaMemcpyDeviceToHost);
            // CUDA_CHECK(cudaGetLastError());   // ← 拷貝回 host 是否成功

            // --- 6. 釋放本次 Frame 借用的所有 GPU Workspace ---
            for (void *ptr : temp_buffers)
            {
                cudaFree(ptr);
            }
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

    void lapisgs_free_gpu_memory()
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
            cudaFree(d_resolutions); // [YC] LapisGS-specific: free resolutions array
            d_resolutions = nullptr; // [YC] LapisGS-specific
            cudaFree(d_render_out_float);
            d_render_out_float = nullptr;

            current_num_points = 0;
            std::cout << "[C++] 所有 GPU 記憶體已釋放。" << std::endl;
        }
    }

} // extern "C"