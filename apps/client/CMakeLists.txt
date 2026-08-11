cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(RasterizerAPI LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 💡 根據你的 GPU 架構設定。RTX 30 系列填 86，RTX 40 系列填 89
set(CMAKE_CUDA_ARCHITECTURES 86) 

# 指向 Inria rasterizer 的子模組路徑 (注意你的資料夾名稱是 diff-gaussian-rasterization)
set(RASTERIZER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/diff-gaussian-rasterization")

# 尋找官方原始碼
file(GLOB RASTERIZER_SOURCES
    "${RASTERIZER_DIR}/cuda_rasterizer/*.cu"
    "${RASTERIZER_DIR}/cuda_rasterizer/*.cpp"
)

# 包含 glm (官方 Rasterizer 的依賴)
set(GLM_DIR "${RASTERIZER_DIR}/third_party/glm")

# 建立動態連結庫 (librasterizer.so)
add_library(rasterizer SHARED 
    rasterizer_api.cu
    ${RASTERIZER_SOURCES}
)

# 設定 Include 路徑
target_include_directories(rasterizer PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${RASTERIZER_DIR}
    ${GLM_DIR}
)

# CMake 尋找 CUDA 工具包
find_package(CUDAToolkit REQUIRED)

# 連結 CUDA 核心庫
target_link_libraries(rasterizer PRIVATE CUDA::cudart)