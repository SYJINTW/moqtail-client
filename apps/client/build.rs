fn main() {
    // 告訴 Cargo 當這些 C++ 檔案改變時，才重新編譯
    println!("cargo:rerun-if-changed=./librasterizer.cu");
    println!("cargo:rerun-if-changed=./submodules/diff-gaussian-rasterization/");
    let mut build = cc::Build::new();
    
    // 啟用 CUDA 支援 (會自動去系統找 nvcc)
    build.cuda(true);
    
    // 1. 加入你要編譯的 CUDA 檔案
    build.file("./librasterizer.cu");
    
    // 如果你有呼叫 3DGS 內部的 forward 函數，也要把它們加進來編譯
    build.file("./submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu");
    build.file("./submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu");
    
    // 2. 設定 Include 路徑 (讓 compiler 找得到 .h 檔)
    build.include("./submodules/diff-gaussian-rasterization/");
    build.include("./submodules/diff-gaussian-rasterization/cuda_rasterizer");
    build.include("./submodules/diff-gaussian-rasterization/third_party/glm"); // 3DGS 需要 glm 數學庫

    // 3. 設定 CUDA 編譯參數 (nvcc flags)
    // ⚠️ -arch=sm_86 是 RTX 30 系列，如果你是其他顯卡請改成對應的 sm_xx (如 RTX 40 是 sm_89, RTX 20 是 sm_75)
    build.flag("-arch=sm_86"); 
    build.flag("-O3");
    build.flag("-std=c++17");
    build.flag("--extended-lambda"); // 3DGS 必備
    build.flag("--expt-relaxed-constexpr");

    // 4. 編譯並輸出成靜態庫 lib_my_rasterizer.a
    build.compile("_my_rasterizer");

    // 5. 告訴 Rust 必須連結 CUDA 的系統庫與 C++ 標準庫
    println!("cargo:rustc-link-lib=cudart"); 
    println!("cargo:rustc-link-lib=stdc++"); 
}