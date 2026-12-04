fn main() {
    // ==========================================
    // 告訴 Cargo 哪些檔案改變時需要重新編譯
    // ==========================================
    println!("cargo:rerun-if-changed=./librasterizer-orig.cu");
    println!("cargo:rerun-if-changed=./submodules/diff-gaussian-rasterization/");
    println!("cargo:rerun-if-changed=./librasterizer-lapisgs.cu");
    println!("cargo:rerun-if-changed=./submodules/diff-gaussian-rasterization-lapisgs/");
    println!("cargo:rerun-if-changed=./librasterizer-lmg.cu");
    println!("cargo:rerun-if-changed=./submodules/diff-gaussian-rasterization-lmg/");
    
    // ==========================================
    // 1. 編譯 Original 3DGS Backend
    // ==========================================
    let mut build = cc::Build::new();
    
    // 啟用 CUDA 支援 (會自動去系統找 nvcc)
    build.cuda(true);
    
    // 1. 加入你要編譯的 CUDA 檔案
    build.file("./librasterizer-orig.cu");
    
    // 如果你有呼叫 3DGS 內部的 forward 函數，也要把它們加進來編譯
    build.file("./submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu");
    build.file("./submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu");
    
    // 2. 設定 Include 路徑 (讓 compiler 找得到 .h 檔)
    build.include("./submodules/diff-gaussian-rasterization/");
    build.include("./submodules/diff-gaussian-rasterization/cuda_rasterizer");
    build.include("./submodules/diff-gaussian-rasterization/third_party/glm"); // 3DGS 需要 glm 數學庫

    // 3. 設定 CUDA 編譯參數 (nvcc flags)
    // -arch=sm_86 是 RTX 30 系列，如果你是其他顯卡請改成對應的 sm_xx (如 RTX 40 是 sm_89, RTX 20 是 sm_75)
    build.flag("-arch=sm_86"); 
    build.flag("-O3");
    build.flag("-std=c++17");
    build.flag("--extended-lambda"); // 3DGS 必備
    build.flag("--expt-relaxed-constexpr");

    // 4. 編譯並輸出成靜態庫 lib_my_rasterizer.a
    build.compile("orig_rasterizer");

    // ==========================================
    // 2. 編譯 LapisGS Backend
    // ==========================================
    let mut build_lapis = cc::Build::new();
    build_lapis.cuda(true);
    build_lapis.file("./librasterizer-lapisgs.cu"); // 專為 Lapis 寫的 C FFI 接口
    
    build_lapis.file("./submodules/diff-gaussian-rasterization-lapisgs/cuda_rasterizer/rasterizer_impl.cu");
    build_lapis.file("./submodules/diff-gaussian-rasterization-lapisgs/cuda_rasterizer/forward.cu");
    
    build_lapis.include("./submodules/diff-gaussian-rasterization-lapisgs/");
    build_lapis.include("./submodules/diff-gaussian-rasterization-lapisgs/cuda_rasterizer");
    build_lapis.include("./submodules/diff-gaussian-rasterization-lapisgs/third_party/glm");

    build_lapis.flag("-arch=sm_86"); 
    build_lapis.flag("-O3");
    build_lapis.flag("-std=c++17");
    build_lapis.flag("--extended-lambda");
    build_lapis.flag("--expt-relaxed-constexpr");

    build_lapis.compile("lapisgs_rasterizer"); // 輸出 liblapis_rasterizer.a
    
    // ==========================================
    // 2. 編譯 LMG Backend
    // ==========================================
    let mut build_lmg = cc::Build::new();
    build_lmg.cuda(true);

    // 指向我們接下來要寫的 LMG FFI 檔案
    build_lmg.file("./librasterizer-lmg.cu");
    
    // 請確保這裡的路徑指向你 LMG 引擎的實際 submodule 資料夾！
    // (假設你的 submodule 叫做 diff-gaussian-rasterization-lmg)
    build_lmg.file("./submodules/diff-gaussian-rasterization-lmg/cuda_rasterizer/rasterizer_impl.cu");
    build_lmg.file("./submodules/diff-gaussian-rasterization-lmg/cuda_rasterizer/forward.cu");
    
    build_lmg.include("./submodules/diff-gaussian-rasterization-lmg/");
    build_lmg.include("./submodules/diff-gaussian-rasterization-lmg/cuda_rasterizer");
    build_lmg.include("./submodules/diff-gaussian-rasterization-lmg/third_party/glm");

    build_lmg.flag("-arch=sm_86"); 
    build_lmg.flag("-O3");
    build_lmg.flag("-std=c++17");
    build_lmg.flag("--extended-lambda");
    build_lmg.flag("--expt-relaxed-constexpr");

    // 終極殺招：全面改名，徹底隔離！
    build_lmg.define("CudaRasterizer", "LMGRasterizer"); // 把命名空間改成 LMGRasterizer
    build_lmg.define("FORWARD", "LMGFORWARD");
    
    // 衝突函數改名
    build_lmg.define("computeColorFromSH", "lmg_computeColorFromSH");
    build_lmg.define("computeCov2D", "lmg_computeCov2D");
    build_lmg.define("computeCov3D", "lmg_computeCov3D");
    build_lmg.define("identifyTileRanges", "lmg_identifyTileRanges");
    build_lmg.define("duplicateWithKeys", "lmg_duplicateWithKeys");
    build_lmg.define("checkFrustum", "lmg_checkFrustum");
    build_lmg.define("getHigherMsb", "lmg_getHigherMsb");

    // 產生 liblmg_rasterizer.a
    build_lmg.compile("lmg_rasterizer");

    // ==========================================
    // 3. 連結系統庫
    // ==========================================
    // 告訴 Rust 必須連結 CUDA 的系統庫與 C++ 標準庫
    println!("cargo:rustc-link-lib=cudart"); 
    println!("cargo:rustc-link-lib=stdc++"); 

    // ==========================================
    // 4. Draco decoder (feature `draco`, off by default): needs libdraco.a built by CMake in
    //    submodules/Draco-for-3DGS/build_dir first; no dataset of the experiments is Draco-coded
    // ==========================================
    if std::env::var_os("CARGO_FEATURE_DRACO").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=./librasterizer-draco.cc");
    println!("cargo:rerun-if-changed=./submodules/Draco-for-3DGS/src/");
    let mut build_draco = cc::Build::new();
    build_draco.cpp(true);
    build_draco.file("./librasterizer-draco.cc");

    build_draco.include("./submodules/Draco-for-3DGS/src");
    build_draco.include("./submodules/Draco-for-3DGS/build_dir"); // draco_features.h 在這裡

    build_draco.flag("-std=c++17"); // 待確認：跟 Draco 本身編譯時用的標準一致
    build_draco.compile("draco_wrapper");

    // 連結 Draco 官方 CMake 編出來的靜態庫
    println!("cargo:rustc-link-search=native={}/submodules/Draco-for-3DGS/build_dir", env!("CARGO_MANIFEST_DIR"));
    println!("cargo:rustc-link-lib=static=draco");
}
