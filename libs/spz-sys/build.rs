use std::path::PathBuf;

fn main() {
  // Niantic's library, unmodified (commit 11312e4, file format version 4: fixed quantizers, then zstd per stream)
  let src = PathBuf::from(std::env::var("SPZ_SRC").unwrap_or("/mnt/data1/samk/gs-quic/third_party/spz".into())).join("src/cc");
  println!("cargo:rerun-if-env-changed=SPZ_SRC");
  println!("cargo:rerun-if-changed=src/shim.cc");
  cc::Build::new()
    .cpp(true)
    .std("c++17")
    .include(&src)
    .file(src.join("load-spz.cc"))
    .file(src.join("splat-types.cc"))
    .file("src/shim.cc")
    .warnings(false)
    .compile("spz_shim");
  println!("cargo:rustc-link-lib=zstd");
  println!("cargo:rustc-link-lib=z");
}
