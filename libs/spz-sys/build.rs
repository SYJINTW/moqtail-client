use std::path::PathBuf;

fn main() {
  // Niantic's library at commit 11312e4 (file format version 4: fixed quantizers, then zstd per stream), vendored with
  // ../../vendor/spz/spz.patch: zstd contexts reused per thread and a batch's streams coded on the caller's thread
  // (same bytes: test encode_is_byte_identical_to_the_unmodified_library). SPZ_SRC: another copy, e.g. the
  // unmodified one to write the test's reference blobs.
  let vendored = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vendor/spz");
  let src = match std::env::var("SPZ_SRC") {
    Ok(p) => {
      println!("cargo:warning=spz-sys built from SPZ_SRC={p}, not the vendored copy");
      PathBuf::from(p)
    }
    Err(_) => vendored,
  }
  .join("src/cc");
  println!("cargo:rerun-if-env-changed=SPZ_SRC");
  println!("cargo:rerun-if-changed=src/shim.cc");
  println!("cargo:rerun-if-changed={}", src.display());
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
