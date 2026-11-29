fn main() {
    if std::env::var("CARGO_FEATURE_GPU").is_ok() {
        let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        println!("cargo:rustc-link-search=native={}", dir);
        println!("cargo:rustc-link-lib=dylib=cosmic_gpu");
        println!("cargo:rerun-if-changed=cosmic_gpu.lib");
    }
}
