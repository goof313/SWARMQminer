fn main() {
    if std::env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    println!("cargo:rerun-if-changed=cuda/swarmq.cu");

    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    // Architectures: CMP 30HX/40HX and RTX 30-series are sm_86; 20-series sm_75;
    // 40-series sm_89. Building for several keeps one binary working across rigs.
    let arches = std::env::var("SWQ_CUDA_ARCH")
        .unwrap_or_else(|_| "75,86,89".to_string());

    let mut cmd = std::process::Command::new(&nvcc);
    cmd.arg("-O3")
        .arg("-std=c++14")
        .arg("--compiler-options")
        .arg("-fPIC")
        .arg("-c")
        .arg("cuda/swarmq.cu")
        .arg("-o")
        .arg(format!("{}/swarmq.o", out));
    for a in arches.split(',') {
        let a = a.trim();
        if a.is_empty() {
            continue;
        }
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }

    let status = cmd.status().unwrap_or_else(|e| {
        panic!("could not run {nvcc}: {e}\ninstall the CUDA toolkit or build without --features cuda")
    });
    if !status.success() {
        panic!("nvcc failed to compile cuda/swarmq.cu");
    }

    let ar = std::process::Command::new("ar")
        .arg("crus")
        .arg(format!("{}/libswarmq.a", out))
        .arg(format!("{}/swarmq.o", out))
        .status()
        .expect("ar");
    assert!(ar.success(), "ar failed");

    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=swarmq");
    for p in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/lib",
        "/opt/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ] {
        println!("cargo:rustc-link-search=native={p}");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
