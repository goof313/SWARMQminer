fn main() {
    if std::env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    println!("cargo:rerun-if-changed=cuda/swarmq.cu");

    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    // Architectures: CMP 40HX and RTX 20-series are sm_75; CMP 30HX, RTX
    // 30-series and the A400 are sm_86; RTX 40-series is sm_89. Building for
    // several keeps one binary working across rigs.
    // Blackwell needs CUDA 12.8 at least, and CUDA 13 for full support.
    let requested = std::env::var("SWQ_CUDA_ARCH").unwrap_or_else(|_| "75,86,89,100,120".to_string());

    // Older toolkits reject newer architectures outright, so drop any this nvcc
    // cannot build rather than failing the whole build. Ubuntu 22.04 ships CUDA
    // 11.5, which has no sm_89, and HiveOS images are often older still.
    let (major, minor) = nvcc_version(&nvcc).unwrap_or((99, 99));
    let supported = |a: u32| -> bool {
        // CUDA 13 removed offline compilation for everything below Turing:
        // Maxwell, Pascal and Volta are gone. Turing and up are retained.
        if major >= 13 && a < 75 {
            return false;
        }
        let need = match a {
            120.. => (12, 8),   // Blackwell, consumer
            100..=119 => (12, 8), // Blackwell, datacentre
            90..=99 => (12, 0),
            89 => (11, 8),
            86..=88 => (11, 1),
            80..=85 => (11, 0),
            _ => (10, 0),
        };
        (major, minor) >= need
    };

    let mut arches: Vec<u32> = Vec::new();
    for a in requested.split(',') {
        let Ok(n) = a.trim().parse::<u32>() else { continue };
        if supported(n) {
            arches.push(n);
        } else {
            println!(
                "cargo:warning=skipping sm_{n}: CUDA {major}.{minor} does not support it"
            );
        }
    }
    if arches.is_empty() {
        panic!(
            "CUDA {major}.{minor} supports none of the requested architectures ({requested}).\n\
             Install a newer toolkit, or set SWQ_CUDA_ARCH to one it supports, such as 75,86."
        );
    }
    println!(
        "cargo:warning=building CUDA kernel for sm_{} with CUDA {major}.{minor}",
        arches.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", sm_")
    );

    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let obj = if windows {
        format!("{}/swarmq.obj", out)
    } else {
        format!("{}/swarmq.o", out)
    };

    let mut cmd = std::process::Command::new(&nvcc);
    cmd.arg("-O3").arg("-std=c++14");
    if !windows {
        // Position-independent code is a Unix concern; MSVC objects are
        // relocatable already and nvcc rejects the flag there.
        cmd.arg("--compiler-options").arg("-fPIC");
    }
    cmd.arg("-c").arg("cuda/swarmq.cu").arg("-o").arg(&obj);
    for a in &arches {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }

    let status = cmd.status().unwrap_or_else(|e| {
        panic!("could not run {nvcc}: {e}\ninstall the CUDA toolkit or build without --features cuda")
    });
    if !status.success() {
        panic!("nvcc failed to compile cuda/swarmq.cu");
    }

    if windows {
        // No archiver needed: hand the object straight to the linker.
        println!("cargo:rustc-link-arg={obj}");
        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            println!("cargo:rustc-link-search=native={cuda_path}/lib/x64");
        }
        println!("cargo:rustc-link-lib=dylib=cudart");
        return;
    }

    let ar = std::process::Command::new("ar")
        .arg("crus")
        .arg(format!("{}/libswarmq.a", out))
        .arg(&obj)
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

/// The CUDA toolkit version `nvcc` reports, as (major, minor).
fn nvcc_version(nvcc: &str) -> Option<(u32, u32)> {
    let out = std::process::Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    // The line reads: "Cuda compilation tools, release 11.5, V11.5.119"
    let after = text.split("release ").nth(1)?;
    let ver: String = after.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    let mut parts = ver.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().unwrap_or(0);
    Some((major, minor))
}
