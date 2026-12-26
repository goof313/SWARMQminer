//! CUDA mining backend.
//!
//! The kernel mirrors the Rust reference exactly. Before mining, `selftest_gpu`
//! has the GPU produce a proof and then re-derives it on the CPU: if a single
//! bit of the fixed-point pipeline differs, every block this device finds would
//! be rejected by the network, so a mismatch is fatal rather than a warning.

use std::os::raw::{c_char, c_int};
use swq_core::*;

extern "C" {
    fn swq_cuda_init(device: c_int, tanh_lut: *const i16, out_blocks: *mut c_int) -> c_int;
    fn swq_cuda_search(
        j: *const i8,
        h: *const i8,
        seed: *const u64,
        start_nonce: u64,
        nonces_per_block: u64,
        energy_gate: i64,
        target: *const u8,
        found_nonce: *mut u64,
        found_solution: *mut u64,
        found_traj: *mut u8,
        attempts_done: *mut u64,
    ) -> c_int;
    fn swq_cuda_device_count() -> c_int;
    fn swq_cuda_device_name(device: c_int, buf: *mut c_char, buflen: c_int);
}

pub fn device_count() -> i32 {
    unsafe { swq_cuda_device_count() }
}

pub fn device_name(device: i32) -> String {
    let mut buf = vec![0u8; 128];
    unsafe {
        swq_cuda_device_name(device, buf.as_mut_ptr() as *mut c_char, 128);
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(0);
    String::from_utf8_lossy(&buf[..end]).to_string()
}

/// Number of concurrent swarms the device was configured for.
static mut BLOCKS: i32 = 0;

pub fn init(device: i32) -> Result<i32, String> {
    if device_count() == 0 {
        return Err("no CUDA device found".into());
    }
    let mut blocks: c_int = 0;
    let rc = unsafe { swq_cuda_init(device, TANH_LUT.as_ptr(), &mut blocks) };
    if rc != 0 {
        return Err(match rc {
            -1 => "cudaSetDevice failed".into(),
            -3 => "device has too little shared memory for a swarm".into(),
            _ => format!("cuda init failed (code {})", rc),
        });
    }
    unsafe { BLOCKS = blocks };
    Ok(blocks)
}

pub fn blocks() -> i32 {
    unsafe { BLOCKS }
}

/// Flatten a Hamiltonian into the layout the kernel expects.
fn flatten(ham: &Hamiltonian) -> (Vec<i8>, Vec<i8>) {
    let mut j = Vec::with_capacity(N_SPINS * N_SPINS);
    for row in ham.j.iter() {
        j.extend_from_slice(row);
    }
    (j, ham.h.to_vec())
}

fn seed_words(seed: &[u8; 32]) -> [u64; 4] {
    let mut w = [0u64; 4];
    for (i, item) in w.iter_mut().enumerate() {
        let mut t = [0u8; 8];
        t.copy_from_slice(&seed[i * 8..i * 8 + 8]);
        *item = u64::from_le_bytes(t);
    }
    w
}

pub struct GpuHit {
    pub nonce: u64,
    pub solution: u64,
    pub traj_root: [u8; 32],
    pub attempts: u64,
}

/// Search a nonce range on the GPU.
pub fn search(
    ham: &Hamiltonian,
    seed: &[u8; 32],
    start_nonce: u64,
    nonces_per_block: u64,
    target: &[u8; 32],
) -> Result<(Option<GpuHit>, u64), String> {
    let (j, h) = flatten(ham);
    let sw = seed_words(seed);
    let mut nonce = 0u64;
    let mut solution = 0u64;
    let mut traj = [0u8; 32];
    let mut attempts = 0u64;
    let rc = unsafe {
        swq_cuda_search(
            j.as_ptr(),
            h.as_ptr(),
            sw.as_ptr(),
            start_nonce,
            nonces_per_block,
            ENERGY_GATE,
            target.as_ptr(),
            &mut nonce,
            &mut solution,
            traj.as_mut_ptr(),
            &mut attempts,
        )
    };
    match rc {
        0 => Ok((None, attempts)),
        1 => Ok((
            Some(GpuHit { nonce, solution, traj_root: traj, attempts }),
            attempts,
        )),
        _ => Err(format!("cuda search failed (code {})", rc)),
    }
}

/// Prove the GPU reproduces the reference bit for bit.
pub fn selftest_gpu(ham: &Hamiltonian, seed: &[u8; 32]) -> bool {
    println!("GPU self-test ({} swarms in flight)", blocks());
    let wide_open = [0xFFu8; 32];
    let mut all_ok = true;
    let mut checked = 0;

    for round in 0..4u64 {
        let start = 1_000 + round * 97;
        match search(ham, seed, start, 1, &wide_open) {
            Ok((Some(hit), _)) => {
                let cpu = run_attempt(ham, seed, hit.nonce);
                let sol_ok = cpu.solution == hit.solution;
                let traj_ok = cpu.traj_root == hit.traj_root;
                println!(
                    "  nonce {:<8} solution {}  trajectory {}",
                    hit.nonce,
                    if sol_ok { "match" } else { "MISMATCH" },
                    if traj_ok { "match" } else { "MISMATCH" }
                );
                if !sol_ok {
                    println!("    gpu {:#018x}", hit.solution);
                    println!("    cpu {:#018x}", cpu.solution);
                }
                if !traj_ok {
                    println!("    gpu {}", hex::encode(hit.traj_root));
                    println!("    cpu {}", hex::encode(cpu.traj_root));
                }
                all_ok &= sol_ok && traj_ok;
                checked += 1;
            }
            Ok((None, _)) => {
                println!("  round {} produced no attempt past the energy gate", round);
            }
            Err(e) => {
                println!("  round {} failed: {}", round, e);
                all_ok = false;
            }
        }
    }

    if checked == 0 {
        println!("  no attempts could be compared");
        return false;
    }
    println!(
        "  GPU matches reference on {} attempt(s): {}",
        checked,
        if all_ok { "pass" } else { "FAIL" }
    );
    all_ok
}
