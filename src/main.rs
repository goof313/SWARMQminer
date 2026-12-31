//! SWARMQminer - the SWARMQuantum miner.
//!
//! Mining is a search over nonces. Each nonce seeds one full swarm training run;
//! the run's trajectory commitment feeds the lottery hash. There is no way to
//! sample the lottery without paying for the training, which is the point.

mod pool;
mod rpcclient;
#[cfg(feature = "cuda")]
mod gpu;

use rpcclient::RpcClient;
use serde_json::json;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use swq_core::*;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Share of mining time donated to the developer address.
///
/// Implemented by time-slicing, the way SRBMiner and most miners do it: for
/// DEV_FEE_PERCENT of each cycle the miner works for DEV_ADDRESS instead of
/// yours, then switches back. Nothing is taken from what you have already
/// earned, and the split is visible in the log.
///
/// Set DEV_FEE_PERCENT to 0.0 to disable; an empty DEV_ADDRESS also disables it.
const DEV_FEE_PERCENT: f64 = 1.5;
const DEV_ADDRESS: &str = "sqt1hrts07w95ry8u3q6p308g0vjjqp3umt78j0tcr";
/// Length of one dev-fee cycle. 200s at 1.5% is a 3 second dev window.
const DEV_CYCLE_SECS: f64 = 200.0;

/// True when the miner should currently be working for the dev address.
fn dev_fee_active(started: Instant) -> bool {
    if DEV_FEE_PERCENT <= 0.0 || DEV_ADDRESS.is_empty() {
        return false;
    }
    let t = started.elapsed().as_secs_f64() % DEV_CYCLE_SECS;
    t < DEV_CYCLE_SECS * (DEV_FEE_PERCENT / 100.0)
}

fn banner(threads: usize, gpu: bool, node: &str, addr: &str, pool_addr: &Option<String>) {
    println!();
    println!("  ███████╗██╗    ██╗ █████╗ ██████╗ ███╗   ███╗ ██████╗ ");
    println!("  ██╔════╝██║    ██║██╔══██╗██╔══██╗████╗ ████║██╔═══██╗");
    println!("  ███████╗██║ █╗ ██║███████║██████╔╝██╔████╔██║██║   ██║");
    println!("  ╚════██║██║███╗██║██╔══██║██╔══██╗██║╚██╔╝██║██║▄▄ ██║");
    println!("  ███████║╚███╔███╔╝██║  ██║██║  ██║██║ ╚═╝ ██║╚██████╔╝");
    println!("  ╚══════╝ ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝ ╚══▀▀═╝ ");
    println!("  SWARMQminer v{}   Swarm Proof-of-Training", VERSION);
    println!("  ---------------------------------------------------------");
    println!("  swarm        {} nanos x {} steps, {} spins, Q{} fixed point",
        NANOS, STEPS, N_SPINS, Q);
    println!("  energy gate  {}", ENERGY_GATE);
    println!("  device       {}", match (gpu, threads > 0) {
        (true, true) => "CUDA GPU and CPU",
        (true, false) => "CUDA GPU",
        _ => "CPU",
    });
    println!("  threads      {}", threads);
    if threads > 0 {
        println!("  cpu          {} in use, detected: {}",
            swq_core::simd::backend().name(),
            swq_core::simd::available().join(", "));
    }
    match &pool_addr {
        Some(p) => println!("  pool         {}", p),
        None => println!("  node         {}", node),
    }
    println!("  address      {}", addr);
    if DEV_FEE_PERCENT > 0.0 && !DEV_ADDRESS.is_empty() {
        println!("  dev fee      {}% ({:.0}s in every {:.0}s)",
            DEV_FEE_PERCENT, DEV_CYCLE_SECS * DEV_FEE_PERCENT / 100.0, DEV_CYCLE_SECS);
    } else {
        println!("  dev fee      none");
    }
    println!();
}

struct Job {
    template_id: u64,
    height: u64,
    seed: [u8; 32],
    /// What a worker must beat: the block target when solo, the share target
    /// when pooled.
    target: [u8; 32],
    ham: Arc<Hamiltonian>,
    /// Set when mining to a pool; workers submit here instead of to a node.
    pool: Option<Arc<pool::PoolConn>>,
    job_id: u64,
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let v = hex::decode(s).ok()?;
    if v.len() != 32 {
        return None;
    }
    let mut o = [0u8; 32];
    o.copy_from_slice(&v);
    Some(o)
}

/// Verify the implementation reproduces itself exactly and that verification
/// accepts a genuine proof while rejecting tampered ones.
fn selftest() -> bool {
    println!("SWARMQminer self-test");
    let mut ok = true;

    // Determinism: the same nonce must always give the same result.
    let seed = [42u8; 32];
    let ham = Hamiltonian::from_seed(&seed);
    let a = run_attempt(&ham, &seed, 12345);
    let b = run_attempt(&ham, &seed, 12345);
    let det = a == b;
    println!("  determinism (same nonce twice)      {}", if det { "pass" } else { "FAIL" });
    ok &= det;

    // Distinctness: different nonces must diverge.
    let c = run_attempt(&ham, &seed, 12346);
    let distinct = c.traj_root != a.traj_root;
    println!("  nonce sensitivity                   {}", if distinct { "pass" } else { "FAIL" });
    ok &= distinct;

    // The training must beat random guessing by a wide margin.
    let mut rnd = Rng::new(99);
    let mut rsum: i64 = 0;
    for _ in 0..500 {
        rsum += ham.energy(rnd.next_u64());
    }
    let rmean = rsum / 500;
    let beats = a.energy < rmean * 10;
    println!("  trained {} vs random mean {:<8}  {}", a.energy, rmean,
        if beats { "pass" } else { "FAIL" });
    ok &= beats;

    // Verification must accept a true proof.
    let easy = [0xFFu8; 32];
    let accept = verify_pow(&ham, &seed, 12345, a.solution, &a.traj_root, &easy);
    println!("  verifier accepts valid proof        {}", if accept { "pass" } else { "FAIL" });
    ok &= accept;

    // Verification must reject a tampered solution and a tampered trajectory.
    let reject_sol = !verify_pow(&ham, &seed, 12345, a.solution ^ 1, &a.traj_root, &easy);
    let mut bad_traj = a.traj_root;
    bad_traj[0] ^= 0xFF;
    let reject_traj = !verify_pow(&ham, &seed, 12345, a.solution, &bad_traj, &easy);
    println!("  verifier rejects tampered solution  {}", if reject_sol { "pass" } else { "FAIL" });
    println!("  verifier rejects tampered trail     {}", if reject_traj { "pass" } else { "FAIL" });
    ok &= reject_sol && reject_traj;

    // Degenerate weights must not pass the energy gate: this is the attack the
    // original weight-norm design was open to.
    let zero_cfg: u64 = 0;
    let gate_blocks_zero = ham.energy(zero_cfg) > ENERGY_GATE;
    println!("  energy gate blocks null config      {}", if gate_blocks_zero { "pass" } else { "FAIL" });
    ok &= gate_blocks_zero;

    #[cfg(feature = "cuda")]
    {
        println!();
        // A CUDA build on a machine with no usable device should still report
        // the CPU results honestly rather than failing outright.
        match gpu::init(0) {
            Ok(_) => ok &= gpu::selftest_gpu(&ham, &seed),
            Err(e) => println!("  GPU comparison skipped: {}", e),
        }
    }

    println!();
    println!("self-test {}", if ok { "PASSED" } else { "FAILED" });
    ok
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut node = "127.0.0.1:19777".to_string();
    let mut address = String::new();
    let mut threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let mut use_gpu = false;
    let mut threads_explicit = false;
    let mut disable_cpu = false;
    let mut disable_gpu = false;
    let mut autotune = true;
    let mut pool_addr: Option<String> = None;
    let mut gpu_device = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--node" => { i += 1; node = args[i].replace("http://", "").trim_end_matches('/').to_string(); }
            "--address" | "--wallet" => { i += 1; address = args[i].clone(); }
            "--threads" | "-t" => { i += 1; threads = args[i].parse().unwrap_or(threads); threads_explicit = true; }
            "--pool" => { i += 1; pool_addr = Some(args[i].replace("stratum+tcp://", "").trim_end_matches('/').to_string()); }
            "--gpu" => { use_gpu = true; }
            "--disable-cpu" => { disable_cpu = true; }
            "--disable-gpu" => { disable_gpu = true; }
            "--no-autotune" => { autotune = false; }
            "--device" => { i += 1; gpu_device = args[i].parse().unwrap_or(0); }
            "--selftest" => { std::process::exit(if selftest() { 0 } else { 1 }); }
            "--version" | "-v" => { println!("swarmqminer {}", VERSION); return; }
            "--help" | "-h" => {
                println!("swarmqminer --address sqt1... [--node HOST:PORT | --pool HOST:PORT]");
                println!("            [--threads N] [--gpu] [--device N]");
                println!("            [--disable-cpu] [--disable-gpu] [--no-autotune] [--selftest]");
                println!();
                println!("  --disable-cpu   run on the GPU only, leaving the processor free");
                println!("  --disable-gpu   run on the CPU only, even in a CUDA build");
                println!("  --no-autotune   skip the GPU launch-width sweep at startup");
                return;
            }
            other => { eprintln!("unknown argument: {}", other); return; }
        }
        i += 1;
    }

    if address.is_empty() {
        eprintln!("error: --address is required (your sqt1... payout address)");
        eprintln!("run 'swarmqwallet-cli new' to create one, or 'swarmqminer --help'");
        std::process::exit(1);
    }

    // Resolve what actually runs. --disable-gpu wins over --gpu, so a rig can be
    // switched to CPU-only without editing the rest of the command line.
    if disable_gpu {
        use_gpu = false;
    }
    let cpu_threads = if disable_cpu {
        0
    } else if use_gpu && !threads_explicit {
        // A CUDA build leaves the processor alone unless asked for both.
        0
    } else {
        threads
    };
    if cpu_threads == 0 && !use_gpu {
        eprintln!("error: nothing left to mine with.");
        if disable_cpu && disable_gpu {
            eprintln!("--disable-cpu and --disable-gpu together leave no device.");
        } else if disable_cpu {
            eprintln!("--disable-cpu needs --gpu, in a build made with --features cuda.");
        } else {
            eprintln!("give --threads N, or --gpu in a build made with --features cuda.");
        }
        std::process::exit(1);
    }

    banner(cpu_threads, use_gpu, &node, &address, &pool_addr);

    #[cfg(feature = "cuda")]
    if use_gpu {
        match gpu::init(gpu_device) {
            Ok(blocks) => {
                println!("  gpu          {}", gpu::device_name(gpu_device));
                if let Some(d) = gpu::device_info(gpu_device) {
                    println!("               {} SMs, sm {} MHz, memory {} MHz, compute {}.{}",
                        d.sms, d.sm_mhz, d.mem_mhz, d.capability.0, d.capability.1);
                }
                println!("               {} swarms in flight before tuning", blocks);
                // A GPU that does not reproduce the reference would have every
                // block it finds rejected, so refuse to mine on it at all.
                let probe_seed = [7u8; 32];
                let probe_ham = Hamiltonian::from_seed(&probe_seed);
                if !gpu::selftest_gpu(&probe_ham, &probe_seed) {
                    eprintln!();
                    eprintln!("GPU output does not match the reference implementation.");
                    eprintln!("Refusing to mine: every block found would be rejected.");
                    std::process::exit(1);
                }
                if autotune {
                    let probe_seed = [11u8; 32];
                    let probe_ham = Hamiltonian::from_seed(&probe_seed);
                    let t = gpu::autotune(&probe_ham, &probe_seed, false);
                    if t.attempts_per_sec > 0.0 {
                        println!("  tuned to     {} swarms, {:.0} attempts/s",
                            t.blocks, t.attempts_per_sec);
                    }
                }
                println!();
            }
            Err(e) => {
                eprintln!("GPU init failed: {}", e);
                std::process::exit(1);
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    if use_gpu {
        eprintln!("this build has no CUDA support; rebuild with --features cuda");
        std::process::exit(1);
    }
    let _ = gpu_device;

    let rpc = RpcClient::new(&node);
    let started = Instant::now();
    let job: Arc<Mutex<Option<Arc<Job>>>> = Arc::new(Mutex::new(None));
    let attempts = Arc::new(AtomicU64::new(0));
    let found = Arc::new(AtomicBool::new(false));
    let accepted = Arc::new(AtomicU64::new(0));
    let rejected = Arc::new(AtomicU64::new(0));
    // Shares that crossed a new block on the wire. Normal, so counted, not printed.
    let stale = Arc::new(AtomicU64::new(0));

    for t in 0..cpu_threads {
        let job = Arc::clone(&job);
        let attempts = Arc::clone(&attempts);
        let found = Arc::clone(&found);
        let accepted = Arc::clone(&accepted);
        let rejected = Arc::clone(&rejected);
        let node = node.clone();
        let start_time = started;
        std::thread::spawn(move || {
            let rpc = RpcClient::new(&node);
            let mut nonce: u64 = (t as u64) << 40;
            let mut current_id = 0u64;
            loop {
                let j = { job.lock().unwrap().clone() };
                let Some(j) = j else {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                };
                if j.template_id != current_id {
                    current_id = j.template_id;
                    nonce = ((t as u64) << 40) | (Instant::now().elapsed().as_nanos() as u64 & 0xFFFF);
                    found.store(false, Ordering::Relaxed);
                }
                // Batch so the job pointer is not re-read for every attempt.
                for _ in 0..64 {
                    nonce = nonce.wrapping_add(1);
                    let a = run_attempt(&j.ham, &j.seed, nonce);
                    attempts.fetch_add(1, Ordering::Relaxed);
                    if a.energy > ENERGY_GATE {
                        continue;
                    }
                    let ph = pow_hash(&a.traj_root, a.solution, nonce);
                    if hash_meets_target(&ph, &j.target) {
                        if found.swap(true, Ordering::SeqCst) {
                            break;
                        }
                        if let Some(pc) = &j.pool {
                            let payee = if dev_fee_active(start_time) { Some(DEV_ADDRESS) } else { None };
                            pc.submit(j.job_id, nonce, a.solution, &a.traj_root, payee);
                            found.store(false, Ordering::Relaxed);
                            break;
                        }
                        println!(
                            "[found] height {} nonce {} energy {}",
                            j.height, nonce, a.energy
                        );
                        let res = rpc.call(
                            "submitblock",
                            json!({
                                "template_id": j.template_id,
                                "nonce": nonce,
                                "solution": a.solution,
                                "traj_root": hex::encode(a.traj_root),
                            }),
                        );
                        match res {
                            Ok(v) => {
                                accepted.fetch_add(1, Ordering::Relaxed);
                                println!(
                                    "[block] ACCEPTED height {}  {}",
                                    v.get("height").and_then(|x| x.as_u64()).unwrap_or(0),
                                    v.get("hash").and_then(|x| x.as_str()).unwrap_or("")
                                );
                            }
                            Err(e) => {
                                rejected.fetch_add(1, Ordering::Relaxed);
                                println!("[block] rejected: {}", e);
                            }
                        }
                        break;
                    }
                }
            }
        });
    }


    // GPU driver: one thread feeds the device large nonce ranges.
    #[cfg(feature = "cuda")]
    if use_gpu {
        let job = Arc::clone(&job);
        let attempts = Arc::clone(&attempts);
        let accepted = Arc::clone(&accepted);
        let rejected = Arc::clone(&rejected);
        let node = node.clone();
        let started_gpu = started;
        std::thread::spawn(move || {
            let rpc = RpcClient::new(&node);
            let mut per_block: u64 = { let t = gpu::tuned_per_block(); if t > 0 { t } else { 32 } };
            let mut nonce_cursor: u64 = 0x4000_0000_0000;
            let mut current_id = 0u64;
            loop {
                let j = { job.lock().unwrap().clone() };
                let Some(j) = j else {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                };
                if j.template_id != current_id {
                    current_id = j.template_id;
                    nonce_cursor = nonce_cursor.wrapping_add(0x1_0000_0000);
                }

                let t0 = Instant::now();
                let res = gpu::search(&j.ham, &j.seed, nonce_cursor, per_block, &j.target);
                let elapsed = t0.elapsed().as_secs_f64();

                match res {
                    Ok((hit, done)) => {
                        attempts.fetch_add(done, Ordering::Relaxed);
                        nonce_cursor = nonce_cursor
                            .wrapping_add(done.max(1));

                        // Keep each launch near a second so new jobs are picked up
                        // promptly without starving the device.
                        if elapsed < 0.5 {
                            per_block = (per_block * 2).min(1 << 20);
                        } else if elapsed > 2.0 && per_block > 1 {
                            per_block /= 2;
                        }

                        if let Some(hit) = hit {
                            // Re-derive on the CPU before submitting, so a device
                            // fault can never put a bad block on the network.
                            let check = run_attempt(&j.ham, &j.seed, hit.nonce);
                            if check.solution != hit.solution || check.traj_root != hit.traj_root {
                                println!("[gpu]   device produced a mismatched proof, discarding");
                                continue;
                            }
                            if let Some(pc) = &j.pool {
                                let payee = if dev_fee_active(started_gpu) { Some(DEV_ADDRESS) } else { None };
                                pc.submit(j.job_id, hit.nonce, hit.solution, &hit.traj_root, payee);
                                continue;
                            }
                            println!("[found] height {} nonce {} energy {} (gpu)",
                                j.height, hit.nonce, check.energy);
                            match rpc.call("submitblock", json!({
                                "template_id": j.template_id,
                                "nonce": hit.nonce,
                                "solution": hit.solution,
                                "traj_root": hex::encode(hit.traj_root),
                            })) {
                                Ok(v) => {
                                    accepted.fetch_add(1, Ordering::Relaxed);
                                    println!("[block] ACCEPTED height {}  {}",
                                        v.get("height").and_then(|x| x.as_u64()).unwrap_or(0),
                                        v.get("hash").and_then(|x| x.as_str()).unwrap_or(""));
                                }
                                Err(e) => {
                                    rejected.fetch_add(1, Ordering::Relaxed);
                                    println!("[block] rejected: {}", e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[gpu]   {}", e);
                        std::thread::sleep(Duration::from_secs(2));
                    }
                }
            }
        });
    }

    // Pool mode: jobs arrive pushed over the socket, so there is no polling.
    if let Some(paddr) = pool_addr.clone() {
        let job2 = Arc::clone(&job);
        let found2 = Arc::clone(&found);
        let accepted2 = Arc::clone(&accepted);
        let rejected2 = Arc::clone(&rejected);
        let stale2 = Arc::clone(&stale);
        let conn_slot: Arc<Mutex<Option<Arc<pool::PoolConn>>>> = Arc::new(Mutex::new(None));
        let slot2 = Arc::clone(&conn_slot);

        let conn = pool::PoolConn::connect(
            &paddr,
            &address,
            move |pj| {
                let ham = Arc::new(Hamiltonian::from_seed(&pj.seed));
                let pc = slot2.lock().unwrap().clone();
                *job2.lock().unwrap() = Some(Arc::new(Job {
                    template_id: 0,
                    height: pj.height,
                    seed: pj.seed,
                    target: pj.share_target,
                    ham,
                    pool: pc,
                    job_id: pj.job_id,
                }));
                found2.store(false, Ordering::Relaxed);
                println!("[job]   height {}  share target {}", pj.height, &hex::encode(pj.share_target)[..16]);
            },
            move |ok, block, reason| {
                if ok {
                    accepted2.fetch_add(1, Ordering::Relaxed);
                    if block {
                        println!("[share] accepted - and it won the block");
                    }
                } else if reason == "stale job" {
                    stale2.fetch_add(1, Ordering::Relaxed);
                } else {
                    rejected2.fetch_add(1, Ordering::Relaxed);
                    println!("[share] rejected: {}", reason);
                }
            },
        );

        match conn {
            Ok(c) => {
                *conn_slot.lock().unwrap() = Some(Arc::clone(&c));
                println!("[pool]  connected to {}", paddr);
            }
            Err(e) => {
                eprintln!("cannot reach pool {}: {}", paddr, e);
                std::process::exit(1);
            }
        }

        let mut last = Instant::now();
        let mut last_attempts = 0u64;
        loop {
            std::thread::sleep(Duration::from_secs(15));
            let total = attempts.load(Ordering::Relaxed);
            let delta = total - last_attempts;
            println!(
                "[stat]  {:.1} attempts/s   shares {} accepted, {} rejected, {} stale",
                delta as f64 / last.elapsed().as_secs_f64(),
                accepted.load(Ordering::Relaxed),
                rejected.load(Ordering::Relaxed),
                stale.load(Ordering::Relaxed)
            );
            last_attempts = total;
            last = Instant::now();
        }
    }

    // Solo mode: poll the node for templates.
    let mut last_report = Instant::now();
    let mut last_attempts = 0u64;
    let mut last_height = u64::MAX;
    let mut last_dev = false;
    loop {
        let dev = dev_fee_active(started);
        if dev != last_dev {
            println!("[fee]   now mining for {}", if dev { "the dev address" } else { "you" });
            last_dev = dev;
        }
        let payout = if dev { DEV_ADDRESS } else { address.as_str() };
        match rpc.call("getblocktemplate", json!({ "address": payout })) {
            Ok(v) => {
                let tid = v.get("template_id").and_then(|x| x.as_u64()).unwrap_or(0);
                let height = v.get("height").and_then(|x| x.as_u64()).unwrap_or(0);
                let seed = v.get("seed").and_then(|x| x.as_str()).and_then(parse_hex32);
                let target = v.get("target").and_then(|x| x.as_str()).and_then(parse_hex32);
                if let (Some(seed), Some(target)) = (seed, target) {
                    let need_new = {
                        let cur = job.lock().unwrap();
                        match cur.as_ref() {
                            None => true,
                            Some(j) => j.height != height || dev != last_dev,
                        }
                    };
                    if need_new {
                        let ham = Arc::new(Hamiltonian::from_seed(&seed));
                        *job.lock().unwrap() = Some(Arc::new(Job {
                            template_id: tid,
                            height,
                            seed,
                            target,
                            ham,
                            pool: None,
                            job_id: 0,
                        }));
                        if height != last_height {
                            println!("[job]   height {}  target {}", height, &hex::encode(target)[..16]);
                            last_height = height;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[node]  {}", e);
                std::thread::sleep(Duration::from_secs(2));
            }
        }

        std::thread::sleep(Duration::from_secs(5));

        if last_report.elapsed() >= Duration::from_secs(15) {
            let total = attempts.load(Ordering::Relaxed);
            let delta = total - last_attempts;
            let rate = delta as f64 / last_report.elapsed().as_secs_f64();
            println!(
                "[stat]  {:.1} attempts/s   total {}   accepted {}   rejected {}",
                rate,
                total,
                accepted.load(Ordering::Relaxed),
                rejected.load(Ordering::Relaxed)
            );
            last_attempts = total;
            last_report = Instant::now();
        }
    }
}
