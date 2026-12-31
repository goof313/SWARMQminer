# SWARMQminer

The miner for [SWARMQuantum](https://github.com/goof313/SWARMQuantum). CPU and
NVIDIA CUDA. Mines to a pool or solo against your own node.

Mining here is not hashing. One attempt is one full training run: seven tiny
networks trained for 24 steps in fixed-point integer arithmetic to drive down
the energy of that block's Ising lattice.

## Install

```bash
curl -sL https://raw.githubusercontent.com/goof313/SWARMQminer/main/install/install-miner.sh -o install-miner.sh
chmod +x install-miner.sh
./install-miner.sh
```

The installer builds with CUDA when it finds `nvcc`, and CPU-only otherwise.

## Run

```bash
# pool
swarmqminer --pool pool.host:19790 --address sqt1yourAddress

# solo
swarmqminer --node 127.0.0.1:19777 --address sqt1yourAddress

# GPU
swarmqminer --pool pool.host:19790 --address sqt1yourAddress --gpu
```

| Flag | Meaning |
|---|---|
| `--threads N` | CPU worker threads. Defaults to every core, or 0 when `--gpu` is set. |
| `--gpu` / `--device N` | Use CUDA, optionally choosing the device. |
| `--disable-cpu` | Run on the GPU only, leaving the processor free for the node. |
| `--no-autotune` | Skip the GPU launch-width sweep at startup. |
| `--disable-gpu` | Run on the CPU only, even in a CUDA build. Wins over `--gpu`. |
| `--selftest` | Check this build against the reference and exit. |

## HiveOS

```bash
cargo build --release --features cuda
./hiveos/build-hiveos-package.sh
```

Install the resulting tarball as a custom miner. In the flight sheet, put the
pool as the URL and your `sqt1…` address as the wallet. Add `--node` to the
extra arguments to mine solo instead.

## Downloads

Releases ship **separate CPU and GPU builds**, labelled in the filename:

| Package | What it is |
|---|---|
| `…-cpu-linux-x86_64.tar.gz` | CPU only, statically linked, no glibc requirement. |
| `…-cpu-windows-x86_64.zip` | CPU only, Windows. |
| `…-cpu-hiveos.tar.gz` | CPU only, HiveOS custom miner. |
| `…-gpu-linux-x86_64.tar.gz` | CUDA. Needs glibc 2.34+ and the NVIDIA driver. |
| `…-gpu-hiveos.tar.gz` | CUDA, HiveOS layout. Check your image's glibc first. |

The CPU builds are static on purpose, so they run on any distribution. A CUDA
build cannot be static — it links the driver's runtime — so if your rig's glibc
is older than the build host's, build on the rig instead.

## Picking a device

The CPU path detects AVX2 and AVX-512 at runtime and uses the widest one the
processor has; the banner prints what it found and what it chose. One binary
therefore runs everywhere rather than needing a build per instruction set. The
gain is modest on this workload, around 6% for AVX-512, because the trainer is
a dependency chain over small matrices rather than a throughput-bound kernel.
`SWQ_SIMD=scalar|avx2` forces a path so you can measure it on your own hardware.

On the GPU, occupancy is limited by shared memory rather than registers, so the
best number of concurrent swarms is not something that can be read off the
card's name. The miner sweeps launch widths against an unreachable target at
startup, prints the rate for each, and keeps the fastest. It also reports the
core and memory clocks it sees. `--no-autotune` skips the sweep.

## Determinism

Consensus is integer-only, so a training run is bit-identical on every device.
The CUDA kernel mirrors the Rust reference exactly — same tanh table, same
shifts, same PRNG, same trajectory digest — and `--gpu` runs a bit-exactness
check against the CPU before mining. **If a GPU does not reproduce the
reference, the miner refuses to mine on it**, because every block that device
found would be rejected by the network.

Building for other architectures:

```bash
SWQ_CUDA_ARCH=75,86,89 cargo build --release --features cuda
```

The default list covers Turing (`75` — CMP 40HX, RTX 20-series), Ampere
(`86` — CMP 30HX, RTX 30-series, A400) and Ada (`89` — RTX 40-series). The build
reads your toolkit version and silently drops any architecture it cannot
compile, so an older CUDA still produces a working binary for the cards it does
support. Note that CUDA 13 removed Maxwell, Pascal and Volta: on that toolkit
the floor is sm_75. Release packages are built with CUDA 13.

## Dev fee

1.5%. For 3 seconds in every 200 the miner works for the developer address instead of yours; the banner prints this at startup. `DEV_FEE_PERCENT` in `src/main.rs` sets it, and 0.0 turns it off.

MIT licensed.
