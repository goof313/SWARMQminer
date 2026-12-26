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

None. `DEV_FEE_PERCENT` in `src/main.rs` is 0.

MIT licensed.
