// SWARMQuantum CUDA kernel - Swarm Proof-of-Training.
//
// One swarm per CUDA block, 64 threads (one per spin). Every arithmetic
// operation mirrors the Rust reference in swq-core exactly: same fixed-point
// shifts, same tanh table, same PRNG, same trajectory digest. A mismatch of one
// bit produces a rejected block, so the host self-test compares GPU output
// against the CPU reference before mining starts.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define Q 15
#define ONE_Q 32768LL
#define N_SPINS 64
#define NANOS 7
#define LATENT 8
#define HIDDEN 32
#define STEPS 24
#define SYNC_INTERVAL 6
#define LR_SHIFT 14

__constant__ short c_tanh_lut[513];

// ---------------------------------------------------------------------------
// Fixed point helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ long long tanh_q15(long long x) {
    bool neg = x < 0;
    long long a = neg ? -x : x;
    long long v;
    if (a >= 131072LL) {
        v = 32767LL;
    } else {
        int idx = (int)(a >> 8);
        long long frac = a & 0xFF;
        long long lo = (long long)c_tanh_lut[idx];
        long long hi = (long long)c_tanh_lut[idx + 1];
        v = lo + (((hi - lo) * frac) >> 8);
    }
    return neg ? -v : v;
}

__device__ __forceinline__ long long dtanh_q15(long long m) {
    return ONE_Q - ((m * m) >> Q);
}

__device__ __forceinline__ short clamp_i16(long long v) {
    if (v > 32767LL) return (short)32767;
    if (v < -32768LL) return (short)-32768;
    return (short)v;
}

// ---------------------------------------------------------------------------
// splitmix64, matching swq_core::Rng
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t rng_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ short rng_weight(uint64_t *state) {
    uint64_t r = rng_next(state);
    short v = (short)(uint16_t)(r >> 48);
    return (short)(v >> 2);
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int n) {
    // A shift of 64 is undefined, so n == 0 has to be handled on its own.
    return n == 0 ? x : ((x << n) | (x >> (64 - n)));
}

__device__ __forceinline__ uint64_t attempt_seed_u64(const uint64_t seed[4], uint64_t nonce) {
    uint64_t acc = nonce;
    for (int i = 0; i < 4; i++) {
        acc ^= rotl64(seed[i], (i * 16) & 63);
    }
    uint64_t z = acc + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Trajectory digest, matching swq_core::TrajDigest
// ---------------------------------------------------------------------------

struct TrajDigest {
    uint64_t acc[4];
};

__device__ __forceinline__ void traj_init(TrajDigest *t, uint64_t seed) {
    t->acc[0] = seed ^ 0x6A09E667F3BCC908ULL;
    t->acc[1] = rotl64(seed, 17) ^ 0xBB67AE8584CAA73BULL;
    t->acc[2] = rotl64(seed, 31) ^ 0x3C6EF372FE94F82BULL;
    t->acc[3] = rotl64(seed, 47) ^ 0xA54FF53A5F1D36F1ULL;
}

__device__ __forceinline__ void traj_absorb(TrajDigest *t, uint64_t v) {
    uint64_t x = v ^ t->acc[0];
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    uint64_t a0 = t->acc[1] + x;
    uint64_t a1 = t->acc[2] ^ rotl64(x, 23);
    uint64_t a2 = t->acc[3] + rotl64(x, 41);
    uint64_t a3 = x ^ rotl64(a0, 11);
    t->acc[0] = a0; t->acc[1] = a1; t->acc[2] = a2; t->acc[3] = a3;
}

__device__ __forceinline__ void traj_finish(TrajDigest *t, uint8_t out[32]) {
    for (int i = 0; i < 4; i++) traj_absorb(t, 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < 4; i++) {
        uint64_t v = t->acc[i];
        for (int b = 0; b < 8; b++) out[i * 8 + b] = (uint8_t)(v >> (8 * b));
    }
}

// ---------------------------------------------------------------------------
// BLAKE3, single 64-byte block, root output - matches swq_core::pow_hash
// ---------------------------------------------------------------------------

__device__ __constant__ uint32_t BLAKE3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void blake3_g(uint32_t *s, int a, int b, int c, int d,
                                         uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

__device__ void blake3_hash64(const uint8_t in[64], uint8_t out[32]) {
    uint32_t m[16];
    for (int i = 0; i < 16; i++) {
        m[i] = (uint32_t)in[i * 4] | ((uint32_t)in[i * 4 + 1] << 8) |
               ((uint32_t)in[i * 4 + 2] << 16) | ((uint32_t)in[i * 4 + 3] << 24);
    }
    uint32_t s[16];
    for (int i = 0; i < 8; i++) s[i] = BLAKE3_IV[i];
    s[8] = BLAKE3_IV[0]; s[9] = BLAKE3_IV[1];
    s[10] = BLAKE3_IV[2]; s[11] = BLAKE3_IV[3];
    s[12] = 0;            // counter low
    s[13] = 0;            // counter high
    s[14] = 64;           // block length
    s[15] = 1 | 2 | 8;    // CHUNK_START | CHUNK_END | ROOT

    const int SCHED[7][16] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8},
        {3,4,10,12,13,2,7,14,6,5,9,0,11,15,8,1},
        {10,7,12,9,14,3,13,15,4,0,11,2,5,8,1,6},
        {12,13,9,11,15,10,14,8,7,2,5,3,0,1,6,4},
        {9,14,11,5,8,12,15,1,13,3,0,10,2,6,4,7},
        {11,15,5,0,1,9,8,6,14,10,2,12,3,4,7,13}
    };
    for (int r = 0; r < 7; r++) {
        const int *p = SCHED[r];
        blake3_g(s, 0, 4, 8, 12, m[p[0]], m[p[1]]);
        blake3_g(s, 1, 5, 9, 13, m[p[2]], m[p[3]]);
        blake3_g(s, 2, 6, 10, 14, m[p[4]], m[p[5]]);
        blake3_g(s, 3, 7, 11, 15, m[p[6]], m[p[7]]);
        blake3_g(s, 0, 5, 10, 15, m[p[8]], m[p[9]]);
        blake3_g(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
        blake3_g(s, 2, 7, 8, 13, m[p[12]], m[p[13]]);
        blake3_g(s, 3, 4, 9, 14, m[p[14]], m[p[15]]);
    }
    for (int i = 0; i < 8; i++) {
        uint32_t v = s[i] ^ s[i + 8];
        out[i * 4 + 0] = (uint8_t)(v);
        out[i * 4 + 1] = (uint8_t)(v >> 8);
        out[i * 4 + 2] = (uint8_t)(v >> 16);
        out[i * 4 + 3] = (uint8_t)(v >> 24);
    }
}

// ---------------------------------------------------------------------------
// Per-swarm shared state
// ---------------------------------------------------------------------------

struct SwarmShared {
    signed char j[N_SPINS][N_SPINS];
    signed char h[N_SPINS];
    short w1[NANOS][HIDDEN][LATENT];
    short b1[NANOS][HIDDEN];
    short w2[NANOS][N_SPINS][HIDDEN];
    short b2[NANOS][N_SPINS];
    short z0[NANOS][LATENT];
    int a1[HIDDEN];
    int m[N_SPINS];
    long long gm[N_SPINS];
    int gp2[N_SPINS];
    long long step_energy[NANOS];
    long long ereduce[N_SPINS];
    unsigned long long best_config;
    long long best_energy;
    long long step_best_energy;
    unsigned long long step_best_config;
};

/// Energy of a hard configuration, computed across the block.
///
/// Thread `tid` owns spin `tid` and sums its row over j > tid, so every term of
/// sum_{i<j} is counted exactly once. Integer addition is associative, so the
/// result is bit-identical to the reference's serial order whatever order the
/// reduction runs in. Every thread returns the same total.
__device__ __forceinline__ long long ising_energy_parallel(
    SwarmShared *sh, unsigned long long cfg, long long *scratch)
{
    const int tid = threadIdx.x;
    long long part = 0;
    if (tid < N_SPINS) {
        const int sa = ((cfg >> tid) & 1ULL) ? 1 : -1;
        long long acc = 0;
        for (int b = tid + 1; b < N_SPINS; b++) {
            const int sb = ((cfg >> b) & 1ULL) ? 1 : -1;
            acc += (long long)sh->j[tid][b] * sa * sb;
        }
        acc += (long long)sh->h[tid] * sa;
        part = -acc;
    }
    scratch[tid] = part;
    __syncthreads();
    // Tree reduction over the 64 lanes.
    for (int stride = N_SPINS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    return scratch[0];
}

// ---------------------------------------------------------------------------
// Mining kernel
// ---------------------------------------------------------------------------

extern "C" __global__ void swq_mine(
    const signed char *g_j,      // 64*64
    const signed char *g_h,      // 64
    const uint64_t *g_seed,      // 4 words
    uint64_t start_nonce,
    uint64_t nonces_per_block,
    long long energy_gate,
    const uint8_t *g_target,     // 32 bytes, big-endian
    unsigned int *g_found,       // flag
    uint64_t *g_out_nonce,
    uint64_t *g_out_solution,
    uint8_t *g_out_traj)
{
    extern __shared__ unsigned char smem[];
    SwarmShared *sh = (SwarmShared *)smem;
    const int tid = threadIdx.x;

    // Load the block's Hamiltonian once.
    for (int idx = tid; idx < N_SPINS * N_SPINS; idx += blockDim.x) {
        ((signed char *)sh->j)[idx] = g_j[idx];
    }
    if (tid < N_SPINS) sh->h[tid] = g_h[tid];
    uint64_t seed[4];
    for (int i = 0; i < 4; i++) seed[i] = g_seed[i];
    __shared__ uint8_t s_target[32];
    if (tid < 32) s_target[tid] = g_target[tid];
    __syncthreads();

    const uint64_t base = start_nonce + (uint64_t)blockIdx.x * nonces_per_block;

    __shared__ int s_stop;
    for (uint64_t k = 0; k < nonces_per_block; k++) {
        // One thread reads the flag and broadcasts it. Reading it per-thread
        // lets warps disagree while another block is setting it, which would
        // retire part of the block and leave the rest at __syncthreads() with
        // undefined results.
        if (tid == 0) s_stop = *(volatile unsigned int *)g_found ? 1 : 0;
        __syncthreads();
        if (s_stop) break;
        const uint64_t nonce = base + k;
        const uint64_t aseed = attempt_seed_u64(seed, nonce);

        // Initialise the swarm. Thread 0 drives the PRNG so the draw order
        // matches the reference exactly.
        if (tid == 0) {
            uint64_t st = aseed;
            for (int n = 0; n < NANOS; n++) {
                for (int k2 = 0; k2 < HIDDEN; k2++)
                    for (int j2 = 0; j2 < LATENT; j2++) sh->w1[n][k2][j2] = rng_weight(&st);
                for (int k2 = 0; k2 < HIDDEN; k2++) sh->b1[n][k2] = rng_weight(&st);
                for (int i2 = 0; i2 < N_SPINS; i2++)
                    for (int k2 = 0; k2 < HIDDEN; k2++) sh->w2[n][i2][k2] = rng_weight(&st);
                for (int i2 = 0; i2 < N_SPINS; i2++) sh->b2[n][i2] = rng_weight(&st);
                for (int j2 = 0; j2 < LATENT; j2++) sh->z0[n][j2] = rng_weight(&st);
            }
            sh->best_config = 0ULL;
            sh->best_energy = 0x7FFFFFFFFFFFFFFFLL;
        }
        __syncthreads();

        TrajDigest traj;
        traj_init(&traj, aseed);

        for (int step = 0; step < STEPS; step++) {
            if (tid == 0) {
                sh->step_best_energy = 0x7FFFFFFFFFFFFFFFLL;
                sh->step_best_config = sh->best_config;
            }
            __syncthreads();

            for (int n = 0; n < NANOS; n++) {
                // Latent vector from the nano's base plus the swarm broadcast.
                long long z[LATENT];
                unsigned long long bc = sh->best_config;
                for (int j2 = 0; j2 < LATENT; j2++) {
                    unsigned int chunk = (unsigned int)((bc >> (j2 * 8)) & 0xFF);
                    long long spin_sum = 0;
                    for (int b = 0; b < 8; b++) spin_sum += ((chunk >> b) & 1u) ? 1 : -1;
                    z[j2] = (long long)sh->z0[n][j2] + (spin_sum << 9);
                }

                // Forward: hidden layer.
                if (tid < HIDDEN) {
                    long long acc = 0;
                    for (int j2 = 0; j2 < LATENT; j2++)
                        acc += (long long)sh->w1[n][tid][j2] * z[j2];
                    sh->a1[tid] = (int)tanh_q15((acc >> Q) + (long long)sh->b1[n][tid]);
                }
                __syncthreads();

                // Forward: spin layer, one spin per thread.
                long long m_i = 0;
                if (tid < N_SPINS) {
                    long long acc = 0;
                    for (int k2 = 0; k2 < HIDDEN; k2++)
                        acc += (long long)sh->w2[n][tid][k2] * (long long)sh->a1[k2];
                    m_i = tanh_q15((acc >> Q) + (long long)sh->b2[n][tid]);
                    sh->m[tid] = (int)m_i;
                }
                __syncthreads();

                // Hard configuration and its true energy, computed in parallel.
                __shared__ unsigned long long s_cfg;
                if (tid == 0) {
                    unsigned long long cfg = 0ULL;
                    for (int i2 = 0; i2 < N_SPINS; i2++)
                        if (sh->m[i2] >= 0) cfg |= (1ULL << i2);
                    s_cfg = cfg;
                }
                __syncthreads();
                const unsigned long long cfg = s_cfg;
                const long long e = ising_energy_parallel(sh, cfg, sh->ereduce);
                if (tid == 0) {
                    sh->step_energy[n] = e;
                    if (e < sh->step_best_energy) {
                        sh->step_best_energy = e;
                        sh->step_best_config = cfg;
                    }
                }
                __syncthreads();

                // Mean-field gradient with respect to each magnetisation.
                if (tid < N_SPINS) {
                    long long acc = 0;
                    for (int b = 0; b < N_SPINS; b++)
                        acc += (long long)sh->j[tid][b] * (long long)sh->m[b];
                    sh->gm[tid] = -acc - (long long)sh->h[tid] * ONE_Q;
                }
                __syncthreads();

                // Backward through the spin layer.
                if (tid < N_SPINS) {
                    sh->gp2[tid] = (int)((sh->gm[tid] * dtanh_q15(m_i)) >> Q);
                }
                __syncthreads();

                // Gradient into the hidden activations, then both weight updates.
                long long g_a1_k = 0;
                if (tid < HIDDEN) {
                    for (int i2 = 0; i2 < N_SPINS; i2++)
                        g_a1_k += ((long long)sh->gp2[i2] * (long long)sh->w2[n][i2][tid]) >> Q;
                }
                __syncthreads();

                if (tid < N_SPINS) {
                    long long gp2_i = (long long)sh->gp2[tid];
                    for (int k2 = 0; k2 < HIDDEN; k2++) {
                        long long g = (gp2_i * (long long)sh->a1[k2]) >> Q;
                        sh->w2[n][tid][k2] =
                            clamp_i16((long long)sh->w2[n][tid][k2] - (g >> LR_SHIFT));
                    }
                    sh->b2[n][tid] = clamp_i16((long long)sh->b2[n][tid] - (gp2_i >> LR_SHIFT));
                }
                if (tid < HIDDEN) {
                    long long gp1 = (g_a1_k * dtanh_q15((long long)sh->a1[tid])) >> Q;
                    for (int j2 = 0; j2 < LATENT; j2++) {
                        long long g = (gp1 * z[j2]) >> Q;
                        sh->w1[n][tid][j2] =
                            clamp_i16((long long)sh->w1[n][tid][j2] - (g >> LR_SHIFT));
                    }
                    sh->b1[n][tid] = clamp_i16((long long)sh->b1[n][tid] - (gp1 >> LR_SHIFT));
                }
                __syncthreads();
            }

            if (tid == 0) {
                if (sh->step_best_energy < sh->best_energy) {
                    sh->best_energy = sh->step_best_energy;
                    sh->best_config = sh->step_best_config;
                }
            }
            __syncthreads();

            // Trajectory commitment, identical order to the reference.
            traj_absorb(&traj, (uint64_t)step);
            for (int n = 0; n < NANOS; n++) traj_absorb(&traj, (uint64_t)sh->step_energy[n]);
            traj_absorb(&traj, sh->best_config);

            // Swarm rule: restart the weakest nano from the strongest, perturbed.
            if (((step + 1) % SYNC_INTERVAL) == 0 && (step + 1) < STEPS) {
                __shared__ int s_worst, s_best;
                if (tid == 0) {
                    int worst = 0, best_n = 0;
                    for (int n = 1; n < NANOS; n++) {
                        if (sh->step_energy[n] > sh->step_energy[worst]) worst = n;
                        if (sh->step_energy[n] < sh->step_energy[best_n]) best_n = n;
                    }
                    s_worst = worst; s_best = best_n;
                }
                __syncthreads();
                if (s_worst != s_best) {
                    if (tid == 0) {
                        uint64_t pr = aseed ^ ((uint64_t)step << 32) ^ ((uint64_t)s_worst << 8)
                                      ^ 0xA5A55A5A12348765ULL;
                        // Copy then perturb, in reference draw order.
                        for (int i2 = 0; i2 < N_SPINS; i2++)
                            for (int k2 = 0; k2 < HIDDEN; k2++) {
                                short v = sh->w2[s_best][i2][k2];
                                int d = ((int)rng_weight(&pr)) >> 4;
                                sh->w2[s_worst][i2][k2] = clamp_i16((long long)v + d);
                            }
                        for (int k2 = 0; k2 < HIDDEN; k2++)
                            for (int j2 = 0; j2 < LATENT; j2++)
                                sh->w1[s_worst][k2][j2] = sh->w1[s_best][k2][j2];
                        for (int k2 = 0; k2 < HIDDEN; k2++)
                            sh->b1[s_worst][k2] = sh->b1[s_best][k2];
                        for (int i2 = 0; i2 < N_SPINS; i2++)
                            sh->b2[s_worst][i2] = sh->b2[s_best][i2];
                        for (int j2 = 0; j2 < LATENT; j2++) {
                            short v = sh->z0[s_best][j2];
                            int d = ((int)rng_weight(&pr)) >> 3;
                            sh->z0[s_worst][j2] = clamp_i16((long long)v + d);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Evaluate the finished attempt.
        if (tid == 0) {
            if (sh->best_energy <= energy_gate) {
                uint8_t traj_root[32];
                TrajDigest tcopy = traj;
                traj_finish(&tcopy, traj_root);

                uint8_t buf[64];
                for (int i = 0; i < 32; i++) buf[i] = traj_root[i];
                for (int i = 0; i < 8; i++) buf[32 + i] = (uint8_t)(sh->best_config >> (8 * i));
                for (int i = 0; i < 8; i++) buf[40 + i] = (uint8_t)(nonce >> (8 * i));
                const char dom[8] = {'S','W','Q','P','O','W','v','1'};
                for (int i = 0; i < 8; i++) buf[48 + i] = (uint8_t)dom[i];
                for (int i = 56; i < 64; i++) buf[i] = 0;

                uint8_t ph[32];
                blake3_hash64(buf, ph);

                bool ok = true;
                for (int i = 0; i < 32; i++) {
                    if (ph[i] < s_target[i]) break;
                    if (ph[i] > s_target[i]) { ok = false; break; }
                }
                if (ok && atomicCAS(g_found, 0u, 1u) == 0u) {
                    *g_out_nonce = nonce;
                    *g_out_solution = sh->best_config;
                    for (int i = 0; i < 32; i++) g_out_traj[i] = traj_root[i];
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host-side C ABI
// ---------------------------------------------------------------------------

struct SwqCuda {
    signed char *d_j;
    signed char *d_h;
    uint64_t *d_seed;
    uint8_t *d_target;
    unsigned int *d_found;
    uint64_t *d_nonce;
    uint64_t *d_solution;
    uint8_t *d_traj;
    int threads;
    int blocks;
    size_t shmem;
};

static SwqCuda g_ctx;
static int g_ready = 0;

extern "C" int swq_cuda_init(int device, const short *tanh_lut, int *out_blocks) {
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return -1;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return -2;

    size_t shmem = sizeof(SwarmShared);
    // Opt in to the larger dynamic shared-memory limit where the device allows it.
    cudaFuncSetAttribute((const void *)swq_mine,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    if (shmem > prop.sharedMemPerBlockOptin && shmem > prop.sharedMemPerBlock) {
        fprintf(stderr, "swq_cuda: swarm needs %zu bytes of shared memory, device offers %zu\n",
                shmem, prop.sharedMemPerBlockOptin);
        return -3;
    }

    if (cudaMemcpyToSymbol(c_tanh_lut, tanh_lut, sizeof(short) * 513) != cudaSuccess) return -4;

    int per_sm = (int)(prop.sharedMemPerMultiprocessor / shmem);
    if (per_sm < 1) per_sm = 1;
    int blocks = prop.multiProcessorCount * per_sm;
    if (blocks < 1) blocks = 1;

    g_ctx.threads = 64;
    g_ctx.blocks = blocks;
    g_ctx.shmem = shmem;

    if (cudaMalloc(&g_ctx.d_j, N_SPINS * N_SPINS) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_h, N_SPINS) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_seed, 4 * sizeof(uint64_t)) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_target, 32) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_found, sizeof(unsigned int)) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_nonce, sizeof(uint64_t)) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_solution, sizeof(uint64_t)) != cudaSuccess) return -5;
    if (cudaMalloc(&g_ctx.d_traj, 32) != cudaSuccess) return -5;

    g_ready = 1;
    if (out_blocks) *out_blocks = blocks;
    fprintf(stderr, "swq_cuda: %s, %d SMs, %d blocks x 64 threads, %zu B shared/swarm\n",
            prop.name, prop.multiProcessorCount, blocks, shmem);
    return 0;
}

/// Search a nonce range. Returns 1 when a solution was found.
extern "C" int swq_cuda_search(
    const signed char *j, const signed char *h, const uint64_t *seed,
    uint64_t start_nonce, uint64_t nonces_per_block, long long energy_gate,
    const unsigned char *target,
    uint64_t *found_nonce, uint64_t *found_solution, unsigned char *found_traj,
    uint64_t *attempts_done)
{
    if (!g_ready) return -1;
    cudaMemcpy(g_ctx.d_j, j, N_SPINS * N_SPINS, cudaMemcpyHostToDevice);
    cudaMemcpy(g_ctx.d_h, h, N_SPINS, cudaMemcpyHostToDevice);
    cudaMemcpy(g_ctx.d_seed, seed, 4 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(g_ctx.d_target, target, 32, cudaMemcpyHostToDevice);
    cudaMemset(g_ctx.d_found, 0, sizeof(unsigned int));

    swq_mine<<<g_ctx.blocks, g_ctx.threads, g_ctx.shmem>>>(
        g_ctx.d_j, g_ctx.d_h, g_ctx.d_seed, start_nonce, nonces_per_block,
        energy_gate, g_ctx.d_target, g_ctx.d_found, g_ctx.d_nonce,
        g_ctx.d_solution, g_ctx.d_traj);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "swq_cuda: kernel failed: %s\n", cudaGetErrorString(err));
        return -2;
    }
    if (attempts_done) *attempts_done = (uint64_t)g_ctx.blocks * nonces_per_block;

    unsigned int found = 0;
    cudaMemcpy(&found, g_ctx.d_found, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (!found) return 0;
    cudaMemcpy(found_nonce, g_ctx.d_nonce, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(found_solution, g_ctx.d_solution, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(found_traj, g_ctx.d_traj, 32, cudaMemcpyDeviceToHost);
    return 1;
}

extern "C" int swq_cuda_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" void swq_cuda_device_name(int device, char *buf, int buflen) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        snprintf(buf, buflen, "%s", prop.name);
    } else {
        snprintf(buf, buflen, "unknown");
    }
}

/// Device facts the miner reports and tunes against.
extern "C" int swq_cuda_device_info(int device, int *sm_count, int *sm_clock_khz,
                                    int *mem_clock_khz, int *shared_per_sm,
                                    int *major, int *minor) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return -1;
    if (sm_count) *sm_count = p.multiProcessorCount;
    if (shared_per_sm) *shared_per_sm = (int)p.sharedMemPerMultiprocessor;
    if (major) *major = p.major;
    if (minor) *minor = p.minor;
    // CUDA 13 removed clockRate and memoryClockRate from cudaDeviceProp. The
    // attribute queries work on 11, 12 and 13 alike, so use those for both and
    // report 0 if the driver will not answer.
    if (sm_clock_khz) {
        if (cudaDeviceGetAttribute(sm_clock_khz, cudaDevAttrClockRate, device) != cudaSuccess) {
            *sm_clock_khz = 0;
        }
    }
    if (mem_clock_khz) {
        if (cudaDeviceGetAttribute(mem_clock_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess) {
            *mem_clock_khz = 0;
        }
    }
    return 0;
}

/// Override the launch width chosen at init, so the host can tune it.
extern "C" void swq_cuda_set_blocks(int blocks) {
    if (blocks > 0) g_ctx.blocks = blocks;
}

extern "C" int swq_cuda_get_blocks() { return g_ctx.blocks; }
