#define Q 15
#define ONE_Q 32768LL
#define N_SPINS 64
#define NANOS 7
#define LATENT 8
#define HIDDEN 32
#define STEPS 24
#define SYNC_INTERVAL 6
#define LR_SHIFT 14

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

static const uint32_t BLAKE3_IV[8] = {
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
