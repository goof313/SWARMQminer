// Validates the CUDA kernel's arithmetic primitives against the Rust reference
// by compiling them for the host with the device qualifiers stubbed out.
#define __device__
#define __constant__
#define __forceinline__ inline
#define __global__
#define __shared__

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static short c_tanh_lut[513];

#include "swarmq_primitives.inc"

int main(int argc, char **argv) {
    // Load the LUT emitted by the Rust build.
    FILE *f = fopen("tanh_lut.bin", "rb");
    if (!f) { fprintf(stderr, "tanh_lut.bin missing\n"); return 2; }
    if (fread(c_tanh_lut, sizeof(short), 513, f) != 513) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    const char *mode = argc > 1 ? argv[1] : "all";

    if (!strcmp(mode, "tanh") || !strcmp(mode, "all")) {
        long long probes[] = {0, 1, 100, -100, 12345, -12345, 32768, -32768,
                              65536, 131071, 131072, 200000, -200000, 99999, -1};
        printf("TANH");
        for (unsigned i = 0; i < sizeof(probes)/sizeof(probes[0]); i++)
            printf(" %lld", (long long)tanh_q15(probes[i]));
        printf("\n");
    }
    if (!strcmp(mode, "rng") || !strcmp(mode, "all")) {
        uint64_t st = 0xDEADBEEFCAFEBABEULL;
        printf("RNG");
        for (int i = 0; i < 8; i++) printf(" %llu", (unsigned long long)rng_next(&st));
        printf("\n");
        st = 42;
        printf("WEIGHT");
        for (int i = 0; i < 8; i++) printf(" %d", (int)rng_weight(&st));
        printf("\n");
    }
    if (!strcmp(mode, "seed") || !strcmp(mode, "all")) {
        uint64_t seed[4] = {0x0102030405060708ULL, 0x1112131415161718ULL,
                            0x2122232425262728ULL, 0x3132333435363738ULL};
        printf("ASEED");
        for (uint64_t n = 0; n < 5; n++)
            printf(" %llu", (unsigned long long)attempt_seed_u64(seed, n));
        printf("\n");
    }
    if (!strcmp(mode, "traj") || !strcmp(mode, "all")) {
        TrajDigest t; traj_init(&t, 0x1234567890ABCDEFULL);
        for (uint64_t i = 0; i < 10; i++) traj_absorb(&t, i * 0x9E3779B97F4A7C15ULL);
        uint8_t out[32]; traj_finish(&t, out);
        printf("TRAJ ");
        for (int i = 0; i < 32; i++) printf("%02x", out[i]);
        printf("\n");
    }
    if (!strcmp(mode, "blake3") || !strcmp(mode, "all")) {
        uint8_t in[64];
        for (int i = 0; i < 64; i++) in[i] = (uint8_t)i;
        uint8_t out[32];
        blake3_hash64(in, out);
        printf("BLAKE3 ");
        for (int i = 0; i < 32; i++) printf("%02x", out[i]);
        printf("\n");
        uint8_t zero[64]; memset(zero, 0, 64);
        blake3_hash64(zero, out);
        printf("BLAKE3Z ");
        for (int i = 0; i < 32; i++) printf("%02x", out[i]);
        printf("\n");
    }
    return 0;
}
