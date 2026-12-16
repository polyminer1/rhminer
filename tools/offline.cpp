#include "precomp.h"
#include "MinersLib/Pascal/RandomHash.h"
#include <cstdio>
#include <cstdlib>
#include <malloc.h>
#include <intrin.h>

// Standalone driver. Only the CPU hash object and its algorithm dependencies link here.
void* RH_SysAlloc(size_t bytes) {
    auto p = _aligned_malloc(bytes, 4096);
    if (!p) std::abort();
    return p;
}
void RH_SysFree(void* p) { _aligned_free(p); }
void PrintOut(const char* fmt, ...) { std::fputs(fmt, stderr); std::abort(); }
bool g_isSSE3Supported = true, g_isSSE4Supported = true, g_isAVX2Supported = true;

// Damage one saved round after a real search. Recomputing the same
// primary directly gives the expected digest without trusting the clone.
static int checkCacheRecovery() {
    RandomHash_State* states = nullptr;
    RandomHash_CreateMany(&states, 2);
    U8 header[PascalHeaderSizeV5] = {};
    for (unsigned test = 0; test < 5; ++test) {
        RandomHashResult warm, cold;
        auto s = states;
        header[0] = U8(test);
        for (U32 n = 1; n <= 256; ++n) {
            RandomHash_SetHeader(s, header, sizeof header, 0);
            RandomHash_Search(s, warm, n);
            if (s->m_partiallyComputedCount && s->m_partiallyComputedNonceHeader != U32_Max) break;
        }
        if (!s->m_partiallyComputedCount) return 6;
        auto clone = s->m_pPartiallyComputedOutputsClone;
        const U32 nonce = s->m_partiallyComputedNonceHeader;
        RandomHash_SetHeader(s+1, header, sizeof header, 0);
        RandomHash_Search(s+1, cold, nonce);
        if (!clone->size || !cold.count) return 7;
        switch (test) {
            case 0: clone->size = 0; break;
            case 1: clone->size = U32_Max; break;
            case 2: clone->strides[0] = nullptr; break;
            case 3: *clone->strides[0] = U32_Max; break;
            case 4: *clone->strides[clone->size-1] = 0; break;
        }
        RandomHash_Search(s, warm, nonce + 1);
        if (warm.count != cold.count || warm.nonces[0] != nonce ||
            memcmp(warm.nonces, cold.nonces, cold.count*sizeof(U32)) ||
            memcmp(warm.hashes, cold.hashes, cold.count*sizeof(cold.hashes[0]))) return 8;
    }
    RandomHash_DestroyMany(states, 2);
    std::puts("Five invalid cache cases matched clean searches.");
    return 0;
}

int main(int argc, char** argv) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    int regs[4];
    __cpuidex(regs, 7, 0);
    if (!(regs[1] & 32) || !IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) return 3;
    if (argc == 2 && !strcmp(argv[1], "--check-cache")) return checkCacheRecovery();
    if (argc < 3 || argc > 4) return 1;
    unsigned n = std::strtoul(argv[1], nullptr, 10);
    unsigned seed = std::strtoul(argv[2], nullptr, 10);
    if (!n || n > 200000 || !seed) return 1;
    FILE* trace = argc == 4 ? std::fopen(argv[3], "wb") : nullptr;
    if (argc == 4 && !trace) return 2;
    auto randomWord = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    RandomHash_State* state = nullptr;
    RandomHash_CreateMany(&state, 1);
    RandomHashResult out;
    U8 header[PascalHeaderSizeV5];
    U32 next = 0, nonce = 0, checksum = 0, headers = 0, resumed = 0, total = 0;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (unsigned i=0; i<n; ++i) {
        if (i == next) {
            for (auto& b : header) b = headers == 0 ? 0 : headers == 1 ? 255 : U8(randomWord());
            RandomHash_SetHeader(state, header, sizeof header, 0);
            nonce = headers < 2 ? (headers ? 0xfffffffeu : 0u) : randomWord();
            next += headers < 2 ? 8 : 1 + randomWord() % 113;
            ++headers;
        }
        if (state->m_partiallyComputedNonceHeader == U32_Max) ++nonce;
        else ++resumed;
        RandomHash_Search(state, out, nonce);
        if (!out.count || out.count > RandomHashResult::MaxHashes) return 4;
        total += out.count;
        for (U32 j=0; j<out.count; ++j) checksum = _rotl(checksum, 5) ^ out.hashes[j][0] ^ out.nonces[j];
        if (trace) {
            if (std::fwrite(&out.count, sizeof(U32), 1, trace) != 1 ||
                std::fwrite(out.nonces, sizeof(U32), out.count, trace) != out.count ||
                std::fwrite(out.hashes, sizeof(out.hashes[0]), out.count, trace) != out.count) return 5;
        }
    }
    double seconds = std::chrono::duration<double>(Clock::now()-start).count();
    if (trace && std::fclose(trace)) return 6;
    RandomHash_DestroyMany(state, 1);
    std::printf("%u,%u,%u,%u,%08x,%.6f,%.3f\n", n, headers, resumed, total, checksum, seconds, total / seconds);
    return 0;
}

void PrintOutCritical(const char* fmt, ...) { PrintOut(fmt); }
