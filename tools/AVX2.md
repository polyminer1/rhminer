# RandomHash2 on Windows x64 with AVX2

This is an experimental CPU build of [polyminer1/rhminer](https://github.com/polyminer1/rhminer), based on `16c1ee9`. Changes dated 16 December 2026 include the AVX2 kernel, cache validation, a scheduler correction and offline tests. The executable is unsigned. Use only on machines you own or have permission to use.

## Before running

- Use 64-bit Windows with AVX2 available to applications. The supplied build checks Windows CPU feature support at startup. There is no runtime scalar fallback.
- The developer fee uses upstream’s **1% setting**. It switches to `fastpool.xyz:10098` with the original login `1301415-71.0.1`, including during solo mining. Four planned 228-second windows total 15 minutes 12 seconds per 24 hours (about 1.06%). Runtime and connectivity affect actual time. Pool availability and payout credit are unverified.
- Run `.\rhminer-cpu-avx2.exe -help` in a fresh directory to inspect the options. Use `-apiport 0` to disable the legacy API. Check the pool, payout login, any configuration file and the first accepted shares before leaving a miner unattended. For solo mining, verify the reward key in the wallet. Never put a private key in a miner command.
- This build changes neither payout parsing nor network consensus rules. Back up your wallet separately. No warranty is provided.

## Implementation

The four-way SHA preflight exposes independent seeds for up to seven neighbours. The new path batches the MT19937 recurrence across AVX2 lanes and keeps just the words needed for the first two outputs. A second pass computes four transform choices per neighbour and uses the spare lane for the parent expansion. Saving preflight digests before recursion prevents scratch space reuse from overwriting them.

The CPU kernel validates cached counts, addresses and sizes before use. On a failed check it discards partial results, retries the primary nonce once from its header and discards a second failure. Normal project builds without AVX2 keep scalar seed generation.

The upstream scheduler compared existing slots with one another. Once a pair was too close, it could reject every new candidate. The scheduler now compares each proposed time with every accepted slot before inserting it. The fee setting, window duration and destination are unchanged.

## Build and verify

Use PowerShell 7, MSVC 2022 x64, a recent Windows SDK and the [Boost 1.78.0 source archive](https://archives.boost.io/release/1.78.0/source/boost_1_78_0.zip). Extract Boost next to the repository. From the repository root, choose a fresh output directory outside the checkout. The script accepts an optional `-VcVars` path to `vcvars64.bat`.

```powershell
pwsh -NoProfile -File ./tools/Build-AVX2.ps1 -BoostRoot ../boost_1_78_0 -OutputRoot ../out-avx2
```

The script compiles the CPU miner and runs two offline programs. It does not start mining. The kernel test uses synthetic 236-byte headers, changes headers, resumes partial state and serializes counts, nonces and complete 32-byte digests. The baseline trace comes from the original 2.3b Windows CPU kernel. It also checks five damaged-cache cases. The scheduler test links the same Global.obj as the miner and moves in-memory deadlines to check entry, retry and exit without contacting a pool.

For additional checks, run `..\out-avx2\dist\offline.exe 30000 20261214 trace.bin` and `Get-FileHash trace.bin`. Omit the filename for timing. The columns are searches, header loads, partial continuations, hash count, rolling checksum, seconds and hashes per second.

| Seed | Searches | Results | Baseline SHA-256 |
| --- | ---: | ---: | --- |
| 20261214 | 30000 | 165312 | `7cfcc42604093d86a6af35aab3b5d6000bde450fe67a6f5852e93c531b7cde99` |
| 314159265 | 30000 | 165009 | `9e58f72df00e7c9608ef4a43088c6a946226ef39275faffcd02a9dba5b408cea` |
| 4294967295 | 30000 | 165179 | `f0e7ffde0626bd2661fefb6c2cd3aaac23485fe15d1938d425368bb635d0d0ce` |

## Performance and limits

The release kernel on a Ryzen 9 5950X gained a median **48.4%** across eight paired single-thread tests against the original Windows kernel. Median rates were 19.04 and 28.28 kH/s respectively. Each pair used 5,000 searches with the same seed (14971 times the trial number, 1 through 8), alternating which build ran first. Background load was present. Counts and rolling checksums matched in all eight pairs. The separate full traces above matched all 495,500 results.

In an earlier Windows single-thread test on a Ryzen 9 5950X, 12 trials with balanced order gave median rates of 20.00 kH/s for the original kernel, 20.29 kH/s for an AVX2 recompile and 31.06 kH/s for the batch optimization. The median paired gain was 56.1%. These figures predate the added cache guards. They measure synthetic kernel throughput. Live pool performance, power use and gains on other processors may differ.

See the repository [license](../LICENSE), the [JsonCpp license](../jsoncpp-1.8.0/LICENSE), the notices in individual sources and the [Boost license](https://www.boost.org/LICENSE_1_0.txt). Keep those notices with redistributed copies.
