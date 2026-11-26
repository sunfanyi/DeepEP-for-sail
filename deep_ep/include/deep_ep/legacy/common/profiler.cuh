constexpr int kNumMaxGroupsWithProfiler = 13;

#define DISPATCH_ENTER       0
#define DISPATCH_QUANT       1
#define DISPATCH_SEND_DATA   2
#define DISPATCH_SEND_COUNT  3
#define DISPATCH_SYNC        4
#define DISPATCH_WAIT        5
#define DISPATCH_RECV        6
#define DISPATCH_EXIT        7
#define COMBINE_ENTER        8
#define COMBINE_QUANT        9
#define COMBINE_SEND_DATA    10
#define COMBINE_SEND_NOTIFY  11
#define COMBINE_WAIT         12
#define COMBINE_SYNC         13
#define COMBINE_RECV         14
#define COMBINE_EXIT         15
#define TOTAL_NUMS           20

#define DISPATCH_DIRECT_ENTER       0
#define DISPATCH_DIRECT_COUNT_TOKEN 1
#define DISPATCH_DIRECT_RMT_RESERV  2
#define DISPATCH_DIRECT_SEND_DATA   3
#define DISPATCH_DIRECT_SEND_SYNC   4
#define DISPATCH_DIRECT_SEND_NOTICE 5
#define DISPATCH_DIRECT_RECV        6
#define DISPATCH_DIRECT_EXIT        7

#define DISPATCH_SEND_TOKENS       16
#define DISPATCH_RECV_TOKENS       17
#define COMBINE_SEND_TOKENS        18
#define COMBINE_RECV_TOKENS        19

#define WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, slot, value) do { \
    (dump)[(sm_id) * TOTAL_NUMS + (slot)] = static_cast<clock64_t>(value); \
} while(0)

// Profiler gating is driven at compile time by the kernel template parameter
// `kEnableProfiler`. When false, `if constexpr` fully discards the body so the
// generated SASS is identical to having empty macros — no runtime overhead.
// The macros reference kernel-local variables `dump`, `start_time`, `thread_id`,
// `sm_id` (and `work_threads` for INSPECT_PARTIAL); these must be declared at
// function scope so name lookup succeeds even when the branch is discarded.
#define INSPECT_IMPL(PHASE, ACC, ID, THREADS) do { \
    if constexpr (kEnableProfiler) { \
        if (dump) { \
            asm volatile("ppu.bar.sync %0, %1;" :: "r"(ID), "r"(THREADS)); \
            if (thread_id == 0) { \
                auto *base = dump + sm_id * TOTAL_NUMS; \
                auto now = clock64(); \
                if (ACC) { \
                    base[PHASE] += now - start_time; \
                } else { \
                    base[PHASE] = now - start_time; \
                } \
                start_time = now; \
            } \
        } \
    } \
} while(0);
#define INSPECT(PHASE, ACC) INSPECT_IMPL(PHASE, ACC, kNumMaxGroupsWithProfiler + 2, blockDim.x)
#define INSPECT_PARTIAL(PHASE, ACC) INSPECT_IMPL(PHASE, ACC, kNumMaxGroupsWithProfiler + 1, work_threads)
