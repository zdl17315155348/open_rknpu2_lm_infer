#ifndef RK_NPU_RECLAIM_POLICY_H
#define RK_NPU_RECLAIM_POLICY_H

/* System memory watermarks based on MemAvailable. */
#define RK_NPU_RECLAIM_LOW_MIB              3072U
#define RK_NPU_RECLAIM_HIGH_MIB             3328U

/* Sampling and consecutive low-watermark detection. */
#define RK_NPU_RECLAIM_SAMPLE_MS             100U
#define RK_NPU_RECLAIM_LOW_SAMPLES             3U

/* Allowed watermark configuration range. */
#define RK_NPU_RECLAIM_MIN_LOW_MIB          1664U
#define RK_NPU_RECLAIM_MAX_HIGH_MIB         4096U

/* Memory headroom for initialization and restoration. */
#define RK_NPU_RECLAIM_START_MARGIN_MIB     1024U
#define RK_NPU_RECLAIM_RESTORE_RESERVE_MIB  1536U

/* External pressure test timeout. */
#define RK_NPU_RECLAIM_TIMEOUT_S             600U

/* Linux memory PSI notification thresholds. */
#define RK_NPU_RECLAIM_PSI_STALL_US       150000U
#define RK_NPU_RECLAIM_PSI_WINDOW_US     1000000U

#if RK_NPU_RECLAIM_LOW_MIB >= RK_NPU_RECLAIM_HIGH_MIB
#error "Invalid memory reclaim watermarks"
#endif

#if RK_NPU_RECLAIM_PSI_STALL_US > RK_NPU_RECLAIM_PSI_WINDOW_US
#error "Invalid PSI threshold"
#endif

#if RK_NPU_RECLAIM_LOW_SAMPLES == 0 || RK_NPU_RECLAIM_SAMPLE_MS == 0
#error "Invalid memory sampling configuration"
#endif

#endif
