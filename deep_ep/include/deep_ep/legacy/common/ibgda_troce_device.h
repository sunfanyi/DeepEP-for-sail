#pragma once

#include <cstddef>
#include <cstdint>

namespace deep_ep::legacy::troce {

struct troce_sqe_ctrl_seg {
    union {
        struct {
            uint32_t q_type:                       6;
            uint32_t se:                           1;
            uint32_t join_hmq_en:                  1;
            uint32_t qpn:                          16;
            uint32_t tc:                           3;
            uint32_t wqe_size:                     4;
            uint32_t rsvd:                         1;
        } bs;
        uint32_t value;
    } dw0;

    union {
        struct {
            uint32_t wqe_idx:                      16;
            uint32_t inline_offset:                2;
            uint32_t opc:                          8;
            uint32_t fm:                           3;
            uint32_t in_dat:                       1;
            uint32_t ce:                           2;
        } bs;
        uint32_t value;
    } dw1;

    union {
        struct {
            uint32_t req_id:                       16;
            uint32_t start_handle_wqe_flag:        2;
            uint32_t local_sge_num:                6;
            uint32_t wqe_sig:                      8;
        } bs;
        uint32_t value;
    } dw2;

    uint32_t imm_dat_or_invld_key;
    uint32_t pld_len;
};

struct troce_sq_db {
    union {
        struct {
            uint32_t rsv1:                         8;
            uint32_t qid:                          16;
            uint32_t rsv0:                         2;
            uint32_t q_type:                       6;
        } bs;
        uint32_t value;
    } dw0;

    union {
        struct {
            uint32_t rsv3:                         5;
            uint32_t tc:                           3;
            uint32_t rsv2:                         8;
            uint32_t pi:                           16;
        } bs;
        uint32_t value;
    } dw1;
};

typedef union {
    struct troce_sq_db db;
    uint64_t value;
} troce_sq_db_u;

struct troce_sqe_data_seg {
    uint64_t addr;
    uint32_t len;
    union {
        struct {
            uint32_t lkey:                         28;
            uint32_t signature:                    4;
        } bs;
        uint32_t value;
    } dw3;
};

struct troce_raddr_seg {
    uint64_t raddr;
    uint32_t rkey;
    uint32_t len;
};

struct troce_atomic_seg {
    uint64_t swap_or_add_dat;
    uint64_t comp_dat;
};

typedef struct troce_sqe_ctrl_seg ibgda_troce_ctrl_seg_t;
typedef struct troce_raddr_seg    ibgda_troce_wqe_raddr_seg_t;
typedef struct troce_sqe_data_seg ibgda_troce_wqe_data_seg_t;
typedef struct troce_atomic_seg   ibgda_troce_wqe_atomic_seg_t;
typedef troce_sq_db_u             ibgda_troce_sq_db_t;

#define CALC_16B_PADDING_LEN(_len) (((0x10 - ((_len) & 0xf))) & 0xf)
#define TROCE_ATOMIC_SIZE 8

enum PAU_QTYPE {
    PAU_QTYPE_ROCE_SQ = 0,
    PAU_QTYPE_ROCE_RQ = 1,
    PAU_QTYPE_ROCE_SRQ = 2,
    PAU_QTYPE_ROCE_CQ = 3,

    PAU_QTYPE_RDMA_RAW_SQ = 10,
    PAU_QTYPE_RDMA_RAW_RQ = 11,
    PAU_QTYPE_RDMA_RAW_CQ = 12,
};

enum {
    TROCE_OPCODE_RDMA_READ = 0x00,
    TROCE_OPCODE_SEND = 0x01,
    TROCE_OPCODE_SEND_INVAL = 0x02,
    TROCE_OPCODE_SEND_IMM = 0x03,
    TROCE_OPCODE_RDMA_WRITE = 0x04,
    TROCE_OPCODE_RDMA_WRITE_IMM = 0x05,
    TROCE_OPCODE_ATOMIC_CS = 0x06,
    TROCE_OPCODE_ATOMIC_FA = 0x07,
    TROCE_OPCODE_ATOMIC_MASKED_CS = 0x08,
    TROCE_OPCODE_ATOMIC_MASKED_FA = 0x09,
    TROCE_OPCODE_LOCAL_INVAL = 0x0a,
    TROCE_OPCODE_BIND_MW = 0x0b,
    TROCE_OPCODE_REG_MR = 0x0c,
    TROCE_OPCODE_DIF_REG = 0x0d,
    TROCE_OPCODE_GET = 0x0e,
    TROCE_OPCODE_PUT = 0x0f,
    TROCE_OPCODE_FLUSH = 0x10,
    TROCE_OPCODE_SET_SOV = 0x11,
    TROCE_OPCODE_GET_SOV = 0x12,
    TROCE_OPCODE_DUMP = 0x13,
    TROCE_OPCODE_NOP = 0x14,
    TROCE_OPCODE_ATOMIC_WRITE = 0x15,
    TROCE_OPCODE_VERIFY_COMPUTE = 0x16,
};

#define TROCE_SEND_WQE_BB 64

#if defined(__HGGCCC__)
__host__ __device__
#endif
constexpr std::size_t troce_div_round_up(std::size_t size, std::size_t alignment) {
    return size / alignment + static_cast<std::size_t>(size % alignment != 0);
}

struct troce_be_cqe {
    uint32_t rsv_0_0;
    uint32_t rsv_0_1;
    uint32_t rsv_0_2;
    uint32_t rsv_0_3;
    uint32_t start_handle_time_hi;
    uint32_t start_handle_time_lo;
    uint32_t timestamp_hi;
    uint32_t timestamp_lo;
    uint32_t rsv_ud_0;
    uint32_t imme_invld_key;
    uint32_t rsv_ud_1;
    uint32_t smac_l;
    union {
        struct {
            uint32_t srqn : 16;
            uint32_t rsv2 : 2;
            uint32_t sig_err_info : 4;
            uint32_t ip_version : 1;
            uint32_t ud_vld : 1;
            uint32_t req_opcode : 8;
        } bs;
        uint32_t value;
    } dw12;

    uint32_t byte_cnt_mini_cqe_num;
    union {
        struct {
            uint32_t status : 8;
            uint32_t rsv3 : 5;
            uint32_t cqe_act_size : 2;
            uint32_t solicited : 1;
            uint32_t wqe_idx : 16;
        } bs;
        uint32_t value;
    } dw14;

    union {
        struct {
            uint32_t qpn : 16;
            uint32_t signature : 8;
            uint32_t owner : 1;
            uint32_t cqe_format : 2;
            uint32_t rsv4 : 1;
            uint32_t cqe_opcode : 4;
        } bs;
        uint32_t value;
    } dw15;
};

#define TROCE_CQE_QPN_MASK         0x0000FFFFu
#define TROCE_CQE_QPN_SHIFT        0

#define TROCE_CQE_SIGNATURE_MASK   0x00FF0000u
#define TROCE_CQE_SIGNATURE_SHIFT  16

#define TROCE_CQE_OWNER_MASK       0x01000000u
#define TROCE_CQE_OWNER_SHIFT      24

#define TROCE_CQE_FORMAT_MASK      0x06000000u
#define TROCE_CQE_FORMAT_SHIFT     25

#define TROCE_CQE_OPCODE_MASK      0xF0000000u
#define TROCE_CQE_OPCODE_SHIFT     28

#define TROCE_CQE_WQE_IDX_MASK     0xFFFF0000u
#define TROCE_CQE_WQE_IDX_SHIFT    16

#define TROCE_CQE_GET_FIELD(v, name) \
    (((v) & TROCE_CQE_##name##_MASK) >> TROCE_CQE_##name##_SHIFT)

enum {
    TROCE_CQE_REQ = 0x0,
    TROCE_CQE_RESP_WR_IMM = 0x1,
    TROCE_CQE_RESP_SEND = 0x2,
    TROCE_CQE_RESP_SEND_IMM = 0x3,
    TROCE_CQE_RESP_SEND_INV = 0x4,
    TROCE_CQE_REQ_ERR = 0x5,
    TROCE_CQE_RESP_ERR = 0x6,
    TROCE_CQE_RESIZE_CQ = 0x7,
    TROCE_CQE_DIF_OK = 0x8,
    TROCE_CQE_DIF_ERR = 0x9,
    TROCE_CQE_INVALID = 0xf,
};

}  // namespace deep_ep::legacy::troce
