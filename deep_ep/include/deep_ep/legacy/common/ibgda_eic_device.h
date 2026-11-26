#pragma once

#include <cstddef>
#include <cstdint>

namespace deep_ep::legacy::eic {

constexpr uint32_t kIbgdaEicSendWqeShift = 7;
constexpr uint32_t kIbgdaEicRecvWqeShift = 5;
constexpr uint32_t kIbgdaEicEndpoints = 2;
constexpr uint32_t kIbgdaEicInlineBytes = 96;
constexpr uint32_t kIbgdaEicCidOffset = 65536;
constexpr uint8_t kIbgdaEicEnableSe = 0x01;
constexpr uint8_t kIbgdaEicInlineFlag = 1;
constexpr uint8_t kIbgdaEicSgeFlag = 0;

enum : uint8_t {
    IBGDA_EIC_WR_WRITE = 1,
    IBGDA_EIC_WR_WRITE_IMM = 3,
    IBGDA_EIC_WR_NOFETCH_ADD = 0xc,
};

enum : uint8_t {
    IBGDA_EIC_WC_SEND = 0,
    IBGDA_EIC_WC_WRITE = 1,
    IBGDA_EIC_WC_SEND_IMM = 2,
    IBGDA_EIC_WC_WRITE_IMM = 3,
    IBGDA_EIC_WC_RECV_WRITE_IMM = 7,
    IBGDA_EIC_CQE_SUCCESS = 0,
};

struct __attribute__((packed)) ibgda_eic_cqe {
    union {
        struct {
            uint32_t status : 8;
            uint32_t qpid : 24;
        } bits;
        uint32_t raw;
    } status;
    uint16_t req_id;
    uint8_t opcode;
    uint8_t flags;
    uint32_t packet_length;
    uint32_t immediate;
    uint32_t timestamp0;
    uint32_t timestamp1;
    uint32_t timestamp2;
    uint32_t local_cid;
    uint32_t packet_psn;
    uint32_t window_psn;
    uint32_t msn;
    uint32_t osn;
    uint8_t padding[15];
    uint8_t owner;
};

struct __attribute__((packed)) ibgda_eic_sq_sge {
    uint64_t addr : 48;
    uint64_t key_lo : 16;
    uint32_t key_hi : 1;
    uint32_t length : 31;
};

struct __attribute__((packed)) ibgda_eic_rq_sge {
    uint64_t addr : 48;
    uint64_t key_lo : 16;
    uint32_t key_hi : 8;
    uint32_t length : 24;
};

struct __attribute__((packed)) ibgda_eic_sqe {
    uint8_t opcode;
    union {
        uint8_t inline_length;
        uint8_t sge_count;
    } length;
    uint16_t req_id;
    uint32_t ctrl : 1;
    uint32_t dscp_select : 1;
    uint32_t round_robin : 1;
    uint32_t reserved : 4;
    uint32_t osn_flag : 1;
    uint32_t local_cid : 24;
    uint64_t remote_addr : 48;
    uint64_t osn : 16;
    uint32_t remote_key : 24;
    uint32_t se : 8;
    uint32_t msn;
    uint16_t command_specific;
    uint32_t immediate;
    uint16_t debug_order_id;
    union {
        uint8_t data[kIbgdaEicInlineBytes];
        ibgda_eic_sq_sge sge[8];
        struct {
            union {
                struct {
                    uint64_t compare;
                    uint64_t swap_add;
                } atomic_8b;
                struct {
                    uint64_t compare[2];
                    uint64_t swap_add[2];
                } atomic_16b;
            } data;
            uint8_t padding[52];
            ibgda_eic_sq_sge response;
        } atomic;
    } payload;
};

struct __attribute__((packed)) ibgda_eic_rqe {
    uint16_t req_id;
    uint8_t qp_crc;
    uint16_t debug_order_id;
    uint8_t reserved[3];
    ibgda_eic_rq_sge sge[2];
};

static_assert(sizeof(ibgda_eic_cqe) == 64, "EIC CQE must be 64 bytes");
static_assert(offsetof(ibgda_eic_cqe, owner) == 63, "Invalid EIC CQE owner offset");
static_assert(offsetof(ibgda_eic_cqe, req_id) == 4, "Invalid EIC CQE req_id offset");
static_assert(offsetof(ibgda_eic_cqe, opcode) == 6, "Invalid EIC CQE opcode offset");
static_assert(sizeof(ibgda_eic_sq_sge) == 12, "EIC SQ SGE must be 12 bytes");
static_assert(sizeof(ibgda_eic_sqe) == 128, "EIC SQE must be 128 bytes");
static_assert(offsetof(ibgda_eic_sqe, payload) == 32, "Invalid EIC payload offset");
static_assert(offsetof(ibgda_eic_sqe, payload.atomic.response) == 116,
              "Invalid EIC atomic response offset");
static_assert(sizeof(ibgda_eic_rqe) == 32, "EIC RQE must be 32 bytes");

}  // namespace deep_ep::legacy::eic
