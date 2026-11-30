#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    const uint32_t tile_count = get_compile_time_arg_val(0);
    constexpr uint32_t cb_raw_query = 0;
    constexpr uint32_t cb_inverse_norm = 1;
    constexpr uint32_t cb_normalized_query = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(
        cb_raw_query, cb_raw_query, cb_normalized_query);
    cb_wait_front(cb_raw_query, tile_count);

    // q @ q^T places the squared L2 norm in element [0,0]. The remaining
    // rows are padding and are ignored by scalar broadcast below.
    tile_regs_acquire();
    matmul_init(cb_raw_query, cb_raw_query, 1);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        matmul_tiles(cb_raw_query, cb_raw_query, tile, tile, 0);
    }
    rsqrt_tile_init();
    rsqrt_tile(0);
    cb_reserve_back(cb_inverse_norm, 1);
    pack_reconfig_data_format(cb_inverse_norm);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inverse_norm);
    tile_regs_release();
    cb_push_back(cb_inverse_norm, 1);

    reconfig_data_format(cb_raw_query, cb_inverse_norm);
    pack_reconfig_data_format(cb_normalized_query);
    cb_wait_front(cb_inverse_norm, 1);
    mul_bcast_scalar_init(cb_raw_query, cb_inverse_norm);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        cb_reserve_back(cb_normalized_query, 1);
        tile_regs_acquire();
        mul_tiles_bcast_scalar(
            cb_raw_query, cb_inverse_norm, tile, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_normalized_query);
        tile_regs_release();
        cb_push_back(cb_normalized_query, 1);
    }
    cb_pop_front(cb_inverse_norm, 1);
    cb_pop_front(cb_raw_query, tile_count);
}
