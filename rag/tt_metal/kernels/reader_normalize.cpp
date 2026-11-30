#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t raw_query_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_raw_query = 0;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto raw_query = TensorAccessor(args, raw_query_addr);

    cb_reserve_back(cb_raw_query, tile_count);
    uint32_t write_ptr = get_write_ptr(cb_raw_query);
    const uint32_t tile_bytes = get_tile_size(cb_raw_query);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        noc_async_read_page(tile, raw_query, write_ptr + tile * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_raw_query, tile_count);
}
