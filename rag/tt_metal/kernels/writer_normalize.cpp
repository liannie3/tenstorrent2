#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t normalized_query_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_normalized_query = 16;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto normalized_query = TensorAccessor(args, normalized_query_addr);
    const uint32_t tile_bytes = get_tile_size(cb_normalized_query);

    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        cb_wait_front(cb_normalized_query, 1);
        noc_async_write_page(tile, normalized_query, get_read_ptr(cb_normalized_query));
        noc_async_write_barrier();
        cb_pop_front(cb_normalized_query, 1);
    }
}
