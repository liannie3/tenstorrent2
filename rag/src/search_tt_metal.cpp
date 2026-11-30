#include "rag/bank.h"
#include "rag/search.h"
#include "rag/tt_metal_contract.h"

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tilize_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tt::constants;
using namespace tt::tt_metal;

bool diagnostics_enabled() {
  const char* value = std::getenv("RAG_TT_METAL_SCORE_DIAGNOSTICS");
  return value != nullptr && std::string(value) == "1";
}

bool host_normalization_enabled() {
  const char* value = std::getenv("RAG_TT_METAL_HOST_NORMALIZATION");
  return value != nullptr && std::string(value) == "1";
}

struct ScoreDiagnostics {
  float fp32_score = 0.0F;
  float bf16_inputs_fp32_accumulation_score = 0.0F;
};

ScoreDiagnostics calculate_score_diagnostics(
    const rag::Bank& bank,
    const std::vector<float>& normalized_query,
    const std::uint32_t id) {
  if (id >= bank.size()) {
    throw std::out_of_range("diagnostic result id is outside the bank");
  }

  ScoreDiagnostics result;
  const float* key =
      bank.keys() + static_cast<std::size_t>(id) * rag::kTextDim;
  for (std::size_t dimension = 0; dimension < rag::kTextDim; ++dimension) {
    result.fp32_score += normalized_query[dimension] * key[dimension];
    result.bf16_inputs_fp32_accumulation_score +=
        static_cast<float>(bfloat16(normalized_query[dimension])) *
        static_cast<float>(bfloat16(key[dimension]));
  }
  return result;
}

std::uint32_t round_up(
    const std::uint32_t value, const std::uint32_t alignment) {
  return ((value + alignment - 1U) / alignment) * alignment;
}

std::uint32_t runtime_address(const DeviceAddr address) {
  if (address > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("device address does not fit a kernel runtime argument");
  }
  return static_cast<std::uint32_t>(address);
}

std::uint32_t float_bits(const float value) {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

class PersistentDeviceSearch {
 public:
  PersistentDeviceSearch(
      const rag::Bank& bank,
      const float threshold,
      const std::shared_ptr<distributed::MeshDevice>& mesh_device,
      const bool use_host_normalization)
      : mesh_device_(mesh_device),
        use_host_normalization_(use_host_normalization) {
  constexpr std::uint32_t m = TILE_HEIGHT;
  constexpr std::uint32_t k = rag::kTextDim;
  const std::uint32_t n = round_up(bank.size(), TILE_WIDTH);
  const std::uint32_t mt = m / TILE_HEIGHT;
  const std::uint32_t kt = k / TILE_WIDTH;
  const std::uint32_t global_nt = n / TILE_WIDTH;

  // B is KxN: each column is one normalized bank key. Padding columns are
  // zero but are excluded from host-side selection by bank.size().
  std::vector<bfloat16> bank_matrix(static_cast<std::size_t>(k) * n, 0.0F);
  for (std::uint32_t entry = 0; entry < bank.size(); ++entry) {
    const float* key = bank.keys() + static_cast<std::size_t>(entry) * k;
    for (std::uint32_t dimension = 0; dimension < k; ++dimension) {
      bank_matrix[static_cast<std::size_t>(dimension) * n + entry] =
          bfloat16(key[dimension]);
    }
  }

  bank_matrix = tilize_nfaces(bank_matrix, k, n);
  auto& queue = mesh_device->mesh_command_queue();
  const distributed::MeshCoordinateRange device_range(mesh_device->shape());
  Program scoring_program;
  Program reduction_program;
  const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
  const auto available_workers =
      static_cast<std::uint32_t>(grid.x * grid.y);
  const auto tile_ranges = rag::tt_metal::partition_entries(
      global_nt, available_workers);
  const auto active_cores = static_cast<std::uint32_t>(tile_ranges.size());
  const std::uint32_t tile_bytes =
      sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;
  constexpr std::uint32_t candidate_page_bytes =
      sizeof(rag::tt_metal::DeviceCandidatePage);
  constexpr std::uint32_t result_page_bytes = 32U;
  const distributed::DeviceLocalBufferConfig tile_local_config{
      .page_size = tile_bytes, .buffer_type = BufferType::DRAM};
  const distributed::DeviceLocalBufferConfig candidate_local_config{
      .page_size = candidate_page_bytes, .buffer_type = BufferType::DRAM};
  const distributed::ReplicatedBufferConfig query_config{
      .size = sizeof(bfloat16) * static_cast<std::size_t>(m) * k};
  const distributed::ReplicatedBufferConfig bank_config{
      .size = sizeof(bfloat16) * bank_matrix.size()};
  const distributed::ReplicatedBufferConfig candidate_config{
      .size = candidate_page_bytes * active_cores};
  const distributed::ReplicatedBufferConfig result_config{
      .size = result_page_bytes};
  query_buffer_ = distributed::MeshBuffer::create(
      query_config,
      tile_local_config,
      mesh_device.get());
  if (!use_host_normalization_) {
    raw_query_buffer_ = distributed::MeshBuffer::create(
        query_config,
        tile_local_config,
        mesh_device.get());
  }
  bank_buffer_ = distributed::MeshBuffer::create(
      bank_config,
      tile_local_config,
      mesh_device.get());
  candidate_buffer_ = distributed::MeshBuffer::create(
      candidate_config,
      candidate_local_config,
      mesh_device.get());
  result_buffer_ = distributed::MeshBuffer::create(
      result_config,
      candidate_local_config,
      mesh_device.get());

  constexpr tt::DataFormat format = tt::DataFormat::Float16_b;
  constexpr std::uint32_t query_cb = tt::CBIndex::c_0;
  constexpr std::uint32_t bank_cb = tt::CBIndex::c_1;
  constexpr std::uint32_t candidate_cb = tt::CBIndex::c_2;
  constexpr std::uint32_t scores_cb = tt::CBIndex::c_16;
  const std::string kernel_root = RAG_TT_KERNEL_ROOT;
  if (!use_host_normalization_) {
    Program normalization_program;
    const CoreCoord normalization_core{0, 0};
    CreateCircularBuffer(
        normalization_program,
        normalization_core,
        CircularBufferConfig(kt * tile_bytes, {{query_cb, format}})
            .set_page_size(query_cb, tile_bytes));
    CreateCircularBuffer(
        normalization_program,
        normalization_core,
        CircularBufferConfig(tile_bytes, {{bank_cb, format}})
            .set_page_size(bank_cb, tile_bytes));
    CreateCircularBuffer(
        normalization_program,
        normalization_core,
        CircularBufferConfig(2 * tile_bytes, {{scores_cb, format}})
            .set_page_size(scores_cb, tile_bytes));

    std::vector<std::uint32_t> normalization_reader_args;
    TensorAccessorArgs(*raw_query_buffer_).append_to(normalization_reader_args);
    const auto normalization_reader = CreateKernel(
        normalization_program,
        kernel_root + "/reader_normalize.cpp",
        normalization_core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = normalization_reader_args});

    std::vector<std::uint32_t> normalization_writer_args;
    TensorAccessorArgs(*query_buffer_).append_to(normalization_writer_args);
    const auto normalization_writer = CreateKernel(
        normalization_program,
        kernel_root + "/writer_normalize.cpp",
        normalization_core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = normalization_writer_args});
    CreateKernel(
        normalization_program,
        kernel_root + "/compute_normalize.cpp",
        normalization_core,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = {kt}});
    SetRuntimeArgs(
        normalization_program,
        normalization_reader,
        normalization_core,
        {runtime_address(raw_query_buffer_->address()), kt});
    SetRuntimeArgs(
        normalization_program,
        normalization_writer,
        normalization_core,
        {runtime_address(query_buffer_->address()), kt});
    normalization_workload_.add_program(
        device_range, std::move(normalization_program));
  }
  for (std::uint32_t worker = 0; worker < active_cores; ++worker) {
    const CoreCoord core{worker % grid.x, worker / grid.x};
    const rag::tt_metal::WorkRange tile_range = tile_ranges[worker];
    const std::uint32_t local_nt = tile_range.end - tile_range.begin;
    CreateCircularBuffer(
        scoring_program,
        core,
        CircularBufferConfig(2 * tile_bytes, {{query_cb, format}})
            .set_page_size(query_cb, tile_bytes));
    CreateCircularBuffer(
        scoring_program,
        core,
        CircularBufferConfig(2 * tile_bytes, {{bank_cb, format}})
            .set_page_size(bank_cb, tile_bytes));
    CreateCircularBuffer(
        scoring_program,
        core,
        CircularBufferConfig(2 * tile_bytes, {{scores_cb, format}})
            .set_page_size(scores_cb, tile_bytes));
    CreateCircularBuffer(
        scoring_program,
        core,
        CircularBufferConfig(
            candidate_page_bytes,
            {{candidate_cb, tt::DataFormat::UInt32}})
            .set_page_size(candidate_cb, candidate_page_bytes));

    std::vector<std::uint32_t> reader_compile_args;
    TensorAccessorArgs(*query_buffer_).append_to(reader_compile_args);
    TensorAccessorArgs(*bank_buffer_).append_to(reader_compile_args);
    const auto reader = CreateKernel(
        scoring_program,
        kernel_root + "/reader_scores.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_compile_args});

    std::vector<std::uint32_t> writer_compile_args;
    TensorAccessorArgs(*candidate_buffer_).append_to(writer_compile_args);
    const auto writer = CreateKernel(
        scoring_program,
        kernel_root + "/writer_scores.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_compile_args});
    CreateKernel(
        scoring_program,
        kernel_root + "/compute_scores.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            // A 2048-element dot product spans 64 K tiles. Keeping Dst in
            // BF16 rounds every partial accumulation and produced up to
            // 0.0267 absolute score error on the p150a. Accumulate the
            // partial products in FP32 and convert only once when packing
            // the final BF16 score tile.
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = {mt, kt, local_nt}});

    SetRuntimeArgs(
        scoring_program,
        reader,
        core,
        {runtime_address(query_buffer_->address()),
         runtime_address(bank_buffer_->address()), mt, kt, global_nt,
         tile_range.begin, local_nt});
    SetRuntimeArgs(
        scoring_program,
        writer,
        core,
        {runtime_address(candidate_buffer_->address()), worker,
         tile_range.begin, local_nt, bank.size()});
  }

  std::cout << "TT-Metal score grid: " << grid.x << 'x' << grid.y
            << ", active cores=" << active_cores
            << ", score tiles=" << global_nt
            << ", result D2H bytes="
            << result_page_bytes << " (12-byte logical result)\n";

  const CoreCoord reduction_core{0, 0};
  CreateCircularBuffer(
      reduction_program,
      reduction_core,
      CircularBufferConfig(
          candidate_page_bytes,
          {{query_cb, tt::DataFormat::UInt32}})
          .set_page_size(query_cb, candidate_page_bytes));
  CreateCircularBuffer(
      reduction_program,
      reduction_core,
      CircularBufferConfig(
          result_page_bytes,
          {{bank_cb, tt::DataFormat::UInt32}})
          .set_page_size(bank_cb, result_page_bytes));
  std::vector<std::uint32_t> reduction_compile_args;
  TensorAccessorArgs(*candidate_buffer_).append_to(reduction_compile_args);
  TensorAccessorArgs(*result_buffer_).append_to(reduction_compile_args);
  const auto reducer = CreateKernel(
      reduction_program,
      kernel_root + "/reduce_candidates.cpp",
      reduction_core,
      DataMovementConfig{
          .processor = DataMovementProcessor::RISCV_0,
          .noc = NOC::RISCV_0_default,
          .compile_args = reduction_compile_args});
  SetRuntimeArgs(
      reduction_program,
      reducer,
      reduction_core,
      {runtime_address(candidate_buffer_->address()),
       runtime_address(result_buffer_->address()), active_cores,
       float_bits(threshold), bank.size()});

  // The bank and programs belong to the backend lifecycle, not a request.
  // Complete the one-time bank upload before releasing the host packing buffer.
  distributed::EnqueueWriteMeshBuffer(
      queue, bank_buffer_, bank_matrix, true);
  scoring_workload_.add_program(device_range, std::move(scoring_program));
  reduction_workload_.add_program(device_range, std::move(reduction_program));
  persistent_device_bytes_ = bank_config.size;
  workspace_bytes_ = query_config.size + candidate_config.size + result_config.size;
  if (!use_host_normalization_) {
    workspace_bytes_ += query_config.size;
  }
  }

  rag::tt_metal::CompactResult execute(
      const std::vector<float>& query) {
    constexpr std::uint32_t m = TILE_HEIGHT;
    constexpr std::uint32_t k = rag::kTextDim;
    constexpr std::uint32_t result_page_words = 8U;
    std::vector<bfloat16> query_matrix(
        static_cast<std::size_t>(m) * k, 0.0F);
    for (std::uint32_t column = 0; column < k; ++column) {
      query_matrix[column] = bfloat16(query[column]);
    }
    query_matrix = tilize_nfaces(query_matrix, m, k);

    auto& queue = mesh_device_->mesh_command_queue();
    const auto upload_buffer = use_host_normalization_
        ? query_buffer_
        : raw_query_buffer_;
    distributed::EnqueueWriteMeshBuffer(
        queue, upload_buffer, query_matrix, false);
    if (!use_host_normalization_) {
      distributed::EnqueueMeshWorkload(
          queue, normalization_workload_, false);
    }
    distributed::EnqueueMeshWorkload(queue, scoring_workload_, false);
    distributed::EnqueueMeshWorkload(queue, reduction_workload_, false);
  std::vector<std::uint32_t> result_words(result_page_words, 0U);
  distributed::EnqueueReadMeshBuffer(
      queue, result_words, result_buffer_, true);
  if (result_words[3] != 0U) {
    throw std::runtime_error(
        "device global reduction reported error " +
        std::to_string(result_words[3]));
  }
  for (std::size_t index = 4; index < result_words.size(); ++index) {
    if (result_words[index] != 0U) {
      throw std::runtime_error(
          "device global reduction returned nonzero reserved data");
    }
  }
  rag::tt_metal::CompactResult result{
      result_words[0], result_words[1], 0.0F};
  std::memcpy(&result.score, &result_words[2], sizeof(result.score));
  return result;
  }

  std::size_t persistent_device_bytes() const noexcept {
    return persistent_device_bytes_;
  }

  std::size_t workspace_bytes() const noexcept {
    return workspace_bytes_;
  }

 private:
  std::shared_ptr<distributed::MeshDevice> mesh_device_;
  bool use_host_normalization_ = false;
  std::shared_ptr<distributed::MeshBuffer> raw_query_buffer_;
  std::shared_ptr<distributed::MeshBuffer> query_buffer_;
  std::shared_ptr<distributed::MeshBuffer> bank_buffer_;
  std::shared_ptr<distributed::MeshBuffer> candidate_buffer_;
  std::shared_ptr<distributed::MeshBuffer> result_buffer_;
  distributed::MeshWorkload normalization_workload_;
  distributed::MeshWorkload scoring_workload_;
  distributed::MeshWorkload reduction_workload_;
  std::size_t persistent_device_bytes_ = 0;
  std::size_t workspace_bytes_ = 0;
};

}  // namespace

namespace rag {

struct TtMetalSearcher::Impl {
  const Bank& bank;
  float threshold;
  std::shared_ptr<distributed::MeshDevice> device;
  std::unique_ptr<PersistentDeviceSearch> persistent_search;
  bool use_host_normalization = false;
  bool score_diagnostics = false;
  std::size_t diagnostic_query_index = 0;

  Impl(const Bank& source_bank, const float configured_threshold)
      : bank(source_bank),
        threshold(configured_threshold),
        device(distributed::MeshDevice::create_unit_mesh(0)),
        use_host_normalization(host_normalization_enabled()),
        score_diagnostics(diagnostics_enabled()) {
    if (!std::isfinite(threshold) || threshold < -1.0F || threshold > 1.0F) {
      throw std::invalid_argument("threshold must be finite and in [-1, 1]");
    }
    persistent_search = std::make_unique<PersistentDeviceSearch>(
        bank, threshold, device, use_host_normalization);
    if (score_diagnostics) {
      std::cerr
          << "tt_metal_score_diagnostic,query_index,id,fp32_score,"
             "bf16_inputs_fp32_accumulation_score,device_score,"
             "bf16_input_error,device_pipeline_error\n";
    }
  }

  ~Impl() {
    persistent_search.reset();
    if (device) {
      device->close();
    }
  }

  Match execute(const std::vector<float>& query) {
    std::vector<float> normalized;
    const std::vector<float>* device_input = &query;
    if (use_host_normalization || score_diagnostics) {
      normalized = normalize_query(query);
      if (use_host_normalization) {
        device_input = &normalized;
      }
    }
    const auto compact = persistent_search->execute(*device_input);
    if (score_diagnostics) {
      const auto diagnostic =
          calculate_score_diagnostics(bank, normalized, compact.id);
      std::cerr << std::setprecision(9)
                << "tt_metal_score_diagnostic," << diagnostic_query_index++
                << ',' << compact.id << ',' << diagnostic.fp32_score << ','
                << diagnostic.bf16_inputs_fp32_accumulation_score << ','
                << compact.score << ','
                << std::abs(
                       diagnostic.bf16_inputs_fp32_accumulation_score -
                       diagnostic.fp32_score)
                << ','
                << std::abs(
                       compact.score -
                       diagnostic.bf16_inputs_fp32_accumulation_score)
                << '\n';
    }
    return tt_metal::decode_result(compact, bank.size());
  }
};

TtMetalSearcher::TtMetalSearcher(const Bank& bank, const float threshold)
    : impl_(std::make_unique<Impl>(bank, threshold)) {}

TtMetalSearcher::~TtMetalSearcher() = default;

Match TtMetalSearcher::search(const std::vector<float>& query) {
  return impl_->execute(query);
}

TimedSearchResult TtMetalSearcher::search_batch_timed(
    const std::vector<float>& queries,
    const std::size_t query_count,
    const float threshold) {
  if (query_count == 0 || queries.size() != query_count * kTextDim) {
    throw std::invalid_argument("TT-Metal query batch has an invalid shape");
  }
  if (threshold != impl_->threshold) {
    throw std::invalid_argument(
        "TT-Metal threshold must match the value configured at initialization");
  }

  TimedSearchResult result;
  result.matches.reserve(query_count);
  for (std::size_t query = 0; query < query_count; ++query) {
    const auto begin = queries.begin() + query * kTextDim;
    result.matches.push_back(impl_->execute(
        std::vector<float>(begin, begin + kTextDim)));
  }
  result.timing.h2d_bytes =
      query_count * tt::constants::TILE_HEIGHT * kTextDim *
      sizeof(::bfloat16);
  result.timing.d2h_bytes = query_count * 32U;
  result.timing.persistent_device_bytes =
      impl_->persistent_search->persistent_device_bytes();
  result.timing.workspace_bytes =
      impl_->persistent_search->workspace_bytes();
  result.timing.peak_device_bytes =
      result.timing.persistent_device_bytes + result.timing.workspace_bytes;
  result.timing.device_memory_available = true;
  return result;
}

}  // namespace rag
