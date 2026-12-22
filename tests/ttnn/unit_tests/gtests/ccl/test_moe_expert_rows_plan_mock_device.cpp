// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How moe_compute's expert rows plan splits one expert over the cores of a DRAM bank, on a mock Blackhole P150 (no
// hardware). A bank's W2 output tiles are dealt in groups of four; when their count is not a multiple of four, the last
// group is padded. BFLOAT4_B weights run the padding, GGUF records do not (rows_reader.cpp, rows_compute.cpp), so the
// split has to weigh that group by what the kernels run.

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include <tt-umd/types/arch.hpp>

#include "ttnn/operations/experimental/ccl/moe_compute/device/moe_expert_rows_plan.hpp"

namespace ttnn::experimental::prim::expert_rows_host {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using TtDataType = tt::tt_metal::DataType;
using Weights = std::optional<TtDataType>;
// (gate/up tile columns, W2 output tiles) of a bank's cores, in order
using BankSplit = std::vector<std::pair<uint32_t, uint32_t>>;

class MoEExpertRowsPlanMockDevice : public ::testing::Test {
protected:
    std::unique_ptr<tt::tt_metal::MetalEnv> env_;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device_;

    void SetUp() override {
        env_ = std::make_unique<tt::tt_metal::MetalEnv>(tt::tt_metal::MetalEnvDescriptor{
            .mock_cluster_desc_path = tt::tt_metal::experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
        device_ = tt::tt_metal::distributed::MeshDevice::open_mesh_device(
            *env_, tt::tt_metal::distributed::MeshDeviceConfig(env_->get_system_mesh().shape()));
        ASSERT_GT(device_->num_devices(), 0u);
    }

    void TearDown() override {
        device_.reset();
        env_.reset();
    }

    // The split of one token's experts (hidden 2304, intermediate 1152, top_k of 128 experts), per DRAM bank.
    std::vector<BankSplit> split(const Weights& w0_w1, const Weights& w2, uint32_t top_k) {
        MoEExpertRowsShape shape;
        shape.hidden_size = 2304;
        shape.intermediate_size = 1152;
        shape.local_experts = shape.global_experts = 128;
        shape.top_k = top_k;
        shape.tokens = shape.num_sources = 1;
        shape.index_page_bytes = 64;
        shape.mapping_page_bytes = 256;
        const uint32_t banks =
            device_->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::NOC_0).size();
        std::vector<uint32_t> shard_banks(banks);
        std::iota(shard_banks.begin(), shard_banks.end(), 0u);
        const auto result = plan_expert_rows(
            device_.get(),
            shape,
            shard_banks,
            /*cb_budget=*/1200 * 1024,
            /*row_tiles=*/1,
            tt::DataFormat::Float32,
            step_costs(w0_w1, w2));
        const auto* plan = std::get_if<ExpertRowsPlan>(&result);
        if (plan == nullptr) {
            ADD_FAILURE() << std::get<std::string>(result);
            return {};
        }
        std::vector<BankSplit> split(banks);
        for (const auto& member : plan->cores) {
            if (member.expert_group == 0) {
                split[member.ring_position].emplace_back(member.column_run().tiles(), member.output_tiles);
            }
        }
        return split;
    }
};

// 72 output tiles over 8 banks are 9 a bank: groups of 4, 4 and 1 tiles. 36 intermediate columns are 5 or 4 a bank. Six
// experts at once: three groups of 32 cores on the mock's 11x10 grid, four cores a bank, some for W2 alone.
TEST_F(MoEExpertRowsPlanMockDevice, GgufRecordsSplitTheRealOutputTiles) {
    const BankSplit five_columns = {{4, 0}, {4, 0}, {2, 4}, {0, 5}}, four_columns = {{4, 0}, {4, 0}, {0, 4}, {0, 5}};
    const auto banks = split(TtDataType::GGUF_Q4_K, TtDataType::GGUF_Q5_0, /*top_k=*/6);
    ASSERT_EQ(banks.size(), 8u);
    for (uint32_t bank = 0; bank < banks.size(); ++bank) {
        EXPECT_EQ(banks[bank], bank % 2 == 0 ? five_columns : four_columns) << "bank " << bank;
    }
}

TEST_F(MoEExpertRowsPlanMockDevice, Bfloat4SplitsThePaddedOutputGroups) {
    // the padded group is as long as the others: 8 + 1 real tiles are 8 + 4 run, no longer than 4 + 8
    const BankSplit five_columns = {{8, 0}, {2, 9}}, four_columns = {{4, 8}, {4, 1}};
    const auto banks = split(std::nullopt, std::nullopt, /*top_k=*/8);
    ASSERT_EQ(banks.size(), 8u);
    for (uint32_t bank = 0; bank < banks.size(); ++bank) {
        EXPECT_EQ(banks[bank], bank % 2 == 0 ? five_columns : four_columns) << "bank " << bank;
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace ttnn::experimental::prim::expert_rows_host
