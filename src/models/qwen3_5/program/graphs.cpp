#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "models/qwen3_5/execution/numeric_tripwire.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

namespace {

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            topology.executable.update(profile.definition);
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

} // namespace

DecodeGraphProfile& DecodeGraphFamily::select(std::uint32_t batch_size, std::uint32_t frontier) {
    const auto it =
        std::find_if(profiles.begin(), profiles.end(), [&](const DecodeGraphProfile& p) {
            return p.batch_size == batch_size && p.min_execution_frontier <= frontier &&
                   frontier <= p.max_execution_frontier;
        });
    if (it == profiles.end()) {
        throw std::logic_error("CUDA Graph profile coverage is incomplete");
    }
    return *it;
}

DecodeGraphExecutable& DecodeGraphFamily::install(DecodeGraphProfile& profile) {
    const auto it =
        std::find_if(topologies.begin(), topologies.end(), [&](const DecodeGraphTopology& t) {
            return t.topology_class == profile.topology_class;
        });
    if (it == topologies.end()) { throw std::logic_error("CUDA Graph topology is unavailable"); }
    const auto index = static_cast<std::size_t>(&profile - profiles.data());
    if (it->installed_profile != index) {
        it->executable.update(profile.definition);
        it->installed_profile = index;
    }
    return it->executable;
}

void ProgramImpl::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    nvtx::ScopedRange prepare_range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);

    std::array<StateImageHandle, kMaximumConcurrency> capture_states{};
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        std::optional<StateImageHandle> state = state_store->reserve_reset(compute_streams);
        if (!state) { throw std::bad_alloc(); }
        capture_states[row] = *state;
    }
    const auto capture_state_slot = [&](std::uint32_t row) {
        return state_store->physical_slot(capture_states.at(row));
    };

    std::vector<KVAddressSpaceHandle> text_capture_allocations;
    std::vector<KVAddressSpaceHandle> mtp_capture_allocations;
    std::vector<KVAddressSpaceHandle> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](qwen3_5::PagedKVCache& cache,
                                          KVAddressSpaceStore& addresses,
                                          std::vector<KVAddressSpaceHandle>& allocations,
                                          const char* label) {
        DeviceKVPagePool& pool       = cache.page_pool();
        KVExecutionTablePool& tables = cache.execution_tables();
        if (pool.capacity_pages() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        allocations.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            std::optional<KVAddressSpaceHandle> allocation =
                addresses.create_active(1, static_cast<std::int32_t>(row), compute_streams);
            if (!allocation) { throw std::bad_alloc(); }
            allocations.push_back(*allocation);
            addresses.ensure_mapped_to_tokens(*allocation, 1, compute_streams);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            tables.publish_repeated(addresses.execution_row(*allocation).handle(),
                                    addresses.physical_page(*allocation, 0),
                                    tables.logical_page_capacity(), compute_streams);
        }
    };
    reserve_capture_rows(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                         "target KV cache");
    if (speculative_backend == SpeculativeBackend::Mtp) {
        reserve_capture_rows(*decoder->mtp_cache(), *backend_kv_addresses, mtp_capture_allocations,
                             "MTP KV cache");
    } else if (dflash && dflash->full) {
        reserve_capture_rows(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                             "DFlash Full KV cache");
    }
    device.synchronize();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->local_append_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages =
        [&](qwen3_5::PagedKVCache& cache, const KVAddressSpaceStore& addresses,
            const std::vector<KVAddressSpaceHandle>& allocations, std::uint32_t batch_size) {
            std::vector<DeviceKVPageHandle> pages;
            pages.reserve(batch_size);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                pages.push_back(addresses.physical_page(allocations[row], 0));
            }
            cache.page_pool().zero_pages(pages, compute_streams);
        };
    // `verify_drafts` and `copy_round` describe the captured DFlash round family; ordinary and MTP
    // rounds ignore them. An `adapted` representative selects LoRA slot 0 in every row, so the
    // warm-up launches of the adapted graphs run the adapter kernels; any other selects none.
    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size,
                                            std::uint32_t verify_drafts, bool copy_round,
                                            bool adapted) {
        const std::int32_t lora_slot = adapted ? 0 : -1;
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                           batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), *backend_kv_addresses,
                               mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) {
            zero_capture_pages(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                               batch_size);
        }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            state_images->zero_slot(capture_state_slot(row), compute_streams);
            if (dflash) {
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            const std::uint32_t width  = verify_drafts + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                // A batched copy family's representative mixes one copying row with neural rows,
                // which verify the draft model's own window.
                const bool copies          = copy_round && row == 0;
                const std::uint32_t extent = std::min(
                    copy_round && !copies ? draft_window : verify_drafts, capacity - frontier - 1U);
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_valid_columns[row] =
                    static_cast<std::int32_t>(std::min(draft_window, verify_drafts) + 1U);
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t column = 0; column < width; ++column) {
                    dflash_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative DFlash target RoPE position");
                }
                dflash_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row]    = static_cast<std::int32_t>(row);
                dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(row);
                dflash_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                dflash_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                dflash_host_ingress->sampling[row]                = {};
                dflash_host_ingress->copy_rows[row]               = copies ? 1 : 0;
                dflash_host_ingress->lora[row]                    = lora_slot;
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            // A narrower MTP family's representative is staged at its own window.
            const std::uint32_t window = verify_drafts;
            const std::uint32_t extent = std::min(window, capacity - frontier - 1U);
            const std::uint32_t width  = window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < window; ++step) {
                    mtp_host_ingress->current_drafts[row * window + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]       = static_cast<std::int32_t>(row);
                mtp_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                mtp_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                mtp_host_ingress->rope_deltas[row]             = 0;
                mtp_host_ingress->lora[row]                    = lora_slot;
                mtp_host_ingress->sampling[row]                = {};
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->state_source_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->lora[row]                    = lora_slot;
                ordinary_host_ingress->sampling[row]                = {};
            }
        }
    };
    // With LoRA adapters loaded every decode round family is captured twice: the base graphs, which
    // carry no LoRA work, and the adapted graphs (ExecutionCore::lora_round), which read each row's
    // adapter slot from the round's ingress and so serve any selection.
    const bool lora_graphs   = parameters.lora != nullptr;
    const auto execution_core = [&] {
        return execution::ExecutionCore{device,
                                        parameters,
                                        work,
                                        state_images->linear_or_null(0),
                                        replay_records ? &*replay_records : nullptr,
                                        io,
                                        prefill_hidden,
                                        prefill_chunk,
                                        proposal_head,
                                        stage_runtime.get(),
                                        tripwire.get()};
    };

    // An MTP Program's plain rounds (the batch widths that draft nothing) run the ordinary step
    // with the MTP head after it, through the ordinary graph families at those widths.
    const bool mtp_plain = speculative_backend == SpeculativeBackend::Mtp && io.ordinary;
    if (speculative_backend == SpeculativeBackend::None || mtp_plain) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        const std::uint32_t ordinary_batch_limit = max_concurrency;
        execution::OrdinaryBatchContext ordinary_state{
            execution_core(),      decoder->text_kv,
            *io.ordinary,          *ordinary_host_ingress,
            *ordinary_host_egress, state_images->continuation_hidden_store()};
        if (speculative_backend == SpeculativeBackend::None && ngram_draft_tokens) {
            const auto width = static_cast<std::int32_t>(ngram_draft_tokens + 1);
            prepare_representative(0, 1, 0, false, false);
            ordinary_state.lookup_width         = width;
            ordinary_host_ingress->lookup_width = width;
            for (int i = 0; i < width; ++i) {
                ordinary_host_ingress->cache_positions[i] = i;
                ordinary_host_ingress->rope_positions[i]  = i;
            }
            device.synchronize();
            // Match ordinary decode's split capacity. A larger reservation changes
            // reduction order even for the same live query on Volta K8I4.
            for (const auto& tier : ordinary_profiles) {
                if (tier.max - tier.min < ngram_draft_tokens) { continue; }
                const ops::CausalAttentionExecutionEnvelope envelope{tier.min + 1, tier.max + 1};
                if (lookup_graphs.profiles.empty()) {
                    execution::ordinary_decode_batch(ordinary_state, 1, envelope, nullptr);
                    device.synchronize();
                }
                auto& profile                  = lookup_graphs.profiles.emplace_back();
                profile.batch_size             = 1;
                profile.min_execution_frontier = tier.min;
                profile.max_execution_frontier = tier.max;
                profile.topology_class         = tier.topology_class;
                execution::capture_ordinary_decode_batch(ordinary_state, 1, envelope,
                                                         profile.definition);
            }
            if (!lookup_graphs.profiles.empty()) {
                instantiate_graph_family(lookup_graphs, "prompt lookup", device);
                lookup_graphs.install(lookup_graphs.profiles.front()).launch(device.stream);
                device.synchronize();
            }
            ordinary_state.lookup_width = 0;
        }
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        for (const bool adapted : {false, true}) {
            if (adapted && !lora_graphs) { continue; }
            DecodeGraphFamily& graphs          = adapted ? ordinary_lora_graphs : ordinary_graphs;
            ordinary_state.execution.lora_round = adapted;
            prepare_representative(code_warm.min, 1, 0, false, adapted);
            device.synchronize();
            if (mtp_plain) {
                execution::MtpPlainBatchContext plain{ordinary_state, *decoder->mtp_cache(),
                                                      *io.mtp_decode, *mtp_host_ingress};
                execution::mtp_plain_decode_batch(plain, 1, {code_warm.min + 1, code_warm.max + 1},
                                                  nullptr);
            } else {
                execution::ordinary_decode_batch(ordinary_state, 1,
                                                 {code_warm.min + 1, code_warm.max + 1}, nullptr);
            }
            device.synchronize();

            graphs.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
            for (std::uint32_t batch_size = 1; batch_size <= ordinary_batch_limit; ++batch_size) {
                if (mtp_plain && mtp_batch_window[batch_size - 1U] != 0) { continue; }
                for (const GraphExecutionProfile planned : ordinary_profiles) {
                    graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                    const ops::CausalAttentionExecutionEnvelope envelope{planned.min + 1,
                                                                         planned.max + 1};
                    if (mtp_plain) {
                        execution::MtpPlainBatchContext plain{ordinary_state,
                                                              *decoder->mtp_cache(),
                                                              *io.mtp_decode, *mtp_host_ingress};
                        execution::capture_mtp_plain_decode_batch(
                            plain, static_cast<std::int32_t>(batch_size), envelope,
                            profile.definition);
                    } else {
                        execution::capture_ordinary_decode_batch(
                            ordinary_state, static_cast<std::int32_t>(batch_size), envelope,
                            profile.definition);
                    }
                }
            }
        }
    }

    for (const bool adapted : {false, true}) {
        DecodeGraphFamily& graphs = adapted ? ordinary_lora_graphs : ordinary_graphs;
        if (graphs.profiles.empty()) { continue; }
        instantiate_graph_family(graphs, adapted ? "adapted ordinary" : "ordinary", device);
        for (auto& topology : graphs.topologies) {
            const auto& profile = graphs.profiles[*topology.installed_profile];
            prepare_representative(profile.min_execution_frontier, profile.batch_size, 0, false,
                                   adapted);
            device.synchronize();
            topology.executable.launch(device.stream);
            device.synchronize();
        }
    }
    // Every round family captures a Forward/Finish pair at its own width for every batch size, on
    // the one round frame viewed at that width, recording ReplaySSM transitions through the record
    // view of the same width.
    for (SpeculativeRoundFamily& round : round_families) {
        using execution::SpeculativePhase;
        const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
        // An MTP round verifies its own proposal: a neural family at the draft window, and one
        // at each narrower window a batch width runs (mtp_batch_window). A copy family (an n-gram
        // copy beside --spec mtp) verifies a copy at its wider window and proposes the window of
        // batch width one for the next round; copies run one lane only (decode_mtp_batch).
        const std::uint32_t verify_drafts = round.shape.verify_drafts;
        const bool copy_round             = round.shape.kind == SpeculativeRoundKind::Copy;
        if (mtp && (verify_drafts == 0 || (!copy_round && verify_drafts > draft_window) ||
                    (copy_round && verify_drafts < draft_window))) {
            throw std::logic_error(
                "MTP runs neural families up to the draft window and copies above it");
        }
        const std::uint32_t proposal_drafts =
            mtp && copy_round ? mtp_batch_window[0] : verify_drafts;
        // The family's batch widths: MTP captures only the widths whose window it is.
        const std::uint32_t family_batch_limit =
            mtp && copy_round ? 1U
                              : round_family_batch_limit(round.shape, max_concurrency, draft_window);
        const auto family_holds_batch = [&](std::uint32_t batch) {
            if (!mtp) { return true; }
            return copy_round ? proposal_drafts != 0 : mtp_batch_window[batch - 1U] == verify_drafts;
        };
        bool family_used = false;
        for (std::uint32_t batch = 1; batch <= family_batch_limit; ++batch) {
            family_used = family_used || family_holds_batch(batch);
        }
        if (!family_used) { continue; }
        std::optional<qwen3_5::MtpDecodeState> mtp_frame;
        if (mtp) { mtp_frame.emplace(io.mtp_decode->verification_view(verify_drafts, proposal_drafts)); }
        // sm_86 topology classes: MTP breaks on the target's attention routes; DFlash breaks per
        // exact B, because its verify attention route changes with the batch's query width.
        const auto& attention = *parameters.model.config().text.attention;
        const MtpGraphAttention target_attention{
            .geometry             = {dimension(attention.head_dim),
                                     dimension(attention.num_attention_heads),
                                     dimension(attention.num_key_value_heads)},
            .storage              = kv_storage,
            .target_storages      = target_kv_storages(kv_layers),
            .multiprocessor_count = device.multiprocessor_count()};
        const auto forward_profiles_for = [&](std::uint32_t batch) {
            auto profiles = mtp ? mtp_graph_profiles(capacity, verify_drafts, proposal_drafts,
                                                     target_attention)
                                : dflash_graph_profiles(speculative_backend, capacity,
                                                        verify_drafts, batch, target_attention);
            validate_graph_profiles(profiles, capacity - 1, "speculative forward");
            return profiles;
        };
        const auto forward_profiles = forward_profiles_for(1);
        // DFlash acceptance has no context-dependent nodes or resource envelope.
        const auto finish_profiles =
            mtp ? forward_profiles : std::vector<GraphExecutionProfile>{{0, capacity - 1}};
        validate_graph_profiles(finish_profiles, capacity - 1, "speculative finish");
        const auto round_core = [&](bool adapted) {
            execution::ExecutionCore core = execution_core();
            core.replay_records           = round_replay_records(verify_drafts);
            core.lora_round               = adapted;
            return core;
        };
        const auto mtp_context = [&](bool adapted) {
            return execution::MtpBatchContext{round_core(adapted),
                                              decoder->text_kv,
                                              *decoder->mtp_cache(),
                                              *mtp_frame,
                                              *mtp_host_ingress,
                                              *mtp_host_egress,
                                              state_images->continuation_hidden_store()};
        };
        const auto dflash_context = [&](bool adapted) {
            return execution::DFlashBatchContext{round_core(adapted),
                                                 decoder->text_kv,
                                                 *dflash,
                                                 *io.dflash_decode,
                                                 *dflash_host_ingress,
                                                 *dflash_host_egress,
                                                 state_images->continuation_hidden_store(),
                                                 dflash_draft_handoff->tokens(),
                                                 dflash_draft_handoff->ready,
                                                 copy_round,
                                                 draft_window};
        };
        const auto target_envelope = [&](std::uint32_t frontier) {
            return ops::CausalAttentionExecutionEnvelope{
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(frontier) + verify_drafts + 1ULL))};
        };
        const auto run = [&](SpeculativePhase phase, std::int32_t batch, std::uint32_t frontier,
                             DecodeGraphExecutable* executable, bool adapted) {
            if (mtp) {
                auto state = mtp_context(adapted);
                execution::mtp_decode_batch(
                    state, batch, verify_drafts, proposal_drafts,
                    mtp_causal_attention_envelopes(frontier, verify_drafts, proposal_drafts, capacity),
                    executable, phase);
            } else {
                auto state = dflash_context(adapted);
                execution::dflash_decode_batch(state, batch, verify_drafts,
                                               dflash_envelopes(frontier, verify_drafts),
                                               target_envelope(frontier), executable, phase);
            }
        };
        const auto capture = [&](SpeculativePhase phase, DecodeGraphProfile& profile,
                                 bool adapted) {
            const auto batch    = static_cast<std::int32_t>(profile.batch_size);
            const auto frontier = profile.max_execution_frontier;
            if (mtp) {
                auto state = mtp_context(adapted);
                execution::capture_mtp_decode_batch(
                    state, batch, verify_drafts, proposal_drafts,
                    mtp_causal_attention_envelopes(frontier, verify_drafts, proposal_drafts, capacity),
                    profile.definition, phase);
            } else {
                auto state = dflash_context(adapted);
                execution::capture_dflash_decode_batch(
                    state, batch, verify_drafts, dflash_envelopes(frontier, verify_drafts),
                    target_envelope(frontier), profile.definition, phase);
            }
        };

        const auto code_warm = forward_profiles.front();
        prepare_representative(code_warm.min, 1, verify_drafts, copy_round, false);
        device.synchronize();
        run(SpeculativePhase::Forward, 1, code_warm.max, nullptr, false);
        run(SpeculativePhase::Finish, 1, code_warm.max, nullptr, false);
        device.synchronize();
        if (lora_graphs) {
            prepare_representative(code_warm.min, 1, verify_drafts, copy_round, true);
            device.synchronize();
            run(SpeculativePhase::Forward, 1, code_warm.max, nullptr, true);
            run(SpeculativePhase::Finish, 1, code_warm.max, nullptr, true);
            device.synchronize();
        }

        // Finish runs no target layer, so only Forward has an adapted variant.
        struct Variant {
            SpeculativePhase phase;
            bool adapted;
        };
        for (const Variant variant : {Variant{SpeculativePhase::Forward, false},
                                      Variant{SpeculativePhase::Forward, true},
                                      Variant{SpeculativePhase::Finish, false}}) {
            if (variant.adapted && !lora_graphs) { continue; }
            const SpeculativePhase phase = variant.phase;
            const bool forward           = phase == SpeculativePhase::Forward;
            auto& family = !forward ? round.finish : variant.adapted ? round.lora_forward : round.forward;
            family.profiles.reserve((forward ? forward_profiles : finish_profiles).size() *
                                    max_concurrency);
            for (std::uint32_t batch = 1; batch <= family_batch_limit; ++batch) {
                if (!family_holds_batch(batch)) { continue; }
                const auto planned_profiles =
                    !forward ? finish_profiles
                    : (mtp || batch == 1) ? forward_profiles
                                          : forward_profiles_for(batch);
                for (const auto planned : planned_profiles) {
                    family.profiles.emplace_back();
                    auto& profile                  = family.profiles.back();
                    profile.batch_size             = batch;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class = planned.topology_class * max_concurrency + batch - 1U;
                    capture(phase, profile, variant.adapted);
                }
            }
            instantiate_graph_family(family,
                                     !forward          ? "speculative finish"
                                     : variant.adapted ? "adapted speculative forward"
                                                       : "speculative forward",
                                     device);
        }

        // Warm complete transactions: finish consumes persistent outputs of its paired forward.
        for (const bool adapted : {false, true}) {
            if (adapted && !lora_graphs) { continue; }
            auto& forwards = adapted ? round.lora_forward : round.forward;
            for (auto& topology : forwards.topologies) {
                auto& forward = forwards.profiles[*topology.installed_profile];
                auto& finish =
                    round.finish.select(forward.batch_size, forward.min_execution_frontier);
                auto& finish_exec = round.finish.install(finish);
                prepare_representative(forward.min_execution_frontier, forward.batch_size,
                                       verify_drafts, copy_round, adapted);
                device.synchronize();
                topology.executable.launch(device.stream);
                finish_exec.launch(device.stream);
                device.synchronize();
            }
        }
    }

    clear_stable_controls();
    state_images->zero_all(compute_streams);
    if (dflash) {
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features_alt.data, 0,
                                   dflash->prefill_features_alt.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions_alt.data, 0,
                                   dflash->prefill_positions_alt.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    // The warm-up and capture runs above executed the model on made-up inputs.
    if (tripwire) { tripwire->clear(device.stream); }
    device.synchronize();
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        if (!state_store->release(capture_states[row])) {
            throw std::logic_error("CUDA Graph capture StateImage could not be released");
        }
    }

    const auto release_capture_rows = [](KVAddressSpaceStore& addresses,
                                         std::vector<KVAddressSpaceHandle>& allocations) {
        for (const KVAddressSpaceHandle allocation : allocations) {
            addresses.deactivate(allocation);
            if (!addresses.release(allocation)) {
                throw std::logic_error("CUDA Graph capture KV address space could not be released");
            }
        }
        allocations.clear();
    };
    if (!dflash_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, dflash_capture_allocations);
    }
    if (!mtp_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, mtp_capture_allocations);
    }
    release_capture_rows(*text_kv_addresses, text_capture_allocations);
}


} // namespace ninfer::models::qwen3_5::detail
