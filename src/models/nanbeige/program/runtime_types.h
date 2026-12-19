#pragma once

// Written for NInfer-3090. The pattern follows qwen3_5/program/runtime_types.h.
//
// The contract EngineCore instantiates once for Nanbeige. The text-only frontend (tokenizer, chat
// template, output session) is shared with qwen3_5, so the frontend types alias the qwen3_5 ones.
// The Program and its execution types are Nanbeige-specific and do not exist yet (the Program is the
// next step of the nanbeige port); they are forward-declared here so the RuntimeTypes contract can
// name them now. When the Program is written, these forward declarations become definitions in
// program/program.h and the aliases below resolve to them.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/program/program.h"

namespace ninfer::models::nanbeige {

// The frontend is shared with qwen3_5.
using PreparedPrompt      = qwen3_5::PreparedPrompt;
using Frontend            = qwen3_5::Frontend;
using OutputSession       = qwen3_5::OutputSession;
using PublishedOutput     = qwen3_5::PublishedOutput;
using PreparedSessionKey  = qwen3_5::PreparedSessionKey;
using CheckpointHandle    = qwen3_5::CheckpointHandle;
using CheckpointMetadata  = qwen3_5::CheckpointMetadata;
using CheckpointSummary   = qwen3_5::CheckpointSummary;
using CheckpointImage     = qwen3_5::CheckpointImage;
using ImportedCheckpoints = qwen3_5::ImportedCheckpoints;
using SourceCandidate     = qwen3_5::SourceCandidate;
using BindingReservation  = qwen3_5::BindingReservation;
using CapturePreparation  = qwen3_5::CapturePreparation;
using ContextOperationKind = qwen3_5::ContextOperationKind;
using ExecutionUnitKind   = qwen3_5::ExecutionUnitKind;

// Program-specific types: forward-declared until the Nanbeige Program exists (next step).
class Program;
class RequestBasePlan;
class SequenceHandle;
class ResumeState;
class PendingBatch;
struct ExecutionUnit;
struct ContextProgress;
struct PrefillProgress;
struct ReplayProgress;
struct CommitResult;
struct DiscardResult;
struct FinishResult;
struct AbortResult;

// The common EngineCore is instantiated once for this model.
struct RuntimeTypes {
    using Frontend          = nanbeige::Frontend;
    using PreparedPrompt    = nanbeige::PreparedPrompt;
    using OutputSession     = nanbeige::OutputSession;
    using PublishedOutput   = nanbeige::PublishedOutput;
    using RequestBasePlan   = nanbeige::RequestBasePlan;
    using SequenceHandle    = nanbeige::SequenceHandle;
    using CheckpointHandle  = nanbeige::CheckpointHandle;
    using CheckpointSummary = nanbeige::CheckpointSummary;
    using SourceCandidate   = nanbeige::SourceCandidate;
    using ResumeState       = nanbeige::ResumeState;
    using ExecutionUnit     = nanbeige::ExecutionUnit;
    using ExecutionUnitKind = nanbeige::ExecutionUnitKind;
    using ContextProgress   = nanbeige::ContextProgress;
    using PendingBatch      = nanbeige::PendingBatch;
    using PrefillProgress   = nanbeige::PrefillProgress;
    using ReplayProgress    = nanbeige::ReplayProgress;
    using CommitResult      = nanbeige::CommitResult;
    using DiscardResult     = nanbeige::DiscardResult;
    using FinishResult      = nanbeige::FinishResult;
    using AbortResult       = nanbeige::AbortResult;
    using Program           = nanbeige::Program;
    using CacheSessionKey   = nanbeige::PreparedSessionKey;
    using CheckpointImage   = nanbeige::CheckpointImage;
};

} // namespace ninfer::models::nanbeige
