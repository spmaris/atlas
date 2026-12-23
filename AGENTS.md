# AGENTS.md

# Atlas

Atlas is a high-performance inference runtime written in Rust for running sparse Mixture-of-Experts models that are significantly larger than available accelerator memory.

Atlas uses a tiered memory architecture:

NVMe -> System RAM -> GPU VRAM

The initial model target is DeepSeek V4 Flash on Linux using AMD ROCm. The architecture must remain generic enough to support additional sparse-MoE families such as Kimi, GLM, and Qwen without redesigning the runtime.

Python bindings, APIs, distributed inference, CUDA, Metal, and other integrations are future concerns. Do not introduce them until the core runtime is correct and stable.

The first priority is correctness.

The second priority is clear architecture.

The third priority is measured performance.

Never sacrifice the first two for speculative optimization.

---

# Core Engineering Principles

## Explicitness Over Convenience

Atlas is systems software. Important behavior must be visible in the code.

Prefer:

* explicit control flow
* explicit state transitions
* explicit ownership
* explicit error handling
* explicit resource lifetimes
* explicit concurrency
* explicit memory movement

Avoid abstractions that conceal expensive operations such as:

* disk reads
* memory allocations
* host-to-device transfers
* device synchronization
* tensor copies
* locking
* task spawning

A call that may perform expensive work should make that possibility clear through its API and surrounding architecture.

---

# Error Handling

Atlas uses explicit `match`-based error handling.

Fallible operations must be handled deliberately.

Prefer:

```rust
match operation() {
    Ok(value) => {
        // Continue explicitly.
    }
    Err(error) => {
        // Handle, translate, report, or return deliberately.
    }
}
```

Do not use `unwrap()` or `expect()` in production code.

Do not use `panic!()` for recoverable runtime failures.

Do not silently discard `Result`, `Option`, task failures, device failures, I/O failures, or channel failures.

Avoid using `?` as the default error-handling mechanism.

Use an explicit `match` whenever handling a `Result` so that the error path remains visible and intentional.

Exceptions may be made only where required by external trait implementations or similarly constrained APIs, and should remain minimal.

## Typed Errors

Errors must be strongly typed and owned by the subsystem that produces them.

Examples:

* `CheckpointError`
* `StorageError`
* `MemoryError`
* `BackendError`
* `TransferError`
* `SchedulerError`
* `ModelError`
* `RuntimeError`

Do not use strings as the primary error representation.

Do not collapse subsystem errors into a generic error prematurely.

Error translation should occur at subsystem boundaries.

For example:

```text
ROCm error
    |
    v
BackendError
    |
    v
RuntimeError
```

The original source error should remain available whenever practical.

---

# Centralized Error Reporting and Logging

Cross-cutting logging, tracing, metrics, and error-reporting concerns belong with the subsystem that owns them. There is no shared utilities crate, and none is to be created.

Crates call `tracing` macros directly.

Logging initialisation and error-chain reporting live in the binary:

```text
crates/atlas-cli/src/logging.rs
crates/atlas-cli/src/error_reporting.rs
```

Library crates must not configure logging or install subscribers independently.

The reporting code may:

* attach structured context
* record subsystem information
* record tensor, layer, expert, device, and request identifiers
* record timing information
* emit metrics
* emit tracing spans
* report failures consistently

It must never:

* swallow errors
* convert every error to a string
* decide domain-specific recovery policy
* hide control flow
* replace typed errors
* automatically retry operations without an explicit policy

Errors should generally be logged once at the boundary where they become operationally meaningful.

Avoid repeatedly logging the same error while propagating it through multiple layers.

---

# Cross-cutting code

Cross-cutting code belongs with the subsystem that owns it.

Do not create a dumping-ground crate for logging, metrics, timing, byte-size helpers, common identifiers, or small generic utilities.

Do not extract shared code merely because two files happen to use similar logic.

Domain-specific behavior remains with its domain.

For example:

```text
DeepSeek tensor mapping        -> atlas-models
ROCm allocation logic          -> atlas-backend-rocm
cache eviction policy          -> atlas-runtime
SafeTensors indexing           -> atlas-checkpoint
logging initialisation         -> atlas-cli
shared test fixtures           -> atlas-testkit
independent reference          -> atlas-oracle
```

`atlas-testkit` is a dev-dependency only and never depends on `atlas-runtime` or backend implementation crates.

`atlas-oracle` has no Atlas dependencies.

Production files are capped at 500 lines (`cargo xtask check-size`), and tests live in each crate's `tests/` directory or in sibling `*_tests.rs` files, never inline in production files.

---

# Architectural Boundaries

Subsystem boundaries are strict.

Code must not reach across a subsystem boundary to manipulate another subsystem's internal state.

Communication between major subsystems happens through explicit public interfaces, usually traits and typed data structures.

Conceptually:

```text
Model Adapter
     |
     v
ModelPlan
     |
     v
Runtime
     |
     v
Scheduler
   /     \
Memory   Backend
   |
Storage
```

Do not bypass this structure for convenience.

For example, a model adapter must not directly:

* allocate VRAM
* perform disk I/O
* schedule DMA transfers
* manipulate cache state
* call ROCm
* implement cache eviction

Likewise, the memory manager must not contain DeepSeek-specific logic.

---

# Trait Design

Each trait has one responsibility and must perform that responsibility well.

Do not create broad "manager" traits covering unrelated behavior.

Prefer focused contracts such as:

```text
ModelAdapter
Backend
Storage
```

rather than interfaces that expose large portions of the runtime.

A trait must represent a real architectural boundary.

Do not create a trait merely because an implementation exists.

Do not introduce speculative interfaces for hypothetical future requirements.

Before introducing a new trait, determine:

1. What single responsibility does this trait own?
2. Which subsystem owns it?
3. Who consumes it?
4. Why is a concrete type insufficient?
5. Could adding this method violate an existing boundary?

Do not add convenience methods to a trait when they belong to another subsystem.

Do not access another subsystem's concrete implementation to bypass its trait.

If an abstraction becomes inconvenient, improve the abstraction rather than bypassing it.

---

# Dependency Direction

Dependencies should flow inward toward stable abstractions.

Avoid circular dependencies between crates and subsystems.

A high-level target is:

```text
atlas-cli
    |
atlas-models
    |
atlas-runtime
   /       \
atlas-checkpoint
atlas-backend (traits) <- atlas-backend-cpu, atlas-backend-rocm
    |
atlas-core

Test-only:
atlas-oracle (no Atlas dependencies)
atlas-testkit (dev-dependency only)
```

Exact crate boundaries may evolve while the project matures.

Do not introduce dependency cycles to preserve a proposed directory structure.

---

# Model Architecture Boundary

Model-specific code belongs in model adapters.

Initially:

```text
crates/models/
├── api/
├── deepseek-v4/
├── qwen4/
├── synthetic/
└── registry/
```

Future adapters may include:

```text
kimi/
glm/
qwen/
```

A model adapter is responsible for translating:

```text
model configuration
+
checkpoint tensor structure
        |
        v
Atlas ModelPlan
```

Once a `ModelPlan` has been produced, the generic runtime should require as little knowledge as possible about which model family produced it.

Avoid runtime logic such as:

```text
if model == DeepSeek
if model == Kimi
if model == GLM
```

Architecture-specific behavior should be represented explicitly in the plan or behind the appropriate model abstraction.

---

# ModelPlan

`ModelPlan` represents the immutable description of model execution.

It should describe concepts such as:

* embeddings
* model layers
* attention operations
* normalization
* routing
* experts
* shared experts
* residual operations
* final normalization
* language-model head

The plan describes what must happen.

It does not decide where tensors reside or how operations are scheduled.

Model description and runtime execution are separate concerns.

---

# Tensor Identity

A tensor is a logical resource.

A tensor must not be identified primarily by:

* a raw pointer
* a host allocation
* a device allocation
* a file descriptor
* a SafeTensors offset

Use stable logical tensor identifiers.

Conceptually:

```text
TensorId
    |
    +-- metadata
    +-- shape
    +-- dtype
    +-- storage location
    +-- residency information
```

Memory location is runtime state, not tensor identity.

---

# Weight Groups

The cache and scheduler should be able to reason about logical groups of weights.

For example, an MoE expert may contain:

```text
Expert
├── gate projection
├── up projection
├── down projection
├── quantization scales
└── required metadata
```

Where appropriate, treat the expert as one scheduling and residency unit rather than independently managing every underlying tensor.

Do not force this abstraction where independent residency is measurably beneficial.

Correctness and measured behavior take precedence over theoretical elegance.

---

# Memory Architecture

Atlas uses three primary weight-storage tiers:

```text
Tier 0: GPU VRAM
Tier 1: System RAM
Tier 2: NVMe
```

VRAM is the hot tier.

RAM is the warm tier.

NVMe is the backing store.

A weight may exist simultaneously in multiple tiers.

For example:

```text
Expert 42

NVMe    resident
RAM     resident
VRAM    resident
```

Evicting a VRAM allocation must not imply destroying an existing RAM copy.

Memory movement must be controlled by the runtime rather than model-specific code.

---

# Residency Management

Residency state must be modeled explicitly.

Prefer state machines or strongly typed state representations over combinations of booleans.

Avoid designs such as:

```text
is_loaded
is_loading
is_transferring
is_evicted
```

that permit contradictory states.

Prefer conceptual states such as:

```text
NotResident
LoadingToHost
HostResident
TransferringToDevice
DeviceResident
Evicting
Failed
```

Impossible states should be difficult or impossible to represent.

---

# Scheduler

The scheduler owns orchestration of runtime work.

It coordinates:

* storage reads
* RAM residency
* VRAM residency
* host-to-device transfers
* compute dependencies
* prefetching
* eviction
* synchronization

The scheduler must not contain model-family-specific behavior.

The scheduler should eventually allow independent pipelines such as:

```text
NVMe reads
RAM preparation
PCIe transfers
GPU execution
```

to overlap whenever dependencies permit.

Do not introduce speculative scheduling complexity before correctness is established.

Initial scheduling should remain simple and observable.

---

# Concurrency

Concurrency must always be bounded.

Never introduce:

* unlimited task spawning
* unlimited worker creation
* unbounded channels
* unbounded queues
* uncontrolled memory growth

Every queue must have:

* a defined purpose
* an owner
* an explicit capacity or backpressure mechanism
* shutdown behavior
* failure behavior

Do not make code asynchronous merely because other parts of the runtime are asynchronous.

Use asynchronous execution where concurrency provides a concrete benefit, particularly:

* storage I/O
* device transfers
* device execution synchronization

Pure computation and metadata operations should remain synchronous unless there is a demonstrated reason otherwise.

---

# Ownership

Prefer clear ownership over shared mutable state.

Default order of preference:

1. Single ownership
2. Borrowing
3. Ownership transfer
4. `Arc` for genuine shared ownership
5. Locks only where shared mutation is unavoidable

Avoid widespread use of:

* `Arc<Mutex<T>>`
* `Rc<RefCell<T>>`
* global mutable state
* unnecessary `clone()`

A complicated ownership model is often evidence of an unclear architectural boundary.

Fix the boundary before adding synchronization primitives.

---

# Unsafe Rust

Safe Rust is the default.

Unsafe code is allowed only when technically justified, primarily for areas such as:

* ROCm/HIP FFI
* raw device memory
* memory mapping
* direct I/O
* low-level performance-critical primitives

Every unsafe block must:

* be as small as practical
* document its safety invariants
* explain why the operation is safe
* be hidden behind a safe API whenever possible

Do not allow unsafe requirements to leak upward into runtime or model code.

High-level Atlas code should remain safe Rust.

---

# Backend Architecture

Hardware-specific execution lives behind backend boundaries.

Initial backends:

```text
CPU
ROCm
```

The CPU backend exists primarily as a correctness reference.

The ROCm backend is the initial optimized backend.

Future CUDA or Metal backends must not require redesigning model adapters, storage, or the memory hierarchy.

Do not prematurely implement support for these future backends.

---

# CPU Reference Implementation

Important numerical operations should first have a clear CPU implementation where practical.

The CPU path acts as the correctness oracle for optimized kernels.

ROCm results should be compared against reference results within an appropriate numerical tolerance.

Performance optimizations must not make correctness difficult to verify.

---

# Performance Rules

Atlas is performance-sensitive software, but optimization must be evidence-driven.

The required order is:

```text
Correctness
Measurement
Optimization
```

Do not introduce non-obvious performance optimizations without:

* a benchmark
* profiler evidence
* instrumentation
* or a clearly demonstrated bottleneck

Prefer simple correct implementations initially.

Optimize hot paths after identifying them.

---

# Experiment Records

Every optimisation attempt is recorded in `../gemini-atlas/experiments/`, outside
this repository. Its `README.md` lists the topic files and the entry format.

* Before trying an optimisation, read the topic file for that area and search
  the folder for the idea. Do not repeat a recorded attempt unless something it
  depended on has changed.
* After every attempt, kept or not, add an entry with the measured result the
  same day.
* Take current figures from `STATUS.md` there, and update it when a best figure
  changes.

---

# Allocations and Copies

Avoid unnecessary large allocations and tensor copies.

Prefer:

* reusable buffers
* slices
* views
* buffer pools
* explicitly managed staging memory

Avoid allocating temporary buffers repeatedly inside:

* token loops
* layer loops
* expert loops
* scheduler hot paths

Large memory copies require architectural justification.

Do not create complicated lifetime designs merely to avoid insignificant metadata copies.

---

# Observability

Observability is part of the runtime architecture, not an afterthought.

Use structured logging and metrics.

Do not use `println!()` or `eprintln!()` for normal library diagnostics.

Runtime instrumentation should eventually make it possible to inspect values such as:

```text
token latency
GPU compute time
NVMe read latency
NVMe bytes/token
RAM cache hit rate
VRAM cache hit rate
RAM -> VRAM bytes/token
expert load latency
queue depth
evictions
GPU synchronization time
```

Instrumentation in hot paths must be designed to minimize overhead.

---

# State Machines

Use explicit enums for meaningful lifecycle state.

This applies especially to:

* tensor residency
* transfers
* scheduler work
* device operations
* model loading
* runtime lifecycle

Avoid combinations of booleans representing mutually exclusive states.

State transitions should be visible and testable.

---

# Configuration

Configuration must be strongly typed.

Parse external formats at system boundaries.

For example:

```text
config.json
    |
    v
DeepSeekConfig
    |
    v
ModelPlan
```

Do not allow generic JSON objects, string maps, or loosely typed configuration to propagate throughout the runtime.

Avoid magic strings.

Prefer enums and newtypes for values with domain meaning.

---

# Naming

Names should describe domain intent.

Avoid vague names such as:

* `Manager`
* `Handler`
* `Helper`
* `Processor`
* `Thing`
* `Data`

unless the abstraction genuinely represents that concept.

Prefer names such as:

* `ResidencyManager`
* `TransferQueue`
* `CheckpointIndex`
* `ExpertId`
* `TensorId`
* `ModelPlan`
* `RocmBackend`

Do not abbreviate domain concepts unless the abbreviation is conventional and obvious.

---

# Functions

Functions should have one clear responsibility.

Do not enforce arbitrary line-count limits.

Split a function when it performs conceptually separate operations.

Avoid deeply nested control flow where extracting meaningful operations would improve readability.

Prefer early explicit handling of invalid states and errors.

---

# Modules

Each module should represent one cohesive responsibility.

Avoid large modules containing unrelated functionality.

For example, the scheduler module must not gradually accumulate:

* checkpoint parsing
* model-specific routing
* ROCm FFI
* cache implementation
* logging configuration

Keep boundaries visible in the filesystem as well as in the type system.

---

# Dependencies

Dependencies require justification.

Prefer well-maintained libraries for complex, specialized functionality rather than recreating them without reason.

Do not introduce dependencies for trivial helpers.

Keep dependencies out of low-level crates when they are not required.

Before adding a dependency, consider:

* maintenance status
* safety
* transitive dependency cost
* runtime overhead
* compile-time impact
* whether Atlas actually needs it

Do not replace clear Rust code with a dependency merely to reduce line count.

---

# Testing

Testing should follow architectural boundaries.

Atlas should eventually contain:

## Unit Tests

For:

* configuration parsing
* identifiers
* state machines
* cache policies
* tensor metadata
* scheduling decisions

## CPU Reference Tests

For numerical operations.

## Cross-Backend Tests

Compare CPU and ROCm implementations within numerical tolerance.

## Integration Tests

Exercise interactions between:

* storage
* memory residency
* scheduler
* backend
* model plan

## End-to-End Tests

Validate:

```text
checkpoint
-> model loading
-> prompt
-> forward pass
-> token
```

## Performance Tests

Benchmarks must be separate from correctness tests.

A performance regression must not be hidden by a functional test suite.

---

# Synthetic Test Model

Do not require the complete DeepSeek checkpoint for normal Atlas development.

Maintain a tiny synthetic sparse-MoE model capable of exercising the complete runtime.

Conceptually:

```text
2 layers
8 experts
top-2 routing
small hidden dimension
small vocabulary
```

It should be sufficient to test:

```text
checkpoint loading
NVMe -> RAM
RAM -> VRAM
residency
routing
expert execution
eviction
prefetch
generation
```

The synthetic model should run quickly and deterministically.

Large real-model integration tests may be separate and optional.

---

# Validation

Before considering a code change complete, run the relevant validation commands.

At minimum, once the workspace supports them:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

Do not suppress Clippy warnings merely to make CI green.

Understand the warning and fix the underlying issue unless suppression is explicitly justified.

Any intentionally suppressed lint must include a reason.

---

# Warnings and Temporary Code

Do not leave:

```rust
todo!()
unimplemented!()
dbg!()
```

in completed production paths.

Avoid placeholder implementations masquerading as completed functionality.

Temporary scaffolding must be clearly identified and removed before a task is considered complete.

---

# Change Discipline

Before modifying a subsystem:

1. Read the relevant modules.
2. Understand the ownership boundary.
3. Identify the public interfaces.
4. Inspect relevant tests.
5. Determine whether the requested change belongs in that subsystem.

Do not perform unrelated refactors while implementing a task.

Keep changes focused.

If an architectural problem directly blocks the requested work, fix it deliberately and explain why.

Do not silently redesign unrelated parts of Atlas.

---

# Documentation

Document architectural decisions that are not obvious from the code.

Detailed architecture belongs under `docs/`, not in this file.

Expected documentation may eventually include:

```text
docs/
├── architecture.md
├── model-plan.md
├── memory-hierarchy.md
├── scheduler.md
├── model-adapters.md
└── backends.md
```

Keep `AGENTS.md` focused on durable engineering rules and agent behavior.

---

# Initial Scope

The current target is:

```text
Language:       Rust
Platform:       Linux
GPU backend:    AMD ROCm
Initial GPU:    RX 7900 XTX
Initial model:  DeepSeek V4 Flash
Memory tiers:   NVMe -> RAM -> VRAM
```

The initial objective is not maximum tokens per second.

The initial objective is:

```text
Load model metadata
        |
Build ModelPlan
        |
Load weights out-of-core
        |
Execute correctly
        |
Generate a correct token
```

Only after this works reliably should Atlas progressively introduce:

* smarter VRAM caching
* smarter RAM caching
* asynchronous prefetch
* overlapping I/O and GPU execution
* advanced eviction policies
* expert-aware scheduling
* kernel fusion
* speculative decoding
* additional model families

---

# Out of Scope for Initial Development

Unless explicitly requested, do not introduce:

* Python bindings
* PyO3
* CUDA
* Metal
* distributed inference
* multi-node execution
* HTTP APIs
* OpenAI-compatible APIs
* web interfaces
* speculative model adapters
* plugin systems
* dynamic extension systems

These may be added later without compromising the core architecture.

---

# Primary Design Rule

When choosing between a shortcut and preserving an architectural boundary, preserve the boundary.

When choosing between clever code and explicit code, prefer explicit code.

When choosing between theoretical performance and measurable correctness, choose measurable correctness.

When adding an abstraction, ensure it has one clear responsibility.

When handling an error, handle it explicitly.

When sharing functionality, keep it with the subsystem that owns it.

Atlas should remain understandable even as the runtime becomes highly optimized.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
