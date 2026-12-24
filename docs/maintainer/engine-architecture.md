# NInfer Engine 架构

本文定义模型实例、执行所有权、请求生命周期及跨模块提交关系。
[资源调度与上下文缓存](resource-scheduling-and-context-cache.md)定义缓存与抢占策略；
[Paged KV Context Store](paged-kv-cache.md)定义物理页、replica、地址空间与 consumer 合同。

## 1. 产品执行模型

Generation Engine 使用一张 GPU、一个常驻模型和启动时确定的 `max_concurrency=1..8`。
有界等待队列按提交顺序组织；resident 请求按有限执行单元增量取得资源，资源压力下可以暂停与恢复。
每轮将具备执行许可的 decode-ready 请求组成一个紧凑批次，prefill 与 Replay 分块穿插执行。

Text、Vision、prefix reuse、MTP、DFlash/DFlash2、CLI 和 HTTP serving 都通过公共 `ninfer::Engine`。
Speculative backend 属于 Program 内部执行路径，与 ordinary 共用请求调度、提交及结果发布机制。
Artifact 必须提供 Text；启动独立选择 Vision，以及 none 或一个 spec 后端，只绑定和准备所选功能
及其共享依赖。

Engine 的 purpose 在启动时固定。CausalScoring 用于离线文本评分，`CausalScoreCore` 串行调用
Program，窗口使用临时 State 与 Main KV，不进入 Generation Scheduler 或上下文缓存。
评分专用 staging 只在 CausalScoring 启动时分配。

### 1.1 架构、实例与权重

模型代码拥有数学公式、调用顺序、组件交接和状态转移。Config 提供层数、维度、Attention/GDN
分布和 expert 几何等实例参数。架构入口为 `Qwen3_5ForCausalLM` 与 `Qwen3_5MoeForCausalLM`；
训练实例和物理权重分配作为数据进入对应实现。`Qwen4ExpForCausalLM`（Qwen3.8-Flash-Next）是
独立的模型、Program 与 Engine core 变体，见 §2.6。

V3 artifact 保存配置、物理对象、逻辑参数 Binding、使用位置的 Use 和 Frontend 资源。
Converter 负责源映射、量化或保值导入、融合存储、packing 和 layout 转换；loader 根据实际绑定
验证、读取并上传原字节。相同架构和可处理的配置更换训练权重或组合已有表示，沿用同一模型代码。

```mermaid
flowchart LR
    S["来源与 recipe"] --> C["Converter / Writer"]
    C --> A["v3 artifact"]
    A --> L["Reader / 语义绑定 / Materialization"]
    L --> M["只读 Model / Parameters / Frontend"]
    M --> P["容量规划 / Program"]
    P --> E["Engine"]
    O["启动功能与设备预算"] --> L
    O --> P
```

`metadata.name` 提供公开实例名称，缺省使用架构名称；服务可以用 `--model-id` 覆盖公开别名。
执行选择依据架构、配置和实际绑定。文件合同见[容器规范](artifact-container.md)，权重的数值解释
与 planes 见[数值格式](tensor-formats.md)和[存储布局](storage-layouts.md)。

## 2. 所有权与调用边界

```mermaid
flowchart TD
    G["Gateway：协议、连接、输入获取"] --> F["Frontend：PreparedPrompt / OutputSession"]
    F --> E["EngineCore：请求、生命周期、提交与发布"]
    E --> S["Scheduler：执行成员、顺序、公平性"]
    E --> R["ResourceManager：缓存候选与保留策略"]
    E --> P["Program：物理资源、状态、执行"]
    R --> P
    P --> O["Ops / Core：计算、存储与传输原语"]
```

### 2.1 Gateway 与 Frontend

Gateway 拥有协议解析、transport、media acquisition、response schema 和连接生命周期。
它将 product/protocol input 转为公共 owning input，调用 Engine，读取输出与统计。

Frontend 拥有 tokenizer、chat template、Vision preprocessing、MRoPE prompt construction 和
owning `PreparedPrompt`；每个请求独占一个 `OutputSession`，解释 stop、thinking/content channel、
detokenization 及模型私有结构化输出。它还提供能够由模板历史精确重建的输出边界语义。

Frontend 可以预览一次模型输出的语义效果，Engine 提交后才发布。等待顺序和物理缓存均由下层拥有。

GBNF、JSON、JSON Schema、choice、regex 和工具约束的 compiled grammar 在 Frontend 内按词表共享，matcher 由每请求的 OutputSession 持有。
Engine 在 submit 调用线程完成编译，再入队；Program 借用当轮的 mask provider，将 mask 送给
GPU 采样及 spec 验收。Matcher 与输出一起 preview/commit，抢占和 Replay 保留其已提交状态。
执行时序及语义见[约束解码设计](constrained-decoding.md)。

### 2.2 EngineCore 与 Scheduler

EngineCore 拥有 request record、等待队列、resident slots、paused queue、cancellation、deadline、
response event 和 Engine availability。它编排 admission、资源事务、有限执行单元和终态结算，
保证模型提交、输出提交及用户可见事件的顺序。

Scheduler 拥有执行成员与公平性规则：fresh admission 的有限绕过、可选的缓存亲和超车（每个等待者
最多被越过 4 次）、prefill 轮转、紧凑 decode/control 批次、抢占受害请求及恢复机会。它使用请求状态
和提交顺序做决定，暂停请求局部等待容量事件。

Lane 是 resident 请求位置；StateImage slot、KV execution row 和 compact batch row 是独立身份。
暂停释放 lane 后，请求仍由 EngineCore 拥有；恢复可以取得另一 lane。

### 2.3 ResourceManager

ResourceManager 拥有私有 continuation owner、其恢复点、共享前缀索引、session 提示、保留优先级
与可选保存准入。它向 Program 查询实际 checkpoint 内容、传输需求和有限物理动作，选择 source，
按恢复损失、当前缺口和真实需求证据选择回收动作，再采用 Program 返回的结果。

State slots、Device pages、Host bytes、共享引用和 pin 的实际占用只存在于 Program stores。
ResourceManager 的索引和保留记录不构成第二份物理账本。

### 2.4 Model 与 Program

Model 拥有 config、绑定、Use、权重 backing 和只读资源。ModelInstance 的 const Parameters 借用
这些资源，规划和执行消费同一份参数。

每个 Program 独占：

- active sequence、committed prefix identity、执行 ledger 和 backend 状态；
- StateImage、KV history、Device/Host replicas、leases 和 reservations；
- prefill、ordinary/speculative decode、forced control 与 Replay；
- provisional model state、accepted-prefix commit/rollback；
- workspace、CUDA Graph 和固定模型调用。

Program 将具体状态和物理可行性通过原生合同提供给 runtime。请求顺序、缓存价值和输出发布由 runtime
与 Frontend 决定。

### 2.5 实例生命周期与固定执行

Binder 按架构/config 解析所选功能的逻辑需求，Materializer 建立稳定 backing 并上传原字节。
ModelInstance 持有 Model、const Parameters、Frontend 与 Program。Planner 查询各层及后端需求，
结合权重驻留后的 Device 余量解析容量，建立最终布局。

权重、State/KV backing、block-table matrices、workspace 和 CUDA Graph resources 在接受请求前建立。
运行期改变 ownership、mapping、frontier 与 replica placement。每个 Program 独占可变状态和 Device
allocation；销毁时先结束 Engine worker 与未决设备工作，再销毁 Program、Frontend、Parameters 和 Model。

模型代码维护有限调用写法、跨 Op 融合和阶段关系。例如 Q/K 为一个 Q4 parent、gate/V 为一个 Q5 parent
时，Attention 投影使用两个权重参数；完整 FP8/NVFP4 parent 保存 Q/K/gate/V 时使用单权重入口。
View 保留 parent 几何、planes 和元素范围，共享对象只驻留一次，各使用位置保留独立 Use。
激活许可为 `A16Only={A16}`、`AllowA8={A16,A8}`、`AllowA4={A16,A8,A4}`；融合调用取相关许可交集。

Reader、binder、原生参数准备、容量查询、warmup 和执行各自检查所消费的合同。可执行范围由实际
消费者决定。数学公式、权重表示值和实现精度分别解释；不同量化、batch、prefill 或 speculative 路径的
数值与状态正确性按 [Op 合同](op-development.md)及独立 oracle 验证。

### 2.6 Qwen4Exp（Qwen3.8-Flash-Next）

`Engine::Impl` 的 core 是 variant：Qwen3.5 的 `EngineCore<ModelInstance>` 与 `CausalScoreCore`，
以及 `EngineCore<Qwen4ExpInstance>`。同一个 `EngineCore`、Scheduler 与 ResourceManager 模板驱动
`models/qwen4_exp/program/program.h` 的 Program；它实现与 Qwen3.5 Program 相同的执行合同（同名
方法与类型，checkpoint 等被动数据类型直接复用），未修改 EngineCore、Scheduler 或 ResourceManager。
artifact 的 text 架构在启动时决定使用哪个实例（`runtime::identify_model_program`）。

约束与所有权：

- **前缀复用关闭。** Engine 对该模型强制 `context_cache.enabled=false`；Program 不产生 checkpoint、
  不 capture，只提供 root source，所有 checkpoint 查询按空缓存回答。context store、graft 被拒绝。
- **一个 lane。** Program 在 binding 时为请求的整个 extent（prompt + 有效输出）备好 KV，因此执行单元
  从不缺资源，也就不会暂停或 Replay（`start_pause` 拒绝）。`--max-concurrency` 大于 1 被拒绝。
- **Program 拥有**：lane 的 GDN/PLE/QSA 状态、INT8-G64 paged KV（VMM 弹性池：启动时映射 32,768 tokens，
  更长的请求从 expert frames 借用，结束后的下一次绑定归还）、workspace、decode CUDA Graph（首轮 eager，
  之后 capture 一次并 replay）、VRAM expert cache（LFRU frames、promotion 预算、warm-start 状态文件）、
  n-gram volume reader、VRAM 控制律（只在轮次边界与请求结束时调整 frame 数）。
- **宽 prefill（PR 10）**：≥ 512 token 的 prompt 以 4,096 token 一次调用 prefill。第一次调用时 Program
  向 expert cache 借一段连续 frames（`ExpertResidency::lend`）：前段作该类调用的 workspace，后段作
  `execution/expert_stream` 的 ring，每层的非常驻 expert 提前两层由 copy engine DMA 进 ring，并以
  per-layer frame 表发布为常驻（MoE Op 不变）。prompt 结束时归还（`give_back`）并先恢复借用时被挤出的
  expert（prefill 不做 promotion，它们就是 prompt 之前 decode 的常驻集合），再用 LFRU 分数最高的
  非常驻 expert 回填剩余空 frames。借用期间 VRAM 控制律不调整 frame 数。下一调用的 n-gram 行在 GPU 执行
  当前调用时读取。
- **启动账本**（`runtime/engine/qwen4_exp_instance.cpp`，在 pin 之前）：RAM 账本要求所有 routed experts
  （33 GiB）与保留量同时放得下，否则拒绝并给出缺口；VRAM 检查在读取权重前确认 dense 权重与固定分配之外
  仍有 expert frames 的空间。设备分配先于 pinned bank。
- **图像输入（PR 14，`--vision`）**：artifact 的 `vision` 组件就是 Qwen3.5 的 Vision tower（Qwen3.5 的
  config 与参数名），常驻 pinned host（位于 expert bank 之后，按 Qwen3.5 overlay 的分组排列），不占固定
  VRAM。frontend 仍是 Qwen3.5 的：media acquisition、预处理、MRoPE prompt 构造不变。Program 在请求的
  第一个 prefill 单元向 expert cache 借两段 frames：window（Qwen3.5 的 `VisionWeightStream` 逐层上传
  tower，`VisionContext::encode` 逐个 item 编码）与 handoff（BF16 [2560, 图像 token]）；编码后 window
  立即归还，handoff 保留到 prompt 最后一次调用之后。每次 prefill 调用以及 MTP drafter 的 cells 把
  handoff 中对应列 scatter 到 token embedding 上（stream expand 之前）。每次调用按 lane 的三轴 RoPE
  位置（`program/rope_positions`：图像 token 取 frontend 的网格位置，其后的 token 取 index + rope delta）
  做 interleaved MRoPE；文本 token 三轴相等，与一维 rotation 逐 bit 相同。Engine 的 Vision window 调用
  （`reserve_vision_window` 等）对该 Program 是 no-op：单 lane 时编码就在 prefill 单元内同步完成。

expert 输出与放置无关（`ops/offloaded_sparse_moe.h`），所以缓存状态只改变速度，不改变任何 bit。

## 3. 请求生命周期

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Materializing: 初次绑定
    Materializing --> Prefill
    Materializing --> Replay: 重新执行已接受历史
    Materializing --> DecodeReady: Snapshot 恢复
    Materializing --> ControlReady
    Prefill --> DecodeReady
    DecodeReady --> ControlReady
    ControlReady --> DecodeReady
    Replay --> Prefill
    Replay --> DecodeReady
    Replay --> ControlReady
    Prefill --> Pausing
    DecodeReady --> Pausing
    ControlReady --> Pausing
    Replay --> Pausing
    Pausing --> Paused
    Paused --> Materializing: 恢复绑定
    Prefill --> ModelFinished
    DecodeReady --> ModelFinished
    ControlReady --> ModelFinished
    ModelFinished --> [*]: 资源与输出结算
```

`Materializing` 包含 source lease、必要传输和 destination 安装；完整绑定采用后才暴露 SequenceHandle。
Capture 是 resident 请求上的暂时执行门，capture 未完成的请求不进入模型 unit。
`ModelFinished` 表示模型已经结束，Engine 仍持有 lane，直到 finish/release 和缓存索引更新完成。
取消与失败可以从相应稳定边界进入终态。

### 3.1 暂停与恢复

暂停由 Program 在已提交 GPU 边界完成，返回 owning `ResumeState`：

- Snapshot 保存可直接恢复的完整 State/KV coverage；
- Replay 保存继续请求所需的输入、accepted ledger、RNG 和 backend 控制状态，恢复时重新执行缺失历史。

Engine 保留同一个 request record、OutputSession、generation budget 和已发布结果。Replay 重建物理状态时
不重复发布历史输出，也不重新消费用户生成预算。Snapshot 是可回收的加速资源；撤销后该请求仍能 Replay。
恢复绑定取得“重建至旧 frontier + 首个真实新单元”的完整许可，Native 跨 chunk 保持实际预留。
同时最多一个请求处于这段受保护恢复中；真实新进展或终态结束许可，随后再尝试其他恢复。
这期间跳过可选 capture，其他已获许可的请求仍可执行。

### 3.2 Outstanding capacity

非零输出请求成功 submit 后占一个 outstanding 名额，暂停不归还该名额。释放同时要求：

```text
response_done       worker 已形成最终 result 或 error
consumer_released   wait 已结束，或 GenerationHandle 被放弃
```

两者可以任意先后，capacity 只释放一次。放弃句柄只设置 cancellation 和 `consumer_released`，
consumer thread 不调用 Program。

### 3.3 Continuation 与 session

Active continuation 是可写模型状态；checkpoint 为不可变的恢复点。完整 checkpoint 对齐 State、
Main KV、selected backend KV 及继续执行所需 metadata。一个私有 owner 可持有多个恢复点并共享 KV history。

Session key 提供 continuation 查找提示。每个请求拥有单调 `publication_order`；较早提交的请求晚结束时，
不会覆盖较新结果的 session binding。具体恢复点与共享发布规则由
[上下文缓存](resource-scheduling-and-context-cache.md)定义。

## 4. Worker、资源与执行

只有 Engine worker 修改请求运行状态、Scheduler、ResourceManager 和 Program。Ingress、consumer 与
transport 通过队列、原子 cancellation flag 和 response event 交互。

一个 worker cycle 先推进资源事务、capture 与终态并处理取消，在容量事件上尝试最老 paused 请求
的完整恢复。随后按恢复优先、原票号优先为 resident 逐行取得 unit 许可，用余量尝试 fresh admission，
再执行可运行的 control、decode 和一个 prefill/Replay chunk。Fresh admission 默认按 FIFO 票号并带
有限绕过；开启 `admission_affinity` 时，复用设备上已持有前缀的等待者可以先于队首尝试（见下）。
受保护恢复优先取得 chunk；其余 prefill 在 resident 间轮转，decode 批次使用实际 `B`。

Program 的 `reserve_units` 原子取得一个调用集合的 typed 增量需求；Engine 逐行调用，组成可运行
子集。一行缺资源不会阻止其他已许可行执行。普通 unit 结算释放未用 reservation 与 provisional
suffix；恢复许可保留未来重建及首新单元尚需的 reservation。压力可以回收 optional cache、撤销
paused Snapshot 或暂停年轻 resident，具体准入与公平性见核心缓存文档。

一次资源事务可以与不受影响的 resident 执行交错，但同一 sequence、source/destination lease、
block table 和 transfer buffer 的依赖由 Program 冻结。任意时刻只有一个上下文资源事务，任意 GPU unit
访问的 mapping 在完成前保持稳定。

Admission 检查由等待队列、容量释放、资源事务完成等事件启动有界扫描。普通 decode 前进本身不重启
失败的 admission 扫描。

缓存亲和超车（`EngineOptions::admission_affinity`，`--admission-affinity`，默认关闭）：有空 lane、
没有挂起的 admission 决定、队首在本 admission generation 尚未尝试且不在 hydration 或 sibling 等待中
时，Engine 询问队首及其后最多 8 个等待者是否“亲和”：其首选来源复用 token（`reused_tokens > 0`）、
来自可接管（`take_over`）或同 session（`session_hint`）的 checkpoint，且不需要 Host→Device 传输。
队首本身亲和即普通 FIFO；否则最老的亲和等待者先于队首尝试，前提是比它更老的每个等待者
`overtakes < 4`。只有成功 admission 才向每个被越过的等待者计 `overtakes += 1`；尝试失败则按普通
顺序继续。该额度与资源绕过额度相互独立：超车不消耗 `admission_bypasses`，绕过也不消耗
`overtakes`，任一障碍不限制另一方，因此一个等待者总共最多被越过 C + 4 次。亲和判断需要
`ensure_base_plan` 与一次 source 报价：选项开启时，每个 admission generation 最多为 9 个等待者
（队首及其后 8 个）提前生成 base plan 并报价，每个请求每个 generation 最多一次。缓存的答案可能
过期，因此被提前的等待者在决定时按重新报价的首选来源再判断一次；不再亲和时它回到普通扫描中自己
的位置，既不计超车，也不在此处作为绕过尝试。成功的超车计入 `admission_overtakes`
（`ninfer_admission_overtakes_total`）。

恢复失败不关闭 fresh admission；更老 resident 仍在时，paused 请求不会为试探恢复而盲目暂停年轻
borrower。普通 active 请求不预留整个剩余生成长度。

## 5. 提交与发布

### 5.1 上下文事务

Bind、Capture、Demote、Pause 使用同一事务驱动：

```text
选择操作与 source
  -> Program 取得 destination reservation 和 source lease
  -> 分步传输与完成检查
  -> 发布完整物理结果
  -> Engine / ResourceManager 采用结果
```

Program 持有事务期间的物理所有权，返回新 sequence、恢复点、已退役 checkpoint、暂停状态和 transfer
观测。Source 在所需数据复制与验证完成前有效；abort 清理预留和传输，不发布不完整 destination。
已安全完成的回收或降级可以保留，结果必须与最终实际占用一致。

### 5.2 模型 unit 事务

Prefill finalization、decode 和 control 可以产生 move-only `PendingBatch`，包含冻结的 sequence
membership、provisional token、每行 produced extent 和 accepted-prefix 执行 metadata。
Engine 使用 Frontend preview 形成每行 decision，再一次性 `Program::commit` 或 `abort_pending`。
Program 提交或回滚对应 Main/backend KV、recurrent state、RNG 和 speculative state。

非取消行满足：

```text
1 <= accepted_tokens <= produced_tokens
nonterminal -> accepted_tokens == produced_tokens
terminal    -> accepted_tokens 可以是 produced prefix
```

取消行使用零 accepted token。整个 PendingBatch 必须被消费，不能逐行遗弃未决状态。

### 5.3 输出顺序

```text
Frontend preview
  -> Program 提交 accepted model state 与 prefix execution provenance
  -> generation budget 与调度记账
  -> OutputSession 提交 preview
  -> 发布输出事件
```

Frontend 的 boundary metadata 只描述 accepted span 内的相对位置；Engine 验证范围并随 row 搬运。
Program 根据 base frontier 转为绝对位置，与 accepted token、State/KV 和 prefix digest 原子提交。
Program commit 失败时，OutputSession preview 也不提交。

Forced control 使用同一提交机制，token 由 Frontend 提供，不调用 sampler 或推进 sampling RNG。
初次 admission 确立后，在任何输出 delta 前发布一次 `GenerationStart`；抢占恢复不重复发布它。
最终 response 等待 terminal 资源及缓存 owner 结算完成。

## 6. 结束、取消与失败

成功结束时，Program 将可保留 continuation 交给 ResourceManager，或释放 sequence；ResourceManager
更新私有 owner、共享索引和 session，然后 Engine 释放 lane、完成 response。

取消在 worker 边界生效：Waiting 直接结束；绑定或传输中的请求先结算/中止事务；resident 请求在
GPU unit 稳定后 abort；paused 请求释放 ResumeState 及相关 owner。取消不改写 in-flight mapping，
已提交输出不回退。

Queue timeout、overload、输入超限和 request 无法表示属于请求级拒绝。Handle generation/owner
错误、PendingBatch membership 错误、物理 mutation 无法稳定 commit/abort，以及完整性或 adoption
不变量损坏会使 Engine 失败。Cleanup 先结束未决上下文和模型事务，再释放 resident/paused 资源与
缓存，最后完成全部 response。内部状态损坏不能解释成 cache miss。

### Worker 失败恢复（本 fork）

上述 Engine-wide failure（锁存）只在无法证明干净状态时发生。Worker 捕获的 host 侧异常（不变量、
容量或 unit 的 host 簿记错误；`CUDA_CHECK` 失败直接终止进程，不会到达这里）按以下顺序处理，实现在
`runtime/engine/engine_core.h`，策略在 `runtime/engine/worker_recovery.h`：

1. **Admission 局部失败**：为某个 Waiting 或 paused 请求做 admission（规划、选源、预留、开始 binding）
   时抛出、且此次 admission 尚未触及任何 resident lane（`pause_resident` 会清除该归属）时，异常只属于该请求：
   经 Program 自身的取消路径（`poll_context` + 已置位的 cancellation）中止它可能已开始的 Bind 或无主的
   Demote，释放它在 ResourceManager 中的 source 与 continuation，只以该异常完成这一个请求。不影响其他
   请求，不计入恢复次数与连续失败计数，经 `EngineFaultEvent::contained` 报告。
2. **Device 检查**：先以不终止进程的方式排空 device（`DeviceContext::synchronize_status`）。sticky CUDA
   错误说明 context 已不可用，任何清理都无法验证，直接锁存（不消耗也不推进连续失败计数）。
3. **连续失败**：第三次连续失败（其间没有未取消的请求发布成功结果，且相邻两次间隔都小于 30 秒，见
   `RecoveryStreak`）锁存。间隔不少于 30 秒的失败各自独立恢复。
4. **恢复**：以该异常完成正在运行的 lane（含 pausing/capturing 的请求）与 materializing 请求；Program
   `fail_all_cleanup` 结束未决上下文事务、PendingBatch 与所有 lane；失败请求释放各自的 source 与
   continuation owner。Waiting 队列保留；paused 请求保留位置，但释放 snapshot 与 continuation 点，
   之后经 replay 恢复。整个 context cache（owner、shared prefix、等待中的 source）清空，于是不再有任何
   可选状态能掩盖泄漏：Program 的 `physical_usage()`（Device State slot、Main/Backend KV 页（含预留）、
   Host State slot、Host KV 字节、Host context 字节）必须与 Engine 启动完成时记录的静止基线完全相等，且
   没有打开的上下文事务；清理出错或不等即锁存。成功后 `RuntimeStats::engine_recoveries` 加一。

每次失败（局部、恢复或锁存）经 `EngineOptions::fault_listener` 以 `EngineFaultEvent`（异常文本、执行单元、
受影响请求与 lane、连续失败计数、锁存原因）报告；锁存时先使 `is_available()` 为 false 再通知，`ninfer-serve`
记录 FATAL 并在宽限期后以状态 3 退出（`--no-exit-on-engine-failure` 时保持 503）。
`runtime/engine/worker_fault.h` 是验证接缝：`arm_worker_failures`（prefill unit 执行后抛出）、
`arm_decode_failures`（decode 执行后、commit 前抛出）、`arm_planning_failures`（admission 规划抛出）、
`arm_device_faults`（让 device 检查报告故障）。

## 7. 物理执行与 CUDA Graph

Startup planner 根据与执行同源的逐层 Parameters、Use 和设备容量建立 State/KV、workspace 与
Graph 资源。顺序互斥 scratch 取峰值，跨阶段存活的数据保留到最后消费者：Vision handoff 保留至
Text/所选 MTP 消费结束，speculative features 和 verify records 保留至提交边界。

Growing KV 使用共享 typed paged pools，物理页与逻辑 token frontier 分离。所有预留、mapping 更新、
COW 和 replica publication 在 GPU 稳定边界完成。消费者只拿 non-owning typed views。

CUDA Graph 按合法 exact-`B` topology 建立，page ID、请求身份、state selectors 是输入而非 graph key。
Op 拥有声明执行范围内的 Graph 更新兼容性，Program 在启动时捕获并验证同类更新。
Speculative unit 使用 Forward、Finish 两段 Graph，CPU 在两段之间准备约束 mask，并可与 target
forward 重叠；两段共享同一个资源预留和提交边界。
每个 speculative round family（proposal kind 与 `verify_drafts`）各自捕获 Forward/Finish Graph；
Qwen3.5 的 MTP 仅在单路时支持 `--ngram-draft-tokens 15`。复制轮验证 K=15 个候选，
下一轮仍由 MTP 提议 P 个候选。`verification_view(K, P)` 分别按 K+1 和 P 切分验证与提议缓冲区。
下文的双路复制策略只适用于 DFlash2。

MTP 的 `--mtp-batch-drafts` 按 batch 宽度选择每轮的 drafts：每个用到的窗口一个 neural family，只在映射到它的
batch 宽度上捕获；窗口为 0 的宽度走 ordinary step，随后让 MTP head 处理采样出的 token
（`mtp_plain_decode_batch`），使它的 cache 保持完整，提交走 ordinary pending。
round frame、ReplaySSM records、grammar mask staging 和 DFlash pending features 按最宽 family
分配，每轮以自身宽度的 dense view 使用，提交按该轮记录的 `verify_drafts` 索引 egress。DFlash2 有
draft window 宽度的 neural family，`--ngram-draft-tokens` 时再加一个 copy family：batch 1 的 copy
round 不运行 drafter（仍做 context catch-up），由 `speculative_overlay_copy_proposals` 把请求自身的
n-gram copy 写成 one-hot sparse law 交给同一个 sparse verifier。batch 2 的 copy round 仍以 draft
window 运行 drafter，把它的 drafts/candidates/q 从 K 宽的 dense view 摊到 copy 宽度 frame 的前 K
列，再只覆盖有 copy 的行；没有 copy 的行按 K 验证。copy round 让同 batch 的每一行都付 copy 宽度，
因此 batch 2 只在最长 copy 至少 12 个 draft、且每个没有 copy 的行都付得起加宽时才走 copy round：
每个请求在 `RequestControl` 中持有 `NgramPartnerBalance`（以两路 neural round 的千分之一计，每个
两路轮次 +30，被加宽一次 -470，自己 copy 的轮次按 committed/(K+1) - 1.47 记账），只由已提交轮次
改变。上述常数只在 draft window K = 7 测过，所以只有 K = 7 时 batch 2 才走 copy round
（`copy_round_batch_limit`）；其他 K 下 batch 2 跑 neural round，copy family 只捕获 batch 1。
batch 3 及以上不走（K = 7 时 copy family 也只捕获 batch 1、2）。每轮 context catch-up 以本 family 的宽度追加上一轮的 target features；上一轮
是更宽的 copy round 时，在 neural round 之前先 eager 追加。是否走 copy round 只取决于已提交
ledger 和已提交轮次（连续 copy miss 会提高请求所需的匹配长度），与输出预算无关，所以预算截断的末轮
与不截断时算术相同。
长度档位限制资源范围；Program 不复制 Attention Op 私有 kernel 的分派边界。

本 fork 的多 GPU layer pipeline（`--devices A,B,...`，Linux；每个 stage 整层拥有权重、KV plane、GDN
state 与 workspace，embedding、head、round state 与 sampling 留在 rank 0，设计见
[pipeline-parallel-plan.md](pipeline-parallel-plan.md)）运行在本文描述的上下文引擎上。一个 page id
在所有 rank 上指向同一 page group，因此 ResourceManager、Scheduler 与 PrefixIndex 不感知 stage；
Program 用 `RankStreams` 把 block table 发布、StateImage shard 复制与 context transaction 的每份拷贝放到
持有该内存的 rank 的 stream 上，并用 `RankFenceSet` 按 rank 设 fence。Prompt graft 的 KV/state 在启动时安装到每个 rank 的
plane 与 shard；Vision overlay 的 KV loan 只解除 rank 0 plane 的 granule 映射，借出的 page id 在所有 rank
上同时不可用。

需要注入 KV 的 prompt graft（`direct_kv`、`softprompt_kv`）由 `Program::install_external_checkpoint` 在启动时安装为永久租约的 SharedPrefix checkpoint，其身份是 graft 的占位 token；ResourceManager 将其登记为 pinned shared 条目，victims、reclaim、erase 与 `release_all` 都不会选中它。EngineCore 的 `restore_external_sources()` 在构造和清空缓存后重新登记（必要时重新安装），worker 恢复在重建空闲物理基线后也应调用它。请求的 `external_prefix_tokens` 要求来源至少覆盖 graft，因此占位 token 永远不会被 prefill。

本 fork 的 Vision overlay residency（`--vision-residency overlay`）：Vision tower 常驻 pinned host，
每个媒体项在一个有界 window 中编码，window 从空闲 Main KV page 借用设备内存（VMM granule 重映射，
`core/evictable_kv_pool`、`core/kv_loan.h`），不足时退回 evict-ranked 文本权重尾部（独占）。
Program 同时只持有一个 window（`execution/vision_overlay`）。Engine 在一轮所有必需 unit permit
预留之后，为获得 Prefill permit 的 lane 调用 `Program::reserve_vision_window`：若其下一 chunk 需要
尚未编码的媒体项，便借页并在 Vision stream 上提前开始编码；页不足时只通过 ResourceManager 回收
可选缓存内容，绝不撤销暂停请求的 snapshot 或暂停其他 lane。编码未完成时 `vision_pending` 使该 lane
让出 prefill 轮次。任何 Main KV shortage 在回收或抢占之前先调用 `drain_vision_window` 等待编码结束
并归还页；每轮开始时 `poll_vision` 归还已完成 window 的页。借出的页计入 `physical_usage` 的占用。

Source 排序使用硬件与实际绑定对应的传输成本、prefill 成本；缺省值用于没有匹配测量的配置。
实际 reservation 和 stores 决定物理可行性。

Serve warmup 使用公共 Engine，但关闭请求级 context cache；结束后不留下可供外部请求命中的
continuation 或 checkpoint。

## 8. 核心不变量与实现位置

1. Engine worker 是请求运行状态和物理 mutation 的唯一执行者。
2. Scheduler 决定顺序，ResourceManager 决定逻辑保留，Program 决定物理可行性与状态操作。
3. Unit 执行前取得完整许可；恢复许可跨 chunk 保留至真实新进展，执行中的资源和 mappings 稳定。
4. Checkpoint 必须对应同一次实际执行的完整 State/KV coverage。
5. 暂停保留请求语义和已发布输出，恢复不重复输出与生成记账。
6. PendingBatch 完整消费后才能发布对应输出；终态结算前请求保有资源所有权。
7. 每个请求、资源事务和模型事务均有唯一终态。

| 职责 | 主要位置 |
|---|---|
| 公共 Engine facade | `include/ninfer/engine.h`, `src/runtime/engine/engine.cpp` |
| 请求生命周期、调度与观测 | `src/runtime/engine/engine_core.h`, `request_record.h`, `scheduler.h`, `engine_metrics.inl` |
| 实例构造 | `src/runtime/engine/model_instance.*` |
| 缓存 owner、索引与成本 | `src/runtime/engine/context_cache/` |
| 公共请求、执行与资源合同 | `src/runtime/contract/` |
| 模型 config、绑定与只读数据 | `src/models/qwen3_5/config.*`, `load/`, `model.*` |
| 原生参数与固定模型调用 | `src/models/qwen3_5/execution/` |
| Program 规划、存储、上下文及模型事务 | `src/models/qwen3_5/program/` |
| Frontend 与模型状态布局 | `src/models/qwen3_5/frontend/`, `state/` |
| Tensor、arenas、graphs、物理 KV 与 raw transfers | `src/core/` |
| 通用 artifact framing 与 materialization | `src/artifact/` |
| 闭合计算与状态转移 Ops | `src/ops/`, `include/ninfer/ops/` |
| 输入转换、media acquisition 与 HTTP Gateway | `src/product/`, `src/media/decode/`, `src/serve/` |
| Converter 与 Python 容器工具 | `tools/convert/`, `tools/artifact/` |

公共 C++ 接口服务仓库内应用；NInfer 不安装或导出 C++ SDK。V3 `.ninfer` 是唯一 C++ 产品 artifact，
CLI、server 和 inference benchmark 均通过公共 Engine，converter 不提供 Python model-inference 路径。
