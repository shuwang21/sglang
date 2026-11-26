# gpt-oss forward 走读：training-free loop 是怎么接上去的

分支 `shuwang/training-free-loop`（feature commit `4a19abef02`，基于 upstream `512127045d`）。
配置示例：`--training-free-loop '{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full"}'`，TP=1。

下文的路径都相对于仓库根目录；行号对应上面这个 commit。

**记号**

- **R** = `forward_batch.residual_stream.residual`：已经加好的 residual。
- **P** = `forward_batch.residual_stream.pending`：上一个模块刚算出、还没加进 R 的输出 Δ。
- **k=1**：模型本来就有的那一遍；**k≥2**：loop 多跑的几遍。
- **g**：窗口 `L_end-1 ∘ … ∘ L_start`。公式（式 16）为 `x₁ = β·g(x₀) + (1−β)·F^K(x₀)`，其中 `F(x) = x + (g(x) − x)/K`。

---

## 1. 启动：从 launch_server 到挂上 hook

```mermaid
flowchart TD
  subgraph main["主进程"]
    A["run_server<br/>launch_server.py:17"] --> B["launch_server<br/>srt/entrypoints/http_server.py:3290<br/>HTTP server、tokenizer"]
    B --> C["Engine._launch_subprocesses<br/>srt/entrypoints/engine.py:1195"]
    C --> D["_launch_scheduler_processes<br/>engine.py:899<br/>每个 TP rank 一个 mp.Process"]
  end
  subgraph sched["Scheduler 子进程（每张 GPU 一个）"]
    E["run_scheduler_process<br/>srt/managers/scheduler.py:7205<br/>Scheduler(...) 在 :7260"] --> F["Scheduler.init_model_worker<br/>scheduler.py:1203"]
    F --> G["init_tp_model_worker<br/>scheduler.py:1093<br/>TpModelWorker(...)"]
    G --> H["TpModelWorker._init_model_runner<br/>srt/managers/tp_worker.py:487<br/>ModelRunner(...)"]
    H --> I["ModelRunner.initialize<br/>model_runner.py:739（frozen 文件，未改）"]
    I --> J["ModelRunner.load_model<br/>model_runner.py:1362"]
    J --> K["load_model_with_memory_saver<br/>model_runner_components/load_model_utils.py:356"]
    K --> L["loader.load_model<br/>model_loader/loader.py<br/>构造 GptOssForCausalLM、加载权重"]
    L --> M["install_training_free_loop(model, cfg)<br/>load_model_utils.py:462<br/>只对 target model，draft 不挂<br/>先做安装检查（§9.6）"]:::new
    M --> N["注册 module hook<br/>srt/models/training_free_loop.py<br/>GptOssModel.forward 包一层：begin / end<br/>layers[12]: pre，layers[14]: post<br/>layers[13–14]: inner pre"]:::new
    N --> O["回到 ModelRunner：分配 KV pool、capture CUDA graph<br/>然后开始处理请求"]
  end
  D --> E
  classDef new fill:#fde8e0,stroke:#c0502a
```

红色两个框是我们加的。`install_training_free_loop` 在所有 `__init__` 和 `load_weights` 都完成之后才运行。它先做检查，然后只是往 `GptOssModel` 和窗口各层的 hook 字典里放进函数。
它在 CUDA graph capture **之前**运行，所以 decode graph 会把 loop 录进去（见 §9）。

---

## 2. 模块结构：谁拥有谁

```
GptOssForCausalLM            整个模型：token → 下一个 token 的 logits           srt/models/gpt_oss.py:750
├── model: GptOssModel       Transformer 主体：token → 最后一层的 hidden         gpt_oss.py:647
│   ├── embed_tokens         token id → 向量
│   ├── layers[0..23]: GptOssDecoderLayer   24 个独立对象，各自持有权重      gpt_oss.py:524
│   │   ├── self_attn: GptOssAttention      token 之间交换信息             gpt_oss.py:373
│   │   └── mlp: GptOssSparseMoeBlock       每个 token 单独计算（MoE）       gpt_oss.py:200
│   └── norm                 最后一个 RMSNorm
├── lm_head                  hidden → 词表大小的 logits
└── logits_processor
```

### 2.1 构造（`__init__`）和调用（`__call__`）

| 写法 | 括号前是 | Python 实际调用 | 什么时候发生 |
|---|---|---|---|
| `GptOssSparseMoeBlock(...)` | **类** | `__new__` → `__init__` | 加载模型时，每层一次 |
| `self.mlp(...)` | **对象** | `nn.Module.__call__` → `forward` | 每次 forward 都会 |

```
启动阶段（一次）：  GptOssForCausalLM(...) → GptOssModel(...) → 24 × GptOssDecoderLayer(...) → GptOssAttention(...) / GptOssSparseMoeBlock(...)
                    全部是 __init__：搭建结构、分配权重、声明 boundary
运行阶段（每批）：  model.forward → self.model(...) → self.layers[i](...) → self.self_attn(...) / self.mlp(...)
                    全部是 __call__ → forward：真正的计算
```

### 2.2 24 层是在哪里构造出来的

`GptOssModel.__init__` 调用 `make_pp_layers(24, lambda idx, prefix: GptOssDecoderLayer(...))`，最终进入 `make_layers`（`srt/layers/utils/layer_list.py:31`）：

```python
def build(stack, idx):
    layer = layer_fn(idx=idx, prefix=add_prefix(idx, prefix))   # :81，调用 lambda
    return layer

with layer_stack(...) as stack:                                 # :87
    modules = torch.nn.ModuleList(
        [PPMissingLayer(...) for _ in range(start_layer)]
        + get_offloader().wrap_modules(
            (build(stack, idx) for idx in range(start_layer, end_layer)),   # :95，循环在这个生成器里
        )
        + [PPMissingLayer(...) for _ in range(end_layer, num_hidden_layers)]
    )
```

默认 offloader 的 `wrap_modules` 就是 `list(generator)`，展开时依次调用 `build(stack, 0..23)`。之所以绕这一圈，是为了统一处理三件事：

1. PP 切分：不属于本卡的层用 `PPMissingLayer` 占位。
2. offloader 可以一边构造一边决定权重放在哪里。
3. `layer_stack` 收集每层 `append_stages` 声明的 boundary，退出 `with` 时统一选定每个 boundary 的 prepare / finish 路径。

---

## 3. 运行时调用栈

```
ModelRunner …
└─ mr.model.forward(input_ids, positions, forward_batch)       model_executor/runner/eager_runner.py:245 / base_runner.py:821
   ▼                                                            （这里直接调用 .forward，不经过 __call__）
GptOssForCausalLM.forward                                       gpt_oss.py:796
│   hidden = self.model(input_ids, positions, forward_batch)    → __call__ → GptOssModel.forward（实例上的包装：begin → 原 forward → end）
▼
GptOssModel.forward                                             gpt_oss.py:693
│   hidden = self.embed_tokens(input_ids)
│   residual_batch.start(forward_batch)                         # R=∅，P=∅
│   for i in range(0, 24):
│       hidden = self.layers[i](positions, hidden, forward_batch, capture_output=...)
│                └─ nn.Module.__call__ → [pre-hook] → GptOssDecoderLayer.forward → [post-hook]
│   hidden = residual_batch.complete_output(hidden, forward_batch)
│   hidden = residual_batch.final_norm(hidden, forward_batch, self.norm)
▼
GptOssForCausalLM.forward 继续
    return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
```

这段 for 循环是 eager 执行：每调用一个模块，就当场向 CUDA stream 发出 kernel。Python 不等 GPU 算完就继续往下走，所以看起来像"先排好计划"，但每个 kernel 的参数在发出时就已经确定了。真正"先定计划"的部分在 `__init__` 里（`layer_stack` 绑定路径）。

### 3.1 `nn.Module.__call__` 怎么调用 hook

torch 2.14，`torch/nn/modules/module.py`，下面是精简版：

```python
__call__ = _wrapped_call_impl

def _call_impl(self, *args, **kwargs):
    if not (self._forward_hooks or self._forward_pre_hooks or ...):   # ① 没有 hook：直接调 forward
        return self.forward(*args, **kwargs)
    for hook_id, hook in self._forward_pre_hooks.items():             # ② pre-hook
        r = hook(self, args, kwargs)        # with_kwargs=True 时
        if r is not None: args, kwargs = r  # 返回 None 表示参数不改
    result = self.forward(*args, **kwargs)                            # ③ 计算
    for hook_id, hook in self._forward_hooks.items():                 # ④ post-hook
        r = hook(self, args, kwargs, result)
        if r is not None: result = r        # 返回值不是 None 时，替换输出
    return result
```

注册代码（`srt/models/training_free_loop.py:490-526`）：

```python
base_forward = base_model.forward              # base model 不挂 hook，而是在实例上包一层 forward
@functools.wraps(base_forward)
def forward(*args, **kwargs):
    loop.begin(args, kwargs)
    output = None
    try:
        output = base_forward(*args, **kwargs)
    finally:
        loop.end(output)                       # 抛异常时 output 为 None，只清理状态
    return output
base_model.forward = forward
for layer_ids in config.windows():           # 每个窗口的层下标，是 range
    window = _Window(loop=loop, layer_ids=layer_ids,
                     hands_off_to_pp=<layers[layer_ids.stop] 是 PPMissingLayer>)
    loop.windows.append(window)
    layers[layer_ids.start].register_forward_pre_hook(window.pre_hook, with_kwargs=True)
    layers[layer_ids.stop - 1].register_forward_hook(window.post_hook, with_kwargs=True)
    if config.mode == "block":                # layer 模式每个窗口只有一层
        for i in layer_ids[1:]:
            layers[i].register_forward_pre_hook(window.inner_pre_hook, with_kwargs=True)
```

`base_model` 是持有 `layers` 的那个模块，对 gpt-oss 来说就是 `GptOssModel`。这是 HF 的叫法：ForCausalLM = base model + head。VLM 里指的是语言模型的 base model。

| mode | `windows()` | pre-hook | post-hook | inner pre-hook |
|---|---|---|---|---|
| block | `[range(12,15)]` | 12 | 14 | 13、14 |
| layer | `[range(12,13), range(13,14), range(14,15)]` | 12、13、14 | 12、13、14 | 无 |

各个 hook 的作用：

| hook | 位置 | 作用 |
|---|---|---|
| `begin` | `GptOssModel.forward` 的包装，进入时（`:328`） | 清空所有窗口的状态，记录这次 forward 是否应该循环（`expected`） |
| `pre_hook` | 窗口首层（`:232`） | 确认当前在 base model 的 forward 里（`check_in_forward`）；做 `should_loop`；取 `x₀` |
| `inner_pre_hook` | block 窗口的后续各层（`:248`） | 检查这一层收到的参数和窗口首层相同 |
| `post_hook` | 窗口末层（`:267`） | 跑 k=2..K；按 `cache_strategy` 决定要不要再跑一遍窗口重写 cache 里的 K/V（first / last 重写，last_iteration 和 decode 下的 decode_last_iteration 不重写）；返回 `set_written(x)`（窗口后面是别的 PP rank 时，改为交出 R = x、P = 0 的普通 stream），把窗口标记为 `done` |
| `end` | `GptOssModel.forward` 的包装，退出时（`:335`），放在 `finally` 里 | 如果 `expected` 为真但有窗口没跑完，就报错；无论如何都清空状态 |

需要注意三点：

- `run_extra` 里调用层用的也是 `self.layers[i](...)`，hook 会重入。`extra_iteration` 标志让重入的 hook 直接返回 `None`，防止递归。
- **base model 为什么不用 module hook：** module hook 只在 `__call__` 时触发。eager 路径里 `GptOssModel` 是被 `self.model(...)` 调用的，会经过 `__call__`；但 breakable prefill CUDA graph 的 runner 直接调用 `layer_model.forward(...)`（`prefill_cuda_graph_runner.py:992`），module hook 不会触发。最早的版本因此在 graph capture 时报错。实例属性 `forward` 两条路都会经过：`__call__` 内部调用的也是 `self.forward`。
- forward 抛异常时，`finally` 里的 `end` 也会执行，这时 `output` 为 None，`end` 只清理状态、不做检查。

---

## 4. Residual stream：R 和 P

```mermaid
flowchart LR
  x0((x₀)) --> n1[norm] --> A1[Attn] --> p1((+)) ; x0 --> p1
  p1 -->|x₁ = x₀ + Δ₁| n2[norm] --> M1[MLP] --> p2((+)) ; p1 --> p2
  p2 -->|x₂| n3[norm] --> A2[Attn] --> p3((+)) ; p2 --> p3
  p3 -->|x₃| n4[norm] --> M2[MLP] --> p4((+)) ; p3 --> p4
  p4 --> x4((x₄))
```

每个模块只读取 residual stream、往里加一个 Δ，不会覆盖它。sglang 把"加 Δ"这一步推迟到**下一个模块的开头**：
先存成 R（已经加好的部分）加 P（还没加的 Δ，可能还欠一次 all-reduce），等下一个 `prepare` 时，用一个 fused kernel 同时完成 all-reduce、add 和 norm。

```
任意两个模块之间：  完整的 stream = R + P              （snapshot 返回的就是这个值）
```

### 4.1 R 和 P 怎么传

| 参数 | 内容 | 每层之间是否变化 |
|---|---|---|
| `positions` | token 位置，给 RoPE 用 | 不变 |
| `hidden_states` | 上一层的返回值，即 **P**，或者指向 P 的 `OwedOutput` 句柄 | 每层都换 |
| `forward_batch` | batch 的元数据（`forward_mode`、`out_cache_loc`、`seq_lens` …），以及 `residual_stream` | 对象不变，`residual_stream` 每层都在变 |

R 只存在于 `forward_batch.residual_stream` 里。P 在两处都有：`stream.pending` 里一份，显式传的 `hidden_states` 一份。显式传的这一份相当于一张"收据"：
每次 `prepare` 开头都会调用 `stream.check(hidden)`（`srt/layers/layer_boundary/residual/stream.py:177`）。如果有人在两层之间偷偷改了 `hidden_states`，这里会直接 raise。所以 hook 必须返回 `set_written(x)`，不能直接返回 `x`。

生命周期：

```
GptOssModel.forward 开头   start(fb)          → fb.residual_stream = ResidualStream()   （R=∅，P=∅）
第 0 层 attn prepare       R = embedding（enters_stack 分支）
每层 4 次 prepare/finish   R/P 交替更新（见 §5）
complete_output            把 P 欠的工作补完
final_norm                 R+P → norm，然后 clear(fb) → fb.residual_stream = None
```

---

## 5. 一层：`GptOssDecoderLayer.forward`（gpt_oss.py:620）

```python
h = self.attn_boundary.prepare(h, fb, capture=capture_output)   # A
if h.shape[0] != 0:
    h = self.self_attn(positions=positions, hidden_states=h, forward_batch=fb)   # B
h = self.attn_boundary.finish(h, fb)                            # C
h = self.ffn_boundary.prepare(h, fb)                            # D
h = self.mlp(h, fb)                                             # E
h = self.ffn_boundary.finish(h, fb)                             # F
```

两个 boundary 在 `__init__` 里由 `append_stages((attn, self.input_layernorm), (ffn, self.post_attention_layernorm))` 创建。norm 由 boundary 负责，所以 forward 里看不到 norm 调用。

```mermaid
flowchart TD
  A["A attn_boundary.prepare<br/>补完求和 → 加到 R → norm"] -->|"R ← R+P，P=∅"| B["B self_attn<br/>算 Q/K/V，写 KV cache"]
  B --> C["C attn_boundary.finish<br/>record(Δ_attn)"]
  C -->|"P ← Δ_attn（TP>1 时可能欠 all-reduce）"| D["D ffn_boundary.prepare<br/>补完求和 → 加到 R → norm"]
  D -->|"R ← R+P，P=∅"| E["E mlp（MoE）<br/>router → top-4 → experts"]
  E --> F["F ffn_boundary.finish<br/>record(Δ_mlp)"]
  F -->|"P ← Δ_mlp，留给下一层的 A"| next["下一层"]
  classDef new fill:#fde8e0,stroke:#c0502a
```

进入第 i 层时 R = x，P = Δ_mlp⁽ⁱ⁻¹⁾：

| 行 | 做了什么 | 之后 R | 之后 P | 返回值 |
|---|---|---|---|---|
| A | 用一个 kernel 完成 R += P 和 norm | x + Δ_mlp⁽ⁱ⁻¹⁾ =: r | ∅ | norm(r) |
| B | qkv → RoPE → attention → o_proj | r | ∅ | Δ_attn |
| C | `stream.record(Δ_attn, PLAIN_ADD)` | r | Δ_attn | Δ_attn |
| D | 和 A 一样 | r + Δ_attn =: r′ | ∅ | norm(r′) |
| E | router → topk → experts | r′ | ∅ | Δ_mlp |
| F | 登记 Δ_mlp | r′ | Δ_mlp | Δ_mlp 或 `OwedOutput` |

`h.shape[0] == 0` 时（DP attention 下的 IDLE），attention 会跳过，但 `self.mlp` 仍然要调用：EP 的 collective 通信需要每个 rank 都参与。

### 5.1 prepare 的内部，以及 R += P 的真实实现

```
stage.prepare                                         srt/layers/layer_boundary/stage.py:171
└─ _prepare_attention / _prepare_input
   ├─ stream.input(hidden)       → (P.for_boundary(), R)
   ├─ entry.prepare(...)         → _update_read          layer_boundary/prepare.py:419
   │   ├─ R 为空（已经写好的 stream）：read.read(hidden, norm)     → norm(x)，只做 norm
   │   └─ 否则：NormReadout.update_and_read                       residual/add_norm.py:411
   │         └─ norm(hidden_states, residual)                      # RMSNorm 的双参数形式
   └─ stream.write(residual)     # R = 新 residual，P 释放并置空
```

`norm(P, R)` 在 CUDA 上最终调用 `RMSNorm.forward_cuda`（`srt/layers/layernorm.py:542`）→ `fused_add_rmsnorm(x, residual, weight, eps)`。**这个 kernel 原地改写两个输入**：

```
residual ← x + residual                 # R += P，写回 R 原来的存储
x        ← rmsnorm(residual) · weight   # 写回 P 原来的存储
```

`forward_native`（layernorm.py:960）是同样语义的非原地版本，中间结果用 FP32 累加。TP>1 时，同一个位置会换成 `_tp_sum_with_residual_read` 这类路径，把 all-reduce、add、norm 合成一个 kernel。forward 代码本身不用改。

> 原地改写是 §10 里 bug ① 的根源：`set_written(x)` 让 R 就是 x 这个对象，后面的 prepare 会改写 x。

---

## 6. Attention：`GptOssAttention`（gpt_oss.py:470–522）

```python
def forward_prepare(self, positions, hidden_states, forward_batch):
    qkv, _ = self.qkv_proj(hidden_states)                                  # ① [N,2880] → [N,5120]
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1) #   Q 64 头×64，KV 各 8 头×64（GQA）
    extra_args = {"fused_set_kv_buffer_arg":
        create_fused_set_kv_buffer_arg(value=v, layer=self.attn, forward_batch=forward_batch)
        if enable_fused_set_kv_buffer(forward_batch) else None}            # ② 能否把写 KV 合进 RoPE
    q, k = self.rotary_emb(positions, q, k, **extra_args)                  # ③ RoPE（可能同时写 KV）
    return None, forward_batch, (q, k, v, forward_batch)

def forward_core(self, intermediate_state):
    attn_output = self.attn(*inner_state, sinks=self.sinks,
                            save_kv_cache=not enable_fused_set_kv_buffer(forward_batch))  # ④ RadixAttention
    output, _ = self.o_proj(attn_output)                                   # ⑤ → Δ_attn（reduce_results=False）
    return output
```

- `sinks`：每个 head 有一个可学习的标量，作为"虚拟 token"参与 softmax 分母。
- `layer_type`：sliding 层（窗口 128）和 full 层交替出现。
- ⑤ 的 `reduce_results=False`：TP>1 时把 all-reduce 推迟到下一个 prepare，这就是 C 里 `DeclaredSum` 欠条的来源。

### 6.1 KV 写入的两条路径

```
路径 A（fused）：enable_fused_set_kv_buffer(fb) == True
    ③ rotary_emb 在 RoPE kernel 里顺带写 cache[out_cache_loc]
    ④ self.attn(..., save_kv_cache=False)
路径 B（backend 写）：enable_fused_set_kv_buffer(fb) == False
    ④ self.attn(..., save_kv_cache=True) → attn_backend.forward_extend / forward_decode → set_kv_buffer
```

两条路径互斥：`save_kv_cache = not enable_fused_set_kv_buffer(fb)`（`gpt_oss.py:505`），每个新 token 每层只写一次。在 CUDA 上，路径 A 要求 KV pool 没有 sliding-window 子池（`utils.py:328`）。gpt-oss 默认启用 hybrid SWA pool，所以**实际走的是路径 B**。

写入位置是 `forward_batch.out_cache_loc`（`KVWriteLoc.for_layer`，`mem_cache/memory_pool.py:1818`），也就是 scheduler 在 forward 之前给新 token 分好的 slot；sliding 层另外写 SWA 子池（`swa_out_cache_loc`）。k=1 和 k≥2 共用同一个 `forward_batch`，所以每一遍都写到同一批 slot，后写的覆盖先写的，不多占 slot。

loop 不改这两条路径。早期版本加过一个 `ForwardBatch.skip_kv_cache_write` 开关，让 prefill 的 k≥2 不写 KV（`kv_mode=skip_write`），在两条路径上各拦一次。它和论文不一致（见 §6.2），已经删掉。

### 6.2 发现：prefill 阶段 k≥2 在 fa3 上读到的是 k=1 的 K/V

FA3 的 `forward_extend`（`srt/layers/attention/flashattention_backend.py:1739` 写入，约 2146 行读取）先把本 chunk 的 k/v 写进 cache，再用 `flash_attn_with_kvcache` 从 paged cache 读出前缀和本 chunk 的全部 K/V。

```
k=1:   写入 K₁/V₁ → 读 cache → Q₁·K₁       正确
k≥2:   跳过写入   → 读 cache → Q_k·K₁      新的 Q 查旧的 K/V，和论文不同（早期 skip_write 的行为）
```

- **受影响**：fa3，以及 flashinfer 的非 ragged 路径（同样先写后读）。
- **不受影响**：triton extend、flashinfer ragged，它们直接使用这一遍的 k/v。triton 还需要逐行确认。
- **修法（已实现）**：k≥2 照常写，所以每一遍读到的都是自己的 K/V，所有 backend 一致；更新完成后，再把窗口跑一遍、写入 cache 最终保留的值（论文的 stash pass）：
  - `cache_strategy=first`（默认）：从窗口输入 x₀ 重跑，cache 保留 k=1 的 K/V。
  - `cache_strategy=last`：从窗口输出 x 重跑，cache 保留 loop 之后状态对应的 K/V。

  这里的 x 是 anchor 之后、交给下一层的值。论文算法 4 的 decode 循环里没有 anchor，所以 LAST 用 anchor 之前还是之后的值，论文没有明说，这是分支的理解。

  选择"重算"而不是"保存再拷回"，是因为拷贝需要知道每种 KV pool 的布局（SWA 子池、unified pool 的 physical id、fp8 / MXFP8 的 scale），重算只需要再调用一次层。代价是每次循环的 forward 多跑一遍窗口。

早期的 `kv_mode=skip_write`：prefill 的 k≥2 不写 KV，fa3 上读到 K₁；decode 的 k≥2 写入同一个 slot，读到自己的 K/V，但 cache 最后留下的是 k=K 的值，也就是论文 N.1 明确要避免的"后面的层从没用过的中间值"。论文没有这个设置（它的 cache=none 是循环区完全不写，属于灾难性的结果），所以已删掉。之前在 fa3 上跑的 AIME 结果都是这个模式，需要重跑。

论文本身对默认值的说法不一致：N.1 的式 19 把 LAST 标为 default，并说全文数字都用 LAST；附录 D 又说 first 是稳健的默认值，并且 first 在长 prompt / 长 CoT 上占优，last 只在 MBPP 这类短结构化输出上略好（Table 20）。gpt-oss 跑的是 AIME 这种长 CoT，所以起初默认用 first。**实测结论相反**：在 gpt-oss 的 AIME 2025 上，first 是三种里最差的，见 §6.4。

论文的 HF 实现里 cache 只能追加，所以 decode 的每次迭代要"追加 → attention → crop 回原长度"（Alg 4 第 5–15 行），最后由 stash pass 追加唯一一份。sglang 的 slot 是固定的，后写覆盖先写，不需要 crop，效果相同。

### 6.3 语义：已缓存的 prefix 在 loop 里是固定值

**一句话：loop 只作用于这次 forward 的新 token。** 一个 token 是不是新 token，取决于它的 K/V 之前有没有进过 cache。所以同一个 prompt `A + B`，结果会随缓存状态变化：

- **冷 cache**：cache 里没有 A，A、B 在同一次 forward 里，都是新 token。
- **热 cache**：别的请求（比如上一道题，带着同一个 system prompt A）已经跑过，radix 命中 A，这次只有 B 是新 token。
- **切块**：prompt 超过 `chunked_prefill_size`，先跑 A 那一块，再跑 B 那一块。跑 B 时 A 已经在 cache 里，和热 cache 一样。

不开 loop 时三条路径数学上等价（A 的 K/V 现算和读 cache 是同一个值），radix cache 依赖的就是这一点。开了 loop 就不再等价。

下面是 K=2、`cache_strategy=first`，看 window 里的某一层 ℓ。格子里是这一轮写入（A 行）或 B 读到的 A 的 K/V：

```
冷 cache：A、B 在同一次 forward 里，一起循环
                 stage 1            stage 2               最后留在 cache
A（prefix）      K_A¹（现算）        K_A²（A 也跟着循环）    K_A¹（stash，first）
                   ↑                  ↑
B（新 token）    K_B¹，看到 K_A¹     K_B²，看到 K_A²        K_B¹（stash，first）

热 cache / 切块：A 早已在 cache 里，这次只算 B
                 stage 1            stage 2               最后留在 cache
A（prefix）      K_A¹（cache 固定）  K_A¹（不会循环）       K_A¹（不变）
                   ↑                  ↑
B（新 token）    K_B¹，看到 K_A¹     K_B²，看到 K_A¹  ✗    K_B¹（stash，first）
```

- **差别在中间各轮读什么，不在最后存什么。** 两条路径最后留在 cache 里的值完全一样，都是 first。差别只在 stage 2：B 读到的 A 是 K_A²（冷）还是 K_A¹（热）。B 的 hidden state 因此不同，后面生成的结果也可能不同。
- **同一个 `cache_strategy` 内部就有这个差别。** 冷 cache 里 prefix 每一轮都在变（K_A¹、K_A²、…），而 cache 只存一个固定值，最多对上其中一轮：

  | | stage 1 | stage 2..K |
  |---|---|---|
  | first（存 K_A¹） | 和冷 cache 一致 | 不一致 |
  | last（存 K_A^last，从 A 的 window 输出算出） | 不一致 | 不一致 |

  K_A^last 相当于"第 K+1 轮"的值，冷 cache 里哪一轮都用不到它，所以 last 差得更多。
- **block 和 layer 两种模式都有。** layer 模式只是把窗口切成每层一个，每层内部仍然循环 K 轮，第 ℓ 层的 stage 2..K 同样读到 prefix 的固定值。layer 模式每一轮的变化可能更小、偏差更小，这一点要用 GPU 实测。只有 K=1（不循环）才没有这个问题。
- **B 读到的 A 不同，只发生在 window 层。** window 前面的层不循环；window 后面的层只跑一遍，两条路径里 A 的 K/V 都是从 A 的 window 输出算出来的，也一样。B 在 window 后面的层结果仍然不同，但那是因为 B 自己在 window 里的 hidden state 已经不同了。

**我们的选择：每个 extend 在固定的 canonical prefix 上做局部循环，不拒绝 radix cache 和 chunked prefill。** 理由：

1. **和论文 decode 的规则相同。** decode 每次只有 1 个新 token，历史 token 读的都是 stash 写的 canonical 值，不跟着循环（Alg 4）。热 cache / 切块只是把"一次 1 个新 token"推广成"一次 N 个"。整段 prefill 是 prefix 为 0 的特例。
2. **sglang 的吞吐依赖 radix cache**（共享 system prompt、多轮对话）。多轮对话第二轮命中第一轮的 cache，看到的是第一轮的 canonical 值，和把整个对话当成一次长 generation 是一致的。
3. **要和整段 prefill 完全一致，代价太大**：要么每一轮都把 prefix 一起重算（等于每次 extend 都对整个序列重新 prefill，radix 失去意义），要么存下所有版本（见下）。

**前提：一个 server 只有一种 `cache_strategy`。** `--training-free-loop` 在启动时解析成 `frozen` 的 `LoopConfig`，所有 rank 一致，运行时不能改，也没有按请求的设置。所以同一个 server 里，radix cache 存的每一份 K/V 都是用同一个 `cache_strategy` 写的，不会出现 first 和 last 混在一起，canonical 值的语义始终确定。只有跨 server 才可能混：

- **PD 分离**：prefill 端和 decode 端可能配置不同。安装时已经拒绝。
- **HiCache 跨重启持久化**：换了 loop 配置重启后读回旧 KV。待查：可能要拒绝，或者在 key 里带上 loop 配置。

**影响：**

- **复现论文数字**：论文的 prefill 是整段的，要用 `--disable-radix-cache`，并让 `chunked_prefill_size` 大于 prompt 长度。RUN_GPTOSS 的命令已经关了 radix；AIME 的 prompt 远短于 chunk 大小。
- **eval 可复现性**：开着 radix 时，共享 prefix 的题目会因为请求先后不同而命中不同，结果有轻微差异。

**理想解（未实现）：版本化 KV。** 每个 window 层把 K_A¹、…、K_Aᴷ 全部存下来，第 k 轮读第 k 个版本。因为 attention 是因果的，A 的第 k 轮只取决于 A 自己，和 B 在不在同一次 forward 无关，所以热 cache / 切块会和冷 cache 严格等价。

- **显存**：只有 window 层多存 K 份，再加 decode 读的 canonical 那一份。gpt-oss 窗口 3/24 层、K=2，大约 +2×3/24 = 25%。
- **实现**：要给 window 层分配 K 套"虚拟层"的 pool，并在 `run_extra` 每一轮切换 attention 读写的那一套：`layer_id` 映射、SWA 子池、CUDA graph 的 `graph_layer_id`、radix 驱逐时多个版本一起释放。要改 pool 和 backend，不再是只挂 hook。
- **decode 读哪一份**：论文 prefill 读第 k 个版本，decode 读 canonical。多轮对话里上一轮生成的 token 会变成下一轮的 prompt，所以 decode 也要写全部版本。

先用 GPU 实测冷 / 热 cache 的差异有多大，再决定要不要做（§10 ⑪）。

### 6.4 实测：decode 时 cache 留哪一份 K/V，决定了 loop 有多大用

AIME 2025 low，64 个 seed，block `[12,15)`，K=2，β=0.35，每个 arm 一张 H200，fa3，关 CUDA graph，关 radix（除非另注）。前三行在同一台节点（`node-radixark-16-0001`）上跑，baseline 逐题完全相同（seed 生效了），所以共用一个 baseline：0.356。后几行在另一台节点（`-0000`）上跑，baseline 均值相同但逐题不同（换了节点，数值上有差异，采样分叉），各自和自己 session 的 baseline 比。

| cache_strategy | decode 时历史 token 在 window 层留下的 K/V | loop 准确率 | 对 baseline | Wilcoxon p | sign | 多生成的 token | decode 额外的 window pass |
|---|---|---:|---:|---:|---|---:|---|
| `first` | k=1 的（没循环过） | 0.390 | +3.4pp | 0.019 | 18/9 | +7% | 1 遍 |
| `last` | 用 window 输出重算 | 0.427 | +7.0pp | 0.004 | 17/7 | +30% | 1 遍 |
| `decode_last_iteration` | k=K 的（循环过） | **0.455** | **+9.9pp** | 5e-5 | 24/3 | +28% | **0 遍** |
| `last_iteration`（prompt 也存 k=K 的） | k=K 的（循环过） | **0.459** | **+10.2pp**（baseline 0.357） | 8e-5 | 22/4 | +30% | **0 遍**（prefill 也没有） |
| `decode_last_iteration`，**开 radix** | k=K 的（循环过） | 0.442 | +7.5pp（baseline 0.368） | 1e-4 | 21/5 | +27% | 0 遍 |
| `last_iteration`，**TP=2** | k=K 的（循环过） | 0.446 | +9.2pp（baseline 0.354） | 6e-5 | 21/4 | +30% | 0 遍 |

后三行：`last_iteration` 和 dli 打平（只差 0.4pp），说明 prompt 存不存循环过的表示影响不大，关键还是 decode 时生成 token 存什么；dli 开 radix 后 +7.5pp，比关 radix 的 +9.9pp 少 2.4pp，粗估标准误约 2.2pp，在噪声内；`last_iteration` 在 TP=2 下 +9.2pp，和 TP=1 的 +10.2pp 一致，说明 TP>1 时 window 边界单独做的那次 all-reduce（代替 FlashInfer 的 allreduce fusion）没有带来可见偏差。

两两直接比较（同样 30 题）：dli 胜 last 19/6（sign p=0.015，Wilcoxon p=0.04）；dli 胜 first 19/4（Wilcoxon p=0.001）；last 胜 first 17/9（Wilcoxon p=0.03）。

**旧实现的 +8.75pp 就是这么来的。** 旧的 per-model 实现（`shuwang/looped` 的 `9c653aefa1`，B200 + triton）在 decode 时让额外那一轮照常写 KV、没有重写，cache 留的是最后一轮的 K/V，在同一个任务上是 0.455、24/3、多 31% token。`decode_last_iteration` 在 H200 + fa3 上几乎原样复现，所以和硬件、kernel 无关。

**每种策略用循环轨迹上的哪个点算 window 层的 K/V。** K=2 时一个 window 的状态依次是：x₀（window 输入，也是第 1 轮的输入）、s₂ = F(x₀) = x₀ + (g(x₀) − x₀)/2（第 2 轮也就是最后一轮的输入）、x = β·g(x₀) + (1−β)·F²(x₀)（window 输出，交给第 15 层）。

```
        x₀  ───────────────▶  s₂ = F(x₀)  ───────────────▶  x = β·g(x₀) + (1−β)·F²(x₀)
   k=1 的输入                 k=K 的输入（最后一轮）            window 输出 → 第 15 层
        │                            │                               │
        ▼                            ▼                               ▼
   first（重写）           decode_last_iteration：decode          last（重写）
   decode_last_iteration：  （不重写）
   prefill（重写）          last_iteration：prefill + decode
                            （不重写）
```

| cache_strategy | prefill 时 prompt 存的 K/V | decode 时生成 token 存的 K/V | 额外的 window pass | 和 β 有关吗 |
|---|---|---|---|---|
| `first` | x₀ | x₀ | prefill、decode 各 1 遍（从 x₀ 重写） | 无关 |
| `last` | x | x | prefill、decode 各 1 遍（从 x 重写） | 有关 |
| `decode_last_iteration` | x₀ | s₂ | 只有 prefill 1 遍 | 无关 |
| `last_iteration` | s₂ | s₂ | 0 遍（第 K 轮写进去的就留着） | 无关 |

图里画的是 window 第一层的 K/V；window 后面几层也一样，从图中那个点出发跑一遍 window，每一层的输入就是这一层存的 K/V。s₂ 是最后一轮实际用过的输入，所以 `decode_last_iteration` / `last_iteration` 留下的 K/V 就是第 K 轮自己写进去的那一份，不需要额外的 pass；x 是 window 输出，相当于假想的"第 K+1 轮"输入，没有哪一轮真的用过它，所以 `last` 要多跑一遍 window 才能写进去。

**怎么理解。** decode 时每个新 token 都要读历史 token 在 window 层的 K/V：

- `first`：历史是没循环过的表示。loop 只改当前这一个 token，后面的 token 看不到它循环后的样子，loop 的作用每一步都"重置"。
- `last` / `decode_last_iteration`：历史也是循环过的表示，loop 的影响会沿着生成一路累积，推理链明显变长。

这和论文的设定相反：论文默认 stash first，并且把"让中间迭代的值留在 cache 里"当作要避免的做法（N.1）。论文附录 D 说 first 在长 CoT 上占优，至少在 gpt-oss + AIME 上不成立。

`decode_last_iteration` 准确率最高，算得也最少（decode 跳过重写）。它的代价是语义不统一：prefill 留 first，decode 留最后一轮。

**改默认值之前还要回答：**

1. 换数据是否成立：AIME 2024、medium effort、GPQA / MMLU-Pro（这个配置是在 AIME 上选的）。
2. 提升来自"想得更多"还是"想得更好"：loop 多写约 30% token，要和 medium effort 的 baseline 或等 token 预算比较。
3. 统一的变体 `cache_strategy=last_iteration`（已实现，未跑）：prefill 也不重写，prompt 和生成的 token 都留最后一轮的 K/V，完全没有额外的 window pass（K=2 时每次 forward 27 次层调用，first / last 是 30 次）。和 dli 对比，可以回答 prompt 存循环过的表示是好是坏。

**β 在哪里起作用。** 所有策略里 β 都决定 window 输出 x = β·g(x₀) + (1−β)·F^K(x₀)，也就决定了当前 token 的输出和 window 之后各层的 K/V。但 window 层存进 cache 的 K/V：first 是 x₀，dli / last_iteration 是 k=K 那一轮的输入 F^(K−1)(x₀)，都和 β 无关；只有 last 用 x，和 β 有关。所以在 dli / last_iteration 下，K 决定 loop 对后续 token 的长期影响，β 只管当前 token。β=0.35 是在旧实现（decode 语义就是 dli）上调的，对 last 未必最优。

**β=1 的回归检查只对 first 有效。** β=1 时 x = g(x₀)，当前 token 的输出等于原模型；但 last、dli、last_iteration 存进 cache 的仍是循环过的 K/V，后续 token 读到的历史不同，生成结果本来就会和 baseline 不一样。

数据在 `looped-sessions/session_20261130_164713`（first）、`_180551`（dli）、`_182914`（last）。命令和两两比较的方法见 RUN_GPTOSS §4a。

---

## 7. MoE 和 `ffn_boundary.finish`

### 7.1 `GptOssSparseMoeBlock`（gpt_oss.py:200）

| 组件 | 类型 | 作用 |
|---|---|---|
| `router` | `TinyGemmLinear(2880 → 32)` | 每个 token 对 32 个 expert 的打分 |
| `topk` | `TopK(top_k=4, renormalize=True)` | 选出 4 个 expert，权重重新归一化 |
| `experts` | `FusedMoE` 一类（通常是 MXFP4） | 带 bias 的 SwiGLU expert，只计算被选中的，再加权求和 |

`self.mlp(h, fb)` → `__call__` → `forward`（:271）。`forward` 只负责分派：

```python
if get_parallel().dwdp_size > 1:          return self.forward_dwdp(h)
if not get_moe_a2a_backend().is_deepep(): return self.forward_normal(h)    # 默认走这里
raise NotImplementedError("forward_deepep ...")
```

`forward_normal`（:321）的核心只有三行：`router` → `topk` → `experts`，最后返回 `.view(...)` 得到的**普通张量**。
开了 piecewise CUDA graph 时会改走 `moe_impl`，但用的是 `moe_fusions[layer_id]`，也就是同一个 `layer.mlp` 对象（`model_executor/model_runner_components/layer_setup.py:87`）。

**路由跳动**发生在 `topk` 这一行：每多跑一遍，输入都不同，选出的 expert 也可能不同。`pin_routing`（design doc 第 6 节）的做法是在 `self.topk` 上挂 hook：k=1 时记下结果，k≥2 时复用。两条路径用的是同一个 `TopK` 对象，所以 hook 都会触发。

### 7.2 `ffn_boundary.finish`

```
stage.finish(hidden, fb)                                stage.py:207
│   gpt-oss 的 FFN boundary 没有 fusions（有的话这里会 raise "finishes through exit()"）
└─ self.exit(fb).finish(hidden)                         stage.py:255 → layer_boundary/exit.py FfnExit
   ├─ __init__：steps = plan.path_for(fb)；completion = boundary._decide(fb, steps)
   └─ finish：hidden, residual = self._complete(hidden, residual)
              → _record_output → stream.record(hidden, PLAIN_ADD, declared_sum=…)   # P = Δ_mlp
```

| 场景 | `_decide` 的决定 | P 的形态 |
|---|---|---|
| TP=1 | 什么都不欠 | 普通张量，`owed=None` |
| TP>1，下一层能 fuse | 推迟到下一层 prepare（AR + add + norm） | `UnreducedOutput` / `DeclaredSum`，以 `OwedOutput` 句柄返回 |
| TP>1，不能推迟 | 当场 all-reduce | 普通张量 |

### 7.3 结论：gpt-oss 不会出现 `DeferredFinalize`

MoE 要交出"未 finalize"的句柄，需要满足两个条件：一是 MoE 计算**期间** `defer_moe_finalize=True`，这个标志只在 `with ffn_boundary.exit(fb):` 内由 `get_forward().scoped(...)` 发布；二是 FFN boundary 有 fusions。
gpt-oss 是先调用 `self.mlp(...)`，之后才调用 `finish`，而且没有 fusions，两个条件都不满足。所以 post-hook 里的 `snapshot(output)` 不会因为 `DeferredFinalize` 而 raise。这个结论来自读代码，已经在 H200、TP=1 上确认：所有 session 都没有触发这个报错（§10 ④）。TP>1 还没测。

---

## 8. 24 层之后：`final_norm` 和 logits

```
complete_output(hidden, fb)                              residual/batch.py:109
└─ ResidualStream.complete                               residual/stream.py:205
   └─ Contribution.complete                              stream.py:63，按 owed 的类型分派：
        None → 直接返回 value
        DeclaredSum.complete       stream.py:34          → group all_reduce / 自定义 complete_sum
        UnreducedOutput.complete   layer_boundary/output.py:90  → all_reduce / reduce_to_dp_local
        MoeDeferredFinalize.complete  fusions/moe_finalize.py:24 → finish()
   注意：只把 P 补完整，不会把 P 加到 R 上

final_norm(hidden, fb, self.norm)                        residual/batch.py:135
├─ export(hidden)  → (P.complete(), R)                   stream.py:228
├─ clear(fb)       → fb.residual_stream = None
└─ final_norm_pair(P, R, self.norm)                      residual/access.py:40
     └─ self.norm(P, R) → fused_add_rmsnorm：R += P，返回 rmsnorm(R)
```

| | `complete` | `snapshot` |
|---|---|---|
| 返回 | 补完整的 P（Δ） | R + P（完整的 stream） |
| 修改 stream | 会：value 换成补完的值，owed 清空 | 不会：在副本上计算 |
| 遇到 `DeferredFinalize` | 调用 `finish()` | raise（stream.py:223） |

`final_norm_pair` 的注释说明 add 和 norm 必须放在一起做，以保持 FP32 累加。hook 里的 `snapshot` / `lerp` 是 bf16 计算，所以在 loop 窗口边界上会有舍入级别的差异。k=1 时不安装 hook，不受影响。

`logits_processor`（`srt/layers/logits_processor.py:680`）的流程：
1. prefill 不需要 input logprob 时，只取每个请求的最后一个 token（:957）；
2. `lm_head`：`[请求数, 2880] → [请求数, 201088]`；
3. 采样由模型外的 `Sampler` 完成。

prefill 时 loop 作用于**全部 token**，原因是第 15–23 层的 KV 都是 loop 之后写入的，后续每个 decode token 都会读到它们。所以 `decode_mode=bypass` 也有效果。

---

## 9. 完整流程：加上 loop hook 之后

### 9.1 prefill（EXTEND，eager）

| # | 调用 | hook | R / P（调用结束时） | KV |
|---|---|---|---|---|
| | `self.model(...)` 进入 `GptOssModel` | **base model begin**：清空窗口状态；`expected = should_loop` → True | | |
| | `embed_tokens` + `start` | | ∅ / ∅ | |
| 0–11 | L0 … L11 | | r₁₁ / Δm₁₁ | 写入 |
| 12 | **L12** | **pre-hook**：`check_in_forward`；`should_loop` → True；`x₀ = snapshot` = r₁₁ + Δm₁₁（新张量） | … / Δm₁₂ | 写入（k=1） |
| 13 | L13 | **inner pre-hook**：参数和 L12 相同 | … / Δm₁₃ | 写入（k=1） |
| 14 | **L14** | **inner pre-hook**；forward 之后进入 **post-hook**（见下） | r₁₄ / Δm₁₄ | 写入（k=1） |

```
first = snapshot(Δm₁₄)           = g(x₀)
x     = lerp(x₀, first, 1/2)
─ k=2：g(x) = run_extra(x)
   extra_iteration = True；照常写 KV
   set_written(x.clone())         → R = x′，P = ∅
   L12 / L13 / L14                → 照常 prepare / finish，写入并读取自己的 K/V
   return snapshot(...)           = g(x)；finally 恢复 extra_iteration
x     = lerp(x, g(x), 1/2)        = F²(x₀)
x     = lerp(x, first, 0.35)      = 0.35·g(x₀) + 0.65·F²(x₀)          # 式 16
─ KV 重写：run_extra(x₀ 或 x, output=False)
   L12 / L13 / L14                → 写入 cache 最终保留的 K/V（first：k=1 的；last：x 对应的）
done  = True
return set_written(x)             → R = x，P = ∅；替换 L14 的输出
```

额外迭代里 `extra_iteration = True`，L12 的 pre-hook、L13 和 L14 的 inner pre-hook、L14 的 post-hook 都直接返回。

| # | 调用 | R / P | KV |
|---|---|---|---|
| 15 | L15：`attn_boundary.prepare` 走 written 分支，**只做 norm(x)** | … / Δm₁₅ | 写入（loop 之后的值） |
| 16–23 | L16 … L23 | r₂₃ / Δm₂₃ | 写入 |
| | `complete_output` → `final_norm` | stream = None | |
| | 离开 `GptOssModel`：**base model end**，所有窗口都 `done`，检查通过，清空状态 | | |
| | `logits_processor` | | |

一次 forward 一共 **30 次层调用**（24 + (K−1)×3 + 3 次 KV 重写）。layer mode 次数相同，顺序是 `12,12,12,13,13,13,14,14,14`（每层：k=1、k=2、重写）。

### 9.2 API 时序图

下面是 **block 模式**（窗口 `[12,15)` 作为一个整体）的调用顺序。layer 模式见后面的第二张图。

```mermaid
sequenceDiagram
  participant M as 模型 forward（各层）
  participant H as loop hook
  participant B as StageBoundary
  participant S as ResidualStream
  M->>H: 进入 GptOssModel：begin()
  Note right of H: 清空窗口状态，expected = should_loop
  M->>S: residual_batch.start()
  Note right of S: R=∅，P=∅
  M->>B: attn_boundary.prepare(h)
  B->>S: input(h)：补完求和，R+P，norm
  B->>S: write(R')
  Note right of S: R=x，P=∅
  B-->>M: norm 后的输入
  M->>M: self_attn（写 KV）
  M->>B: attn_boundary.finish(out)
  B->>S: record(out)
  Note right of S: P=attn 输出（可能欠求和）
  B-->>M: h（指向 P 的句柄）
  Note over M,S: ffn_boundary.prepare → mlp → ffn_boundary.finish 同上。L0…L11 每层都这样
  rect rgba(216, 90, 48, 0.10)
  M->>H: 调用 L12 之前：pre_hook(h)
  H->>S: snapshot(h)：在副本上算 R+P
  S-->>H: x0（stream 不变）
  M->>M: L12 → L13 → L14（k=1，照常 prepare / finish；L13、L14 前 inner_pre_hook 检查参数）
  M->>H: L14 返回之后：post_hook(out)
  H->>S: snapshot(out)
  S-->>H: first = g(x0)
  loop k = 2…K
    H->>S: set_written(x.clone())
    Note right of S: R=x，P=∅
    H->>B: 调用 L12 → L14，照常 prepare / finish，写入并读取自己的 K/V
    H->>S: snapshot(out)
    S-->>H: g(x)
  end
  H->>H: anchored_euler：β·first + (1−β)·F^K(x0)
  H->>S: set_written(x0 或 x 的 clone)
  H->>B: KV 重写：再调用一次 L12 → L14，输出丢弃
  Note right of B: first：cache 留下 k=1 的 K/V；last：留下 x 对应的 K/V
  H->>S: set_written(x)
  Note right of S: R=x，P=∅
  H-->>M: 返回 x，作为 L14 的输出（窗口 done）
  end
  M->>B: L15 attn_boundary.prepare(x)
  B->>S: input(x)：P 为空，只做 norm
  Note over M,S: L15…L23 照常
  M->>S: final_norm(h)：R+P → norm → clear()
  M->>H: 离开 GptOssModel：end(output)
  Note right of H: expected 且有窗口没 done 就报错；清空状态
```

窗口后面那一层在下一个 PP rank 上时，最后一步不用 `set_written(x)`，而是交出 R = x、P = 0 的普通 stream（⑧）。

**layer 模式**：窗口按层切成 `[12,13)`、`[13,14)`、`[14,15)` 三个，每个窗口只有一层，pre_hook 和 post_hook 都挂在这一层上，也没有 inner_pre_hook。每一层先自己迭代、做更新、写回 KV，然后才轮到下一层：

```mermaid
sequenceDiagram
  participant M as 模型 forward（各层）
  participant H as loop hook（每层一个窗口）
  participant S as ResidualStream
  Note over M,S: L0…L11 照常
  loop i = 12, 13, 14（各自是一个窗口）
    M->>H: 调用 Li 之前：pre_hook
    H->>S: snapshot → x0ᵢ（Li 的输入）
    M->>M: Li（k=1）
    M->>H: Li 返回之后：post_hook
    H->>S: snapshot → firstᵢ = Li(x0ᵢ)
    loop k = 2…K
      H->>M: set_written(x.clone()) → 再调用一次 Li → snapshot → Li(x)
    end
    H->>H: anchored_euler：β·firstᵢ + (1−β)·F^K(x0ᵢ)
    H->>M: KV 重写：从 x0ᵢ（first）或 xᵢ（last）再调用一次 Li，输出丢弃
    H-->>M: set_written(xᵢ)，作为 Li 的输出（窗口 done）
  end
  Note over M,S: L15…L23 照常，L15 只做 norm
```

和 block 模式的区别：
- **g 不同：** block 模式的 g 是 L14∘L13∘L12，三层作为一个整体更新一次。layer 模式下每层的 g 只是 Li 自己，三层各更新一次，后一层看到的是前一层更新之后的结果。
- **调用顺序不同：** block 模式是 `12,13,14,12,13,14,12,13,14`（k=1、k=2、KV 重写），layer 模式是 `12,12,12,13,13,13,14,14,14`。两者的层调用次数相同。
- **参数检查：** 只有 block 模式需要 inner_pre_hook，因为 `run_extra` 会把首层的参数复用到窗口的每一层。layer 模式下每个窗口只有一层，没有复用的问题。

### 9.2.1 一个带数值的例子：snapshot 和 set_written 在做什么

论文的公式（式 16）作用在**完整的 hidden state h** 上：x₀、g(x₀)、F(x) 都是完整的 h，g 输入完整的 h、输出完整的 h。sglang 在层与层之间不把 h 算出来，而是存成 `h = R + P`，加法推迟到下一层 prepare 里的 `fused_add_rmsnorm` 一起做（§4）。所以 hook 需要两个转换：

- `snapshot`：从 (R, P) 算出完整的 h，返回新张量，**不改 stream**。
- `set_written(h)`：把完整的 h 放回 stream，变成 R = h、P = 空。下一层的 prepare 看到 P 为空，只做 norm，不做加法。

下面用标量演示 layer 模式第 12 层，k=2，β=0.35。假设 `L12(x) = x + d(x)`，gpt-oss 每层有 attention 和 FFN 两个 stage，所以 d 拆成两部分：d(1.2) = 0.1（attn）+ 0.3（FFN），d(1.4) = 0.3。

| 步骤 | 代码 | stream（R / P） | 得到的值 | 论文 |
|---|---|---|---|---|
| 0 | L11 刚结束 | 1.0 / 0.2（L11 的 FFN 输出） | h = 1.2，但内存里没有这个数 | |
| 1 | `pre_hook`：`x0 = snapshot(hidden)` | 不变：1.0 / 0.2 | **x0 = 1.2**（新张量） | x₀ |
| 2 | 模型自己跑 L12（k=1） | attn prepare：R←1.2；attn 输出 P=0.1；FFN prepare：R←1.3；FFN 输出 P=0.3 | | g(x₀) 的计算 |
| 3 | `post_hook`：`first = snapshot(output)` | 不变：1.3 / 0.3 | **first = 1.6** | g(x₀)，同时是 anchor |
| 4 | `lerp(x0, first, 1/2)` | | x = 1.4 | F(x₀) = x₀ + (g(x₀) − x₀)/K |
| 5 | `run_extra(1.4)`：`set_written(x.clone())` | **1.4 / 空** | | 把 x 喂给 g |
| 6 | 再跑一次 L12 | prepare 看到 P 为空，只做 norm | | |
| 7 | `run_extra` 结尾：`snapshot` | | **g(1.4) = 1.7** | g(F(x₀)) |
| 8 | `lerp(1.4, 1.7, 1/2)` | | x = 1.55 | F²(x₀) |
| 9 | `lerp(1.55, first, 0.35)` | | **x = 0.35·1.6 + 0.65·1.55 = 1.5675** | 式 16：β·g(x₀) + (1−β)·F²(x₀) |
| 10 | KV 重写：`set_written(x0.clone())`，再跑一次 L12，输出丢弃 | 1.2 / 空 → … | cache 写入 k=1 的 K/V | stash pass（first） |
| 11 | `return set_written(1.5675)` | **1.5675 / 空** | 替换 L12 的输出 | 交给下一层 |
| 12 | L13 的 pre_hook：`snapshot` | P 为空，直接 clone R | x0 = 1.5675 | 下一个窗口的 x₀ |
| 13 | L13 的 prepare | P 为空，只做 norm(1.5675) | | |

为什么在这些时间点做：

| 操作 | 时间点 | 原因 |
|---|---|---|
| `snapshot` | pre_hook（步骤 1） | 论文需要 x₀。此时 h 还是 R+P 两半，必须算出来；而且不能改 stream，因为接下来 L12 的 k=1 要照常跑，它自己的 prepare 会做加法 |
| `snapshot` | post_hook（步骤 3）、`run_extra` 结尾（步骤 7） | lerp 需要 g(x) 的完整值，而层的输出同样是 R+P 两半 |
| `set_written` | `run_extra` 开头（步骤 5） | 把 x 当作这一层的输入喂进去，stream 必须看起来像"完整的 h = x，没有待加的部分" |
| `set_written` | post_hook 返回（步骤 11） | 把最终的 x 交给下一层，替换模型 k=1 的输出 |

另外三点：
- 不能直接返回 x：每次 prepare 都会用 `stream.check(hidden)` 检查传进来的是不是 stream 认可的"收据"，所以必须通过 `set_written` 返回。
- `run_extra` 里用 `x.clone()`：written 状态的 R 就是 x 本身，而下一次 prepare 的 `fused_add_rmsnorm` 会原地改写 R，不复制的话，外面 lerp 还要读的 x 就被改掉了（问题 ①）。
- TP>1 时，如果 P 还欠一次 all-reduce（`UnreducedOutput`），`snapshot` 会先补完再加 R，所以多一次通信（⑥）。

**snapshot 是怎么算出完整的 h 的**（`srt/layers/layer_boundary/residual/stream.py:209`；`residual_batch.snapshot` 只是转调它，`batch.py:294`）：

```python
def snapshot(self, hidden):
    self.check(hidden)                       # ① 确认 hidden 是这个 stream 认可的"收据"
    pending = self.pending
    if pending is None:                      # ② 没有待加的 P：written 状态，R 就是完整的 h
        return hidden.clone()                #    check 保证了 hidden 就是 R
    if not pending.update.is_plain_add:      # ③ 只支持 h = R + P 这种普通加法
        raise NotImplementedError(...)
    if pending.owed is None:                 # ④ 先把 P 补完整
        value = pending.value                #    P 没有欠任何计算，本身就是完整的值
    elif isinstance(pending.owed, DeclaredSum):
        value = pending.owed.complete(pending.value.clone())       # 补上声明过的求和
    elif isinstance(pending.owed, UnreducedOutput):
        value = msgspec.structs.replace(
            pending.owed, partial=pending.value.clone()
        ).complete()                                                # 补上运行时记下的 reduce
    else:
        raise NotImplementedError(...)       #    DeferredFinalize：这里补不了
    return value.clone() if self.residual is None else value + self.residual   # ⑤ P + R
```

最后一行就是 h = P + R，也就是下一层 prepare 里 `fused_add_rmsnorm` 要做的那次加法。区别有两点：不做 norm，因为论文的 x 指 norm 之前的 residual stream；不改 stream，因为 `+` 和 `clone()` 都会生成新张量，`residual` 和 `pending` 保持原样。

**"补完整"是什么意思。** P 里存的，不一定是这个子层的完整输出。为了把通信融合进下一层的 add+norm，或者推迟到更合适的时候，layer_boundary 允许 P 先存一个**还欠着某个求和**的值，所欠的计算记在 `pending.owed` 上：

| `pending.owed` | 含义 | 典型场景 | snapshot 怎么补 |
|---|---|---|---|
| `None` | 不欠任何计算，`pending.value` 就是完整输出 | TP=1；或者 reduce 已经在 finish 里做完了 | 直接用 |
| `DeclaredSum` | stage 声明里静态写明的求和：每个输出都欠它输入边上的一次 sum | row-parallel 的输出（如 `o_proj`、MoE 设了 `reduce_results=False`），all-reduce 留给下一层的 prepare，和 add+norm 融合 | 按声明做 all-reduce，或调用 producer 提供的 `complete_sum` |
| `UnreducedOutput` | 运行时记下的、还没做完的 reduce，带着本 rank 的部分和 `partial` | 需要在运行时决定怎么 reduce 的情况，比如 DP attention 下 reduce 到本 rank 的行 | 调用 `.complete()` 完成 reduce |
| `DeferredFinalize` | 只有 producer 知道怎么完成的工作，比如 MoE 的 finalize 和求和 | MoE finalize 融合进下一层输入的模型（DeepSeek 等） | **补不了，raise** |

在 TP>1 时，每个 rank 的 P 只是本 rank 的部分和，不补完就直接加 R，得到的不是真正的 h。所以 snapshot 必须先补完。它在副本上补（`.clone()`），stream 里那份仍然保持"欠着"的状态，下一层的 prepare 照常用融合 kernel 去完成。代价是：这次 reduce 在 hook 里多做了一遍（⑥）。

**snapshot 的各个分支：**

| stream 状态 | 什么时候出现 | snapshot 返回 |
|---|---|---|
| P 为空、R 有值 | `set_written` 之后，比如 L13 的 pre_hook 遇到 L12 交出的 x | `hidden.clone()`，即 R 的拷贝 |
| P 有值、R 有值 | 普通的层与层之间，比如 L12 的 pre_hook | P + R |
| P 有值、R 为空 | 还没有 residual 的时候，一般不会出现在窗口边界 | `value.clone()` |
| P 欠 all-reduce（`DeclaredSum` / `UnreducedOutput`） | TP>1，或者 DP attention | 先补完 reduce，再加 R |
| P 是 `DeferredFinalize` | MoE finalize 融合进下一层的模型 | raise（④；gpt-oss 不会出现） |
| 更新不是 plain add | 例如 DSv4.1 的 mHC | raise |

第 ① 步的 `check` 保证 hidden 和 stream 的状态对得上：written 状态下 hidden 必须就是 R 本身；有 P 时，hidden 必须是指向 P 的那个句柄。所以 snapshot 算出来的，一定是这个 stream 当前代表的那个 h。

block 模式完全相同，只是步骤 2、6、10 跑的是 L12→L13→L14 三层；`snapshot` 和 `set_written` 只发生在窗口首尾，窗口内部各层之间的 R/P 由模型自己的 prepare / finish 处理。

### 9.3 decode（DECODE，CUDA graph）

**capture**（启动时，每个 batch size 一次）：用假数据跑一遍 `model.forward`，Python 路径和 prefill 相同，只有两处差别：

- `should_loop`：`decode_mode == "full"`（默认）时为 True；`bypass` 时为 False，hook 什么都不做。
- `run_extra`：k=2 那一遍照常写 KV，然后 KV 重写那一遍也照常写。

这次运行发出的全部 kernel（30 层，加上 snapshot / clone / lerp）都会录进 graph。

**replay**（每个 token 一次）：把真实输入拷进 graph 的 buffer，然后执行 `graph.replay()`。**不运行任何 Python**，hook 和 `should_loop` 都不执行。

所以 decode 的行为在 capture 时就已经确定：

- `full`：每个 token 都做 loop，最后 slot 里留下的是 `cache_strategy` 选定的 K/V。
- `bypass`：graph 里只有 24 层，只有 prefill 做 loop。

hook 的状态（`x0`、`bound`、`active`、`done`）在每次 base model `begin` 时清空，`end` 时再清一次，不会在多次 capture 之间残留。base model 的 `begin` / `end` 也只在 capture 时运行，replay 时同样不执行。

prefill 默认在 CUDA 上用 breakable graph（`model_executor/cuda_graph_config.py:119-123`）。attention 是断点，replay 时用 capture 时固定下来的实参调用（`eager_on_graph`，`breakable_cuda_graph.py:269`），`save_kv_cache` 也在其中。loop 的每一遍（k=1、k≥2、KV 重写）都照常写 KV，`save_kv_cache` 始终是 model 自己传的值，不依赖任何 loop 设置的开关。这一点只是静态走读的结论，目前的实验命令都带 `--disable-decode-cuda-graph --disable-prefill-cuda-graph`。

### 9.4 哪些 forward mode 做 loop

| forward_mode | 行为 |
|---|---|
| EXTEND | 做 loop |
| DECODE | `decode_mode=full`（默认）时做；`bypass` 时跳过 |
| MIXED / IDLE | 跳过。MIXED 只在打开 mixed chunk 时出现，而 mixed chunk 在安装时就被拒绝了 |
| TARGET_VERIFY、PREBUILT 等 | 报错，不悄悄照跑 |

注意 `TARGET_VERIFY`、`DRAFT_EXTEND`、`MIXED` 的 `is_extend()` 也返回 True，所以 `should_loop` 用的是 `== ForwardMode.EXTEND` 精确比较。以后支持投机解码时，任何按 forward mode 做的判断都要沿用这个写法。

### 9.5 改动点一览

| 位置 | 改动 |
|---|---|
| `model_runner_components/load_model_utils.py:460` | 加载完成后调用 `install_training_free_loop` |
| `srt/models/training_free_loop.py` | base model 的 `begin` / `end`，窗口的 pre / inner pre / post-hook，`run_extra`、`anchored_euler`，安装和运行时检查 |
| `arg_groups/fields/model.py`、`field_order.py`、`server_arguments.mdx` | `--training-free-loop` 参数 |
| model 文件、attention / KV 写入路径 | **没有改动** |

### 9.6 检查：哪些情况会报错

目标是：不支持的情况一律大声失败，不能悄悄地不循环，或者悄悄算错。

**安装时**（`install_training_free_loop`，`:429`；`_check_runtime_supported`，`:544`）：

| 情况 | 原因 |
|---|---|
| 找不到 decoder-layer `ModuleList`，或者窗口超出层数 | 结构不对 |
| PP 下窗口被切到两个 rank 上 | 窗口必须在同一个 rank 内。**完全不持有窗口的 rank 不安装任何东西**；窗口可以结束在 rank 的最后一层（⑧） |
| 窗口内各层不是同一个类 | 签名只按首层取 |
| 层上没有 `StageBoundary` 属性 | 说明 residual 不在 `forward_batch.residual_stream` 里，比如 Gemma 2。判断方式和 `layer_boundary.stage.check_stage_producers` 相同 |
| 层的 `forward` 没有 `hidden_states` / `forward_batch` 参数，或者 base model 的 `forward` 没有 `forward_batch` 参数 | hook 需要这两个参数 |
| DP attention | 各 DP rank 的 forward mode 各自决定，MoE 集合通信的次数会对不上，结果是 hang |
| `--enable-two-batch-overlap` | TBO 把层拆成 op 列表执行，不经过 `__call__` |
| `--cpu-offload-gb` | 把 layer 的 forward 换成了 `(*args, **kwargs)` 的 wrapper，hook 会嵌套触发 |
| `--offload-group-size` | 一层 forward 结束就把权重 offload 掉，重跑会触发 assert |
| `--enable-mixed-chunk`（且 chunked prefill 开着） | 一个 batch 里同时有 prefill 和 decode token，需要的 KV 和 `decode_mode` 处理不同 |
| `--enable-eplb` | 重平衡会用到包含额外迭代路由的专家计数 |

**每次 forward 时：**

| 情况 | 谁来检查 |
|---|---|
| 窗口首层或末层被绕过 hook 调用，比如直接调 `.forward` | base model `end`：`expected` 为真但窗口没 `done` |
| 窗口层在 base model 的 forward 之外被调用 | 窗口 `pre_hook` 里的 `check_in_forward` |
| block 模式下窗口内各层收到的参数不同 | `inner_pre_hook`。因为 `run_extra` 会把首层的参数复用到每一层 |
| aux hidden-state capture（EAGLE3） | `check_forward` |
| 不支持的 forward mode | `should_loop` |
| forward 中途抛异常 | base model `end`（`finally`）清空状态；下一次 `begin` 也会清空 |

剩下一个检测不到的情况：模型绕过了 base model 的 forward，**同时**也绕过了所有窗口层的 hook。这时没有任何 hook 会触发。

---

## 10. 走读中发现的问题

按发现顺序记录。按状态整理的总览见 §11。

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| ① | `run_extra` 的 `set_written(x)` 让 R 就是 x，后面的 `fused_add_rmsnorm` 会原地改写 x，`lerp(x, g(x))` 读到的是被改过的 x | k≥2 在 CUDA 上算错，所有 backend 都受影响 | **已修**：`set_written(x.clone())`，并新增两个 stage、原地加法的 toy 测试（`4a19abef02`） |
| ② | fa3 / flashinfer 非 ragged 在 prefill 时先写后读 cache，k≥2 读到 k=1 的 K/V | prefill 的语义取决于 backend；之前在 fa3 上跑的 AIME 是 "Q_k·K₁" 版本 | **已修并验证**：k≥2 照常写，最后按 `cache_strategy` 处理（§6.2）。H200 + fa3 上 β=1 和 baseline 逐 token 一致（bs=1），AIME 结果正常。早期的 `skip_write` 已删 → §11 |
| ③ | decode full 时 cache 最后留下 k=K 的 K/V（论文是 stash(first)） | 和论文不一致 | **已修并验证**：KV 重写那一遍按 `cache_strategy` 写入；实测 first 反而最差，见 §6.4 和 ⑫ → §11 |
| ④ | gpt-oss 的 MoE 会不会产生 `DeferredFinalize` | 原本担心 `snapshot` 会 raise | **已确认（TP=1）**：H200 TP=1 上的所有 session（β=1 检查、5 / 64 seed AIME、三种 KV 语义）都没有触发 `snapshot` 的报错。TP>1 未测（⑥） → §11 |
| ⑤ | breakable prefill graph / torch.compile 下的 hook | breakable graph 的 runner 直接调用 `GptOssModel.forward(...)`，绕过了 base model 的 module hook，H200 上第一次开 graph 时 capture 报错 `must be called through __call__`。torch.compile：`inspect.bind` 和 Python 分支可能导致 graph break | **已修并验证（bs=1）**：base model 改为在实例上包一层 `forward`（§3.1），`test_direct_base_model_forward_loops` 覆盖。H200 上 loop β=0.35 eager 对 graph，`compare_greedy.py` 串行 16 题 × 2 次重复，14/16 逐 token 一致，另 2 题在约 150 token 后才分叉（graph 和 eager 的 bf16 数值差）。并发 greedy 不能用来比：batch 不是 bit-invariant，同一个 server 自己都不一致。β=1 对 baseline 也不是 bit 级一致（R+P 的 bf16 舍入路径不同），只能看数学等价。多 bs 的 decode graph 和 torch.compile 未验证 |
| ⑥ | TP>1 时 `snapshot` 在 hook 里额外做一次 all-reduce | 各 rank 跑同样次数，通信对得上，结果正确，只是多一次通信；数值在 bf16 下 reduce + add | **已验证（TP=2）**：两张 H200 上 TP=2 的 `last_iteration` server 正常启动、不 hang，gpt-oss 在 TP>1 下开了 FlashInfer allreduce fusion，`snapshot` 也没报 `DeferredFinalize`；AIME 2025 low A/B +9.2pp（TP=1 是 +10.2pp） → §11 |
| ⑦ | 旧分支 `looped-layer-hooks` 是否有 ① | 不再需要：之后的验证全部在新分支上跑 | 不查 |
| ⑧ | PP 下窗口结束在非末 rank 的最后一层 | `set_written` 后 `to_pp` 只发 `hidden_states`，接收端 `from_pp` 读 `tensors["residual"]` 时 KeyError（`residual/access.py:71`） | **已修**：安装时发现 `layers[end]` 是 `PPMissingLayer`，这个窗口的 `post_hook` 就不用 `set_written`，而是交出 R = x、P = 0 的普通 stream（`ResidualStream.from_handoff`）。`to_pp` 照常发送这对张量，下一个 rank 算 R+P 得到的正好是 x。不改 layer_boundary。两个 rank 的 toy 测试覆盖 |
| ⑨ | 混合线性注意力模型（qwen3_5、qwen3_next、kimi_k3 等）能通过结构检查 | 额外迭代会让 recurrent state 多推进几步，悄悄算错 | 与 gpt-oss 无关；待加拒绝 |
| ⑩ | DP attention：各 DP rank 的 forward mode 各自决定，循环与否不一致时，MoE 集合通信的次数对不上 | hang，不报错 | 目前在安装时拒绝；支持方案见 §10.1。与 gpt-oss 无关，留到 DSv4.1 / K3.1 再做 |
| ⑪ | radix 命中 / chunked prefill 时，k≥2 读到的 prefix K/V 是 cache 里的固定值，整段 prefill 时 prefix 跟着循环 | 同一个 prompt 的结果随缓存状态变化（first、last 都有；block、layer 都有） | **保留为语义**（§6.3）：和论文 decode 规则相同，保住 radix。待做：冷 / 热 / 切块三条路径的 toy 对照测试；GPU 上量差异；HiCache 跨重启待查；版本化 KV 视结果再定 |
| ⑫ | 默认 `cache_strategy` | first 在 AIME 2025 low 上只有 +3.4pp，last +7.0pp，decode_last_iteration +9.9pp，last_iteration +10.2pp（§6.4） | **待定**：至少不该是 first，`last_iteration` 是最强的候选。先在 AIME 2024 / medium / 非数学数据上复验，并比较"想得更多"的作用 → §11 |

### 10.1 备忘：DP attention 的支持方案（未实现）

**问题。** DP attention 下，attention 各算各的，MoE 层的 all-gather / scatter 把所有 DP rank 连在一起。每个 rank 每层调用 MoE 的次数必须一致，每次送出的 token 数也必须等于这次 forward 开始时已经同步好的 `global_num_tokens`。只要有一个 rank 多跑了窗口，其他 rank 就必须陪着跑。

**为什么不能"什么都不做"。** 通信发生在 MoE 层的 forward 内部，所以空转的 rank 必须真正调用窗口里的那几层，并送出和正常那一遍一样多的 token。改成送 0 个 token 会让 all-gather 的形状对不上。

**规则：把"跑不跑额外迭代"和"用不用结果"拆开。**

| 本 rank 的情况 | 跑额外迭代 | 用结果 | 写 KV |
|---|---|---|---|
| 自己该循环（EXTEND，或 `full` 下的 DECODE） | 跑 | 用 | 照常写，最后由 KV 重写恢复 |
| 自己不该循环，但有别的 rank 在循环（`bypass` 下的 DECODE、IDLE） | **跑（空转）**：用自己的 token 把窗口再跑 K−1 遍 | **丢弃**，输出保持 k=1 的结果 | **不写**，保证 `bypass` 下 cache 不变 |
| 所有 rank 都不循环 | 不跑 | — | — |

这样 `bypass` 和 `full` 在 DP attention 下都能支持：
- `full`：除了 IDLE（0 个 token，空转几乎没有开销），所有 rank 本来就都在循环。
- `bypass`：只要有一个 rank 在 prefill，其他 rank 就要空转。代价只发生在有人 prefill 的那几步。

**需要的改动：**
1. 让每个 rank 知道"有没有任何 rank 在循环"。DP attention 每次 forward 已经会在各 rank 之间同步 extend 标志和 token 数，在这里加一个标志即可，或者直接推出来：`bypass` 下就是"有没有任何 rank 在 extend"。
2. `pre_hook` / `post_hook` 分别判断"本地是否循环"和"全局是否循环"。只是全局循环时，在 `run_extra` 里跑完以后丢弃结果，并且额外迭代不写 KV。这需要把删掉的 `ForwardBatch.skip_kv_cache_write` 加回来：字段本身，加上 `RadixAttention.forward` 和 `enable_fused_set_kv_buffer` 开头各一处检查，一共约 11 行。
3. IDLE 的 batch 同样走这条路径。
4. 取消 `_check_runtime_supported` 里对 DP attention 的拒绝。

**要验证的点：**
- **CUDA graph：** decode graph 是在所有 rank 都 decode 时 capture 的。`bypass` 下 graph 里没有 loop。一旦有 rank 在 extend，decode rank 需要空转，就不能 replay 那个 graph。要确认 DP attention 遇到有 rank extend 时，是否会让所有 rank 都改走 eager（sglang 应该会在 rank 之间同步能否使用 CUDA graph，需要读代码确认）。
- **CPU 单测：** 空转时输出和 cache 都不变。
- **多卡：** 通信次数一致，不会 hang。这只能在真实的 DP attention 环境里验证。

---

## 11. Gap 总览：修了什么，还剩什么

以 feature commit `4a19abef02` 为准。"验证"指在 H200、TP=1、fa3 上实际跑过。编号对应 §10。

### 11.1 已修，并在 GPU 上验证

| gap | 修法 | 证据 |
|---|---|---|
| ① `run_extra` 的 `set_written(x)` 被下一层原地改写 | `set_written(x.clone())` | 原地加法的 toy 测试；β=1 逐 token 和 baseline 一致 |
| ② fa3 prefill 时 k≥2 读到 k=1 的 K/V | 每一轮都写 KV，最后按 `cache_strategy` 处理；删掉 `skip_write` 和 `ForwardBatch.skip_kv_cache_write`，attention / KV 写入路径不改 | paged toy 测试；β=1 一致；AIME 正常 |
| ③ decode 后 cache 里留下的 K/V 没有定义 | `cache_strategy`：first / last 重写，`decode_last_iteration` / `last_iteration` 不重写 | 每种策略都有 cache 内容的测试；AIME 2025 上实测三种（§6.4） |
| ④ MoE 交出 `DeferredFinalize` 会让 `snapshot` 报错 | 读代码确认 gpt-oss 不会产生（§7.3） | 所有 TP=1 session 都没触发 |
| ⑤ breakable prefill graph 绕过 base model 的 hook | base model 改为在实例上包一层 `forward`（§3.1） | `test_direct_base_model_forward_loops`；开 graph 后 capture 通过；loop eager 对 graph，bs=1 串行 14/16 逐 token 一致，另 2 题约 150 token 后才分叉 |
| ⑥ TP>1 时 hook 里多做一次 all-reduce | 不用改：`snapshot` 在 window 边界补齐欠下的 MoE all-reduce（代替 FlashInfer allreduce fusion），`set_written` 之后下一层只做 norm | TP=2 server 不 hang；`last_iteration` A/B +9.2pp，和 TP=1 的 +10.2pp 一致；④ 在 TP=2 下也没触发 |
| 旧实现 +8.75pp 和新实现 +3.7pp 对不上 | 原因是 decode 时 cache 留哪份 K/V，不是硬件；加了 `decode_last_iteration` 复现 | 在 H200 上复现 +9.9pp，24/3（§6.4） |

### 11.2 已修，只有单测覆盖

| gap | 修法 | 缺什么 |
|---|---|---|
| ⑧ PP 下窗口结束在 rank 的最后一层 | 这个窗口交出 R = x、P = 0 的普通 stream | 两个 rank 的 toy 测试；没在真实 PP 上跑过 |

### 11.3 已知，还没修或没验证

**正确性和运行环境**

| gap | 现状 | 下一步 |
|---|---|---|
| 多 batch size 的 decode graph | 只验证了 bs=1；并发 greedy 本来就不 bit-invariant，没法直接比 | 两边开 `--enable-deterministic-inference`，`compare_greedy.py --concurrency 8` |
| torch.compile / piecewise graph | 没测；`inspect.bind` 和 Python 分支可能导致 graph break | 开 compile 起一次 server，看会不会 recompile 或报错 |
| ⑨ 混合线性注意力模型 | 能通过结构检查，额外迭代会让 recurrent state 多推进，悄悄算错 | 在安装时拒绝（和 gpt-oss 无关，优先级低） |
| `stash` 重算的确定性 | first 的值靠从 x₀ 重算；β=1 逐 token 一致说明 bs=1 下没问题 | 大 batch 下没单独测 |

**语义和效果**

| gap | 现状 | 下一步 |
|---|---|---|
| ⑫ 默认 `cache_strategy` | 代码默认还是 first，实测最差；`last_iteration` +10.2pp、dli +9.9pp 打平，last +7.0pp。`last_iteration` 是最强的候选：效果最好、语义统一（prompt 和生成 token 同一条规则）、完全没有额外 pass | 换数据复验后定 |
| ⑪ radix 命中 / chunked prefill 下 prefix 是固定值 | 保留为语义（§6.3）。dli 开 radix +7.5pp，关 radix +9.9pp，差别在噪声内 | `last_iteration` 开 radix 再测一次；拉回数据后做配对比较 |
| 换数据是否成立 | 配置是在 AIME 上选的，只在 AIME 2025 low 上测了三种语义 | AIME 2024、medium effort、GPQA / MMLU-Pro |
| 提升来自"想得更多"还是"想得更好" | loop 多写约 30% token | 和 medium effort 的 baseline，或相同 token 预算比较 |
| β 对 last 是否合适 | β=0.35 是在 dli 语义上调的；last 存的 K/V 也受 β 影响 | last 单独扫 β |
| layer 模式 | 论文对 MoE 推荐 layer 模式，我们只跑了 block | block 对 layer 的 A/B |
| 线上配置 | 所有结果都关了 radix 和 CUDA graph | `RADIX_CACHE=1`、`CUDA_GRAPH=1` 各测一次 |

**文档**

| gap | 下一步 |
|---|---|
| PR 描述还是旧的：只有 5 seed 的表，没有 KV 语义的结论，默认值没定 | ⑫ 定下来后重写；PR 分支 `shuwang/training-free-loop-pr` 也要同步 |

### 11.4 明确不支持（安装时或每次 forward 时报错，§9.6）

| 场景 | 为什么 | 以后怎么办 |
|---|---|---|
| DP attention | 各 rank 循环与否不一致，MoE 集合通信次数对不上，会 hang | 空转方案见 §10.1，留到 DSv4.1 / K3.1 |
| two-batch overlap | 层被拆成 op 执行，不经过 `__call__` | 暂不打算 |
| `--cpu-offload-gb` / `--offload-group-size` | hook 嵌套触发 / 重跑时权重已被 offload | 暂不打算 |
| mixed chunked prefill | 一个 batch 里同时有 prefill 和 decode | 暂不打算 |
| dynamic EPLB | 专家计数会混入额外迭代的路由 | 暂不打算 |
| 投机解码（EAGLE3 aux capture、TARGET_VERIFY 等） | aux hidden state 和 verify 的 KV 语义没定义 | 留到 DSv4.1 / K3.1 |
| PD 分离 | prefill 端和 decode 端的 KV 语义要一致；forward mode 不在支持列表里 | 暂不打算 |
| 不在 layer_boundary 上的模型（如 Gemma 2） | residual 不在 `forward_batch.residual_stream` 里 | 不支持 |

