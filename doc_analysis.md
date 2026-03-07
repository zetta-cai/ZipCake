# ZipCake / LMCache + vLLM 调用链与开销分析文档

---

## 1. 调用链整理

### 1.1 从 vLLM 收到请求的调用链

```
[HTTP Request: POST /v1/chat/completions]
│
├── vllm/vllm/entrypoints/openai/serving_chat.py
│   └── ServingChat.create_chat_completion()
│       └── self.engine_client.generate()
│
├── vllm/vllm/v1/engine/async_llm.py
│   └── AsyncLLM.generate()
│       └── AsyncLLM._add_request()
│           └── AsyncLLM.add_request()  →  InputPreprocessor 处理
│               └── EngineCore.add_request()  [via ZMQ IPC]
│
├── vllm/vllm/v1/engine/core.py
│   └── EngineCore.add_request()
│       ├── 计算 block hashes (用于 prefix cache)
│       └── Scheduler.add_request(request)
│           └── 添加到 self.waiting 队列
│
└── vllm/vllm/v1/engine/core.py
    └── EngineCore.step()          ← 主循环，持续执行
        ├── Scheduler.schedule()           → SchedulerOutput
        ├── ModelExecutor.execute_model()   → ModelRunnerOutput
        ├── Scheduler.update_from_output()  → 处理 KV connector 输出
        └── return EngineCoreOutputs
```

### 1.2 从 vLLM KV Cache Hit 开始的调用链

KV Cache Hit 分两级检测：**本地 prefix cache** 和 **外部缓存 (LMCache)**。

```
vllm/vllm/v1/core/sched/scheduler.py :: Scheduler.schedule()
│
├── [Phase 2: 调度 WAITING 请求]
│   ├── 对每个等待请求:
│   │
│   │   ┌─ Level 1: 本地 Prefix Cache Hit ─────────────────────────────────┐
│   │   │                                                                   │
│   │   │   kv_cache_manager.get_computed_blocks(request)                   │
│   │   │   └── vllm/vllm/v1/core/kv_cache_manager.py :: get_computed_blocks()
│   │   │       └── coordinator.find_longest_cache_hit(block_hashes, max_length)
│   │   │           └── block_pool.get_cached_block(block_hash, group_ids)  │
│   │   │               └── 查找 cached_block_hash_to_block dict           │
│   │   │   → 返回 num_computed_tokens (本地缓存命中的 token 数)           │
│   │   └──────────────────────────────────────────────────────────────────┘
│   │
│   │   ┌─ Level 2: 外部缓存 Hit (LMCache) ───────────────────────────────┐
│   │   │                                                                   │
│   │   │   connector.get_num_new_matched_tokens(request, num_local)        │
│   │   │   └── vllm/vllm/distributed/kv_transfer/kv_connector/v1/         │
│   │   │       lmcache_connector.py :: LMCacheConnectorV1                  │
│   │   │           .get_num_new_matched_tokens()                           │
│   │   │       └── self._lmcache_engine.get_num_new_matched_tokens()       │
│   │   │           └── LMCache/lmcache/integration/vllm/                   │
│   │   │               vllm_v1_adapter.py :: lookup() → cache_engine.lookup()
│   │   │               └── storage_manager.batched_contains(keys)          │
│   │   │   → 返回 num_external_computed_tokens                            │
│   │   └──────────────────────────────────────────────────────────────────┘
│   │
│   │   total_computed = local_cache_hits + external_cache_hits
│   │   → 只需要计算 len(tokens) - total_computed 个新 token
```

### 1.3 触发 KV Cache Loading：从 vLLM 到 LMCache 的调用链

```
vllm/vllm/v1/core/sched/scheduler.py :: Scheduler.schedule()
│
├── [1] connector.update_state_after_alloc(request, blocks, ext_tokens)
│   └── vllm/.../lmcache_connector.py :: LMCacheConnectorV1.update_state_after_alloc()
│       └── 记录 load_spec (需要加载的 GPU blocks 和 tokens)
│
├── [2] connector.build_connector_meta(scheduler_output)
│   └── vllm/.../lmcache_connector.py :: LMCacheConnectorV1.build_connector_meta()
│       └── 打包所有 load/save 操作到 KVConnectorMetadata
│
├── [3] SchedulerOutput (含 kv_connector_metadata) → 发送到 Worker 进程
│
└── vllm/vllm/v1/worker/gpu_model_runner.py :: ModelRunner.execute_model()
    │
    ├── [4] KVConnectorModelRunnerMixin.maybe_setup_kv_connector(scheduler_output)
    │   │   └── vllm/.../kv_connector_model_runner_mixin.py
    │   ├── kv_connector.bind_connector_metadata(metadata)
    │   └── kv_connector.start_load_kv(forward_context)
    │       └── vllm/.../lmcache_connector.py :: LMCacheConnectorV1.start_load_kv()
    │           └── LMCache/lmcache/integration/vllm/vllm_v1_adapter.py
    │               └── cache_engine.retrieve(tokens, kvcaches, slot_mapping)
    │                   ← 实际数据传输开始 (详见 2.3)
    │
    ├── [5] 对每个 attention layer:
    │   ├── kv_connector.wait_for_layer_load(layer_name)   ← 确保该层 KV 数据已就绪
    │   └── kv_connector.save_kv_layer(layer_name, ...)    ← 保存新计算的 KV
    │
    ├── [6] kv_connector.wait_for_save()                   ← 确保异步保存完成
    │
    └── [7] kv_connector.get_finished(finished_req_ids)
        └── 返回 (finished_sending, finished_recving) → KVConnectorOutput
            → Scheduler.update_from_output() 处理完成状态
```

---

## 2. 压缩 KV Cache 使用方式

### 2.1 配置文件 `lm_comp.yaml`

```yaml
chunk_size: 256                    # Token 分块大小，每 256 token 为一个 KV chunk
local_cpu: true                    # 启用 CPU 后端 (热缓存)
max_local_cpu_size: 1              # CPU 最大内存 1 GB
local_disk: "file://./local_disk/" # 启用磁盘后端
max_local_disk_size: 100.0         # 磁盘最大 100 GB
use_layerwise: false               # 非逐层模式
save_decode_cache: True            # 保存 decode 阶段 KV cache

extra_config:
  enable_kv_compression: true      # ← 关键：启用压缩后端 (替换普通 CPU/Disk 后端)
  kv_compressor: "dietgpu"         # 使用 DietGPU 压缩器 (非 cachegen)
  enable_gpu_offload_buffer: true  # GPU 侧 offload buffer (store 时减少 GPU→CPU 拷贝开销)
```

**关键机制**：当 `enable_kv_compression: true` 时，`StorageManager` 在工厂方法中实例化 `CompressedLocalCPUBackend` 和 `CompressedLocalDiskBackend`，替换普通的 `LocalCPUBackend` / `LocalDiskBackend`。这是 drop-in 替换，上层代码无感知。

### 2.2 测试文件 `LMCache/test_retrieve_performance.py`

| 函数 | 作用 |
|------|------|
| `create_cache_engine()` | 创建 `LMCacheEngine`，配置 Qwen3-1.7B 形状 `(16,2,256,16,128)`，使用 `MockGPUConnector`（跳过真实 GPU paged-buffer 写入），预存 N 个 chunk（`torch.normal` 随机数据） |
| `profile_retrieve()` | 运行 `cache_engine.retrieve()` 循环，warmup 后收集 mean/std/min/max 延迟 |
| `main()` | 支持 `--compare-compression` 模式，对比压缩 vs 未压缩 retrieve 延迟和开销 |

**测试数据路径**：

```
create_cache_engine() → cache_engine.store() 预存 chunks
    ↓
profile_retrieve() → cache_engine.retrieve() 反复取回
    ↓
对比压缩/未压缩的时间差异
```

### 2.3 压缩后端 Load/Offload 调用链

#### Offload (Store) 调用链

```
cache_engine.store(tokens, kv_cache)
│   LMCache/lmcache/v1/cache_engine.py :: store() [line 285]
│
├── token_database.process_tokens(tokens, mask) → yields (start, end, key) per chunk
│
├── storage_manager.allocate() → 分配 CPU MemoryObj
│
├── gpu_connector.batched_from_gpu(memory_objs, starts, ends)
│   └── LMCache/lmcache/v1/gpu_connector.py :: batched_from_gpu()
│       └── 从 vLLM paged GPU buffer 拷贝 KV 到 MemoryObj tensors
│
└── storage_manager.batched_put(keys, memory_objs)
    │   LMCache/lmcache/v1/storage_backend/storage_manager.py
    │
    ├── CompressedLocalCPUBackend.batched_submit_put_task(keys, memory_objs)
    │   │   compressed_local_cpu_backend.py
    │   │
    │   ├── [DietGPU batched compress]:
    │   │   _batched_submit_put_task_dietgpu()
    │   │   ├── torch.ops.dietgpu.compress_data_simple(ts_in=tensors)  ← GPU 压缩
    │   │   ├── PinnedBufferPool.allocate() → pool_buffer (预分配 pinned CPU buffer)
    │   │   ├── pool_buffer.copy_(compressed_gpu, non_blocking=True)   ← GPU→CPU DMA
    │   │   └── compressed_cache[key] = CompressedCacheEntry(data=pool_buffer)
    │   │
    │   └── [DietGPU layer-grouped]:
    │       _submit_put_task_layer_grouped()
    │       ├── 按 KV 维度和 layer_group 分组
    │       ├── torch.ops.dietgpu.compress_data_simple(ts_in=groups)
    │       ├── PinnedBufferPool.allocate(), copy 压缩数据
    │       └── 存储 CompressedCacheEntry (含 group_sizes/segment_offsets)
    │
    └── CompressedLocalDiskBackend.batched_submit_put_task_from_entries(keys, entries)
        │   compressed_local_disk_backend.py
        │   ← 复用 CPU 后端的已压缩 entries，避免二次压缩！
        │
        └── submit_put_task_from_entry() → _serialize_entry() → _async_save_to_disk()
            └── 写入 .cmp 文件
```

#### Load (Retrieve) 调用链

```
cache_engine.retrieve(tokens, mask, **kwargs)
│   LMCache/lmcache/v1/cache_engine.py :: retrieve() [line 714]
│
├── _process_tokens_internal(tokens, mask, ret_mask)  [line 1516]
│   │
│   ├── token_database.process_tokens() → yields (start, end, key) per chunk
│   │
│   ├── storage_manager.get_block_mapping(chunk_infos)
│   │   └── 按优先级检查每个 backend: CPU → Disk
│   │
│   └── storage_manager.batched_get(keys, location)
│       │
│       └── CompressedLocalCPUBackend.batched_get_blocking(keys)
│           │   compressed_local_cpu_backend.py
│           │
│           ├── [收集 CompressedCacheEntry] (under cpu_lock)
│           │
│           ├── [若 dietgpu_streaming + 多 entries]:
│           │   _batched_decompress_streamed()  [line 578]
│           │   ├── 双缓冲流水线 (IO stream + Compute stream)
│           │   ├── IO stream: pinned→GPU 拷贝 (entry.data → merged_gpu_buffer)
│           │   ├── Compute stream: torch.ops.dietgpu.decompress_data()
│           │   ├── CUDA Events 同步 (非 stream.synchronize)
│           │   └── 返回 List[TensorMemoryObj] (GPU tensors)
│           │
│           ├── [若单个 entry]:
│           │   _decompress_entry() 或 _decompress_grouped_entry()
│           │   ├── entry.data.to(device=cuda)                    ← pinned→GPU DMA
│           │   ├── torch.ops.dietgpu.decompress_data_simple()    ← ⚠️ 使用 _simple API
│           │   └── 返回 TensorMemoryObj
│           │
│           └── [若多 entries, 非 streaming]:
│               ├── 合并到一个连续 GPU buffer
│               ├── 单次 torch.ops.dietgpu.decompress_data() 调用
│               └── 返回 List[TensorMemoryObj]
│
└── gpu_connector.batched_to_gpu(memory_objs, starts, ends, **kwargs)
    │   LMCache/lmcache/v1/gpu_connector.py :: batched_to_gpu() [line 383]
    │
    └── ⚠️ 串行循环:
        with torch.cuda.stream(self.load_stream):
            for memory_obj, start, end in zip(...):
                self.to_gpu(memory_obj, start, end)  ← 逐个 scatter 到 paged KV buffer
        self.load_stream.synchronize()               ← 全量等待
```

---

## 3. 开销分析

### 3.1 基准对比

| 系统 | PCIe 带宽 | 压缩后 IO 带宽 | 相对损失 |
|------|-----------|----------------|----------|
| **SimBench/dietgpu_bench.py** (裸 DietGPU) | 55 GB/s | 80 GB/s | 基准 |
| **LMCache 存储后端** (无 vLLM) | 49 GB/s | 66 GB/s | PCIe -11%, 压缩IO -17% |
| **LMCache + vLLM** 完整路径 | 46 GB/s | 46 GB/s | PCIe -16%, 压缩IO -42% |

SimBench 之所以快，因为它：
- **复用 GPU/CPU buffer** (`CudaBufferPool` / `PinnedBufferPool` 预分配)
- **消除内存分配** (预热 PyTorch allocator，避免 `cudaMalloc`)
- **多 CUDA stream 并行** (compress/decompress 各用独立 stream)
- **使用 `compress_data` / `decompress_data`** API (非 `_simple` 版本，接受预分配 temp_mem)

### 3.2 开销来源详细分析

#### 🔴 开销 #1: `decompress_data_simple` vs `decompress_data` API 选择 [高影响 ~5-10%]

**位置**: `compressed_local_cpu_backend.py`, `_decompress_entry()` / `_decompress_grouped_entry()`

**问题**: 单 entry 路径使用 `decompress_data_simple()`，该 API 内部每次调用都分配 `StackDeviceMemory`（临时 scratch + 输出 buffer），触发 `cudaMalloc`。而 `_batched_decompress_streamed()` 正确使用了 `decompress_data()` + 预分配 `temp_mem`。

```python
# 问题代码 (单 entry 路径):
torch.ops.dietgpu.decompress_data_simple(...)  # 每次内部 cudaMalloc

# 正确代码 (streamed 路径):
torch.ops.dietgpu.decompress_data(
    ..., temp_mem=self._get_dietgpu_temp_mem(slot))  # 复用预分配 buffer
```

**优化方案**: 统一使用 `decompress_data()` + 预分配 temp_mem，消除单 entry 路径的 `_simple` 调用。

---

#### 🔴 开销 #2: GPU Connector `batched_to_gpu()` 串行循环 [高影响 ~5-10%]

**位置**: `LMCache/lmcache/v1/gpu_connector.py`, line 383-387

```python
def batched_to_gpu(self, memory_objs, starts, ends, **kwargs):
    with torch.cuda.stream(self.load_stream):
        for memory_obj, start, end in zip(memory_objs, starts, ends, strict=False):
            self.to_gpu(memory_obj, start, end, **kwargs)  # ← N 个独立 kernel launch
    self.load_stream.synchronize()                          # ← 全量阻塞
```

**问题**: 名为 "batched" 但实际串行执行。N 个 chunk 意味着 N 次独立 CUDA kernel launch + N 次 `slot_mapping` 切片。这是 **vLLM 集成后从 66→46 GB/s 下降的主要原因**。

**优化方案**:
1. 实现真正的 batched scatter kernel，一次 kernel 处理所有 chunk
2. 预拼接 slot_mapping，减少 per-chunk 切片开销
3. 或使用双缓冲：chunk N+1 H2D 与 chunk N scatter 重叠

---

#### 🔴 开销 #3: 每次 batched_get 调用中的 GPU 内存分配 [高影响 ~5-8%]

**位置**: `compressed_local_cpu_backend.py`, `_batched_decompress_streamed()` line 635-641

```python
# 每次 batched_get 都新分配:
merged_buffers[slot] = torch.empty(total_size, dtype=torch.uint8, device=device)  # H2D buffer
output_tensors = [
    torch.empty(entry.shape, dtype=entry.dtype, device=device)                    # 输出 buffer
    for entry in batch_entries
]
```

**问题**: 对比 SimBench 使用 `CudaBufferPool` 预分配并复用 buffer，LMCache 每次 retrieve 都调用 `torch.empty()`，触发 PyTorch CUDA allocator（可能退化为 `cudaMalloc`）。

**优化方案**: 
- 为 `merged_buffers` 和 `output_tensors` 建立 GPU buffer pool
- 仅在 buffer 不够大时重新分配（当前代码对 `merged_buffers` 已有条件分配 `if buffer_sizes[slot] < total_size`，但 `output_tensors` 没有）
- 参考 `SimBench/benchmarks/common.py :: CudaBufferPool` 实现

---

#### 🟡 开销 #4: `torch.cuda.synchronize()` 全局同步 [中等影响 ~2-4%]

**位置**: 
- `compressed_local_cpu_backend.py` line 860 (timed 路径结尾)
- `compressed_local_cpu_backend.py` line 1082 (store 压缩后)

**问题**: 全局 `torch.cuda.synchronize()` 会阻塞所有 GPU 工作（包括不相关的 model inference）。SimBench 使用 per-stream `s.synchronize()`。

**优化方案**: 替换为 stream-specific `stream.synchronize()` 或 CUDA event。

---

#### 🟡 开销 #5: `cpu_lock` 粗粒度锁竞争 [中等影响 ~2-5%]

**位置**: `compressed_local_cpu_backend.py`, line 248 定义, line 433/455/464/474/491/1018 使用

**问题**: 所有 `contains()`, `get_blocking()`, `submit_put_task()`, `evict()` 共享同一个 `threading.Lock()`。读操作（lookup/get）与写操作（put/evict）完全串行化。

**优化方案**:
1. 使用 `threading.RWLock`（读多写少模式）
2. 或分片锁（per-shard locking）减少竞争
3. 解压缩在锁外执行（当前实现正确，但 entry 收集仍在锁内）

---

#### 🟡 开销 #6: `_ensure_capacity()` 中 50ms sleep [高延迟尖峰]

**位置**: `compressed_local_cpu_backend.py`, `_ensure_capacity()`

```python
# 内存压力时:
self.cpu_lock.release()
time.sleep(0.05)    # ← 50ms 睡眠！ 最多 10 次 = 500ms 尖峰
self.cpu_lock.acquire()
```

**问题**: 当 CPU 缓存满时，eviction 失败会触发释放锁 + 50ms 睡眠循环。单次最多产生 500ms 延迟尖峰。

**优化方案**: 
- 移除 `time.sleep()`，改用 `threading.Condition` + `notify()`
- 或立即失败而非等待

---

#### 🟡 开销 #7: `PinnedBufferPool` 分配器开销 [低-中等影响 ~1-3%]

**位置**: `compressed_local_cpu_backend.py`, `PinnedBufferPool` 类

**问题**: 使用 first-fit 线性扫描 + `sort()` 排序 free list。大量 cached entries 时，free list 操作为 O(n log n)。

**优化方案**: 使用 buddy allocation 或 `sortedcontainers.SortedList`。

---

#### 🟡 开销 #8: vLLM Adapter 中 `slot_mapping` 同步拷贝 [低-中等影响 ~1-2%]

**位置**: `LMCache/lmcache/integration/vllm/vllm_v1_adapter.py`

```python
# TODO: have a pre-allocated buffer to hold the slot_mappings
slot_mapping = request.slot_mapping.to(self.device)  # ← 同步 CPU→GPU 拷贝
```

**问题**: 每个 request 的 `slot_mapping` tensor 单独做 H2D 拷贝，且是同步的。

**优化方案**: 预分配 GPU buffer，`copy_` + `non_blocking=True`。

---

#### 🟢 开销 #9: `StorageManager` 异步事件循环线程 [低影响 ~1-2%]

**位置**: `storage_manager.py`, line 237-260

**问题**: `StorageManager` 启动独立 asyncio 线程 + event loop。`freeze_lock`（asyncio.Lock）每次 backend 检查都获取。

**优化方案**: 同步路径 bypass event loop；`freeze_lock` 替换为 atomic flag。

---

#### 🟢 开销 #10: `allocate_and_copy_objects()` 串行循环 [低-中等影响 ~2-4%]

**位置**: `storage_manager.py`, `allocate_and_copy_objects()` line 72-112

**问题**: 非压缩后端的 put 路径逐个分配 + 逐个拷贝 + 最终 stream sync。

**优化方案**: 批量分配 + 双缓冲拷贝。

---

### 3.3 总结：开销排名与优化优先级

| 优先级 | 开销来源 | 估计影响 | 文件 | 修复难度 |
|--------|---------|---------|------|---------|
| **P0** | IO/Compute 未重叠（非 streaming 路径） | 10-15% | `compressed_local_cpu_backend.py` | 中 |
| **P0** | `batched_to_gpu()` 串行 scatter | 5-10% | `gpu_connector.py` | 高 |
| **P1** | `decompress_data_simple` 内部 cudaMalloc | 5-10% | `compressed_local_cpu_backend.py` | 低 |
| **P1** | 每次 retrieve 的 GPU buffer 重新分配 | 5-8% | `compressed_local_cpu_backend.py` | 中 |
| **P2** | `torch.cuda.synchronize()` 全局同步 | 2-4% | `compressed_local_cpu_backend.py` | 低 |
| **P2** | `cpu_lock` 粗粒度锁 | 2-5% | `compressed_local_cpu_backend.py` | 中 |
| **P2** | `_ensure_capacity()` 50ms sleep | 尖峰 500ms | `compressed_local_cpu_backend.py` | 低 |
| **P3** | `PinnedBufferPool` O(n) free list | 1-3% | `compressed_local_cpu_backend.py` | 中 |
| **P3** | `slot_mapping` 同步 H2D 拷贝 | 1-2% | `vllm_v1_adapter.py` | 低 |
| **P3** | `StorageManager` freeze_lock | 1-2% | `storage_manager.py` | 低 |

**关键洞察**：
- **55→49 GB/s 下降**（存储后端）主因：开销 #1(API选择), #3(GPU alloc), #5(锁竞争), #4(全局sync)
- **66→46 GB/s 下降**（加 vLLM 后 streamed 路径）主因：开销 #2(串行 scatter) + 所有 vLLM 集成开销 (#8 slot_mapping)
- **默认启用 `dietgpu_streaming=True`** + 修复 `batched_to_gpu()` 串行问题，预期可恢复到 ~75+ GB/s（存储后端）和 ~60+ GB/s（完整 vLLM 路径）
