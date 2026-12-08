# 实例启动配置 ServerArgs

> **这篇文档讲什么**：推理实例启动参数的模块分组方式、CLI / YAML / 环境变量的统一解析优先级，以及跨组兼容性校验归属。  
> **核心设计**：由 `ServerArgs` 统一解析一次并向下游传递只读配置；模块专有参数按组拆分注册，冲突校验遵循“谁引入限制谁维护”原则，在加载权重和分配显存前尽早报错。

## 分组与目录

整个实例共用的配置直接定义在 `ServerArgs`，模块专有配置按模块分组，有实际配置项时再加入：

```text
csrc/config/
├── server_args.{h,cpp}          # 实例级配置与各组配置，组织解析与校验
├── options.{h,cpp}              # 绑定外部名称，解析并转换类型
└── groups/
    ├── request_io_args.{h,cpp}
    ├── scheduler_args.{h,cpp}
    ├── kv_manager_args.{h,cpp}
    ├── kv_transfer_args.{h,cpp}
    ├── engine_args.{h,cpp}
    ├── monitor_args.{h,cpp}     # 旁路 HTTP 监控地址与指标开关
    └── parallel_args.{h,cpp}    # 多模块共享的并行配置
```

每组头文件用普通 C++ 结构体声明字段与默认值，配套 `.cpp` 实现注册和校验；新增字段只改所属组。其中 `engine` 分组（[engine_args.h](../../../csrc/config/groups/engine_args.h)）承接 `model_path`、`page_size`、`gpu_memory_utilization`、`max_model_len`、`max_blocks`、`dram_kv_gb`、`dram_kv_blocks`、`dram_kv_hugepage_size`、`dtype`、`cache_namespace` 及多卡 Python Worker 启动参数（`worker_python` / `master_addr` / `master_port` / `handshake_timeout_ms` / `shutdown_timeout_ms`）：`model_path` 非空时主程序自动经 `build_worker_launch_config()` 拉起完整 GPU Engine，留空保留轻量无 Engine 模式；`dram_kv_gb` / `dram_kv_blocks` 默认均为 `0`（不创建 L2 共享 DRAM 池），设正值时在握手期由 `Engine` 创建共享 `memfd` 并分发给各 Worker（其中 `dram_kv_gb` 表示**整机共享 DRAM 总预算**，TP 非共享分片模式下按分片数自动折算块数，多 DP 共享不重复计费）；`dram_kv_hugepage_size` 为枚举（`none` / `2MB` / `1GB`，默认 `none` 走常规 4 KiB 页），指定大页时强制走 Linux HugeTLB `memfd` 并禁止静默降级；`kv_manager` 分组（[kv_manager_args.h](../../../csrc/config/groups/kv_manager_args.h)）承接 `enable_watermark` 与分级水位配置（`hbm_high/low_watermark`、`dram_high/low_watermark`、`max_demote_per_step`、`max_drop_per_step`），开启时为 `KVLayout` 装配 `WatermarkLruPolicy` 驱动 L1↔L2 迁址闭环。

## 解析与取用

`ServerArgs::parse()` 创建默认配置和临时 `Options`，注册实例级字段并显式调用各组 `register_*_args()`：

- **`add_arg`**：同时支持 YAML（根键为实例级、分组内为模块级）与命令行参数，两者同时指定时**以命令行优先**。
- **`add_env`**：从进程环境变量读取（即使使用 YAML 启动仍生效）。

校验通过后主程序将只读配置传给各模块，多模块共用并行拓扑时共享同一份 `ParallelArgs`，各 rank Python Worker 启动时接收所需副本。

## 互斥与兼容性校验

解析完成后统一调用各组校验，在加载权重和分配 KV 前尽早报出冲突项与原因：

| 规则范围 | 归属 |
| --- | --- |
| 同组内互斥模式或参数 | 互斥模式优先用枚举表达，其余写在本组 `*_args.cpp` |
| 跨组功能组合限制 | 由引入限制的功能维护（只读接收涉及的配置组），规则变多可拆独立校验文件；例如当前运行时仅支持单 DP 或 MoE EP 锁步多 DP，`dp_size > 1 && ep_size == 1` 在 `ServerArgs::parse` 与 `InstanceRuntime` 构造期 fail-fast 报错 |
| 功能与后端/硬件兼容性 | 后端声明支持的能力，功能侧查询所选后端判断 |
