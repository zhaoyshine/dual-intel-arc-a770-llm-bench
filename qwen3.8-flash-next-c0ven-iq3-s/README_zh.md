# Qwen3.8 Flash-Next — 双 Arc A770 上的 c0ven

[English](README.md)

c0ven 官方只发 Docker 镜像，这里把它的构建步骤搬到本机 Fedora：源码在本目录 `opt/c0ven`（这份 checkout 的版本由你
自己管理），ggml 用 `opt/llama.cpp`，`build.sh` 校验它的 git HEAD 等于 c0ven 引用的 `LLAMA_COMMIT`
（llama.cpp@3cf03257，与官方镜像一致）；Python 依赖用 uv 0.12.22 装进本目录 `.venv`。

## 使用

```bash
make build    # 编译，产物在 build/<C0VEN_NAME>/，AOT kernel 目标 acm-g10
make start    # 启动服务 (127.0.0.1:8080)
make bench-prompt   # 推理速度基准：长提示 prefill
make bench-decode   # 推理速度基准：短提示纯 decode
make e2e-test       # 五轮连续对话，逐字比对 e2e.json
```

切变体只改 `config.sh` 的 `C0VEN_NAME`，它决定 `opt/` 下的源码目录和 build 目录；`.venv` 与 `cache/` 共用。

系统依赖：`oneapi-level-zero-devel`、`intel-ocloc`（本机 26.35，c0ven 钉 26.40）、python3.14。

## Xe-HPG 需要的是什么

opt/c0ven 自带 Alchemist 支持（ADR-0082）：`ENGINE_AOT_DEVICES` 默认含 `acm-g10`、`acm-g11`、`acm-g12`，
`gemm_hpg.cl`、`prompt_attn_hpg.cl`、`vision_attn_hpg.cl` 是 8-lane XMX 的版本，`ze::Card::is_hpg()` 切换运行时路径
——decode 命令表按 host event 切分（不再让 EU 轮询 host flag）、写过的 staging 区间做 cache line flush、prompt
staging 走 CPU 映射的 1D 拷贝（不再用 2D arena 拷贝）。跨卡 peer access 不可用时退回 pinned host 内存（ADR-0080）。

`start.sh` 设 `ENGINE_NO_P2P=1`，core 因此跳过 peer 探测：本机 Zen 桥的 `zeDeviceCanAccessPeer` 为真，探测里的
copy-engine BAR-to-BAR 传输会让整机复位。

视觉已加载：`mmproj-Qwen3.8-Flash-Next-BF16.gguf` 放在模型目录里，`config.sh` 不再传 `--no-vision`；vision 模块有 Alchemist 版本。

## 结果

每条命令只启动一次服务并在结束时停掉；127.0.0.1:8080 上已有服务时命令直接退出。所有子命令都带
`--engine-arg=--deterministic`，专家集在加载时固定。

测速子命令各跑五次，报中位数和范围。IQ3_S：**Prompt 518.2 tok/s**（中位数，15914-token 提示，范围
503.2-519.2，首 token 30.65-31.63s）、**Decode 21.6 tok/s**（中位数，短提示、1024 token，范围 16.8-22.9）。
计时在客户端：prompt 用提示 token 数除到首个 chunk 的时间，decode 用首 token 之后的 token 数除首个到最后一个
chunk 的时间。

`make e2e-test` 额外设 `ENGINE_CPU_WORKERS=1`，让 token 求和跨进程可复现，重放 `e2e.json` 的五轮连续对话；
每个回答和每轮 prompt 的增量都必须一致。期望值绑定模型文件、c0ven commit 和编译结果，任一变化后用
`python3 bench.py e2e --record` 重新录制。
