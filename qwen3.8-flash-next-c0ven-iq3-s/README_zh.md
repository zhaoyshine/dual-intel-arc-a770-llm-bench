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

每条命令只启动一次服务并在结束时停掉；127.0.0.1:8080 上已有服务时命令直接退出。只有 `make e2e-test` 带
`--engine-arg=--deterministic`，其专家集在加载时固定。

测速子命令默认各跑N次（`bench.py` 的 `DEFAULT_RUNS`），IQ3_S 的下表列出每次结果和中位数。计时在客户端：prompt 用提示 token 数除到首个 chunk 的时间，
decode 用首 token 之后的 token 数除首个到最后一个 chunk 的时间。

| c0ven 分支             | 用例   | 输入                | 输出        | 中位数      | Runs                                                 | 首 token      |
| ---------------------- | ------ | ------------------- | ----------- | ----------- | ---------------------------------------------------- | ------------- |
| main                   | Prompt | 15,911-15,917 token | 1 token     | 377.1 tok/s | 377.2 / 379.7 / 376.7 / 376.8 / 377.1 tok/s          | 41.91-42.25 s |
| main                   | Decode | 90-95 token         | 1,024 token | 20.8 tok/s  | 20.3 / 20.8 / 24.1 / 19.8 / 23.6 tok/s               | —             |
| alchemist（`bc6b134`） | Prompt | 15,914-15,916 token | 1 token     | 579.3 tok/s | 605.4 / 608.6 / 579.3 / 551.9 / 568.6 tok/s          | 26.15-28.84 s |
| alchemist（`bc6b134`） | Decode | 106-107 token       | 1,024 token | 30.2 tok/s  | 30.8 / 29.6 / 30.2 / 32.0 / 29.5 tok/s               | —             |
| alchemist（`f0960b6`） | Prompt | 7,992-7,997 token   | 1 token     | 613.1 tok/s | 616.3 / 613.1 / 599.5 tok/s                          | 12.97-13.34 s |
| alchemist（`f0960b6`） | Decode | 105-108 token       | 2,048 token | 48.5 tok/s  | 40.1 / 46.6 / 48.5 / 46.9 / 50.2 / 48.9 / 51.9 tok/s | —             |

`make e2e-test` 额外设 `ENGINE_CPU_WORKERS=1`，让 token 求和跨进程可复现，重放 `e2e.json` 的五轮连续对话；
每个回答和每轮 prompt 的增量都必须一致。期望值绑定模型文件、c0ven commit 和编译结果，任一变化后用
`python3 bench.py e2e --record` 重新录制。
