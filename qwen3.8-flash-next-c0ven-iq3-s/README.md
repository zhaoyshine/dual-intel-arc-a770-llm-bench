# Qwen3.8 Flash-Next — c0ven on two Arc A770s

[中文](README_zh.md)

c0ven publishes only Docker images. These scripts repeat its build steps on this Fedora host: sources from
`opt/c0ven` (that checkout is yours to manage), ggml from `opt/llama.cpp` — `build.sh` refuses it unless its
git HEAD is the pinned `LLAMA_COMMIT`, llama.cpp@3cf03257 as the image has it — and Python packages with
uv 0.12.22 in `.venv`.

## Use

```bash
make build    # compile into build/<C0VEN_NAME>/, AOT kernels for acm-g10
make start    # serve on 127.0.0.1:8080
make bench-prompt   # inference speed benchmark: long-prompt prefill
make bench-decode   # inference speed benchmark: short-prompt decode
make e2e-test       # five-turn conversation compared verbatim with e2e.json
```

`C0VEN_NAME` in `config.sh` picks the `opt/` checkout and its build directory; `.venv` and `cache/` are shared.

The system needs `oneapi-level-zero-devel`, `intel-ocloc` (26.35 here; c0ven pins 26.40) and python3.14.

## What Xe-HPG needs

`opt/c0ven` carries the Alchemist support (ADR-0082): `ENGINE_AOT_DEVICES` names `acm-g10`, `acm-g11` and `acm-g12`
beside the Battlemage chips, `gemm_hpg.cl`, `prompt_attn_hpg.cl` and `vision_attn_hpg.cl` hold the 8-lane XMX forms,
and `ze::Card::is_hpg()` switches the runtime paths — host-event decode list splits instead of EU polling of host
flags, cache-line flushes across written staging ranges, and CPU-mapped 1D prompt staging instead of 2D arena copies.
Cross-card exchanges fall back to pinned host memory when peer access is absent (ADR-0080).

`start.sh` sets `ENGINE_NO_P2P=1` so the core skips its peer probe: `zeDeviceCanAccessPeer` is true on this Zen 3
host, and the probe's copy-engine BAR-to-BAR transfer is the thing that resets the machine.

Vision loads: `mmproj-Qwen3.8-Flash-Next-BF16.gguf` sits beside the model and `config.sh` passes no `--no-vision`;
the image encoder has an Alchemist build.

## Results

Each command starts its own server once and stops it at the end; a service already listening on 127.0.0.1:8080
makes the command exit. Every subcommand passes `--engine-arg=--deterministic`, so the expert set is fixed at load.

The speed commands run five times each and report the median and range. IQ3_S: **Prompt 518.2 tok/s** median on a
15,914-token prompt (range 503.2-519.2, first token 30.65-31.63 s) and **Decode 21.6 tok/s** median from a short
prompt at 1,024 tokens (range 16.8-22.9). Timing is at the client: prompt tokens over the time to the first chunk,
the tokens after the first over the time from the first chunk to the last.

`make e2e-test` adds `ENGINE_CPU_WORKERS=1`, which keeps the token sums reproducible across processes, and replays
the five-turn conversation in `e2e.json`; every answer and every turn's prompt growth must agree. Expectations are
tied to the model file, the c0ven commit and the build, so re-record them with `python3 bench.py e2e --record`
after any of those change.
