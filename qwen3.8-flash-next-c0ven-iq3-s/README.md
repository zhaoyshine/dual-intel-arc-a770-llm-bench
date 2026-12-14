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
makes the command exit. Only `make e2e-test` passes `--engine-arg=--deterministic`, so the expert set is fixed at load there.

The speed commands run N times each by default (`DEFAULT_RUNS` in `bench.py`); the table lists every run and the median for IQ3_S. Timing is at the client:
prompt tokens over the time to the first chunk, the tokens after the first over the time from the first chunk to the last.

| c0ven branch          | Run    | Input             | Output    | Median      | Runs                                                 | First token   |
| --------------------- | ------ | ----------------- | --------- | ----------- | ---------------------------------------------------- | ------------- |
| main                  | Prompt | 15,911-15,917 tok | 1 tok     | 377.1 tok/s | 377.2 / 379.7 / 376.7 / 376.8 / 377.1 tok/s          | 41.91-42.25 s |
| main                  | Decode | 90-95 tok         | 1,024 tok | 20.8 tok/s  | 20.3 / 20.8 / 24.1 / 19.8 / 23.6 tok/s               | —             |
| alchemist (`bc6b134`) | Prompt | 15,914-15,916 tok | 1 tok     | 579.3 tok/s | 605.4 / 608.6 / 579.3 / 551.9 / 568.6 tok/s          | 26.15-28.84 s |
| alchemist (`bc6b134`) | Decode | 106-107 tok       | 1,024 tok | 30.2 tok/s  | 30.8 / 29.6 / 30.2 / 32.0 / 29.5 tok/s               | —             |
| alchemist (`f0960b6`) | Prompt | 7,992-7,997 tok   | 1 tok     | 613.1 tok/s | 616.3 / 613.1 / 599.5 tok/s                          | 12.97-13.34 s |
| alchemist (`f0960b6`) | Decode | 105-108 tok       | 2,048 tok | 48.5 tok/s  | 40.1 / 46.6 / 48.5 / 46.9 / 50.2 / 48.9 / 51.9 tok/s | —             |

`make e2e-test` adds `ENGINE_CPU_WORKERS=1`, which keeps the token sums reproducible across processes, and replays
the five-turn conversation in `e2e.json`; every answer and every turn's prompt growth must agree. Expectations are
tied to the model file, the c0ven commit and the build, so re-record them with `python3 bench.py e2e --record`
after any of those change.
