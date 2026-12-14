#!/usr/bin/env python3
"""c0ven 推理速度基准与多轮对话校验: 每个子命令自起一次服务, 测完停掉。"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_START = str(SCRIPT_DIR / "start.sh")
E2E_FIXTURE = SCRIPT_DIR / "e2e.json"
CACHE_DIR = SCRIPT_DIR / "cache"
DETERMINISTIC = ("--engine-arg=--deterministic",)
EXPECTED_EXPERTS = 180
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_RUNS = 2
# 环境变量覆盖: BENCH_PROMPT_LINES=880 回到 16k, BENCH_DECODE_TOKENS=1024 回到 1024
# DEFAULT_PROMPT_LINES = 880
DEFAULT_PROMPT_LINES = int(os.environ.get("BENCH_PROMPT_LINES", 440))
# DEFAULT_DECODE_TOKENS = 1024
DEFAULT_DECODE_TOKENS = int(os.environ.get("BENCH_DECODE_TOKENS", 2048))
DEFAULT_E2E_TOKENS = 128
HEALTH_TIMEOUT = 600
HEALTH_INTERVAL = 1
TERM_GRACE = 60
REQUEST_TIMEOUT = 3600
FINISHES = ("stop", "length")


@dataclass(frozen=True)
class RunResult:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    ttft: float
    prompt_tok_s: float
    decode_tok_s: float
    text: str
    finish: str | None


def build_prompt(lines: int, tail: str) -> str:
    nonce = secrets.token_hex(8)
    body = "\n".join(f"Line {i:04d}: the quick brown fox jumps over the lazy dog."
                     for i in range(lines))
    return f"{nonce}\n{body}\n{tail}"


def stream_chat(base_url: str, model: str, messages: list[dict],
                max_tokens: int, enable_thinking: bool | None = None) -> RunResult:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    sent = time.perf_counter()
    arrivals: list[float] = []
    content: list[str] = []
    usage: dict = {}
    finish: str | None = None
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if delta.get("tool_calls"):
                    piece += json.dumps(delta["tool_calls"], sort_keys=True)
                finish = choice.get("finish_reason") or finish
                if piece:
                    arrivals.append(time.perf_counter() - sent)
                if delta.get("content"):
                    content.append(delta["content"])
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if not prompt_tokens:
        raise RuntimeError("响应里没有 usage, 需要 stream_options.include_usage")
    completion = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft = arrivals[0] if arrivals else float("nan")
    span = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    return RunResult(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion,
        cached_tokens=cached,
        ttft=ttft,
        prompt_tok_s=prompt_tokens / ttft if ttft else float("nan"),
        decode_tok_s=(completion - 1) / span if span and completion > 1 else float("nan"),
        text="".join(content),
        finish=finish,
    )


def healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def check_experts(base_url: str) -> None:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=30) as resp:
        engine = json.loads(resp.read())["engine"]
    actual = int(engine["experts_cached"])
    if actual != EXPECTED_EXPERTS:
        sys.exit(f"错误: 每层专家 {actual} 个, 期望 {EXPECTED_EXPERTS}; "
                 "设 BENCH_EXPERTS 可改期望")
    print(f"== 每层专家 {actual} ==")


def clear_plan_cache() -> None:
    for pattern in ("cost-*", "working-*"):
        for path in CACHE_DIR.glob(pattern):
            path.unlink()


@contextmanager
def server(base_url: str, cmd: list[str], env: dict[str, str] | None = None,
           check: bool = True) -> Iterator[None]:
    if healthy(base_url):
        sys.exit(f"错误: {base_url} 已有服务在跑; benchmark 自己启动服务, 先停掉它")
    clear_plan_cache()
    print(f"== 启动服务: {shlex.join(cmd)} ==")
    started = time.monotonic()
    proc = subprocess.Popen(cmd, env={**os.environ, **(env or {})},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = started + HEALTH_TIMEOUT
        while time.monotonic() < deadline:
            if healthy(base_url):
                break
            if proc.poll() is not None:
                sys.exit("错误: 服务进程已退出, 请手动运行启动命令查看输出")
            time.sleep(HEALTH_INTERVAL)
        else:
            sys.exit(f"错误: 服务 {HEALTH_TIMEOUT}s 内未就绪")
        print(f"== 就绪, 加载 {time.monotonic() - started:.1f} s ==")
        if check:
            check_experts(base_url)
        yield
    finally:
        print("== 停止本次启动的服务 ==")
        proc.terminate()
        try:
            proc.wait(timeout=TERM_GRACE)
        except subprocess.TimeoutExpired:
            proc.kill()
            print(f"警告: 服务 {TERM_GRACE}s 未退出, 已强制结束", file=sys.stderr)


def check_cache(r: RunResult) -> None:
    if r.cached_tokens > max(r.prompt_tokens // 100, 8):
        sys.exit(f"错误: 本轮 {r.cached_tokens}/{r.prompt_tokens} tok 命中前缀缓存, "
                 "prompt 速度不可信; 确认每次提示首 token 不同")


def summarize(values: list[float]) -> None:
    values = sorted(v for v in values if v == v)
    if not values:
        print("  无有效数据")
        return
    print(f"  中位 {statistics.median(values):,.1f} tok/s, "
          f"范围 {values[0]:,.1f}-{values[-1]:,.1f} tok/s")


def bench_prompt(base_url: str, model: str, lines: int, tail: str,
                 runs: int) -> None:
    print(f"== prompt (长提示 prefill, {lines} 行) ({runs} 次) ==")
    values: list[float] = []
    for i in range(runs):
        r = stream_chat(base_url, model,
                        [{"role": "user", "content": build_prompt(lines, tail)}], 1)
        check_cache(r)
        values.append(r.prompt_tok_s)
        print(f"  run {i + 1}: prompt {r.prompt_tokens} tok "
              f"(cached {r.cached_tokens}), completion {r.completion_tokens} tok, "
              f"首 token {r.ttft:.2f} s, prompt {r.prompt_tok_s:,.1f} tok/s")
    print(f"  prompt (prompt {r.prompt_tokens} tok)")
    summarize(values)


def bench_decode(base_url: str, model: str, tail: str, max_tokens: int,
                 runs: int) -> None:
    print(f"== decode (短提示纯 decode, max_tokens={max_tokens}) ({runs} 次) ==")
    values: list[float] = []
    for i in range(runs):
        r = stream_chat(base_url, model,
                        [{"role": "user", "content": build_prompt(1, tail)}], max_tokens)
        values.append(r.decode_tok_s)
        shown = ("n/a" if r.decode_tok_s != r.decode_tok_s
                 else f"{r.decode_tok_s:,.1f} tok/s")
        print(f"  run {i + 1}: prompt {r.prompt_tokens} tok "
              f"(cached {r.cached_tokens}), completion {r.completion_tokens} tok, "
              f"decode {shown}")
    print("  decode")
    summarize(values)


def load_fixture(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"错误: 找不到 {path}; 先用 --record 生成")
    fixture = json.loads(path.read_text())
    if len(fixture.get("turns") or []) < 2:
        sys.exit(f"错误: {path} 至少要两轮对话")
    return fixture


def bench_e2e(base_url: str, model: str, fixture: dict, record: bool) -> None:
    turns = fixture["turns"]
    max_tokens = int(fixture.get("max_tokens", DEFAULT_E2E_TOKENS))
    history: list[dict] = []
    results: list[RunResult] = []
    failures = 0
    print(f"== e2e: 连续对话 {len(turns)} 轮 ==")
    for i, turn in enumerate(turns):
        messages = [*history, {"role": "user", "content": turn["user"]}]
        r = stream_chat(base_url, model, messages, max_tokens, enable_thinking=False)
        results.append(r)
        expected = r.text if record else turn.get("expected", "")
        ok = r.text == expected and r.finish in FINISHES
        if not ok:
            failures += 1
        print(f"  turn {i + 1}: prompt {r.prompt_tokens} tok, "
              f"completion {r.completion_tokens} tok, finish {r.finish}, "
              f"{'记录' if record else ('一致' if ok else '不一致')}")
        if not record and r.text != expected:
            print(f"    期望: {expected!r}")
            print(f"    实际: {r.text!r}")
        turn["expected"] = expected
        history = [*messages, {"role": "assistant", "content": r.text}]
    if record:
        fixture["turns"] = turns
        E2E_FIXTURE.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n")
        print(f"== 已写入 {E2E_FIXTURE} ==")
        return
    deltas = [r.prompt_tokens - p.prompt_tokens - p.completion_tokens
              for p, r in zip(results, results[1:])]
    spread = max(deltas) - min(deltas)
    if spread > 2:
        failures += 1
        print(f"  增量不一致: 每轮 prompt_tokens - 上一轮 prompt_tokens - 上一轮 completion_tokens "
              f"= {deltas}")
    else:
        print(f"  增量一致 ({deltas}, 模板边界差 {spread} tok)")
    if failures:
        sys.exit(f"错误: e2e 失败 {failures} 项")
    print("== e2e 通过 ==")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default="default")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--start", default=DEFAULT_START, metavar="CMD",
                        help="服务启动命令, 额外 engine 参数会追加在后面")


def run_prompt(args: argparse.Namespace) -> None:
    tail = "Write a detailed story about a fox."
    with server(args.base_url, shlex.split(args.start), check=False):
        warm = stream_chat(args.base_url, args.model,
                           [{"role": "user", "content": build_prompt(args.prompt_lines, tail)}], 1)
        print(f"== warmup: prompt {warm.prompt_tokens} tok, "
              f"cached {warm.cached_tokens}, 首 token {warm.ttft:.2f} s, "
              f"prompt {warm.prompt_tok_s:,.1f} tok/s ==")
        bench_prompt(args.base_url, args.model, args.prompt_lines, tail, args.runs)


def run_decode(args: argparse.Namespace) -> None:
    tail = "Write a detailed story about a fox, at least 10,000 words in length."
    with server(args.base_url, shlex.split(args.start), check=False):
        warm = stream_chat(args.base_url, args.model,
                           [{"role": "user", "content": build_prompt(1, tail)}], 1)
        print(f"== warmup: prompt {warm.prompt_tokens} tok, "
              f"cached {warm.cached_tokens} ==")
        bench_decode(args.base_url, args.model, tail, args.decode_tokens, args.runs)


def run_e2e(args: argparse.Namespace) -> None:
    with server(args.base_url, shlex.split(args.start) + list(DETERMINISTIC),
                env={"ENGINE_CPU_WORKERS": "1"}):
        fixture = load_fixture(E2E_FIXTURE if args.fixture is None else Path(args.fixture))
        bench_e2e(args.base_url, args.model, fixture, args.record)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="c0ven 推理速度基准与多轮对话校验 "
                    "(纯标准库 Python)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prompt = sub.add_parser("prompt", help="长提示 prefill 速度")
    add_common_args(p_prompt)
    p_prompt.add_argument("--prompt-lines", type=int, default=DEFAULT_PROMPT_LINES,
                          help="长提示行数 (每行约 18 token, 228 行 ≈ 4k)")
    p_prompt.set_defaults(func=run_prompt)

    p_decode = sub.add_parser("decode", help="短提示纯 decode 速度")
    add_common_args(p_decode)
    p_decode.add_argument("--decode-tokens", type=int, default=DEFAULT_DECODE_TOKENS,
                          help="纯 decode 的 max_tokens")
    p_decode.set_defaults(func=run_decode)

    p_e2e = sub.add_parser("e2e", help="连续对话逐字比对")
    add_common_args(p_e2e)
    p_e2e.add_argument("--fixture", default=None,
                       help=f"对话与期望回答, 默认 {E2E_FIXTURE.name}")
    p_e2e.add_argument("--record", action="store_true",
                       help="把本次真实回答写回 fixture")
    p_e2e.set_defaults(func=run_e2e)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
