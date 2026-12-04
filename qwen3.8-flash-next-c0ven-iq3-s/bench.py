#!/usr/bin/env python3
"""c0ven 推理速度基准: 速度取服务端 usage, 每轮换提示首 token 避开前缀缓存。"""
from __future__ import annotations

import argparse
import json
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
from typing import Iterator

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_RUNS = 3
DEFAULT_PP_LINES = 880
DEFAULT_TG_TOKENS = 1024
HEALTH_TIMEOUT = 120
TERM_GRACE = 60
REQUEST_TIMEOUT = 3600


@dataclass(frozen=True)
class RunResult:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    pp_tok_s: float
    tg_tok_s: float


def build_prompt(lines: int, tail: str) -> str:
    nonce = secrets.token_hex(8)
    body = "\n".join(f"Line {i:04d}: the quick brown fox jumps over the lazy dog."
                     for i in range(lines))
    return f"{nonce}\n{body}\n{tail}"


def stream_chat(base_url: str, model: str, prompt: str,
                max_tokens: int) -> RunResult:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
    if not usage.get("prompt_tokens"):
        raise RuntimeError("响应里没有 usage, 需要 stream_options.include_usage")
    pp = usage.get("prompt_tokens_per_sec")
    if pp is None:
        raise RuntimeError("服务端 usage 未回传 prompt_tokens_per_sec, 无法给出 pp")
    completion = int(usage["completion_tokens"])
    tg = usage.get("completion_tokens_per_sec")
    if tg is None:
        tg = float("nan") if completion <= 1 else None
        if tg is None:
            raise RuntimeError("服务端 usage 未回传 completion_tokens_per_sec, 无法给出 tg")
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    return RunResult(
        prompt_tokens=int(usage["prompt_tokens"]),
        completion_tokens=completion,
        cached_tokens=cached,
        pp_tok_s=float(pp),
        tg_tok_s=float(tg),
    )


def healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


@contextmanager
def server(base_url: str, start_cmd: str | None) -> Iterator[None]:
    if healthy(base_url):
        print(f"== 复用已在跑的服务 {base_url} ==")
        yield
        return
    if not start_cmd:
        sys.exit(f"错误: {base_url} 上没有服务, "
                 "用 --start CMD 启动 (如 --start ./start.sh)")
    print(f"== 启动服务: {start_cmd} ==")
    proc = subprocess.Popen(shlex.split(start_cmd),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + HEALTH_TIMEOUT
        while time.monotonic() < deadline:
            if healthy(base_url):
                break
            if proc.poll() is not None:
                sys.exit("错误: 服务进程已退出, 请手动运行启动命令查看输出")
            time.sleep(1)
        else:
            sys.exit(f"错误: 服务 {HEALTH_TIMEOUT}s 内未就绪")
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
                 "pp 不可信; 确认每次提示首 token 不同")


def summarize(values: list[float]) -> None:
    values = [v for v in values if v == v]
    if not values:
        print("  无有效数据")
        return
    print(f"  平均 {statistics.mean(values):,.1f} tok/s, "
          f"中位 {statistics.median(values):,.1f} tok/s")


def bench_pp(base_url: str, model: str, lines: int, tail: str,
             runs: int) -> None:
    print(f"== pp (长提示 prefill, {lines} 行) ({runs} 次) ==")
    values: list[float] = []
    for i in range(runs):
        r = stream_chat(base_url, model, build_prompt(lines, tail), 1)
        check_cache(r)
        values.append(r.pp_tok_s)
        print(f"  run {i + 1}: prompt {r.prompt_tokens} tok "
              f"(cached {r.cached_tokens}), completion {r.completion_tokens} tok, "
              f"pp {r.pp_tok_s:,.1f} tok/s")
    print(f"  pp (prompt {r.prompt_tokens} tok)")
    summarize(values)


def bench_tg(base_url: str, model: str, tail: str, max_tokens: int,
             runs: int) -> None:
    print(f"== tg (短提示纯 decode, max_tokens={max_tokens}) ({runs} 次) ==")
    values: list[float] = []
    for i in range(runs):
        r = stream_chat(base_url, model, build_prompt(1, tail), max_tokens)
        values.append(r.tg_tok_s)
        shown = "n/a" if r.tg_tok_s != r.tg_tok_s else f"{r.tg_tok_s:,.1f} tok/s"
        print(f"  run {i + 1}: prompt {r.prompt_tokens} tok "
              f"(cached {r.cached_tokens}), completion {r.completion_tokens} tok, "
              f"tg {shown}")
    print("  tg")
    summarize(values)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="c0ven 推理速度基准: pp 与 tg 分开测 (纯标准库 Python)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default="default")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--pp-lines", type=int, default=DEFAULT_PP_LINES,
                        help="pp 长提示行数 (每行约 18 token, 880 行 ≈ 16k)")
    parser.add_argument("--tg-tokens", type=int, default=DEFAULT_TG_TOKENS,
                        help="tg 纯 decode 的 max_tokens")
    parser.add_argument("--start", metavar="CMD", default=None,
                        help="无现成服务时的启动命令, 测完自动停")
    args = parser.parse_args()

    tail = "Write a detailed story about a fox."
    with server(args.base_url, args.start):
        warm = stream_chat(args.base_url, args.model,
                           build_prompt(args.pp_lines, tail), 1)
        print(f"== warmup: prompt {warm.prompt_tokens} tok, "
              f"cached {warm.cached_tokens}, pp {warm.pp_tok_s:,.1f} tok/s ==")
        bench_pp(args.base_url, args.model, args.pp_lines, tail, args.runs)
        bench_tg(args.base_url, args.model, tail, args.tg_tokens, args.runs)


if __name__ == "__main__":
    main()
