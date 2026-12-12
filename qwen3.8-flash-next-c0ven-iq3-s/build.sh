#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/config.sh"

err() { echo "错误: $*" >&2; exit 1; }

case "${1:-}" in
    "")        ;;
    -h|--help) echo "用法: ./build.sh"; exit 0 ;;
    *)         err "用法: ./build.sh" ;;
esac

# GPU 工具链钉到 ADR-0002/Dockerfile 的版本，见 toolchain.sh
"$SCRIPT_DIR/toolchain.sh"
TOOLCHAIN_ROOT="$SCRIPT_DIR/toolchain/root"
OCLOC="$TOOLCHAIN_ROOT/usr/bin/ocloc-26.40.1"
export LD_LIBRARY_PATH="$TOOLCHAIN_ROOT/usr/local/lib:$TOOLCHAIN_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$TOOLCHAIN_ROOT/usr/lib/x86_64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

[[ -f "$C0VEN_DIR/CMakeLists.txt" ]] || err "找不到 c0ven 源码 $C0VEN_DIR"
pkg-config --exists level-zero ||
    err "缺 level-zero 开发包, 安装: sudo dnf install oneapi-level-zero-devel"
# 换过 c0ven 源码目录后旧 build/ 的 CMakeCache 不可复用, cmake 会拒绝重配
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    home="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt" | head -1)"
    [[ "$home" = "$C0VEN_DIR" ]] || err "$BUILD_DIR 是 $home 的编译产物 (先 rm -rf $BUILD_DIR)"
fi
[[ -x "$OCLOC" ]] || err "缺钉住的 ocloc: $OCLOC"
[[ -f "$MODEL_FILE" ]] || err "找不到模型 $MODEL_FILE"

# ggml 直接用 opt/llama.cpp, 它的 git HEAD 必须等于 c0ven 引用的 LLAMA_COMMIT
ggml_dir="$LLAMA_CPP_DIR"
[[ -d "$ggml_dir/ggml" ]] || err "找不到 ggml 源码 $ggml_dir/ggml"
[[ "$(git -C "$ggml_dir" rev-parse HEAD 2>/dev/null)" = "$LLAMA_COMMIT" ]] ||
    err "$ggml_dir 的 git HEAD 不是 llama.cpp@${LLAMA_COMMIT:0:8} (按 Dockerfile 浅克隆该 commit)"

# pyproject 要求 uv 版本精确匹配, 系统 uv 版本不同时装一份到本目录
uv="$(command -v uv || true)"
if [[ -z "$uv" || "$("$uv" --version)" != "uv 0.12.22"* ]]; then
    if [[ ! -x "$UV_DIR/bin/uv" ]]; then
        echo "== 安装 uv 0.12.22 到 $UV_DIR =="
        python3 -m venv "$UV_DIR"
        "$UV_DIR/bin/pip" install -q uv==0.12.22
    fi
    uv="$UV_DIR/bin/uv"
fi

# .python-version 钉 3.14.4 (requires-python >=3.14.4,<3.15), 本机只有 3.14.10, 直接指定解释器, 不让 uv 下载 Python
py="$(command -v python3.14 || true)"
[[ -n "$py" ]] || err "缺 python3.14"
echo "== uv sync -> $VENV =="
UV_PROJECT_ENVIRONMENT="$VENV" UV_PYTHON="$py" UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    "$uv" sync --project "$C0VEN_DIR" --locked --no-dev

# monitor.py 的终端面板依赖; c0ven 的运行时依赖里没有
echo "== uv pip install monitor 依赖 =="
UV_PROJECT_ENVIRONMENT="$VENV" UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    "$uv" pip install --python "$VENV/bin/python" -r "$SCRIPT_DIR/requirements-monitor.txt"

# 只编译本机 CPU 支持的最高指令集等级, 全等级会重复编译 9 份 ggml
flags=" $(grep -m1 '^flags' /proc/cpuinfo) "
has() { [[ "$flags" == *" $1 "* ]]; }
if [[ -n "${ENGINE_CPU_LEVELS:-}" ]]; then
    levels="$ENGINE_CPU_LEVELS"
elif has avx512f && has avx512_vbmi && has avx512_vnni && has avx512_bf16; then
    levels=zen4
elif has avx512f && has avx512_vnni; then
    levels=cascadelake
elif has avx512f; then
    levels=skylakex
elif has avx_vnni; then
    levels=alderlake
elif has avx2 && has bmi2; then
    levels=haswell
elif has avx; then
    levels=sandybridge
else
    levels=x64
fi
echo "== CPU 等级: $levels =="

rm -f "$ENGINE_CACHE_DIR"/cost-* "$ENGINE_CACHE_DIR"/working-*

echo "== configure $BUILD_DIR =="
cmake -S "$C0VEN_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DENGINE_GGML_DIR="$ggml_dir" \
    -DENGINE_CPU_LEVELS="$levels" \
    -DENGINE_AOT_DEVICES="$AOT_DEVICES" \
    -DENGINE_OCLOC="$OCLOC" \
    -U 'LEVEL_ZERO_*' \
    -U 'pkgcfg_lib_LEVEL_ZERO_*' \
    -U '__pkg_config_checked_LEVEL_ZERO'

echo "== build c0ven =="
cmake --build "$BUILD_DIR"

echo "完成: $BUILD_DIR/core/libengine.so"
echo "启动: ./start.sh"
