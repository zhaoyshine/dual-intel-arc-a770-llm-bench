#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/config.sh"

err() { echo "错误: $*" >&2; exit 1; }

[[ -f "$BUILD_DIR/core/libengine.so" ]] || err "找不到 $BUILD_DIR/core/libengine.so (先编译: ./build.sh)"
[[ -f "$MODEL_FILE" ]] || err "找不到模型 $MODEL_FILE"
[[ -x "$VENV/bin/python" ]] || err "找不到 $VENV/bin/python (先编译: ./build.sh)"

# 运行侧也钉到 ADR-0002/Dockerfile 的 user-mode 栈: loader 1.32.0, libze-intel-gpu1 .8, libigdgmm12
TOOLCHAIN_ROOT="$SCRIPT_DIR/toolchain/root"
[[ -x "$TOOLCHAIN_ROOT/usr/bin/ocloc-26.40.1" ]] || err "找不到钉住的工具链 (先 ./build.sh)"
export LD_LIBRARY_PATH="$TOOLCHAIN_ROOT/usr/local/lib:$TOOLCHAIN_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mkdir -p "$ENGINE_CACHE_DIR"

export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
export ZES_ENABLE_SYSMAN=1
export ENGINE_TRACE_KERNELS=1
export ENGINE_TRACE_STEPS=64
export EnableDeferBacking=0
export ENGINE_LIBRARY="$BUILD_DIR/core/libengine.so"
export ENGINE_CACHE_DIR
export PYTHONPATH="$C0VEN_DIR"
export ENGINE_NO_P2P=1
export ALCHEMIST_PREF_ON="${ALCHEMIST_PREF_ON:-1}"

cd "$C0VEN_DIR"
exec "$VENV/bin/python" -m frontend \
    --model "$MODEL_FILE" \
    --slots "$SLOTS" \
    --context "$CONTEXT" \
    --host "$HOST" \
    --port "$PORT" \
    "${ENGINE_ARGS[@]}" \
    "$@"
