#!/bin/bash
# 外层构建的 GPU 工具链，钉到 ADR-0002/Dockerfile 的版本；只解包到 toolchain/，不装进系统。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLCHAIN="$SCRIPT_DIR/toolchain"
PREFIX="$TOOLCHAIN/root"
DEBS="$TOOLCHAIN/debs"
MARK="$TOOLCHAIN/.versions"
VERSIONS="ocloc=26.40.40196.8 igc=2.42.6 ze=1.32.0"

err() { echo "错误: $*" >&2; exit 1; }

mkdir -p "$DEBS" "$PREFIX"

fetch() { # <file> <sha256> <url>
    local f="$DEBS/$1"
    if [[ -f "$f" ]] && echo "$2  $f" | sha256sum -c --quiet - 2>/dev/null; then
        return
    fi
    echo "== 下载 $1 =="
    curl -fsSL --retry 3 -o "$f" "$3" || err "下载失败: $3"
    echo "$2  $f" | sha256sum -c --quiet - || err "校验失败: $1"
}

cr="https://github.com/intel/compute-runtime/releases/download/26.40.40196.8"
igc="https://github.com/intel/intel-graphics-compiler/releases/download/v2.42.6"
ze="https://github.com/oneapi-src/level-zero/releases/download/v1.32.0"

fetch intel-ocloc_26.40.40196.8-0_amd64.deb \
    b2868d6d7958cc5ca28fa9b48a7d39961760ee39ef07673d5b58894dd53d6b4e \
    "$cr/intel-ocloc_26.40.40196.8-0_amd64.deb"
fetch intel-igc-core-2_2.42.6+23070_amd64.deb \
    e20539632f2d99875d8f8b225d5da58b31f98baa54bb47c6328aa98ec473ab9d \
    "$igc/intel-igc-core-2_2.42.6+23070_amd64.deb"
fetch intel-igc-opencl-2_2.42.6+23070_amd64.deb \
    7f5593cf828503ffb8450967768bde9209e22753bc576296e846b5a751011fa3 \
    "$igc/intel-igc-opencl-2_2.42.6+23070_amd64.deb"
fetch libze-dev_1.32.0+u24.04_amd64.deb \
    4b783ed5fb937a55a7a0f3a8bc66af252f362e82476ebc0304da36173c9f2eb8 \
    "$ze/libze-dev_1.32.0+u24.04_amd64.deb"
fetch libze1_1.32.0+u24.04_amd64.deb \
    3c846af24f84a89150f6a4c6adcb4ea4ebef74dc119fe44f4e269bfaa72c7ba6 \
    "$ze/libze1_1.32.0+u24.04_amd64.deb"
fetch libze-intel-gpu1_26.40.40196.8-0_amd64.deb \
    d9c86b2bb195baea6936c2708846cd1fceeadc39bc5e167f728858a5ca6fb86e \
    "$cr/libze-intel-gpu1_26.40.40196.8-0_amd64.deb"
fetch libigdgmm12_22.10.2_amd64.deb \
    053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d \
    "$cr/libigdgmm12_22.10.2_amd64.deb"

if [[ ! -f "$MARK" || "$(cat "$MARK")" != "$VERSIONS" ]]; then
    echo "== 解包 GPU 工具链到 $PREFIX =="
    rm -rf "$PREFIX"
    mkdir -p "$PREFIX"
    for f in "$DEBS"/*.deb; do
        tmp="$(mktemp -d)"
        (cd "$tmp" && ar x "$f")
        tar -xf "$tmp"/data.tar.* -C "$PREFIX"
        rm -rf "$tmp"
    done
    printf '%s\n' "$VERSIONS" > "$MARK"
fi

export LD_LIBRARY_PATH="$PREFIX/usr/local/lib:$PREFIX/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
OCLOC="$PREFIX/usr/bin/ocloc-26.40.1"
[[ -x "$OCLOC" ]] || err "找不到钉住的 ocloc: $OCLOC"
ver="$("$OCLOC" --version)"
[[ "$ver" = "26.40.40196.8" ]] || err "ocloc 版本 $ver != 26.40.40196.8"
ip="$("$OCLOC" ids acm-g10 | awk '/^[0-9]+\.[0-9]+\.[0-9]+$/{print; exit}')"
[[ "$ip" = "12.55.8" ]] || err "ocloc 不认 acm-g10 (IP '$ip')"

echo "== GPU 工具链: ocloc $ver, IGC 2.42.6, Level Zero 1.32.0 =="
