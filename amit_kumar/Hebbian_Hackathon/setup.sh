#!/usr/bin/env bash
# Rebuild this Linux workspace with uv, rustup and protoc.
set -euo pipefail
cd "$(dirname "$0")"
revision=23c71da5e946dfe5b6e7db82c2907993cdd2837d
if [[ ! -d rua ]]; then
    git init -q rua
    git -C rua remote add origin https://github.com/Hebbian-Robotics/rua.git
    git -C rua fetch --depth=1 origin "$revision"
    git -C rua checkout --detach FETCH_HEAD
fi

tools="$PWD/.tools"
mkdir -p "$tools/bin"
export UV_CACHE_DIR="$tools/uv-cache" UV_PYTHON_INSTALL_DIR="$tools/python"
export UV_PYTHON_BIN_DIR="$tools/bin"
if [[ -x "$tools/cargo/bin/cargo" ]]; then
    export CARGO_HOME="$tools/cargo" RUSTUP_HOME="$tools/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
uv="$tools/bin/uv"
if [[ ! -x "$uv" ]]; then uv=uv; fi
fixture="$PWD/rua/examples/mujoco_sim"
python="$fixture/.venv/bin/python"
"$uv" sync --locked --inexact --project "$fixture" --python 3.14 --no-install-package hebbian-rua
"$uv" pip install --python "$python" imageio-ffmpeg==0.8.2
PYTHONPATH="$PWD/rua/tooling:$fixture" "$python" - <<'PY'
from pathlib import Path
from rua_dev.robot_assets import prepare_robot_assets
from so101_model import So101MujocoModelPin, prepare_so101_mujoco_model

prepare_robot_assets(Path("rua"))
prepare_so101_mujoco_model(So101MujocoModelPin.load())
PY

# Ubuntu 22.04 ships protoc 3.12, which needs the optional-field flag.
if [[ "$(protoc --version)" == "libprotoc 3.12."* ]]; then
    printf '%s\n' '#!/bin/sh' 'exec /usr/bin/protoc --experimental_allow_proto3_optional "$@"' > "$tools/bin/protoc"
    chmod +x "$tools/bin/protoc"
    export PROTOC="$tools/bin/protoc"
fi
export RUSTUP_TOOLCHAIN=1.100.1 RUSTFLAGS="" CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export PYO3_BUILD_EXTENSION_MODULE=1 PYO3_PYTHON="$python"
export PATH="$fixture/.venv/bin:$PATH"
(
    cd rua
    cargo build --locked -p hebbian-rua-python -p hebbian-rua-server
    if [[ ! -e hebbian_rua/bindings/_native.abi3.so ]]; then
        ln -s ../../target/debug/lib_native.so hebbian_rua/bindings/_native.abi3.so
    fi
)
rua/target/debug/hebbian-rua-server check-setup --local-only-no-remote-cameras \
    --config config/server.json --configuration-directory config
./so101 --help
