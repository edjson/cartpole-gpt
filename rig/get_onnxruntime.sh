#!/bin/sh
# Fetch the ONNX Runtime release used by tests/test_rig.py (Linux, x64) into
# rig/third_party/.  The rig PC needs the Windows x64 zip of the SAME version
# (onnxruntime.dll next to the .onnx, headers for build_ort_ctrl.m).
set -e
V=${1:-1.31.1}
cd "$(dirname "$0")/third_party" 2>/dev/null || { mkdir -p "$(dirname "$0")/third_party"; cd "$(dirname "$0")/third_party"; }
curl -sfL -o ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v$V/onnxruntime-linux-x64-$V.tgz"
tar xzf ort.tgz && rm ort.tgz
echo "onnxruntime $V extracted to $(pwd)/onnxruntime-linux-x64-$V"
