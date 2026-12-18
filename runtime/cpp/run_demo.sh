#!/bin/sh
set -e

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENGINE="${BST_BSNN_TARGET_ENGINE:-auto}"
# shellcheck source=/dev/null
. "$REPO_ROOT/tools/lib/prebuild_engine.sh"

DEVICE=""
PLATFORM_DIR="c1200"

append_file_content() {
    file_path="$1"
    if [ -r "$file_path" ]; then
        file_content=$(tr '\000' '\n' < "$file_path" 2>/dev/null)
        if [ -n "$file_content" ]; then
            SYSTEM_INFO="$SYSTEM_INFO
$file_content"
        fi
    fi
}

detect_device_from_system() {
    SYSTEM_INFO=""

    append_file_content "/proc/device-tree/compatible"
    append_file_content "/proc/device-tree/model"
    append_file_content "/sys/firmware/devicetree/base/compatible"
    append_file_content "/sys/firmware/devicetree/base/model"
    append_file_content "/etc/os-release"

    uname_info=$(uname -a 2>/dev/null)
    if [ -n "$uname_info" ]; then
        SYSTEM_INFO="$SYSTEM_INFO
$uname_info"
    fi

    system_info_lc=$(printf "%s" "$SYSTEM_INFO" | tr '[:upper:]' '[:lower:]')

    case "$system_info_lc" in
        *a2000*)
            echo "A2000"
            return 0
            ;;
        *a1000*)
            echo "A1000"
            return 0
            ;;
        *c1200*)
            echo "C1200"
            return 0
            ;;
    esac

    return 1
}

set_models_for_device() {
    case "$1" in
        A1000) PLATFORM_DIR="a1000" ;;
        A2000) PLATFORM_DIR="a2000" ;;
        *)     PLATFORM_DIR="c1200" ;;
    esac
}
while [ "$#" -gt 0 ]; do
    case "$1" in
        -A1000)
            DEVICE="A1000"
            shift
            ;;
        -C1200)
            DEVICE="C1200"
            shift
            ;;
        -A2000)
            DEVICE="A2000"
            shift
            ;;
        --engine)
            ENGINE="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [-A1000 | -C1200 | -A2000]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$DEVICE" ]; then
    DEVICE=$(detect_device_from_system || true)
fi

if [ -z "$DEVICE" ]; then
    DEVICE="C1200"
    echo "[Warning] Unable to detect device, fallback to C1200 models when available"
fi

set_models_for_device "$DEVICE"

mkdir -p ./output
benchmark_engine_finalize
# 使用 yolo-det：与系统 OpenCV 4.5 + libstdc++ 一致。
# yolo-det-c1200 依赖 OpenCV 4.9（*.so.409）与 libc++，常见 rootfs 上不可用。
APP="./prebuild/app/yolo-det"
if [ ! -x "$APP" ]; then
    APP="./prebuild/app/yolo-det-c1200"
fi

echo "[Info] Device: $DEVICE"
IMAGE="../../test_data/000000000139.jpg"
MODEL_ROOT="../../model/$PLATFORM_DIR"
# run_model <banner label> <variant> <output name> [extra args...]
# Two-stage split variants pass "<variant>-part1" and "--m2 <part2 dir>".
run_model() {
    label="$1"; variant="$2"; out="$3"; shift 3
    if [ ! -d "$MODEL_ROOT/$variant-$PLATFORM_DIR" ]; then
        echo "[Warning] $MODEL_ROOT/$variant-$PLATFORM_DIR not found, skip $label"
        return 0
    fi
    echo "============== Running $label ($DEVICE) =============="
    "$APP" -i "$IMAGE" -m "$MODEL_ROOT/$variant-$PLATFORM_DIR" -o "./output/$out" -e "$ENGINE" "$@"
}
run_model "YOLOv12n" yolov12n-det yolov12n-det_inferresult.jpg
run_model "YOLOv12m (two-stage)" yolov12m-det-part1 yolov12m-det_inferresult.jpg \
    --m2 "$MODEL_ROOT/yolov12m-det-part2-$PLATFORM_DIR"
