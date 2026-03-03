#!/bin/bash

# SoulX-FlashHead WebUI 启动脚本
# 作者：科哥 | 微信：312088415 公众号：科哥玩AI

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查并激活conda base环境
log_info "检查conda环境..."
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "base" ]; then
    log_info "激活conda base环境..."

    # 尝试多种conda初始化方式
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
        source "/opt/conda/etc/profile.d/conda.sh"
    else
        log_error "未找到conda初始化脚本，无法激活base环境"
        exit 1
    fi

    # 激活base环境
    if command -v conda &> /dev/null; then
        conda activate base 2>/dev/null || {
            log_error "conda activate base失败，无法继续启动"
            exit 1
        }
    else
        log_error "未检测到conda命令，无法继续启动"
        exit 1
    fi
fi

if [ "$CONDA_DEFAULT_ENV" != "base" ]; then
    log_error "当前环境不是base（当前：${CONDA_DEFAULT_ENV:-none}），请先激活base"
    exit 1
fi

log_info "当前conda环境: $CONDA_DEFAULT_ENV"

# 设置HuggingFace加速镜像
export HF_ENDPOINT=http://hf.x-gpu.com
log_info "HuggingFace镜像已设置: $HF_ENDPOINT"

# 目标端口
TARGET_PORT=7860

# 检查端口占用
log_info "检查端口 $TARGET_PORT 占用情况..."
PORT_PID=$(lsof -ti:$TARGET_PORT 2>/dev/null || true)

if [ ! -z "$PORT_PID" ]; then
    log_warn "端口 $TARGET_PORT 被进程 $PORT_PID 占用"

    # 获取进程信息
    PROCESS_INFO=$(ps -p $PORT_PID -o comm= 2>/dev/null || echo "未知进程")
    log_info "进程信息: $PROCESS_INFO (PID: $PORT_PID)"

    # 优雅终止进程
    log_info "正在终止进程 $PORT_PID..."
    kill -15 $PORT_PID 2>/dev/null || true

    # 等待进程结束（最多5秒）
    for i in {1..5}; do
        if ! kill -0 $PORT_PID 2>/dev/null; then
            log_info "进程已优雅终止"
            break
        fi
        sleep 1
    done

    # 如果进程仍在运行，强制终止
    if kill -0 $PORT_PID 2>/dev/null; then
        log_warn "进程未响应，强制终止..."
        kill -9 $PORT_PID 2>/dev/null || true
        sleep 1
    fi

    # 再次检查端口
    if lsof -ti:$TARGET_PORT &>/dev/null; then
        log_error "端口 $TARGET_PORT 仍被占用，请手动检查"
        exit 1
    fi

    log_info "端口 $TARGET_PORT 已释放"
else
    log_info "端口 $TARGET_PORT 未被占用"
fi

# 等待2秒确保端口完全释放
log_info "等待2秒确保端口完全释放..."
sleep 2

# 检查必要的目录
log_info "检查项目目录结构..."
mkdir -p outputs
mkdir -p models
log_info "目录检查完成"

# 检查webui.py是否存在
if [ ! -f "webui.py" ]; then
    log_error "webui.py 文件不存在，请先创建WebUI文件"
    exit 1
fi

# 启动WebUI
log_info "=========================================="
log_info "启动 SoulX-FlashHead WebUI"
log_info "端口: $TARGET_PORT"
log_info "访问地址: http://localhost:$TARGET_PORT"
log_info "=========================================="

# 运行webui
python webui.py

# 如果webui异常退出
log_error "WebUI已退出"
