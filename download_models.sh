#!/bin/bash
# 模型下载脚本 - SoulX-FlashHead
# 使用 HF_ENDPOINT 加速下载

set -e

# 设置 HuggingFace 镜像加速
export HF_ENDPOINT=http://hf.x-gpu.com

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}SoulX-FlashHead 模型下载脚本${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${YELLOW}使用加速镜像: ${HF_ENDPOINT}${NC}"
echo ""

# 检查 hf 命令是否可用，安装/升级 huggingface_hub
if ! command -v hf &> /dev/null; then
    echo -e "${YELLOW}未检测到 hf，正在安装/升级 huggingface_hub...${NC}"
    pip install -U huggingface_hub
fi

if ! command -v hf &> /dev/null; then
    echo -e "${RED}安装后仍未找到 hf 命令，请检查 Python 环境 PATH${NC}"
    exit 1
fi

# 创建模型目录
MODELS_DIR="./models"
mkdir -p ${MODELS_DIR}

# 下载 SoulX-FlashHead-1_3B 模型
echo -e "${GREEN}[1/2] 下载 SoulX-FlashHead-1_3B 模型...${NC}"
if [ -d "${MODELS_DIR}/SoulX-FlashHead-1_3B" ]; then
    echo -e "${YELLOW}模型已存在，跳过下载${NC}"
else
    hf download Soul-AILab/SoulX-FlashHead-1_3B \
        --local-dir ${MODELS_DIR}/SoulX-FlashHead-1_3B
    echo -e "${GREEN}✓ SoulX-FlashHead-1_3B 下载完成${NC}"
fi
echo ""

# 下载 wav2vec2-base-960h 模型
echo -e "${GREEN}[2/2] 下载 wav2vec2-base-960h 模型...${NC}"
if [ -d "${MODELS_DIR}/wav2vec2-base-960h" ]; then
    echo -e "${YELLOW}模型已存在，跳过下载${NC}"
else
    hf download facebook/wav2vec2-base-960h \
        --local-dir ${MODELS_DIR}/wav2vec2-base-960h
    echo -e "${GREEN}✓ wav2vec2-base-960h 下载完成${NC}"
fi
echo ""

# 验证模型文件
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}验证模型文件...${NC}"
echo -e "${GREEN}========================================${NC}"

# 检查 SoulX-FlashHead-1_3B 子目录
REQUIRED_DIRS=(
    "Model_Lite"
    "Model_Pro"
    "VAE_LTX"
    "VAE_Wan"
)

for dir in "${REQUIRED_DIRS[@]}"; do
    if [ -d "${MODELS_DIR}/SoulX-FlashHead-1_3B/${dir}" ]; then
        echo -e "${GREEN}✓ ${dir} 存在${NC}"
    else
        echo -e "${RED}✗ ${dir} 不存在${NC}"
    fi
done

# 检查 wav2vec2 关键文件
if [ -f "${MODELS_DIR}/wav2vec2-base-960h/config.json" ]; then
    echo -e "${GREEN}✓ wav2vec2-base-960h/config.json 存在${NC}"
else
    echo -e "${RED}✗ wav2vec2-base-960h/config.json 不存在${NC}"
fi

if [ -f "${MODELS_DIR}/wav2vec2-base-960h/pytorch_model.bin" ] || \
   [ -f "${MODELS_DIR}/wav2vec2-base-960h/model.safetensors" ]; then
    echo -e "${GREEN}✓ wav2vec2-base-960h 模型权重存在${NC}"
else
    echo -e "${RED}✗ wav2vec2-base-960h 模型权重不存在${NC}"
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}模型下载完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${YELLOW}模型路径:${NC}"
echo -e "  - SoulX-FlashHead-1_3B: ${MODELS_DIR}/SoulX-FlashHead-1_3B"
echo -e "  - wav2vec2-base-960h:   ${MODELS_DIR}/wav2vec2-base-960h"
echo ""
