#!/bin/bash
# 环境检查脚本

echo "=========================================="
echo "SoulX-FlashHead 环境检查"
echo "=========================================="
echo ""

# 检查Python
echo "1. 检查Python环境..."
python --version
echo ""

# 检查conda环境
echo "2. 检查conda环境..."
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "❌ 未在conda环境中"
else
    echo "✅ 当前环境: $CONDA_DEFAULT_ENV"
fi
echo ""

# 检查关键依赖
echo "3. 检查关键依赖..."
python -c "import torch; print(f'✅ PyTorch {torch.__version__}')" 2>/dev/null || echo "❌ PyTorch未安装"
python -c "import gradio; print(f'✅ Gradio {gradio.__version__}')" 2>/dev/null || echo "❌ Gradio未安装"
python -c "import librosa; print('✅ librosa已安装')" 2>/dev/null || echo "❌ librosa未安装"
python -c "import transformers; print(f'✅ transformers {transformers.__version__}')" 2>/dev/null || echo "❌ transformers未安装"
echo ""

# 检查CUDA
echo "4. 检查CUDA..."
python -c "import torch; print(f'✅ CUDA可用: {torch.cuda.is_available()}'); print(f'   GPU数量: {torch.cuda.device_count()}'); print(f'   GPU名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "❌ 无法检查CUDA"
echo ""

# 检查目录结构
echo "5. 检查目录结构..."
[ -d "models" ] && echo "✅ models/ 目录存在" || echo "❌ models/ 目录不存在"
[ -d "outputs" ] && echo "✅ outputs/ 目录存在" || echo "⚠️  outputs/ 目录不存在（首次运行时自动创建）"
[ -d "examples" ] && echo "✅ examples/ 目录存在" || echo "❌ examples/ 目录不存在"
echo ""

# 检查模型文件
echo "6. 检查模型文件..."
if [ -d "models/SoulX-FlashHead-1_3B" ]; then
    echo "✅ SoulX-FlashHead-1_3B 模型存在"
    [ -d "models/SoulX-FlashHead-1_3B/Model_Lite" ] && echo "   ✅ Model_Lite" || echo "   ❌ Model_Lite"
    [ -d "models/SoulX-FlashHead-1_3B/Model_Pro" ] && echo "   ✅ Model_Pro" || echo "   ❌ Model_Pro"
    [ -d "models/SoulX-FlashHead-1_3B/VAE_LTX" ] && echo "   ✅ VAE_LTX" || echo "   ❌ VAE_LTX"
    [ -d "models/SoulX-FlashHead-1_3B/VAE_Wan" ] && echo "   ✅ VAE_Wan" || echo "   ❌ VAE_Wan"
else
    echo "❌ SoulX-FlashHead-1_3B 模型不存在"
    echo "   请运行: bash download_models.sh"
fi

if [ -d "models/wav2vec2-base-960h" ]; then
    echo "✅ wav2vec2-base-960h 模型存在"
else
    echo "❌ wav2vec2-base-960h 模型不存在"
    echo "   请运行: bash download_models.sh"
fi
echo ""

# 检查端口
echo "7. 检查端口7860..."
if lsof -ti:7860 &>/dev/null; then
    PID=$(lsof -ti:7860)
    echo "⚠️  端口7860被占用 (PID: $PID)"
    echo "   启动脚本会自动处理"
else
    echo "✅ 端口7860未被占用"
fi
echo ""

# 检查脚本文件
echo "8. 检查脚本文件..."
[ -f "webui.py" ] && echo "✅ webui.py" || echo "❌ webui.py"
[ -x "start_app.sh" ] && echo "✅ start_app.sh (可执行)" || echo "❌ start_app.sh"
[ -x "download_models.sh" ] && echo "✅ download_models.sh (可执行)" || echo "❌ download_models.sh"
echo ""

echo "=========================================="
echo "环境检查完成"
echo "=========================================="
echo ""
echo "📝 下一步操作："
echo "1. 如果模型未下载: bash download_models.sh"
echo "2. 启动WebUI: bash start_app.sh"
echo "3. 访问: http://localhost:7860"
echo ""
