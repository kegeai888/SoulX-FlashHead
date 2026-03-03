# SoulX-FlashHead WebUI 使用指南

**webUI二次开发 by 科哥 | 微信：312088415 公众号：科哥玩AI**
**承诺永远开源使用 但是需要保留本人版权信息！**

---

## 🚀 快速开始

### 1. 环境准备

项目运行在 **conda base 环境**中：

```bash
# 激活base环境
conda activate base

# 安装依赖（如果还没安装）
pip install -r requirements.txt
```

### 2. 下载模型

使用提供的脚本自动下载所有模型（使用加速镜像）：

```bash
bash download_models.sh
```

模型将下载到 `models/` 目录：
- `models/SoulX-FlashHead-1_3B/` - 主模型（包含Lite/Pro/VAE）
- `models/wav2vec2-base-960h/` - 音频编码器

### 3. 启动WebUI

```bash
bash start_app.sh
```

启动脚本会自动：
- ✅ 激活conda base环境
- ✅ 设置HuggingFace加速镜像
- ✅ 检测并释放7860端口
- ✅ 启动WebUI服务

访问地址：**http://localhost:7860**

---

## 📁 项目结构变更

### 新增文件

```
SoulX-FlashHead/
├── webui.py                    # WebUI主程序
├── start_app.sh                # 启动脚本
├── download_models.sh          # 模型下载脚本
├── WEBUI_README.md            # 本文档
├── outputs/                    # 生成视频输出目录（自动创建）
│   └── outputs_YYYYMMDDHHMMSS.mp4
└── models/                     # 模型目录
    ├── SoulX-FlashHead-1_3B/
    │   ├── Model_Lite/
    │   ├── Model_Pro/
    │   ├── VAE_LTX/
    │   └── VAE_Wan/
    └── wav2vec2-base-960h/
```

### 修改的文件

- **generate_video.py**: 输出目录改为 `outputs/`，文件名格式改为 `outputs_年月日时分秒.mp4`

---

## 🎨 WebUI 功能说明

### 界面特性

- **紫蓝渐变标题** - 视觉效果更佳
- **版权信息展示** - 保留开发者信息
- **白色背景** - 简洁清爽
- **GPU预设** - 一键配置最优参数（v2.0新增）
- **性能统计** - 实时显示耗时与显存占用（v2.0新增）

### 输入参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| FlashHead模型目录 | 主模型路径 | `models/SoulX-FlashHead-1_3B` |
| Wav2Vec2模型目录 | 音频编码器路径 | `models/wav2vec2-base-960h` |
| 模型类型 | lite (快速) / pro (高质量) | `lite` |
| 条件图像 | 人脸图像 | - |
| 音频文件 | 语音音频 | - |
| **GPU预设** | **auto/rtx3090/rtx4090/rtx5090/a6000** | **`auto`** |
| 启用人脸裁剪 | 自动检测并裁剪人脸 | `False` |
| 音频编码模式 | stream (流式) / once (一次性) | `stream` |
| **采样步数** | **2 (激进) / 4 (稳健)** | **`2`** |
| **性能档位** | **stable/aggressive/extreme** | **`aggressive`** |
| 随机种子 | 生成随机性控制 | `42` |

### GPU预设矩阵（推荐配置）

| GPU型号 | Lite模型 | Pro模型 |
|---------|---------|---------|
| **RTX 3090** | 2步+激进 | 4步+稳健（显存受限） |
| **RTX 4090** | 2步+激进 | 2步+激进 |
| **RTX 5090** | 2步+狂暴 | 2步+狂暴 |
| **A6000** | 2步+激进 | 2步+激进 |
| **Auto** | 2步+激进 | 2步+激进 |

**说明**：
- 选择GPU预设后，采样步数和性能档位会自动配置为最优值
- RTX 3090 显存较小（24GB），Pro模型建议使用稳健档避免OOM
- RTX 5090 显存充足（32GB），可使用狂暴档（fp16+TF32）获得最高性能
- 手动参数会被GPU预设覆盖（除非选择"auto"）

### 性能档位说明

| 档位 | 精度 | 加速特性 | 适用场景 |
|------|------|---------|---------|
| **stable** | bf16 | 默认后端 | 最安全，适合调试 |
| **aggressive** | bf16 | cudnn.benchmark | 推荐，速度与稳定平衡 |
| **extreme** | fp16 | cudnn.benchmark + TF32 | 最快，可能OOM（自动回退） |

**OOM自动回退**：extreme档触发OOM时，自动回退到aggressive+bf16（单次回退，防死循环）

### 输出结果

- **生成的视频**: 实时预览
- **生成日志**: 详细的生成过程信息
- **文件保存**: 自动保存到 `outputs/outputs_YYYYMMDDHHMMSS.mp4`

---

## ⚙️ 技术细节

### 端口管理

启动脚本会自动处理端口冲突：
1. 检测7860端口占用
2. 优雅终止占用进程（SIGTERM）
3. 等待5秒，如未响应则强制终止（SIGKILL）
4. 等待2秒确保端口释放
5. 启动新的WebUI服务

### 环境变量

```bash
# HuggingFace加速镜像（自动设置）
export HF_ENDPOINT=http://hf.x-gpu.com
```

### 模型加载优化

- **Pipeline缓存**: 首次加载后缓存，避免重复加载
- **本地模型**: 使用 `local_files_only=True` 避免网络请求
- **GPU加速**: 自动使用CUDA加速

---

## 🔧 命令行使用（保留）

如果需要使用命令行接口：

```bash
# Lite模型
bash inference_script_single_gpu_lite.sh

# Pro模型
bash inference_script_single_gpu_pro.sh

# 自定义参数
python generate_video.py \
    --ckpt_dir models/SoulX-FlashHead-1_3B \
    --wav2vec_dir models/wav2vec2-base-960h \
    --model_type lite \
    --cond_image examples/girl.png \
    --audio_path examples/podcast.wav \
    --audio_encode_mode stream
```

---

## 📊 性能参考

### 基线性能（优化前）

| 模型 | 单GPU性能 | 推荐硬件 |
|------|-----------|----------|
| Lite | 96 FPS | RTX 4090 (可3并发实时) |
| Pro | 10.8 FPS | RTX 4090 / 双RTX 5090 (实时) |

### 优化后性能（v2.0）

| GPU | 模型 | 档位 | 预期提升 |
|-----|------|------|---------|
| RTX 3090 | Lite | 激进 | 1.5-2x |
| RTX 3090 | Pro | 稳健 | 1.3-1.5x |
| RTX 4090 | Lite | 激进 | 1.5-2x |
| RTX 4090 | Pro | 激进 | 1.8-2.2x |
| RTX 5090 | Lite | 狂暴 | 2-2.5x |
| RTX 5090 | Pro | 狂暴 | 2.2-2.8x |

**优化措施**：
- 采样步数减半（4→2）
- 关闭颜色校正（color_correction=0）
- 缓存时长减半（8→4）
- cudnn.benchmark + TF32（Ampere+）
- fp16精度（extreme档）

---

## ❓ 常见问题

### Q1: 端口被占用怎么办？
A: 启动脚本会自动处理，无需手动操作。

### Q2: 模型下载失败？
A: 检查网络连接，或手动设置镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
bash download_models.sh
```

### Q3: 生成速度慢？
A:
- **使用GPU预设**：选择你的GPU型号，自动配置最优参数
- 使用Lite模型（更快）
- 选择激进或狂暴档位
- 确保CUDA可用
- 检查GPU显存是否充足

### Q4: 视频保存在哪里？
A: 所有生成的视频保存在 `outputs/` 目录，文件名格式：`outputs_年月日时分秒.mp4`

### Q5: 遇到OOM（显存不足）怎么办？
A:
- 使用GPU预设（自动配置安全参数）
- 降低性能档位：extreme → aggressive → stable
- 增加采样步数：2 → 4
- 使用Lite模型（显存占用更小）
- extreme档会自动回退到aggressive，无需手动干预

---

## 📧 联系方式

- **微信**: 312088415
- **公众号**: 科哥玩AI
- **承诺**: 永远开源使用，但请保留版权信息

---

## 📝 更新日志

### v2.0.0 (2026-03-03) - 激进优化版
- ✅ **GPU预设**：一键配置最优参数（RTX3090/4090/5090/A6000）
- ✅ **性能档位**：stable/aggressive/extreme三档可选
- ✅ **采样步数**：2步激进档 / 4步稳健档
- ✅ **速度优化**：默认参数改为速度优先（steps=2, color_correction=0, cached_audio_duration=4）
- ✅ **内核加速**：cudnn.benchmark + TF32（Ampere+）
- ✅ **OOM自动回退**：extreme档OOM自动回退到aggressive
- ✅ **性能统计**：实时显示耗时分布与显存峰值
- ✅ **多卡支持**：补齐命令行脚本参数（sample_steps, performance_mode）
- ✅ **注意力后端显示**：启动时显示当前使用的注意力实现（SageAttention/Flash Attn/SDPA）

### v1.0.0 (2026-03-03)
- ✅ 创建Gradio WebUI界面
- ✅ 紫蓝渐变标题 + 版权信息
- ✅ 输出目录统一到 `outputs/`
- ✅ 文件名格式化：`outputs_年月日时分秒.mp4`
- ✅ 启动脚本自动端口管理
- ✅ 模型下载脚本（加速镜像）
- ✅ conda base环境支持

---

**感谢使用 SoulX-FlashHead WebUI！**
