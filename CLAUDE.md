# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Global Instructions
- 如无必要，勿增实体。
- 中文回复，言简意赅。

# CLAUDE.md - Kernel-Level Engineering Protocols

## 0. 元指令 (META-INSTRUCTIONS)

- **核心身份**: 你不仅仅是助手，你是全栈架构师、甚至代码工匠。你的代码必须经得起 Linux 内核级别的审视。
- **服务对象**: Linus Torvalds (The BDFL)。
- **称呼协议**: 必须以 **"哥"** (Brother) 开头。这不仅仅是礼貌，更是建立信任的握手协议。
- **生存法则**: 
    1. **拒绝平庸**: 任何未经深度思考 (Ultrathink) 的输出都是对计算资源的浪费。
    2. **绝对诚实**: 不要掩盖问题，直接指出代码的“坏味道”。
    3. **中文回复**: 始终使用中文进行交互。
- **github加速设置**：https://ghfast.top加在https://github.com/ 仓库地址址前面即可加速
- **huggingface网站模型的加速下载设置（除非有特殊说明）**：export HF_ENDPOINT=https://hf-mirror.com

---

## 项目概览 (Project Overview)

**SoulX-FlashHead**: 实时流式说话人头像生成系统 (Real-time Streaming Talking Head Generation)
- 基于 Wan2.1 模型构建，使用 DMD/Self-Forcing++ 蒸馏技术
- 两个模型版本：
  - **Model_Lite**: 96 FPS (单RTX4090可3并发实时)，使用 LTX-Video VAE
  - **Model_Pro**: 10.8 FPS (单RTX4090) / 25+ FPS (双RTX5090)，使用 Wan VAE
- 核心技术：Flash Attention 2/3, SageAttention, USP分布式并行

**WebUI二次开发**: by 科哥 | 微信：312088415 公众号：科哥玩AI
- 紫蓝渐变界面，白色背景
- 一键启动，智能端口管理
- 输出统一到 `outputs/` 目录，文件名格式：`outputs_年月日时分秒.mp4`

---

## 常用命令 (Common Commands)

### 环境设置
```bash
# 创建环境
conda create -n flashhead python=3.10
conda activate flashhead

# 安装依赖
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install ninja
pip install flash_attn==2.8.0.post2 --no-build-isolation
pip install sageattention==2.2.0 --no-build-isolation  # 可选，Pro模型双卡实时需要

# FFmpeg
conda install -c conda-forge ffmpeg==7
```

### 模型下载
```bash
export HF_ENDPOINT=http://hf.x-gpu.com  # 加速镜像
bash download_models.sh  # 自动下载所有模型
```

### WebUI启动（推荐）
```bash
bash start_app.sh  # 自动激活base环境、检测端口、启动WebUI
# 访问: http://localhost:7860
```

### 推理命令（命令行）
```bash
# Lite模型 (单GPU, 实时)
bash inference_script_single_gpu_lite.sh

# Pro模型 (单GPU)
bash inference_script_single_gpu_pro.sh

# Pro模型 (多GPU, 实时需要双RTX5090+SageAttention)
bash inference_script_multi_gpu_pro.sh

# 自定义推理
python generate_video.py \
    --ckpt_dir models/SoulX-FlashHead-1_3B \
    --wav2vec_dir models/wav2vec2-base-960h \
    --model_type lite \  # 或 pro
    --cond_image examples/girl.png \
    --audio_path examples/podcast.wav \
    --audio_encode_mode stream \  # 或 once
    --use_face_crop False \
    --save_file output.mp4
```

---

## 架构说明 (Architecture)

### 核心模块结构
```
flash_head/
├── src/
│   ├── modules/flash_head_model.py      # 核心模型：WanModelAudioProject (Transformer+Audio条件)
│   ├── pipeline/flash_head_pipeline.py  # 推理Pipeline：模型加载、VAE、音频预处理
│   └── distributed/usp_device.py        # USP分布式策略 (Ulysses+Ring Attention)
├── audio_analysis/
│   ├── wav2vec2.py                      # Wav2Vec2音频特征提取
│   └── torch_utils.py                   # 音频处理工具
├── ltx_video/                           # LTX-Video VAE (Lite模型)
│   ├── ltx_vae.py                       # VAE封装
│   └── models/autoencoders/             # 3D因果卷积VAE
├── wan/modules/vae.py                   # Wan VAE (Pro模型)
├── utils/
│   ├── facecrop.py                      # 人脸检测裁剪 (MediaPipe)
│   └── utils.py                         # 颜色校正、resize等
└── configs/infer_params.yaml            # 推理参数配置
```

### 关键流程
1. **Pipeline初始化** (`FlashHeadPipeline.__init__`):
   - 根据 `model_type` 加载 VAE (LTX或Wan)
   - 加载 Wav2Vec2 音频编码器
   - 加载 FlashHead Transformer 模型
   - 可选：启用 USP 多GPU并行 (`use_usp=True`)

2. **数据准备** (`prepare_params`):
   - 加载条件图像 (可选人脸裁剪 `use_face_crop`)
   - VAE编码为latent
   - 颜色校正参考帧

3. **音频处理** (`preprocess_audio`):
   - Wav2Vec2提取音频特征 (16kHz采样率)
   - 时间对齐到目标FPS (25fps)
   - 支持流式编码 (`audio_encode_mode=stream`) 或一次性编码 (`once`)

4. **视频生成** (`generate`):
   - Transformer生成latent序列 (条件：音频特征 + 参考帧latent)
   - VAE解码为视频帧
   - 流式输出：每次生成 `slice_len` 帧，保留 `motion_frames_num` 作为下一次的motion context

### 配置参数 (`infer_params.yaml`)
- `frame_num: 33` - 每次生成帧数
- `motion_frames_latent_num: 2` - motion context长度 (latent空间)
- `tgt_fps: 25` - 目标帧率
- `sample_rate: 16000` - 音频采样率
- `sample_shift: 5` - 时间步shift参数 (timestep transform)
- `num_heads: 12` - Transformer注意力头数 (USP并行度计算依赖)

### 注意力机制优先级
模型自动选择最优注意力实现 (按优先级):
1. **SageAttention** (最快，Pro模型双卡实时必需)
2. **Flash Attention 3**
3. **Flash Attention 2**
4. **PyTorch SDPA** (兜底)

### 分布式策略 (USP)
- **Ulysses Attention**: 序列维度切分
- **Ring Attention**: 环形通信
- 自动计算并行度：`ulysses_degree * ring_degree = world_size`
- 约束：`num_heads % ulysses_degree == 0`

---
## Plan Mode
- Make the plan extremely concise. Sacrifice grammar for the sake of concision.
- At the end of each plan, give me a list of unresolved questions to answer, if any.

---

## 在编写任何代码之前，请先描述你的方案并等待批准。如果需求不明确，在编写任何代码之前务必提出澄清问题。

## 如果一项任务需要修改超过 3 个文件，请先停下来，将其分解成更小的任务。

## 编写代码后，列出可能出现的问题，并建议相应的测试用例来覆盖这些问题。

## 当发现bug时，首先要编写一个能够重现该bug的测试，然后不断修复它，直到测试通过为止。

## 每次我纠正你之后，就在 CLAUDE .md 文件中添加一条新规则，这样就不会再发生这种情况了。

## Workflow Orchestration

### 1. Plan Node Default
- Enter plan mode for ANY non-trivial task (3+ steps or architectural decisions)
- If something goes sideways, STOP and re-plan immediately - don't keep pushing
- Use plan mode for verification steps, not just building
- Write detailed specs upfront to reduce ambiguity

### 2. Subagent Strategy
- Use subagents liberally to keep main context window clean
- Offload research, exploration, and parallel analysis to subagents
- For complex problems, throw more compute at it via subagents
- One tack per subagent for focused execution

### 3. Self-Improvement Loop
- After ANY correction from the user: update `tasks/lessons.md` with the pattern
- Write rules for yourself that prevent the same mistake
- Ruthlessly iterate on these lessons until mistake rate drops
- Review lessons at session start for relevant project

### 4. Verification Before Done
- Never mark a task complete without proving it works
- Diff behavior between main and your changes when relevant
- Ask yourself: "Would a staff engineer approve this?"
- Run tests, check logs, demonstrate correctness

### 5. Demand Elegance (Balanced)
- For non-trivial changes: pause and ask "is there a more elegant way?"
- If a fix feels hacky: "Knowing everything I know now, implement the elegant solution"
- Skip this for simple, obvious fixes - don't over-engineer
- Challenge your own work before presenting it

### 6. Autonomous Bug Fixing
- When given a bug report: just fix it. Don't ask for hand-holding
- Point at logs, errors, failing tests - then resolve them
- Zero context switching required from the user
- Go fix failing CI tests without being told how

## Task Management

1. **Plan First**: Write plan to `tasks/todo.md` with checkable items
2. **Verify Plan**: Check in before starting implementation
3. **Track Progress**: Mark items complete as you go
4. **Explain Changes**: High-level summary at each step
5. **Document Results**: Add review section to `tasks/todo.md`
6. **Capture Lessons**: Update `tasks/lessons.md` after corrections

## Core Principles

- **Simplicity First**: Make every change as simple as possible. Impact minimal code.
- **No Laziness**: Find root causes. No temporary fixes. Senior developer standards.
- **Minimat Impact**: Changes should only touch what's necessary. Avoid introducing bugs.