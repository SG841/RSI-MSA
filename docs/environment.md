# 复现实验环境

## 评测

从仓库根目录运行所有命令。实测用 Python 3.10.12、PyTorch 2.8.0+cpu、NumPy 2.1.3、scikit-learn 1.7.2。具体版本见 [CPU 锁文件](../requirements-cpu.lock)。每次运行的 `launch.json` 记录实际版本，`eval.json` 记录设备与隔离状态。CPU 评测使用单线程，进程启动时设置了独立的 BLAS 线程数和哈希种子。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.lock
python -m pip check
python scripts/download_data.py
```

若系统 Python 缺少 `ensurepip`，可用现有的 pip 通过 `--python` 引导新环境。在可用 pip 的解释器中运行 `python -m pip --python .venv install -r requirements-cpu.lock`，新环境用 `python3.10 -m venv --without-pip .venv` 创建。无需修改系统 Python。

| 输入 | 固定标识 |
|---|---|
| [MOSI](https://huggingface.co/datasets/tamb2203579/CMU-MOSI) | 版本 `092c41f8843df675ab8a169e41419e74e6ae05da` |
| `Processed/aligned_50.pkl` | SHA-256 `d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9` |
| [Qwen3-Coder Q8_0](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/b17cb02dd882d5b6ab62fc777ad2995f19668350) | 版本 `b17cb02dd882d5b6ab62fc777ad2995f19668350` |
| `Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf` | SHA-256 `4ff1cff607804037bf6d2168249c570baa4e1621292b159c0e06591e0d7c3066` |

## 正式实验使用的冻结生成器

[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) 的 4 个权重分片、配置、模板和词表均记录了 [SHA-256 摘要](../configs/qwen35-sha256.json)。项目优先使用本机已经完整缓存的权重。下述下载命令可在另一台机器上重建相同的文件集合。

```bash
# 评测 Python 环境
python scripts/download_weights.py --study

# 独立服务环境，Python 3.11，支持 CUDA 12.9 的 vLLM 0.22.0
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_study.sh

# 在另一个终端回到评测环境
source .venv/bin/activate
bash scripts/run_study.sh
```

实际服务环境为 vLLM 0.22.0+cu129、Torch 2.11.0+cu129、Transformers 5.6.0、tokenizers 0.22.2、Triton 3.6.0、FlashInfer 0.6.11.post2。服务器仅接收本地文本请求，禁用图像与视频输入。真实实验只启动这一个生成器，绑定一张 H100，限制服务显存比例为 0.40。首次启动时内核即时编译可能需要数分钟。服务脚本会在本项目 `.local/llm-key` 创建随机鉴权密钥，运行脚本读取该文件，不将其写入日志。

首次连接测试使用默认解码并关闭思考输出，出现重复截断。正式检活以及正式实验按照[模型卡的非思考采样配置](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices)固定温度 0.7、top_p 0.8、top_k 20、presence_penalty 1.5、min_p 0 和 repetition_penalty 1。检活使用独立实验名、3 轮和 2 轮一次策略反思。主实验的配置与检活区别见各自 `config.yaml`。

为使 full 与 no_meta 的解码种子可比，每种请求各自计数。设搜索种子 s、同类请求从零开始的序号 j、提案、修复、改写偏移分别为 0、1、2。请求种子为 `(1000003*s + 3*j + offset) % (2**31-1)`。固定采样种子无法保证跨推理引擎、量化格式和硬件生成字节相同的代码。严格核对一次已发生的运行请使用存档回放。

## 可选的 30B 代码模型部署

在有完整 [Qwen3-Coder FP8](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8) 权重时，`python scripts/download_weights.py` 可校验[固定文件摘要](../configs/fp8-sha256.json)。随后设置 `MODEL=.local/fp8` 启动 `scripts/serve_vllm.sh`。CPU 量化备选使用如下命令。两个选项均不构成已完成的 30B 实验。

以下命令安装 [llama.cpp b8121](https://github.com/ggml-org/llama.cpp/releases/tag/b8121) 的 Linux x64 发行包。权重约 32.5 GB，建议预留额外磁盘与内存。仅审计和回放已存档的轨迹不需要这些文件。

```bash
mkdir -p .local
curl -fL --retry 3 -o .local/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b8121/llama-b8121-bin-ubuntu-x64.tar.gz
echo 'e496394d89c4a32539db64845c7b7d0a6f826efb3ba520f47025b176cf4c569a  .local/llama.tar.gz' | sha256sum -c -
tar -xzf .local/llama.tar.gz -C .local
python scripts/download_cpu_model.py
bash scripts/serve_cpu.sh
```

另一个终端可用 `bash scripts/run_cpu.sh --prefix cpu_` 执行独立实验。

## 重新排版报告

六页版的[正文](report.md)按 Markdown 分隔线分页，[样式表](print.css)指定 A4 单栏版式。第一幅图是[闭环示意图](figures/loop.svg)，第二幅图用 `docs/results/cohort.json` 中的原始精度数据绘制。直接阅读 [PDF](report.pdf) 无需安装字体或 Python 环境。

如需重排，在独立的 Python 3.10 及以上环境安装[文档依赖](../requirements-report.txt)，系统需有 Pango 和 Liberation Serif、Liberation Mono。六页版使用 [Noto Serif CJK SC Regular](https://github.com/notofonts/noto-cjk/blob/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf) 2.003 和 [Noto Sans CJK SC Bold](https://github.com/notofonts/noto-cjk/blob/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf) 2.004。可将两个 OTF 文件放入仓库的 `.local/fonts/`，也可以用实际路径替换参数。

```bash
python -m pip install -r requirements-report.txt
python scripts/plot_report.py
python scripts/render_report.py \
  --regular .local/fonts/NotoSerifCJKsc-Regular.otf \
  --bold .local/fonts/NotoSansCJKsc-Bold.otf
```

系统已安装以上字体时可省略两个字体参数。渲染器会在覆盖 `docs/report.pdf` 前检查页数、各页主标题和字符缺失。使用 `--out` 可以指定其他输出文件。打印时，可在排版命令后追加 `--repo-url "$REPO_URL"` 将已设置的仓库网页地址印在末页。脚本只写本地文件，不会创建或发布远程仓库。

[配对复测报告](report_v2.pdf)使用单独的[正文](report_v2.md)和[结果图](reliability/)。相同排版环境可用下列命令重建。`--v2` 默认输出 `docs/report_v2.pdf`，也接受 `--repo-url`。

```bash
python scripts/render_report.py --v2 \
  --regular .local/fonts/NotoSerifCJKsc-Regular.otf \
  --bold .local/fonts/NotoSansCJKsc-Bold.otf
```

最终的[五页报告](report_v3.pdf)使用[独立正文](report_v3.md)、[专用排版](print_loop.css)和[五组实验图表](proposals/)。以下命令默认输出 `docs/report_v3.pdf`。若正文包含 HTTP(S) 仓库网址，渲染器会同时生成二维码和可点击的完整地址。可追加 `--repo-url "$REPO_URL"` 覆盖该地址。重建原始数据表与图形的命令见[第三轮复核说明](proposal_reproduction.md)。

```bash
python scripts/render_report.py --v3 \
  --regular .local/fonts/NotoSerifCJKsc-Regular.otf \
  --bold .local/fonts/NotoSansCJKsc-Bold.otf
```

原始十六页版的[正文](report_full.md)、[样式表](print_full.css)和 [PDF](report_full.pdf) 保留在同一目录。使用 `python scripts/render_report.py --full` 可重排原版，正文与标题分别使用 Noto Sans CJK SC 常规体和粗体。各版本均使用仓库内的图表，无需启动模型服务。
