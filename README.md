# Audio Sync

基于共同录到的 Chirp 信号，对多机位视频执行偏移和时钟漂移校正的命令行工具。完整运行会生成对齐结果、帧数和 PTS 一致的同步视频、诊断图，以及逐输出帧的双精度原始帧位置 TAR。

时间模型统一为：

```text
reference_time = source_time * drift_scale + offset_seconds
```

所有时间、FPS、漂移、偏移和 timecode 帧位置均使用 IEEE 754 binary64；只有 FFmpeg 选择实际物理帧时才会发生离散化。

## 要求与安装

- Python 3.10 或更高版本
- `ffmpeg` 与 `ffprobe` 位于 `PATH`
- 输入视频包含一条可读取的视频流和音频流
- 第一版只接受 CFR 视频；遇到 VFR 会明确拒绝

默认从 `PATH` 查找同一运行环境中的 `ffmpeg` 和 `ffprobe`。后台服务、容器或多版本
FFmpeg 环境建议显式固定安装目录，避免误用系统旧版本：

```bash
export AUDIO_SYNC_FFMPEG_DIR=/path/to/ffmpeg/bin
```

在仓库中创建或激活虚拟环境，然后安装：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

需要与本仓库验收环境完全一致时：

```bash
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

开发与测试依赖：

```bash
python -m pip install -e '.[dev]'
pytest
ruff check .
```

运行可重复的音频分析和 TAR 吞吐基准：

```bash
python benchmarks/benchmark.py
```

## 现场 Chirp

默认分析信号为 0.3 秒、2–6 kHz、48 kHz 采样率的线性 Chirp。可以先生成播放文件：

```bash
audio-sync generate-chirp \
  --output sync_chirp.wav \
  --silence 10 \
  --repetitions 30
```

录制时让所有相机共同听到该信号。至少一个有效信号可估计偏移；一个点无法估计漂移，因此会标记为低置信度。建议在录制开始、中段和结束附近都播放信号。

如果现场使用了其他 Chirp 参数，分析时必须传入相同参数。也可以用 `--reference-chirp /path/to/chirp.wav` 提供实际模板。

## 完整运行

```bash
audio-sync run /path/to/project-root
```

完整运行约定输入位于 `/path/to/project-root/input`，所有结果直接写入这个根目录。
为兼容脚本，也仍可显式传入 `--input-dir` 和 `--output-dir`。

默认行为：

- 只扫描输入目录第一层的 `.mp4 .mov .mkv .avi .m4v`
- 自动选择同步点数量、覆盖率和相关质量综合得分最高的参考视频
- 输出 FPS 使用参考视频 FPS
- H.264 (`libx264`)、CRF 18、`yuv420p`
- 保持每条视频原始分辨率
- 默认不保留音频
- 生成未压缩 `timecode.tar`
- 使用保守的分析并发数和单路视频转码
- 输入文件名以三位视频编号开头时，输出只保留该编号（如
  `001_20260723_223822.MOV` 输出为 `001.MOV`，timecode 键为 `001.jpg`）
- 同步视频统一使用 MOV 容器

常用覆盖参数：

```bash
audio-sync run \
  /path/to/project-root \
  --reference-video camera01.mp4 \
  --recursive \
  --output-fps 30 \
  --keep-audio \
  --preset fast \
  --crf 20 \
  --render-workers 2 \
  --ffmpeg-threads 2 \
  --compression gz
```

### 只输出同步时间轴的一部分帧

帧范围始终相对于完整的同步公共时间轴，使用从 0 开始、结束帧不包含在内的
`[start_frame, end_frame)` 语义。例如只保留完整同步结果的第 1500 到第 4499 帧：

```bash
audio-sync run \
  /path/to/project-root \
  --start-frame 1500 \
  --end-frame 4500
```

也可以直接保留正中间指定数量的帧：

```bash
audio-sync run /path/to/project-root --center-frames 3000
```

`--center-frames` 不能与 `--start-frame` 或 `--end-frame` 同时使用。只指定起点时会保留到
完整同步结果末尾；只指定终点时从第 0 帧开始。相同的范围参数也可用于分阶段的
`render` 和 `timecodes` 命令。

裁剪后的每个视频都从本地第 0 帧开始，`timecode.tar` 也从
`frame000000/timecode.json` 开始连续编号。timecode 帧号使用裁剪片段内的局部映射
坐标：从完整原始帧位置中减去各视频裁剪起点的整数帧部分，保留其小数偏移。因此
`frame000000` 中各机位的值位于 `[0, 1)`，后续帧继续保留漂移映射产生的小数精度。
JSON 键按视频编号自然升序排列，并以每个键值一行的缩进格式写入。
`alignment_results.json` 的 `output.frame_selection` 会保存完整帧数、完整时间轴上的
起止帧及公共时间区间，仍可追溯到裁剪前的全局位置。

可用硬件编码器可通过 `--video-codec h264_nvenc`（或本机 FFmpeg 提供的其他编码器）
显式启用。工具会先查询 FFmpeg 编码器列表；编码器不可用或运行失败时默认以 `libx264`
重试。需要严格失败时加 `--no-cpu-fallback`。

支持 CUDA 解码的 FFmpeg 可使用全 GPU 管线，并将视频按顺序分配给多张显卡：

```bash
audio-sync run /path/to/project-root \
  --video-codec h264_nvenc \
  --full-gpu \
  --gpu-devices 0,1 \
  --render-workers 4
```

全 GPU 模式让视频帧在 CUDA 解码、时间轴同步和 NVENC 编码之间保持在显存中；音频在需要
保留时仍独立处理。对中段帧范围会在目标源时间附近执行带预滚的输入 seek，再进行精确帧数
裁剪，避免从文件开头解码到选区。

完整选项可用 `audio-sync run --help` 查看。

## 分阶段命令

只执行同步分析：

```bash
audio-sync analyze \
  --input-dir /path/to/videos \
  --output-dir /path/to/output
```

根据已有结果渲染：

```bash
audio-sync render \
  --alignment-json /path/to/output/alignment_results.json \
  --start-frame 1500 \
  --end-frame 4500
```

生成或重建 timecode TAR：

```bash
audio-sync timecodes \
  --alignment-json /path/to/output/alignment_results.json \
  --output /path/to/output/timecode.tar \
  --start-frame 1500 \
  --end-frame 4500
```

校验已有输出：

```bash
audio-sync validate \
  --alignment-json /path/to/output/alignment_results.json \
  --timecodes /path/to/output/timecode.tar \
  --quick-validation
```

`--quick-validation` 检查全部容器元数据、映射模型和 timecode，但不再次完整解码每条视频；
去掉该选项会执行严格的逐帧解码计数。

## 输出

```text
project-root/
├── input/
│   ├── camera01.mov
│   └── camera02.mov
├── alignment_results.json
├── alignment_overview.png
├── videos/
│   ├── camera01.MOV
│   └── camera02.MOV
└── timecode.tar
```

`alignment_results.json` 包含输入文件身份和媒体参数、参考视频选择依据、全部检测峰、匹配点、RANSAC 内外点、`drift_scale`、`offset_seconds`、残差质量、共同有效区间、输出 FPS、帧数、可选帧范围及编码设置。

输出命名会识别文件名开头的独立三位数字：`001_...`、`002-...`、`010.mov` 分别输出为
`001.MOV`、`002.MOV`、`010.MOV`。若文件名没有这种三位编号，则保留原文件名主体，
并统一使用 `.MOV` 扩展名；
连续日期名如 `20260723_...` 不会被误识别为编号。同一批输入出现重复三位编号时会停止并
报告冲突，不会静默覆盖结果。

TAR 不会在磁盘上创建海量中间 JSON。每条记录直接从内存流式写入：

```text
frame000000/timecode.json
frame000001/timecode.json
...
```

JSON 示例：

```json
{
  "001.jpg": 0.23515680000000003,
  "002.jpg": 0.728493612347
}
```

值是该输出帧在裁剪片段内的局部浮点映射帧位置，不是取整后的解码帧号。
`frame000000` 中的值均在 `[0, 1)`；文件键按视频编号自然排序，TAR 成员按输出帧递增，
JSON 数字可无损往返 binary64。

## 缓存、原子输出与性能

- ffprobe 元数据、单声道 float64 音频表示和检测峰使用输入身份与分析参数组成的缓存键。
- 长音频解码到缓存后以 memory map 分块相关，避免整段音频和视频同时进入内存。
- 检测阶段可按视频并行，转码并发单独受 `--render-workers` 控制。
- 同步视频有带配置签名的复用清单；输入、时间模型和编码配置未变化时可安全复用已校验输出。
- 对齐 JSON、同步视频、渲染缓存清单和 TAR 都先写临时文件，校验成功后再原子替换正式输出。
- `--force` 会忽略分析缓存。
- `AUDIO_SYNC_FFMPEG_DIR` 可固定成对的 FFmpeg/ffprobe 安装，避免后台任务继承不同的 `PATH`。

## 准确性与限制

- 音频峰值匹配不要求各文件开始时间相近；它使用峰间隔候选、全局偏移候选和一对一匹配。
- 多点模型通过确定性鲁棒拟合剔除异常匹配。没有检测点会失败；单点只估计偏移并标记低置信度。
- 输入必须为 CFR。仅有平均 FPS、无法可靠建立真实帧索引的 VFR 不会被静默接受。
- 完全等间隔且无限重复的 Chirp，在两条录制都缺少头尾上下文时可能存在整数周期歧义。实际录制建议使用不规则播放间隔，或显式指定参考视频并保留足够重叠信号。
- 输出帧对应的物理图像由 FFmpeg 的 `fps` 过滤器按最近时间选择；TAR 中仍保留模型计算的未舍入原始帧位置。

## 项目结构

```text
src/audio_sync/
├── alignment.py   # 峰序列匹配、鲁棒拟合、共同区间
├── cache.py       # 版本化阶段缓存
├── chirp.py       # 模板、带通、分块归一化 FFT 相关
├── cli.py         # analyze/render/timecodes/run/validate
├── config.py      # 集中配置与默认值
├── media.py       # 视频发现、ffprobe、float64 音频解码
├── models.py      # binary64 时间模型与结果格式
├── rendering.py   # 单次 FFmpeg 裁剪、漂移、FPS 和编码管线
├── reporting.py   # 对齐诊断图
├── timecodes.py   # 向量化帧映射与流式 TAR
└── validation.py  # 结果、视频和 TAR 校验
```

旧项目仅作为算法行为参考；本仓库不导入也不修改旧目录。

旧工具的 `align` 对应新命令 `analyze`；旧工具以抽帧目录为主要结果，新工具改为 `render`
生成同步视频，并用 `timecodes` 生成不含实体 JPG 的逐帧映射 TAR。旧版对齐 JSON 的字段和时间
语义不完整，不能直接交给新 `render` 使用，迁移时应对原始视频重新运行一次 `analyze`。

## 许可证

本项目使用 [MIT License](LICENSE)。
