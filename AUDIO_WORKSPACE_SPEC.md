# 音频子系统规格（给 `target_speaker_asr` workspace）

这是智能轮椅项目中**可独立开发**的语音部分。已有的 `target_speaker_asr`（VAD → 分段 → 降噪 → 声纹编码 → 余弦校验 → STT，WebSocket + OpenAI 兼容接口，模块化 backend）已覆盖主体；本文件只定义**轮椅场景新增的要求与对外接口**。轮椅的其余部分（EEG、ROS、安全层、LLM）在另一个 workspace，不要在这里实现。

> 提示：该仓库 README 注明代码"尚未在真实硬件上跑过"，下面的验收项就是用来验证这一点。

## 0. 隔离方式：只增加，不替换

现有的 OpenAI 兼容服务（`run_server_openai.py`，由 `scripts/server.sh` 在实验室服务器上运行，opencode 语音插件正在使用）**不能受影响**。

- **开发位置**：`wheelchair` 分支 + 独立 worktree（`D:\RG\target_speaker_asr-wheelchair`）。`main` 分支、服务器上的运行环境不动。验收通过后再决定合并或切换。
- **只做新增**：
  - 新包 `tsasr/wheelchair/`：词表加载与匹配、停止词 KWS、事件总线、心跳、降级逻辑。
  - 新入口 `run_server_wheelchair.py`，新配置 `config_wheelchair.yaml`（独立端口，默认 8020）。模型、管线设置、`state_file`（`models/active_state.json`）和 `profiles_dir` 都与现有服务**共用**，不单独维护一套；轮椅专用的阈值（如方向词的声纹门控阈值）放在 `wheelchair:` 配置段，由命令模块使用，不改共用的 `similarity_threshold`。
  - 只 `import` 复用 `Engine`、`Segmenter`、`Pipeline`、现有 backends，不改它们的行为。确需改动现有文件时，只加可选参数，默认行为必须与 `main` 完全一致。
- **资源**：两个服务各自加载一套模型。不要在同一块 GPU 上同时常驻；测试时先停一个，或新服务用 CPU / 小模型。
- 每个开发步骤完成后，回归检查：`run_server_openai.py` 的 `/v1/models`、`/v1/audio/transcriptions`、`/v1/profiles` 行为不变。

## 1. 职责边界

音频服务**只做**：把语音变成**结构化事件**发出去。**不做**：直接控制轮椅、决定是否运动（那是轮椅侧意图融合器 + 安全层的事），也不调用 LLM。

三条链路：

- **停止链路（最快，本机）**：麦克风 → 流式 KWS → `stop` 事件。不经过 VAD 分段、声纹和 STT。
- **控制链路（实时）**：麦克风 → VAD 分段 → [声纹校验 ∥ 控制 STT] → 控制词匹配 → `voice_command` 事件。
- **对话链路（非实时，1–3 s）**：没有命中控制词的句子 → 发 `utterance`（`route: "llm"`）事件。LLM 侧（Qwen-27B+MCP，另一 workspace）订阅该事件自行处理；本服务不主动调用 LLM。TTS 播放见 §5。

### 1.1 部署位置

现有服务运行在远程实验室服务器上，客户端经 Wi-Fi + SSH 隧道访问。这条网络路径的延迟和可用性无法保证停止词 < 500 ms（§4.1），网络中断时停止词也会失效。因此：

- **停止链路必须在轮椅本机（或平板）运行**，只依赖 CPU 上的小型 KWS 模型，网络断开时仍可用。
- 控制链路和对话链路可以在服务器上运行（需要 GPU 的声纹 / STT / Whisper），也可以在本机运行，取决于 §8 中的硬件。
- 音频采集尽量在运行服务的机器上直接进行（本机麦克风，`sounddevice`），而不是浏览器采集后经网络发送。浏览器采集仅用于调试和注册。

## 2. 对外接口（事件契约）

传输：WebSocket 广播端点 `/ws/events`（或 ZeroMQ PUB），每条一行 JSON。轮椅侧、LLM 侧都作为订阅者连接。
注意：现有 `/ws/stream` 只把事件回给发送音频的那个连接，不满足订阅需求，因此新增独立端点，`/ws/stream` 保持不变。

```json
{
  "type": "voice_command",
  "intent": "stop | turn_left | turn_right | forward | backward | confirm | cancel",
  "text": "向左转", "lang": "zh",
  "rule": "turn_left.zh.向左",
  "speaker_match": true, "speaker_score": 0.71,
  "asr_conf": 0.93,
  "path": "fast | normal",
  "t_audio_start": 1733000000.123,
  "t_audio_end": 1733000000.650,
  "t_emit": 1733000000.980,
  "ttl_ms": 1000
}
```

```json
{ "type": "utterance", "text": "...", "lang": "ms", "speaker_match": true, "speaker_score": 0.66, "route": "llm", "t_audio_start": 1733000000.0, "t_emit": 1733000001.2 }
{ "type": "heartbeat", "t": 1733000000.0, "state": "listening | degraded | down", "reasons": ["speaker_backend_error"] }
```

规则：
- 必须持续发 `heartbeat`（5–10 Hz）；轮椅侧看门狗据此判断语音服务存活。`reasons` 说明 `degraded` / `down` 的原因。
- 时间戳用 Unix 秒（同机 / NTP 同步），便于与 EEG 的 LSL 时间对齐做离线分析。
- **`t_audio_start` 的来源**：现有管线的时间是"相对于流开始"的秒数，服务器并不知道真实发声时间。
  - 本机采集：用采集回调给出的时间换算成 Unix 时间。
  - 远程采集（浏览器 / 其他客户端）：客户端必须随每个音频块附带采集时间戳（Unix 秒），服务端据此推算。没有时间戳的音频不能用于 §6 的延迟测试。
  - 音频输入端点 `/ws/wheelchair/audio?profile=<id>`：每条二进制消息 = 8 字节小端 float64（该块第一个采样点的 Unix 采集时间）+ 16 kHz 单声道 PCM16。`?ts=0` 时只发 PCM16，服务端按收到时间估算，事件带 `"t_source": "server_receive"`。文本消息：`{"type":"flush"}`、`{"type":"context","awaiting_confirm":true}`。测试客户端：`scripts/wheelchair_client.py`。
- `stop` 事件的 `speaker_match` / `speaker_score` 为 `null`（未校验）。
- `rule` 字段说明命中了词表中的哪一条规则（§3）。
- **`ttl_ms`**：命令的"年龄"从**说完**（`t_audio_end`）算起，不是从开始说算起——否则说话本身的时长和句末静音等待（`min_silence_ms`）就会把 ttl 用掉。本服务在 `t_emit - t_audio_end > ttl_ms / 1000` 时不发该命令，只记日志（心跳短暂报 `degraded: command_expired`）；轮椅侧收到后再按自己的时钟校验一次。
- 心跳 `reasons` 取值：`no_audio_source`、`no_audio`、`stop_path_missing`（停止词快路径未启用，见 §4.1）→ `down`；`speaker_backend_error`、`speaker_filter_off`、`stt_error`、`stt_long_error`、`command_expired`、`kws_lagging`、`pipeline_error` → `degraded`。
- 所有非心跳事件可同时写入 JSONL 文件（`wheelchair.event_log`），供离线分析。
- 本服务**不做**运动判断，只给 `intent` + 置信度，阈值由轮椅侧配置。

## 3. 控制词表（`lexicon.yaml`，可热加载）

| intent | 中 | 英 | 马来（二期） | 备注 |
|---|---|---|---|---|
| stop | 停 / 停下 / 刹车 | stop / halt | berhenti / henti | **停止链路，豁免声纹** |
| turn_left | 向左 / 左转 | turn left | belok kiri / kiri | 需声纹 |
| turn_right | 向右 / 右转 | turn right | belok kanan / kanan | 需声纹 |
| forward | 前进 / 往前 | go forward / forward | maju / ke depan | 需声纹 |
| backward | 后退 | go back / reverse | undur / ke belakang | 需声纹 |
| confirm | 确认 | confirm / yes | ya | 需声纹；与 EEG 咬牙确认并行 |
| cancel | 取消 | cancel / no | batal / tidak | 需声纹；与 EEG 咬牙确认并行 |

匹配规则：
- **整句匹配，不做子串命中**：只有当整句很短（如去掉语气词后 ≤ 4 个汉字 / 3 个英文词）且基本只包含指令时才算命中，否则当作普通 `utterance` 处理。这是为了防止常开模式下 "you're right"、"go back to the room" 这类日常说话误触发。
- 英文方向词用词组（"turn left"），不收录单独的 "left / right / go / back"。"yes / no" 只在 confirm/cancel 等待期间（由轮椅侧请求）才生效，这一机制在二期实现。
- 支持同义词、中英混说（code-switching）、模糊匹配（中文按拼音、英文按编辑距离），阈值可配置。
- 输出命中的规则 id（填入事件的 `rule` 字段）。
- **马来语控制词列为二期**：见 §5 的模型限制。一期只做中、英。

## 4. 关键新增要求

### 4.1 停止词快路径（安全相关，最优先）
- 使用**流式关键词检测**（sherpa-onnx KWS），逐帧输入，与 VAD 分段**并行**运行，命中即发 `stop`。不等句子结束，不经过 STT。
  - 注意：SenseVoice 是**非流式**模型，不能用于这条路径。现有分段器要等 `min_silence_ms`（默认 500 ms）静音才输出一句话，所以停止词不能走现有管线。
- 运行在轮椅本机（§1.1），CPU 即可。
- 豁免声纹校验。代价是路人也能喊停，这是**有意设计**；误喊停的代价（停车）远小于漏喊停。
- 控制链路随后若也识别出 "停"，不再重复发 `stop`（按时间窗去重）。快路径自身对连续命中做 0.5 s 去抖（"停停停" 只发一次）。
- 实现：`tsasr/wheelchair/kws.py`。每个音频源一个独立 KWS 线程，与 VAD/声纹/STT 线程并行，STT 再慢也不会拖住停止词。关键词取自 `lexicon.yaml` 的 `stop` 词条（启动时生成，改了停止词需重启）。配置 `wheelchair.kws`；未配置或加载失败 → 心跳 `down`（`stop_path_missing` / `kws_load_error`）；运行中出错 → `down: kws_error`；跟不上实时 → `degraded: kws_lagging`。
- 快路径事件：`path: "fast"`，`rule: "stop.kws.<lang>.<词>"`，`t_audio_start: null`（关键词检测只知道词在哪里结束，不知道从哪里开始），`t_audio_end` = 检测到时的音频位置（20 ms 精度）。
- **实测（2026-12-01，本机 CPU，Windows 合成语音 14 条，`scripts/eval_kws.py`）**，模型为官方 `sherpa-onnx-kws-zipformer-wenetspeech/gigaspeech-3.3M-2024-01-01`：
  - 召回：停 / 停下 / 刹车 / 别动 / stop ×2 全部命中；"向左转""turn left" 不触发。
  - **延迟：检测点在词说完后约 440 ms（中位数），最大 560 ms。** 调 `num_trailing_blanks`、`keywords_threshold` 都不改变延迟，这是官方模型只有 chunk-16 编码器带来的固有延迟。
  - **决定（2026-12-01）：一期目标由 300 ms 放宽到 500 ms（P95）。** 理由：官方模型做不到 300 ms；500 ms 仍远快于走 STT 的控制链路；轮椅侧安全层（避障、限速）才是主要防线。按 ~1 m/s 估算，440 ms 比 300 ms 多走约 14 cm。
  - **已知限制 / 待查**：chunk-8 编码器理论上约省 160 ms（估计 ~280 ms，未实测）。先只查两件事：官方 KWS 模型的 PyTorch 权重是否公开、训练时是否用过 chunk 8（用过 → 直接用 icefall 导出 chunk-8；没用过 → 需要微调/重训，再评估是否值得）。查清前不投入训练。
  - 误触发："请问停车场在哪里" → 停，"the bus stopped" → stop（词确实出现，属于设计上接受的误停）。英文模型曾在中文句子上误报 "halt"，因此词表已删除 "halt"。提高阈值到 0.4 会漏掉真实停止词，保持 0.25。
  - 处理速度约 38 倍实时（每个音频源单线程），CPU 足够。
  - 合成语音不能代替真人录音：§6 的 P95 和漏检率要用真人 + 噪声数据集重测。
- `sherpa_onnx.text2token` 生成关键词需要 `pypinyin`（英文也需要）；没有时可在配置里直接写分好词的 `keywords` 行。
- 单字 "停" 的误触发率较高，需要在 §6 中单独统计；必要时只保留 "停下 / 刹车"，由用户决定。
- **延迟定义**：从关键词**说完**到事件发出（关键词本身的时长不计入，因为必须听完才能判断）。目标 P95 < 500 ms（一期；原定 300 ms，见上方实测与决定）。

### 4.2 方向词的声纹门控
- 声纹未通过 → 不发 `voice_command`，只记日志（或发 `speaker_match:false` 的 utterance）。
- 注册：5–10 s 双语（中+英）注册，注意注册语言覆盖，否则跨语言声纹分数会下降。另外**单独录制每个控制词各 3–5 遍**作为补充注册样本（见下方实现）。
- **短指令的声纹问题**：现有声纹编码器的最短可靠长度是 1.0 s（`min_seconds`），而 "左转" 这类指令通常不到 1 s，目前只能把音频平铺补长（`short_policy: tile`），可靠性下降。
- **实现（`tsasr/wheelchair/speaker.py`）**：
  - **控制词专用注册**：每个控制词录 3–5 遍（每段只说一次）。接口：`POST /wheelchair/commands/<profile>/<intent>`（上传一段音频），`GET /wheelchair/commands/<profile>`（查看数量），`DELETE /wheelchair/commands/<profile>?intent=`。片段存在共用声纹目录 `profiles/<id>/commands/<intent>/`，现有服务不读取也不受影响。
  - **短句单独校验**：时长 ≤ `short_command_s`（1.5 s）的句子不走管线原有的单一阈值，先转写再按命中的指令选参照：有该指令的注册片段 → 与这些片段的相似度（取最高两个的平均）≥ `command_threshold`；否则 → 与整体声纹的相似度 ≥ `speaker_threshold`。事件里 `speaker_ref` 说明用的是哪种参照（`command` / `profile`）。注册片段和实时语音按同样的方式平铺，比较才公平。
  - 非指令的短句（如"好的"）沿用原规则：与整体声纹的相似度低于共用的 `similarity_threshold` 时直接丢弃，不转给 LLM。
  - **刻意不做**：原方案 1"用该指令之前的连续语音拼成更长的校验窗口"。如果用户刚说过话、紧接着路人说"左转"，拼起来的音频会被判成用户本人，错接受率反而上升——这正是本规格最不能接受的错误。
  - 代价：短句（含路人的短句）都会先跑一次 STT，再判断说话人。
  - `command_threshold` / `speaker_threshold` 的 0.6 是占位值，要用 §6 的评测集（目标 + 路人，按时长分档）标定。
- 阈值取保守偏高（宁可漏识别让用户重说，也不让路人驱动轮椅）。

### 4.3 降级策略
- **声纹 backend 异常**（加载失败或推理抛异常；声纹是进程内 backend，不是独立服务）：方向词一律**拒绝**，`heartbeat.state="degraded"`，停止词仍可用。
- **控制 STT 异常或超时**：丢弃该句，不重放过期指令（命令带 `ttl_ms`，过期作废），`state="degraded"`。
- **无音频输入 / 麦克风断开**（一段时间内没有收到音频块）：`heartbeat.state="down"`。
- **KWS 异常**：`state="down"`（停止链路不可用就是不安全状态）。

### 4.4 轮椅环境噪声
- 电机 / 风噪 / 走廊混响。建议近场指向性麦克风（领夹 / 头戴），不要用平板内置麦。
- 降噪（DeepFilterNet 等）已是可开关 backend（`denoise_for_verify` / `denoise_for_stt`），评估时做 A/B，默认关闭——降噪可能损伤声纹特征。
- 行驶中与静止两种条件分别测。

### 4.5 激活方式（防误触发）
- 可选：唤醒词 / 按键说话（push-to-talk）/ 常开。轮椅场景建议默认**常开 + 声纹门控 + 整句匹配**，另提供 PTT 作为嘈杂环境兜底。停止链路在任何模式下都常开。

## 5. 模型选择（沿用已有 backend，作为候选而非定死）

| 环节 | 首选 | 备选 | 现有 backend |
|---|---|---|---|
| VAD | Silero-VAD | WebRTC VAD / 能量门 | `silero`、`energy` |
| 停止词 KWS | sherpa-onnx KWS（中、英） | — | **新增** |
| 声纹 | 3D-Speaker（中英） | ECAPA-TDNN、WeSpeaker | `sherpa_onnx`（ERes2Net）、`speechbrain_ecapa` |
| 控制 STT | SenseVoice-Small（低延迟，中/英） | Paraformer、Whisper small | `funasr`、`sherpa_onnx` |
| 长句 / 马来语 STT | Faster-Whisper large-v3 | MMS（HF） | `faster_whisper`、`hf_transformers` |
| TTS | CosyVoice / sherpa-onnx TTS（本地） | — | **新增** kind `tts` |

注意：
- **SenseVoice 不支持马来语**（只支持中、粤、英、日、韩）。sherpa-onnx 也没有现成的马来语 KWS 模型。马来语控制词只能用 Whisper 兜底（延迟远超 800 ms）或自训 KWS，因此列为二期。马来语在一期只出现在对话链路（Whisper）。
- **需要两个 STT 同时在线**（控制 STT + 长句 STT）。现有 `Engine` 每种 kind 只有一个活动实例，因此在 `tsasr/wheelchair/` 中新增第二个 STT 槽（如 `stt_long`），不改现有 `stt` 的行为。显存需求相应增加，见 §8。
  - **实现（`tsasr/wheelchair/stt_long.py`）**：`wheelchair.stt_long` 填 `config.yaml` 里 `presets.stt` 的一个键（如 `whisper_large_v3`）；为 `null` 时与原来一样只用共用 STT。第二个模型首次使用时加载，空闲 `server.idle_unload_s` 后卸载。控制 STT 仍是共用的 `use.stt`（应选快的，如 SenseVoice）。
  - **分工**：时长 > `short_command_s` 的句子直接交给长句 STT（停止词由快路径负责，长句不可能是方向词）；短句先用控制 STT 识别，**是指令就直接发**，不是指令才交给长句 STT 重新识别后发给 LLM。**指令只来自控制 STT**，长句 STT 的结果一律作为 `utterance`（`route: llm`）。事件里 `stt` 为 `control` / `long`，并带 `stt_model`、`stt_ms`。
  - **长句 STT 在每个音频源自己的对话线程里运行**，再慢也不会拖住后面的指令（测试：长句模型忙 2.5 s 期间，"左转"仍在说完后 328 ms 发出）。
  - 长句 STT 出错 → 退回控制 STT 的结果，心跳 `degraded: stt_long_error`。
- Edge-TTS 依赖公网，与"内网不接公网"矛盾，TTS 只选本地模型。TTS 在**轮椅本机**播放；本服务提供 TTS 合成接口，由 LLM 侧 / 轮椅侧调用。

## 6. 验收测试

| 测试 | 指标 | 目标（初值，可调） |
|---|---|---|
| 控制词识别（目标说话人，中/英/混说） | 命令准确率 | ≥95%（静止）/ ≥90%（行驶中） |
| 路人说方向词 | 错接受率 FAR | ≤1%（按指令时长 <1 s / ≥1 s 分档报告） |
| 目标说话人被拒 | 错拒绝率 FRR | ≤10%（同样分档报告） |
| 路人/目标说停止词 | 漏检率 | ≤1%（越低越好） |
| 停止词延迟 | 关键词说完→事件 | P95 < 500 ms（本机运行；一期，原定 300 ms，见 §4.1） |
| 方向词延迟 | 指令说完→事件（`t_emit - t_audio_end`） | P95 < 800 ms（含 `min_silence_ms` 等待；需要时调低） |
| 日常说话/电视声 | 误触发率（停止词、方向词分开） | 记录次/小时 |
| 断流/断网/backend 异常 | 心跳与降级 | 按 §4.3 行为 |
| 回归 | 现有 `run_server_openai.py` | 行为不变（§0） |
| 马来语控制词（二期） | 命令准确率 | 待定 |

先做录音回放离线评测集（目标说话人 + 干扰人 + 电机噪声叠加，音频带采集时间戳），再上实机。

### 6.1 评测集与工具

**录音目录约定**（每个文件只录一句；文件名决定标注，不用另写表格）：

```
<dataset>/
  enroll/target.wav                          目标用户 5–30 s（中+英），用来建声纹
  commands/<intent>/*.wav                    目标用户每个控制词 3–5 遍，每段一次（§4.2）
  <角色>-<人名>/<条件>/<intent>_<语言>_<编号>.wav
      角色 target | other；条件 static | moving | …（可省略这一层，默认 static）
      intent 为 §3 的指令名，或 none（日常说话 / 电视，不应触发任何指令）
例：target-troy/static/turn_left_zh_01.wav、other-amy/moving/stop_en_03.wav、other-tv/static/none_zh_01.wav
```

**建议录制量（一期起步）**：目标用户每个指令 × 中英 × 静止/行驶 各 10 遍；至少 3 名路人，每人每个方向词 5 遍、停止词 5 遍；日常说话 + 电视声共 ≥ 30 分钟（用于"误触发次/小时"）。行驶中录一段 ≥ 5 分钟的纯电机噪声放到 `noise/`。

**工具**：
1. `python scripts/wheelchair_dataset.py manifest <dataset>`：扫描目录生成 `manifest.jsonl`，命名不符的文件会列出。
2. `python scripts/wheelchair_dataset.py mix <dataset> --snr 10 5 0 --noise <dataset>/noise`：按语音能量把噪声叠加到指定信噪比，生成 `mixed/` 和 `manifest_mixed.jsonl`。还没有真实噪声时可用 `--synthetic motor wind` 临时代替（合成噪声不能代替实测）。
3. `python scripts/eval_wheelchair.py <dataset>`：用与线上完全相同的代码（会话、停止词快路径、路由）逐条回放，输出 `eval/report.md`（§6 各项与目标对照、按指令时长和噪声分档）、`report.json`、`clips.jsonl`（每条的事件和判定）、`scores.csv`。使用临时声纹，不碰共用的 `profiles/`。
4. **阈值标定**：报告里单独对声纹分数做阈值扫描（整体声纹分数对应 `speaker_threshold`，指令片段分数对应 `command_threshold`），给出 EER 和"FAR ≤ 1% 的最低阈值"。用它替换 §4.2 里 0.6 的占位值。
5. 停止词模型单独评测：`scripts/eval_kws.py`（§4.1）。

**评测方法说明**：回放比实时快，延迟按"事件触发时的音频位置 − 语音结束位置 + 该块处理时间"重建，前提是处理速度跟得上实时（报告里给出最慢一条的实时倍数，必须 > 1）。不含网络和麦克风缓冲；TTL 规则在离线回放中不生效。

**已发现并修正**：事件里的 `t_audio_end` 原来是 VAD 分段的结束时间，含 `speech_pad_ms`（200 ms）的尾部静音，导致按事件算的延迟和 TTL 年龄都少算约 200 ms。现在改为语音真正结束的时间。按此口径（假模型、STT 耗时为 0），`min_silence_ms: 400` 时方向词约 500 ms；默认 500 ms 时约 600 ms，再加上真实 STT 耗时，离 800 ms 目标的余量不大，需实测后再决定是否调低 `min_silence_ms`。

## 7. 开发清单（建议顺序，全部在 `wheelchair` 分支）

1. 搭骨架：`tsasr/wheelchair/`、`run_server_wheelchair.py`、`config_wheelchair.yaml`；确认与现有服务可分别启动、互不影响（§0）。
2. `command` 模块：词表加载（热加载）+ 整句匹配 + 事件输出（§2、§3）。
3. 事件总线 `/ws/events` + 心跳 + 时间戳（本机采集 / 客户端时间戳）。
4. 停止词快路径：sherpa-onnx KWS，与分段并行（§4.1）。
5. 声纹门控接入命令模块，加短指令策略和降级逻辑（§4.2、§4.3）。
6. 第二个 STT 槽（控制 STT + 长句 STT），对话链路 `utterance` 事件。
7. 离线评测脚本 + 噪声叠加数据集（§6）。
8. 本地 TTS backend。
9. 实机：平板 / 轮椅本机 + 外接麦克风 + 电机噪声下复测。
10. 二期：马来语控制词、confirm/cancel 等待窗口。
11. 优化（不阻塞一期）：查 chunk-8 KWS 模型的可行性，目标把停止词延迟压回 300 ms（§4.1）。

## 8. 已知情况 / 还需要确认的

已知：
- 现有 OpenAI 兼容服务已部署在 Linux 实验室服务器上（`scripts/server.sh`，默认 profile `Troy_mic_test`，端口 8001），通过 SSH 隧道访问（`scripts/start_tunnel.bat`）。
- 现有声纹编码器最短可靠长度 1.0 s；分段默认 `min_silence_ms=500`。

还需要确认：
- 现有服务的 STT / 声纹实际延迟和准确率（服务器上实测）。
- 马来语控制词是否必须在一期做（本文默认二期）。
- 服务器 GPU 型号与显存（决定能否同时跑声纹、SenseVoice、Whisper large-v3、Qwen-27B FP8）。
- 轮椅本机（或平板）的硬件，能否本地运行 KWS（预计 CPU 即可）以及是否也跑控制链路。
