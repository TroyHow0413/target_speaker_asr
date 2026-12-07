---
description: 进入连续语音对话模式（VoiceMode），说"结束语音"退出
---
进入连续语音对话模式，规则如下：

1. 立即调用 voicemode 的 `converse` 工具开始听我说话：不传 message（或传一个很短的提示），`wait_for_response` 为 true，`skip_tts` 为 true。
2. 工具返回的文字就是我这一轮说的话，把它当成我的正常消息来处理（回答问题、读代码、改代码都可以），文字回答照常输出。
3. 处理完这一轮后，**马上再次调用 `converse` 继续听**，不要等我按键或打字。
4. 如果 `converse` 返回空内容或只有噪声，不要回答，直接再调用一次继续听。
5. 如果我说"结束语音"、"停止语音"或 "stop voice"，回复一句"已退出语音模式"，然后停止调用 `converse`。

$ARGUMENTS
