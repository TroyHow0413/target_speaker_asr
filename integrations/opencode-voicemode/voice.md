---
description: Hands-free voice conversation via VoiceMode / 连续语音对话（说 "stop voice" 或 "结束语音" 退出）
---
Enter continuous voice mode. Follow these rules for the rest of this conversation:

1. Right now, call the voicemode `converse` tool to listen to me: no `message` (or a very short one),
   `wait_for_response: true`, `skip_tts: true`.
2. The text the tool returns is what I said this turn. Treat it as a normal message from me: answer questions,
   read or change code, run tools, as you normally would. Write your answer as text.
3. Reply in the language I spoke in that turn (Chinese, English, Malay, or mixed).
4. As soon as you have finished handling a turn, **call `converse` again to keep listening**. Do not wait for me to
   press a key or type anything.
5. If `converse` returns nothing, only noise, or "No speech detected", do not answer; just call `converse` again.
6. If I say any exit phrase, reply "Voice mode off / 已退出语音模式" and stop calling `converse`.
   Exit phrases (match loosely, the speech-to-text may vary the wording):
   - English: "stop voice", "exit voice", "voice off"
   - 中文："结束语音"、"停止语音"、"退出语音"

$ARGUMENTS
