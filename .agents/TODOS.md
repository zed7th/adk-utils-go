# TODOs

- [ ] **OpenAI Responses / Completions 真机冒烟**：对启用了 `PromptCacheKey` 与 `UseMaxCompletionTokens` 的目标模型做一次真实端点验证。
- [ ] **Anthropic SDK v2 鉴权与版本头实机确认**：验证阿里云百炼 `/apps/anthropic` 与兼容网关对 `anthropic-version: 2026-10-21` 与 `Authorization: Bearer` 的兼容性（如个别旧网关只认 `X-Api-Key`，可通过 `HTTPOptions.Headers` 覆写）。
- [ ] **语音 / 实时流扩展（按需）**：若未来接入 `runner.RunLive` 双向流或音频转录，再填充 ADK `model.LLMResponse` 的 `InputTranscription` / `OutputTranscription` / `SessionResumptionHandle` 字段。
