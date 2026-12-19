# ADK Utils Go

面向 [Google ADK (Go)](https://google.github.io/adk-docs/) 的轻量模型适配器库，聚焦将主流大模型官方 SDK 适配为 `model.LLM` 接口。

## 模块结构

```
adk-utils-go/
└── genai/
    ├── common/                # 三适配器共享的线格式规则与基础工具（HTTPOptions、Schema 深拷贝与标准化、工具参数归一化）
    ├── anthropic/             # Anthropic Messages 协议适配器（anthropic-sdk-go/v2）
    └── openai/
        ├── completions/       # OpenAI / 兼容服务 Chat Completions 适配器（openai-go/v4，支持 Dialect 扩展）
        └── responses/         # OpenAI Responses API (/v1/responses) 无状态适配器（openai-go/v4）
```

## 核心依赖

- Go `1.27.3+`
- `google.golang.org/adk/v2` `v2.11.0+`
- `google.golang.org/genai` `v1.82.0+`
- `github.com/anthropics/anthropic-sdk-go/v2` `v2.18.0+`
- `github.com/openai/openai-go/v4` `v4.3.0+`

## 安装

```bash
go get github.com/zed7th/adk-utils-go
```

## 适配器用法

### 1. Anthropic Messages（`genai/anthropic`）

基于 `anthropic-sdk-go/v2`（API 版本 `2026-10-21`，原生强类型 `MessageParam` / `ThinkingConfigParamUnion` / `OutputConfigParam`）：

```go
import genaianthropic "github.com/zed7th/adk-utils-go/genai/anthropic"

llmModel := genaianthropic.New(genaianthropic.Config{
    APIKey:               os.Getenv("ANTHROPIC_API_KEY"),
    BaseURL:              "https://your-endpoint/apps/anthropic",
    ModelName:            "claude-opus-4-8",
    MaxOutputTokens:      32000,
    ThinkingMode:         genaianthropic.ThinkingModeAdaptive, // adaptive / enabled / between_tools / disabled
    ThinkingEffort:       "medium",                            // low / medium / high / xhigh / max
    DisablePromptCaching: false,
    HTTPOptions:          genaianthropic.HTTPOptions{Client: sharedHTTPClient},
})
```

核心能力：
- **思考协议形态**：支持 `adaptive`、`enabled`（classic 预算自动夹紧，以及无预算 `enabled + effort` 形态）、`between_tools` 与 `disabled`；单次请求可通过 `req.Config.ThinkingConfig` 覆盖 `effort` 或以 `ThinkingBudget=0` 显式关闭。
- **结构化输出**：`req.Config.ResponseSchema` / `ResponseJsonSchema` 通过 SDK v2 原生 `OutputConfig.Format` 下发，可与 `OutputConfig.Effort` 共存；自动剥离 Claude 拒绝的 JSON Schema 关键字并按字母序追加至对应节点 `description`，补齐对象 `additionalProperties: false`，对非 object 根 schema 自动执行 `result` 单属性包装与流式/非流式响应拆包。
- **缓存与媒体边界**：默认启用 3 断点 Prompt Caching；单次请求设置 `req.Config.CacheControl.Mode == OFF` 时跳过本次断点注入避免触发缓存写计费；对 `genai v1.82.0` 新增的 `Part.*Metadata` 安全透传/忽略。
- **历史自动修复**：双向清理孤立 `tool_use` / `tool_result`、合并相邻同角色消息、裁切尾消息尾部空白并移除空尾消息。

### 2. OpenAI Chat Completions（`genai/openai/completions`）

基于 `openai-go/v4`，默认 OpenAI 纯净线格式，通过 `Dialect` 按需叠加兼容厂商方言（如 `completions.DeepSeek`、`completions.NewTextDialect()`、`completions.OpenRouter`）：

```go
import genaiopenai "github.com/zed7th/adk-utils-go/genai/openai/completions"

llmModel := genaiopenai.New(genaiopenai.Config{
    APIKey:                 os.Getenv("OPENAI_API_KEY"),
    BaseURL:                "https://api.deepseek.com/v1",
    ModelName:              "deepseek-reasoner",
    MaxOutputTokens:        16384,
    UseMaxCompletionTokens: false, // 面向 OpenAI 推理模型时设为 true 改发 max_completion_tokens
    PromptCacheKey:         "",
    Dialect:                genaiopenai.DeepSeek,
    HTTPOptions:            genaiopenai.HTTPOptions{Client: sharedHTTPClient},
})
```

### 3. OpenAI Responses API（`genai/openai/responses`）

基于 `openai-go/v4`，以无状态方式驱动 `/v1/responses`（`store=false` + `reasoning.encrypted_content` 通道指纹校验回放），适合 GPT-5 / 推理系列模型：

```go
import genairesponses "github.com/zed7th/adk-utils-go/genai/openai/responses"

llmModel := genairesponses.New(genairesponses.Config{
    APIKey:          os.Getenv("OPENAI_API_KEY"),
    ModelName:       "gpt-5.5",
    MaxOutputTokens: 32000,
    PromptCacheKey:  "",
    HTTPOptions:     genairesponses.HTTPOptions{Client: sharedHTTPClient},
})
```

## 通用契约与安全防线

- **统一传输治理**：三适配器共享 `genai/common.HTTPOptions`（类型别名导出），支持注入共享 `*http.Client` 与可选 `MaxRetries`。对 OpenAI v4 的本机回环明文开发端点（`http://localhost` / `http://127.0.0.1`）自动附带 `WithUnsafeAllowHTTP`，远端 `https://` 保持严格校验。
- **流式防泄漏与空流保护**：三适配器流式路径均显式 `defer stream.Close()`，并在上游返回 200 空流时显式报错，不静默产出空终态响应。
- **只读转换与参数归一化**：工具与结构化输出 Schema 统一深拷贝后再标准化，避免并发写竞争；OpenAI Completions 与 Responses 共享 strict schema 规范化（兼容 `["object", "null"]` / `[]string{"object", "null"}` 可空对象，不适配子集自动降级 `strict=false`）；空工具参数/响应统一序列化为 `{}`，解析 `"null"` 一律返回非 `nil` 空 map。
- **完整上游错误诊断**：OpenAI 适配器自动为 `*openai.Error` 补齐 `RawJSON()` 响应体且保持 `errors.As[*openai.Error]` 兼容。

## 测试

```bash
go vet ./...
go test -race -count=1 ./...
```

## License

Apache 2.0
