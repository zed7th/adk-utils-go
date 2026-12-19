# AGENTS.md

`adk-utils-go` 仓库开发规范。改动 `genai/*` 适配器前请先阅读 [DECISIONS.md](./DECISIONS.md)（其中记录了关键协议取舍与约束）。

## 项目定位

面向 Google ADK（`google.golang.org/adk/v2`）的轻量 Go 模型适配器库，**仅保留 `genai/*` 模型适配器包**，不承载 session、memory、artifact 或业务观测插件。

- **Module**：`github.com/zed7th/adk-utils-go`
- **Go 版本**：`1.27.3+`
- **核心直接依赖（仅 4 项）**：
  - `google.golang.org/adk/v2`（`v2.11.0`）
  - `google.golang.org/genai`（`v1.82.0`）
  - `github.com/anthropics/anthropic-sdk-go/v2`（`v2.18.0`）
  - `github.com/openai/openai-go/v4`（`v4.3.0`）

## 目录结构

```
adk-utils-go/
└── genai/
    ├── common/                # 三适配器共享规则（HTTPOptions、MarshalToolPayload、Schema 深拷贝与标准化、工具参数解析、loopback 检测）
    ├── anthropic/             # Anthropic Messages 适配器（SDK v2，API 2026-10-21）
    └── openai/
        ├── internal/strictschema/ # OpenAI Completions 与 Responses 共享的 strict JSON Schema 判定与规范化
        ├── completions/       # OpenAI / 兼容服务 Chat Completions 适配器（SDK v4 + Dialect）
        └── responses/         # OpenAI Responses API 无状态适配器（SDK v4）
```

## 常用命令

```bash
go vet ./...
go test -race -count=1 ./...
go mod tidy && go mod verify
```

## 适配器跨协议不变量

1. **输入只读（D2）**：不得修改调用方传入的 `genai.Content`、`genai.Part` 或工具 Schema map（一律经 `common.DeepCopySchema` 深拷贝后规范化）。
2. **工具载荷对称（D1）**：出站空参数/空响应经 `common.MarshalToolPayload` 统一输出 `{}`；入站解析 `"null"` 一律返回非 `nil` 空 `map[string]any{}`。
3. **流式安全与空流显式报错**：所有 `generateStream` 必须 `defer stream.Close()`，且空响应/空流返回明确错误而非空 `TurnComplete=true`。
4. **双向工具配对修复**：三个适配器在出站前均清理未配对的孤立工具调用与孤立工具结果（Anthropic 另负责相邻同角色消息合并）。
5. **统一 `tool_choice` 映射（D3）**：`ModeAuto` / `ModeNone` / `ModeAny`（单名定点、多名称回退并记录 `slog.Warn`）。
