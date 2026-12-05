// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"regexp"
	"strings"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
	"github.com/anthropics/anthropic-sdk-go/v2/packages/param"
	"github.com/zed7th/adk-utils-go/genai/common"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

var _ model.LLM = &Model{}

var (
	ErrNoContentInResponse = errors.New("no content in Anthropic response")
)

// anthropicToolIDPattern matches valid Anthropic tool_use IDs: ^[a-zA-Z0-9_-]+$
var anthropicToolIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)

// Model implements model.LLM using the official Anthropic Go SDK.
type Model struct {
	client               *anthropic.Client
	modelName            string
	maxOutputTokens      int
	thinkingBudgetTokens int
	thinkingEffort       string
	thinkingMode         string
	thinkingDisplay      string
	disablePromptCaching bool
}

// 思考模式常量，用于选择下发给 Messages API 的思考协议形态：
//   - ThinkingModeEnabled：支持 classic 固定预算（thinking={"type":"enabled","budget_tokens":N}），
//     或在未设预算但设了 ThinkingEffort 时发无预算形态（thinking={"type":"enabled"} + output_config.effort，
//     适配 DeepSeek 原生 Messages 协议）。
//   - ThinkingModeAdaptive：新一代自适应形态（thinking={"type":"adaptive"} + output_config.effort）。
//   - ThinkingModeBetweenTools：仅在工具调用之间触发思考（thinking={"type":"between_tools"}，SDK v2 新增）。
//   - ThinkingModeDisabled：显式关闭思考（thinking={"type":"disabled"}）。
const (
	ThinkingModeEnabled      = "enabled"
	ThinkingModeAdaptive     = "adaptive"
	ThinkingModeBetweenTools = "between_tools"
	ThinkingModeDisabled     = "disabled"

	// minThinkingBudgetTokens classic enabled 模式下 Anthropic 协议要求的思考预算下限。
	minThinkingBudgetTokens int64 = 1024
)

// HTTPOptions 复用 genai/common 的统一 HTTP 传输层配置（类型别名保持调用方源码兼容）。
type HTTPOptions = common.HTTPOptions

// Config holds configuration for creating a new Model.
type Config struct {
	// APIKey is the Anthropic API key. If empty, the ANTHROPIC_API_KEY
	// environment variable is used instead.
	APIKey string

	// BaseURL overrides the API base URL. Leave empty for the default
	// Anthropic endpoint; set it only to target a custom or proxy host.
	BaseURL string

	// ModelName is the model identifier to call, e.g.
	// "claude-sonnet-4-5-20250929".
	ModelName string

	// MaxOutputTokens caps how many tokens Claude may generate in its
	// response. This is an output-only limit; it does not affect the input
	// or context window. When zero, the adapter defaults to 4096.
	MaxOutputTokens int

	// ThinkingMode 选择适配器默认的思考协议形态（未设时按 ThinkingEffort / ThinkingBudgetTokens 自动推导）：
	//   - ""         自动推导：设了 ThinkingEffort → adaptive；否则 ThinkingBudgetTokens > 0 → enabled；否则不下发。
	//   - "enabled"  启用形态：有 ThinkingBudgetTokens 时走 classic 固定预算；无预算有 ThinkingEffort 时发
	//                thinking={"type":"enabled"} + output_config.effort（适配 DeepSeek 等无 budget 端点）。
	//   - "adaptive" 自适应形态：thinking={"type":"adaptive"} + output_config.effort，需要 ThinkingEffort。
	//   - "disabled" 显式关闭：thinking={"type":"disabled"}。
	ThinkingMode string

	// ThinkingBudgetTokens classic "enabled" 模式的默认思考 token 预算（须 >= 1024 且 < MaxOutputTokens）。
	// 若单次请求通过 req.Config.MaxOutputTokens 缩小上限导致 budget >= max_tokens，适配器会自动夹紧或跳过思考，避免 400。
	ThinkingBudgetTokens int

	// ThinkingEffort 自适应或无预算 enabled 模式的默认思考强度（如 "low"、"medium"、"high"、"xhigh"、"max"），
	// 经 SDK 原生强类型写入 output_config.effort；单次请求可通过 req.Config.ThinkingConfig.ThinkingLevel 覆盖。
	ThinkingEffort string

	// ThinkingDisplay 可选，控制响应中思考块的呈现方式（"summarized" 或 "omitted"），
	// 留空时省略该字段以遵循模型默认行为。仅在 adaptive 或 enabled 模式下生效。
	ThinkingDisplay string

	// HTTPOptions carries optional HTTP-level overrides, such as extra
	// request headers or a shared *http.Client.
	HTTPOptions HTTPOptions

	// MaxRetries 可选，控制底层 SDK 在可重试错误上的最大重试次数；
	// 为 nil 时遵循 SDK 默认策略（通常为 2 次），设为 0 可禁用 SDK 自动重试。
	MaxRetries *int

	// DisablePromptCaching turns OFF the cache_control breakpoints the
	// adapter stamps on every request (see caching.go). Caching is on
	// by default because it only ever lowers the bill: requests whose
	// prefix is below Anthropic's minimum cacheable length are simply
	// not cached, with no error and no extra cost. Disable it only for
	// proxies/gateways that reject the cache_control field.
	DisablePromptCaching bool
}

// New creates an Anthropic client from config (API key, base URL, model name).
func New(cfg Config) *Model {
	opts := []option.RequestOption{}

	if cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(cfg.APIKey))
	}
	if cfg.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(cfg.BaseURL))
	}
	if cfg.HTTPOptions.Client != nil {
		opts = append(opts, option.WithHTTPClient(cfg.HTTPOptions.Client))
	}
	if cfg.MaxRetries != nil {
		opts = append(opts, option.WithMaxRetries(*cfg.MaxRetries))
	}
	for k, vals := range cfg.HTTPOptions.Headers {
		for _, v := range vals {
			opts = append(opts, option.WithHeaderAdd(k, v))
		}
	}

	client := anthropic.NewClient(opts...)

	return &Model{
		client:               &client,
		modelName:            cfg.ModelName,
		maxOutputTokens:      cfg.MaxOutputTokens,
		thinkingBudgetTokens: cfg.ThinkingBudgetTokens,
		thinkingEffort:       cfg.ThinkingEffort,
		thinkingMode:         cfg.ThinkingMode,
		thinkingDisplay:      cfg.ThinkingDisplay,
		disablePromptCaching: cfg.DisablePromptCaching,
	}
}

// resolveThinkingMode 按适配器静态配置推导默认思考模式；显式指定的合法模式优先，
// 否则按 ThinkingEffort → adaptive、ThinkingBudgetTokens > 0 → enabled 推导。
func (m *Model) resolveThinkingMode() string {
	switch m.thinkingMode {
	case ThinkingModeAdaptive, ThinkingModeEnabled, ThinkingModeBetweenTools, ThinkingModeDisabled:
		return m.thinkingMode
	}
	if m.thinkingEffort != "" {
		return ThinkingModeAdaptive
	}
	if m.thinkingBudgetTokens > 0 {
		return ThinkingModeEnabled
	}
	return ""
}

// convertThinkingLevel 将 genai.ThinkingLevel 映射为 Anthropic output_config.effort 字符串。
func convertThinkingLevel(level genai.ThinkingLevel) string {
	switch level {
	case genai.ThinkingLevelMinimal, genai.ThinkingLevelLow:
		return string(anthropic.OutputConfigEffortLow)
	case genai.ThinkingLevelMedium:
		return string(anthropic.OutputConfigEffortMedium)
	case genai.ThinkingLevelHigh:
		return string(anthropic.OutputConfigEffortHigh)
	default:
		return ""
	}
}

// resolveThinkingForRequest 合并适配器默认配置与单次请求级 req.Config.ThinkingConfig，
// 返回本次请求实际生效的思考模式、effort 与 budget（均不修改调用方入参）。
func (m *Model) resolveThinkingForRequest(req *model.LLMRequest) (mode, effort string, budget int64) {
	mode = m.resolveThinkingMode()
	effort = m.thinkingEffort
	budget = int64(m.thinkingBudgetTokens)

	if req == nil || req.Config == nil || req.Config.ThinkingConfig == nil {
		return mode, effort, budget
	}
	tc := req.Config.ThinkingConfig

	// 1. 请求级显式关闭思考（ThinkingBudget == 0）优先级最高。
	if tc.ThinkingBudget != nil && *tc.ThinkingBudget == 0 {
		return ThinkingModeDisabled, "", 0
	}

	// 2. 请求级指定正数预算：仅当适配器未显式锁定 adaptive / between_tools / disabled 时生效，
	// 避免对拒绝 classic budget_tokens 的模型降级触发 400。
	if tc.ThinkingBudget != nil && *tc.ThinkingBudget > 0 {
		if m.thinkingMode != ThinkingModeAdaptive &&
			m.thinkingMode != ThinkingModeBetweenTools &&
			m.thinkingMode != ThinkingModeDisabled {
			return ThinkingModeEnabled, effort, int64(*tc.ThinkingBudget)
		}
	}

	// 3. 请求级指定思考等级：覆盖自适应模式、between_tools 或无预算 enabled 模式的 effort；
	// 适配器未配置默认思考时自动启用 adaptive 模式。
	if lvl := convertThinkingLevel(tc.ThinkingLevel); lvl != "" {
		switch mode {
		case ThinkingModeDisabled:
			// 适配器显式锁定关闭时，仅凭 ThinkingLevel 不强行开启。
		case ThinkingModeEnabled:
			if budget <= 0 {
				effort = lvl
			}
		case ThinkingModeAdaptive, ThinkingModeBetweenTools:
			effort = lvl
		default:
			mode = ThinkingModeAdaptive
			effort = lvl
		}
	}

	return mode, effort, budget
}

// clampThinkingBudget 将 classic enabled 模式的思考预算约束在合法范围 (< maxTokens) 内。
// 当 maxTokens <= minThinkingBudgetTokens 时无法容纳任何合法预算，返回 0 表示本次请求跳过 thinking。
func clampThinkingBudget(budget, maxTokens int64) int64 {
	if budget <= 0 {
		return 0
	}
	if budget < maxTokens {
		return budget
	}
	if maxTokens <= minThinkingBudgetTokens {
		return 0
	}
	return max(minThinkingBudgetTokens, maxTokens/2)
}

// applyThinkingParams 使用 SDK 原生强类型将本次请求的思考参数写入 params.Thinking 与 params.OutputConfig。
func (m *Model) applyThinkingParams(params *anthropic.MessageNewParams, req *model.LLMRequest, maxTokens int64) error {
	mode, effort, budget := m.resolveThinkingForRequest(req)

	switch mode {
	case ThinkingModeDisabled:
		disabled := anthropic.NewThinkingConfigDisabledParam()
		params.Thinking = anthropic.ThinkingConfigParamUnion{OfDisabled: &disabled}
		return nil

	case ThinkingModeBetweenTools:
		params.Thinking = anthropic.ThinkingConfigParamUnion{
			OfBetweenTools: &anthropic.ThinkingConfigBetweenToolsParam{},
		}
		if effort != "" {
			params.OutputConfig.Effort = anthropic.OutputConfigEffort(effort)
		}
		return nil

	case ThinkingModeAdaptive:
		if effort == "" {
			return fmt.Errorf("anthropic: thinking mode %q requires a non-empty ThinkingEffort", ThinkingModeAdaptive)
		}
		adaptive := &anthropic.ThinkingConfigAdaptiveParam{}
		if m.thinkingDisplay != "" {
			adaptive.Display = anthropic.ThinkingConfigAdaptiveDisplay(m.thinkingDisplay)
		}
		params.Thinking = anthropic.ThinkingConfigParamUnion{OfAdaptive: adaptive}
		params.OutputConfig.Effort = anthropic.OutputConfigEffort(effort)
		return nil

	case ThinkingModeEnabled:
		if budget > 0 {
			effective := clampThinkingBudget(budget, maxTokens)
			if effective <= 0 {
				// 本次请求 max_tokens 过小，不足以容纳合法 classic budget，跳过 thinking 避免 400。
				return nil
			}
			enabled := &anthropic.ThinkingConfigEnabledParam{
				BudgetTokens: effective,
			}
			if m.thinkingDisplay != "" {
				enabled.Display = anthropic.ThinkingConfigEnabledDisplay(m.thinkingDisplay)
			}
			params.Thinking = anthropic.ThinkingConfigParamUnion{OfEnabled: enabled}
			return nil
		}
		if effort != "" {
			// 无预算的 enabled + effort 形态（如 DeepSeek 原生 Messages 协议）：
			// ThinkingConfigEnabledParam.BudgetTokens 为必填字段，使用 param.Override 发送纯净 {"type":"enabled"}。
			obj := map[string]any{"type": ThinkingModeEnabled}
			if m.thinkingDisplay != "" {
				obj["display"] = m.thinkingDisplay
			}
			params.Thinking = param.Override[anthropic.ThinkingConfigParamUnion](obj)
			params.OutputConfig.Effort = anthropic.OutputConfigEffort(effort)
			return nil
		}
		return fmt.Errorf("anthropic: thinking mode %q requires ThinkingBudgetTokens > 0 or ThinkingEffort", ThinkingModeEnabled)

	default:
		return nil
	}
}

// Name returns the model name (e.g. "claude-sonnet-4-5-20250929").
func (m *Model) Name() string {
	return m.modelName
}

// Capabilities 声明模型可选能力（保持保守零值，避免与工具同时下发原生 ResponseSchema）。
func (m *Model) Capabilities() model.Capabilities {
	return model.Capabilities{}
}

// GenerateContent sends the request to Anthropic and returns responses (streaming or single).
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}
	return m.generate(ctx, req)
}

// generate sends a single request and yields one complete response.
func (m *Model) generate(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildMessageParams(req)
		if err != nil {
			yield(nil, err)
			return
		}

		resp, err := m.client.Messages.New(ctx, params)
		if err != nil {
			yield(nil, err)
			return
		}

		llmResp, err := m.convertResponse(resp)
		if err != nil {
			yield(nil, err)
			return
		}

		yield(llmResp, nil)
	}
}

// generateStream sends a request and yields partial responses as they arrive, then a final complete one.
func (m *Model) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildMessageParams(req)
		if err != nil {
			yield(nil, err)
			return
		}

		stream := m.client.Messages.NewStreaming(ctx, params)
		// 显式关闭响应体：调用方提前退出迭代或解析出错时防止 HTTP 连接泄漏。
		defer stream.Close()

		message := anthropic.Message{}

		for stream.Next() {
			event := stream.Current()
			if err := message.Accumulate(event); err != nil {
				yield(nil, err)
				return
			}

			// Yield partial text content
			switch eventVariant := event.AsAny().(type) {
			case anthropic.ContentBlockDeltaEvent:
				switch deltaVariant := eventVariant.Delta.AsAny().(type) {
				case anthropic.TextDelta:
					if deltaVariant.Text != "" {
						part := &genai.Part{Text: deltaVariant.Text}
						llmResp := &model.LLMResponse{
							Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}},
							Partial:      true,
							TurnComplete: false,
						}
						if !yield(llmResp, nil) {
							return
						}
					}
				case anthropic.ThinkingDelta:
					// TODO(test): no coverage for the streaming thinking path.
					// Asserting it needs a mock of the SDK's SSE stream; left as
					// a follow-up. The non-streaming wire body is covered by
					// TestWireBody_* and the block round-trip by TestThinkingBlockRoundTrip.
					if deltaVariant.Thinking != "" {
						part := &genai.Part{Text: deltaVariant.Thinking, Thought: true}
						llmResp := &model.LLMResponse{
							Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}},
							Partial:      true,
							TurnComplete: false,
						}
						if !yield(llmResp, nil) {
							return
						}
					}
				}
			}
		}

		if err := stream.Err(); err != nil {
			yield(nil, err)
			return
		}

		// Build final aggregated response
		llmResp, err := m.convertResponse(&message)
		if err != nil {
			yield(nil, err)
			return
		}

		llmResp.Partial = false
		llmResp.TurnComplete = true
		yield(llmResp, nil)
	}
}

// buildMessageParams converts an LLMRequest into Anthropic's API format (system prompt, messages, tools, config).
func (m *Model) buildMessageParams(req *model.LLMRequest) (anthropic.MessageNewParams, error) {
	// Default max tokens (required by Anthropic API)
	maxTokens := int64(4096)
	if m.maxOutputTokens > 0 {
		maxTokens = int64(m.maxOutputTokens)
	}
	if req != nil && req.Config != nil && req.Config.MaxOutputTokens > 0 {
		maxTokens = int64(req.Config.MaxOutputTokens)
	}

	params := anthropic.MessageNewParams{
		Model:     anthropic.Model(m.modelName),
		MaxTokens: maxTokens,
	}

	// 按合并后的思考模式与协议防御规则填充强类型 Thinking / OutputConfig 字段。
	if err := m.applyThinkingParams(&params, req, maxTokens); err != nil {
		return anthropic.MessageNewParams{}, err
	}

	// Add system instruction if present
	if req != nil && req.Config != nil && req.Config.SystemInstruction != nil {
		systemText := extractTextFromContent(req.Config.SystemInstruction)
		if systemText != "" {
			params.System = []anthropic.TextBlockParam{
				{Text: systemText},
			}
		}
	}

	// Convert content messages
	messages := []anthropic.MessageParam{}
	if req != nil {
		for _, content := range req.Contents {
			msg, err := m.convertContentToMessage(content)
			if err != nil {
				return anthropic.MessageNewParams{}, err
			}
			if msg != nil {
				messages = append(messages, *msg)
			}
		}
	}

	// Repair message history to comply with Anthropic's requirements
	// (adjacent same-role merging + bidirectional tool_use/tool_result pairing)
	messages = repairMessageHistory(messages)
	messages = trimFinalAssistantWhitespace(messages)

	params.Messages = messages

	// Apply config settings
	// 注意：Anthropic API 2026-10-21（SDK v2）已彻底移除 temperature / top_p / top_k 采样参数，
	// 因此这里不再映射采样参数，避免在 v2 端点触发 400。
	if req != nil && req.Config != nil {
		if len(req.Config.StopSequences) > 0 {
			params.StopSequences = req.Config.StopSequences
		}

		// 结构化输出：通过 SDK v2 原生 OutputConfig.Format 透传 JSON Schema，与 Effort 共存。
		if err := applyResponseSchema(&params, req.Config); err != nil {
			return anthropic.MessageNewParams{}, err
		}

		// Convert tools
		if len(req.Config.Tools) > 0 {
			tools, err := m.convertTools(req.Config.Tools)
			if err != nil {
				return anthropic.MessageNewParams{}, err
			}
			params.Tools = tools
		}

		// ToolConfig -> tool_choice
		if req.Config.ToolConfig != nil && req.Config.ToolConfig.FunctionCallingConfig != nil {
			fcc := req.Config.ToolConfig.FunctionCallingConfig
			switch fcc.Mode {
			case genai.FunctionCallingConfigModeAuto:
				params.ToolChoice = anthropic.ToolChoiceUnionParam{
					OfAuto: &anthropic.ToolChoiceAutoParam{},
				}
			case genai.FunctionCallingConfigModeNone:
				params.ToolChoice = anthropic.ToolChoiceUnionParam{
					OfNone: &anthropic.ToolChoiceNoneParam{},
				}
			case genai.FunctionCallingConfigModeAny:
				if len(fcc.AllowedFunctionNames) == 1 {
					params.ToolChoice = anthropic.ToolChoiceParamOfTool(fcc.AllowedFunctionNames[0])
				} else {
					if len(fcc.AllowedFunctionNames) > 1 {
						slog.Warn("anthropic: tool_choice does not support multiple allowed function names; falling back to type=any",
							"model", m.modelName,
							"allowed_count", len(fcc.AllowedFunctionNames),
						)
					}
					params.ToolChoice = anthropic.ToolChoiceUnionParam{
						OfAny: &anthropic.ToolChoiceAnyParam{},
					}
				}
			}
		}
	}

	// Prompt caching: stamp the cache_control breakpoints LAST so every
	// section (system, tools, repaired messages) is in its final shape.
	// See caching.go for the breakpoint strategy.
	if !m.disablePromptCaching {
		applyCacheControl(&params)
	}

	return params, nil
}

// convertContentToMessage transforms a genai.Content (text, images, tool calls/results) into an Anthropic message.
func (m *Model) convertContentToMessage(content *genai.Content) (*anthropic.MessageParam, error) {
	if content == nil {
		return nil, nil
	}
	role := convertRoleToAnthropic(content.Role)

	var blocks []anthropic.ContentBlockParamUnion

	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		// Reasoning parts must be reconstructed as their dedicated block
		// types and placed before tool_use, which is the order Anthropic
		// expects when a turn carries both. A thought Part with non-empty
		// Text is a normal thinking block (echo Text + signature); a
		// thought Part with empty Text carries a redacted_thinking blob in
		// ThoughtSignature. See convertResponse for the inverse mapping.
		//
		// Anthropic only accepts thinking/redacted_thinking blocks inside
		// assistant messages and rejects the whole request with a 400
		// otherwise. Thought parts can legitimately appear under a user
		// role: the ADK contents processor rewrites events authored by a
		// DIFFERENT agent as user-role "For context:" content
		// (ConvertForeignEvent) and passes non-text parts - including
		// signature-only thought parts - through verbatim. Those foreign
		// reasoning blocks are useless as context (their signatures belong
		// to another conversation anyway), so drop them instead of letting
		// the API bounce the request.
		if part.Thought {
			if role != roleAssistant {
				continue
			}
			if part.Text != "" {
				blocks = append(blocks, anthropic.ContentBlockParamUnion{
					OfThinking: &anthropic.ThinkingBlockParam{
						Thinking:  part.Text,
						Signature: string(part.ThoughtSignature),
					},
				})
			} else if len(part.ThoughtSignature) > 0 {
				blocks = append(blocks, anthropic.ContentBlockParamUnion{
					OfRedactedThinking: &anthropic.RedactedThinkingBlockParam{
						Data: string(part.ThoughtSignature),
					},
				})
			}
			continue
		}

		if part.Text != "" {
			blocks = append(blocks, anthropic.NewTextBlock(part.Text))
		}

		if part.InlineData != nil {
			block, err := convertInlineDataToBlock(part.InlineData)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, *block)
		}

		if part.FileData != nil {
			block, err := convertFileDataToBlock(part.FileData)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, *block)
		}

		if part.FunctionCall != nil {
			// Skip ADK internal framework parts (HITL confirmation
			// protocol): they are not tools the model declared, and
			// replaying them breaks tool_use/tool_result pairing.
			if common.IsADKInternalCall(part.FunctionCall.Name) {
				continue
			}
			input, err := common.MarshalToolPayload(part.FunctionCall.Args)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal function call args: %w", err)
			}
			blocks = append(blocks, anthropic.ContentBlockParamUnion{
				OfToolUse: &anthropic.ToolUseBlockParam{
					ID:    sanitizeToolID(part.FunctionCall.ID),
					Name:  part.FunctionCall.Name,
					Input: input,
				},
			})
		}

		if part.FunctionResponse != nil {
			if common.IsADKInternalCall(part.FunctionResponse.Name) {
				continue
			}
			responseJSON, err := common.MarshalToolPayload(part.FunctionResponse.Response)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal function response: %w", err)
			}
			blocks = append(blocks, anthropic.NewToolResultBlock(sanitizeToolID(part.FunctionResponse.ID), string(responseJSON), false))
		}
	}

	if len(blocks) == 0 {
		return nil, nil
	}

	msg := newRoleMessage(role, blocks)
	return &msg, nil
}

// convertResponse transforms Anthropic's response (text, tool_use blocks, usage) into the generic LLMResponse.
func (m *Model) convertResponse(resp *anthropic.Message) (*model.LLMResponse, error) {
	if resp == nil || len(resp.Content) == 0 {
		return nil, ErrNoContentInResponse
	}
	content := &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{},
	}

	// Convert content blocks
	for _, block := range resp.Content {
		switch variant := block.AsAny().(type) {
		case anthropic.TextBlock:
			content.Parts = append(content.Parts, &genai.Part{Text: variant.Text})
		case anthropic.ThinkingBlock:
			// Preserve the reasoning block AND its signature. Anthropic
			// requires the thinking block (with signature) to be echoed back
			// in the next request when the turn also contains tool_use, or
			// the follow-up call is rejected. We carry it as a thought Part:
			// Thought=true, Text=the reasoning, ThoughtSignature=signature.
			content.Parts = append(content.Parts, &genai.Part{
				Text:             variant.Thinking,
				Thought:          true,
				ThoughtSignature: []byte(variant.Signature),
			})
		case anthropic.RedactedThinkingBlock:
			// Encrypted reasoning we cannot read but MUST echo back intact.
			// Convention: a thought Part with empty Text and the opaque blob
			// in ThoughtSignature marks a redacted_thinking block (vs. a
			// normal thinking block, which always has non-empty Text).
			content.Parts = append(content.Parts, &genai.Part{
				Thought:          true,
				ThoughtSignature: []byte(variant.Data),
			})
		case anthropic.ToolUseBlock:
			content.Parts = append(content.Parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   variant.ID,
					Name: variant.Name,
					Args: convertToolInput(variant.Input),
				},
			})
		}
	}

	// Convert usage metadata.
	//
	// With prompt caching active (the default, see caching.go) Anthropic
	// reports the prompt in three buckets: InputTokens is only the
	// un-cached suffix; the cached prefix goes in CacheReadInputTokens
	// and CacheCreationInputTokens. The model still processed the full
	// prompt, so PromptTokenCount is the sum of the three. Without
	// caching both cache fields are zero and the sum is plain
	// InputTokens. CachedContentTokenCount carries the read-hit portion
	// for cost-aware consumers.
	var usageMetadata *genai.GenerateContentResponseUsageMetadata
	promptTokens := resp.Usage.InputTokens +
		resp.Usage.CacheReadInputTokens +
		resp.Usage.CacheCreationInputTokens
	if promptTokens > 0 || resp.Usage.OutputTokens > 0 {
		usageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        int32(promptTokens),
			CachedContentTokenCount: int32(resp.Usage.CacheReadInputTokens),
			CandidatesTokenCount:    int32(resp.Usage.OutputTokens),
			TotalTokenCount:         int32(promptTokens + resp.Usage.OutputTokens),
		}
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: usageMetadata,
		FinishReason:  convertStopReason(resp.StopReason),
		ModelVersion:  string(resp.Model),
		TurnComplete:  true,
	}, nil
}

// convertTools transforms genai tool definitions into Anthropic's tool format (name, description, JSON schema).
func (m *Model) convertTools(genaiTools []*genai.Tool) ([]anthropic.ToolUnionParam, error) {
	var tools []anthropic.ToolUnionParam

	for _, genaiTool := range genaiTools {
		if genaiTool == nil {
			continue
		}

		for _, funcDecl := range genaiTool.FunctionDeclarations {
			params := funcDecl.ParametersJsonSchema
			if params == nil {
				params = funcDecl.Parameters
			}

			var inputSchema anthropic.ToolInputSchemaParam
			// Type is required by Anthropic API, must be "object"
			inputSchema.Type = "object"
			if params != nil {
				// 一律经 JSON 往返得到独立副本，避免改写调用方并发共享的声明。
				schemaMap := common.DeepCopySchema(params)
				if schemaMap != nil {
					common.LowercaseSchemaTypes(schemaMap)
					schemaMap["type"] = "object"
					if req, ok := schemaMap["required"].([]any); ok {
						strs := make([]string, len(req))
						for i, v := range req {
							strs[i] = fmt.Sprint(v)
						}
						schemaMap["required"] = strs
					}
					// 整张根级 schema 通过 param.Override 交由 encoding/json 按键名排序序列化,
					// 避开 SDK ExtraFields 内部无序遍历 map 导致的随机键序,保持 tools 前缀稳定以命中 prompt cache。
					// 同步填充结构体字段以兼容直读访问,保持 ExtraFields 为 nil 确保走 Override 路径。
					inputSchema = param.Override[anthropic.ToolInputSchemaParam](schemaMap)
					inputSchema.Type = "object"
					if props, ok := schemaMap["properties"]; ok {
						inputSchema.Properties = props
					}
					if req, ok := schemaMap["required"].([]string); ok {
						inputSchema.Required = req
					}
				}
			}

			tools = append(tools, anthropic.ToolUnionParam{
				OfTool: &anthropic.ToolParam{
					Name:        funcDecl.Name,
					Description: anthropic.String(funcDecl.Description),
					InputSchema: inputSchema,
				},
			})
		}
	}

	return tools, nil
}

const (
	roleUser      = "user"
	roleAssistant = "assistant"
	roleSystem    = "system"
)

// convertRoleToAnthropic maps "user"/"model" to Anthropic's role string ("user"/"assistant").
func convertRoleToAnthropic(role string) string {
	switch role {
	case "user":
		return roleUser
	case "model":
		return roleAssistant
	default:
		return roleUser
	}
}

func newRoleMessage(role string, blocks []anthropic.ContentBlockParamUnion) anthropic.MessageParam {
	switch role {
	case roleAssistant:
		return anthropic.NewAssistantMessage(blocks...)
	default:
		return anthropic.NewUserMessage(blocks...)
	}
}

func messageRole(msg anthropic.MessageParam) string {
	switch {
	case msg.OfAssistant != nil:
		return roleAssistant
	case msg.OfUser != nil:
		return roleUser
	case msg.OfSystem != nil:
		return roleSystem
	default:
		return ""
	}
}

func messageBlocks(msg anthropic.MessageParam) []anthropic.ContentBlockParamUnion {
	switch {
	case msg.OfAssistant != nil:
		return msg.OfAssistant.Content
	case msg.OfUser != nil:
		return msg.OfUser.Content
	default:
		return nil
	}
}

func setMessageBlocks(msg *anthropic.MessageParam, blocks []anthropic.ContentBlockParamUnion) {
	switch {
	case msg.OfAssistant != nil:
		msg.OfAssistant.Content = blocks
	case msg.OfUser != nil:
		msg.OfUser.Content = blocks
	}
}

// applyResponseSchema 将 genai 的结构化输出 schema 写入 Anthropic SDK v2 原生 OutputConfig.Format。
func applyResponseSchema(params *anthropic.MessageNewParams, cfg *genai.GenerateContentConfig) error {
	var schemaMap map[string]any
	switch {
	case cfg.ResponseSchema != nil:
		var err error
		schemaMap, err = common.ConvertGenAISchema(cfg.ResponseSchema)
		if err != nil {
			return fmt.Errorf("anthropic: convert response schema: %w", err)
		}
	case cfg.ResponseJsonSchema != nil:
		schemaMap = common.DeepCopySchema(cfg.ResponseJsonSchema)
		if schemaMap == nil {
			return fmt.Errorf("anthropic: response json schema cannot be converted to a JSON schema object")
		}
	default:
		return nil
	}
	common.LowercaseSchemaTypes(schemaMap)
	params.OutputConfig.Format = anthropic.JSONOutputFormatParam{
		Schema: schemaMap,
	}
	return nil
}

// convertStopReason maps Anthropic's stop reasons to genai.FinishReason.
func convertStopReason(reason anthropic.StopReason) genai.FinishReason {
	switch reason {
	case anthropic.StopReasonEndTurn, anthropic.StopReasonStopSequence,
		anthropic.StopReasonToolUse, anthropic.StopReasonPauseTurn:
		return genai.FinishReasonStop
	case anthropic.StopReasonMaxTokens, anthropic.StopReasonModelContextWindowExceeded:
		return genai.FinishReasonMaxTokens
	case anthropic.StopReasonRefusal:
		return genai.FinishReasonSafety
	default:
		return genai.FinishReasonUnspecified
	}
}

// convertToolInput converts tool input to map[string]any for storing in genai.FunctionCall.Args.
// 保证任何情况下（含 JSON 字面量 "null"）都不返回 nil map。
func convertToolInput(input any) map[string]any {
	if input == nil {
		return map[string]any{}
	}
	if m, ok := input.(map[string]any); ok {
		if m == nil {
			return map[string]any{}
		}
		return m
	}

	var data []byte
	if raw, ok := input.(json.RawMessage); ok {
		data = raw
	} else {
		var err error
		if data, err = json.Marshal(input); err != nil {
			return map[string]any{}
		}
	}

	return common.ParseToolArgsLenient(string(data))
}

// extractTextFromContent concatenates all text parts from a genai.Content with newlines.
func extractTextFromContent(content *genai.Content) string {
	return common.ExtractText(content)
}

// sanitizeToolID replaces invalid tool IDs (chars outside [a-zA-Z0-9_-]) with a SHA256-based valid ID.
func sanitizeToolID(id string) string {
	if anthropicToolIDPattern.MatchString(id) {
		return id
	}

	// Generate a valid ID from the original using SHA256
	hash := sha256.Sum256([]byte(id))
	return "toolu_" + hex.EncodeToString(hash[:16])
}

// mergeAdjacentSameRole 合并相邻的同角色消息，满足 Anthropic 严格 user/assistant 交替约束。
func mergeAdjacentSameRole(messages []anthropic.MessageParam) []anthropic.MessageParam {
	if len(messages) == 0 {
		return messages
	}
	merged := make([]anthropic.MessageParam, 0, len(messages))
	for _, msg := range messages {
		blocks := messageBlocks(msg)
		if len(blocks) == 0 {
			continue
		}
		role := messageRole(msg)
		if n := len(merged); n > 0 && messageRole(merged[n-1]) == role {
			prev := messageBlocks(merged[n-1])
			combined := make([]anthropic.ContentBlockParamUnion, 0, len(prev)+len(blocks))
			combined = append(combined, prev...)
			combined = append(combined, blocks...)
			merged[n-1] = newRoleMessage(role, combined)
			continue
		}
		merged = append(merged, msg)
	}
	return merged
}

// repairMessageHistory 修复消息历史以满足 Anthropic 协议硬约束：
//  1. 合并相邻同角色消息（保证严格 user/assistant 交替）；
//  2. 双向清理孤立 tool_use（无紧跟 user 对应 tool_result）与孤立 tool_result（无紧前 assistant 对应 tool_use）；
//  3. 若清理产生空消息并导致前后同角色相邻，迭代收敛直至无孤立块且严格交替。
func repairMessageHistory(messages []anthropic.MessageParam) []anthropic.MessageParam {
	if len(messages) == 0 {
		return messages
	}

	current := mergeAdjacentSameRole(messages)
	for {
		result := make([]anthropic.MessageParam, 0, len(current))
		droppedAny := false

		for i := range current {
			msg := current[i]
			role := messageRole(msg)

			if role == roleAssistant {
				if len(extractToolUseIDs(msg)) > 0 {
					var matchedIDs map[string]bool
					if i+1 < len(current) && messageRole(current[i+1]) == roleUser {
						resultIDs := extractToolResultIDs(current[i+1])
						if len(resultIDs) > 0 {
							matchedIDs = make(map[string]bool, len(resultIDs))
							for _, id := range resultIDs {
								matchedIDs[id] = true
							}
						}
					}
					filteredMsg := filterToolUse(msg, matchedIDs)
					if len(messageBlocks(filteredMsg)) != len(messageBlocks(msg)) {
						droppedAny = true
					}
					if hasContent(filteredMsg) {
						result = append(result, filteredMsg)
					} else {
						droppedAny = true
					}
					continue
				}
			}

			if role == roleUser {
				if len(extractToolResultIDs(msg)) > 0 {
					var matchedIDs map[string]bool
					if n := len(result); n > 0 && messageRole(result[n-1]) == roleAssistant {
						useIDs := extractToolUseIDs(result[n-1])
						if len(useIDs) > 0 {
							matchedIDs = make(map[string]bool, len(useIDs))
							for _, id := range useIDs {
								matchedIDs[id] = true
							}
						}
					}
					filteredMsg := filterToolResult(msg, matchedIDs)
					if len(messageBlocks(filteredMsg)) != len(messageBlocks(msg)) {
						droppedAny = true
					}
					if hasContent(filteredMsg) {
						result = append(result, filteredMsg)
					} else {
						droppedAny = true
					}
					continue
				}
			}

			result = append(result, msg)
		}

		merged := mergeAdjacentSameRole(result)
		if !droppedAny && len(merged) == len(result) {
			return merged
		}
		current = merged
		if len(current) == 0 {
			return current
		}
	}
}

// trimFinalAssistantWhitespace right-trims the last text block of a trailing
// assistant message. 若裁切后该尾消息已无任何内容块，则整条移除避免发出空 content 数组。
func trimFinalAssistantWhitespace(messages []anthropic.MessageParam) []anthropic.MessageParam {
	if len(messages) == 0 {
		return messages
	}
	last := &messages[len(messages)-1]
	if messageRole(*last) != roleAssistant {
		return messages
	}

	blocks := messageBlocks(*last)
	for i := len(blocks) - 1; i >= 0; i-- {
		text := blocks[i].OfText
		if text == nil {
			continue
		}
		text.Text = strings.TrimRight(text.Text, " \t\n\r")
		if text.Text == "" {
			blocks = append(blocks[:i], blocks[i+1:]...)
			setMessageBlocks(last, blocks)
		}
		break
	}
	if len(blocks) == 0 {
		return messages[:len(messages)-1]
	}
	return messages
}

// filterToolResult 仅保留 ToolUseID 在 allowedIDs 中的 tool_result 块，其余块保持原序。
func filterToolResult(msg anthropic.MessageParam, allowedIDs map[string]bool) anthropic.MessageParam {
	blocks := messageBlocks(msg)
	filteredBlocks := make([]anthropic.ContentBlockParamUnion, 0, len(blocks))
	for _, block := range blocks {
		if block.OfToolResult != nil {
			if allowedIDs != nil && allowedIDs[block.OfToolResult.ToolUseID] {
				filteredBlocks = append(filteredBlocks, block)
			}
			continue
		}
		filteredBlocks = append(filteredBlocks, block)
	}
	return newRoleMessage(messageRole(msg), filteredBlocks)
}

// extractToolUseIDs returns all tool_use IDs from an assistant message.
func extractToolUseIDs(msg anthropic.MessageParam) []string {
	var ids []string
	for _, block := range messageBlocks(msg) {
		if block.OfToolUse != nil {
			ids = append(ids, block.OfToolUse.ID)
		}
	}
	return ids
}

// extractToolResultIDs returns all tool_result IDs from a user message.
func extractToolResultIDs(msg anthropic.MessageParam) []string {
	var ids []string
	for _, block := range messageBlocks(msg) {
		if block.OfToolResult != nil {
			ids = append(ids, block.OfToolResult.ToolUseID)
		}
	}
	return ids
}

// filterToolUse keeps tool_use blocks whose IDs are in allowedIDs. If allowedIDs is nil, removes all tool_use.
func filterToolUse(msg anthropic.MessageParam, allowedIDs map[string]bool) anthropic.MessageParam {
	var filteredBlocks []anthropic.ContentBlockParamUnion
	for _, block := range messageBlocks(msg) {
		if block.OfToolUse != nil {
			if allowedIDs != nil && allowedIDs[block.OfToolUse.ID] {
				filteredBlocks = append(filteredBlocks, block)
			}
			continue
		}
		filteredBlocks = append(filteredBlocks, block)
	}
	return newRoleMessage(messageRole(msg), filteredBlocks)
}

// convertInlineDataToBlock converts inline data to the appropriate Anthropic content block.
// Supports images (jpeg, png, gif, webp), PDFs, and plain text documents.
// Returns an error for unsupported MIME types, matching Gemini's behavior of letting
// the request fail rather than silently dropping content.
func convertInlineDataToBlock(data *genai.Blob) (*anthropic.ContentBlockParamUnion, error) {
	if data == nil {
		return nil, fmt.Errorf("inline data is nil")
	}

	mediaType := normalizeMIMEType(data.MIMEType)
	base64Data := base64.StdEncoding.EncodeToString(data.Data)

	switch {
	case mediaType == "image/jpeg" || mediaType == "image/jpg" || mediaType == "image/png" ||
		mediaType == "image/gif" || mediaType == "image/webp":
		return &anthropic.ContentBlockParamUnion{
			OfImage: &anthropic.ImageBlockParam{
				Source: anthropic.ImageBlockParamSourceUnion{
					OfBase64: &anthropic.Base64ImageSourceParam{
						MediaType: anthropic.Base64ImageSourceMediaType(mediaType),
						Data:      base64Data,
					},
				},
			},
		}, nil

	case mediaType == "application/pdf":
		return &anthropic.ContentBlockParamUnion{
			OfDocument: &anthropic.DocumentBlockParam{
				Source: anthropic.DocumentBlockParamSourceUnion{
					OfBase64: &anthropic.Base64PDFSourceParam{
						Data: base64Data,
					},
				},
			},
		}, nil

	case strings.HasPrefix(mediaType, "text/"):
		return &anthropic.ContentBlockParamUnion{
			OfDocument: &anthropic.DocumentBlockParam{
				Source: anthropic.DocumentBlockParamSourceUnion{
					OfText: &anthropic.PlainTextSourceParam{
						Data: string(data.Data),
					},
				},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported inline data MIME type for Anthropic: %s", mediaType)
	}
}

// convertFileDataToBlock maps a FileData part to an image block with a URL
// source; the URI goes through verbatim, nothing is downloaded. Images only:
// other media types need uploaded bytes (InlineData). Plain http is allowed
// for gateways on Config.BaseURL. Other schemes error instead of being
// silently dropped; gs://, the scheme genai.FileData documents, gets its own
// message pointing at InlineData. DisplayName is dropped: image blocks have
// no field for it.
func convertFileDataToBlock(data *genai.FileData) (*anthropic.ContentBlockParamUnion, error) {
	if data == nil {
		return nil, fmt.Errorf("file data is nil")
	}
	if strings.HasPrefix(data.FileURI, "gs://") {
		return nil, fmt.Errorf("file data URI %q is a Google Cloud Storage URI, which Anthropic cannot fetch: download the bytes and use InlineData instead", data.FileURI)
	}
	if !strings.HasPrefix(data.FileURI, "https://") && !strings.HasPrefix(data.FileURI, "http://") {
		return nil, fmt.Errorf("file data URI must be an http(s) URL for Anthropic, got %q", data.FileURI)
	}

	mediaType := normalizeMIMEType(data.MIMEType)
	switch mediaType {
	case "image/jpeg", "image/jpg", "image/png", "image/gif", "image/webp":
		return &anthropic.ContentBlockParamUnion{
			OfImage: &anthropic.ImageBlockParam{
				Source: anthropic.ImageBlockParamSourceUnion{
					OfURL: &anthropic.URLImageSourceParam{URL: data.FileURI},
				},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported file data MIME type for Anthropic: %s", mediaType)
	}
}

func normalizeMIMEType(mimeType string) string {
	return common.NormalizeMIMEType(mimeType)
}

// hasContent returns true if the message has at least one content block.
func hasContent(msg anthropic.MessageParam) bool {
	return len(messageBlocks(msg)) > 0
}

// lowercaseTypes recursively traverses a JSON schema map and lowercases all "type" fields.
func lowercaseTypes(m map[string]any) {
	common.LowercaseSchemaTypes(m)
}
