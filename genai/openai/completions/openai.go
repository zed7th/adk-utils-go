// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

// Package completions provides an OpenAI-compatible LLM implementation for the ADK.
// It supports both native OpenAI API and compatible providers like Ollama.
package completions

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"strings"
	"sync"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/shared"
	"github.com/zed7th/adk-utils-go/genai/common"
	"github.com/zed7th/adk-utils-go/genai/openai/internal/strictschema"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

var _ model.LLM = &Model{}

var (
	ErrNoChoicesInResponse = errors.New("no choices in OpenAI response")
)

// OpenAI enforces a 40-character limit on tool_call_id fields.
const (
	maxToolCallIDLength  = 40
	maxToolCallIDEntries = 10000
)

// Model implements model.LLM using the official OpenAI Go SDK.
// Works with OpenAI API and compatible providers (Ollama, vLLM, etc.).
type Model struct {
	client                 *openai.Client
	modelName              string
	maxOutputTokens        int
	useMaxCompletionTokens bool
	promptCacheKey         string

	// dialect carries the provider-specific behaviour this model opts into.
	// Nil means OpenAI-pure: nothing is read, sent or reshaped beyond the
	// documented OpenAI shapes. The capability fields below are the dialect
	// asserted once in New, so the hot path is a nil check, not a type
	// assertion.
	dialect          Dialect
	toolIDNormalizer ToolIDNormalizer
	paramsAdjuster   ParamsAdjuster
	reasoningDecoder ReasoningDecoder
	reasoningEncoder ReasoningEncoder
	usageDecoder     UsageDecoder
	thinkingMapper   ThinkingMapper

	// reasoningEgress is normalised in New, so the converters never
	// re-derive a default.
	reasoningEgress ReasoningEgressMode

	// extraBody holds provider extensions merged into the root of every
	// request body. It is a copy of the caller's map, read-only from here on,
	// so concurrent requests can share it.
	extraBody map[string]any

	// toolCallIDMap stores original IDs when the wire shape differs from
	// what ADK uses. Keys are the wire IDs, values the original IDs.
	toolCallIDMap   map[string]string
	toolCallIDMapMu sync.RWMutex
}

// HTTPOptions 复用 genai/common 的统一 HTTP 传输层配置（类型别名保持调用方源码兼容）。
type HTTPOptions = common.HTTPOptions

// Config holds the configuration for creating an OpenAI Model.
type Config struct {
	// APIKey for authentication. Falls back to OPENAI_API_KEY env var if empty.
	APIKey string
	// BaseURL for the API endpoint. Use for OpenAI-compatible providers.
	// Example: "http://localhost:11434/v1" for Ollama.
	BaseURL string
	// ModelName specifies which model to use (e.g., "gpt-4o", "qwen3:8b").
	ModelName string
	// MaxOutputTokens 适配器默认的单次输出 token 上限；单次请求设置 req.Config.MaxOutputTokens > 0 时可覆盖。
	MaxOutputTokens int
	// UseMaxCompletionTokens 为 true 时改用新版 max_completion_tokens 字段（适配 OpenAI o 系列/gpt-5 等推理模型），
	// 默认 false 继续使用 max_tokens 以兼容 Ollama / vLLM / DeepSeek 等旧兼容端点。
	UseMaxCompletionTokens bool
	// PromptCacheKey 可选，透传 OpenAI Prompt Cache 粘性路由键，提升长对话缓存命中率。
	PromptCacheKey string
	// MaxRetries 可选，控制底层 SDK 在可重试错误上的最大重试次数；为 nil 时遵循 SDK 默认策略。
	MaxRetries *int
	// HTTPOptions holds optional HTTP-level overrides (e.g. extra headers or shared *http.Client).
	HTTPOptions HTTPOptions
	// Dialect layers provider-specific wire behaviour onto the adapter:
	// reasoning fields on ingest and egress, tool_call_id shapes, usage
	// buckets outside the standard object, and a last pass over the request
	// params. See the Dialect type for the capability interfaces. Nil (the
	// zero value) keeps the adapter OpenAI-pure, which matches OpenAI's own
	// API: its reasoning models never expose the reasoning text in Chat
	// Completions responses, only a token count, so there is nothing to
	// read or send back. Compatible providers plug a dialect in:
	// NewTextDialect() for a plain-text reasoning field (Kimi, Mistral,
	// vLLM, ...), DeepSeek for the same fields plus the provider's strict
	// replay rule, OpenRouter for the structured reasoning_details shape,
	// or a custom implementation for a wire shape this package does not
	// know yet.
	Dialect Dialect
	// ReasoningEgress selects how thought Parts are sent back as history.
	// Empty (the zero value) means ReasoningEgressNative. Use
	// ReasoningEgressThinkTags for backends that reject an extra reasoning
	// field, or ReasoningEgressOmit to send no reasoning at all. Without
	// reasoning to send the mode changes nothing.
	ReasoningEgress ReasoningEgressMode
	// ExtraBody carries provider extensions that Chat Completions does not
	// define, merged into the root of every request body. OpenRouter's
	// reasoning controls live here, for example:
	//
	//	ExtraBody: map[string]any{
	//		"reasoning": map[string]any{"effort": "high"},
	//	}
	//
	// Values must be JSON-serialisable. A key that collides with a field the
	// adapter sets replaces it on the wire, so this is an extension point, not
	// a way to rewrite messages or model. The map is copied at construction,
	// so mutating the caller's copy afterwards changes nothing.
	ExtraBody map[string]any
}

// New creates a new OpenAI Model with the given configuration.
func New(cfg Config) *Model {
	var opts []option.RequestOption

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
	if common.ShouldAllowLoopbackHTTP(cfg.BaseURL, cfg.HTTPOptions.Client) {
		opts = append(opts, option.WithUnsafeAllowHTTP())
	}
	for k, vals := range cfg.HTTPOptions.Headers {
		for _, v := range vals {
			opts = append(opts, option.WithHeaderAdd(k, v))
		}
	}

	client := openai.NewClient(opts...)

	// An unrecognised mode degrades to the native shape reasoning providers
	// document rather than to silent data loss.
	reasoningEgress := cfg.ReasoningEgress
	switch reasoningEgress {
	case ReasoningEgressNative, ReasoningEgressThinkTags, ReasoningEgressOmit:
	default:
		reasoningEgress = ReasoningEgressNative
	}
	// A dialect that knows its provider's replay rules vetoes shapes the
	// provider rejects; the override is logged once, at construction.
	if policy, ok := cfg.Dialect.(EgressPolicy); ok {
		if effective := policy.ResolveEgress(reasoningEgress); effective != reasoningEgress {
			slog.Warn("reasoning egress overridden by the dialect",
				"model", cfg.ModelName,
				"dialect", cfg.Dialect.Name(),
				"requested", string(reasoningEgress),
				"effective", string(effective),
			)
			reasoningEgress = effective
		}
	}

	// Copied so a caller mutating its own map later cannot race with a
	// request in flight.
	var extraBody map[string]any
	if len(cfg.ExtraBody) > 0 {
		extraBody = make(map[string]any, len(cfg.ExtraBody))
		for k, v := range cfg.ExtraBody {
			extraBody[k] = v
		}
	}

	m := &Model{
		client:                 &client,
		modelName:              cfg.ModelName,
		maxOutputTokens:        cfg.MaxOutputTokens,
		useMaxCompletionTokens: cfg.UseMaxCompletionTokens,
		promptCacheKey:         cfg.PromptCacheKey,
		dialect:                cfg.Dialect,
		reasoningEgress:        reasoningEgress,
		extraBody:              extraBody,
		toolCallIDMap:          make(map[string]string),
	}
	// Capabilities are asserted once here so the conversion path only nil
	// checks. A dialect picks exactly the areas it needs.
	if d := cfg.Dialect; d != nil {
		m.toolIDNormalizer, _ = d.(ToolIDNormalizer)
		m.paramsAdjuster, _ = d.(ParamsAdjuster)
		m.reasoningDecoder, _ = d.(ReasoningDecoder)
		m.reasoningEncoder, _ = d.(ReasoningEncoder)
		m.usageDecoder, _ = d.(UsageDecoder)
		m.thinkingMapper, _ = d.(ThinkingMapper)
	}
	return m
}

// Name returns the model name.
func (m *Model) Name() string {
	return m.modelName
}

// Capabilities 声明模型可选能力（保持保守零值）。
func (m *Model) Capabilities() model.Capabilities {
	return model.Capabilities{}
}

// GenerateContent sends a request to the LLM and returns responses.
// Set stream=true for streaming responses, false for a single response.
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}
	return m.generate(ctx, req)
}

// generate sends a non-streaming request and yields a single response.
func (m *Model) generate(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildChatCompletionParams(req, false)
		if err != nil {
			yield(nil, err)
			return
		}

		resp, err := m.client.Chat.Completions.New(ctx, params)
		if err != nil {
			yield(nil, wrapOpenAIError(err))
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

// generateStream sends a streaming request and yields partial responses
// as they arrive, followed by a final aggregated response.
func (m *Model) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildChatCompletionParams(req, true)
		if err != nil {
			yield(nil, err)
			return
		}

		stream := m.client.Chat.Completions.NewStreaming(ctx, params)
		// 显式关闭流式响应体，避免调用方提前退出迭代或中途取消导致连接泄漏。
		defer stream.Close()
		acc := openai.ChatCompletionAccumulator{}
		// Reasoning is accumulated here rather than read back off acc at the
		// end: the SDK accumulator merges chunks field by field and keeps no
		// raw JSON on the aggregated message, so every non-standard field
		// (all reasoning is non-standard) is gone by the time the stream
		// ends. Without a reasoning decoder there is nothing to accumulate,
		// so this stays nil and every decode call below is skipped.
		var reasoningAcc ReasoningAccumulator
		if m.reasoningDecoder != nil {
			reasoningAcc = m.reasoningDecoder.NewAccumulator()
		}

		// Yield partial responses as chunks arrive
		for stream.Next() {
			chunk := stream.Current()
			acc.AddChunk(chunk)

			if len(chunk.Choices) == 0 {
				continue
			}

			delta := chunk.Choices[0].Delta
			// Reasoning arrives in fields the official Chat Completions schema
			// does not define, so the dialect reads it from the raw JSON
			// envelope rather than from a typed field on Delta.
			var reasoningParts []*genai.Part
			if reasoningAcc != nil {
				reasoningParts = m.reasoningDecoder.DecodeDelta(delta.RawJSON())
				reasoningAcc.AddDelta(reasoningParts)
			}

			if delta.Content == "" && len(reasoningParts) == 0 {
				continue
			}

			// Order is significant: reasoning tokens are emitted before the
			// final answer tokens, so the Part order mirrors the temporal
			// order in which the model produced them. Downstream consumers
			// (e.g. ADK's llmagent) iterate parts and filter on Thought, so
			// having reasoning first matches the natural transcript order.
			parts := make([]*genai.Part, 0, len(reasoningParts)+1)
			parts = append(parts, reasoningParts...)
			if delta.Content != "" {
				parts = append(parts, &genai.Part{Text: delta.Content})
			}

			llmResp := &model.LLMResponse{
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: parts,
				},
				Partial:      true,
				TurnComplete: false,
			}
			if !yield(llmResp, nil) {
				return
			}
		}

		if err := stream.Err(); err != nil {
			yield(nil, wrapOpenAIError(err))
			return
		}

		// 空流防御：网关返回 200 空 SSE 体时显式报错，避免静默持久化空 assistant 回合。
		if len(acc.Choices) == 0 && (reasoningAcc == nil || len(reasoningAcc.Parts()) == 0) {
			yield(nil, ErrNoChoicesInResponse)
			return
		}

		// Build and yield final aggregated response
		yield(m.buildStreamFinalResponse(&acc, reasoningAcc), nil)
	}
}

// buildStreamFinalResponse creates the final LLMResponse from accumulated
// stream data. Reasoning comes from the adapter's own accumulator, not from
// acc: the SDK aggregate keeps no raw JSON, so there is nothing to read
// there. The accumulator is nil when no dialect decodes reasoning.
func (m *Model) buildStreamFinalResponse(acc *openai.ChatCompletionAccumulator, reasoning ReasoningAccumulator) *model.LLMResponse {
	content := &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{},
	}

	// Reasoning Parts go before the final-answer Part to preserve the
	// temporal order in which the model produced the tokens.
	if reasoning != nil {
		content.Parts = append(content.Parts, reasoning.Parts()...)
	}

	if len(acc.Choices) > 0 {
		choice := acc.Choices[0]

		if choice.Message.Content != "" {
			content.Parts = append(content.Parts, &genai.Part{Text: choice.Message.Content})
		}

		for _, tc := range choice.Message.ToolCalls {
			content.Parts = append(content.Parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   tc.ID,
					Name: tc.Function.Name,
					Args: parseJSONArgs(tc.Function.Arguments),
				},
			})
		}
	}

	var finishReason genai.FinishReason
	if len(acc.Choices) > 0 {
		finishReason = convertFinishReason(string(acc.Choices[0].FinishReason))
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: m.decodeUsageMetadata(acc.Usage),
		FinishReason:  finishReason,
		ModelVersion:  acc.Model,
		Partial:       false,
		TurnComplete:  true,
	}
}

// buildChatCompletionParams converts an LLMRequest into OpenAI API
// parameters. stream reports whether this call will stream; the dialect's
// ParamsAdjuster sees it, because stream-only incompatibilities exist
// (stream_options on some gateways).
func (m *Model) buildChatCompletionParams(req *model.LLMRequest, stream bool) (openai.ChatCompletionNewParams, error) {
	var messages []openai.ChatCompletionMessageParamUnion

	// Add system instruction
	if req != nil && req.Config != nil && req.Config.SystemInstruction != nil {
		if text := extractText(req.Config.SystemInstruction); text != "" {
			messages = append(messages, openai.SystemMessage(text))
		}
	}

	// Convert conversation messages
	if req != nil {
		for _, content := range req.Contents {
			msgs, err := m.convertContentToMessages(content)
			if err != nil {
				return openai.ChatCompletionNewParams{}, err
			}
			messages = append(messages, msgs...)
		}
	}

	// 双向清理孤立 tool_call 与孤立 tool message（与 Anthropic / Responses 适配器行为对齐）。
	messages = repairChatMessages(messages)

	params := openai.ChatCompletionNewParams{
		Model:    openai.ChatModel(m.modelName),
		Messages: messages,
	}

	if m.promptCacheKey != "" {
		params.PromptCacheKey = openai.String(m.promptCacheKey)
	}

	// Apply optional configuration (含适配器默认 MaxOutputTokens，单次请求可覆盖)
	var cfg *genai.GenerateContentConfig
	if req != nil {
		cfg = req.Config
	}
	if err := m.applyGenerationConfig(&params, cfg); err != nil {
		return openai.ChatCompletionNewParams{}, err
	}

	// Streaming requests opt into the final usage chunk. Without
	// stream_options.include_usage the server never emits it, the
	// accumulator's Usage stays zero, and the terminal LLMResponse carries
	// empty UsageMetadata - leaving consumers no way to price a streamed
	// turn. Set before the dialect's last pass so a gateway that rejects
	// the field can still strip it.
	if stream {
		params.StreamOptions.IncludeUsage = param.NewOpt(true)
	}

	// Provider extensions go on next so they land at the root of the body.
	// The SDK has no typed field for them, so they travel through the same
	// extra-fields escape hatch the reasoning fields use.
	if len(m.extraBody) > 0 {
		params.SetExtraFields(m.extraBody)
	}

	// The dialect's ParamsAdjuster fires last: it sees the exact body the
	// wire will get, params and extra fields alike, and mutates it in place.
	if m.paramsAdjuster != nil {
		m.paramsAdjuster.AdjustParams(&params, req, stream)
	}

	return params, nil
}

// applyGenerationConfig applies optional generation settings to the request params.
func (m *Model) applyGenerationConfig(params *openai.ChatCompletionNewParams, cfg *genai.GenerateContentConfig) error {
	maxTokens := int64(m.maxOutputTokens)
	if cfg != nil && cfg.MaxOutputTokens > 0 {
		maxTokens = int64(cfg.MaxOutputTokens)
	}
	if maxTokens > 0 {
		if m.useMaxCompletionTokens {
			params.MaxCompletionTokens = openai.Int(maxTokens)
		} else {
			params.MaxTokens = openai.Int(maxTokens)
		}
	}
	if cfg == nil {
		return nil
	}

	if cfg.Temperature != nil {
		params.Temperature = openai.Float(float64(*cfg.Temperature))
	}
	if cfg.TopP != nil {
		params.TopP = openai.Float(float64(*cfg.TopP))
	}

	// Stop sequences
	if len(cfg.StopSequences) == 1 {
		params.Stop = openai.ChatCompletionNewParamsStopUnion{
			OfString: openai.String(cfg.StopSequences[0]),
		}
	} else if len(cfg.StopSequences) > 1 {
		params.Stop = openai.ChatCompletionNewParamsStopUnion{
			OfStringArray: cfg.StopSequences,
		}
	}

	// Reasoning effort: 支持 ThinkingBudget=0 显式关闭思考（无自定义 ThinkingMapper 时下发 none）。
	if cfg.ThinkingConfig != nil {
		if m.thinkingMapper != nil {
			m.thinkingMapper.ApplyThinkingLevel(params, cfg.ThinkingConfig.ThinkingLevel)
		} else if cfg.ThinkingConfig.ThinkingBudget != nil && *cfg.ThinkingConfig.ThinkingBudget == 0 {
			params.ReasoningEffort = shared.ReasoningEffortNone
		} else {
			params.ReasoningEffort = convertThinkingLevel(cfg.ThinkingConfig.ThinkingLevel)
		}
	}

	// JSON mode
	if cfg.ResponseMIMEType == "application/json" {
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONObject: &openai.ResponseFormatJSONObjectParam{},
		}
	}

	// 结构化输出：与 Responses API 适配器保持对称，对 object 根自动执行 strict 规范化
	// （含 nullable object ["object", "null"]、additionalProperties: false 与全量排序 required），
	// 非 object 根则降级为 strict=false 避免触发 OpenAI 400。
	if cfg.ResponseSchema != nil {
		schemaMap, err := convertSchema(cfg.ResponseSchema)
		if err != nil {
			return fmt.Errorf("failed to convert response schema: %w", err)
		}
		strict := strictschema.IsObjectSchema(schemaMap)
		if strict {
			strictschema.NormalizeStrictSchema(schemaMap)
		}
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &openai.ResponseFormatJSONSchemaParam{
				JSONSchema: openai.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:        "response",
					Description: openai.String(cfg.ResponseSchema.Description),
					Schema:      schemaMap,
					Strict:      openai.Bool(strict),
				},
			},
		}
	}

	// 原始 JSON Schema（ResponseJsonSchema）：复用与 Responses API 相同的 strict 判定与规范化流程
	// （ResponseSchema 与 ResponseJsonSchema 同时存在时仍由强类型 ResponseSchema 优先）。
	if cfg.ResponseSchema == nil && cfg.ResponseJsonSchema != nil {
		schemaMap, strict := strictschema.ConvertFunctionParams(cfg.ResponseJsonSchema)
		if schemaMap == nil {
			return fmt.Errorf("response json schema cannot be converted to a JSON schema object")
		}
		if !strictschema.IsObjectSchema(schemaMap) {
			strict = false
		}
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &openai.ResponseFormatJSONSchemaParam{
				JSONSchema: openai.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:   "response",
					Schema: schemaMap,
					Strict: openai.Bool(strict),
				},
			},
		}
	}

	// Tools
	if len(cfg.Tools) > 0 {
		tools, err := m.convertTools(cfg.Tools)
		if err != nil {
			return fmt.Errorf("failed to convert tools: %w", err)
		}
		params.Tools = tools
	}

	// ToolConfig -> tool_choice
	if cfg.ToolConfig != nil && cfg.ToolConfig.FunctionCallingConfig != nil {
		fcc := cfg.ToolConfig.FunctionCallingConfig
		switch fcc.Mode {
		case genai.FunctionCallingConfigModeAuto:
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{
				OfAuto: openai.String("auto"),
			}
		case genai.FunctionCallingConfigModeNone:
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{
				OfAuto: openai.String("none"),
			}
		case genai.FunctionCallingConfigModeAny:
			if len(fcc.AllowedFunctionNames) == 1 {
				params.ToolChoice = openai.ToolChoiceOptionFunctionToolChoice(
					openai.ChatCompletionNamedToolChoiceFunctionParam{
						Name: fcc.AllowedFunctionNames[0],
					},
				)
			} else {
				if len(fcc.AllowedFunctionNames) > 1 {
					slog.Warn("openai/completions: tool_choice does not support multiple allowed function names; falling back to required",
						"model", m.modelName,
						"allowed_count", len(fcc.AllowedFunctionNames),
					)
				}
				params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{
					OfAuto: openai.String("required"),
				}
			}
		}
	}
	return nil
}

// convertContentToMessages converts a genai.Content into OpenAI message format.
// Handles text, images, audio, files, function calls, and function responses.
// 含多模态内容时严格保留原始图文交错顺序（无媒体时仍走纯字符串路径兼容旧服务端，见 O5）。
func (m *Model) convertContentToMessages(content *genai.Content) ([]openai.ChatCompletionMessageParamUnion, error) {
	if content == nil {
		return nil, nil
	}
	var messages []openai.ChatCompletionMessageParamUnion
	var textParts []string
	var thoughts []*genai.Part
	var toolCalls []openai.ChatCompletionMessageToolCallUnionParam
	var orderedParts []openai.ChatCompletionContentPartUnionParam
	hasMedia := false

	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		switch {
		case part.Thought:
			thoughts = append(thoughts, part)

		case part.FunctionResponse != nil:
			if common.IsADKInternalCall(part.FunctionResponse.Name) {
				continue
			}
			responseJSON, err := common.MarshalToolPayload(part.FunctionResponse.Response)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal function response: %w", err)
			}
			normalizedID := m.normalizeToolCallID(part.FunctionResponse.ID)
			messages = append(messages, openai.ToolMessage(string(responseJSON), normalizedID))

		case part.FunctionCall != nil:
			if common.IsADKInternalCall(part.FunctionCall.Name) {
				continue
			}
			argsJSON, err := common.MarshalToolPayload(part.FunctionCall.Args)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal function args: %w", err)
			}
			normalizedID := m.normalizeToolCallID(part.FunctionCall.ID)
			toolCalls = append(toolCalls, openai.ChatCompletionMessageToolCallUnionParam{
				OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
					ID: normalizedID,
					Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
						Name:      part.FunctionCall.Name,
						Arguments: string(argsJSON),
					},
				},
			})

		case part.Text != "":
			textParts = append(textParts, part.Text)
			orderedParts = append(orderedParts, openai.ChatCompletionContentPartUnionParam{
				OfText: &openai.ChatCompletionContentPartTextParam{Text: part.Text},
			})

		case part.InlineData != nil:
			p, err := convertInlineDataToPart(part.InlineData)
			if err != nil {
				return nil, err
			}
			hasMedia = true
			orderedParts = append(orderedParts, *p)

		case part.FileData != nil:
			p, err := convertFileDataToPart(part.FileData)
			if err != nil {
				return nil, err
			}
			hasMedia = true
			orderedParts = append(orderedParts, *p)
		}
	}

	var reasoningExtra map[string]any
	if convertRole(content.Role) == "assistant" && len(thoughts) > 0 {
		switch m.reasoningEgress {
		case ReasoningEgressThinkTags:
			if text := thoughtTextFor(thoughts); text != "" {
				textParts = append([]string{"<think>\n" + text + "\n</think>"}, textParts...)
			}
		case ReasoningEgressOmit:
		default:
			if m.reasoningEncoder != nil {
				reasoningExtra = m.reasoningEncoder.EncodeReasoning(thoughts)
			} else if text := thoughtTextFor(thoughts); text != "" {
				textParts = append([]string{"<think>\n" + text + "\n</think>"}, textParts...)
			}
		}
	}

	if len(textParts) > 0 || hasMedia || len(toolCalls) > 0 {
		msg := m.buildRoleMessage(content.Role, textParts, orderedParts, hasMedia, toolCalls, reasoningExtra)
		if msg != nil {
			messages = append(messages, *msg)
		}
	}

	return messages, nil
}

// buildRoleMessage creates the appropriate message type based on role.
func (m *Model) buildRoleMessage(role string, texts []string, orderedParts []openai.ChatCompletionContentPartUnionParam, hasMedia bool, toolCalls []openai.ChatCompletionMessageToolCallUnionParam, reasoningExtra map[string]any) *openai.ChatCompletionMessageParamUnion {
	switch convertRole(role) {
	case "user":
		return buildUserMessage(texts, orderedParts, hasMedia)
	case "assistant":
		return buildAssistantMessage(texts, toolCalls, reasoningExtra)
	case "system":
		msg := openai.SystemMessage(joinTexts(texts))
		return &msg
	}
	return nil
}

// buildUserMessage creates a user message, with multi-part support preserving interleaved text/media order.
func buildUserMessage(texts []string, orderedParts []openai.ChatCompletionContentPartUnionParam, hasMedia bool) *openai.ChatCompletionMessageParamUnion {
	if !hasMedia {
		msg := openai.UserMessage(joinTexts(texts))
		return &msg
	}

	return &openai.ChatCompletionMessageParamUnion{
		OfUser: &openai.ChatCompletionUserMessageParam{
			Content: openai.ChatCompletionUserMessageParamContentUnion{
				OfArrayOfContentParts: orderedParts,
			},
		},
	}
}

// buildAssistantMessage creates an assistant message with optional tool calls
// and reasoning. No reasoning field is defined by the Chat Completions
// schema, so reasoning attaches through the SDK's extra-fields escape hatch
// instead of typed fields. The extra map comes from the dialect's encoder:
// OpenRouter writes the reasoning_details array, TextDialect the plain-text
// field, each exactly as the provider expects.
func buildAssistantMessage(texts []string, toolCalls []openai.ChatCompletionMessageToolCallUnionParam, reasoningExtra map[string]any) *openai.ChatCompletionMessageParamUnion {
	msg := openai.ChatCompletionAssistantMessageParam{}

	if len(texts) > 0 {
		msg.Content = openai.ChatCompletionAssistantMessageParamContentUnion{
			OfString: openai.String(joinTexts(texts)),
		}
	}
	if len(toolCalls) > 0 {
		msg.ToolCalls = toolCalls
	}
	if len(reasoningExtra) > 0 {
		msg.SetExtraFields(reasoningExtra)
	}

	return &openai.ChatCompletionMessageParamUnion{OfAssistant: &msg}
}

// convertResponse transforms an OpenAI response into an LLMResponse.
func (m *Model) convertResponse(resp *openai.ChatCompletion) (*model.LLMResponse, error) {
	if len(resp.Choices) == 0 {
		return nil, ErrNoChoicesInResponse
	}

	choice := resp.Choices[0]
	content := &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{},
	}

	// Reasoning lives in fields openai-go does not type, so the dialect
	// reads it from the raw JSON envelope. Without a reasoning decoder
	// nothing is read, which is what OpenAI's own reasoning models need:
	// they never expose the reasoning text on this API.
	if m.reasoningDecoder != nil {
		content.Parts = append(content.Parts, m.reasoningDecoder.DecodeMessage(choice.Message.RawJSON())...)
	}

	if choice.Message.Content != "" {
		content.Parts = append(content.Parts, &genai.Part{Text: choice.Message.Content})
	}

	for _, tc := range choice.Message.ToolCalls {
		content.Parts = append(content.Parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   tc.ID,
				Name: tc.Function.Name,
				Args: parseJSONArgs(tc.Function.Arguments),
			},
		})
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: m.decodeUsageMetadata(resp.Usage),
		FinishReason:  convertFinishReason(string(choice.FinishReason)),
		ModelVersion:  resp.Model,
		TurnComplete:  true,
	}, nil
}

// decodeUsageMetadata builds the standard usage mapping and lets the dialect
// fold in buckets the provider reports outside the standard object. The
// dialect sees the raw usage envelope; the SDK's raw JSON is empty only for
// hand-built structs, never for a live response.
func (m *Model) decodeUsageMetadata(usage openai.CompletionUsage) *genai.GenerateContentResponseUsageMetadata {
	metadata := convertUsageMetadata(usage)
	if metadata == nil || m.usageDecoder == nil {
		return metadata
	}
	m.usageDecoder.DecodeUsage(usage.RawJSON(), metadata)
	return metadata
}

// convertTools transforms genai tools into OpenAI function tool format.
func (m *Model) convertTools(genaiTools []*genai.Tool) ([]openai.ChatCompletionToolUnionParam, error) {
	var tools []openai.ChatCompletionToolUnionParam

	for _, genaiTool := range genaiTools {
		if genaiTool == nil {
			continue
		}

		for _, funcDecl := range genaiTool.FunctionDeclarations {
			params := funcDecl.ParametersJsonSchema
			if params == nil {
				params = funcDecl.Parameters
			}

			tools = append(tools, openai.ChatCompletionFunctionTool(shared.FunctionDefinitionParam{
				Name:        funcDecl.Name,
				Description: openai.String(funcDecl.Description),
				Parameters:  convertToFunctionParams(params),
			}))
		}
	}

	return tools, nil
}

// convertToFunctionParams converts various parameter types to OpenAI format.
// 一律经 common.DeepCopySchema 深拷贝，避免并发请求就地修改调用方的共享 map（D2）。
func convertToFunctionParams(params any) shared.FunctionParameters {
	if params == nil {
		return nil
	}

	m := common.DeepCopySchema(params)
	if m == nil {
		return nil
	}

	lowercaseTypes(m)
	ensureObjectProperties(m)

	return shared.FunctionParameters(m)
}

// ensureObjectProperties 递归确保所有 object 类型节点（含 ["object", "null"] 与 []string{"object", "null"}）
// 均携带 properties 字段；仅在真正存放子 schema 的结构位置递归，避免污染 enum / const / default 字面量。
func ensureObjectProperties(schema map[string]any) {
	if schema == nil {
		return
	}

	if common.IsObjectType(schema["type"]) {
		if _, hasProps := schema["properties"]; !hasProps {
			schema["properties"] = map[string]any{}
		}
	}

	for _, k := range []string{"properties", "$defs", "definitions"} {
		if named, ok := schema[k].(map[string]any); ok {
			for _, sub := range named {
				if subMap, ok := sub.(map[string]any); ok {
					ensureObjectProperties(subMap)
				}
			}
		}
	}

	for _, k := range []string{"items", "additionalProperties", "anyOf", "oneOf", "allOf"} {
		switch v := schema[k].(type) {
		case map[string]any:
			ensureObjectProperties(v)
		case []any:
			for _, elem := range v {
				if elemMap, ok := elem.(map[string]any); ok {
					ensureObjectProperties(elemMap)
				}
			}
		}
	}
}

func lowercaseTypes(m map[string]any) {
	common.LowercaseSchemaTypes(m)
}

// convertSchema recursively converts a genai.Schema to OpenAI JSON schema format.
func convertSchema(schema *genai.Schema) (map[string]any, error) {
	return common.ConvertGenAISchema(schema)
}

// normalizeToolCallID produces the wire shape the provider accepts for tool
// call IDs. A dialect's ToolIDNormalizer owns it entirely when present; the
// adapter keeps the wire-to-original mapping either way so ADK keeps seeing
// its own IDs. Without a dialect the OpenAI rule applies: IDs over 40
// characters are hashed shorter, the rest pass through.
func (m *Model) normalizeToolCallID(id string) string {
	if m.toolIDNormalizer != nil {
		normalized := m.toolIDNormalizer.NormalizeToolID(id)
		if normalized != id {
			m.recordToolCallID(normalized, id)
		}
		return normalized
	}

	if len(id) <= maxToolCallIDLength {
		return id
	}

	hash := sha256.Sum256([]byte(id))
	shortID := "tc_" + hex.EncodeToString(hash[:])[:maxToolCallIDLength-3]
	m.recordToolCallID(shortID, id)
	return shortID
}

// recordToolCallID 写入 wireID -> originalID 映射，超过上限时重置避免长驻服务无限涨内存。
func (m *Model) recordToolCallID(wireID, originalID string) {
	m.toolCallIDMapMu.Lock()
	if len(m.toolCallIDMap) >= maxToolCallIDEntries {
		clear(m.toolCallIDMap)
	}
	m.toolCallIDMap[wireID] = originalID
	m.toolCallIDMapMu.Unlock()
}

// denormalizeToolCallID restores the original ID from a wire one.
func (m *Model) denormalizeToolCallID(shortID string) string {
	m.toolCallIDMapMu.RLock()
	defer m.toolCallIDMapMu.RUnlock()

	if original, exists := m.toolCallIDMap[shortID]; exists {
		return original
	}
	return shortID
}

// --- Helper functions ---

// convertInlineDataToPart converts inline data to the appropriate OpenAI content part.
// Supports images (as data URI), audio (wav, mp3), and generic files (PDF, etc.).
// Returns an error for unsupported MIME types, matching Gemini's behavior of letting
// the request fail rather than silently dropping content.
func convertInlineDataToPart(data *genai.Blob) (*openai.ChatCompletionContentPartUnionParam, error) {
	if data == nil {
		return nil, fmt.Errorf("inline data is nil")
	}

	mediaType := normalizeMIMEType(data.MIMEType)
	base64Data := base64.StdEncoding.EncodeToString(data.Data)

	switch {
	case mediaType == "image/jpeg" || mediaType == "image/jpg" || mediaType == "image/png" ||
		mediaType == "image/gif" || mediaType == "image/webp":
		return &openai.ChatCompletionContentPartUnionParam{
			OfImageURL: &openai.ChatCompletionContentPartImageParam{
				ImageURL: openai.ChatCompletionContentPartImageImageURLParam{
					URL:    fmt.Sprintf("data:%s;base64,%s", mediaType, base64Data),
					Detail: "auto",
				},
			},
		}, nil

	case mediaType == "audio/wav" || mediaType == "audio/mp3" ||
		mediaType == "audio/mpeg" || mediaType == "audio/webm":
		format := "wav"
		if mediaType == "audio/mp3" || mediaType == "audio/mpeg" {
			format = "mp3"
		}
		return &openai.ChatCompletionContentPartUnionParam{
			OfInputAudio: &openai.ChatCompletionContentPartInputAudioParam{
				InputAudio: openai.ChatCompletionContentPartInputAudioInputAudioParam{
					Data:   base64Data,
					Format: format,
				},
			},
		}, nil

	case mediaType == "application/pdf" || strings.HasPrefix(mediaType, "text/"):
		return &openai.ChatCompletionContentPartUnionParam{
			OfFile: &openai.ChatCompletionContentPartFileParam{
				File: openai.ChatCompletionContentPartFileFileParam{
					FileData: openai.String(fmt.Sprintf("data:%s;base64,%s", mediaType, base64Data)),
				},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported inline data MIME type for OpenAI: %s", mediaType)
	}
}

// convertFileDataToPart maps a FileData part to an image_url content part;
// the URI goes through verbatim, nothing is downloaded. Images only: audio
// and files need uploaded bytes (InlineData). Plain http is allowed for
// OpenAI-compatible gateways (Ollama, vLLM, ...). Other schemes error
// instead of being silently dropped; gs://, the scheme genai.FileData
// documents, gets its own message pointing at InlineData. DisplayName is
// dropped: image_url has no field for it.
func convertFileDataToPart(data *genai.FileData) (*openai.ChatCompletionContentPartUnionParam, error) {
	if data == nil {
		return nil, fmt.Errorf("file data is nil")
	}
	if strings.HasPrefix(data.FileURI, "gs://") {
		return nil, fmt.Errorf("file data URI %q is a Google Cloud Storage URI, which OpenAI cannot fetch: download the bytes and use InlineData instead", data.FileURI)
	}
	if !strings.HasPrefix(data.FileURI, "https://") && !strings.HasPrefix(data.FileURI, "http://") {
		return nil, fmt.Errorf("file data URI must be an http(s) URL for OpenAI, got %q", data.FileURI)
	}

	mediaType := normalizeMIMEType(data.MIMEType)
	switch mediaType {
	case "image/jpeg", "image/jpg", "image/png", "image/gif", "image/webp":
		return &openai.ChatCompletionContentPartUnionParam{
			OfImageURL: &openai.ChatCompletionContentPartImageParam{
				ImageURL: openai.ChatCompletionContentPartImageImageURLParam{
					URL:    data.FileURI,
					Detail: "auto",
				},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported file data MIME type for OpenAI: %s", mediaType)
	}
}

func normalizeMIMEType(mimeType string) string {
	return common.NormalizeMIMEType(mimeType)
}

// repairChatMessages 双向清理未配对的 tool_call 与孤立 tool 消息：
// assistant 的 tool_call 必须有后续对应 tool 消息，反之亦然，避免中断/压缩历史触发 400。
func repairChatMessages(messages []openai.ChatCompletionMessageParamUnion) []openai.ChatCompletionMessageParamUnion {
	if len(messages) == 0 {
		return messages
	}
	calls := make(map[string]bool)
	results := make(map[string]bool)
	for _, msg := range messages {
		if msg.OfAssistant != nil {
			for _, tc := range msg.OfAssistant.ToolCalls {
				if tc.OfFunction != nil && tc.OfFunction.ID != "" {
					calls[tc.OfFunction.ID] = true
				}
			}
		}
		if msg.OfTool != nil && msg.OfTool.ToolCallID != "" {
			results[msg.OfTool.ToolCallID] = true
		}
	}

	out := make([]openai.ChatCompletionMessageParamUnion, 0, len(messages))
	for _, msg := range messages {
		if msg.OfTool != nil {
			if msg.OfTool.ToolCallID != "" && !calls[msg.OfTool.ToolCallID] {
				continue
			}
			out = append(out, msg)
			continue
		}
		if msg.OfAssistant != nil && len(msg.OfAssistant.ToolCalls) > 0 {
			kept := make([]openai.ChatCompletionMessageToolCallUnionParam, 0, len(msg.OfAssistant.ToolCalls))
			for _, tc := range msg.OfAssistant.ToolCalls {
				if tc.OfFunction != nil && tc.OfFunction.ID != "" && !results[tc.OfFunction.ID] {
					continue
				}
				kept = append(kept, tc)
			}
			if len(kept) != len(msg.OfAssistant.ToolCalls) {
				cloned := *msg.OfAssistant
				cloned.ToolCalls = kept
				hasText := cloned.Content.OfString.Valid() && cloned.Content.OfString.Value != ""
				if !hasText && len(cloned.ToolCalls) == 0 {
					continue
				}
				out = append(out, openai.ChatCompletionMessageParamUnion{OfAssistant: &cloned})
				continue
			}
		}
		out = append(out, msg)
	}
	return out
}

// wrapOpenAIError 为 openai-go *openai.Error 附加原始响应体（RawJSON），
// 保留 errors.As[*openai.Error] 错误链，让日志与调用方直接看到上游审核/参数错误原文。
func wrapOpenAIError(err error) error {
	if err == nil {
		return nil
	}
	if apiErr, ok := errors.AsType[*openai.Error](err); ok {
		if raw := apiErr.RawJSON(); raw != "" && !strings.Contains(err.Error(), raw) {
			return fmt.Errorf("%w %s", err, raw)
		}
	}
	return err
}

// convertUsageMetadata converts OpenAI usage stats to genai format.
//
// ReasoningTokens (billed as output tokens by o-series, gpt-5.x and
// reasoning-exposing compatible providers) maps to ThoughtsTokenCount;
// CachedTokens (the cache-hit subset of PromptTokens, billed at a distinct
// input rate) maps to CachedContentTokenCount. Both are documented Chat
// Completions fields, so they are always mapped. A provider that omits a
// detail leaves it at zero, and genai's omitempty drops it on the wire.
//
// genai 口径下 CandidatesTokenCount 不含推理 token(ADK 遥测与下游计费按它与 ThoughtsTokenCount
// 相加得到输出总数),而 completion_tokens 已经包含推理,这里减掉推理部分。
func convertUsageMetadata(usage openai.CompletionUsage) *genai.GenerateContentResponseUsageMetadata {
	if usage.TotalTokens == 0 {
		return nil
	}
	reasoning := usage.CompletionTokensDetails.ReasoningTokens
	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        int32(usage.PromptTokens),
		CandidatesTokenCount:    int32(max(usage.CompletionTokens-reasoning, 0)),
		TotalTokenCount:         int32(usage.TotalTokens),
		ThoughtsTokenCount:      int32(reasoning),
		CachedContentTokenCount: int32(usage.PromptTokensDetails.CachedTokens),
	}
}

// convertRole maps genai roles to OpenAI roles.
func convertRole(role string) string {
	if role == "model" {
		return "assistant"
	}
	return role // "user" and "system" are the same
}

// convertFinishReason maps OpenAI finish reasons to genai format.
func convertFinishReason(reason string) genai.FinishReason {
	switch reason {
	case "stop", "tool_calls", "function_call":
		return genai.FinishReasonStop
	case "length":
		return genai.FinishReasonMaxTokens
	case "content_filter":
		return genai.FinishReasonSafety
	default:
		return genai.FinishReasonUnspecified
	}
}

// convertThinkingLevel maps genai thinking levels to OpenAI reasoning effort.
func convertThinkingLevel(level genai.ThinkingLevel) shared.ReasoningEffort {
	switch level {
	case genai.ThinkingLevelMinimal:
		return shared.ReasoningEffortMinimal
	case genai.ThinkingLevelLow:
		return shared.ReasoningEffortLow
	case genai.ThinkingLevelHigh:
		return shared.ReasoningEffortHigh
	default:
		return shared.ReasoningEffortMedium
	}
}

func schemaTypeToString(t genai.Type) string {
	return common.SchemaTypeToString(t)
}

func extractText(content *genai.Content) string {
	return common.ExtractText(content)
}

func joinTexts(texts []string) string {
	return common.JoinTexts(texts)
}

// parseJSONArgs parses a JSON string into a non-nil map. Empty string, literal "null", or invalid JSON become empty map.
func parseJSONArgs(argsJSON string) map[string]any {
	return common.ParseToolArgsLenient(argsJSON)
}
