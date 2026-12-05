// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// captureBody 启动本地假 Anthropic 端点，发起一次非流式请求并返回 SDK 实际发出的原始 JSON 请求体，
// 用于端到端断言线格式（thinking / output_config / tool_choice / schema / cache_control 等）。
func captureBody(t *testing.T, cfg Config) map[string]any {
	t.Helper()
	return captureRequestBody(t, cfg, &model.LLMRequest{
		Config:   &genai.GenerateContentConfig{},
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
	})
}

// captureRequestRawBody 同 captureBody,返回底层 HTTP 请求发出的原始字节。
func captureRequestRawBody(t *testing.T, cfg Config, req *model.LLMRequest) []byte {
	t.Helper()

	var captured []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		// Minimal valid Messages response so convertResponse succeeds.
		io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	}))
	defer srv.Close()

	cfg.BaseURL = srv.URL
	cfg.APIKey = "test-key"
	if cfg.ModelName == "" {
		cfg.ModelName = "claude-test"
	}
	m := New(cfg)

	for _, err := range m.GenerateContent(context.Background(), req, false) {
		if err != nil {
			t.Fatalf("GenerateContent: %v", err)
		}
	}

	if len(captured) == 0 {
		t.Fatalf("server captured no request body")
	}
	return captured
}

// captureRequestBody 同 captureBody,发送调用方给的请求并解析为 JSON map。
func captureRequestBody(t *testing.T, cfg Config, req *model.LLMRequest) map[string]any {
	t.Helper()

	captured := captureRequestRawBody(t, cfg, req)
	var body map[string]any
	if err := json.Unmarshal(captured, &body); err != nil {
		t.Fatalf("unmarshal captured body: %v", err)
	}
	return body
}

// The adaptive path is the one that fixed the Opus 4.5+ 400. The wire body
// must carry thinking.type=adaptive AND output_config.effort=<level>.
func TestWireBody_Adaptive(t *testing.T) {
	body := captureBody(t, Config{ThinkingEffort: "high"})

	thinking, ok := body["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("expected a thinking object, got %v", body["thinking"])
	}
	if thinking["type"] != "adaptive" {
		t.Errorf("thinking.type = %v, want \"adaptive\"", thinking["type"])
	}
	oc, ok := body["output_config"].(map[string]any)
	if !ok {
		t.Fatalf("expected an output_config object, got %v", body["output_config"])
	}
	if oc["effort"] != "high" {
		t.Errorf("output_config.effort = %v, want \"high\"", oc["effort"])
	}
}

// The classic path must send thinking.type=enabled with the budget, and must
// NOT carry output_config.effort.
func TestWireBody_Enabled(t *testing.T) {
	body := captureBody(t, Config{ThinkingBudgetTokens: 4096, MaxOutputTokens: 8192})

	thinking, ok := body["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("expected a thinking object, got %v", body["thinking"])
	}
	if thinking["type"] != "enabled" {
		t.Errorf("thinking.type = %v, want \"enabled\"", thinking["type"])
	}
	if got, want := thinking["budget_tokens"], float64(4096); got != want {
		t.Errorf("thinking.budget_tokens = %v, want %v", got, want)
	}
	if _, present := body["output_config"]; present {
		t.Errorf("classic mode must not send output_config, got %v", body["output_config"])
	}
}

// TestWireBody_Disabled 验证显式 disabled 模式发送 thinking={"type":"disabled"} 且不携带 output_config。
func TestWireBody_Disabled(t *testing.T) {
	body := captureBody(t, Config{ThinkingMode: ThinkingModeDisabled})

	thinking, ok := body["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("expected a thinking object, got %v", body["thinking"])
	}
	if thinking["type"] != "disabled" {
		t.Errorf("thinking.type = %v, want \"disabled\"", thinking["type"])
	}
	if _, present := body["output_config"]; present {
		t.Errorf("disabled mode must not send output_config, got %v", body["output_config"])
	}
}

// TestWireBody_EnabledWithEffort 验证无预算的 enabled + effort 形态（适配 DeepSeek 原生 Messages 协议）：
// 仅发送 thinking={"type":"enabled"}（不含 budget_tokens）+ output_config={"effort":"high"}。
func TestWireBody_EnabledWithEffort(t *testing.T) {
	body := captureBody(t, Config{
		ThinkingMode:   ThinkingModeEnabled,
		ThinkingEffort: "high",
	})

	thinking, ok := body["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("expected a thinking object, got %v", body["thinking"])
	}
	if thinking["type"] != "enabled" {
		t.Errorf("thinking.type = %v, want \"enabled\"", thinking["type"])
	}
	if _, hasBudget := thinking["budget_tokens"]; hasBudget {
		t.Errorf("enabled+effort mode must not send budget_tokens, got %v", thinking["budget_tokens"])
	}
	oc, ok := body["output_config"].(map[string]any)
	if !ok {
		t.Fatalf("expected an output_config object, got %v", body["output_config"])
	}
	if oc["effort"] != "high" {
		t.Errorf("output_config.effort = %v, want \"high\"", oc["effort"])
	}
}

// TestWireBody_AdaptiveWithDisplay 验证 adaptive 模式透传 ThinkingDisplay。
func TestWireBody_AdaptiveWithDisplay(t *testing.T) {
	body := captureBody(t, Config{
		ThinkingMode:    ThinkingModeAdaptive,
		ThinkingEffort:  "medium",
		ThinkingDisplay: "summarized",
	})

	thinking, ok := body["thinking"].(map[string]any)
	if !ok {
		t.Fatalf("expected a thinking object, got %v", body["thinking"])
	}
	if thinking["type"] != "adaptive" {
		t.Errorf("thinking.type = %v, want \"adaptive\"", thinking["type"])
	}
	if thinking["display"] != "summarized" {
		t.Errorf("thinking.display = %v, want \"summarized\"", thinking["display"])
	}
	oc, ok := body["output_config"].(map[string]any)
	if !ok || oc["effort"] != "medium" {
		t.Errorf("output_config = %v, want effort=medium", body["output_config"])
	}
}

// TestWireBody_EnabledBudgetClamp 验证请求级 MaxOutputTokens 收窄时自动夹紧或跳过 classic budget，避免 400。
func TestWireBody_EnabledBudgetClamp(t *testing.T) {
	t.Run("summary cap 6000 clamps 8192 to 3000", func(t *testing.T) {
		body := captureRequestBody(t,
			Config{ThinkingMode: ThinkingModeEnabled, ThinkingBudgetTokens: 8192, MaxOutputTokens: 16384},
			&model.LLMRequest{
				Config:   &genai.GenerateContentConfig{MaxOutputTokens: 6000},
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "summarize"}}}},
			},
		)
		if body["max_tokens"] != float64(6000) {
			t.Errorf("max_tokens = %v, want 6000", body["max_tokens"])
		}
		thinking, ok := body["thinking"].(map[string]any)
		if !ok {
			t.Fatalf("expected a thinking object, got %v", body["thinking"])
		}
		if thinking["budget_tokens"] != float64(3000) {
			t.Errorf("thinking.budget_tokens = %v, want 3000", thinking["budget_tokens"])
		}
	})

	t.Run("tiny cap 512 omits classic thinking", func(t *testing.T) {
		body := captureRequestBody(t,
			Config{ThinkingMode: ThinkingModeEnabled, ThinkingBudgetTokens: 8192, MaxOutputTokens: 16384},
			&model.LLMRequest{
				Config:   &genai.GenerateContentConfig{MaxOutputTokens: 512},
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "short"}}}},
			},
		)
		if _, present := body["thinking"]; present {
			t.Errorf("expected thinking to be omitted when max_tokens<=1024, got %v", body["thinking"])
		}
	})
}

// TestWireBody_RequestThinkingConfigOverride 验证请求级 ThinkingConfig 覆盖 effort 与显式关闭思考。
func TestWireBody_RequestThinkingConfigOverride(t *testing.T) {
	t.Run("request ThinkingLevel overrides effort", func(t *testing.T) {
		body := captureRequestBody(t,
			Config{ThinkingMode: ThinkingModeAdaptive, ThinkingEffort: "medium"},
			&model.LLMRequest{
				Config: &genai.GenerateContentConfig{
					ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
				},
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			},
		)
		oc, ok := body["output_config"].(map[string]any)
		if !ok || oc["effort"] != "low" {
			t.Errorf("output_config = %v, want effort=low", body["output_config"])
		}
	})

	t.Run("request ThinkingBudget=0 sends disabled", func(t *testing.T) {
		zero := int32(0)
		body := captureRequestBody(t,
			Config{ThinkingMode: ThinkingModeAdaptive, ThinkingEffort: "high"},
			&model.LLMRequest{
				Config: &genai.GenerateContentConfig{
					ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: &zero},
				},
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			},
		)
		thinking, ok := body["thinking"].(map[string]any)
		if !ok || thinking["type"] != "disabled" {
			t.Errorf("thinking = %v, want type=disabled", body["thinking"])
		}
		if _, present := body["output_config"]; present {
			t.Errorf("disabled override must not send output_config, got %v", body["output_config"])
		}
	})
}

// 工具 schema 的根级关键字要原样上线:properties 里的 $ref 指向根级 $defs,
// $defs 必须随 input_schema 一起发出,引用才不悬空。
func TestWireBody_ToolSchemaKeepsRootKeywords(t *testing.T) {
	req := &model.LLMRequest{
		Config: &genai.GenerateContentConfig{Tools: []*genai.Tool{{
			FunctionDeclarations: []*genai.FunctionDeclaration{{
				Name: "compose",
				ParametersJsonSchema: map[string]any{
					"type":                 "object",
					"description":          "Compose sections.",
					"additionalProperties": false,
					"required":             []any{"sections"},
					"properties": map[string]any{
						"sections": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/section"}},
					},
					"$defs": map[string]any{
						"section": map[string]any{"type": "object", "properties": map[string]any{"title": map[string]any{"type": "string"}}},
					},
				},
			}},
		}}},
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
	}
	body := captureRequestBody(t, Config{}, req)

	tools, ok := body["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("tools = %v, want one tool", body["tools"])
	}
	schema := tools[0].(map[string]any)["input_schema"].(map[string]any)
	if schema["type"] != "object" {
		t.Errorf("input_schema.type = %v, want \"object\"", schema["type"])
	}
	defs, ok := schema["$defs"].(map[string]any)
	if !ok || defs["section"] == nil {
		t.Fatalf("input_schema.$defs = %v, want the section definition", schema["$defs"])
	}
	if schema["additionalProperties"] != false {
		t.Errorf("input_schema.additionalProperties = %v, want false", schema["additionalProperties"])
	}
	if schema["description"] != "Compose sections." {
		t.Errorf("input_schema.description = %v, want the root description", schema["description"])
	}
	items := schema["properties"].(map[string]any)["sections"].(map[string]any)["items"].(map[string]any)
	if items["$ref"] != "#/$defs/section" {
		t.Errorf("sections.items.$ref = %v, want \"#/$defs/section\"", items["$ref"])
	}
}

// 工具 schema 含多个根级扩展关键字($defs、additionalProperties、description 等)时,
// 连续发送同一请求在网络层发出的原始 JSON 字节必须完全一致,否则每次抖动都会击穿 prompt cache。
func TestWireBody_ToolSchemaDeterministicBytes(t *testing.T) {
	req := &model.LLMRequest{
		Config: &genai.GenerateContentConfig{Tools: []*genai.Tool{{
			FunctionDeclarations: []*genai.FunctionDeclaration{
				{
					Name: "compose",
					ParametersJsonSchema: map[string]any{
						"type":                 "object",
						"description":          "Compose sections.",
						"additionalProperties": false,
						"required":             []any{"sections"},
						"properties": map[string]any{
							"sections": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/section"}},
						},
						"$defs": map[string]any{
							"section": map[string]any{"type": "object", "properties": map[string]any{"title": map[string]any{"type": "string"}}},
						},
					},
				},
				{
					Name: "edit",
					ParametersJsonSchema: map[string]any{
						"type":                 "object",
						"description":          "Edit canvas.",
						"additionalProperties": false,
						"properties": map[string]any{
							"id": map[string]any{"type": "string"},
						},
					},
				},
			},
		}}},
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
	}

	for _, tc := range []struct {
		name                 string
		disablePromptCaching bool
	}{
		{name: "caching_enabled", disablePromptCaching: false},
		{name: "caching_disabled", disablePromptCaching: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{DisablePromptCaching: tc.disablePromptCaching}
			first := captureRequestRawBody(t, cfg, req)

			var parsed map[string]any
			if err := json.Unmarshal(first, &parsed); err != nil {
				t.Fatalf("unmarshal first body: %v", err)
			}
			tools := parsed["tools"].([]any)
			lastTool := tools[len(tools)-1].(map[string]any)
			if _, hasCache := lastTool["cache_control"]; hasCache == tc.disablePromptCaching {
				t.Errorf("last tool cache_control presence = %v, want %v", hasCache, !tc.disablePromptCaching)
			}

			for i := 1; i < 30; i++ {
				got := captureRequestRawBody(t, cfg, req)
				if !bytes.Equal(got, first) {
					t.Fatalf("wire body #%d drifted from first:\nfirst = %s\n  got = %s", i, first, got)
				}
			}
		})
	}
}

// With no reasoning configured the body must carry no thinking and no
// output_config at all.
func TestWireBody_NoReasoning(t *testing.T) {
	body := captureBody(t, Config{})

	if v, present := body["thinking"]; present {
		t.Errorf("no reasoning must not send thinking, got %v", v)
	}
	if v, present := body["output_config"]; present {
		t.Errorf("no reasoning must not send output_config, got %v", v)
	}
}

// TestWireBody_StructuredOutputWithEffort 验证 SDK v2 原生 OutputConfig.Format 结构化输出与 Effort 共存。
func TestWireBody_StructuredOutputWithEffort(t *testing.T) {
	body := captureRequestBody(t,
		Config{ThinkingMode: ThinkingModeAdaptive, ThinkingEffort: "medium"},
		&model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Type: genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"answer": {Type: genai.TypeString},
					},
					Required: []string{"answer"},
				},
			},
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		},
	)
	oc, ok := body["output_config"].(map[string]any)
	if !ok {
		t.Fatalf("expected output_config, got %v", body["output_config"])
	}
	if oc["effort"] != "medium" {
		t.Errorf("output_config.effort = %v, want medium", oc["effort"])
	}
	format, ok := oc["format"].(map[string]any)
	if !ok {
		t.Fatalf("expected output_config.format, got %v", oc["format"])
	}
	if format["type"] != "json_schema" {
		t.Errorf("format.type = %v, want json_schema", format["type"])
	}
	schema, ok := format["schema"].(map[string]any)
	if !ok || schema["type"] != "object" {
		t.Errorf("format.schema = %v, want object schema", format["schema"])
	}
}

// TestWireBody_BetweenToolsThinking 验证 SDK v2 新增的 between_tools 思考模式。
func TestWireBody_BetweenToolsThinking(t *testing.T) {
	body := captureBody(t, Config{
		ThinkingMode:   ThinkingModeBetweenTools,
		ThinkingEffort: "low",
	})
	thinking, ok := body["thinking"].(map[string]any)
	if !ok || thinking["type"] != "between_tools" {
		t.Fatalf("thinking = %v, want type=between_tools", body["thinking"])
	}
	oc, ok := body["output_config"].(map[string]any)
	if !ok || oc["effort"] != "low" {
		t.Fatalf("output_config = %v, want effort=low", body["output_config"])
	}
}

type trackingReadCloser struct {
	io.Reader
	closed *atomic.Bool
}

func (r *trackingReadCloser) Close() error {
	r.closed.Store(true)
	return nil
}

type sseMockTransport struct {
	payload string
	closed  *atomic.Bool
}

func (tr *sseMockTransport) RoundTrip(_ *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       &trackingReadCloser{Reader: strings.NewReader(tr.payload), closed: tr.closed},
	}, nil
}

// TestStream_ClosesBodyOnEarlyBreak 验证调用方提前退出流式迭代时响应体会被可靠关闭。
func TestStream_ClosesBodyOnEarlyBreak(t *testing.T) {
	var closed atomic.Bool
	payload := strings.Join([]string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}",
	}, "\n\n") + "\n\n"

	m := New(Config{
		BaseURL:     "https://mock.invalid",
		APIKey:      "test-key",
		ModelName:   "claude-test",
		HTTPOptions: HTTPOptions{Client: &http.Client{Transport: &sseMockTransport{payload: payload, closed: &closed}}},
	})
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}}}

	for resp, err := range m.GenerateContent(context.Background(), req, true) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if resp.Partial {
			break
		}
	}
	if !closed.Load() {
		t.Fatal("stream response body was not closed after early break")
	}
}

// TestStream_EmptySSEYieldsErrNoContent 验证网关返回 200 空 SSE 流时显式报错，不静默产出空终态响应。
func TestStream_EmptySSEYieldsErrNoContent(t *testing.T) {
	var closed atomic.Bool
	m := New(Config{
		BaseURL:     "https://mock.invalid",
		APIKey:      "test-key",
		ModelName:   "claude-test",
		HTTPOptions: HTTPOptions{Client: &http.Client{Transport: &sseMockTransport{payload: "", closed: &closed}}},
	})
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}}}

	var gotErr error
	for _, err := range m.GenerateContent(context.Background(), req, true) {
		gotErr = err
	}
	if !errors.Is(gotErr, ErrNoContentInResponse) {
		t.Fatalf("err = %v, want ErrNoContentInResponse", gotErr)
	}
	if !closed.Load() {
		t.Fatal("empty SSE response body was not closed")
	}
}

// TestMaxRetriesZeroDisablesRetries 验证 MaxRetries=0 会禁用 SDK 自动重试。
func TestMaxRetriesZeroDisablesRetries(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		io.WriteString(w, `{"type":"error","error":{"type":"api_error","message":"boom"}}`)
	}))
	defer srv.Close()

	zero := 0
	m := New(Config{
		BaseURL:    srv.URL,
		APIKey:     "test-key",
		ModelName:  "claude-test",
		MaxRetries: &zero,
	})
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}}}
	for _, err := range m.GenerateContent(context.Background(), req, false) {
		if err == nil {
			t.Fatal("expected 500 error")
		}
	}
	if got := hits.Load(); got != 1 {
		t.Fatalf("hits = %d, want 1 (no retries)", got)
	}
}
