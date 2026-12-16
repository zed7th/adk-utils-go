// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"encoding/json"
	"testing"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// resolveThinkingMode 按静态配置推导默认思考模式，显式指定的合法模式必须优先。
func TestResolveThinkingMode(t *testing.T) {
	cases := []struct {
		name  string
		model *Model
		want  string
	}{
		{"no reasoning", &Model{}, ""},
		{"budget only deduces enabled", &Model{thinkingBudgetTokens: 2048}, ThinkingModeEnabled},
		{"effort only deduces adaptive", &Model{thinkingEffort: "high"}, ThinkingModeAdaptive},
		{"explicit enabled wins over effort", &Model{thinkingMode: ThinkingModeEnabled, thinkingEffort: "high", thinkingBudgetTokens: 2048}, ThinkingModeEnabled},
		{"explicit enabled with effort only", &Model{thinkingMode: ThinkingModeEnabled, thinkingEffort: "high"}, ThinkingModeEnabled},
		{"explicit adaptive wins over budget", &Model{thinkingMode: ThinkingModeAdaptive, thinkingBudgetTokens: 2048, thinkingEffort: "low"}, ThinkingModeAdaptive},
		{"explicit disabled wins over budget and effort", &Model{thinkingMode: ThinkingModeDisabled, thinkingBudgetTokens: 2048, thinkingEffort: "high"}, ThinkingModeDisabled},
		{"unknown mode falls back to deduction", &Model{thinkingMode: "garbage", thinkingEffort: "high"}, ThinkingModeAdaptive},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.model.resolveThinkingMode(); got != tc.want {
				t.Errorf("resolveThinkingMode() = %q, want %q", got, tc.want)
			}
		})
	}
}

// buildMessageParams 应直接使用 SDK 原生强类型填充 Thinking 与 OutputConfig。
func TestBuildMessageParams_ThinkingBlock(t *testing.T) {
	t.Run("enabled sets budget thinking block", func(t *testing.T) {
		m := &Model{modelName: "claude-sonnet-4-5", thinkingBudgetTokens: 4096, maxOutputTokens: 8192}
		params, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}})
		if err != nil {
			t.Fatalf("buildMessageParams: %v", err)
		}
		if params.Thinking.OfEnabled == nil {
			t.Fatalf("expected OfEnabled to be set for enabled mode")
		}
		if params.Thinking.OfEnabled.BudgetTokens != 4096 {
			t.Errorf("BudgetTokens = %d, want 4096", params.Thinking.OfEnabled.BudgetTokens)
		}
		if params.OutputConfig.Effort != "" {
			t.Errorf("classic enabled mode must not set OutputConfig.Effort, got %q", params.OutputConfig.Effort)
		}
	})

	t.Run("adaptive sets typed OfAdaptive and OutputConfig.Effort", func(t *testing.T) {
		m := &Model{modelName: "claude-opus-4-8", thinkingEffort: "high", thinkingDisplay: "summarized", maxOutputTokens: 8192}
		params, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}})
		if err != nil {
			t.Fatalf("buildMessageParams: %v", err)
		}
		if params.Thinking.OfAdaptive == nil {
			t.Fatalf("expected OfAdaptive to be set for adaptive mode")
		}
		if params.Thinking.OfAdaptive.Display != anthropic.ThinkingConfigAdaptiveDisplaySummarized {
			t.Errorf("Display = %q, want summarized", params.Thinking.OfAdaptive.Display)
		}
		if params.OutputConfig.Effort != anthropic.OutputConfigEffortHigh {
			t.Errorf("OutputConfig.Effort = %q, want high", params.OutputConfig.Effort)
		}
		if params.Thinking.OfEnabled != nil {
			t.Errorf("adaptive mode must not set OfEnabled")
		}
	})

	t.Run("disabled sets typed OfDisabled", func(t *testing.T) {
		m := &Model{modelName: "claude-sonnet-4-5", thinkingMode: ThinkingModeDisabled, maxOutputTokens: 8192}
		params, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}})
		if err != nil {
			t.Fatalf("buildMessageParams: %v", err)
		}
		if params.Thinking.OfDisabled == nil {
			t.Fatalf("expected OfDisabled to be set for disabled mode")
		}
		if params.OutputConfig.Effort != "" {
			t.Errorf("disabled mode must not set OutputConfig.Effort, got %q", params.OutputConfig.Effort)
		}
	})

	t.Run("no reasoning leaves thinking unset", func(t *testing.T) {
		m := &Model{modelName: "claude-sonnet-4-5", maxOutputTokens: 8192}
		params, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}})
		if err != nil {
			t.Fatalf("buildMessageParams: %v", err)
		}
		if params.Thinking.OfEnabled != nil || params.Thinking.OfAdaptive != nil || params.Thinking.OfDisabled != nil {
			t.Errorf("no reasoning must not set any thinking variant")
		}
	})
}

// TestClampThinkingBudget 验证 classic budget 与 max_tokens 冲突时的自动夹紧与跳过逻辑。
func TestClampThinkingBudget(t *testing.T) {
	cases := []struct {
		name      string
		budget    int64
		maxTokens int64
		want      int64
	}{
		{"within maxTokens unchanged", 4096, 8192, 4096},
		{"summary cap 6000 clamps 8192 to half", 8192, 6000, 3000},
		{"tight cap 1500 clamps to min 1024", 8192, 1500, 1024},
		{"equal to min 1024 skips thinking", 8192, 1024, 0},
		{"tiny cap 512 skips thinking", 8192, 512, 0},
		{"zero budget stays zero", 0, 8192, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := clampThinkingBudget(tc.budget, tc.maxTokens); got != tc.want {
				t.Errorf("clampThinkingBudget(%d, %d) = %d, want %d", tc.budget, tc.maxTokens, got, tc.want)
			}
		})
	}
}

// TestResolveThinkingForRequest 验证单次请求级 req.Config.ThinkingConfig 的覆盖优先级。
func TestResolveThinkingForRequest(t *testing.T) {
	zero := int32(0)
	b2048 := int32(2048)

	cases := []struct {
		name       string
		model      *Model
		tc         *genai.ThinkingConfig
		wantMode   string
		wantEffort string
		wantBudget int64
	}{
		{
			name:       "nil ThinkingConfig keeps adapter default",
			model:      &Model{thinkingMode: ThinkingModeAdaptive, thinkingEffort: "medium"},
			tc:         nil,
			wantMode:   ThinkingModeAdaptive,
			wantEffort: "medium",
		},
		{
			name:       "request ThinkingBudget=0 disables thinking",
			model:      &Model{thinkingMode: ThinkingModeAdaptive, thinkingEffort: "high"},
			tc:         &genai.ThinkingConfig{ThinkingBudget: &zero},
			wantMode:   ThinkingModeDisabled,
			wantEffort: "",
			wantBudget: 0,
		},
		{
			name:       "request ThinkingLevel overrides adaptive effort",
			model:      &Model{thinkingMode: ThinkingModeAdaptive, thinkingEffort: "high"},
			tc:         &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
			wantMode:   ThinkingModeAdaptive,
			wantEffort: "low",
		},
		{
			name:       "request ThinkingLevel activates adaptive on zero-config model",
			model:      &Model{},
			tc:         &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelMedium},
			wantMode:   ThinkingModeAdaptive,
			wantEffort: "medium",
		},
		{
			name:       "request ThinkingLevel does not re-enable locked disabled model",
			model:      &Model{thinkingMode: ThinkingModeDisabled},
			tc:         &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelHigh},
			wantMode:   ThinkingModeDisabled,
			wantEffort: "",
		},
		{
			name:       "request ThinkingBudget>0 ignored on locked adaptive model",
			model:      &Model{thinkingMode: ThinkingModeAdaptive, thinkingEffort: "medium"},
			tc:         &genai.ThinkingConfig{ThinkingBudget: &b2048},
			wantMode:   ThinkingModeAdaptive,
			wantEffort: "medium",
		},
		{
			name:       "request ThinkingBudget>0 overrides enabled budget",
			model:      &Model{thinkingMode: ThinkingModeEnabled, thinkingBudgetTokens: 8192},
			tc:         &genai.ThinkingConfig{ThinkingBudget: &b2048},
			wantMode:   ThinkingModeEnabled,
			wantBudget: 2048,
		},
		{
			name:       "request ThinkingLevel overrides enabled+effort model",
			model:      &Model{thinkingMode: ThinkingModeEnabled, thinkingEffort: "high"},
			tc:         &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
			wantMode:   ThinkingModeEnabled,
			wantEffort: "low",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := &model.LLMRequest{Config: &genai.GenerateContentConfig{ThinkingConfig: tc.tc}}
			mode, effort, budget := tc.model.resolveThinkingForRequest(req)
			if mode != tc.wantMode || effort != tc.wantEffort || budget != tc.wantBudget {
				t.Errorf("got (%q, %q, %d), want (%q, %q, %d)", mode, effort, budget, tc.wantMode, tc.wantEffort, tc.wantBudget)
			}
		})
	}
}

// Misconfiguration must fail locally with a clear error instead of being
// sent to the server and bouncing as a 400.
func TestBuildMessageParams_ReasoningValidation(t *testing.T) {
	t.Run("adaptive without effort errors", func(t *testing.T) {
		m := &Model{modelName: "x", thinkingMode: ThinkingModeAdaptive}
		if _, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}}); err == nil {
			t.Fatalf("expected error for adaptive mode without effort")
		}
	})
	t.Run("enabled without budget or effort errors", func(t *testing.T) {
		m := &Model{modelName: "x", thinkingMode: ThinkingModeEnabled}
		if _, err := m.buildMessageParams(&model.LLMRequest{Config: &genai.GenerateContentConfig{}}); err == nil {
			t.Fatalf("expected error for enabled mode without budget or effort")
		}
	})
}

// mustBlock builds a ContentBlockUnion from real JSON. ContentBlockUnion
// dispatches via AsAny() by unmarshaling its private raw JSON, so a struct
// literal would leave JSON.raw empty and AsAny would yield nil. Tests must
// therefore feed real JSON, exactly as the SDK does off the wire.
func mustBlock(t *testing.T, raw string) anthropic.ContentBlockUnion {
	t.Helper()
	var b anthropic.ContentBlockUnion
	if err := b.UnmarshalJSON([]byte(raw)); err != nil {
		t.Fatalf("unmarshal block %q: %v", raw, err)
	}
	return b
}

// convertResponse must preserve a thinking block (text + signature) and a
// redacted_thinking block (opaque blob) so a later turn can echo them
// back; convertContentToMessage must reconstruct both into the right SDK
// block types. This is the round-trip Anthropic requires when extended
// thinking is combined with tool_use.
func TestThinkingBlockRoundTrip(t *testing.T) {
	m := &Model{modelName: "claude-opus-4-8"}

	resp := &anthropic.Message{
		Content: []anthropic.ContentBlockUnion{
			mustBlock(t, "{\"type\":\"thinking\",\"thinking\":\"let me think\",\"signature\":\"sig-abc\"}"),
			mustBlock(t, "{\"type\":\"redacted_thinking\",\"data\":\"encrypted-blob\"}"),
			mustBlock(t, "{\"type\":\"text\",\"text\":\"the answer\"}"),
		},
	}

	llmResp, err := m.convertResponse(resp)
	if err != nil {
		t.Fatalf("convertResponse: %v", err)
	}

	var thoughtText, thoughtSig, redactedBlob, answer string
	for _, p := range llmResp.Content.Parts {
		switch {
		case p.Thought && p.Text != "":
			thoughtText = p.Text
			thoughtSig = string(p.ThoughtSignature)
		case p.Thought && p.Text == "":
			redactedBlob = string(p.ThoughtSignature)
		case p.Text != "":
			answer = p.Text
		}
	}
	if thoughtText != "let me think" || thoughtSig != "sig-abc" {
		t.Errorf("thinking block not preserved: text=%q sig=%q", thoughtText, thoughtSig)
	}
	if redactedBlob != "encrypted-blob" {
		t.Errorf("redacted_thinking blob not preserved: %q", redactedBlob)
	}
	if answer != "the answer" {
		t.Errorf("text answer not preserved: %q", answer)
	}

	// Now send those parts back and confirm they rebuild as the proper
	// SDK block types in the right order (thinking before text).
	msg, err := m.convertContentToMessage(llmResp.Content)
	if err != nil {
		t.Fatalf("convertContentToMessage: %v", err)
	}
	blocks := messageBlocks(*msg)
	if len(blocks) != 3 {
		t.Fatalf("expected 3 blocks back, got %d", len(blocks))
	}
	if blocks[0].OfThinking == nil {
		t.Errorf("block 0 should be a thinking block")
	} else {
		if blocks[0].OfThinking.Thinking != "let me think" {
			t.Errorf("thinking text = %q", blocks[0].OfThinking.Thinking)
		}
		if blocks[0].OfThinking.Signature != "sig-abc" {
			t.Errorf("thinking signature = %q", blocks[0].OfThinking.Signature)
		}
	}
	if blocks[1].OfRedactedThinking == nil {
		t.Errorf("block 1 should be a redacted_thinking block")
	} else if blocks[1].OfRedactedThinking.Data != "encrypted-blob" {
		t.Errorf("redacted data = %q", blocks[1].OfRedactedThinking.Data)
	}
	if blocks[2].OfText == nil {
		t.Errorf("block 2 should be a text block")
	}
}

// Thought parts under a user role must be dropped, not converted.
// The ADK contents processor rewrites another agent's events as
// user-role "For context:" content and passes signature-only thought
// parts through verbatim; Anthropic rejects any request that carries
// thinking/redacted_thinking blocks outside assistant messages
// ("thinking blocks may only be in `assistant` messages", HTTP 400).
func TestConvertContentToMessage_DropsThoughtPartsInUserRole(t *testing.T) {
	m := &Model{modelName: "claude-opus-4-8"}

	msg, err := m.convertContentToMessage(&genai.Content{
		Role: "user",
		Parts: []*genai.Part{
			{Text: "For context:"},
			{Text: "reasoning from another agent", Thought: true, ThoughtSignature: []byte("sig-foreign")},
			{Thought: true, ThoughtSignature: []byte("redacted-foreign")},
			{Text: "[coordinator-opus] said: hello"},
		},
	})
	if err != nil {
		t.Fatalf("convertContentToMessage: %v", err)
	}
	if msg == nil {
		t.Fatal("message with text parts was dropped entirely")
	}
	blocks := messageBlocks(*msg)
	if len(blocks) != 2 {
		t.Fatalf("expected 2 text blocks, got %d", len(blocks))
	}
	for i, b := range blocks {
		if b.OfThinking != nil || b.OfRedactedThinking != nil {
			t.Errorf("block %d: thinking block leaked into a user message", i)
		}
		if b.OfText == nil {
			t.Errorf("block %d: expected a text block", i)
		}
	}

	// A user content carrying ONLY foreign thought parts must vanish
	// (nil message), not become an empty message Anthropic also rejects.
	msg, err = m.convertContentToMessage(&genai.Content{
		Role:  "user",
		Parts: []*genai.Part{{Thought: true, ThoughtSignature: []byte("redacted-only")}},
	})
	if err != nil {
		t.Fatalf("convertContentToMessage (thought-only): %v", err)
	}
	if msg != nil {
		t.Fatalf("thought-only user content should produce no message, got %+v", msg)
	}
}

func roundTripPartJSON(t *testing.T, p *genai.Part) *genai.Part {
	t.Helper()
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("marshal part: %v", err)
	}
	var out genai.Part
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal part: %v", err)
	}
	return &out
}

// TestEmptyThinkingBlockRoundTrip 验证空文本带签名的 thinking 块在经 JSON 持久化往返后
// 仍按 type="thinking" 回放，而真正的 redacted_thinking 与无 PartMetadata 的历史数据继续按
// type="redacted_thinking" 回放，同时覆盖非流式与 SSE 流式两条路径。
func TestEmptyThinkingBlockRoundTrip(t *testing.T) {
	t.Run("non-streaming with redacted and legacy parts", func(t *testing.T) {
		m := &Model{modelName: "claude-sonnet-4-5"}
		resp := &anthropic.Message{
			Content: []anthropic.ContentBlockUnion{
				mustBlock(t, `{"type":"thinking","thinking":"","signature":"sig_empty_thinking"}`),
				mustBlock(t, `{"type":"redacted_thinking","data":"enc_redacted"}`),
				mustBlock(t, `{"type":"text","text":"done"}`),
			},
		}

		llmResp, err := m.convertResponse(resp)
		if err != nil {
			t.Fatalf("convertResponse: %v", err)
		}
		if len(llmResp.Content.Parts) != 3 {
			t.Fatalf("parts len = %d, want 3", len(llmResp.Content.Parts))
		}
		emptyThinking := llmResp.Content.Parts[0]
		if !emptyThinking.Thought || emptyThinking.Text != "" || string(emptyThinking.ThoughtSignature) != "sig_empty_thinking" {
			t.Fatalf("part[0] = %+v, want empty-text thinking with signature", emptyThinking)
		}
		if emptyThinking.PartMetadata[contentBlockTypeMetadataKey] != "thinking" {
			t.Errorf("part[0].PartMetadata = %#v, want %q=thinking", emptyThinking.PartMetadata, contentBlockTypeMetadataKey)
		}
		redacted := llmResp.Content.Parts[1]
		if redacted.PartMetadata != nil {
			t.Errorf("redacted part should not set PartMetadata, got %#v", redacted.PartMetadata)
		}

		legacyPart := &genai.Part{Thought: true, ThoughtSignature: []byte("legacy_blob")}
		reloaded := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				roundTripPartJSON(t, emptyThinking),
				roundTripPartJSON(t, redacted),
				legacyPart,
				roundTripPartJSON(t, llmResp.Content.Parts[2]),
			},
		}

		body := captureRequestBody(t, Config{}, &model.LLMRequest{
			Config: &genai.GenerateContentConfig{},
			Contents: []*genai.Content{
				genai.NewContentFromText("go", genai.RoleUser),
				reloaded,
				genai.NewContentFromText("next", genai.RoleUser),
			},
		})

		msgs, _ := body["messages"].([]any)
		if len(msgs) != 3 {
			t.Fatalf("messages len = %d, want 3", len(msgs))
		}
		asstBlocks, _ := msgs[1].(map[string]any)["content"].([]any)
		if len(asstBlocks) != 4 {
			t.Fatalf("assistant blocks = %d (%+v), want 4", len(asstBlocks), asstBlocks)
		}

		b0, _ := asstBlocks[0].(map[string]any)
		if b0["type"] != "thinking" || b0["thinking"] != "" || b0["signature"] != "sig_empty_thinking" {
			t.Errorf("block[0] = %+v, want empty thinking block with signature", b0)
		}
		b1, _ := asstBlocks[1].(map[string]any)
		if b1["type"] != "redacted_thinking" || b1["data"] != "enc_redacted" {
			t.Errorf("block[1] = %+v, want redacted_thinking block", b1)
		}
		b2, _ := asstBlocks[2].(map[string]any)
		if b2["type"] != "redacted_thinking" || b2["data"] != "legacy_blob" {
			t.Errorf("block[2] = %+v, want legacy redacted_thinking block", b2)
		}
		b3, _ := asstBlocks[3].(map[string]any)
		if b3["type"] != "text" || b3["text"] != "done" {
			t.Errorf("block[3] = %+v, want text block", b3)
		}

		if legacyPart.PartMetadata != nil {
			t.Errorf("legacyPart.PartMetadata was mutated: %#v", legacyPart.PartMetadata)
		}
	})

	t.Run("streaming signature_delta on empty thinking replays as thinking", func(t *testing.T) {
		final := streamFinalResponse(t, []string{
			sse("message_start", `{"type":"message_start","message":{"id":"msg_s1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":0}}}`),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_stream_empty"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_01","name":"search","input":{}}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\":\"go\"}"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":10}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		})

		if len(final.Content.Parts) != 2 {
			t.Fatalf("streamed parts = %d, want 2", len(final.Content.Parts))
		}
		replayed := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				roundTripPartJSON(t, final.Content.Parts[0]),
				roundTripPartJSON(t, final.Content.Parts[1]),
			},
		}
		body := captureRequestBody(t, Config{}, &model.LLMRequest{
			Config: &genai.GenerateContentConfig{},
			Contents: []*genai.Content{
				genai.NewContentFromText("go", genai.RoleUser),
				replayed,
				{Role: genai.RoleUser, Parts: []*genai.Part{
					{FunctionResponse: &genai.FunctionResponse{ID: "toolu_01", Name: "search", Response: map[string]any{"ok": true}}},
				}},
			},
		})

		msgs, _ := body["messages"].([]any)
		asstBlocks, _ := msgs[1].(map[string]any)["content"].([]any)
		if len(asstBlocks) != 2 {
			t.Fatalf("assistant blocks = %d (%+v), want 2", len(asstBlocks), asstBlocks)
		}
		b0, _ := asstBlocks[0].(map[string]any)
		if b0["type"] != "thinking" || b0["thinking"] != "" || b0["signature"] != "sig_stream_empty" {
			t.Errorf("block[0] = %+v, want thinking block with empty text and sig_stream_empty", b0)
		}
		b1, _ := asstBlocks[1].(map[string]any)
		if b1["type"] != "tool_use" || b1["id"] != "toolu_01" {
			t.Errorf("block[1] = %+v, want tool_use block", b1)
		}
	})
}
