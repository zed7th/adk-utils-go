// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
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
	if len(msg.Content) != 3 {
		t.Fatalf("expected 3 blocks back, got %d", len(msg.Content))
	}
	if msg.Content[0].OfThinking == nil {
		t.Errorf("block 0 should be a thinking block")
	} else {
		if msg.Content[0].OfThinking.Thinking != "let me think" {
			t.Errorf("thinking text = %q", msg.Content[0].OfThinking.Thinking)
		}
		if msg.Content[0].OfThinking.Signature != "sig-abc" {
			t.Errorf("thinking signature = %q", msg.Content[0].OfThinking.Signature)
		}
	}
	if msg.Content[1].OfRedactedThinking == nil {
		t.Errorf("block 1 should be a redacted_thinking block")
	} else if msg.Content[1].OfRedactedThinking.Data != "encrypted-blob" {
		t.Errorf("redacted data = %q", msg.Content[1].OfRedactedThinking.Data)
	}
	if msg.Content[2].OfText == nil {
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
	if len(msg.Content) != 2 {
		t.Fatalf("expected 2 text blocks, got %d", len(msg.Content))
	}
	for i, b := range msg.Content {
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
