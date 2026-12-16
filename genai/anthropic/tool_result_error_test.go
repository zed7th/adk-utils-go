// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"fmt"
	"strings"
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// TestWireBody_ToolResultIsError 验证仅在明确的失败响应形态下将 tool_result 标记为 is_error=true，
// 防止正常结果中的同名字段被误判，并保证错误结果内容始终为非空纯文本。
func TestWireBody_ToolResultIsError(t *testing.T) {
	cases := []struct {
		name      string
		response  map[string]any
		parts     []*genai.FunctionResponsePart
		wantError bool
	}{
		{name: "single_error_string", response: map[string]any{"error": "upstream timeout"}, wantError: true},
		{name: "mcp_isError_true", response: map[string]any{"isError": true, "content": []any{}}, wantError: true},
		{name: "mcp_is_error_true", response: map[string]any{"is_error": true}, wantError: true},
		{
			name:      "mcp_isError_with_empty_text_item",
			response:  map[string]any{"isError": true, "content": []any{map[string]any{"type": "text", "text": ""}}},
			wantError: true,
		},
		{
			name:      "error_with_attached_response_parts_stays_text_only",
			response:  map[string]any{"error": "boom"},
			parts:     []*genai.FunctionResponsePart{{InlineData: &genai.FunctionResponseBlob{MIMEType: "image/png", Data: []byte("png")}}},
			wantError: true,
		},
		{name: "is_error_number", response: map[string]any{"is_error": 1}, wantError: false},
		{name: "is_error_zero", response: map[string]any{"is_error": 0, "tx": "1"}, wantError: false},
		{name: "is_error_string_false", response: map[string]any{"is_error": "false"}, wantError: false},
		{name: "is_error_string_true", response: map[string]any{"is_error": "true"}, wantError: false},
		{name: "is_error_empty_slice", response: map[string]any{"is_error": []any{}}, wantError: false},
		{name: "isError_empty_map", response: map[string]any{"isError": map[string]any{}}, wantError: false},
		{name: "isError_false", response: map[string]any{"isError": false, "content": []any{}}, wantError: false},
		{name: "measurement_error_number", response: map[string]any{"estimate": 42, "error": 0.125}, wantError: false},
		{name: "measurement_error_string", response: map[string]any{"estimate": 42, "error": "+/-0.1"}, wantError: false},
		{name: "error_number_alone", response: map[string]any{"error": 0.125}, wantError: false},
		{name: "error_object_alone", response: map[string]any{"error": map[string]any{"code": 500}}, wantError: false},
		{name: "error_bool_true", response: map[string]any{"error": true}, wantError: false},
		{name: "error_empty_string", response: map[string]any{"error": ""}, wantError: false},
		{name: "error_nil_with_result", response: map[string]any{"error": nil, "result": "ok"}, wantError: false},
		{name: "normal_result", response: map[string]any{"result": "sunny"}, wantError: false},
		{name: "empty_map", response: map[string]any{}, wantError: false},
		{name: "nil_map", response: nil, wantError: false},
	}

	calls := &genai.Content{Role: genai.RoleModel}
	responses := &genai.Content{Role: genai.RoleUser}
	for i, tc := range cases {
		id := fmt.Sprintf("toolu_%d", i)
		calls.Parts = append(calls.Parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{ID: id, Name: "run_tool"},
		})
		responses.Parts = append(responses.Parts, &genai.Part{
			FunctionResponse: &genai.FunctionResponse{
				ID:       id,
				Name:     "run_tool",
				Response: tc.response,
				Parts:    tc.parts,
			},
		})
	}

	body := captureRequestBody(t, Config{}, &model.LLMRequest{
		Config: &genai.GenerateContentConfig{},
		Contents: []*genai.Content{
			genai.NewContentFromText("run", genai.RoleUser),
			calls,
			responses,
		},
	})

	msgs, _ := body["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("messages len = %d, want 3", len(msgs))
	}
	blocks, _ := msgs[2].(map[string]any)["content"].([]any)
	if len(blocks) != len(cases) {
		t.Fatalf("tool_result blocks len = %d, want %d", len(blocks), len(cases))
	}

	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			block, _ := blocks[i].(map[string]any)
			if got := block["is_error"]; got != tc.wantError {
				t.Errorf("is_error = %v, want %v", got, tc.wantError)
			}
			content, _ := block["content"].([]any)
			if len(content) != 1 {
				t.Fatalf("content len = %d, want 1 text block", len(content))
			}
			first, _ := content[0].(map[string]any)
			if first["type"] != "text" {
				t.Errorf("content[0].type = %v, want text", first["type"])
			}
			text, _ := first["text"].(string)
			if tc.wantError && strings.TrimSpace(text) == "" {
				t.Errorf("is_error=true requires non-blank text content, got %q", text)
			}
		})
	}
}

// TestConvertFunctionResponseToBlock_UnmarshalablePropagatesError 验证不可序列化的工具响应仍返回错误。
func TestConvertFunctionResponseToBlock_UnmarshalablePropagatesError(t *testing.T) {
	_, err := convertFunctionResponseToBlock(&genai.FunctionResponse{
		ID:       "toolu_bad",
		Name:     "broken",
		Response: map[string]any{"isError": true, "bad": make(chan int)},
	})
	if err == nil {
		t.Fatal("expected marshal error for unmarshalable response")
	}
}
