// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// TestOutputSchema_UnsupportedKeywordsMovedToDescription 端到端校验 output_config.format.schema：
// 覆盖 genai.Schema、原始 ResponseJsonSchema、白名单关键字/format/minItems、属性名与字面量保护、
// 全子 schema 递归位置、oneOf 改写、$ref 节点规则、对象 additionalProperties:false 与非 object 根包装。
func TestOutputSchema_UnsupportedKeywordsMovedToDescription(t *testing.T) {
	tests := []struct {
		name string
		cfg  *genai.GenerateContentConfig
		want string
	}{
		{
			name: "genai_schema_constraints",
			cfg: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Type: genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"label": {Type: genai.TypeString, Format: "enum", Enum: []string{"spam", "ham"}},
						"note":  {Type: genai.TypeString, Nullable: genai.Ptr(true)},
						"probability": {
							Type:        genai.TypeNumber,
							Description: "Confidence in the label.",
							Minimum:     genai.Ptr(0.0),
							Maximum:     genai.Ptr(1.0),
						},
						"tags": {
							Type:     genai.TypeArray,
							Items:    &genai.Schema{Type: genai.TypeString, MaxLength: genai.Ptr[int64](10)},
							MinItems: genai.Ptr[int64](2),
							MaxItems: genai.Ptr[int64](5),
						},
					},
					PropertyOrdering: []string{"label", "probability"},
					Required:         []string{"label", "probability"},
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"label": {"type": "string", "enum": ["spam", "ham"], "description": "{format: enum}"},
					"note": {"type": "string", "description": "{nullable: true}"},
					"probability": {"type": "number", "description": "Confidence in the label.\n\n{maximum: 1, minimum: 0}"},
					"tags": {
						"type": "array",
						"items": {"type": "string", "description": "{maxLength: 10}"},
						"description": "{maxItems: 5, minItems: 2}"
					}
				},
				"required": ["label", "probability"],
				"additionalProperties": false,
				"description": "{propertyOrdering: [\"label\",\"probability\"]}"
			}`,
		},
		{
			name: "supported_keywords_kept",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type":  "object",
					"title": "Event",
					"properties": map[string]any{
						"when":      map[string]any{"type": "string", "format": "date-time"},
						"code":      map[string]any{"type": "string", "pattern": "^[A-Z]{3}$", "default": "ABC"},
						"kind":      map[string]any{"const": "meeting"},
						"attendees": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/Person"}, "minItems": 1},
						"tags":      map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 0},
					},
					"required": []any{"when"},
					"$defs": map[string]any{
						"Person": map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}},
					},
				},
			},
			want: `{
				"type": "object",
				"title": "Event",
				"properties": {
					"when": {"type": "string", "format": "date-time"},
					"code": {"type": "string", "pattern": "^[A-Z]{3}$", "default": "ABC"},
					"kind": {"const": "meeting"},
					"attendees": {"type": "array", "items": {"$ref": "#/$defs/Person"}, "minItems": 1},
					"tags": {"type": "array", "items": {"type": "string"}, "minItems": 0}
				},
				"required": ["when"],
				"additionalProperties": false,
				"$defs": {
					"Person": {"type": "object", "properties": {"name": {"type": "string"}}, "additionalProperties": false}
				}
			}`,
		},
		{
			name: "supported_formats_kept",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"a": map[string]any{"type": "string", "format": "date-time"},
						"b": map[string]any{"type": "string", "format": "time"},
						"c": map[string]any{"type": "string", "format": "date"},
						"d": map[string]any{"type": "string", "format": "duration"},
						"e": map[string]any{"type": "string", "format": "email"},
						"f": map[string]any{"type": "string", "format": "hostname"},
						"g": map[string]any{"type": "string", "format": "uri"},
						"h": map[string]any{"type": "string", "format": "ipv4"},
						"i": map[string]any{"type": "string", "format": "ipv6"},
						"j": map[string]any{"type": "string", "format": "uuid"},
					},
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"a": {"type": "string", "format": "date-time"},
					"b": {"type": "string", "format": "time"},
					"c": {"type": "string", "format": "date"},
					"d": {"type": "string", "format": "duration"},
					"e": {"type": "string", "format": "email"},
					"f": {"type": "string", "format": "hostname"},
					"g": {"type": "string", "format": "uri"},
					"h": {"type": "string", "format": "ipv4"},
					"i": {"type": "string", "format": "ipv6"},
					"j": {"type": "string", "format": "uuid"}
				},
				"additionalProperties": false
			}`,
		},
		{
			name: "keyword_names_in_property_names_and_literals",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "OBJECT",
					"properties": map[string]any{
						"minimum": map[string]any{"type": "INTEGER", "maximum": 3},
						"type":    map[string]any{"type": "STRING"},
						"pattern": map[string]any{
							"type":       "OBJECT",
							"properties": map[string]any{"maxLength": map[string]any{"type": "STRING"}},
							"default":    map[string]any{"maxLength": "x", "type": "KEEP_UPPER"},
							"const":      map[string]any{"minimum": 99, "type": "object"},
							"enum":       []any{map[string]any{"maxItems": 7, "type": "KEEP_ENUM"}},
						},
					},
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"minimum": {"type": "integer", "description": "{maximum: 3}"},
					"type": {"type": "string"},
					"pattern": {
						"type": "object",
						"properties": {"maxLength": {"type": "string"}},
						"default": {"maxLength": "x", "type": "KEEP_UPPER"},
						"const": {"minimum": 99, "type": "object"},
						"enum": [{"maxItems": 7, "type": "KEEP_ENUM"}],
						"additionalProperties": false
					}
				},
				"additionalProperties": false
			}`,
		},
		{
			name: "every_subschema_position_and_ref_and_nullable_object",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"a": map[string]any{"anyOf": []any{
							map[string]any{"type": "integer", "multipleOf": 5},
							map[string]any{"type": "string", "minLength": 1},
						}},
						"b": map[string]any{"oneOf": []any{map[string]any{"type": "number", "exclusiveMinimum": 0}}},
						"b2": map[string]any{
							"anyOf": []any{map[string]any{"type": "string"}},
							"oneOf": []any{map[string]any{"type": "integer"}},
						},
						"c": map[string]any{"allOf": []any{map[string]any{"type": "string", "maxLength": 3}}},
						"d": map[string]any{"type": "array", "items": []any{map[string]any{"type": "integer", "maximum": 9}}},
						"e": map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "integer", "minimum": 1}},
						"f": map[string]any{"$ref": "#/$defs/F"},
						"g": map[string]any{"$ref": "#/definitions/G"},
						"h": map[string]any{"type": "integer", "format": "int64"},
						"i": map[string]any{"type": "array", "minItems": "2"},
						"j": map[string]any{"$ref": "#/$defs/F", "description": "Kept as is.", "maxLength": 3},
						"k": map[string]any{"type": "string", "not": map[string]any{"type": "object"}},
						"l": map[string]any{
							"type":             "number",
							"minimum":          0,
							"maximum":          9,
							"exclusiveMinimum": 0,
							"exclusiveMaximum": 10,
							"multipleOf":       3,
							"examples":         []any{3},
							"deprecated":       true,
							"readOnly":         true,
							"writeOnly":        false,
						},
						"m": map[string]any{
							"type": []any{"object", "null"},
							"properties": map[string]any{
								"city": map[string]any{"type": "string", "minLength": 2},
							},
						},
					},
					"$defs":       map[string]any{"F": map[string]any{"type": "string", "maxLength": 8}},
					"definitions": map[string]any{"G": map[string]any{"type": "number", "maximum": 2}},
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"a": {"anyOf": [
						{"type": "integer", "description": "{multipleOf: 5}"},
						{"type": "string", "description": "{minLength: 1}"}
					]},
					"b": {"anyOf": [{"type": "number", "description": "{exclusiveMinimum: 0}"}]},
					"b2": {"anyOf": [{"type": "string"}], "description": "{oneOf: [{\"type\":\"integer\"}]}"},
					"c": {"allOf": [{"type": "string", "description": "{maxLength: 3}"}]},
					"d": {"type": "array", "description": "{items: [{\"maximum\":9,\"type\":\"integer\"}]}"},
					"e": {"type": "object", "properties": {}, "additionalProperties": {"type": "integer", "description": "{minimum: 1}"}},
					"f": {"$ref": "#/$defs/F"},
					"g": {"$ref": "#/definitions/G"},
					"h": {"type": "integer", "description": "{format: int64}"},
					"i": {"type": "array", "description": "{minItems: 2}"},
					"j": {"$ref": "#/$defs/F", "description": "Kept as is."},
					"k": {"type": "string", "description": "{not: {\"type\":\"object\"}}"},
					"l": {"type": "number", "description": "{deprecated: true, examples: [3], exclusiveMaximum: 10, exclusiveMinimum: 0, maximum: 9, minimum: 0, multipleOf: 3, readOnly: true, writeOnly: false}"},
					"m": {"type": ["object", "null"], "properties": {"city": {"type": "string", "description": "{minLength: 2}"}}, "additionalProperties": false}
				},
				"additionalProperties": false,
				"$defs": {"F": {"type": "string", "description": "{maxLength: 8}"}},
				"definitions": {"G": {"type": "number", "description": "{maximum: 2}"}}
			}`,
		},
		{
			name: "non_object_root_wrapped",
			cfg: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Type:     genai.TypeArray,
					Items:    &genai.Schema{Type: genai.TypeString},
					MaxItems: genai.Ptr[int64](3),
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"result": {"type": "array", "items": {"type": "string"}, "description": "{maxItems: 3}"}
				},
				"required": ["result"],
				"additionalProperties": false
			}`,
		},
		{
			name: "non_object_root_hoists_defs_and_rewrites_internal_refs",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "array",
					"items": map[string]any{
						"anyOf": []any{
							map[string]any{"type": "string"},
							map[string]any{"$ref": "#/$defs/CityAlias"},
							map[string]any{"$ref": "#/definitions/LegacyCity"},
							map[string]any{"$ref": "#"},
							map[string]any{"$ref": "#/items/anyOf/0"},
						},
					},
					"$defs": map[string]any{
						"CityAlias": map[string]any{"type": "string", "minLength": 2},
					},
					"definitions": map[string]any{
						"LegacyCity": map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}},
					},
				},
			},
			want: `{
				"type": "object",
				"properties": {
					"result": {
						"type": "array",
						"items": {
							"anyOf": [
								{"type": "string"},
								{"$ref": "#/$defs/CityAlias"},
								{"$ref": "#/definitions/LegacyCity"},
								{"$ref": "#/properties/result"},
								{"$ref": "#/properties/result/items/anyOf/0"}
							]
						}
					}
				},
				"required": ["result"],
				"additionalProperties": false,
				"$defs": {
					"CityAlias": {"type": "string", "description": "{minLength: 2}"}
				},
				"definitions": {
					"LegacyCity": {"type": "object", "properties": {"name": {"type": "string"}}, "additionalProperties": false}
				}
			}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := captureRequestBody(t, Config{}, &model.LLMRequest{
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "Return JSON"}}}},
				Config:   tt.cfg,
			})
			var want map[string]any
			if err := json.Unmarshal([]byte(tt.want), &want); err != nil {
				t.Fatalf("invalid want JSON: %v", err)
			}
			oc, _ := body["output_config"].(map[string]any)
			format, _ := oc["format"].(map[string]any)
			if !reflect.DeepEqual(format["schema"], want) {
				gotJSON, _ := json.MarshalIndent(format["schema"], "", "  ")
				wantJSON, _ := json.MarshalIndent(want, "", "  ")
				t.Errorf("output_config.format.schema mismatch:\n--- want ---\n%s\n--- got ---\n%s", wantJSON, gotJSON)
			}
		})
	}
}

// TestOutputSchema_DoesNotMutateCallerSchema 校验调用方传入的 ResponseSchema 与 ResponseJsonSchema 均保持只读（D2）。
func TestOutputSchema_DoesNotMutateCallerSchema(t *testing.T) {
	raw := map[string]any{
		"type": "OBJECT",
		"properties": map[string]any{
			"score": map[string]any{
				"type":        "NUMBER",
				"description": "Score",
				"minimum":     0.0,
				"maximum":     10.0,
			},
			"choice": map[string]any{
				"oneOf": []any{map[string]any{"type": "STRING", "minLength": 1}},
			},
		},
	}
	before, _ := json.Marshal(raw)

	_ = captureRequestBody(t, Config{}, &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config:   &genai.GenerateContentConfig{ResponseJsonSchema: raw},
	})

	after, _ := json.Marshal(raw)
	if string(before) != string(after) {
		t.Fatalf("caller ResponseJsonSchema was mutated:\nbefore=%s\n after=%s", before, after)
	}

	typed := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"score": {Type: genai.TypeNumber, Description: "Score", Minimum: genai.Ptr(1.0)},
		},
		PropertyOrdering: []string{"score"},
	}
	typedBefore, _ := json.Marshal(typed)
	_ = captureRequestBody(t, Config{}, &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config:   &genai.GenerateContentConfig{ResponseSchema: typed},
	})
	typedAfter, _ := json.Marshal(typed)
	if string(typedBefore) != string(typedAfter) {
		t.Fatalf("caller ResponseSchema was mutated:\nbefore=%s\n after=%s", typedBefore, typedAfter)
	}
}

// TestOutputSchema_EmptyRejected 校验空的 ResponseSchema / ResponseJsonSchema 会显式报错。
func TestOutputSchema_EmptyRejected(t *testing.T) {
	m := New(Config{APIKey: "test-key", ModelName: "claude-test"})

	for _, tc := range []struct {
		name string
		cfg  *genai.GenerateContentConfig
	}{
		{"empty_response_json_schema", &genai.GenerateContentConfig{ResponseJsonSchema: map[string]any{}}},
		{"non_object_response_json_schema", &genai.GenerateContentConfig{ResponseJsonSchema: []string{"a"}}},
		{"empty_response_schema", &genai.GenerateContentConfig{ResponseSchema: &genai.Schema{}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := m.buildMessageParams(&model.LLMRequest{Config: tc.cfg}); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

// TestOutputSchema_NonObjectRootUnwrap 验证非 object 根 schema 在非流式和流式下均正确拆包，
// 且流式不会泄露包装壳的 partial 文本分片（同时保持 thinking 分片正常流式吐出）。
func TestOutputSchema_NonObjectRootUnwrap(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "List 2 cities"}}}},
		Config: &genai.GenerateContentConfig{
			ResponseSchema: &genai.Schema{
				Type:  genai.TypeArray,
				Items: &genai.Schema{Type: genai.TypeString},
			},
		},
	}

	t.Run("non_streaming_unwraps_result", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","stop_reason":"end_turn","content":[{"type":"text","text":"{\"result\":[\"Warsaw\",\"Krakow\"]}"}],"usage":{"input_tokens":5,"output_tokens":7}}`)
		}))
		defer srv.Close()

		m := New(Config{APIKey: "test-key", BaseURL: srv.URL, ModelName: "claude-test"})
		var final *model.LLMResponse
		for resp, err := range m.GenerateContent(context.Background(), req, false) {
			if err != nil {
				t.Fatalf("GenerateContent: %v", err)
			}
			final = resp
		}
		if final == nil || len(final.Content.Parts) != 1 || final.Content.Parts[0].Text != `["Warsaw","Krakow"]` {
			t.Fatalf("unwrapped response = %#v, want [\"Warsaw\",\"Krakow\"]", final)
		}
	})

	t.Run("streaming_holds_wrapped_text_deltas_and_unwraps_final", func(t *testing.T) {
		sse := strings.Join([]string{
			`event: message_start`,
			`data: {"type":"message_start","message":{"id":"msg_2","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":5,"output_tokens":0}}}`,
			``,
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
			``,
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"picking cities"}}`,
			``,
			`event: content_block_stop`,
			`data: {"type":"content_block_stop","index":0}`,
			``,
			`event: content_block_start`,
			`data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
			``,
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"{\"result\":"}}`,
			``,
			`event: content_block_delta`,
			`data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"[\"Warsaw\",\"Krakow\"]}"}}`,
			``,
			`event: content_block_stop`,
			`data: {"type":"content_block_stop","index":1}`,
			``,
			`event: message_delta`,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9}}`,
			``,
			`event: message_stop`,
			`data: {"type":"message_stop"}`,
			``,
		}, "\n")

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, sse)
		}))
		defer srv.Close()

		m := New(Config{APIKey: "test-key", BaseURL: srv.URL, ModelName: "claude-test"})
		var partialTexts []string
		var partialThoughts []string
		var final *model.LLMResponse
		for resp, err := range m.GenerateContent(context.Background(), req, true) {
			if err != nil {
				t.Fatalf("GenerateContent stream: %v", err)
			}
			if resp.Partial {
				for _, p := range resp.Content.Parts {
					if p.Thought {
						partialThoughts = append(partialThoughts, p.Text)
					} else if p.Text != "" {
						partialTexts = append(partialTexts, p.Text)
					}
				}
			} else {
				final = resp
			}
		}
		if len(partialTexts) != 0 {
			t.Errorf("wrapped non-object root must hold back partial text deltas, got %v", partialTexts)
		}
		if len(partialThoughts) != 1 || partialThoughts[0] != "picking cities" {
			t.Errorf("partial thoughts = %v, want [\"picking cities\"]", partialThoughts)
		}
		if final == nil || len(final.Content.Parts) != 2 || final.Content.Parts[1].Text != `["Warsaw","Krakow"]` {
			t.Fatalf("final parts = %#v, want thinking + unwrapped array JSON", final)
		}
	})

	t.Run("unwrap_fallback_on_non_wrapper_text", func(t *testing.T) {
		if got := unwrapOutputSchemaText(`plain text`); got != "plain text" {
			t.Errorf("got %q, want plain text", got)
		}
		if got := unwrapOutputSchemaText(`{"result":1,"extra":2}`); got != `{"result":1,"extra":2}` {
			t.Errorf("multi-key object should not be unwrapped, got %q", got)
		}
	})
}

// TestGenAIV182_PartMetadataAndCacheControl 验证 genai v1.82.0 新增字段在 Anthropic 适配器中的安全边界：
//   - Part.ImageMetadata / DocumentMetadata / SpreadsheetMetadata / AudioMetadata 不影响媒体转换且不改原 Part；
//   - 仅含这些元数据的空 Part 安全跳过；
//   - GenerateContentConfig.CacheControl.Mode == OFF 单次跳过 cache_control 断点注入，其他模式维持默认策略。
func TestGenAIV182_PartMetadataAndCacheControl(t *testing.T) {
	t.Run("part_metadata_safe_boundary", func(t *testing.T) {
		imgPart := &genai.Part{
			InlineData:    &genai.Blob{MIMEType: "image/png", Data: []byte("png")},
			ImageMetadata: &genai.ImageMetadata{ReferenceType: genai.ImageReferenceTypeBaseImage},
		}
		docPart := &genai.Part{
			InlineData:       &genai.Blob{MIMEType: "application/pdf", Data: []byte("%PDF")},
			DocumentMetadata: &genai.DocumentMetadata{StartPage: genai.Ptr[int32](1), EndPage: genai.Ptr[int32](2)},
		}
		metaOnlyPart := &genai.Part{
			SpreadsheetMetadata: &genai.SpreadsheetMetadata{VisibleCells: "A1:B2"},
			AudioMetadata:       &genai.AudioMetadata{StartOffset: time.Second, EndOffset: 2 * time.Second},
		}

		m := New(Config{APIKey: "test-key", ModelName: "claude-test"})
		msg, err := m.convertContentToMessage(&genai.Content{
			Role:  "user",
			Parts: []*genai.Part{imgPart, docPart, metaOnlyPart},
		})
		if err != nil {
			t.Fatalf("convertContentToMessage: %v", err)
		}
		if msg == nil {
			t.Fatal("expected non-nil message")
		}
		gotTypes := blockTypes(messageBlocks(*msg))
		if !equalStringSlices(gotTypes, []string{"image", "document"}) {
			t.Errorf("block types = %v, want [image document]", gotTypes)
		}
		if imgPart.ImageMetadata.ReferenceType != genai.ImageReferenceTypeBaseImage {
			t.Errorf("caller ImageMetadata was mutated")
		}

		emptyMsg, err := m.convertContentToMessage(&genai.Content{
			Role:  "user",
			Parts: []*genai.Part{metaOnlyPart},
		})
		if err != nil {
			t.Fatalf("convertContentToMessage(meta-only): %v", err)
		}
		if emptyMsg != nil {
			t.Errorf("meta-only content should yield nil message, got %#v", emptyMsg)
		}
	})

	t.Run("cache_control_off_skips_breakpoints", func(t *testing.T) {
		body := captureRequestBody(t, Config{DisablePromptCaching: false}, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{Parts: []*genai.Part{{Text: "sys"}}},
				CacheControl:      &genai.RequestCacheControl{Mode: genai.RequestCacheControlModeOff},
			},
		})
		sys, _ := body["system"].([]any)
		if len(sys) != 1 {
			t.Fatalf("system = %v, want 1 block", body["system"])
		}
		if _, hasCC := sys[0].(map[string]any)["cache_control"]; hasCC {
			t.Errorf("CacheControl=OFF must omit system cache_control, got %v", sys[0])
		}
		msgs, _ := body["messages"].([]any)
		content, _ := msgs[0].(map[string]any)["content"].([]any)
		if _, hasCC := content[0].(map[string]any)["cache_control"]; hasCC {
			t.Errorf("CacheControl=OFF must omit message cache_control, got %v", content[0])
		}
	})

	t.Run("cache_control_unspecified_keeps_default_breakpoints", func(t *testing.T) {
		body := captureRequestBody(t, Config{DisablePromptCaching: false}, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{Parts: []*genai.Part{{Text: "sys"}}},
				CacheControl:      &genai.RequestCacheControl{Mode: genai.RequestCacheControlModeUnspecified},
			},
		})
		sys, _ := body["system"].([]any)
		if _, hasCC := sys[0].(map[string]any)["cache_control"]; !hasCC {
			t.Errorf("CacheControl=UNSPECIFIED should keep default cache_control breakpoint, got %v", sys[0])
		}
	})
}
