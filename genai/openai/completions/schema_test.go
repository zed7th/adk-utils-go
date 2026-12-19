// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"encoding/json"
	"reflect"
	"testing"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// TestEnsureObjectProperties_NullableAndNested 验证 completions 工具参数规范化对 nullable object
// （[]any / []string）与全子 schema 位置（$defs / definitions / anyOf / oneOf / allOf / additionalProperties）的支持，
// 且不污染 default / const / enum 中的字面量对象。
func TestEnsureObjectProperties_NullableAndNested(t *testing.T) {
	schema := map[string]any{
		"type": []string{"object", "null"},
		"properties": map[string]any{
			"nullableObj": map[string]any{"type": []any{"null", "object"}},
			"union": map[string]any{
				"anyOf": []any{
					map[string]any{"type": []string{"object", "null"}},
					map[string]any{"type": "string"},
				},
			},
			"dict": map[string]any{
				"type":                 "object",
				"additionalProperties": map[string]any{"type": "object"},
			},
			"literal": map[string]any{
				"type":    "object",
				"default": map[string]any{"type": "object"},
			},
		},
		"$defs": map[string]any{
			"Empty": map[string]any{"type": []any{"object", "null"}},
		},
	}

	ensureObjectProperties(schema)

	props := schema["properties"].(map[string]any)
	nullableObj := props["nullableObj"].(map[string]any)
	if _, ok := nullableObj["properties"].(map[string]any); !ok {
		t.Errorf("nullableObj missing properties: %#v", nullableObj)
	}
	unionFirst := props["union"].(map[string]any)["anyOf"].([]any)[0].(map[string]any)
	if _, ok := unionFirst["properties"].(map[string]any); !ok {
		t.Errorf("anyOf nullable object missing properties: %#v", unionFirst)
	}
	dictVal := props["dict"].(map[string]any)["additionalProperties"].(map[string]any)
	if _, ok := dictVal["properties"].(map[string]any); !ok {
		t.Errorf("additionalProperties object missing properties: %#v", dictVal)
	}
	defEmpty := schema["$defs"].(map[string]any)["Empty"].(map[string]any)
	if _, ok := defEmpty["properties"].(map[string]any); !ok {
		t.Errorf("$defs nullable object missing properties: %#v", defEmpty)
	}
	defLiteral := props["literal"].(map[string]any)["default"].(map[string]any)
	if _, polluted := defLiteral["properties"]; polluted {
		t.Errorf("default literal object was mutated: %#v", defLiteral)
	}
}

// TestResponseFormat_StrictNormalizationSymmetry 验证 Chat Completions 在 ResponseSchema 与
// ResponseJsonSchema 上的 strict 规范化与 Responses API 保持对称（含 nullable object 与非 object 根降级）。
func TestResponseFormat_StrictNormalizationSymmetry(t *testing.T) {
	t.Run("typed_response_schema_normalizes_nullable_and_optional", func(t *testing.T) {
		body := captureBodyWithNoDialect(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Type:        genai.TypeObject,
					Description: "User profile",
					Properties: map[string]*genai.Schema{
						"name": {Type: genai.TypeString},
						"addr": {
							Type:     genai.TypeObject,
							Nullable: genai.Ptr(true),
							Properties: map[string]*genai.Schema{
								"city": {Type: genai.TypeString},
								"unit": {Type: genai.TypeString},
							},
							Required: []string{"city"},
						},
					},
					Required: []string{"name"},
				},
			},
		})

		rf, _ := body["response_format"].(map[string]any)
		if rf["type"] != "json_schema" {
			t.Fatalf("response_format.type = %v, want json_schema", rf["type"])
		}
		js, _ := rf["json_schema"].(map[string]any)
		if js["strict"] != true {
			t.Fatalf("json_schema.strict = %v, want true", js["strict"])
		}
		schema, _ := js["schema"].(map[string]any)
		if schema["additionalProperties"] != false {
			t.Errorf("root additionalProperties = %v, want false", schema["additionalProperties"])
		}
		if !reflect.DeepEqual(schema["required"], []any{"addr", "name"}) {
			t.Errorf("root required = %#v, want [addr name]", schema["required"])
		}
		addr := schema["properties"].(map[string]any)["addr"].(map[string]any)
		if _, hasNullable := addr["nullable"]; hasNullable {
			t.Errorf("nullable keyword must be removed in strict mode: %#v", addr)
		}
		if !reflect.DeepEqual(addr["type"], []any{"object", "null"}) {
			t.Errorf("addr.type = %#v, want [object null]", addr["type"])
		}
		if addr["additionalProperties"] != false {
			t.Errorf("addr.additionalProperties = %v, want false", addr["additionalProperties"])
		}
		if !reflect.DeepEqual(addr["required"], []any{"city", "unit"}) {
			t.Errorf("addr.required = %#v, want [city unit]", addr["required"])
		}
		unit := addr["properties"].(map[string]any)["unit"].(map[string]any)
		if !reflect.DeepEqual(unit["type"], []any{"string", "null"}) {
			t.Errorf("addr.properties.unit.type = %#v, want [string null]", unit["type"])
		}
	})

	t.Run("typed_response_schema_non_object_root_sets_strict_false", func(t *testing.T) {
		body := captureBodyWithNoDialect(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Type:  genai.TypeArray,
					Items: &genai.Schema{Type: genai.TypeString},
				},
			},
		})
		js := body["response_format"].(map[string]any)["json_schema"].(map[string]any)
		if js["strict"] != false {
			t.Errorf("non-object root strict = %v, want false", js["strict"])
		}
		schema := js["schema"].(map[string]any)
		if schema["type"] != "array" {
			t.Errorf("schema.type = %v, want array", schema["type"])
		}
	})

	t.Run("response_json_schema_nullable_object_strict_and_readonly", func(t *testing.T) {
		raw := map[string]any{
			"type": "OBJECT",
			"properties": map[string]any{
				"addr": map[string]any{
					"type": []string{"OBJECT", "NULL"},
					"properties": map[string]any{
						"city": map[string]any{"type": "STRING"},
						"unit": map[string]any{"type": "STRING"},
					},
					"required": []string{"city"},
				},
			},
			"required": []string{"addr"},
		}
		before, _ := json.Marshal(raw)

		body := captureBodyWithNoDialect(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config:   &genai.GenerateContentConfig{ResponseJsonSchema: raw},
		})

		after, _ := json.Marshal(raw)
		if string(before) != string(after) {
			t.Fatalf("caller ResponseJsonSchema mutated:\nbefore=%s\n after=%s", before, after)
		}

		js := body["response_format"].(map[string]any)["json_schema"].(map[string]any)
		if js["strict"] != true {
			t.Fatalf("strict = %v, want true", js["strict"])
		}
		schema := js["schema"].(map[string]any)
		addr := schema["properties"].(map[string]any)["addr"].(map[string]any)
		if addr["additionalProperties"] != false {
			t.Errorf("addr.additionalProperties = %v, want false", addr["additionalProperties"])
		}
		if !reflect.DeepEqual(addr["required"], []any{"city", "unit"}) {
			t.Errorf("addr.required = %#v, want [city unit]", addr["required"])
		}
		if !reflect.DeepEqual(addr["type"], []any{"object", "null"}) {
			t.Errorf("addr.type = %#v, want [object null]", addr["type"])
		}
	})

	t.Run("response_json_schema_unsupported_keyword_falls_back_non_strict", func(t *testing.T) {
		body := captureBodyWithNoDialect(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"code": map[string]any{"type": "string", "minLength": 2},
					},
				},
			},
		})
		js := body["response_format"].(map[string]any)["json_schema"].(map[string]any)
		if js["strict"] != false {
			t.Errorf("strict = %v, want false when minLength is present", js["strict"])
		}
		code := js["schema"].(map[string]any)["properties"].(map[string]any)["code"].(map[string]any)
		if code["minLength"] != float64(2) {
			t.Errorf("minLength = %v, want preserved verbatim", code["minLength"])
		}
	})
}

// TestGenAIV182_BoundarySafety 验证 genai v1.82.0 新增字段（Part.*Metadata 与 CacheControl）
// 在 OpenAI Chat Completions 适配器中安全兼容，不报错且不修改调用方入参。
func TestGenAIV182_BoundarySafety(t *testing.T) {
	imgPart := &genai.Part{
		InlineData:    &genai.Blob{MIMEType: "image/png", Data: []byte("png")},
		ImageMetadata: &genai.ImageMetadata{ReferenceType: genai.ImageReferenceTypeBaseImage},
	}
	docPart := &genai.Part{
		InlineData:       &genai.Blob{MIMEType: "application/pdf", Data: []byte("%PDF")},
		DocumentMetadata: &genai.DocumentMetadata{StartPage: genai.Ptr[int32](1), EndPage: genai.Ptr[int32](3)},
	}
	audioPart := &genai.Part{
		InlineData:    &genai.Blob{MIMEType: "audio/wav", Data: []byte("riff")},
		AudioMetadata: &genai.AudioMetadata{StartOffset: time.Second, EndOffset: 3 * time.Second},
	}
	metaOnlyPart := &genai.Part{
		SpreadsheetMetadata: &genai.SpreadsheetMetadata{VisibleCells: "A1:D10"},
	}

	m := newModelForTest()
	params, err := m.buildChatCompletionParams(&model.LLMRequest{
		Contents: []*genai.Content{
			{Role: "user", Parts: []*genai.Part{imgPart, docPart, audioPart, metaOnlyPart}},
			{Role: "user", Parts: []*genai.Part{metaOnlyPart}},
		},
		Config: &genai.GenerateContentConfig{
			CacheControl: &genai.RequestCacheControl{Mode: genai.RequestCacheControlModeOff},
		},
	}, false)
	if err != nil {
		t.Fatalf("buildChatCompletionParams: %v", err)
	}
	if len(params.Messages) != 1 {
		t.Fatalf("messages = %d, want 1 (meta-only message skipped)", len(params.Messages))
	}
	userMsg := params.Messages[0].OfUser
	if userMsg == nil || len(userMsg.Content.OfArrayOfContentParts) != 3 {
		t.Fatalf("user parts = %#v, want 3 (image + pdf + audio)", userMsg)
	}
	if imgPart.ImageMetadata.ReferenceType != genai.ImageReferenceTypeBaseImage {
		t.Errorf("caller ImageMetadata was mutated")
	}
}
