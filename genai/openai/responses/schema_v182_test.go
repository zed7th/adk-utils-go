// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package responses

import (
	"reflect"
	"testing"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// TestNormalizeStrictSchema_NullableObjectSlices 验证 responses 侧对 []any{"null", "object"}
// 与 []string{"object", "null"} 的 strict schema 兼容（对齐 google/adk-go PR #2977）。
func TestNormalizeStrictSchema_NullableObjectSlices(t *testing.T) {
	t.Run("direct_string_slice_nullable_object", func(t *testing.T) {
		schema := map[string]any{
			"type": []string{"object", "null"},
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
				"unit": map[string]any{"type": "string"},
			},
			"required": []string{"city"},
		}
		normalizeStrictSchema(schema)

		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		if got, want := schema["required"], []any{"city", "unit"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("required = %#v, want %#v", got, want)
		}
		unit := schema["properties"].(map[string]any)["unit"].(map[string]any)
		if !reflect.DeepEqual(unit["type"], []any{"string", "null"}) {
			t.Fatalf("unit.type = %#v, want [string null]", unit["type"])
		}
	})

	t.Run("response_json_schema_with_nested_nullable_object", func(t *testing.T) {
		m := New(Config{APIKey: "test", ModelName: "gpt-5.5"})
		raw := map[string]any{
			"type": "OBJECT",
			"properties": map[string]any{
				"address": map[string]any{
					"type": []string{"NULL", "OBJECT"},
					"properties": map[string]any{
						"city": map[string]any{"type": "STRING"},
						"zip":  map[string]any{"type": "STRING"},
					},
					"required": []string{"city"},
				},
			},
			"required": []string{"address"},
		}

		params, err := m.buildResponseParams(&model.LLMRequest{
			Config: &genai.GenerateContentConfig{ResponseJsonSchema: raw},
		})
		if err != nil {
			t.Fatalf("buildResponseParams: %v", err)
		}
		format := params.Text.Format.OfJSONSchema
		if format == nil || !format.Strict.Valid() || !format.Strict.Value {
			t.Fatalf("expected strict json_schema format, got %+v", params.Text.Format)
		}
		addr := format.Schema["properties"].(map[string]any)["address"].(map[string]any)
		if addr["additionalProperties"] != false {
			t.Errorf("address.additionalProperties = %v, want false", addr["additionalProperties"])
		}
		if !reflect.DeepEqual(addr["type"], []any{"null", "object"}) {
			t.Errorf("address.type = %#v, want [null object]", addr["type"])
		}
		if !reflect.DeepEqual(addr["required"], []any{"city", "zip"}) {
			t.Errorf("address.required = %#v, want [city zip]", addr["required"])
		}
		// 确认调用方原始 schema 未被修改（D2）。
		origAddr := raw["properties"].(map[string]any)["address"].(map[string]any)
		if !reflect.DeepEqual(origAddr["type"], []string{"NULL", "OBJECT"}) {
			t.Errorf("caller schema mutated: %#v", origAddr["type"])
		}
	})
}

// TestGenAIV182_BoundarySafety 验证 genai v1.82.0 新增字段（Part.*Metadata 与 CacheControl）
// 在 OpenAI Responses 适配器中安全透传/忽略，不报错、不 panic 且不修改调用方入参。
func TestGenAIV182_BoundarySafety(t *testing.T) {
	imgPart := &genai.Part{
		InlineData:    &genai.Blob{MIMEType: "image/png", Data: []byte("png")},
		ImageMetadata: &genai.ImageMetadata{ReferenceType: genai.ImageReferenceTypeMask},
	}
	docPart := &genai.Part{
		InlineData:       &genai.Blob{MIMEType: "application/pdf", Data: []byte("%PDF")},
		DocumentMetadata: &genai.DocumentMetadata{StartPage: genai.Ptr[int32](1)},
	}
	metaOnlyPart := &genai.Part{
		SpreadsheetMetadata: &genai.SpreadsheetMetadata{VisibleCells: "A1:C3"},
		AudioMetadata:       &genai.AudioMetadata{StartOffset: time.Second},
	}

	m := New(Config{APIKey: "test", ModelName: "gpt-5.5"})
	params, err := m.buildResponseParams(&model.LLMRequest{
		Contents: []*genai.Content{
			{Role: "user", Parts: []*genai.Part{imgPart, docPart, metaOnlyPart}},
			{Role: "user", Parts: []*genai.Part{metaOnlyPart}},
		},
		Config: &genai.GenerateContentConfig{
			CacheControl: &genai.RequestCacheControl{Mode: genai.RequestCacheControlModeOff},
		},
	})
	if err != nil {
		t.Fatalf("buildResponseParams: %v", err)
	}
	if len(params.Input.OfInputItemList) != 1 {
		t.Fatalf("input items = %d, want 1 (meta-only message skipped)", len(params.Input.OfInputItemList))
	}
	msg := params.Input.OfInputItemList[0].OfMessage
	if msg == nil || len(msg.Content.OfInputItemContentList) != 2 {
		t.Fatalf("content parts = %#v, want 2 (image + pdf)", msg)
	}
	if imgPart.ImageMetadata.ReferenceType != genai.ImageReferenceTypeMask {
		t.Errorf("caller ImageMetadata was mutated")
	}
}
