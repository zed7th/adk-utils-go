// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package strictschema

import (
	"reflect"
	"testing"
)

// TestNormalizeStrictSchema_NullableObject 对齐 google/adk-go PR #2977，
// 验证 type 为 []any{"null", "object"} 与 []string{"object", "null"} 的可空对象均会执行完整的 strict 规范化。
func TestNormalizeStrictSchema_NullableObject(t *testing.T) {
	t.Run("any_slice_nullable_object", func(t *testing.T) {
		schema := map[string]any{
			"type": []any{"null", "object"},
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
				"unit": map[string]any{"type": "string"},
			},
			"required": []any{"city"},
		}

		NormalizeStrictSchema(schema)

		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		wantReq := []any{"city", "unit"}
		if got := schema["required"]; !reflect.DeepEqual(got, wantReq) {
			t.Fatalf("required = %#v, want %#v", got, wantReq)
		}
		unit := schema["properties"].(map[string]any)["unit"].(map[string]any)
		if !reflect.DeepEqual(unit["type"], []any{"string", "null"}) {
			t.Fatalf("optional unit.type = %#v, want [string null]", unit["type"])
		}
	})

	t.Run("string_slice_nullable_object", func(t *testing.T) {
		schema := map[string]any{
			"type": []string{"object", "null"},
			"properties": map[string]any{
				"name": map[string]any{"type": "string"},
				"tag":  map[string]any{"type": []string{"string"}},
			},
			"required": []string{"name"},
		}

		NormalizeStrictSchema(schema)

		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		wantReq := []any{"name", "tag"}
		if got := schema["required"]; !reflect.DeepEqual(got, wantReq) {
			t.Fatalf("required = %#v, want %#v", got, wantReq)
		}
		tag := schema["properties"].(map[string]any)["tag"].(map[string]any)
		if !reflect.DeepEqual(tag["type"], []any{"string", "null"}) {
			t.Fatalf("optional []string tag.type = %#v, want [string null]", tag["type"])
		}
	})

	t.Run("nullable_object_without_properties_gets_empty_map", func(t *testing.T) {
		schema := map[string]any{
			"type": []string{"object", "null"},
		}
		NormalizeStrictSchema(schema)
		if got := schema["additionalProperties"]; got != false {
			t.Fatalf("additionalProperties = %v, want false", got)
		}
		if props, ok := schema["properties"].(map[string]any); !ok || len(props) != 0 {
			t.Fatalf("properties = %#v, want empty map", schema["properties"])
		}
		if req, ok := schema["required"].([]any); !ok || len(req) != 0 {
			t.Fatalf("required = %#v, want empty slice", schema["required"])
		}
	})

	t.Run("optional_nested_nullable_object_keeps_single_null", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"addr": map[string]any{
					"type": []string{"object", "null"},
					"properties": map[string]any{
						"city": map[string]any{"type": "string"},
					},
				},
				"empty": map[string]any{"type": "null"},
			},
		}

		NormalizeStrictSchema(schema)

		props := schema["properties"].(map[string]any)
		addr := props["addr"].(map[string]any)
		if addr["additionalProperties"] != false {
			t.Fatalf("nested addr additionalProperties = %v, want false", addr["additionalProperties"])
		}
		if !reflect.DeepEqual(addr["type"], []string{"object", "null"}) {
			t.Fatalf("nested addr type should not duplicate null: %#v", addr["type"])
		}
		if !reflect.DeepEqual(addr["required"], []any{"city"}) {
			t.Fatalf("nested addr required = %#v, want [city]", addr["required"])
		}
		empty := props["empty"].(map[string]any)
		if empty["type"] != "null" {
			t.Fatalf("pure null type should stay \"null\", got %#v", empty["type"])
		}
	})

	t.Run("string_slice_array_without_items_falls_back_non_strict", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"list": map[string]any{"type": []string{"array", "null"}},
			},
		}
		if fitsStrictSubset(schema) {
			t.Fatal("[]string array without items must not fit strict subset")
		}
	})
}
