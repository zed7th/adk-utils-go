// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/zed7th/adk-utils-go/genai/common"
	"google.golang.org/genai"
)

// wrappedOutputSchemaKey 是当结构化输出根 schema 非 object 时，外层包装对象的唯一属性名。
const wrappedOutputSchemaKey = "result"

// supportedOutputSchemaKeywords 是 Anthropic Messages API 在 output_config.format 中接受的
// JSON Schema 关键字白名单（对齐 google/adk-go v2.11.0，遵循 Claude 结构化输出规范）。
var supportedOutputSchemaKeywords = map[string]bool{
	"$ref":                 true,
	"$defs":                true,
	"definitions":          true,
	"type":                 true,
	"anyOf":                true,
	"allOf":                true,
	"description":          true,
	"title":                true,
	"default":              true,
	"enum":                 true,
	"const":                true,
	"properties":           true,
	"additionalProperties": true,
	"required":             true,
	"items":                true,
	"minItems":             true,
	"format":               true,
	"pattern":              true,
}

// supportedOutputSchemaFormats 是 Anthropic Messages API 允许的 string format 白名单。
var supportedOutputSchemaFormats = map[string]bool{
	"date-time": true,
	"time":      true,
	"date":      true,
	"duration":  true,
	"email":     true,
	"hostname":  true,
	"uri":       true,
	"ipv4":      true,
	"ipv6":      true,
	"uuid":      true,
}

// buildOutputFormatSchema 将 genai 的 ResponseSchema 或 ResponseJsonSchema 转换为满足 Anthropic
// output_config.format 约束的独立深拷贝 JSON Schema map（绝不修改调用方原始输入）。
// 当根 schema 不是 object 时，自动包装为仅含 "result" 字段的对象并返回 unwrap=true，
// 以便响应侧将模型输出的 {"result": ...} 还原为原始结构。
func buildOutputFormatSchema(cfg *genai.GenerateContentConfig) (map[string]any, bool, error) {
	if cfg == nil || (cfg.ResponseSchema == nil && cfg.ResponseJsonSchema == nil) {
		return nil, false, nil
	}

	var (
		rawSchema any
		fieldName string
	)
	if cfg.ResponseSchema != nil {
		rawSchema = cfg.ResponseSchema
		fieldName = "ResponseSchema"
	} else {
		rawSchema = cfg.ResponseJsonSchema
		fieldName = "ResponseJsonSchema"
	}

	// 统一经 JSON 往返深拷贝：完整保留 genai.Schema 的所有约束字段（如 minimum / maxLength /
	// minItems / maxItems / propertyOrdering / pattern / title / default 等）并严格保证输入只读（D2）。
	data, err := json.Marshal(rawSchema)
	if err != nil {
		return nil, false, fmt.Errorf("anthropic: marshal %s: %w", fieldName, err)
	}
	var schemaMap map[string]any
	if err := json.Unmarshal(data, &schemaMap); err != nil || len(schemaMap) == 0 {
		return nil, false, fmt.Errorf("anthropic: %s must be a non-empty JSON schema object", fieldName)
	}

	common.LowercaseSchemaTypes(schemaMap)
	if _, hasType := schemaMap["type"]; !hasType {
		if _, hasProps := schemaMap["properties"]; hasProps {
			schemaMap["type"] = "object"
		}
	}
	moveUnsupportedSchemaKeywords(schemaMap)
	normalizeOutputSchemaObjects(schemaMap)

	if rootType, _ := schemaMap["type"].(string); rootType == "object" {
		return schemaMap, false, nil
	}

	// 非 object 根 schema 需包装在单属性对象中以满足 Anthropic output_config.format 根类型约束，
	// 同时将根级 $defs / definitions 提升至包装根并重写内部相对引用路径。
	rewriteWrappedSchemaRefs(schemaMap)
	wrapped := map[string]any{
		"type": "object",
		"properties": map[string]any{
			wrappedOutputSchemaKey: schemaMap,
		},
		"required":             []string{wrappedOutputSchemaKey},
		"additionalProperties": false,
	}
	for _, defsKey := range []string{"$defs", "definitions"} {
		if defs, ok := schemaMap[defsKey]; ok {
			wrapped[defsKey] = defs
			delete(schemaMap, defsKey)
		}
	}
	return wrapped, true, nil
}

// moveUnsupportedSchemaKeywords 递归剥离 Anthropic output_config.format 拒绝的 JSON Schema 关键字，
// 并按字母序格式化为 "{k: v, ...}" 追加至对应节点的 description，使模型仍能看到这些约束提示：
//   - 无 anyOf 时将 oneOf 转换为 anyOf；已有 anyOf 时将 oneOf 移入 description；
//   - 非白名单 format、非 0/1 的 minItems、tuple 形式数组 items 一并剥离并移入 description；
//   - 含 $ref 的节点仅剥离拒绝键，不追加 description 提示；
//   - 仅在真正承载子 schema 的结构位置递归，避免误伤 properties / $defs / definitions 的属性名，
//     以及 enum / const / default 中的字面量值。
func moveUnsupportedSchemaKeywords(schema map[string]any) {
	if schema == nil {
		return
	}
	if oneOf, ok := schema["oneOf"]; ok {
		if _, hasAnyOf := schema["anyOf"]; !hasAnyOf {
			schema["anyOf"] = oneOf
			delete(schema, "oneOf")
		}
	}

	moved := map[string]any{}
	for k, v := range schema {
		if !supportedOutputSchemaKeywords[k] {
			moved[k] = v
			delete(schema, k)
		}
	}
	if v, ok := schema["format"]; ok {
		if f, ok := v.(string); !ok || !supportedOutputSchemaFormats[f] {
			moved["format"] = v
			delete(schema, "format")
		}
	}
	if v, ok := schema["minItems"]; ok {
		if !isSupportedMinItems(v) {
			moved["minItems"] = v
			delete(schema, "minItems")
		}
	}
	if v, ok := schema["items"].([]any); ok {
		moved["items"] = v
		delete(schema, "items")
	}

	// 仅在真正存放子 schema 的位置递归，切勿把属性名或字面量值当成 schema 节点处理。
	for _, k := range []string{"properties", "$defs", "definitions"} {
		named, _ := schema[k].(map[string]any)
		for _, sub := range named {
			if s, ok := sub.(map[string]any); ok {
				moveUnsupportedSchemaKeywords(s)
			}
		}
	}
	for _, k := range []string{"items", "additionalProperties", "anyOf", "allOf"} {
		switch v := schema[k].(type) {
		case map[string]any:
			moveUnsupportedSchemaKeywords(v)
		case []any:
			for _, elem := range v {
				if s, ok := elem.(map[string]any); ok {
					moveUnsupportedSchemaKeywords(s)
				}
			}
		}
	}

	if _, isRef := schema["$ref"]; len(moved) == 0 || isRef {
		return
	}
	parts := make([]string, 0, len(moved))
	for _, k := range slices.Sorted(maps.Keys(moved)) {
		parts = append(parts, k+": "+formatSchemaKeywordValue(moved[k]))
	}
	note := "{" + strings.Join(parts, ", ") + "}"
	if desc, _ := schema["description"].(string); desc != "" {
		note = desc + "\n\n" + note
	}
	schema["description"] = note
}

// isSupportedMinItems 判断 minItems 值是否为 Anthropic 允许的 0 或 1。
func isSupportedMinItems(v any) bool {
	switch n := v.(type) {
	case float64:
		return n == 0 || n == 1
	case int:
		return n == 0 || n == 1
	case int64:
		return n == 0 || n == 1
	default:
		return false
	}
}

// formatSchemaKeywordValue 将被剥离关键字的值渲染为追加进 description 的可读文本：
// 字符串原样输出，其余类型按标准紧凑 JSON 序列化（map 按键排序，输出稳定）。
func formatSchemaKeywordValue(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// normalizeOutputSchemaObjects 递归为所有 object 子 schema（含 ["object", "null"] 联合类型）
// 补齐缺失的 properties: {} 与 additionalProperties: false，满足 Anthropic 结构化输出校验要求。
// 仅在真正存放子 schema 的结构位置递归，不改写 enum / const / default 中的字面量对象。
func normalizeOutputSchemaObjects(schema map[string]any) {
	if schema == nil {
		return
	}
	if _, hasType := schema["type"]; !hasType {
		if _, hasProps := schema["properties"]; hasProps {
			_, hasRef := schema["$ref"]
			_, hasAnyOf := schema["anyOf"]
			_, hasAllOf := schema["allOf"]
			if !hasRef && !hasAnyOf && !hasAllOf {
				schema["type"] = "object"
			}
		}
	}
	if common.IsObjectType(schema["type"]) {
		if _, ok := schema["properties"]; !ok {
			schema["properties"] = map[string]any{}
		}
		if _, ok := schema["additionalProperties"]; !ok {
			schema["additionalProperties"] = false
		}
	}

	for _, k := range []string{"properties", "$defs", "definitions"} {
		named, _ := schema[k].(map[string]any)
		for _, sub := range named {
			if s, ok := sub.(map[string]any); ok {
				normalizeOutputSchemaObjects(s)
			}
		}
	}
	for _, k := range []string{"items", "additionalProperties", "anyOf", "allOf"} {
		switch v := schema[k].(type) {
		case map[string]any:
			normalizeOutputSchemaObjects(v)
		case []any:
			for _, elem := range v {
				if s, ok := elem.(map[string]any); ok {
					normalizeOutputSchemaObjects(s)
				}
			}
		}
	}
}

// rewriteWrappedSchemaRefs 在将非 object 根 schema 包装进 properties.result 之前，
// 重写指向原根路径的内部 $ref（已提升至包装根的 #/$defs 与 #/definitions 引用保持不变）。
func rewriteWrappedSchemaRefs(schema map[string]any) {
	if schema == nil {
		return
	}
	if ref, ok := schema["$ref"].(string); ok {
		switch {
		case ref == "#":
			schema["$ref"] = "#/properties/" + wrappedOutputSchemaKey
		case ref == "#/$defs" || strings.HasPrefix(ref, "#/$defs/") ||
			ref == "#/definitions" || strings.HasPrefix(ref, "#/definitions/"):
			// $defs 与 definitions 会被提升至包装根，引用无需重写。
		case strings.HasPrefix(ref, "#/"):
			schema["$ref"] = "#/properties/" + wrappedOutputSchemaKey + ref[1:]
		}
	}

	for _, k := range []string{"properties", "$defs", "definitions"} {
		named, _ := schema[k].(map[string]any)
		for _, sub := range named {
			if s, ok := sub.(map[string]any); ok {
				rewriteWrappedSchemaRefs(s)
			}
		}
	}
	for _, k := range []string{"items", "additionalProperties", "anyOf", "allOf"} {
		switch v := schema[k].(type) {
		case map[string]any:
			rewriteWrappedSchemaRefs(v)
		case []any:
			for _, elem := range v {
				if s, ok := elem.(map[string]any); ok {
					rewriteWrappedSchemaRefs(s)
				}
			}
		}
	}
}

// unwrapOutputSchemaText 将被包装的非 object 结构化输出 {"result": <value>} 拆包还原为 <value> 原文；
// 若文本并非单键 result 包装对象，则原样返回避免丢失模型内容。
func unwrapOutputSchemaText(text string) string {
	var wrapper map[string]json.RawMessage
	if err := json.Unmarshal([]byte(text), &wrapper); err != nil {
		return text
	}
	raw, ok := wrapper[wrappedOutputSchemaKey]
	if !ok || len(wrapper) != 1 {
		return text
	}
	return string(bytes.TrimSpace(raw))
}
