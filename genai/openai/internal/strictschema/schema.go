// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

// Package strictschema 提供 OpenAI Chat Completions 与 Responses API 共享的
// strict JSON Schema 判定与规范化实现（对齐 OpenAI Structured Outputs / strict tools 约束
// 以及 google/adk-go PR #2977 对 nullable object 联合类型的支持）。
package strictschema

import (
	"sort"
	"strings"

	"github.com/zed7th/adk-utils-go/genai/common"
)

// unsupportedStrictKeywords 是 OpenAI strict 子集明确拒绝且无法无损改写的 JSON Schema 关键字。
// 任意节点包含这些关键字时，整个 schema 降级为 strict=false 原样下发。
// 注意：oneOf 不在此列，因为规范化阶段会将其改写为 anyOf。
var unsupportedStrictKeywords = []string{
	"allOf", "not", "if", "then", "else",
	"dependentRequired", "dependentSchemas", "patternProperties",
	"propertyNames", "prefixItems", "contains", "unevaluatedProperties",
	"minLength", "maxLength",
}

// ConvertToStrictFunctionParams 将任意 schema 表示深拷贝后规范化为满足 OpenAI strict 模式的 map。
// 入参为 nil 时返回合法的空对象 strict schema；绝不修改调用方原始 schema（D2）。
func ConvertToStrictFunctionParams(params any) map[string]any {
	if params == nil {
		return map[string]any{
			"type":                 "object",
			"properties":           map[string]any{},
			"required":             []any{},
			"additionalProperties": false,
		}
	}

	m := common.DeepCopySchema(params)
	if m == nil {
		return nil
	}

	common.LowercaseSchemaTypes(m)
	NormalizeStrictSchema(m)
	return m
}

// ConvertFunctionParams 对 schema 做深拷贝、类型小写化、根级 $ref 内联，并判断是否适配
// OpenAI strict 子集：适配时执行规范化并返回 strict=true，否则保留原语义返回 strict=false。
func ConvertFunctionParams(params any) (map[string]any, bool) {
	if params == nil {
		return ConvertToStrictFunctionParams(nil), true
	}
	m := common.DeepCopySchema(params)
	if m == nil {
		return nil, false
	}
	common.LowercaseSchemaTypes(m)
	m = inlineRootRef(m)
	// strict 模式要求根必须是纯 object，不能是数组、原始类型、$ref 或根级 anyOf / oneOf 联合。
	if !IsObjectSchema(m) {
		return m, false
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if _, ok := m[key]; ok {
			return m, false
		}
	}
	if !fitsStrictSubset(m) {
		return m, false
	}
	NormalizeStrictSchema(m)
	return m, true
}

// inlineRootRef 展开 Go schema 生成器常见的根级 {"$ref": "#/$defs/X", "$defs": {...}} 结构，
// 使根成为可直接应用 strict 规范化的对象定义；若根含额外兄弟字段或引用不可解析则原样返回。
func inlineRootRef(m map[string]any) map[string]any {
	ref, ok := m["$ref"].(string)
	if !ok {
		return m
	}
	for key := range m {
		if key != "$ref" && key != "$defs" {
			return m
		}
	}
	name, found := strings.CutPrefix(ref, "#/$defs/")
	if !found || strings.Contains(name, "/") {
		return m
	}
	defs, _ := m["$defs"].(map[string]any)
	target, ok := defs[name].(map[string]any)
	if !ok {
		return m
	}
	if _, hasOwnDefs := target["$defs"]; hasOwnDefs {
		return m
	}
	// 深拷贝目标定义，避免根节点与 $defs 中的原定义共享嵌套 map。
	root := common.DeepCopySchema(target)
	if root == nil {
		return m
	}
	root["$defs"] = defs
	return root
}

// fitsStrictSubset 判断 schema 是否能无损转换为 OpenAI strict 子集。
func fitsStrictSubset(schema map[string]any) bool {
	for _, key := range unsupportedStrictKeywords {
		if _, ok := schema[key]; ok {
			return false
		}
	}

	if ap, ok := schema["additionalProperties"]; ok && ap != false {
		return false
	}

	// $ref 与 anyOf / oneOf 同级属于交集语义，strict 子集无法无损表达，需降级为非 strict。
	if _, ok := schema["$ref"]; ok {
		for _, key := range []string{"anyOf", "oneOf"} {
			if _, exists := schema[key]; exists {
				return false
			}
		}
	}

	if isArraySchema(schema) {
		if _, ok := schema["items"]; !ok {
			return false
		}
	}

	if !hasDerivableType(schema) {
		return false
	}

	if props, ok := schema["properties"].(map[string]any); ok {
		for _, prop := range props {
			if propMap, ok := prop.(map[string]any); ok && !fitsStrictSubset(propMap) {
				return false
			}
		}
	}
	if items, ok := schema["items"].(map[string]any); ok && !fitsStrictSubset(items) {
		return false
	}
	if defs, ok := schema["$defs"].(map[string]any); ok {
		for _, def := range defs {
			if defMap, ok := def.(map[string]any); ok && !fitsStrictSubset(defMap) {
				return false
			}
		}
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		branches, _ := schema[key].([]any)
		for _, branch := range branches {
			if branchMap, ok := branch.(map[string]any); ok && !fitsStrictSubset(branchMap) {
				return false
			}
		}
	}
	return true
}

// hasDerivableType 判断节点是否已声明 type 或可在 strict 规范化中明确推导 type。
func hasDerivableType(schema map[string]any) bool {
	if _, ok := schema["type"]; ok {
		return true
	}
	if _, ok := schema["$ref"]; ok {
		return true
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if _, ok := schema[key]; ok {
			return true
		}
	}
	if IsObjectSchema(schema) {
		return true
	}
	if _, ok := schema["items"]; ok {
		return true
	}
	if v, ok := schema["const"]; ok {
		return literalType(v) != ""
	}
	if vals, ok := schema["enum"].([]any); ok && len(vals) > 0 {
		t := literalType(vals[0])
		if t == "" {
			return false
		}
		for _, v := range vals[1:] {
			if literalType(v) != t {
				return false
			}
		}
		return true
	}
	return false
}

// isArraySchema 判断节点 type 是否包含 "array"（支持 string、[]any 与 []string）。
func isArraySchema(schema map[string]any) bool {
	switch t := schema["type"].(type) {
	case string:
		return t == "array"
	case []any:
		for _, v := range t {
			if s, ok := v.(string); ok && s == "array" {
				return true
			}
		}
	case []string:
		for _, s := range t {
			if s == "array" {
				return true
			}
		}
	}
	return false
}

// NormalizeStrictSchema 递归将 JSON Schema 规范化为满足 OpenAI strict 模式的形态：
// 对每一个 object 节点（无论 type 是 "object"，还是 []any / []string 联合数组如 ["object", "null"]，
// 或隐式包含 properties）统一：
//   - 补齐缺失的 properties: {}；
//   - 设置 additionalProperties: false；
//   - 将所有 properties 键按字母序写入 required（保证序列化字节稳定以命中 Prompt Cache）；
//   - 将原本不在 required 中的可选属性扩展为可空类型。
func NormalizeStrictSchema(schema map[string]any) {
	if schema == nil {
		return
	}

	// 先递归子 schema，确保嵌套对象在父节点将其标记为可空之前即完成自身的 strict 规范化。
	if props, ok := schema["properties"].(map[string]any); ok {
		for _, prop := range props {
			if propMap, ok := prop.(map[string]any); ok {
				NormalizeStrictSchema(propMap)
			}
		}
	}
	if items, ok := schema["items"].(map[string]any); ok {
		NormalizeStrictSchema(items)
	}
	ensureTypeForLiteral(schema)
	if _, ok := schema["type"]; !ok {
		if _, hasItems := schema["items"]; hasItems {
			schema["type"] = "array"
		}
	}
	if defs, ok := schema["$defs"].(map[string]any); ok {
		for _, def := range defs {
			if defMap, ok := def.(map[string]any); ok {
				NormalizeStrictSchema(defMap)
			}
		}
	}

	// strict 子集不接受 oneOf，将其重命名为 anyOf；若已有 anyOf 则删除 oneOf。
	if branches, ok := schema["oneOf"].([]any); ok {
		if _, exists := schema["anyOf"]; !exists {
			schema["anyOf"] = branches
		}
		delete(schema, "oneOf")
	}

	// strict 校验器拒绝 $ref 携带兄弟字段，将 $ref 提升至单分支 anyOf 以保留兄弟注解。
	if ref, ok := schema["$ref"]; ok && len(schema) > 1 {
		if _, exists := schema["anyOf"]; !exists {
			delete(schema, "$ref")
			schema["anyOf"] = []any{map[string]any{"$ref": ref}}
		}
	}

	if branches, ok := schema["anyOf"].([]any); ok {
		for _, branch := range branches {
			if branchMap, ok := branch.(map[string]any); ok {
				NormalizeStrictSchema(branchMap)
			}
		}
	}

	// OpenAPI 风格 nullable 关键字会被 strict 校验器拒绝，需转换为标准 null 类型联合。
	if v, ok := schema["nullable"]; ok {
		if b, _ := v.(bool); b {
			makeNullable(schema)
		}
		delete(schema, "nullable")
	}

	if !IsObjectSchema(schema) {
		return
	}

	if _, ok := schema["type"]; !ok {
		schema["type"] = "object"
	}

	if _, hasProps := schema["properties"]; !hasProps {
		schema["properties"] = map[string]any{}
	}
	schema["additionalProperties"] = false

	props, _ := schema["properties"].(map[string]any)
	existing := toStringSet(schema["required"])
	allKeys := make([]any, 0, len(props))
	for key := range props {
		allKeys = append(allKeys, key)
		if !existing[key] {
			makeNullable(props[key])
		}
	}
	// 按字母序排序 required，避免 map 随机遍历顺序抖动破坏 OpenAI Prompt Cache 前缀。
	sort.Slice(allKeys, func(i, j int) bool {
		return allKeys[i].(string) < allKeys[j].(string)
	})
	schema["required"] = allKeys
}

// IsObjectSchema 判断节点是否为对象 schema（显式 type 含 "object" 或带有 properties 字段）。
func IsObjectSchema(schema map[string]any) bool {
	if IsObjectType(schema) {
		return true
	}
	_, hasProps := schema["properties"]
	return hasProps
}

// IsObjectType 判断节点的 type 字段是否为 "object" 或包含 "object" 的联合数组（[]any / []string）。
func IsObjectType(schema map[string]any) bool {
	return common.IsObjectType(schema["type"])
}

// ensureTypeForLiteral 为裸 const 或同类型 enum 节点补齐推导出的 type 关键字。
func ensureTypeForLiteral(schema map[string]any) {
	if _, ok := schema["type"]; ok {
		return
	}
	if v, ok := schema["const"]; ok {
		if t := literalType(v); t != "" {
			schema["type"] = t
		}
		return
	}
	if vals, ok := schema["enum"].([]any); ok && len(vals) > 0 {
		t := literalType(vals[0])
		for _, v := range vals[1:] {
			if literalType(v) != t {
				return
			}
		}
		if t != "" {
			schema["type"] = t
		}
	}
}

// literalType 将解码后的 JSON 字面量映射为对应的 JSON Schema 类型名。
func literalType(v any) string {
	switch v.(type) {
	case string:
		return "string"
	case bool:
		return "boolean"
	case float64:
		return "number"
	default:
		return ""
	}
}

// makeNullable 将可选属性扩展为允许 null 值的合法 strict 形态。
func makeNullable(prop any) {
	propMap, ok := prop.(map[string]any)
	if !ok {
		return
	}
	if ref, ok := propMap["$ref"]; ok {
		delete(propMap, "$ref")
		propMap["anyOf"] = []any{
			map[string]any{"$ref": ref},
			map[string]any{"type": "null"},
		}
		return
	}
	if c, ok := propMap["const"]; ok {
		branch := map[string]any{"const": c}
		if t, ok := propMap["type"]; ok {
			branch["type"] = t
		}
		delete(propMap, "const")
		delete(propMap, "type")
		propMap["anyOf"] = []any{branch, map[string]any{"type": "null"}}
		return
	}
	if values, ok := propMap["enum"].([]any); ok {
		hasNull := false
		for _, v := range values {
			if v == nil {
				hasNull = true
				break
			}
		}
		if !hasNull {
			propMap["enum"] = append(values, nil)
		}
	}
	switch t := propMap["type"].(type) {
	case string:
		if t == "null" {
			return
		}
		propMap["type"] = []any{t, "null"}
	case []any:
		for _, v := range t {
			if v == "null" {
				return
			}
		}
		propMap["type"] = append(t, "null")
	case []string:
		for _, s := range t {
			if s == "null" {
				return
			}
		}
		out := make([]any, len(t)+1)
		for i, s := range t {
			out[i] = s
		}
		out[len(t)] = "null"
		propMap["type"] = out
	default:
		if branches, ok := propMap["anyOf"].([]any); ok {
			for _, b := range branches {
				if bm, ok := b.(map[string]any); ok && bm["type"] == "null" {
					return
				}
			}
			propMap["anyOf"] = append(branches, map[string]any{"type": "null"})
		}
	}
}

// toStringSet 将 required 字段（[]string 或 []any）转为集合。
func toStringSet(v any) map[string]bool {
	set := map[string]bool{}
	switch r := v.(type) {
	case []string:
		for _, s := range r {
			set[s] = true
		}
	case []any:
		for _, item := range r {
			if s, ok := item.(string); ok {
				set[s] = true
			}
		}
	}
	return set
}
