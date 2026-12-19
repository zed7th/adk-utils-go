// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package common

import (
	"encoding/json"
	"fmt"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strings"

	"google.golang.org/genai"
)

// HTTPOptions 承载各适配器共用的 HTTP 传输层覆写配置（如复用连接池的共享 Client、自定义请求头）。
type HTTPOptions struct {
	Client  *http.Client
	Headers http.Header
}

// IsLoopbackHTTP 判断给定 URL 是否为指向本机回环地址（localhost / 127.0.0.1 / ::1）的明文 http 端点。
func IsLoopbackHTTP(rawURL string) bool {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u.Scheme != "http" || u.Opaque != "" {
		return false
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// ShouldAllowLoopbackHTTP 判断在 openai-go/v4 强制 HTTPS 约束下，是否应自动附加 WithUnsafeAllowHTTP：
// 仅当 BaseURL 为本机回环明文 http 且未注入自定义非标准 Transport（如测试用 mock RoundTripper）时放行，
// 避免本地开发、Ollama 或共享标准 *http.Client 的 httptest 测试被 HTTPS 校验拦截。
func ShouldAllowLoopbackHTTP(baseURL string, client *http.Client) bool {
	if !IsLoopbackHTTP(baseURL) {
		return false
	}
	if client == nil || client.Transport == nil {
		return true
	}
	_, isStdTransport := client.Transport.(*http.Transport)
	return isStdTransport
}

// NormalizeMIMEType 剥离 MIME 字符串中的附加参数（如 "image/png; charset=utf-8" -> "image/png"）；
// 格式非法时原样返回，以便下游报错信息保留调用方原文。
func NormalizeMIMEType(mimeType string) string {
	mediaType, _, err := mime.ParseMediaType(mimeType)
	if err != nil {
		return mimeType
	}
	return mediaType
}

// ExtractText 提取 genai.Content 中的所有非空文本段并以换行拼接；安全跳过 nil Content 或 nil Part。
func ExtractText(content *genai.Content) string {
	if content == nil {
		return ""
	}
	var texts []string
	for _, part := range content.Parts {
		if part != nil && part.Text != "" {
			texts = append(texts, part.Text)
		}
	}
	return JoinTexts(texts)
}

// JoinTexts 使用换行符拼接多段文本。
func JoinTexts(texts []string) string {
	return strings.Join(texts, "\n")
}

// DeepCopySchema 通过 JSON 往返将任意 schema 表示（*jsonschema.Schema、*genai.Schema、map 等）
// 深拷贝为独立的 map[string]any，保证后续类型小写化或规范化不会就地修改调用方的共享声明（D2 约束）。
func DeepCopySchema(params any) map[string]any {
	if params == nil {
		return nil
	}
	jsonBytes, err := json.Marshal(params)
	if err != nil {
		return nil
	}
	var m map[string]any
	if err := json.Unmarshal(jsonBytes, &m); err != nil {
		return nil
	}
	return m
}

// IsObjectType 判断 JSON Schema 的 type 字段值是否表示 object 类型，
// 同时兼容纯字符串 "object" 与 JSON Schema 2020-12 联合类型数组（[]any / []string）。
func IsObjectType(t any) bool {
	switch tv := t.(type) {
	case string:
		return tv == "object"
	case []any:
		for _, item := range tv {
			if s, ok := item.(string); ok && s == "object" {
				return true
			}
		}
	case []string:
		for _, s := range tv {
			if s == "object" {
				return true
			}
		}
	}
	return false
}

// LowercaseSchemaTypes 递归将 JSON Schema map 中的所有 "type" 关键字标准化为小写
// （同时支持字符串 "STRING" 与联合数组 []any / []string，如 ["STRING", "NULL"]）。
// 仅在真正承载子 schema 的结构位置递归，避免误伤名为 "type" 的属性定义或 enum / const / default / examples 的字面量值。
func LowercaseSchemaTypes(m map[string]any) {
	if m == nil {
		return
	}
	if t, ok := m["type"]; ok {
		switch tv := t.(type) {
		case string:
			m["type"] = strings.ToLower(tv)
		case []any:
			for i, item := range tv {
				if s, ok := item.(string); ok {
					tv[i] = strings.ToLower(s)
				}
			}
		case []string:
			for i, s := range tv {
				tv[i] = strings.ToLower(s)
			}
		}
	}
	// 具名子 schema 映射：键为属性名或定义名，值为子 schema。
	for _, k := range []string{"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"} {
		named, _ := m[k].(map[string]any)
		for _, sub := range named {
			if s, ok := sub.(map[string]any); ok {
				LowercaseSchemaTypes(s)
			}
		}
	}
	// 直接承载单个子 schema 或子 schema 数组的关键字。
	for _, k := range []string{
		"items", "additionalProperties", "additionalItems", "prefixItems",
		"contains", "propertyNames", "unevaluatedProperties", "unevaluatedItems",
		"anyOf", "oneOf", "allOf", "not", "if", "then", "else",
	} {
		switch v := m[k].(type) {
		case map[string]any:
			LowercaseSchemaTypes(v)
		case []any:
			for _, item := range v {
				if itemMap, ok := item.(map[string]any); ok {
					LowercaseSchemaTypes(itemMap)
				}
			}
		}
	}
}

// ConvertGenAISchema 将 *genai.Schema 递归转换为标准 JSON Schema map。
func ConvertGenAISchema(schema *genai.Schema) (map[string]any, error) {
	if schema == nil {
		return map[string]any{"type": "object", "properties": map[string]any{}}, nil
	}

	result := make(map[string]any)

	if schema.Type != genai.TypeUnspecified {
		result["type"] = SchemaTypeToString(schema.Type)
	}
	if schema.Description != "" {
		result["description"] = schema.Description
	}
	if schema.Format != "" {
		result["format"] = schema.Format
	}
	if schema.Nullable != nil && *schema.Nullable {
		result["nullable"] = true
	}
	if len(schema.Required) > 0 {
		result["required"] = schema.Required
	}
	if len(schema.Enum) > 0 {
		result["enum"] = schema.Enum
	}
	if len(schema.Properties) > 0 {
		props := make(map[string]any, len(schema.Properties))
		for name, propSchema := range schema.Properties {
			converted, err := ConvertGenAISchema(propSchema)
			if err != nil {
				return nil, err
			}
			props[name] = converted
		}
		result["properties"] = props
	}
	if schema.Items != nil {
		items, err := ConvertGenAISchema(schema.Items)
		if err != nil {
			return nil, err
		}
		result["items"] = items
	}
	if len(schema.AnyOf) > 0 {
		branches := make([]any, 0, len(schema.AnyOf))
		for _, b := range schema.AnyOf {
			converted, err := ConvertGenAISchema(b)
			if err != nil {
				return nil, err
			}
			branches = append(branches, converted)
		}
		result["anyOf"] = branches
	}

	return result, nil
}

// SchemaTypeToString 将 genai.Type 映射为标准 JSON Schema 类型名。
func SchemaTypeToString(t genai.Type) string {
	switch t {
	case genai.TypeString:
		return "string"
	case genai.TypeNumber:
		return "number"
	case genai.TypeInteger:
		return "integer"
	case genai.TypeBoolean:
		return "boolean"
	case genai.TypeArray:
		return "array"
	case genai.TypeObject:
		return "object"
	default:
		return "string"
	}
}

// ParseToolArgs 严格解析工具调用参数 JSON 字符串：空串与字面量 "null" 均归一为非 nil 空 map，
// 格式非法时返回错误（防止带副作用工具在参数截断时被静默当成无参执行）。
func ParseToolArgs(raw string) (map[string]any, error) {
	if raw == "" {
		return map[string]any{}, nil
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		return nil, fmt.Errorf("malformed function call arguments %q: %w", raw, err)
	}
	if args == nil {
		return map[string]any{}, nil
	}
	return args, nil
}

// ParseToolArgsLenient 宽松解析工具调用参数 JSON 字符串：空串、字面量 "null" 或解析失败
// 均返回非 nil 空 map，避免向会话历史写入 nil Args。
func ParseToolArgsLenient(raw string) map[string]any {
	args, err := ParseToolArgs(raw)
	if err != nil {
		return map[string]any{}
	}
	return args
}
