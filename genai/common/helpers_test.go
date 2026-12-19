// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package common

import (
	"net/http"
	"testing"

	"google.golang.org/genai"
)

type stubRoundTripper struct{}

func (stubRoundTripper) RoundTrip(*http.Request) (*http.Response, error) { return nil, nil }

func TestIsLoopbackHTTP(t *testing.T) {
	cases := []struct {
		raw  string
		want bool
	}{
		{"http://localhost:11434/v1", true},
		{"http://LOCALHOST:8080/v1", true},
		{"http://127.0.0.1:8080/v1", true},
		{"http://[::1]:8080/v1", true},
		{"https://localhost:8080/v1", false},
		{"https://api.openai.com/v1", false},
		{"http://api.openai.com/v1", false},
		{"http://10.0.0.1:8080/v1", false},
		{"", false},
	}
	for _, tc := range cases {
		if got := IsLoopbackHTTP(tc.raw); got != tc.want {
			t.Errorf("IsLoopbackHTTP(%q) = %v, want %v", tc.raw, got, tc.want)
		}
	}
}

func TestShouldAllowLoopbackHTTP(t *testing.T) {
	if !ShouldAllowLoopbackHTTP("http://127.0.0.1:1234/v1", nil) {
		t.Fatal("nil client + loopback http 应放行")
	}
	if !ShouldAllowLoopbackHTTP("http://127.0.0.1:1234/v1", &http.Client{Transport: &http.Transport{}}) {
		t.Fatal("标准 *http.Transport + loopback http 应放行")
	}
	if ShouldAllowLoopbackHTTP("http://127.0.0.1:1234/v1", &http.Client{Transport: stubRoundTripper{}}) {
		t.Fatal("自定义 mock RoundTripper 不应被 WithUnsafeAllowHTTP 绕过")
	}
	if ShouldAllowLoopbackHTTP("https://127.0.0.1:1234/v1", nil) {
		t.Fatal("https 无需放行 loopback http")
	}
}

func TestDeepCopySchemaDoesNotMutateSource(t *testing.T) {
	src := map[string]any{
		"type": "OBJECT",
		"properties": map[string]any{
			"tags": map[string]any{"type": []any{"ARRAY", "NULL"}},
		},
	}
	copied := DeepCopySchema(src)
	LowercaseSchemaTypes(copied)

	if src["type"] != "OBJECT" {
		t.Fatalf("源 schema 被就地修改: %v", src["type"])
	}
	if copied["type"] != "object" {
		t.Fatalf("拷贝后 type 未转小写: %v", copied["type"])
	}
	props := copied["properties"].(map[string]any)
	tagsType := props["tags"].(map[string]any)["type"].([]any)
	if tagsType[0] != "array" || tagsType[1] != "null" {
		t.Fatalf("联合类型未转小写: %v", tagsType)
	}
}

func TestIsObjectType(t *testing.T) {
	cases := []struct {
		name string
		in   any
		want bool
	}{
		{"纯 object 字符串", "object", true},
		{"纯 string 字符串", "string", false},
		{"any 联合数组含 object", []any{"null", "object"}, true},
		{"any 联合数组不含 object", []any{"string", "null"}, false},
		{"string 联合数组含 object", []string{"object", "null"}, true},
		{"string 联合数组不含 object", []string{"integer", "null"}, false},
		{"nil 值", nil, false},
		{"含非字符串元素的 any 数组", []any{123, "object"}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsObjectType(tc.in); got != tc.want {
				t.Errorf("IsObjectType(%#v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

func TestLowercaseSchemaTypes_PropertyNameAndLiterals(t *testing.T) {
	schema := map[string]any{
		"type": []string{"OBJECT", "NULL"},
		"properties": map[string]any{
			"type": map[string]any{"type": "STRING"},
			"meta": map[string]any{
				"type":    "OBJECT",
				"default": map[string]any{"type": "KEEP_UPPER"},
				"const":   map[string]any{"type": "KEEP_CONST"},
				"enum":    []any{map[string]any{"type": "KEEP_ENUM"}},
			},
		},
		"$defs": map[string]any{
			"Item": map[string]any{"type": []any{"INTEGER", "NULL"}},
		},
	}

	LowercaseSchemaTypes(schema)

	rootType := schema["type"].([]string)
	if rootType[0] != "object" || rootType[1] != "null" {
		t.Fatalf("根联合 []string 类型未转小写: %#v", rootType)
	}
	props := schema["properties"].(map[string]any)
	typeProp := props["type"].(map[string]any)
	if typeProp["type"] != "string" {
		t.Fatalf("名为 type 的属性内部 type 未转小写: %#v", typeProp)
	}
	metaProp := props["meta"].(map[string]any)
	if metaProp["type"] != "object" {
		t.Fatalf("meta.type 未转小写: %#v", metaProp)
	}
	if def := metaProp["default"].(map[string]any); def["type"] != "KEEP_UPPER" {
		t.Fatalf("default 字面量被误改: %#v", def)
	}
	if c := metaProp["const"].(map[string]any); c["type"] != "KEEP_CONST" {
		t.Fatalf("const 字面量被误改: %#v", c)
	}
	if enumItem := metaProp["enum"].([]any)[0].(map[string]any); enumItem["type"] != "KEEP_ENUM" {
		t.Fatalf("enum 字面量被误改: %#v", enumItem)
	}
	defItem := schema["$defs"].(map[string]any)["Item"].(map[string]any)["type"].([]any)
	if defItem[0] != "integer" || defItem[1] != "null" {
		t.Fatalf("$defs 联合类型未转小写: %#v", defItem)
	}
}

func TestParseToolArgs(t *testing.T) {
	for _, raw := range []string{"", "null", "{}"} {
		got, err := ParseToolArgs(raw)
		if err != nil {
			t.Fatalf("ParseToolArgs(%q) unexpected error: %v", raw, err)
		}
		if got == nil || len(got) != 0 {
			t.Fatalf("ParseToolArgs(%q) = %#v, want non-nil empty map", raw, got)
		}
	}
	if _, err := ParseToolArgs("{broken"); err == nil {
		t.Fatal("ParseToolArgs 应对非法 JSON 返回错误")
	}
	if got := ParseToolArgsLenient("{broken"); got == nil || len(got) != 0 {
		t.Fatalf("ParseToolArgsLenient 非法 JSON 应返回非 nil 空 map，got %#v", got)
	}
}

func TestExtractTextSkipsNilParts(t *testing.T) {
	if got := ExtractText(nil); got != "" {
		t.Fatalf("nil content 应返回空串，got %q", got)
	}
	c := &genai.Content{Parts: []*genai.Part{nil, {Text: "a"}, {Text: ""}, {Text: "b"}}}
	if got := ExtractText(c); got != "a\nb" {
		t.Fatalf("ExtractText = %q, want %q", got, "a\nb")
	}
}
