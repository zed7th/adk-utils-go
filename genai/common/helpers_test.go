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
