// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"testing"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// repairMessageHistory enforces Anthropic's invariant that every tool_use must
// be immediately followed by a user message containing a tool_result with the
// matching ID. Conversations replayed from session storage often violate this
// (e.g. when a tool call was made but the agent crashed before recording the
// result), and Anthropic rejects the entire request with a 400 if we don't
// scrub the orphans before sending. The function should:
//   - never alter messages that don't carry tool_use
//   - drop tool_use blocks whose IDs aren't present in the next user message
//   - drop the whole assistant message if scrubbing leaves it empty
//   - keep the message when at least one tool_use survives or other content
//     (e.g. text) was present alongside the orphans
func TestRepairMessageHistory(t *testing.T) {
	textBlock := func(s string) anthropic.ContentBlockParamUnion {
		return anthropic.NewTextBlock(s)
	}
	toolUseBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{
			OfToolUse: &anthropic.ToolUseBlockParam{ID: id},
		}
	}
	toolResultBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{
			OfToolResult: &anthropic.ToolResultBlockParam{ToolUseID: id},
		}
	}

	cases := []struct {
		name           string
		messages       []anthropic.MessageParam
		wantLen        int
		wantSurviving  []string // tool_use IDs that must remain in the first message
		wantNotPresent []string // tool_use IDs that must NOT remain anywhere
	}{
		{
			name:     "empty input is returned untouched",
			messages: []anthropic.MessageParam{},
			wantLen:  0,
		},
		{
			name: "messages without tool_use are passed through verbatim",
			messages: []anthropic.MessageParam{
				anthropic.NewUserMessage(textBlock("hi")),
				anthropic.NewAssistantMessage(textBlock("hello")),
			},
			wantLen: 2,
		},
		{
			name: "tool_use without any following message is dropped entirely",
			messages: []anthropic.MessageParam{
				anthropic.NewAssistantMessage(toolUseBlock("orphan_1")),
			},
			wantLen:        0,
			wantNotPresent: []string{"orphan_1"},
		},
		{
			name: "tool_use with matching tool_result is preserved",
			messages: []anthropic.MessageParam{
				anthropic.NewAssistantMessage(toolUseBlock("matched")),
				anthropic.NewUserMessage(toolResultBlock("matched")),
			},
			wantLen:       2,
			wantSurviving: []string{"matched"},
		},
		{
			name: "mixed assistant message keeps text plus matched tool_use, drops orphan",
			messages: []anthropic.MessageParam{
				anthropic.NewAssistantMessage(
					toolUseBlock("matched"),
					toolUseBlock("orphan"),
					textBlock("ran the tool"),
				),
				anthropic.NewUserMessage(toolResultBlock("matched")),
			},
			wantLen:        2,
			wantSurviving:  []string{"matched"},
			wantNotPresent: []string{"orphan"},
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := repairMessageHistory(c.messages)

			if len(got) != c.wantLen {
				t.Fatalf("len = %d, want %d", len(got), c.wantLen)
			}

			if c.wantLen == 0 {
				return
			}

			survivingIDs := extractToolUseIDs(got[0])
			survivingSet := toSet(survivingIDs)

			for _, id := range c.wantSurviving {
				if !survivingSet[id] {
					t.Errorf("expected tool_use %q to survive, got %v", id, survivingIDs)
				}
			}
			for _, id := range c.wantNotPresent {
				if survivingSet[id] {
					t.Errorf("expected tool_use %q to be removed, got %v", id, survivingIDs)
				}
			}
		})
	}
}

func toSet(ss []string) map[string]bool {
	out := make(map[string]bool, len(ss))
	for _, s := range ss {
		out[s] = true
	}
	return out
}

// TestRepairMessageHistory_OrphanToolResultAndMerge 验证双向孤立 tool_result 清理与相邻同角色合并。
func TestRepairMessageHistory_OrphanToolResultAndMerge(t *testing.T) {
	textBlock := func(s string) anthropic.ContentBlockParamUnion { return anthropic.NewTextBlock(s) }
	toolUseBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{OfToolUse: &anthropic.ToolUseBlockParam{ID: id}}
	}
	toolResultBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{OfToolResult: &anthropic.ToolResultBlockParam{ToolUseID: id}}
	}

	t.Run("drops orphan tool_result with no preceding assistant", func(t *testing.T) {
		got := repairMessageHistory([]anthropic.MessageParam{
			anthropic.NewUserMessage(toolResultBlock("orphan")),
		})
		if len(got) != 0 {
			t.Fatalf("len = %d, want 0", len(got))
		}
	})

	t.Run("drops orphan tool_result while keeping user text", func(t *testing.T) {
		got := repairMessageHistory([]anthropic.MessageParam{
			anthropic.NewAssistantMessage(toolUseBlock("ok")),
			anthropic.NewUserMessage(
				toolResultBlock("ok"),
				toolResultBlock("stale"),
				textBlock("next"),
			),
		})
		if len(got) != 2 {
			t.Fatalf("len = %d, want 2", len(got))
		}
		ids := extractToolResultIDs(got[1])
		if len(ids) != 1 || ids[0] != "ok" {
			t.Fatalf("surviving tool_result IDs = %v, want [ok]", ids)
		}
		blocks := messageBlocks(got[1])
		if len(blocks) != 2 || blocks[1].OfText.Text != "next" {
			t.Fatalf("unexpected user content blocks: %#v", blocks)
		}
	})

	t.Run("merges adjacent user messages after dropping orphan assistant turn", func(t *testing.T) {
		got := repairMessageHistory([]anthropic.MessageParam{
			anthropic.NewUserMessage(textBlock("first")),
			anthropic.NewAssistantMessage(toolUseBlock("orphan")),
			anthropic.NewUserMessage(textBlock("second")),
		})
		if len(got) != 1 {
			t.Fatalf("len = %d, want 1 merged user message", len(got))
		}
		blocks := messageBlocks(got[0])
		if messageRole(got[0]) != roleUser || len(blocks) != 2 {
			t.Fatalf("unexpected merged message: %#v", got[0])
		}
		if blocks[0].OfText.Text != "first" || blocks[1].OfText.Text != "second" {
			t.Fatalf("merged texts = [%q, %q], want [first, second]", blocks[0].OfText.Text, blocks[1].OfText.Text)
		}
	})
}

// TestMergeAdjacentSameRole_AssistantThinking 验证相邻 assistant 消息合并时的思考块处理：
// 后段自带思考块时剥离前段 thinking / redacted_thinking 并将最新思考块置顶，
// 后段无思考块（如仅含 tool_use）时保留前段最新思考块以避免工具调用回合缺少思考块触发 400。
func TestMergeAdjacentSameRole_AssistantThinking(t *testing.T) {
	thinkingBlock := func(text, sig string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{
			OfThinking: &anthropic.ThinkingBlockParam{Thinking: text, Signature: sig},
		}
	}
	redactedBlock := func(data string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{
			OfRedactedThinking: &anthropic.RedactedThinkingBlockParam{Data: data},
		}
	}
	textBlock := func(s string) anthropic.ContentBlockParamUnion { return anthropic.NewTextBlock(s) }
	toolUseBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{OfToolUse: &anthropic.ToolUseBlockParam{ID: id, Name: "calc"}}
	}
	toolResultBlock := func(id string) anthropic.ContentBlockParamUnion {
		return anthropic.ContentBlockParamUnion{OfToolResult: &anthropic.ToolResultBlockParam{ToolUseID: id}}
	}

	t.Run("strips earlier redacted thinking when later assistant has redacted thinking", func(t *testing.T) {
		got := mergeAdjacentSameRole([]anthropic.MessageParam{
			anthropic.NewAssistantMessage(redactedBlock("sig_first")),
			anthropic.NewAssistantMessage(redactedBlock("sig_second")),
		})
		if len(got) != 1 {
			t.Fatalf("len = %d, want 1", len(got))
		}
		blocks := messageBlocks(got[0])
		if len(blocks) != 1 || blocks[0].OfRedactedThinking == nil || blocks[0].OfRedactedThinking.Data != "sig_second" {
			t.Fatalf("blocks = %#v, want single redacted_thinking sig_second", blocks)
		}
	})

	t.Run("strips earlier thinking and orders latest thinking before earlier text and tool_use", func(t *testing.T) {
		firstBlocks := []anthropic.ContentBlockParamUnion{
			thinkingBlock("first thought", "sig_first"),
			textBlock("calling calc"),
		}
		got := mergeAdjacentSameRole([]anthropic.MessageParam{
			anthropic.NewAssistantMessage(firstBlocks...),
			anthropic.NewAssistantMessage(
				thinkingBlock("second thought", "sig_second"),
				toolUseBlock("toolu_calc"),
			),
		})
		if len(got) != 1 {
			t.Fatalf("len = %d, want 1", len(got))
		}
		blocks := messageBlocks(got[0])
		if len(blocks) != 3 {
			t.Fatalf("blocks len = %d, want 3 [thinking, text, tool_use]", len(blocks))
		}
		if blocks[0].OfThinking == nil || blocks[0].OfThinking.Signature != "sig_second" || blocks[0].OfThinking.Thinking != "second thought" {
			t.Errorf("block[0] = %#v, want sig_second thinking", blocks[0])
		}
		if blocks[1].OfText == nil || blocks[1].OfText.Text != "calling calc" {
			t.Errorf("block[1] = %#v, want text calling calc", blocks[1])
		}
		if blocks[2].OfToolUse == nil || blocks[2].OfToolUse.ID != "toolu_calc" {
			t.Errorf("block[2] = %#v, want tool_use toolu_calc", blocks[2])
		}
		// 确认未原地修改调用方传入切片。
		if len(firstBlocks) != 2 || firstBlocks[0].OfThinking == nil || firstBlocks[0].OfThinking.Signature != "sig_first" {
			t.Errorf("caller input slice was mutated: %#v", firstBlocks)
		}
	})

	t.Run("keeps latest thinking when trailing assistant fragment only has tool_use", func(t *testing.T) {
		got := mergeAdjacentSameRole([]anthropic.MessageParam{
			anthropic.NewAssistantMessage(thinkingBlock("first", "sig_first"), textBlock("first")),
			anthropic.NewAssistantMessage(thinkingBlock("second", "sig_second"), textBlock("second")),
			anthropic.NewAssistantMessage(toolUseBlock("toolu_calc")),
		})
		if len(got) != 1 {
			t.Fatalf("len = %d, want 1", len(got))
		}
		blocks := messageBlocks(got[0])
		if len(blocks) != 4 {
			t.Fatalf("blocks len = %d, want 4 [thinking, text, text, tool_use]", len(blocks))
		}
		if blocks[0].OfThinking == nil || blocks[0].OfThinking.Signature != "sig_second" {
			t.Errorf("block[0] = %#v, want sig_second thinking", blocks[0])
		}
		if blocks[1].OfText == nil || blocks[1].OfText.Text != "first" {
			t.Errorf("block[1] = %#v, want text first", blocks[1])
		}
		if blocks[2].OfText == nil || blocks[2].OfText.Text != "second" {
			t.Errorf("block[2] = %#v, want text second", blocks[2])
		}
		if blocks[3].OfToolUse == nil || blocks[3].OfToolUse.ID != "toolu_calc" {
			t.Errorf("block[3] = %#v, want tool_use toolu_calc", blocks[3])
		}
	})

	t.Run("orders thinking first on single assistant message", func(t *testing.T) {
		got := mergeAdjacentSameRole([]anthropic.MessageParam{
			anthropic.NewAssistantMessage(textBlock("answer"), thinkingBlock("reason", "sig_1")),
		})
		blocks := messageBlocks(got[0])
		if len(blocks) != 2 || blocks[0].OfThinking == nil || blocks[1].OfText == nil {
			t.Fatalf("blocks = %#v, want [thinking, text]", blocks)
		}
	})

	t.Run("repairMessageHistory strips earlier thinking after orphan user message is removed", func(t *testing.T) {
		got := repairMessageHistory([]anthropic.MessageParam{
			anthropic.NewUserMessage(textBlock("hi")),
			anthropic.NewAssistantMessage(thinkingBlock("old", "sig_old"), textBlock("part1")),
			anthropic.NewUserMessage(toolResultBlock("orphan_res")),
			anthropic.NewAssistantMessage(redactedBlock("enc_new"), textBlock("part2")),
			anthropic.NewUserMessage(textBlock("next")),
		})
		if len(got) != 3 {
			t.Fatalf("len = %d, want 3", len(got))
		}
		blocks := messageBlocks(got[1])
		if len(blocks) != 3 {
			t.Fatalf("merged assistant blocks = %d, want 3 [redacted_thinking, text, text]", len(blocks))
		}
		if blocks[0].OfRedactedThinking == nil || blocks[0].OfRedactedThinking.Data != "enc_new" {
			t.Errorf("block[0] = %#v, want enc_new redacted_thinking", blocks[0])
		}
		if blocks[1].OfText == nil || blocks[1].OfText.Text != "part1" {
			t.Errorf("block[1] = %#v, want part1", blocks[1])
		}
		if blocks[2].OfText == nil || blocks[2].OfText.Text != "part2" {
			t.Errorf("block[2] = %#v, want part2", blocks[2])
		}
	})

	t.Run("wire body keeps only latest thinking across merged model turns", func(t *testing.T) {
		body := captureRequestBody(t, Config{}, &model.LLMRequest{
			Config: &genai.GenerateContentConfig{},
			Contents: []*genai.Content{
				genai.NewContentFromText("Compute 6*7", genai.RoleUser),
				{
					Role: genai.RoleModel,
					Parts: []*genai.Part{
						{Thought: true, Text: "earlier thought", ThoughtSignature: []byte("sig_earlier")},
						genai.NewPartFromText("Calling calc."),
					},
				},
				{
					Role: genai.RoleModel,
					Parts: []*genai.Part{
						{Thought: true, Text: "later thought", ThoughtSignature: []byte("sig_later")},
						{FunctionCall: &genai.FunctionCall{ID: "toolu_calc", Name: "calc", Args: map[string]any{"expr": "6*7"}}},
					},
				},
				{
					Role: genai.RoleUser,
					Parts: []*genai.Part{
						{FunctionResponse: &genai.FunctionResponse{ID: "toolu_calc", Name: "calc", Response: map[string]any{"result": 42}}},
					},
				},
			},
		})

		msgs, _ := body["messages"].([]any)
		if len(msgs) != 3 {
			t.Fatalf("messages len = %d, want 3", len(msgs))
		}
		asstBlocks, _ := msgs[1].(map[string]any)["content"].([]any)
		if len(asstBlocks) != 3 {
			t.Fatalf("assistant blocks = %d (%+v), want 3", len(asstBlocks), asstBlocks)
		}
		b0, _ := asstBlocks[0].(map[string]any)
		b1, _ := asstBlocks[1].(map[string]any)
		b2, _ := asstBlocks[2].(map[string]any)
		if b0["type"] != "thinking" || b0["thinking"] != "later thought" || b0["signature"] != "sig_later" {
			t.Errorf("block[0] = %+v, want later thought", b0)
		}
		if b1["type"] != "text" || b1["text"] != "Calling calc." {
			t.Errorf("block[1] = %+v, want Calling calc.", b1)
		}
		if b2["type"] != "tool_use" || b2["id"] != "toolu_calc" {
			t.Errorf("block[2] = %+v, want tool_use toolu_calc", b2)
		}
	})
}
