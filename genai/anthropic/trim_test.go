// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package anthropic

import (
	"testing"

	"github.com/anthropics/anthropic-sdk-go/v2"
)

func assistantText(text string) anthropic.MessageParam {
	return anthropic.NewAssistantMessage(anthropic.NewTextBlock(text))
}

func TestTrimFinalAssistantWhitespace(t *testing.T) {
	t.Run("trims trailing whitespace on a final assistant text", func(t *testing.T) {
		msgs := trimFinalAssistantWhitespace([]anthropic.MessageParam{assistantText("ok ")})
		if got := messageBlocks(msgs[0])[0].OfText.Text; got != "ok" {
			t.Errorf("text = %q, want %q", got, "ok")
		}
	})

	t.Run("leaves a final user message untouched", func(t *testing.T) {
		user := anthropic.NewUserMessage(anthropic.NewTextBlock("hi "))
		msgs := trimFinalAssistantWhitespace([]anthropic.MessageParam{user})
		if got := messageBlocks(msgs[0])[0].OfText.Text; got != "hi " {
			t.Errorf("user text = %q, want it untouched %q", got, "hi ")
		}
	})

	t.Run("only the final message is trimmed", func(t *testing.T) {
		msgs := trimFinalAssistantWhitespace([]anthropic.MessageParam{
			assistantText("first "),
			anthropic.NewUserMessage(anthropic.NewTextBlock("q")),
		})
		if got := messageBlocks(msgs[0])[0].OfText.Text; got != "first " {
			t.Errorf("non-final assistant text = %q, want it untouched", got)
		}
	})

	t.Run("a message left empty after trimming is dropped", func(t *testing.T) {
		msgs := trimFinalAssistantWhitespace([]anthropic.MessageParam{assistantText("   ")})
		if len(msgs) != 0 {
			t.Errorf("expected the whitespace-only trailing message to be dropped, got %#v", msgs)
		}
	})

	t.Run("drops only empty trailing block when earlier block has content", func(t *testing.T) {
		msg := anthropic.NewAssistantMessage(
			anthropic.NewTextBlock("keep"),
			anthropic.NewTextBlock("   \n\t"),
		)
		msgs := trimFinalAssistantWhitespace([]anthropic.MessageParam{msg})
		blocks := messageBlocks(msgs[0])
		if len(msgs) != 1 || len(blocks) != 1 || blocks[0].OfText.Text != "keep" {
			t.Errorf("unexpected trimmed messages: %#v", msgs)
		}
	})
}
