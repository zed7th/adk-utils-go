# DECISIONS.md

Design decisions for the `genai/*` LLM adapters (`genai/openai/completions` and
`genai/anthropic`). Each entry records *what* was decided and *why*, so the next
person (or agent) doesn't re-litigate it or "fix" it back into a bug.

`adk-utils-go` is a public, general-purpose library with several consumers
(baifo, Magec, and others). That frames every decision below:

- **Wire-schema rules of a provider live in that provider's adapter.** Anything
  the provider's API strictly requires (ID shapes, schema casing,
  object-vs-null payloads, thinking-block placement) is the adapter's job.
- **Application/history policy does NOT live here.** What to send, token
  hygiene, cross-provider mixing, stripping stale thoughts for app reasons -
  that belongs in the consumer (e.g. baifo), not in this library.
- **No consumer-specific assumptions.** The adapters cannot assume how a
  consumer calls them (concurrency, caching, reuse of `genai.Content`), so
  converters are read-only over their input.

---

## Cross-provider decisions (apply to both adapters)

### D1 - Empty tool payloads serialise to `{}`, never `null`

A tool with no parameters leaves `genai.FunctionCall.Args` nil; a tool that
returns nothing leaves `genai.FunctionResponse.Response` nil. `json.Marshal` of
a nil Go map produces the literal `null`. On the wire, a tool call's
`arguments` and a tool message/result's content are JSON-object strings; `null`
is not an object.

- **Decision:** normalise nil/empty/unmarshalable payloads to the canonical
  empty object `{}` in both adapters, for both `FunctionCall.Args` **and**
  `FunctionResponse.Response`.
- **Why:** strict server-side parsers on OpenAI-compatible backends reject
  `null` where they expect an object - Qwen's chat template on vLLM/llama.cpp
  raises a Jinja error. The official OpenAI endpoint and Anthropic both *accept*
  `null`, so this is **portability for strict OpenAI-compatible runtimes**, not
  an API requirement. Origin is PR #21 (which only fixed `FunctionCall.Args` on
  the OpenAI side).
- **Canonical vs ADK:** `genai.FunctionCall.Args` is `map[string]any` with a
  `json:"args,omitempty"` tag, so Gemini-native ADK never emits `null` (it omits
  the field). Google's OpenAI-compat path (adk-python `lite_llm.py`) actually
  emits `null` via `json.dumps(None)`. We deliberately diverge from `lite_llm`:
  `{}` is strictly more portable and matches the `omitempty` semantics (absent =
  empty object, never null).
- **Implementation:** a single exported helper `common.MarshalToolPayload(any)
  (json.RawMessage, error)` in the **`genai/common`** package, used by both
  adapters for both `FunctionCall.Args` and `FunctionResponse.Response`. It works
  on the marshalled bytes and **never mutates** the caller's `genai.Content` (see
  D2). It fast-paths a payload that is already a `json.RawMessage` (treating an
  empty one as the benign "no payload" case), which only Anthropic tool inputs
  can be; that branch is inert for OpenAI, which only ever passes maps.
- **Single source of truth (RESOLVED: shared package):** the helper lives in
  `genai/common`, not duplicated per adapter. The decision (D1/D5) is identical
  across providers, so it is implemented exactly once; this removes the risk of
  the two adapters drifting. Cost accepted: both adapters import `genai/common`.
- **Error handling (RESOLVED: propagate):** a genuine `json.Marshal` failure is
  **propagated**, not swallowed: both adapters return it from
  `convertContentToMessage(s)` and the run fails. A nil/empty payload (including
  an empty `json.RawMessage`) is the benign "no payload" case and still
  normalises to `{}`; only a value that genuinely cannot be marshalled errors.
  This is in service of D5: a payload that breaks one provider must break the
  other identically, never silently degrade on one and not the other. (A
  marshal failure on a real `map[string]any` is effectively impossible, but the
  contract is now explicit and symmetric.)
- **Tests:** `common/payload_test.go` pins the helper's unit contract (100%
  coverage); each adapter's `tool_payload_test.go` pins the *integration* (that
  `convertContentToMessage(s)` actually routes both tool sides through it),
  including a **canary** that fails if a future change normalises the payload by
  mutating the shared input in place.

### D2 - Converters are read-only over their `genai.Content`

The `convertContentToMessage(s)` functions (and everything they call) must not
write back into the `genai.Content` / `genai.Part` / `FunctionCall` /
`FunctionResponse` they receive.

- **Why:** as a public library we cannot assume the caller isn't sharing or
  reusing that `Content` (persisted session, multi-agent history, concurrent
  conversion). A converter that mutates its input is a data race waiting to
  happen and a surprise for every consumer. **This is why PR #21's in-place
  `part.FunctionCall.Args = make(...)` was rejected** in favour of D1's
  byte-level normalisation.

### D3 - `tool_choice` mapping from `FunctionCallingConfig.Mode`

Both adapters translate `genai.GenerateContentConfig.ToolConfig.FunctionCallingConfig`
into the provider-native `tool_choice` field. Full table and rationale live in
`AGENTS.md` ("LLM Adapters - tool_choice Mapping"). Key points:

- `ModeAny` with multiple `AllowedFunctionNames` falls back to "force any tool"
  (`required` / `{type: any}`) because neither provider accepts a list of
  allowed names. See `TODOS.md` for the pending `slog.Warn` at that fallback.
- The zero value (`ModeUnspecified`) leaves `tool_choice` unset in both.

### D4 - Optional HTTP-level injection via `HTTPOptions`

Both `Config` structs carry an `HTTPOptions{ Client *http.Client; Headers
http.Header }` forwarded to the SDK via `option.WithHTTPClient` / header
options.

- **Why:** lets consumers inject a custom `http.Client` (OAuth transports,
  proxies, test servers) and extra headers **without** baking any consumer-
  specific auth/billing logic into the library. The library stays agnostic;
  the domain hacks (e.g. baifo's Anthropic OAuth transport) live in the
  consumer.

### D5 - Providers must be behaviourally interchangeable under adk-go

The adapters do **not** have to be identical: each has its own `Config` and
constructor (OpenAI has `tool_call_id` hashing, Anthropic has prompt caching,
thinking blocks, OAuth-via-`HTTPOptions`, etc.). What they MUST guarantee is
that, once constructed and handed to adk-go as a `model.LLM`, swapping one for
the other does not break a running agent. Same inputs -> behaviourally
equivalent, working outputs.

- **What "interchangeable" means concretely:**
  - Both implement `GenerateContent` (streaming and non-streaming) and yield a
    `genai.Content` with the same shape conventions: `Role = model`, text as
    text Parts, tool calls as `FunctionCall` Parts with a populated `ID`/`Name`,
    usage in `UsageMetadata` (or nil, never a bogus zero block).
  - A tool round-trip survives a provider swap: the `FunctionCall.ID` an
    adapter emits must be the same value its own `FunctionResponse`/tool_result
    path expects back, so an agent loop (call -> result -> next turn) works on
    either provider. ID *encodings* differ (O1 hash vs A1 sanitise) but each is
    internally consistent and reversible where it needs to be.
  - Wire quirks that would otherwise make one provider reject a history the
    other accepts are normalised in the adapter, not pushed onto the caller:
    empty tool payloads (D1), `tool_choice` semantics (D3), thinking-block
    placement (A3), orphaned tool_use repair (A2).
  - Failure modes are symmetric: a payload that can't be marshalled fails on
    both, not one (D1 error policy).
- **What is allowed to differ:** constructor/config surface, caching, billing/
  auth transport, provider-only features (reasoning blocks). These are opt-in at
  construction time and don't change the `model.LLM` runtime contract.
- **Why:** consumers (baifo, Magec, ...) pick a provider by config and expect the
  agent to "just work". A divergence where "this provider does X and the other
  does Y and that's why it breaks" is a bug in *this* library, not the
  consumer's problem. Every cross-provider decision above (D1-D4) exists to hold
  this invariant.
- **Practical rule when editing an adapter:** if a change makes the two adapters
  behave differently in a way a downstream agent could observe (message shape,
  ID round-trip, error vs success on the same input), either apply it to both or
  justify here why the difference is invisible to adk-go.

### D6 - Three test tiers, escalating cost

1. **Unit/conversion** (default `go test`): offline, deterministic. Assert the
   adapter fills the right fields.
2. **Wire body** (default `go test`): a local `httptest` server captures the
   exact bytes the SDK puts on the wire (`captureBody` / `captureBodyFor`).
   Catches "I emit `null` where `{}` is required" without network.
3. **Integration** (`-tags=integration`, excluded from default): step A
   validates the captured body against the pinned OpenAPI spec
   (`genai/testdata/openapi/`), free and offline; step B, only if A passes and
   the API key env var is set, sends to the real API and requires non-4xx.

Why real-API at all: the SDK and a fake server both just serialise, neither
enforces server rules, so neither proves the request is accepted. Only step B
does. Why schema-before-real: fail cheap on structural errors before spending
tokens. Validator is per provider: OpenAI's spec declares 3.1 but uses the 3.0
`nullable` keyword, so `kin-openapi` (parses as 3.0) validates it and
`libopenapi` cannot; Anthropic's spec is clean 3.1 and uses `libopenapi`.
Schema validation only catches structural errors, not Anthropic's cross-message
rules (tool_use needs a following tool_result); step B is the only guard for
those.

---

## OpenAI adapter (`genai/openai/completions`)

Targets: OpenAI proper + OpenAI-compatible servers (Ollama, vLLM, LocalAI,
LiteLLM, ...). Skews towards portability, not just the official endpoint.

The adapter is OpenAI-pure by default: with no dialect configured it reads
no provider field and sends none, which matches OpenAI's own API, where
reasoning models never expose the reasoning text in Chat Completions.
Providers that diverge from the documented OpenAI wire shape plug a dialect
in (O10).

### O1 - `tool_call_id` <= 40 chars via hash + reverse map

OpenAI rejects `tool_call_id` longer than 40 chars. `normalizeToolCallID`
hashes over-long IDs (sha256, round-trippable) to `tc_` + hex, and stores the
mapping in `toolCallIDMap` (guarded by `toolCallIDMapMu` `sync.RWMutex`) so
`tool_result` can be correlated back to the original ADK ID via
`denormalizeToolCallID`.

- **Why a map + mutex:** the hash is one-way; without storing the pair we
  couldn't recover the original ID. The mutex is the one piece of per-Model
  mutable state - conversion itself stays pure (see D2).

### O2 - Role mapping: `model` -> `assistant`

`convertRole` maps genai `model` to OpenAI `assistant`; `user` and `system`
pass through unchanged.

### O3 - Object schemas always get a `properties` field + lowercase types

`convertToFunctionParams` runs `common.LowercaseSchemaTypes` (genai emits `type`
in upper-case, e.g. `STRING` or `["OBJECT", "NULL"]`) and
`ensureObjectProperties` (any object schema—including nullable objects
`["object", "null"]` / `[]string{"object", "null"}` across `properties`,
`items`, `$defs`, `definitions`, `anyOf`, `oneOf`, `allOf`, and subschema
`additionalProperties`—with no `properties` gets an empty one) before sending.
Recursion only visits true subschema positions so property names (e.g. a field
named `"type"`) and `default`/`const`/`enum` literals are never mutated.

- **Why:** OpenAI / strict structured-output validators reject an `object`
  schema that lacks `properties`, and upper-case type names aren't valid JSON
  Schema.

### O4 - Structured output shares strict-schema normalization with Responses API

Both `genai/openai/completions` and `genai/openai/responses` delegate structured
output (`ResponseSchema` and `ResponseJsonSchema`) to the shared
`genai/openai/internal/strictschema` package (and fall back to bare
`json_object` when only `ResponseMIMEType == "application/json"` is set):

- Object roots that fit the OpenAI strict subset are normalized (`strict: true`,
  `additionalProperties: false`, sorted full `required`, optional fields
  widened to nullable, `nullable: true` converted to `["<type>", "null"]`,
  `oneOf` rewritten to `anyOf`).
- Nullable object types—both `[]any{"object", "null"}` / `[]any{"null", "object"}`
  and Go-native `[]string{"object", "null"}`—are recognized as object schemas
  via `common.IsObjectType` and receive strict normalization (aligned with
  `google/adk-go` PR #2977).
- Non-object roots or raw `ResponseJsonSchema` containing unsupported strict
  keywords (`minLength`, `additionalProperties: true`, etc.) automatically fall
  back to `strict: false` with the authored schema preserved verbatim instead of
  emitting a 400-triggering strict payload.

### O5 - User messages take the plain-string path unless media is present

`buildUserMessage` emits a simple string `content` when there are no media
parts, and only switches to the array-of-parts shape when there are images.

- **Why:** the array shape breaks OpenAI-compatible servers that don't support
  multi-modal input (older Ollama etc.); the simple path keeps those working.

### O6 - Usage with zero total tokens is dropped

`convertUsageMetadata` returns `nil` when `TotalTokens == 0`, so the adapter
doesn't report an all-zero usage block (e.g. Ollama not returning usage).

### O7 - Nil args/response -> `{}` (see D1)

Both `FunctionCall.Args` and `FunctionResponse.Response` go through
`common.MarshalToolPayload`.

### O8 - Streaming requests always set `stream_options.include_usage=true`

OpenAI's Chat Completions API only emits a final usage chunk on the SSE stream
when the caller opts in via `stream_options.include_usage`. Without it, the
`ChatCompletionAccumulator`'s `Usage` stays zero, and `buildStreamFinalResponse`
already reads that accumulator (`convertUsageMetadata(acc.Usage)`) into the
terminal `LLMResponse`'s `UsageMetadata`: so the plumbing was there, but the
opt-in was missing.

- **Decision:** `generateStream` sets `params.StreamOptions.IncludeUsage =
  param.NewOpt(true)` before `NewStreaming`. The final `LLMResponse` on the
  streaming path now carries populated `UsageMetadata`, matching the non-
  streaming path (`generate` -> `convertResponse`).
- **Why:** consumers that price token spend (Langfuse, billing dashboards)
  need usage on **every** turn, not just the non-streaming ones. Forcing
  callers to pick between streaming UX and usage accounting turned the
  adapter into an all-or-nothing choice.
- **Symmetry with the non-streaming path:** `generate` returns usage via
  `convertResponse(resp.Usage)`. Under D5 the two paths must be
  behaviourally interchangeable; the include-usage opt-in restores that.
- **Providers without the field:** Ollama and other OpenAI-compat servers
  that don't implement `stream_options.include_usage` ignore it (see the
  documented server behaviour), and O6 still drops the resulting all-zero
  usage block. No behaviour change for those.
- **Interrupted streams:** OpenAI's docs note that a broken stream may drop
  the terminal usage chunk. That surfaces as an accumulator with zero usage
  and O6 drops it: consistent with the pre-change behaviour on those failed
  turns.
- **Tests:** `wire_test.go::TestWireBody_StreamRequestsUsage` fires one
  streaming request through the wire-capture fixture and asserts the JSON
  body has `stream: true` and `stream_options.include_usage: true`.

### O9 - Cached prompt tokens map to `CachedContentTokenCount`

OpenAI Chat Completions reports cache hits in
`PromptTokensDetails.CachedTokens`. The count is a subset of `PromptTokens`, not
an additional token bucket. `convertUsageMetadata` maps it to genai's
`CachedContentTokenCount` while leaving `PromptTokenCount` and `TotalTokenCount`
inclusive and unchanged.

- **Why:** ADK's OpenTelemetry instrumentation emits
  `gen_ai.usage.cache_read.input_tokens` from this field. Cost-aware consumers
  can then apply the provider's discounted cache-read rate without changing the
  total context usage.
- **Missing details:** compatible providers that omit the field leave it at
  zero; genai's `omitempty` keeps the detail absent on serialisation.

---

### O10 - Provider divergences plug into the adapter through a Dialect

The adapter speaks documented OpenAI wire only. Any divergence of a
compatible provider plugs through `Config.Dialect` as a set of opt-in
capability interfaces: a dialect implements only the seams its provider
needs, and nil keeps the adapter OpenAI-pure, which is what OpenAI's own
API requires. The capabilities and where the pipeline touches them are
documented on the `Dialect` type.

**Why:** without this seam the adapter degenerates into provider
special-cases keyed by BaseURL. Capabilities keep the core generic for any
compatible provider, and new divergence areas are added without touching
existing dialects.

### O11 - The Chat Completions adapter lives in `genai/openai/completions`

The adapter moved down one level and was renamed from `openai` to
`completions`.

**Why:** a Responses API adapter joins the library. Two wire protocols
cannot share a package, and sibling packages under a common parent
(`openai/completions`, `openai/responses`) keep the import paths honest.
No compatibility layer for the old path: consumers moved in the same
change.

---

## Anthropic adapter (`genai/anthropic`)

### A1 - tool IDs must match `^[a-zA-Z0-9_-]+$` via `sanitizeToolID`

Anthropic rejects tool_use IDs with characters outside `[a-zA-Z0-9_-]`.
`sanitizeToolID` replaces an invalid ID with `toolu_` + sha256 (16 bytes hex).
Applied to both tool_use and tool_result IDs so they still match afterwards.

### A2 - Repair history: every tool_use needs a matching tool_result

`repairMessageHistory` drops orphaned `tool_use` blocks (those without a
`tool_result` in the immediately following user message) before sending.

- **Why:** Anthropic rejects a request where an assistant `tool_use` isn't
  followed by its `tool_result`; ADK histories can end mid-tool-call (cancel,
  compaction, agent switch). This is a *wire-shape* repair (not content
  policy), so it belongs in the adapter.

### A3 - Thinking blocks: echo back in assistant turns, drop from non-assistant

- On the way *in* (`convertResponse`): a `ThinkingBlock` becomes a thought
  `Part` (`Thought=true`, `Text`=reasoning, `ThoughtSignature`=signature); when
  `Thinking` is empty and `Signature` is non-empty, `PartMetadata` records
  `anthropic_content_block_type="thinking"` so it stays distinct from a
  redacted block. A `RedactedThinkingBlock` becomes a thought Part with empty
  Text and the opaque blob in `ThoughtSignature` (no `PartMetadata`).
- On the way *out* (`convertContentToMessage` and `mergeAdjacentSameRole`):
  thought Parts are rebuilt as their dedicated block types (empty-text signed
  parts replay as `thinking` only when `PartMetadata` marks them as such,
  preserving `redacted_thinking` replay for unmarked legacy data) and ordered
  before `text`/`tool_use`, **but only in assistant messages**. Under any other
  role they are dropped. When adjacent assistant messages are merged and the
  later fragment supplies thinking of its own, thinking/redacted_thinking
  blocks from earlier fragments are stripped so only the latest thinking is
  kept at the front of the merged message; when the later fragment carries no
  thinking (e.g. a trailing `tool_use`), the earlier thinking is retained.
- **Why drop under user role:** Anthropic returns 400 if thinking/redacted
  blocks appear outside assistant messages. ADK's contents processor rewrites
  foreign-agent events as user-role "For context:" content and passes non-text
  parts through verbatim; those foreign reasoning signatures are useless (and
  illegal) here, so we drop them rather than let the API bounce the request.
  This is a *wire-schema* rule (where blocks are legal), not history policy;
  app-level stale-thought hygiene stays in the consumer.

### A4 - Prompt caching is ON by default, 3 breakpoints (see caching.go)

`applyCacheControl` (unless `disablePromptCaching`) stamps `cache_control:
ephemeral` on 3 prefixes: last tool def, last system block, and the last
cacheable block of the last message (walking past thinking/redacted blocks,
which can't carry cache_control). Called last in `buildMessageParams` (after
repair/cache ordering is final). Full rationale in `caching.go`'s header.

### A5 - Usage accounting sums the three cache buckets

With caching active, Anthropic splits the prompt into `InputTokens` (un-cached
suffix), `CacheReadInputTokens` and `CacheCreationInputTokens`.
`PromptTokenCount` is the sum of all three (the model processed the whole
prompt); `CachedContentTokenCount` carries the read-hit portion for cost-aware
consumers. When `CacheCreationInputTokens > 0`, `convertResponse` also records
`int64(CacheCreationInputTokens)` in
`LLMResponse.CustomMetadata["anthropic_cache_creation_input_tokens"]`
(`CacheCreationInputTokensMetadataKey`) so ADK v2.10.0 Telemetry reports cache
write tokens.

### A6 - Tool input schema `Type` forced to `"object"`; default max tokens 4096

`convertTools` sets `inputSchema.Type = "object"` unconditionally (Anthropic
requires it). `buildMessageParams` defaults `MaxTokens` to 4096 when the caller
doesn't set `MaxOutputTokens` (Anthropic requires a non-zero `max_tokens`).

schema 的根级关键字(`type`、`properties`、`required` 以及 `$defs`、`additionalProperties`、根级
`description` 等)一律通过 `param.Override[anthropic.ToolInputSchemaParam](schemaMap)` 整张交由标准
`encoding/json` 按键名排序序列化,不再写入 `InputSchema.ExtraFields`:`properties` 里的 `$ref` 指向
根级 `$defs`,必须原样保留;而 SDK 的 `MarshalWithExtras` 直接无序遍历 `ExtraFields` map 并用
`sjson` 拼接,多个扩展键时每次序列化产出随机键序,会持续击穿整段 tools 前缀的 prompt cache。转换在
JSON 往返得到的独立副本上做,类型小写化不改写调用方的声明(同一份声明会被并发请求共用),同时保留
`Type`/`Properties`/`Required` 字段赋值以兼容直读访问。

### A7 - Role mapping: unknown roles fall back to `user`

`convertRoleToAnthropic`: `user`->`user`, `model`->`assistant`, anything else
-> `user` (Anthropic only has user/assistant).

### A8 - Nil args/response -> `{}` (see D1)

Both `FunctionCall.Args` (tool_use.input) and `FunctionResponse.Response`
(tool_result content) go through `common.MarshalToolPayload`, so tool_use and
tool_result stay symmetric. `tool_result` sets `is_error=true` only for
explicit failure shapes: a single-key `{"error": "<non-empty string>"}` map, or
a boolean `isError: true` / `is_error: true` flag. Error tool results always
carry non-blank text-only content (falling back to marshalled map JSON if
blank, never media blocks) to satisfy Messages API validation.

### A9 - Trailing whitespace on a final assistant turn is trimmed

Anthropic rejects a request whose final assistant content ends in whitespace
("final assistant content cannot end with trailing whitespace"): in prefill the
model continues from those exact tokens and a trailing space is ambiguous.
`trimFinalAssistantWhitespace` right-trims the last text block of a trailing
assistant message after `repairMessageHistory`; a block left empty is dropped
(empty text blocks are also rejected). Verified against the live API.

### A10 - Conversation ending in an assistant turn is NOT forced to user (caller contract)

Some models reject a conversation that ends with an assistant message: "This
model does not support assistant message prefill. The conversation must end with
a user message." This is model-dependent, not a universal wire rule (prefill is
a real Anthropic feature other models accept), so the adapter does NOT rewrite
it: dropping the final assistant loses content, and synthesising a user turn
fabricates input. It is the caller's responsibility not to end on an assistant
turn unless the target model supports prefill. Note `repairMessageHistory` can
leave a history ending in assistant (after dropping a trailing orphan tool_use);
that is the most likely way to hit this. Observed on `claude-sonnet-4-6`.

### A11 - 原生强类型思考配置、请求级覆盖与两条协议边缘防御

- **SDK 原生强类型**：不再使用 `option.WithJSONSet` / `sjson` 绕路注入 `thinking.type=adaptive` 与 `output_config.effort`，改为在 `buildMessageParams` 中直接赋值 `anthropic-sdk-go v1.84.0` 原生的 `ThinkingConfigParamUnion`（`OfAdaptive` / `OfEnabled` / `OfDisabled`）与 `OutputConfigParam`，并支持 `ThinkingDisplay` 透传（`"summarized"` / `"omitted"`）与显式 `ThinkingModeDisabled`。
- **请求级 `req.Config.ThinkingConfig` 覆盖**：适配器 `Config` 作为默认值，单次请求可通过 `req.Config.ThinkingConfig` 按确定性优先级覆盖（`ThinkingBudget == 0` 显式下发 `disabled`；正数 `ThinkingBudget` 在未锁定 `adaptive`/`disabled` 时覆盖 classic 预算；`ThinkingLevel` 覆盖自适应或无预算 `enabled` 模式的 `effort`，零配置适配器上自动启用 `adaptive`）。`req.Config.ThinkingConfig == nil` 时保持适配器默认，不隐式关闭思考。
- **边缘防御 1（无预算 `enabled` + `effort` 组合）**：当调用方配置 `ThinkingModeEnabled` 且未设 `ThinkingBudgetTokens` 但设了 `ThinkingEffort` 时，通过 `param.Override` 下发纯净 `{"type":"enabled"}`（不含 `budget_tokens`）搭配强类型 `output_config.effort`，兼容 DeepSeek 原生 Messages 等不接受 `budget_tokens` 的端点。
- **边缘防御 2（classic `budget_tokens` 与 `max_tokens` 夹紧）**：classic `enabled` 模式下若请求级覆写了较小的 `MaxOutputTokens`（如压缩摘要 `6000` 低于适配器默认预算 `8192`），自动将预算夹紧至 `max(1024, maxTokens/2)`；若 `maxTokens <= 1024` 无法容纳合法思考预算，则本次请求省略 `thinking` 块，避免触发协议 400。

### A12 - 结构化输出关键字收敛、非 object 根包装与 `genai v1.82.0` 边界（v1.7.0）

- **结构化输出 JSON Schema 关键字收敛（对齐 `google/adk-go` v2.11.0 PR #2044 / commit `db196bf`）**：`buildOutputFormatSchema`（`genai/anthropic/schema.go`）将 `ResponseSchema` 与 `ResponseJsonSchema` 统一经 JSON 往返深拷贝为独立 `map[string]any`（保留 `genai.Schema` 的 `Minimum`/`Maximum`/`MinLength`/`MaxLength`/`MinItems`/`MaxItems`/`PropertyOrdering`/`Pattern`/`Title`/`Default` 等全部字段且严格只读，遵守 D2）。
  - 保留白名单关键字（`$ref`/`$defs`/`definitions`/`type`/`anyOf`/`allOf`/`description`/`title`/`default`/`enum`/`const`/`properties`/`additionalProperties`/`required`/`items`/`minItems`(仅 0/1)/白名单 `format`[`date-time`/`time`/`date`/`duration`/`email`/`hostname`/`uri`/`ipv4`/`ipv6`/`uuid`]/`pattern`）。
  - 无 `anyOf` 时将 `oneOf` 转为 `anyOf`；已有 `anyOf` 时将 `oneOf` 移入 `description`。
  - 其余被 Claude 拒绝的关键字（`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`/`multipleOf`/`minLength`/`maxLength`/`nullable`/`propertyOrdering`/`maxItems`/非 0/1 `minItems`/非白名单 `format`/tuple 形式数组 `items`/`not`/`examples`/`deprecated`/`readOnly`/`writeOnly` 等）全部剥离并按字母序格式化为 `{k: v, ...}` 追加到该节点的 `description`（原有 `description` 非空时以 `\n\n` 连接）；含 `$ref` 节点仅剥离拒绝键而不追加 `description`。
  - 仅在真正承载子 schema 的位置递归（`properties`/`$defs`/`definitions` 的值以及 `items`/`additionalProperties`/`anyOf`/`allOf`），绝不误伤属性名或 `enum`/`const`/`default` 字面量。
  - 递归为所有 object 节点（含 `["object", "null"]` 联合类型）补齐缺失的 `properties: {}` 与 `additionalProperties: false`（若调用方已显式给出字典型子 schema `additionalProperties` 则保留）。
- **非 object 根 schema 包装与透明拆包**：Anthropic `output_config.format` 要求根 schema 必须为 `type: "object"`。当根非 object（如数组、基础类型、根级 `anyOf`/`$ref`）时，适配器自动包装为 `{"type": "object", "properties": {"result": <schema>}, "required": ["result"], "additionalProperties": false}`，将根级 `$defs`/`definitions` 提升至外层并重写指向原根路径的内部 `$ref`；响应侧（非流式与流式）自动拆包还原 `{"result": <value>}`，且流式路径在拆包模式下暂缓发出未拆包的 partial `TextDelta`（`ThinkingDelta` 仍正常流式输出）。
- **`genai v1.82.0` 新增字段边界（遵守 D5 跨适配器可互换）**：
  - `Part.ImageMetadata` / `DocumentMetadata` / `SpreadsheetMetadata` / `AudioMetadata`：为 Gemini/Vertex 媒体预处理专用元信息；三个适配器均安全忽略且保持输入只读，挂在媒体 Part 上不影响正常转换，单独出现的纯元数据空 Part 安全跳过。
  - `GenerateContentConfig.CacheControl`：区别于 `adk-go` 的严格报错拒绝，为保持 D5 跨适配器可互换与百炼 DashScope 等兼容端点稳定，OpenAI 适配器安全忽略该字段；Anthropic 适配器在 `CacheControl.Mode == genai.RequestCacheControlModeOff` 时单次跳过 `applyCacheControl` 断点注入（避免违背调用方“禁止本次请求缓存写入”的意图），其余模式（`""` / `MODE_UNSPECIFIED`）继续遵循适配器 `DisablePromptCaching` 默认策略。

### D7 - 仓库瘦身、SDK 全线升大版本与三适配器基线对齐（v1.5.0）

- **仓库瘦身**：移除零使用的非适配器包（`session/redis`、`memory/*`、`artifact/filesystem`、`tools/memory`、`plugin/contextguard`、`plugin/langfuse`、`examples/`）与过时的 OpenAPI 校验测试，主 `go.mod` 收敛为 4 个纯核心依赖（`adk/v2`、`genai`、`anthropic-sdk-go/v2`、`openai-go/v4`）。
- **Anthropic SDK v2（`v2.18.0`，API `2026-10-21`）**：迁至强类型角色联合体 `MessageParam`（`OfUser`/`OfAssistant`）；按 `2026-10-21` 协议移除已废弃的 `temperature`/`top_p` 映射；支持原生 `OutputConfig.Format` 结构化输出与 `ThinkingModeBetweenTools`；补齐 `StopReasonRefusal` / `StopReasonModelContextWindowExceeded` / `StopReasonPauseTurn` 映射；`repairMessageHistory` 升级为“相邻同角色合并 + 双向孤立 `tool_use`/`tool_result` 不动点清理”，`trimFinalAssistantWhitespace` 在裁空尾消息时整条移除。
- **OpenAI SDK v4（`v4.3.0`）**：对本机回环明文端点（未注入自定义非标准 Transport 时）自动附加 `option.WithUnsafeAllowHTTP()` 兼容本地开发与 `httptest`，远端保持 HTTPS 严格校验；`completions` 与 `responses` 统一附加 `*openai.Error` 的 `RawJSON()` 诊断体且保留 `errors.As` 链；`completions` 修复工具 Schema 并发写（深拷贝）、图文交错保序、双向孤立工具清理、`strings.Builder` 推理累加，并新增 `UseMaxCompletionTokens` 开关。
- **三适配器统一契约**：共享 `genai/common.HTTPOptions`（各包类型别名导出）与公共工具函数；三者均补齐 `defer stream.Close()`、空流显式报错、`parseJSONArgs` / `convertToolInput` 永不返回 `nil` map、`MaxOutputTokens` / `MaxRetries` 配置与 `ThinkingBudget=0` 显式关闭思考。
