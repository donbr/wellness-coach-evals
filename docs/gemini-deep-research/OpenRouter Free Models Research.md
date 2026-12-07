# **OpenRouter Free Models: Mechanics, Rate Limits, Reliability, and Governance**

OpenRouter provides zero-token-cost inference through two primary mechanisms: model variants suffixed with :free and the dynamic openrouter/free router, alongside select experimental or stealth models priced at \$01. Across OpenRouter's late-2026 documentation and pricing rules, every :free endpoint and openrouter/free request shares an account-wide ceiling of **20 requests per minute (RPM)** and **50 requests per day (RPD)** on uncredited accounts, increasing to **1,000 RPD** once an account has purchased at least \$10 in lifetime credits2. Unlike paid credit-billed models—which are exempt from the free-model request caps and subject mainly to upstream host capacity and general DDoS protection8—free endpoints operate as shared, best-effort capacity pools where upstream saturation, strict request-frequency ceilings, and relaxed provider logging terms define the operational boundary6.  
Cross-referencing OpenRouter's official documentation and late-2026 empirical evaluations against your provider-tier-mechanics reference confirms your core quota and architectural assumptions while establishing five critical updates and refinements:

> 1. **Missing 20 RPM global cap:** Your baseline omits the flat **20 RPM** ceiling across all :free requests, which remains fixed regardless of whether an account unlocks 1,000 RPD or creates multiple API keys8.  
> 2. **Upstream 429 dominance:** In a November 2026 vendor test by Teamday, most HTTP 429 errors on low-frequency jobs came from shared upstream provider queues rather than OpenRouter's account counters, and OpenRouter's engineering blog notes that upstream 429s typically carry no reset header6.  
> 3. **Canonical key-introspection endpoint:** OpenRouter's current API documentation specifies GET /api/v1/key for checking balances, limits, and daily usage13, while community integrations treat /api/v1/auth/key as a legacy alias18.  
> 4. **Telemetry vs. strict schema parsing:** While your baseline measured a 0% structured-gating pass rate for nvidia/nemotron-3-ultra-550b-a55b:free in PydanticAI, OpenRouter's live telemetry reports a *lower* aggregate tool-call error rate on Ultra (2.43%) than on nvidia/nemotron-3.5-lightning:free (5.29%), underscoring that aggregate tool-call metrics do not capture strict client-side token-format constraints11.  
> 5. **Explicit provider-side logging on free tiers:** Major free models such as NVIDIA's Nemotron :free endpoints carry explicit warnings against uploading confidential or personal data because prompts are logged for security and NVIDIA product improvement11.

## **Catalog Mechanics and Routing Behavior**

OpenRouter separates **catalog variants** from **request-time routing suffixes**3. A :free suffix defines a standalone catalog variant in GET /api/v1/models with 0 prompt and completion pricing, its own context window, and dedicated provider endpoints, whereas routing modifiers (:nitro, :floor, :exacto, and the deprecated :online) are appended at request time to sort providers for latency, price, or tool-calling reliability without creating separate catalog entries2. OpenRouter's free-models collection also distinguishes :free variants—which require no credit purchase provided the account balance is non-negative—from other \$0 experimental or stealth offerings (such as Tinsel Alpha), which may sit outside :free request caps or still require a funded account4.  
Automated discovery against GET /api/v1/models requires guarding against OpenRouter's sentinel-price sorting trap3. OpenRouter assigns \-1 pricing to dynamic routers (whose actual charge depends on the downstream model chosen) and 0 to :free variants and free previews3. Consequently, sorting client-side by ascending prompt price places \-1 dynamic routers first and rate-limited \$0 models immediately after them3. Pipelines querying the cheapest *paid* production chat models should filter server-side with sort=pricing-low-to-high, min\_price=0.000001, and endpoints=/api/v1/chat/completions3.  
When a workflow does not require pinning a specific checkpoint, the **Free Models Router (openrouter/free)** inspects payload requirements—such as image understanding, tool calling, or structured outputs—filters eligible free models, selects one at random, and exposes the responding model in response metadata1. It shares the same 20 RPM and 50 or 1,000 RPD quota as explicit :free slugs and falls back strictly to other free models when called by itself9. However, OpenRouter warns that adding *any* paid model to a models fallback array alongside openrouter/free or a :free variant causes OpenRouter to invoke and bill the paid model whenever free candidates fail21. Keeping spend strictly at \$0 therefore requires listing exclusively :free variants or openrouter/free alone21—directly validating your baseline governance rule against silent free-to-paid fallback.

## **Rate Limits, Credit Thresholds, and Failure Taxonomy**

Free-tier limits are enforced globally per account rather than per API key; generating additional API keys or extra accounts does not increase capacity6. The **20 RPM** ceiling governs all :free and openrouter/free calls combined, meaning multi-step agent loops that issue five sequential calls inside one minute are capped at four tasks per minute even if daily quota remains6. The daily counter resets at **00:00 UTC** and meters **requests** rather than token volume, so a short triage prompt and a maximum-context synthesis prompt each consume one request9.

| Tier / Provider | Per-Minute Cap (RPM) | Daily / Volume Cap | Qualification / Cost | Primary Bottleneck (late 2026\) |
| :---- | :---- | :---- | :---- | :---- |
| **OpenRouter Free (Uncredited)**8 | 20 RPM (global) | 50 RPD (resets 00:00 UTC) | Under \$10 lifetime credits; non-negative balance | OpenRouter platform cap & upstream queues |
| **OpenRouter Free (Credited)**8 | 20 RPM (global) | 1,000 RPD (resets 00:00 UTC) | At least \$10 lifetime credits purchased (permanent per TrueFoundry test14) | Upstream provider saturation (429) |
| **OpenRouter Paid Traffic**8 | No free-model cap | No free-model cap | Positive credit balance; pay-per-token | Upstream host capacity & DDoS limits |
| **Requesty** *(blog comparison)*15 | 20 RPM | 200 RPD (new orgs) | Free tier; no credit card or trial expiry | Platform free-tier cap |
| **Cloudflare Workers AI** *(blog comparison)*15 | Platform-managed | 10,000 Neurons/day | Free daily Neuron allocation | Daily Neuron budget |
| **Cerebras** *(blog comparison)*15 | Platform-managed | \$5 trial credits | Expires after 30 days; verified payment method required | 30-day credit expiry |

(Note: Competitor allowances in the lower three rows reflect a November 2026 comparison published by Requesty15.)  
Empirical tests from late 2026 highlight two subtle counter behaviors. In November 2026 testing by Teamday, the 1,000 RPD unlock triggered one credit below the \$10 threshold (accounting for rounding and top-up fees), and a lagging daily counter served 54 requests before returning the first daily 4299—slack that pipelines should treat as unreliable rather than budgetable. More importantly, OpenRouter's pricing page notes that failed requests can count toward the daily free cap7, meaning tight retry loops against a congested endpoint can burn a 50-request quota without yielding a single completion (though Teamday observed in a burst test that upstream 429 rejections did not trigger the *per-minute* limiter in that run9). Keeping client transport retries disabled (retries=0) and delegating bounded retries to an orchestrator remains the right safeguard.  
Diagnosing failures accurately requires reading HTTP status codes alongside error.metadata.limit\_source and response headers, particularly because negative credit balances trigger 402 errors even on :free requests13:

| Status / Signal | limit\_source or Origin | Root Cause | Operational Remediation |
| :---- | :---- | :---- | :---- |
| **429 (Platform Limit)**6 | openrouter\_free\_tier\_per\_minute or x-openrouter-error-origin: client | Exceeded 20 RPM or 50/1,000 RPD cap (or perimeter burst protection8) | Wait until X-RateLimit-Reset (next minute or 00:00 UTC) or route to paid fallback6 |
| **429 (Upstream Pool)**6 | upstream\_provider\_shared\_pool (error.metadata.provider\_code) | Shared free capacity exhausted at downstream host; often omits reset headers6 | Short waits rarely recover; switch :free models or fail over to paid variant6 |
| **200 \+ SSE Error Chunk**8 | Stream chunk (finish\_reason: "error") | Upstream rate limit occurred mid-stream after HTTP 200 headers flushed | Streaming parsers must inspect chunks for error payloads rather than trusting HTTP 2008 |
| **402 (Transient Budget)**6 | openrouter\_in\_flight\_budget | Estimated cost of active paid requests exceeds balance ratio | Honor Retry-After header and retry6 |
| **402 (Balance / Key Cap)**6 | openrouter\_credits or openrouter\_key\_limit | Negative account balance (blocks :free models too) or exhausted key limit | Fail fast; do not retry—add credits or raise key cap10 |
| **403 (Budget / Guardrail)**13 | Org/workspace budgets or guardrail block | Admin spend cap reached (effective\_budget) or prompt-injection Block rule triggered | Fail fast; inspect budgets on GET /api/v1/key or guardrail rules13 |
| **408 (Gateway Timeout)**14 | OpenRouter gateway (per TrueFoundry test) | OpenRouter timed out waiting on upstream generation | Bounded exponential backoff with jitter or model switch10 |

By comparison, TrueFoundry's two-week 2026 gateway evaluation found zero rejections, queuing, or substantial median time-to-first-token degradation on credit-billed paid requests across 1, 4, 8, and 16 concurrent requests in flight14. OpenRouter's own tutorial similarly documented resolving an upstream-throttled google/gemma-4-31b-it:free failure via its paid DeepInfra variant for \$0.00000376, and Teamday recorded four small paid completions costing \$0.00004 total9. While the specific per-sweep cost estimates for claude-haiku-5.5 and llama-3.3-70b-instruct in your baseline reference are not independently verified in OpenRouter's retrieved free-tier documentation, these empirical examples confirm that tiny paid balances bypass free-tier congestion at near-zero cost.

## **Model Performance, Latency, and Tool-Calling Divergence**

OpenRouter's free-models leaderboard (/collections/free-models, updated December 2026\) ranks models strictly by trailing 7-day token volume processed—measuring adoption rather than benchmark quality or reliability5. Across late-2026 free endpoints, both capability and upstream congestion vary widely. In Teamday's daily benchmark (October 28 to mid-November 2026, paced at one call every 3.5 seconds and ≤32 RPD—safely below OpenRouter's caps), liquid/lfm-3-1.7b:free suffered 6 upstream 429s in 18 requests and recursive/flint-v1.0:free hit 2 in 38 (prior to the December 2, 2026 release of recursive/flint-v1.1:free), while cohere/north-mini-code:free and dots-studio/dots-3-note-preview:free recorded zero 429s across 38 requests9.

| Model ID (late 2026\) | Architecture & Context | Uptime & Speed (NVIDIA Host) | Tail E2E Latency | Tool-Call Telemetry & Structured Behavior | Benchmarks & Operational Role |
| :---- | :---- | :---- | :---- | :---- | :---- |
| nvidia/nemotron-3.5-lightning:free11 | 30B MoE (3B active); 1.0M context (paid base: 262K25) | 99.65% uptime; p50 0.53s TTFT; p50 112 tok/s | p50: 4.43s; p95: 49.66s; p99: 134.51s | 5.29% avg tool-call error rate (OpenRouter); passes PydanticAI gating *(baseline)* | GPQA Diamond 74.3%, AA-LCR 60.3%, τ³-Banking 8.9%; fast Tier-1 fallback & high-throughput triage11 |
| nvidia/nemotron-3-ultra-550b-a55b:free12 | 550B MoE (55B active); 1.0M context | 97.52% host uptime (99.99% 3d availability); p50 1.56s TTFT; p50 37 tok/s | p50: 8.38s; p95: 86.97s; p99: 235.34s | 2.43% avg tool-call error rate (OpenRouter); 0% PydanticAI gating *(baseline)* | GPQA Diamond 86.1%, CorpFin v2 65.5%, SciCode 40.3%; deep Tier-2 unstructured synthesis12 |
| recursive/flint-v1.1:free24 | \~39.8B MoE (\~2.5B active); 262K context (Dec 2, 2026\) | Not published on listing | Not published on listing | v1.0 hit 2/38 upstream 429s in Teamday test9 | Lightweight MoE text model; monitor upstream pool congestion9 |
| google/gemma-4-26b-a4b-it:free / 31b-it:free6 | Gemma 4 open-weight; 262K context (26b-a4b) | Not published on listing | Not published on listing | Not published on listing | 31b-it:free documented hitting upstream 429s requiring paid fallback6 |
| minimax/minimax-m3:free28 | 1.0M context (May 31, 2026\) | Not published on listing | Not published on listing | Not published on listing | Long-context free alternative alongside NVIDIA's 1.0M-context models11 |

(Note: NVIDIA's nemotron-3.5 lineup on OpenRouter also provides free embedding, reranking, and vision-language endpoints such as nemotron-3.5-embed-1b:free, embed-8b:free, rerank-8b:free, and super-vl:free29.)  
NVIDIA's live performance telemetry reinforces two structural choices in your pipeline architecture. First, although nemotron-3-ultra-550b-a55b:free delivers stronger reasoning accuracy (86.1% GPQA Diamond and 77.4% AA-Omniscience Non-Hallucination Rate vs. 74.3% and 64.3% for Lightning)11, its **p99 end-to-end latency reaches 235.34 seconds** (with p95 at 86.97 seconds), and Lightning reaches 134.51 seconds at p9911. Background heartbeats (such as a 10-second ticker) are therefore essential to prevent orchestrator timeouts during tail synthesis runs. Second, OpenRouter lists "Structured output error rate" separately from "Tool call error rate" on model pages11, which helps explain why Ultra's 2.43% aggregate tool-call error rate coexists with your baseline's measured 0% pass rate in PydanticAI: strict schema parsers reject markdown-wrapped JSON text even when general tool-calling metrics look healthy. Keeping Ultra excluded from structured-gating fallback chains while confining it to unstructured Tier-2 synthesis behind validation/repair gates remains well supported.

## **Privacy, Data Retention, and Trust Boundaries**

Assessing data egress on OpenRouter requires separating **gateway-level handling** from **upstream provider policies**2. At the gateway, OpenRouter stores only request metadata (timestamps, model ID, token counts, latency) and performs zero logging of prompts or completions by default, except when content is flagged for potential CSAM review2. Two optional opt-in settings exist: **Private Input & Output Logging** (Beta, off by default, AES-256 encrypted in an isolated Google Cloud Storage project for at least 3 months, visible to org admins and key creators, and excluded from training)32, and **OpenRouter Use of Inputs/Outputs** (off by default, granting product-improvement rights for a 1% usage discount)32. Optional edge response caching (response-caching, default 300s TTL, max 24h) is scoped per API key and not used for training35.  
For :free models, the primary privacy risk resides with the **upstream model host**. OpenRouter categorizes endpoints into **Zero Data Retention (ZDR)** (no routine post-processing storage, no training), **Safety Retention** (provider or OpenRouter may retain any request—flagged or unflagged—solely to detect and prevent abuse, with no training), and **Retention and Training** (provider may store and train on data)2. Although OpenRouter excludes logging or training endpoints unless the account enables the training toggle in privacy settings2, free trial endpoints explicitly enforce data-collection terms on their model pages. Both nvidia/nemotron-3.5-lightning:free and nvidia/nemotron-3-ultra-550b-a55b:free warn users **not to upload confidential information or personal data** and specify that usage is **"logged for security purposes and to improve NVIDIA products and services"** under the NVIDIA API Trial Terms of Service11. Likewise, stealth free models like Tinsel Alpha operate specifically to collect feedback4.  
OpenRouter provides three technical controls to enforce data boundaries, though strict enforcement constrains :free model eligibility:

> 1. **ZDR Enforcement (provider.zdr: true or Guardrails):** Enforcing ZDR blocks endpoints that retain or train on data, with separate policy controls (allowSafetyRetentionGoogle and allowSafetyRetentionOther) determining whether Safety Retention endpoints remain eligible36. Enterprise accounts default to ZDR only for Google models, whereas standard accounts default to Allow Safety Retention36. Strict ZDR blocks free endpoints whose sole provider requires logging.  
> 2. **EU In-Region Routing (eu.openrouter.ai):** Available on self-serve Business and Enterprise accounts with a DPA and Standard Contractual Clauses, this endpoint decrypts API payloads in Europe and routes exclusively to EU/EEA, UK, or Swiss provider endpoints2.  
> 3. **Regex Prompt Injection Guardrails:** Workspace guardrails offer a free, low-latency regex detector (Flag, Redact, or Block) targeting English injection phrases, typoglycemia, and base64/hex/Unicode obfuscation—valuable for observability filtering, though OpenRouter emphasizes it is not a security boundary23.

## **Architectural Integration and Verification Probes**

OpenRouter's late-2026 developer ecosystem natively integrates **TypeSafe Jev** (typesafe/jev-1.13 on OpenRouter40, compared with jev-1.14.0 in your direct TypeSafe setup), complete with official cookbooks for gating tool calls, auto-approving agent permissions, and building Jev-verified cascades22. Calling Jev via OpenRouter uses the same typed Choice, Noul, and Score probability outputs without free-form text parsing and bills against your OpenRouter credits44. Even so, keeping Tier-1 Jev calls isolated on JEV\_BACKEND=typesafe (TYPESAFE\_API\_KEY) preserves fault isolation—preventing an OpenRouter negative-balance 402 or gateway outage from blocking local triage—while purchasing \$10 on OpenRouter remains worthwhile whenever you want to unlock 1,000 RPD for Tier-2 :free synthesis2.  
To align your runners and operational checks with OpenRouter's current specifications, apply the following hardening checklist:

> 1. **Switch key checks to GET /api/v1/key:** Replace legacy /api/v1/auth/key calls with GET /api/v1/key, ignore the deprecated rate\_limit field (-1), and inspect limit\_remaining, usage\_daily, and effective\_budget before starting batch sweeps13.  
> 2. **Lock fallback arrays to :free and isolate outputs:** Validate at startup that every slug in models ends with :free or equals openrouter/free to prevent paid fallback charges, and keep unverified free-model outputs out of frontier-only promotion buckets21.  
> 3. **Pace requests and branch on error metadata:** Space scheduled calls by at least 3 seconds to stay under the global 20 RPM ceiling8, parse error.metadata.limit\_source and provider\_code before retrying6, and inspect SSE chunks for finish\_reason: "error" on streamed completions8.

The updated verification probes below reflect OpenRouter's canonical key-introspection endpoint and strict :free inference calls3:

Bash  
\# 1\. Check key limits, daily usage, and budgets (canonical endpoint)  
curl \-s \-X GET https\://openrouter.ai/api/v1/key \\  
  \-H "Authorization: Bearer \$OPENROUTER\_API\_KEY"

\# 2\. Test Free Models Router without paid-fallback risk  
curl \-s \-X POST https\://openrouter.ai/api/v1/chat/completions \\  
  \-H "Authorization: Bearer \$OPENROUTER\_API\_KEY" \\  
  \-H "Content-Type: application/json" \\  
  \-d '{  
    "model": "openrouter/free",  
    "messages": \[{"role": "user", "content": "hi"}\],  
    "max\_tokens": 1  
  }'

\# 3\. Test strict :free-only fallback chain (never mix paid slugs into models\[\])  
curl \-s \-X POST https\://openrouter.ai/api/v1/chat/completions \\  
  \-H "Authorization: Bearer \$OPENROUTER\_API\_KEY" \\  
  \-H "Content-Type: application/json" \\  
  \-d '{  
    "models": \[  
      "nvidia/nemotron-3.5-lightning:free",  
      "nvidia/nemotron-3-ultra-550b-a55b:free"  
    \],  
    "messages": \[{"role": "user", "content": "Respond with OK."}\],  
    "max\_tokens": 5  
  }'

#### **Works cited**

> 1. Free Models Router \- Zero-Cost AI Inference \- OpenRouter, [https\://openrouter.ai/docs/guides/routing/routers/free-router](https://openrouter.ai/docs/guides/routing/routers/free-router)  
> 2. OpenRouter FAQ, [https\://openrouter.ai/docs/faq](https://openrouter.ai/docs/faq)  
> 3. Models API Reference \- List, Filter, and Sort AI Models on OpenRouter, [https\://openrouter.ai/docs/api\_reference/models](https://openrouter.ai/docs/api_reference/models)  
> 4. Compare AI Models: Pricing, Context & Benchmarks \| OpenRouter, [https\://openrouter.ai/models](https://openrouter.ai/models)  
> 5. Free AI Models on OpenRouter, [https\://openrouter.ai/collections/free-models](https://openrouter.ai/collections/free-models)  
> 6. LLM API Rate Limits: How to Fix OpenAI and Claude 429 Errors, [https\://openrouter.ai/blog/tutorials/llm-api-rate-limits/](https://openrouter.ai/blog/tutorials/llm-api-rate-limits/)  
> 7. Pricing \- OpenRouter, [https\://openrouter.ai/pricing](https://openrouter.ai/pricing)  
> 8. OpenRouter Rate Limits: RPM, Credits, and 429 Fixes (2026) \- Fast.io, [https\://fast.io/resources/openrouter-rate-limit/](https://fast.io/resources/openrouter-rate-limit/)  
> 9. OpenRouter Free Model Limits (Nov 2026): 50/Day, 20/Min \- Teamday, [https\://www\.teamday.ai/blog/openrouter-free-model-limits-2026](https://www.teamday.ai/blog/openrouter-free-model-limits-2026)  
> 10. OpenRouter 429 Rate Limits: What They Mean and How to Recover, [https\://nano-gpt.com/blog/openrouter-429-rate-limits-recovery](https://nano-gpt.com/blog/openrouter-429-rate-limits-recovery)  
> 11. Nemotron 3.5 Lightning (free) \- API Pricing & Benchmarks, [https\://openrouter.ai/nvidia/nemotron-3.5-lightning:free](https://openrouter.ai/nvidia/nemotron-3.5-lightning:free)  
> 12. Nemotron 3 Ultra (free) \- API Pricing & Benchmarks \| OpenRouter, [https\://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free](https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free)  
> 13. API Credit & Rate Limits \- Handle 402 and 429 Errors \- OpenRouter, [https\://openrouter.ai/docs/api\_reference/limits](https://openrouter.ai/docs/api_reference/limits)  
> 14. OpenRouter rate limits: your free tier depends on what you've, [https\://www\.truefoundry.com/blog/openrouter-rate-limits-your-free-tier-depends-on-what-youve-already-paid](https://www.truefoundry.com/blog/openrouter-rate-limits-your-free-tier-depends-on-what-youve-already-paid)  
> 15. OpenRouter free models: limits, expiry and fallbacks \- Requesty, [https\://www\.requesty.ai/blog/openrouter-free-models](https://www.requesty.ai/blog/openrouter-free-models)  
> 16. Management API Keys \- Programmatic Control of Your OpenRouter, [https\://openrouter.ai/docs/guides/overview/auth/management-api-keys](https://openrouter.ai/docs/guides/overview/auth/management-api-keys)  
> 17. Get current API key \- OpenRouter \| Documentation, [https\://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key)  
> 18. dsh-token-plan-quota/ROADMAP.md at main \- xinghe-1018 \- GitHub, [https\://github.com/xinghe-1018/dsh-token-plan-quota/blob/main/ROADMAP.md](https://github.com/xinghe-1018/dsh-token-plan-quota/blob/main/ROADMAP.md)  
> 19. dotfiles/CLAUDE.md at master · tom-doerr/dotfiles \- GitHub, [https\://github.com/tom-doerr/dotfiles/blob/master/CLAUDE.md](https://github.com/tom-doerr/dotfiles/blob/master/CLAUDE.md)  
> 20. Win-CodexBar/CHANGELOG.md at main \- GitHub, [https\://github.com/nesszer/Win-CodexBar/blob/main/CHANGELOG.md](https://github.com/nesszer/Win-CodexBar/blob/main/CHANGELOG.md)  
> 21. Free Variant \- Free Model Access \- OpenRouter, [https\://openrouter.ai/docs/guides/routing/model-variants/free](https://openrouter.ai/docs/guides/routing/model-variants/free)  
> 22. Free Models Router \- OpenRouter, [https\://openrouter.ai/docs/cookbook/get-started/free-models-router-playground](https://openrouter.ai/docs/cookbook/get-started/free-models-router-playground)  
> 23. Prompt Injection Detection \- Guardrail Regex Patterns \- OpenRouter, [https\://openrouter.ai/docs/guides/features/guardrails/prompt-injection](https://openrouter.ai/docs/guides/features/guardrails/prompt-injection)  
> 24. Flint 1.1 (free) \- API Pricing & Providers \- OpenRouter, [https\://openrouter.ai/recursive/flint-v1.1:free](https://openrouter.ai/recursive/flint-v1.1:free)  
> 25. Nemotron 3.5 Lightning \- API Pricing & Benchmarks \- OpenRouter, [https\://openrouter.ai/nvidia/nemotron-3.5-lightning](https://openrouter.ai/nvidia/nemotron-3.5-lightning)  
> 26. Flint \- API Pricing & Providers \| OpenRouter, [https\://openrouter.ai/models/recursive/flint-v1.0](https://openrouter.ai/models/recursive/flint-v1.0)  
> 27. Gemma 4 26B A4B (free) \- API Pricing & Benchmarks \| OpenRouter, [https\://openrouter.ai/google/gemma-4-26b-a4b-it:free](https://openrouter.ai/google/gemma-4-26b-a4b-it:free)  
> 28. MiniMax M3 \- API Pricing & Benchmarks \- OpenRouter, [https\://openrouter.ai/minimax/minimax-m3:free](https://openrouter.ai/minimax/minimax-m3:free)  
> 29. Nvidia API and Models \- OpenRouter, [https\://openrouter.ai/nvidia](https://openrouter.ai/nvidia)  
> 30. Nemotron 3.5 Content Safety \- API Pricing & Providers \- OpenRouter, [https\://openrouter.ai/nvidia/nemotron-3.5-content-safety](https://openrouter.ai/nvidia/nemotron-3.5-content-safety)  
> 31. Provider Logging \- Provider Data Retention Policies \- OpenRouter, [https\://openrouter.ai/docs/guides/privacy/provider-logging](https://openrouter.ai/docs/guides/privacy/provider-logging)  
> 32. Data Collection \- OpenRouter Privacy, [https\://openrouter.ai/docs/guides/privacy/data-collection](https://openrouter.ai/docs/guides/privacy/data-collection)  
> 33. Enterprise Quickstart \- OpenRouter for Organizations, [https\://openrouter.ai/docs/cookbook/get-started/enterprise-quickstart](https://openrouter.ai/docs/cookbook/get-started/enterprise-quickstart)  
> 34. Input & Output Logging \- Privately Store Prompts and Completions, [https\://openrouter.ai/docs/guides/features/input-output-logging](https://openrouter.ai/docs/guides/features/input-output-logging)  
> 35. Cache Identical API Responses \- OpenRouter, [https\://openrouter.ai/docs/guides/features/response-caching](https://openrouter.ai/docs/guides/features/response-caching)  
> 36. Zero Data Retention \- How OpenRouter gives you control over your, [https\://openrouter.ai/docs/guides/features/zdr](https://openrouter.ai/docs/guides/features/zdr)  
> 37. UpdateGuardrailRequest \- OpenRouter \| Documentation, [https\://openrouter.ai/docs/client-sdks/typescript/models/updateguardrailrequest](https://openrouter.ai/docs/client-sdks/typescript/models/updateguardrailrequest)  
> 38. Guardrail \- OpenRouter \| Documentation, [https\://openrouter.ai/docs/client-sdks/python/components/guardrail](https://openrouter.ai/docs/client-sdks/python/components/guardrail)  
> 39. OpenRouter Quickstart Guide, [https\://openrouter.ai/docs/quickstart](https://openrouter.ai/docs/quickstart)  
> 40. Auto-Approve Coding Agent Permission Prompts with Jev, [https\://openrouter.ai/docs/cookbook/coding-agents/auto-approve-permission-prompts-with-jev](https://openrouter.ai/docs/cookbook/coding-agents/auto-approve-permission-prompts-with-jev)  
> 41. Gate Agent Tool Calls with Jev \- OpenRouter, [https\://openrouter.ai/docs/cookbook/building-agents/gate-tool-calls-with-jev](https://openrouter.ai/docs/cookbook/building-agents/gate-tool-calls-with-jev)  
> 42. Cut LLM Cost with a Jev-Verified Cascade \- OpenRouter, [https\://openrouter.ai/docs/cookbook/evaluate-and-optimize/jev-verified-cascade](https://openrouter.ai/docs/cookbook/evaluate-and-optimize/jev-verified-cascade)  
> 43. Jev SDK for TypeScript and Python (TypeSafe SDK) \- OpenRouter, [https\://openrouter.ai/docs/guides/community/typesafe-sdk](https://openrouter.ai/docs/guides/community/typesafe-sdk)  
> 44. Jev Tutorial \- Make Your First Decision Call on OpenRouter, [https\://openrouter.ai/docs/guides/community/jev-tutorial](https://openrouter.ai/docs/guides/community/jev-tutorial)  
> 45. GetCurrentKeyData \- OpenRouter \| Documentation, [https\://openrouter.ai/docs/client-sdks/typescript/models/operations/getcurrentkeydata](https://openrouter.ai/docs/client-sdks/typescript/models/operations/getcurrentkeydata)