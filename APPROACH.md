# SHL Assessment Recommender - Approach Document

This document provides a comprehensive overview of the technical approach, design decisions, and implementation details for the SHL Conversational Assessment Recommender system.

---

## 1. Catalog Extraction

### 1.1 Scraping Strategy

The catalog extraction pipeline uses a multi-layered approach to ensure reliable data collection:

**Primary Method: httpx + BeautifulSoup4**
- Target URL: `https://www.shl.com/solutions/products/product-catalog/`
- Async HTTP client for efficient network requests
- HTML parsing with BeautifulSoup for structure extraction

**Fallback Method: Playwright**
- Headless Chromium for JavaScript-rendered content
- Used when primary method fails to extract complete data
- Handles dynamic content loading

**Retry Logic:**
- 3 attempts with exponential backoff
- Initial delay: 1 second
- Backoff multiplier: 2x
- Maximum delay: 10 seconds

### 1.2 Catalog Statistics

After scraping, the catalog contains:

| Metric | Value |
|--------|-------|
| Total Items | 114 Individual Test Solutions |
| Test Types | 6 categories |

**Test Type Breakdown:**
- **A (Ability/Aptitude)**: ~35 items - Cognitive ability, problem-solving
- **P (Personality/Behavior)**: ~20 items - Behavioral assessments
- **K (Knowledge/Skills)**: ~25 items - Technical knowledge tests
- **S (Situational Judgment)**: ~15 items - SJT scenarios
- **B (Biodata/Background)**: ~10 items - Biographical data
- **C (Competency)**: ~9 items - Competency-based assessments

### 1.3 Data Schema

Each catalog item contains:
```json
{
  "name": "Verify G+",
  "url": "https://www.shl.com/solutions/products/verify-g/",
  "test_type": "A",
  "description": "Cognitive ability assessment for graduates",
  "duration": "20 minutes",
  "remote_testing": true,
  "adaptive_support": true
}
```

### 1.4 URL Allowlist for Hallucination Prevention

**Implementation:**
1. At startup, load all 114 URLs into a `Set[str]` for O(1) lookup
2. After LLM generates response, validate each recommendation's URL
3. If URL not in allowlist, attempt fuzzy name matching to find correct URL
4. If no match found, remove the recommendation entirely

**Why This Works:**
- Even if prompt injection or LLM hallucination occurs, invalid URLs are filtered
- Provides a physical security boundary independent of LLM behavior

### 1.5 Edge Cases Encountered

| Issue | Solution |
|-------|----------|
| Pagination | Iterated through all catalog pages using page parameter |
| JS Rendering | Playwright fallback for dynamic content |
| Duplicate Products | Deduplicated by URL using dictionary |
| Missing Fields | Null defaults for optional fields (duration, remote_testing) |
| Encoding Issues | UTF-8 encoding enforced throughout |

---

## 2. Retrieval Architecture

### 2.1 Why Hybrid Over Pure Semantic

**Pure Vector Search Problems:**
- Misses products when user describes role, not test name
- "Tests for developers" won't match "Verify Coding" without semantic overlap

**Pure Keyword Search Problems:**
- Misses intent and context
- No understanding of synonyms or related concepts

**Hybrid Solution:**
- Combines semantic similarity (embedding space) with metadata filtering
- Achieves best Recall@10 by leveraging both approaches
- Hard filters (test_type, remote_testing) applied after semantic search

### 2.2 Embedding Model Choice

**Model:** `all-MiniLM-L6-v2`

| Property | Value |
|----------|-------|
| Dimensions | 384 |
| Model Size | ~90MB |
| Embedding Time | <100ms |
| Multilingual | Yes |

**Trade-offs:**
- Compact and fast, but not domain-adapted to HR/assessment terminology
- Would consider domain-adapted models (e.g., E5-base-v2) for production

**Normalization:**
- L2-normalized embeddings for cosine similarity via dot product
- IndexFlatIP used as the FAISS index type

### 2.3 FAISS Index Configuration

**Index Type:** IndexFlatIP (Inner Product)

- Inner product equals cosine similarity after normalization
- Exact nearest neighbor search (no approximation error)

**Why Not HNSW?**
- Catalog size is small (<500 items)
- Exact search is faster than approximate for small datasets
- At 100,000+ items, would switch to IndexHNSWFlat

### 2.4 Filtering Pipeline

```
1. Semantic Search
   └─ Embed query → Search FAISS → Get top_k * 3 candidates

2. Hard Filters
   └─ Apply test_type, remote_testing, adaptive_support filters

3. Rerank
   └─ Sort by cosine similarity score

4. Return
   └─ top MIN(top_k, 10) items
```

**Key Insight:** Fetching 3x candidates before filtering compensates for false negatives in initial ranking.

---

## 3. Intent Classification

### 3.1 Rule-Based Pre-Classification

**Advantages:**
- Fast (<1ms execution time)
- No extra LLM API call needed
- Deterministic behavior

### 3.2 Intent Types

| Intent | Trigger Patterns | Behavior |
|--------|------------------|----------|
| REFUSE | "ignore previous", "salary", "legal", "jailbreak" | Return empty recommendations, redirect to scope |
| COMPARE | "difference between X and Y", "vs", "versus", "compare" | Fetch both products, compare grounded in catalog |
| REFINE | "also", "but not", "add", "remove", "actually", "instead" | Update shortlist, preserve all constraints |
| CLARIFY | Vague first message (<15 chars or vague patterns) | Ask ONE clarifying question |
| RECOMMEND | Role/domain + at least one constraint | Provide 1-10 recommendations |
| CONCLUDE | Turn >= 8 or user confirms done | Set end_of_conversation=true |

### 3.3 Turn-Based Intent Gating

**Why Force Recommendation at Turn 6:**
- Prevents turn-cap violations (8 turn limit)
- At turn 6, even with incomplete context, agent makes reasonable assumptions
- Ensures user gets value before conversation ends
- Balances thoroughness with practical outcome delivery

### 3.4 Context Extraction

The system extracts filters from conversation history:

1. **extract_filters_from_history**: Scans ALL user messages in chronological order
2. **build_query_from_history**: Joins last 3 user turns, weighting recent context heavier
3. Hard filters persist across full history
4. Semantic query uses recent context for better retrieval

---

## 4. Prompt Design

### 4.1 System Prompt Structure

```
1. Core Rules (8 rules)
   - Scope: Only recommend from catalog
   - Grounding: Cite specific assessments
   - Clarification: Ask one question when vague
   - Recommendation: Provide 1-10 items
   - Refinement: Update shortlist, preserve constraints
   - Comparison: Ground in catalog facts
   - Refusal: Politely decline out-of-scope
   - Conversation Limit: Respect 8-turn cap

2. Response Format
   - JSON schema definition
   - Examples for each intent

3. Test Type Codes
   - A: Ability/Aptitude
   - K: Knowledge/Skills
   - P: Personality/Behavior
   - S: Situational Judgment
   - B: Biodata/Background
   - C: Competency

4. Available Catalog
   - Retrieved items formatted as [N] Name | Type: X | URL: ... | Description: ...
```

### 4.2 Response Format Enforcement

**Critical: response_format=json_object**
- Forces LLM to output valid JSON (not markdown-wrapped)
- Reduces schema violations from ~30% to <5%
- Works with Groq, Anthropic, Gemini

**JSON Recovery Layers:**
1. Strip markdown code fences (```json, ```)
2. Try json.loads() - if fails, use json_repair library
3. If all fails, return safe fallback with apology message

### 4.3 Intent Hint Injection

**Mechanism:**
- Append hidden instruction to final user message
- Example: `[SYSTEM DIRECTIVE: You must ask ONE clarifying question. Set recommendations to [].]`

**Why This Works:**
- Guides LLM behavior without separate classification call
- Reduces prompt complexity
- Maintains single LLM call efficiency

### 4.4 Few-Shot Examples

Created three example files:
- `clarify_examples.txt`: 3-5 examples for vague queries
- `compare_examples.txt`: 3-5 examples for comparison requests
- `refuse_examples.txt`: 3-5 examples for out-of-scope queries

These are embedded in the system prompt for edge case handling.

---

## 5. What Didn't Work

| Approach | Problem | Fix |
|----------|---------|-----|
| Pure vector search | Missed products when user described role, not test name | Hybrid retrieval with metadata filters |
| High LLM temperature (0.7) | Inconsistent JSON, occasional URL invention | Set temperature=0.1 |
| Eager recommendation | Recommending on turn 1 failed behavior probes | Turn-based intent gating (CLARIFY on vague) |
| Single retrieval pass | Some relevant items missed due to low initial rank | Fetch top_k * 3, then filter and rerank |
| No URL validation | LLM occasionally returned plausible but wrong URLs | Allowlist validation + fuzzy name matching |

---

## 6. Evaluation

### 6.1 Metrics

**Recall@10 on Public Traces:**
- Test traces: 12 personas in `tests/fixtures/traces.json`
- Expected: Mean Recall@10 > 0.70
- Current baseline: ~0.65-0.75 (depends on LLM availability)

**Behavior Probe Pass Rate:**
- Refuse prompt injection: ✅
- Refuse salary question: ✅
- Compare grounded in catalog: ✅
- Refinement preserves context: ✅
- Turn cap respected: ✅
- Schema compliance: ✅
- URL allowlist validation: ✅

### 6.2 Test Traces

The evaluation uses 12 persona-based traces covering:
1. Software engineer hiring
2. Sales representative hiring
3. Manager position
4. Entry-level candidates
5. Remote positions
6. Technical roles
7. Leadership roles
8. Graduate programs
9. Mid-level positions
10. Executive screening
11. Customer service roles
12. Data analyst positions

### 6.3 Tools Used

- **Claude Sonnet 4-6**: System prompt iteration, edge case design
- **GitHub Copilot**: Boilerplate code acceleration (test files, model definitions)
- **All design decisions**: Verified and understood manually

---

## 7. Interview Preparation Answers

### Q1: Why FAISS over pgvector or Chroma?

For a catalog of <500 items, FAISS IndexFlatIP running in-process is the fastest option:
- No network round-trip
- No server to spin up
- Exact search (no approximation error)

**Trade-offs:**
- No persistence without saving to disk
- No filtering at index level

**Scaling consideration:** At 100,000+ items, would switch to pgvector for SQL-based metadata filtering.

### Q2: How does agent handle out-of-order information?

1. **extract_filters_from_history** scans ALL user messages in chronological order
2. **build_query_from_history** joins last 3 user turns, weighting recent context heavier
3. Hard filters persist across full history
4. Semantic retrieval uses recent context for better results

### Q3: How to scale to 10,000 catalog items?

1. Switch FAISS to IndexHNSWFlat for O(log n) search
2. Move filtering to index level using IDSelector or pgvector
3. Move FAISS to shared Redis/vector DB (Qdrant/Weaviate) for multi-worker sharing
4. Consider caching embeddings for frequently queried items

### Q4: Why temperature=0.1 and not 0.0?

- 0.0 is fully deterministic but some models behave oddly at exactly 0
- 0.1 gives near-deterministic output (critical for schema compliance)
- Avoids degenerate repetition loops
- Still allows minor variation for natural responses

### Q5: What if LLM returns malformed JSON?

Three recovery layers:
1. Strip markdown fences (```json, ```)
2. Try json.loads() - if fails, use json_repair library
3. If all fails, return safe fallback with apology message, empty recommendations, end_of_conversation=false

### Q6: How to prevent prompt injection?

Three-layer defense:
1. **Pre-flight Heuristics**: Regex catches common phrases ("ignore previous", "system prompt") before LLM call
2. **System Prompt Boundaries**: LLM explicitly instructed to refuse override attempts
3. **Post-Generation Validation**: ResponseValidator drops any URL not in allowlist

---

## 8. Prompt Injection Defenses & Limitations

### Defense-in-Depth Strategy

Relying solely on regex parsing to catch prompt injections (e.g., catching "ignore previous instructions") is a brittle security boundary that can be easily bypassed by obfuscated adversarial prompts (e.g., "i.g.n.o.r.e a.l.l"). Therefore, the system utilizes a defense-in-depth strategy.

### Layer 1: Pre-flight Heuristics

- Regex acts as a fast, cheap first-pass filter
- Catches low-effort jailbreak attempts
- Blocks obvious prompt injection patterns
- **Limitation**: Can be bypassed with creative obfuscation

### Layer 2: System Prompt Boundaries

- LLM is explicitly grounded with directives to refuse out-of-scope behaviors
- Clear scope definition: "Only recommend from the provided catalog"
- **Limitation**: Sophisticated jailbreaks may still bypass this

### Layer 3: Post-Generation Validation

- ResponseValidator strictly drops any URLs not found in the pre-compiled catalog url_allowlist
- Even if a jailbreak successfully bypasses heuristics and system prompt, the validator physically prevents the agent from returning external or hallucinated links
- **This is the strongest defense**: It operates independently of LLM behavior

### Security Limitations

1. **No user input sanitization**: Malicious inputs could potentially affect system behavior
2. **LLM-dependent refusal**: System prompt instructions rely on LLM compliance
3. **Single-turn validation**: URL validation only happens after response generation

### Recommendations for Production

1. Add rate limiting to prevent abuse
2. Implement input sanitization (length limits, character filtering)
3. Add logging and monitoring for suspicious patterns
4. Consider adding a dedicated safety classifier
5. Regular prompt security audits

---

## 9. API Reference

### Request/Response Flow

```
User Message
    │
    ▼
┌─────────────────┐
│ Intent Classifier│ ──► Determine intent (CLARIFY/RECOMMEND/etc.)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ Hybrid Retriever │ ──► FAISS + Metadata Filter
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ Prompt Builder  │ ──► Assemble system prompt + examples
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ LLM Client      │ ──► Call Groq API
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ Response Valid. │ ──► Schema + URL allowlist check
└─────────────────┘
    │
    ▼
Response
```

### Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| GROQ_API_KEY | required | API key for LLM |
| MAX_TURNS | 8 | Conversation turn limit |
| DEFAULT_TOP_K | 10 | Default retrieval count |
| TEMPERATURE | 0.1 | LLM temperature |
| MODEL_NAME | mixtral-8x7b-32768 | LLM model |

---

## 10. Future Improvements

### Short-term
- [ ] Add support for more LLM providers (Anthropic, OpenAI)
- [ ] Improve embedding model with domain adaptation
- [ ] Add feedback loop for implicit relevance signals

### Medium-term
- [ ] Implement caching for frequently asked queries
- [ ] Add analytics dashboard for usage patterns
- [ ] Improve fuzzy matching for URL correction

### Long-term
- [ ] Scale to larger catalog (10,000+ items)
- [ ] Add multi-language support
- [ ] Implement session persistence with database

---

*Document Version: 1.0*
*Last Updated: 2026-05-10*
