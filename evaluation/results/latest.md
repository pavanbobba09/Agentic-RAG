# Conversational-Memory RAG Evaluation

- Generated: `2026-07-31T01:32:09.503373+00:00`
- Git commit: `6b161089b29f9db625a7dcb597d03cc24a387f70`
- Embedding model: `all-MiniLM-L6-v2`
- Answer model: `openai/gpt-oss-20b`
- Judge model: `openai/gpt-oss-20b`
- Retrieval stage: `candidate_distance`
- Cases: `6`

## Aggregate metrics

| Metric | Score |
| --- | ---: |
| Recall@5 | 1.000 |
| MRR | 0.900 |
| Faithfulness | not run |
| Answer relevance | not run |

## Results by category

| Category | Recall@k | MRR | Faithfulness | Answer relevance |
| --- | ---: | ---: | ---: | ---: |
| assistant-trust | 1.000 | 1.000 | not run | not run |
| document-only | 1.000 | 1.000 | not run | not run |
| follow-up | 1.000 | 0.500 | not run | not run |
| message-only | 1.000 | 1.000 | not run | not run |
| mixed-source | 1.000 | 1.000 | not run | not run |
| no-answer | not run | not run | not run | not run |

The benchmark contains synthetic fixtures only. Reports contain aggregate metrics and fixture identifiers, never local conversation text.
