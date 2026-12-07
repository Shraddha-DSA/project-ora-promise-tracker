Dataset: 160 messages ({'whatsapp': 102, 'email': 23, 'call': 35}), 47 gold promises, 43 gold closure events (synthetic).
Hardware: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel | 12 logical CPUs | None GB RAM | Python 3.11.7 | Windows-10-10.0.26200-SP0

### Headline results
| System | Extract P | Extract R | Extract F1 [95% CI] | Close P | Close R | Close F1 (rule linker, end-to-end) | Close F1 (LLM linker) | Median ms/msg | p95 ms | $ / 1,000 msgs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules (regex baseline) | 0.851 | 0.851 | 0.851 [0.752-0.924] | 0.943 | 0.767 | 0.846 | n/a | 0.0 | 0.1 | $0 |
| ollama:qwen2.5:1.5b | 0.292 | 0.702 | 0.412 [0.310-0.508] | 0.865 | 0.744 | 0.800 | 0.455 | 9942.9 | 12305.6 | n/a |

### Detail
| System | Strict F1 | Owner acc | Counterparty acc | Action token-F1 | Due exact | Due exact (gold has due) | Close F1 oracle promises (rule / LLM) | Tokens in / out per msg | Cache replay | Throughput msg/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules (regex baseline) | 0.830 | 1.000 | 0.900 | 0.651 | 0.950 | 0.941 | 0.988 / n/a | 0 / 0 | 0% | 22606.5 |
| ollama:qwen2.5:1.5b | 0.175 | 0.825 | 0.825 | 0.792 | 0.925 | 0.941 | 0.988 / n/a | 614 / 48 | 100% | 3088.9 |

Gate (cheap pre-filter, optional `--gate`): passes 76/160 messages to the model and keeps 45/45 gold-promise messages.

Metric definitions: Extract P/R/F1 = relaxed event match (same message, span IoU >= 0.5, same owner); strict = exact normalised span + owner. Close = exact (promise, evidence message, status) match; end-to-end maps predicted promises to gold only by span overlap on their own message (no gold ids). 'Oracle promises' feeds gold promises to the linker to isolate linking quality.

- ollama:qwen2.5:1.5b: cost n/a -- API $0; set --local-watts and --kwh-price for an electricity estimate
- ollama:qwen2.5:1.5b: 100% of calls replayed from cache; latency shown is the ORIGINAL measured latency.
- ollama:qwen2.5:1.5b: span repaired x5
- ollama:qwen2.5:1.5b: dropped x28

**rules (regex baseline)** recall by gold tag: absolute_date 1/1, code_mixed 1/1, collective_we 0/1, context_action 6/8, context_due 1/2, dropped_subject 2/2, elliptical 0/1, event_trigger 5/6, hinglish 10/13, multi_promise 3/4, proxy 0/1, relative_date 27/31, relative_time 5/5, resolves_unowned 1/1  
**rules (regex baseline)** false positives on hard negatives: cancel_msg 0/1, closing_neg 0/3, hedge 0/8, hinglish 0/2, not_a_commitment 0/1, request 0/9, reschedule 1/3, sarcasm 2/3, self_cancel 1/1, third_party_plan 0/2, third_party_prediction 0/1, unowned 0/4  
**rules (regex baseline)** closing recall by status (rule linker, e2e): done 25/34, cancelled 5/6, rescheduled 3/3  
**ollama:qwen2.5:1.5b** recall by gold tag: absolute_date 0/1, code_mixed 1/1, collective_we 0/1, context_action 6/8, context_due 0/2, dropped_subject 1/2, elliptical 1/1, event_trigger 3/6, hinglish 9/13, multi_promise 3/4, proxy 0/1, relative_date 24/31, relative_time 5/5, resolves_unowned 0/1  
**ollama:qwen2.5:1.5b** false positives on hard negatives: cancel_msg 0/1, closing_neg 3/3, hedge 6/8, hinglish 1/2, not_a_commitment 1/1, request 6/9, reschedule 3/3, sarcasm 3/3, self_cancel 1/1, third_party_plan 2/2, third_party_prediction 1/1, unowned 4/4  
**ollama:qwen2.5:1.5b** closing recall by status (rule linker, e2e): done 26/34, cancelled 4/6, rescheduled 2/3  
