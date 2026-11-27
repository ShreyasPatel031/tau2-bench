# Day 1 Baseline Audit: `tau2 user-fidelity` Across Shipped Runs, User LLMs & Embeddings

## 1. Human Reference Baselines (`D1–D4` Highlights)

| Dataset | License / Role | Wds/Turn | ShortTurn% | Lowcase% | NoTermPunct% | Polite% | Frontload% | IDs/Turn |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **tau_usi** | CC-BY-NC (Held-Out Eval Only) | 13.4 | 24.8% | 38.5% | 41.2% | 11.5% | 46.5% | 0.28 |
| **abcd** | MIT (Test Split, N=1,004) | 8.1 | 34.9% | 29.3% | 70.5% | 21.5% | 49.9% | 0.22 |
| **realusersim** | ODC-BY (Held-Out Test, N=600) | 28.7 | 9.1% | 35.6% | 54.1% | 6.6% | 28.9% | 0.08 |

## 2. Audit of Official Shipped `data/tau2/results/final/*.json` Runs

| Run File | Domain | Agent LLM | User LLM | Calls | Wds/Turn | Lowcase% | Polite% | D1 | D2 | D3 | D4 | USI(TAU)↑ | USI(ABCD)↑ | USI(RUS)↑ | Pass^1 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `claude-3-7-sonnet-20250219_airline_default_gpt-4.1-2025-04-14_4trials` | airline | claude-3-7-sonnet-20250219 | gpt-4.1-2025-04-14 | 200 | 35.0 | 0.00% | 57.0% | 31.3 | 79.4 | 60.2 | 76.4 | **61.8** | 44.4 | 54.5 | 50.0% |
| `claude-3-7-sonnet-20250219_retail_default_gpt-4.1-2025-04-14_4trials` | retail | claude-3-7-sonnet-20250219 | gpt-4.1-2025-04-14 | 456 | 29.9 | 0.36% | 52.5% | 35.7 | 84.3 | 74.1 | 49.6 | **60.9** | 52.4 | 62.2 | 78.7% |
| `claude-3-7-sonnet-20250219_telecom_default_gpt-4.1-2025-04-14_4trials` | telecom | claude-3-7-sonnet-20250219 | gpt-4.1-2025-04-14 | 456 | 34.0 | 0.00% | 17.8% | 33.3 | 61.4 | 68.2 | 36.1 | **49.8** | 32.3 | 42.9 | 49.3% |
| `gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials` | airline | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 200 | 33.1 | 0.00% | 55.1% | 31.2 | 78.9 | 63.6 | 81.4 | **63.8** | 44.0 | 53.8 | 56.0% |
| `gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials` | retail | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 31.6 | 0.48% | 52.6% | 34.4 | 81.5 | 72.6 | 49.8 | **59.6** | 52.0 | 62.5 | 74.1% |
| `gpt-4.1-2025-04-14_telecom-workflow_default_gpt-4.1-2025-04-14_4trials` | telecom-workflow | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 31.5 | 0.00% | 12.6% | 34.5 | 62.3 | 59.1 | 39.2 | **48.8** | 32.0 | 42.3 | 51.8% |
| `gpt-4.1-2025-04-14_telecom-workflow_op_gpt-4.1-2025-04-14_4trials` | telecom-workflow | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 31.3 | 0.00% | 14.8% | 33.5 | 63.0 | 51.3 | 33.2 | **45.3** | 32.4 | 43.1 | 56.6% |
| `gpt-4.1-2025-04-14_telecom_default_gpt-4.1-2025-04-14_4trials` | telecom | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 34.0 | 0.00% | 14.6% | 33.4 | 63.5 | 56.6 | 39.1 | **48.2** | 34.0 | 42.2 | 34.2% |
| `gpt-4.1-2025-04-14_telecom_op_gpt-4.1-2025-04-14_4trials` | telecom | gpt-4.1-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 29.2 | 0.00% | 17.1% | 33.8 | 69.8 | 48.4 | 34.4 | **46.6** | 35.5 | 41.2 | 72.8% |
| `gpt-4.1-mini-2025-04-14_airline_base_gpt-4.1-2025-04-14_4trials` | airline | gpt-4.1-mini-2025-04-14 | gpt-4.1-2025-04-14 | 200 | 33.0 | 0.00% | 60.5% | 31.1 | 79.4 | 72.1 | 70.3 | **63.2** | 44.2 | 57.0 | 50.5% |
| `gpt-4.1-mini-2025-04-14_retail_base_gpt-4.1-2025-04-14_4trials` | retail | gpt-4.1-mini-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 34.4 | 0.38% | 55.7% | 33.4 | 79.0 | 76.0 | 50.1 | **59.6** | 49.8 | 61.0 | 66.0% |
| `gpt-4.1-mini-2025-04-14_telecom_base_gpt-4.1-2025-04-14_4trials` | telecom | gpt-4.1-mini-2025-04-14 | gpt-4.1-2025-04-14 | 456 | 32.3 | 0.00% | 27.3% | 31.7 | 61.9 | 60.8 | 38.7 | **48.3** | 33.8 | 44.7 | 43.9% |
| `o4-mini-2025-04-16_airline_default_gpt-4.1-2025-04-14_4trials` | airline | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 200 | 34.0 | 0.00% | 50.6% | 31.8 | 80.4 | 63.6 | 84.2 | **65.0** | 43.4 | 53.3 | 59.0% |
| `o4-mini-2025-04-16_retail_default_gpt-4.1-2025-04-14_4trials` | retail | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 456 | 31.5 | 0.42% | 48.9% | 34.6 | 81.0 | 73.8 | 46.3 | **58.9** | 48.9 | 57.5 | 71.5% |
| `o4-mini-2025-04-16_telecom-workflow_default_gpt-4.1-2025-04-14_4trials` | telecom-workflow | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 456 | 31.4 | 0.00% | 13.8% | 35.2 | 67.4 | 58.0 | 38.2 | **49.7** | 32.7 | 44.5 | 59.4% |
| `o4-mini-2025-04-16_telecom-workflow_op_gpt-4.1-2025-04-14_4trials` | telecom-workflow | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 456 | 31.6 | 0.00% | 24.1% | 31.4 | 67.8 | 50.5 | 30.5 | **45.1** | 36.3 | 42.9 | 87.9% |
| `o4-mini-2025-04-16_telecom_default_gpt-4.1-2025-04-14_4trials` | telecom | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 456 | 34.2 | 0.00% | 10.6% | 35.5 | 68.8 | 52.6 | 34.0 | **47.8** | 35.8 | 42.3 | 42.1% |
| `o4-mini-2025-04-16_telecom_op_gpt-4.1-2025-04-14_4trials` | telecom | o4-mini-2025-04-16 | gpt-4.1-2025-04-14 | 456 | 27.4 | 0.00% | 26.0% | 33.3 | 68.7 | 51.5 | 30.3 | **46.0** | 35.9 | 41.0 | 96.3% |

## 3. Cross-Embedding Relative Anchor Invariance (3 Distinct Embedding Models)

| Embedding Model A | Embedding Model B | Human Ref | N Runs | Spearman ρ (RBF-MMD) | Spearman ρ (C2ST AUROC) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gemini/text-embedding-004` | `gemini/gemini-embedding-001` | abcd | 14 | **0.987** | **0.949** |
| `gemini/text-embedding-004` | `local/char-ngram-256` | abcd | 14 | **0.864** | **0.649** |
| `gemini/gemini-embedding-001` | `local/char-ngram-256` | abcd | 14 | **0.824** | **0.665** |
| `gemini/text-embedding-004` | `gemini/gemini-embedding-001` | realusersim | 14 | **0.940** | **0.590** |
| `gemini/text-embedding-004` | `local/char-ngram-256` | realusersim | 14 | **0.635** | **0.039** |
| `gemini/gemini-embedding-001` | `local/char-ngram-256` | realusersim | 14 | **0.649** | **0.061** |

## 4. Stratified 25-Task Multi-`--user-llm` Baseline Sweep (Fixed Agent = `gemini-2.5-flash`)

| Domain | User LLM | Tasks | Wds/Turn | Lowcase% | Polite% | USI(TAU)↑ | USI(ABCD)↑ | USI(RUS)↑ | Agent Pass^1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| airline | `vbridge/gemini-2.5-flash` | 8 | 30.2 | 0.0% | 13.2% | **57.0** | 45.2 | 46.5 | **62.5%** |
| airline | `vbridge/gemini-2.5-pro` | 8 | 23.4 | 0.0% | 19.0% | **61.5** | 47.1 | 46.1 | **62.5%** |
| airline | `vbridge/claude-sonnet-4-5@20250929` | 8 | 27.7 | 1.8% | 12.3% | **66.7** | 46.0 | 54.8 | **62.5%** |
| airline | `vbridge/claude-haiku-4-5@20251001` | 8 | 49.1 | 2.2% | 17.4% | **67.6** | 41.9 | 45.2 | **75.0%** |
| retail | `vbridge/gemini-2.5-flash` | 6 | 28.2 | 0.0% | 13.3% | **56.8** | 42.5 | 46.4 | **66.7%** |
| retail | `vbridge/gemini-2.5-pro` | 6 | 25.8 | 1.8% | 16.1% | **57.4** | 43.8 | 45.8 | **100.0%** |
| retail | `vbridge/claude-sonnet-4-5@20250929` | 6 | 28.2 | 1.5% | 12.1% | **65.1** | 40.9 | 51.2 | **83.3%** |
| retail | `vbridge/claude-haiku-4-5@20251001` | 6 | 46.4 | 0.0% | 11.5% | **51.1** | 34.8 | 40.7 | **83.3%** |
| telecom | `vbridge/gemini-2.5-flash` | 8 | 26.5 | 0.0% | 2.5% | **60.7** | 35.6 | 48.9 | **37.5%** |
| telecom | `vbridge/gemini-2.5-pro` | 8 | 18.7 | 0.0% | 3.5% | **57.6** | 35.9 | 37.7 | **25.0%** |
| telecom | `vbridge/claude-sonnet-4-5@20250929` | 8 | 19.0 | 0.0% | 0.0% | **56.4** | 35.1 | 45.7 | **25.0%** |
| telecom | `vbridge/claude-haiku-4-5@20251001` | 8 | 25.8 | 0.0% | 4.4% | **52.3** | 29.8 | 47.6 | **37.5%** |

**Measured Baseline Cross-LLM Instability (`D6`):** `σ_LLM(Pass^1) = 9.03 pp`, `σ_LLM(USI) = 4.73 pts`, `σ_LLM(D1–D4) = 5.258`.

