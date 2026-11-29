# calibration_3domain

15,000 real human user turns (agent turn -> user reply) from permissively
licensed corpora, used by `CalibratedUserSimulator` for conversation personas,
phrasing exemplars and behavior statistics. **Contains no TAU-USI data.**

| tau2 domain | Source | License | Rows |
|---|---|---|---|
| airline | Taskmaster-2 flights (Google Research) | CC-BY-4.0 | 2,805 |
| airline | MultiWOZ 2.2, train-booking dialogues | MIT | 2,195 |
| retail | ABCD v1.1, train split (ASAPP) | MIT | 6,000 |
| telecom | Schema-Guided Dialogue (messaging / media / services) | CC-BY-SA-4.0 | 3,408 |
| telecom | Salesforce RealUserSim, technology/IT conversations | ODC-BY | 592 |

Each row keeps its `source` and `license`. The SGD-derived rows are shared
under CC-BY-SA-4.0. SGD user turns are crowd paraphrases of generated
outlines, not spontaneous chat; filter by `source` if that matters.

Fields: `id`, `conv_id`, `domain`, `source`, `license`, `split` (90% train /
10% heldout by conversation), `scenario` (reconstructed from corpus
annotations), `history`, `agent`, `human`, `persona` (per-conversation style
statistics), `style`, `word_bin`, and LLM labels `agent_act`, `behavior`.

Built by `src/experiments/user_fidelity/build_calibration_3domain.py`.
