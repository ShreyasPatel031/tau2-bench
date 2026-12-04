# TAU-USI training permission

Formal written approval from Xuhui Zhou on behalf of the TAU-USI authors,
6 December 2026, following the correspondence of 3 to 5 December 2026.

## Conditions

1. The resulting model may only be used as a user simulator for research and evaluation.
2. Any public release must clearly state that it was trained on TAU-USI under special permission, and must cite the paper (Zhou et al., 2026).
3. The raw TAU-USI data is not redistributed.
4. The authors get a short heads-up before any related publication.
5. The authors are kept updated if the scope of use changes.

## What this means in this project

- **Training uses the calibration half only.** The split is the one in
  `run_tau_usi_eval.py` (`half_of`: md5 of the task key). The evaluation half
  stays held out, so every TAU-USI number we report comes from data the model
  never trained on. (Our own methodology choice, not a permission term.)
- **No raw TAU-USI text in git.** Training pairs and generations stay in the
  private GCS bucket. Repository files hold aggregates only.
- **Model card for any release** must include the special-permission statement
  and the citation.
- **Memorisation check before release:** confirm the released weights do not
  reproduce TAU-USI conversations verbatim. Release weights and code only, not
  the training data.
- **Scope changes** (for example, a non-research release or redistributing data)
  go back to the authors first.
