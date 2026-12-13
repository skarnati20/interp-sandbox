# CPU analysis code

These historical helpers implement independent refits, regularization and feature
comparisons, split sensitivity, label shuffles and extraction/data checks. They
retain the original artifact-relative input assumptions. Result-report compilation
scripts and internal results are not part of this code publication.

Use `scripts/fit_published_deepswe.py` from the run root to fit the later nested
checkpoint procedure directly from the public dataset. Raw-receipt integrity audits
need the original committed raw-artifact layout; a filtered conversation export
alone does not contain all of that verifier evidence. The final-mixer diagnostic
uses three small pinned mixing tensors and a cached model configuration.

The independent refit helper has one portability adjustment: resolve `src` from this
run folder. No analysis command starts a RunPod rental. The official TEST population
is not part of the CPU fitting inputs.
