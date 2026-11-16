#!/usr/bin/env bash
# Ablation (Appendix C.4, Table 10) and sensitivity (Appendix C.5, Table 11) of FlowCF.
# Each arm is the paper's configuration (H = 8) with one change, run on the six
# datasets and three seeds into counterfactual_results/seed<s>/<ds>/FlowCF/<tag>/.
# The full model is the default run (README); run it first.
#
#   bash analysis/run_ablation.sh
#   python analysis/tables.py --methods FlowCF,FlowCF/h8_dense,FlowCF/h8_frozen,...
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
ROOT=${ROOT:-counterfactual_results}
ARMS=(
  "h8_dense|--flowcf_steps dense"                    # Step 1 only (no gate)
  "h8_frozen|--flowcf_steps frozen"                  # Steps 1-2 (no Step 3)
  "h8c_H1|--flowcf_heads 1 --flowcf_anchor 0.01"     # single head
  "h8c_random|--flowcf_pairing random"               # random instead of kNN pairing
  "h8c_noval|--flowcf_lambda_val 0"                  # no L_val in Step 1
  "h8c_nodrift|--flowcf_anchor 0"                    # no L_drift in Step 3
  "h8s_wm0.1875|--flowcf_lambda_prox 0.1875"         # lambda_prox x 0.5
  "h8s_wm0.75|--flowcf_lambda_prox 0.75"             # lambda_prox x 2
  "h8s_wm1.5|--flowcf_lambda_prox 1.5"               # lambda_prox x 4
  "h8s_beta0.15|--flowcf_lambda_sparse 0.15"         # lambda_sparse x 0.5
  "h8s_beta0.6|--flowcf_lambda_sparse 0.6"           # lambda_sparse x 2
  "h8s_K5|--flowcf_k 5"                              # K x 0.5
  "h8s_K20|--flowcf_k 20"                            # K x 2
)
for arm in "${ARMS[@]}"; do
  tag=${arm%%|*}; opts=${arm#*|}; opts=${opts%%#*}
  for s in 42 43 44; do
    for ds in adult bank default lending-club magic htru2; do
      # --flowcf_heads 8 first, so the H1 arm's --flowcf_heads 1 overrides it.
      $PY run_benchmark.py --dataname "$ds" --methods flowcf --seed "$s" \
          --num_samples 1000 --save_path "$ROOT/seed$s" --log_dir "logs/seed$s/$tag" \
          --flowcf_heads 8 $opts --flowcf_tag "$tag" || echo "FAILED $tag $ds seed $s"
    done
  done
done
