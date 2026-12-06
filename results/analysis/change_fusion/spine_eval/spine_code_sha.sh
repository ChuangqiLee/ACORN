# One sha256 over the files that decide what a spine evaluation call computes and how it is recorded (sorted by path).
# Printed by the launcher at submission and by every job; the completeness check asks for one value in all records.
cd "${SPINE_ROOT:-${ACORN_REPO:?set ACORN_REPO}}" || exit 2
ls src/anvs/evaluate_kfam.py src/anvs/train.py src/anvs/evaluate.py src/anvs/metrics.py src/anvs/runlog.py \
   src/anvs/data/public_multimodal/*.py \
   results/analysis/change_fusion/spine_eval/inner_eval_spine.sh results/analysis/change_fusion/spine_eval/eval_spine_p100.sbatch \
   results/analysis/change_fusion/spine_eval/spine_record.py results/analysis/change_fusion/spine_eval/spine_code_sha.sh \
   results/analysis/change_fusion/spine_eval/spine_runs.yaml > /dev/null || exit 2
ls src/anvs/evaluate_kfam.py src/anvs/train.py src/anvs/evaluate.py src/anvs/metrics.py src/anvs/runlog.py \
   src/anvs/data/public_multimodal/*.py \
   results/analysis/change_fusion/spine_eval/inner_eval_spine.sh results/analysis/change_fusion/spine_eval/eval_spine_p100.sbatch \
   results/analysis/change_fusion/spine_eval/spine_record.py results/analysis/change_fusion/spine_eval/spine_code_sha.sh \
   results/analysis/change_fusion/spine_eval/spine_runs.yaml | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64
