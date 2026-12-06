#!/usr/bin/env bash
# Source me:  source experiments/13_evidence_budget/scripts/mq_args.sh n1
# Sets MQ_ARGS (array), JOBNAME, CHAIN_DIR, NODE_ENV, CHAIN_SBATCH.
_mq_root() { cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd; }
mq_args() {
  local node="${1:-n1}" root
  root="$(_mq_root)"
  if [[ "$node" == "n1" ]]; then
    JOBNAME=nqa
    CHAIN_DIR="$root/experiments/11_thermal_corruption_bench/logs/chain"
    NODE_ENV="$root/experiments/11_thermal_corruption_bench/logs/node.env"
    CHAIN_SBATCH="$root/experiments/13_evidence_budget/slurm/chain_n1.sbatch"
    local qlist="$root/experiments/13_evidence_budget/slurm/queues_n1.list"
    local ov="$root/experiments/13_evidence_budget/slurm/overrides_n1.yaml"
    local ovl="$root/experiments/13_evidence_budget/logs/overrides_local.yaml"
    MQ_ARGS=()
    while IFS= read -r q; do
      [[ -z "$q" || "$q" == \#* ]] && continue
      MQ_ARGS+=(--queue "$root/$q")
    done < "$qlist"
    MQ_ARGS+=(--overrides "$ov")
    [[ -f "$ovl" ]] && MQ_ARGS+=(--overrides "$ovl")
    MQ_ARGS+=(--status "$root/experiments/13_evidence_budget/logs/STATUS_N1.md")
  elif [[ "$node" == "n2" ]]; then
    JOBNAME=nqb
    CHAIN_DIR="$root/experiments/12_degraded_ir_distill/logs/chain"
    NODE_ENV="$root/experiments/12_degraded_ir_distill/logs/node.env"
    CHAIN_SBATCH="$root/experiments/14_evidence_gated_labels/slurm/chain_n2.sbatch"
    local qlist="$root/experiments/14_evidence_gated_labels/slurm/queues_n2.list"
    local ov="$root/experiments/14_evidence_gated_labels/slurm/overrides_n2.yaml"
    local ovl="$root/experiments/14_evidence_gated_labels/logs/overrides_local.yaml"
    if [[ ! -f "$qlist" || ! -f "$CHAIN_SBATCH" ]]; then
      echo "BLOCKED: C2 not pulled"
      [[ "${BASH_SOURCE[0]}" != "$0" ]] && return 4 || exit 4
    fi
    MQ_ARGS=()
    while IFS= read -r q; do
      [[ -z "$q" || "$q" == \#* ]] && continue
      MQ_ARGS+=(--queue "$root/$q")
    done < "$qlist"
    [[ -f "$ov" ]] && MQ_ARGS+=(--overrides "$ov")
    [[ -f "$ovl" ]] && MQ_ARGS+=(--overrides "$ovl")
    MQ_ARGS+=(--status "$root/experiments/14_evidence_gated_labels/logs/STATUS_N2.md")
  else
    echo "usage: mq_args.sh n1|n2" >&2
    return 2
  fi
  export JOBNAME CHAIN_DIR NODE_ENV CHAIN_SBATCH
  return 0
}
mq_args "${1:-n1}"
