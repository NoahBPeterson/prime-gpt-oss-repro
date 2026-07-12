#!/usr/bin/env bash
# Rollout-level reproduction: the same eval, the same model, two providers.
#
#   PRIME_API_KEY=...  OPENROUTER_API_KEY=...  ./rollout_ab.sh
#
# Everything is identical between the arms EXCEPT --provider.
set -euo pipefail
cd "$(dirname "$0")"

: "${PRIME_API_KEY:?set PRIME_API_KEY}"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"

N=${N:-10}   # examples
R=${R:-3}    # rollouts per example  (=> 30 rollouts per arm)

if [ ! -d .venv ]; then
  uv venv --python 3.12 .venv
  # NB: --prerelease=allow is required (verifiers depends on a pre-release of `renderers`)
  # NB: verifiers >=0.2.0 is required. Older versions raise EmptyModelResponseError and DESTROY
  #     the failing turn, hiding the evidence. >=0.2.0 keeps it.
  .venv/bin/uv pip install --prerelease=allow "verifiers>=0.2.0" 2>/dev/null \
    || (source .venv/bin/activate && uv pip install --prerelease=allow "verifiers>=0.2.0")
  source .venv/bin/activate
  prime env install zapier/AutomationBench
fi
source .venv/bin/activate

python -c "import verifiers; print('verifiers', verifiers.__version__)"

for arm in prime openrouter; do
  echo "=== arm: $arm ==="
  vf-eval AutomationBench \
    --provider "$arm" \
    --model openai/gpt-oss-120b \
    --num-examples "$N" --rollouts-per-example "$R" \
    --max-concurrent 8 --save-results \
    --output-dir "outputs/$arm" > "$arm.log" 2>&1 || true
done

python analyze_rollouts.py
