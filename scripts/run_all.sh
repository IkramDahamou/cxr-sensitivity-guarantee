#!/usr/bin/env bash
# Full experimental pipeline. Run from the code/ folder:
#     bash scripts/run_all.sh configs/default.yaml
# Extra args after the config are passed as overrides, e.g.
#     bash scripts/run_all.sh configs/default.yaml train.epochs=5
set -euo pipefail
CFG=${1:-configs/default.yaml}
shift || true
SET=("$@")

BACKBONES=$(python -c "import yaml,sys;c=yaml.safe_load(open('$CFG'));print(' '.join(c['train']['backbones']))")
SEEDS=$(python -c "import yaml;c=yaml.safe_load(open('$CFG'));print(' '.join(map(str,c['train']['seeds'])))")
for kv in "${SET[@]}"; do   # allow overriding backbones / seeds on the command line
  case "$kv" in
    train.backbones=*) BACKBONES=$(python -c "import yaml;print(' '.join(yaml.safe_load('${kv#*=}')))");;
    train.seeds=*)     SEEDS=$(python -c "import yaml;print(' '.join(map(str,yaml.safe_load('${kv#*=}'))))");;
  esac
done

echo "== 1. cohorts + image cache"
python -c "
from cxrrel.config import load_config; from cxrrel.data import build_cohort
import sys; cfg=load_config('$CFG', sys.argv[1:])
for s in [cfg['train_site'], *cfg['external_sites']]:
    df=build_cohort(cfg, s); print(s, len(df), 'images, prevalence', round(df.label.mean(),3))
" "${SET[@]}"

echo "== 2. train + predict"
for B in $BACKBONES; do
  for S in $SEEDS; do
    python -m cxrrel.train   --config "$CFG" --backbone "$B" --seed "$S" --set "${SET[@]}"
    python -m cxrrel.predict --config "$CFG" --backbone "$B" --seed "$S" --set "${SET[@]}"
  done
done

if python -c "import open_clip" 2>/dev/null; then
  echo "== 2b. BiomedCLIP probe"
  python -m cxrrel.biomedclip_probe --config "$CFG" --set "${SET[@]}" || echo "BiomedCLIP skipped"
fi

echo "== 3. analysis";        python -m cxrrel.analyze --config "$CFG" --set "${SET[@]}"
echo "== 4. explainability";  python -m cxrrel.xai     --config "$CFG" --set "${SET[@]}"
echo "== 5. latency";         python -m cxrrel.latency --config "$CFG" --set "${SET[@]}"
echo "== 6. report";          python -m cxrrel.report  --config "$CFG" --set "${SET[@]}"
echo "done -> compile ../paper/main.tex"
