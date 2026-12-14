#!/bin/bash
export PYTHONPATH="/scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver:$PYTHONPATH"

python -c "import torch; torch.cuda.empty_cache()"
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/baselines/transolver/preprocess.py --config-name config_transolver "$@"