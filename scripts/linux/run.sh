#!/bin/bash
export PYTHONPATH="/scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver:$PYTHONPATH"

# REEF-GP
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/elasticity" "$@"
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/naca" "$@"
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/pipe" "$@"
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/car" "$@"
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/ahmed" "$@"