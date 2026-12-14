#!/bin/bash
export PYTHONPATH="/scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver:$PYTHONPATH"

# Elasticity
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ensemble.py --config-name config_transolver problem.uq.fit=True problem="transolver/elasticity" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_mcdropout.py --config-name config_transolver problem.uq.fit=True  problem="transolver/elasticity" ablation=dropout problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_pno.py --config-name config_transolver problem.uq.fit=True problem="transolver/elasticity" ablation=pno problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_la.py --config-name config_transolver problem.uq.fit=True problem="transolver/elasticity" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_perturbation.py --config-name config_transolver problem.uq.fit=True problem="transolver/elasticity" "$@"

# Naca
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ensemble.py --config-name config_transolver problem.uq.fit=True problem="transolver/naca" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_mcdropout.py --config-name config_transolver problem.uq.fit=True  problem="transolver/naca" ablation=dropout problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_pno.py --config-name config_transolver problem.uq.fit=True problem="transolver/naca" ablation=pno problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_la.py --config-name config_transolver problem.uq.fit=True problem="transolver/naca" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_perturbation.py --config-name config_transolver problem.uq.fit=True problem="transolver/naca" "$@"

# Pipe
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ensemble.py --config-name config_transolver problem.uq.fit=True problem="transolver/pipe" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_mcdropout.py --config-name config_transolver problem.uq.fit=True   problem="transolver/pipe" ablation=dropout problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_pno.py --config-name config_transolver problem.uq.fit=True problem="transolver/pipe" ablation=pno problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_la.py --config-name config_transolver problem.uq.fit=True problem="transolver/pipe" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_perturbation.py --config-name config_transolver problem.uq.fit=True problem="transolver/pipe" "$@"

# Car
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ensemble.py --config-name config_transolver problem.uq.fit=True problem="transolver/car" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_mcdropout.py --config-name config_transolver problem.uq.fit=True   problem="transolver/car" ablation=dropout problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_pno.py --config-name config_transolver problem.uq.fit=True problem="transolver/car" ablation=pno problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_la.py --config-name config_transolver problem.uq.fit=True problem="transolver/car" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_perturbation.py --config-name config_transolver problem.uq.fit=True problem="transolver/car" "$@"

# Ahmed
python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_ensemble.py --config-name config_transolver problem.uq.fit=True problem="transolver/ahmed" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_mcdropout.py --config-name config_transolver problem.uq.fit=True   problem="transolver/ahmed" ablation=dropout problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_pno.py --config-name config_transolver problem.uq.fit=True problem="transolver/ahmed" ablation=pno problem.model.dropout=0.1 "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_la.py --config-name config_transolver problem.uq.fit=True problem="transolver/ahmed" "$@"
# python /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver/olgp/uq/uq_perturbation.py --config-name config_transolver problem.uq.fit=True problem="transolver/ahmed" "$@"
