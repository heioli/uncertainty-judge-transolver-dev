#!/bin/bash
# Submits one RunAI job per UQ method (1 GPU each) for the Airfoil (NACA) dataset.
# Each method loads 5 pretrained backbones (seeds 0-4) itself, so these must be finished first:
#   reefgp ensemble la perturbation   bash scripts/runai/run_naca.sh
#   mcdropout                         ABLATION=dropout bash scripts/runai/run_naca.sh
#   pno                               ABLATION=pno bash scripts/runai/run_naca.sh
#
# Usage (from anywhere):
#   bash scripts/runai/run_naca_uq.sh                  # reefgp ensemble la perturbation
#   bash scripts/runai/run_naca_uq.sh reefgp la        # only some methods (e.g. to resubmit)
#   bash scripts/runai/run_naca_uq.sh mcdropout pno    # the methods with their own backbones (not in the default)
#   DRY_RUN=1 bash scripts/runai/run_naca_uq.sh        # print the jobs without submitting
#
# Outputs: $MY_WORK_DIR/Out/Baselines/transolver/Naca/ablation_standard/N_500/
#          (mcdropout: ablation_dropout/dropout_0.1/N_500/, pno: ablation_pno/dropout_0.1/N_500/)
#   seed_1/Benchmarks/benchmarks_eval_UQ_<Method>.yaml   (metrics, fit/eval time)
#   seed_0/Benchmarks/<Method>_benchmark_data.pt         (data for the comparison figures)
#   seed_<s>/Models/                                     (fitted GP / Laplace states)
# Afterwards, on any machine (no GPU needed): python olgp/compare_results.py --problems naca
#
# Note: settings.random_seed is deliberately left at its default (1). The UQ scripts find
# the seed 0-4 backbones by rewriting "seed_<default>" in their run directory.

### ADAPT PER USER ###
CLUSTER_USER=oheinima # find this by running `id -un` on iccvlabsrv
CLUSTER_USER_ID=332348 # find this by running `id -u` on iccvlabsrv
CLUSTER_GROUP_NAME=CVLAB-StaffU # find this by running `id -gn` on iccvlabsrv
CLUSTER_GROUP_ID=11166 # find this by running `id -g` on iccvlabsrv
######

MY_HOME="/scratch/cvlab/home/$CLUSTER_USER"
MY_WORK_DIR="$MY_HOME/projects/uncertainty_estimation/uncertainty_judge_transolver"
MY_IMAGE="registry.rcp.epfl.ch/cvlab-oheinima/base-img:v0.5"
MY_CONDA_ENV="reefgp"

## Resources (per job)
MY_GPU_AMOUNT=1
MY_CPU_AMOUNT=16
MY_NODE_POOL="a100-40g"   # or h100

## Experiment
PROBLEM="transolver/naca"
HYDRA_ARGS="--config-name config_transolver problem=$PROBLEM problem.uq.fit=True"
METHODS=("$@")
if [ ${#METHODS[@]} -eq 0 ]; then
	METHODS=(reefgp ensemble la perturbation)
fi

# Validate all methods before submitting anything
for METHOD in "${METHODS[@]}"; do
	case $METHOD in
		reefgp|ensemble|la|perturbation|mcdropout|pno) ;;
		*) echo "Unknown method '$METHOD'. Choose from: reefgp ensemble la perturbation mcdropout pno"; exit 1 ;;
	esac
done

runai_project="cvlab-$CLUSTER_USER"

for METHOD in "${METHODS[@]}"; do
	case $METHOD in
		reefgp)       STEPS="python3 olgp/uq/uq_ours.py $HYDRA_ARGS problem.uq.aggregation=gpoe" ;;
		ensemble)     STEPS="python3 olgp/uq/uq_ensemble.py $HYDRA_ARGS" ;;
		la)           STEPS="python3 olgp/uq/uq_la.py $HYDRA_ARGS" ;;
		perturbation) STEPS="python3 olgp/uq/uq_perturbation.py $HYDRA_ARGS" ;;
		mcdropout)    STEPS="python3 olgp/uq/uq_mcdropout.py $HYDRA_ARGS ablation=dropout problem.model.dropout=0.1" ;;
		pno)          STEPS="python3 olgp/uq/uq_pno.py $HYDRA_ARGS ablation=pno problem.model.dropout=0.1" ;;
	esac

	MY_CMD="source $MY_HOME/miniforge3/etc/profile.d/conda.sh && \
	        conda activate $MY_CONDA_ENV && \
	        echo \"conda activated\" && \
	        cd $MY_WORK_DIR && \
	        export PYTHONPATH=$MY_WORK_DIR && \
	        pwd && \
	        $STEPS"

	arg_job_name="$CLUSTER_USER-naca-uq-$METHOD"  ### JOB NAME (lowercase, unique per method) ###

	echo "Job [$arg_job_name] gpu $MY_GPU_AMOUNT, method $METHOD"
	if [ -n "$DRY_RUN" ]; then
		echo "  $MY_CMD" | tr -s ' \t'
		continue
	fi

	runai submit $arg_job_name \
		-i $MY_IMAGE \
		--gpu $MY_GPU_AMOUNT \
		--cpu $MY_CPU_AMOUNT \
		--memory 32G \
		--node-pools $MY_NODE_POOL \
		--allow-privilege-escalation \
		--pvc cvlab-scratch:/scratch \
		--large-shm \
		-e CLUSTER_USER=$CLUSTER_USER \
		-e CLUSTER_USER_ID=$CLUSTER_USER_ID \
		-e CLUSTER_GROUP_NAME=$CLUSTER_GROUP_NAME \
		-e CLUSTER_GROUP_ID=$CLUSTER_GROUP_ID \
		-e CVHOME=$MY_HOME \
		-e TORCH_HOME="/scratch/cvlab/home/pytorch_model_zoo" \
		-e TORCH_MODEL_ZOO="/scratch/cvlab/home/pytorch_model_zoo/models" \
		-e SSH_PUBLIC_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJieOkz6ubGe37WwA/EGr4wxGVQ2GuTntU9iuQW3bN0V heinimann@tsf-460-wpa-7-233.epfl.ch" \
		-e SSH_PORT=2501 \
		-e WANDB_API_KEY=SECRET:oheinima-wandb-secret,secret1 \
		--command -- /opt/lab/setup_and_run_command.sh "$MY_CMD"

	# check if succeeded
	if [ $? -eq 0 ]; then
		runai describe job $arg_job_name
	fi
done
