#!/bin/bash
# Submits one RunAI job per seed (1 GPU each) that builds a Transolver backbone
# for the Airfoil (NACA) dataset: preprocess -> MMD OOD scores -> train -> eval.
#
# ABLATION selects the backbone:
#   standard   (default) used by REEF-GP, the ensemble, LUNO-LA and the perturbation baseline
#   dropout    trained with dropout, used by MC Dropout (about 40 min per seed)
#   pno        trained with dropout and the energy score, used by PNO (about 3 h per seed)
#
# Usage (from anywhere):
#   bash scripts/runai/run_naca.sh                 # seeds 0 1 2 3 4
#   bash scripts/runai/run_naca.sh 3 4             # only seeds 3 and 4 (e.g. to resubmit)
#   ABLATION=dropout bash scripts/runai/run_naca.sh    # backbones for MC Dropout
#   ABLATION=pno bash scripts/runai/run_naca.sh        # backbones for PNO
#   DRY_RUN=1 bash scripts/runai/run_naca.sh       # print the jobs without submitting
#
# A preempted job repeats the short steps (about 1 min) when it restarts, and continues the training from its last
# training state (saved every minute).
#
# Outputs, in $MY_WORK_DIR/Out/Baselines/transolver/Naca/:
#   ablation_standard/{Preprocess,N_500}/seed_<s>/
#   ablation_{dropout,pno}/{Preprocess,dropout_0.1/N_500}/seed_<s>/
# Once all seeds are done, run the UQ methods (they load seeds 0-4): scripts/runai/run_naca_uq.sh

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
MY_NODE_POOL="a100-40g"   # or a100-40g

## Experiment
PROBLEM="transolver/naca"
ABLATION="${ABLATION:-standard}"
RUN_MMD=1             # 1: compute geometry OOD scores (needed for the Q1-Q4 table), 0: skip
SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then
	SEEDS=(0 1 2 3 4)
fi

case $ABLATION in
	standard)    ABLATION_ARGS=""; JOB_PREFIX="$CLUSTER_USER-reefgp-naca" ;;
	dropout|pno) ABLATION_ARGS=" ablation=$ABLATION problem.model.dropout=0.1"; JOB_PREFIX="$CLUSTER_USER-reefgp-naca-$ABLATION" ;;
	*) echo "Unknown ABLATION '$ABLATION'. Choose from: standard dropout pno"; exit 1 ;;
esac

runai_project="cvlab-$CLUSTER_USER"

for SEED in "${SEEDS[@]}"; do
	HYDRA_ARGS="--config-name config_transolver problem=$PROBLEM settings.random_seed=$SEED$ABLATION_ARGS"

	STEPS="python3 olgp/baselines/transolver/preprocess.py $HYDRA_ARGS"
	if [ "$RUN_MMD" -eq 1 ]; then
		STEPS="$STEPS && python3 olgp/preprocessing/ood/mmd.py $HYDRA_ARGS"
	fi
	STEPS="$STEPS && python3 olgp/baselines/transolver/train.py $HYDRA_ARGS"
	# Only the standard backbone is used without dropout. For the others, training stays the last step, so that a
	# preemption during the evaluation cannot restart a finished training.
	if [ "$ABLATION" = "standard" ]; then
		STEPS="$STEPS && python3 olgp/baselines/transolver/eval.py $HYDRA_ARGS"
	fi

	MY_CMD="source $MY_HOME/miniforge3/etc/profile.d/conda.sh && \
	        conda activate $MY_CONDA_ENV && \
	        echo \"conda activated\" && \
	        cd $MY_WORK_DIR && \
	        export PYTHONPATH=$MY_WORK_DIR && \
	        pwd && \
	        $STEPS"

	arg_job_name="$JOB_PREFIX-s$SEED"  ### JOB NAME (lowercase, unique per backbone and seed) ###

	echo "Job [$arg_job_name] gpu $MY_GPU_AMOUNT, $ABLATION backbone, seed $SEED"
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
