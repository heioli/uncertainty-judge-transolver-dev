#!/bin/bash
# Submits the training of the judge benchmark for the Airfoil (NACA) dataset to RunAI.
#
# One job = one GPU = one training run: one judge member at one size, data setting and training length.
# All jobs are submitted at once; RunAI starts as many as there are free GPUs in the node pool and queues the
# rest. A GPU never trains two runs at the same time, so the recorded training times are clean.
#
# Only ensemble 0 is trained by default: a judge never sees a backbone, so this one ensemble scores all 5
# backbones. ENSEMBLE=1, 2, ... trains an independent repetition. Runs that are already finished are not
# submitted again, so the script can be rerun after a failure or an interruption.
#
# Needs: python olgp/judge/prepare.py hydra.output_subdir=null   (once, on a machine with a GPU)
#
# Usage (from anywhere):
#   bash scripts/runai/run_naca_judge.sh                             # tiny and small judges: 90 jobs
#   SIZES="full" bash scripts/runai/run_naca_judge.sh                # full-size judges: 45 jobs
#   SIZES="tiny" DATAS="all500" EPOCHS="500" bash scripts/runai/run_naca_judge.sh   # a part: 5 jobs
#   DATAS="pool500 pool1500" EPOCHS="500" bash scripts/runai/run_naca_judge.sh      # the extra-data settings
#   DRY_RUN=1 bash scripts/runai/run_naca_judge.sh                   # print the jobs without submitting
#
# Training time of one job on an A100 at 500 / 100 / 20 epochs:
#   tiny 10 / 2 / 0.4 min, small 19 / 4 / 0.8 min, full 36 / 7 / 1.5 min.
#
# Outputs: $MY_WORK_DIR/Out/Judge/Naca/runs/ens_transolver/<size>__<data>__ep<epochs>/ensemble_<e>/member_<k>/
# Afterwards, on a machine with a GPU:
#   python -m olgp.judge.evaluate --jobs 4 && python -m olgp.judge.report && python -m olgp.judge.plot_fields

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

## Resources (per job). Keep one node pool for all jobs, so that the training times are comparable.
MY_GPU_AMOUNT=1
MY_CPU_AMOUNT=16
MY_NODE_POOL="a100-40g"

## Experiment
PROBLEM="transolver/naca"
SIZES=${SIZES:-"tiny small"}
DATAS=${DATAS:-"all500 rand125 central125"}
EPOCHS=${EPOCHS:-"500 100 20"}
MEMBERS=${MEMBERS:-"0 1 2 3 4"}
ENSEMBLE=${ENSEMBLE:-0}

runai_project="cvlab-$CLUSTER_USER"

for SIZE in $SIZES; do
for DATA in $DATAS; do
for EPOCH in $EPOCHS; do
for MEMBER in $MEMBERS; do
	RUN_DIR="$MY_WORK_DIR/Out/Judge/Naca/runs/ens_transolver/${SIZE}__${DATA}__ep${EPOCH}/ensemble_$ENSEMBLE/member_$MEMBER"
	if [ -f "$RUN_DIR/predictions.pt" ]; then
		echo "Finished, not submitted: $SIZE $DATA ep$EPOCH member $MEMBER"
		continue
	fi

	STEPS="python3 olgp/judge/train_member.py judge.size=$SIZE judge.data=$DATA judge.epochs=$EPOCH judge.ensemble=$ENSEMBLE judge.member=$MEMBER problem=$PROBLEM"

	MY_CMD="source $MY_HOME/miniforge3/etc/profile.d/conda.sh && \
	        conda activate $MY_CONDA_ENV && \
	        echo \"conda activated\" && \
	        cd $MY_WORK_DIR && \
	        export PYTHONPATH=$MY_WORK_DIR && \
	        export OMP_NUM_THREADS=4 && \
	        pwd && \
	        $STEPS"

	arg_job_name="$CLUSTER_USER-naca-judge-$SIZE-$DATA-ep$EPOCH-e$ENSEMBLE-m$MEMBER"  ### JOB NAME (lowercase, unique) ###

	echo "Job [$arg_job_name] gpu $MY_GPU_AMOUNT, size $SIZE, data $DATA, epochs $EPOCH, ensemble $ENSEMBLE, member $MEMBER"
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
done
done
done
