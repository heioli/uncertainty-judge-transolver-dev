#!/bin/bash
# Submits the training of the judge benchmark for the Airfoil (NACA) dataset to RunAI.
#
# One job = one GPU = one training run: one judge member at one size, data setting and training length.
# All jobs are submitted at once; RunAI starts as many as there are free GPUs in the node pool and queues the
# rest. A GPU never trains two runs at the same time, so the recorded training times are clean.
#
# Jobs are submitted shortest first: by training length (20, 100, 500 epochs), then by size in the order of SIZES.
#
# Only ensemble 0 is trained by default: a judge never sees a backbone, so this one ensemble scores all 5
# backbones. ENSEMBLE=1, 2, ... trains an independent repetition. Runs that are already finished are not
# submitted again, so the script can be rerun after a failure or an interruption. A preempted run continues from its
# last training state (saved every minute) when RunAI restarts the job or when it is submitted again.
#
# Needs: python olgp/judge/prepare.py hydra.output_subdir=null   (once, on a machine with a GPU)
#
# Usage (from anywhere):
#   bash scripts/runai/run_naca_judge.sh                             # plain Transolvers, tiny and small: 90 jobs
#   METHOD=ens_recurrent bash scripts/runai/run_naca_judge.sh        # weight-tied Transolvers, 12 sizes: 180 jobs
#   METHOD=ens_recurrent_hinge bash scripts/runai/run_naca_judge.sh  # the same 180 jobs, trained with the contraction hinge
#   SIZES="full" bash scripts/runai/run_naca_judge.sh                # full-size judges: 45 jobs
#   SIZES="tiny" DATAS="all500" EPOCHS="500" bash scripts/runai/run_naca_judge.sh   # a part: 5 jobs
#   DATAS="pool500 pool1500" EPOCHS="500" bash scripts/runai/run_naca_judge.sh      # the extra-data settings
#   DRY_RUN=1 bash scripts/runai/run_naca_judge.sh                   # print the jobs without submitting
#
# Training time of one job on an A100 at 500 / 100 / 20 epochs:
#   ens_transolver: tiny 10 / 2 / 0.4 min, small 19 / 4 / 0.8 min, full 36 / 7 / 1.5 min.
#   ens_recurrent:  b1 21 / 4 / 0.8 min, b2 35 / 7 / 1.4 min, b4 71 / 14 / 3 min, b8 138 / 28 / 6 min for every width
#                   (b2 measured over 100 epochs, the others scaled from shorter runs); all 180 jobs: about 82 GPU-hours.
#   ens_recurrent_hinge: about 1.8 times ens_recurrent (h32b4: 14 s instead of 8 s per epoch).
#
# Outputs: $MY_WORK_DIR/Out/Judge/Naca/runs/<method>/<size>__<data>__ep<epochs>/ensemble_<e>/member_<k>/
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
MY_CPU_AMOUNT=2
MY_NODE_POOL="a100-40g"

## Experiment
PROBLEM="transolver/naca"
METHOD=${METHOD:-"ens_transolver"}  # ens_transolver: plain Transolvers | ens_recurrent: weight-tied Transolvers | ens_recurrent_hinge: with the contraction hinge
JOB_TAG=""  # distinguishes the job names of methods that share their sizes
if [ "$METHOD" = "ens_recurrent_hinge" ]; then JOB_TAG="-hinge"; fi
if [[ "$METHOD" == ens_recurrent* ]]; then
	# h<width>b<blocks in the cell>, ordered by training time (it grows with the number of blocks)
	DEFAULT_SIZES="h16b1 h32b1 h64b1 h16b2 h32b2 h64b2 h16b4 h32b4 h64b4 h16b8 h32b8 h64b8"
	DEFAULT_DATAS="all500"
else
	DEFAULT_SIZES="tiny small"
	DEFAULT_DATAS="all500 rand125 central125"
fi
SIZES=${SIZES:-$DEFAULT_SIZES}
DATAS=${DATAS:-$DEFAULT_DATAS}
EPOCHS=${EPOCHS:-"20 100 500"}
MEMBERS=${MEMBERS:-"0 1 2 3 4"}
ENSEMBLE=${ENSEMBLE:-0}

runai_project="cvlab-$CLUSTER_USER"

for EPOCH in $EPOCHS; do
for SIZE in $SIZES; do
for DATA in $DATAS; do
for MEMBER in $MEMBERS; do
	RUN_DIR="$MY_WORK_DIR/Out/Judge/Naca/runs/$METHOD/${SIZE}__${DATA}__ep${EPOCH}/ensemble_$ENSEMBLE/member_$MEMBER"
	if [ -f "$RUN_DIR/predictions.pt" ]; then
		echo "Finished, not submitted: $METHOD $SIZE $DATA ep$EPOCH member $MEMBER"
		continue
	fi

	STEPS="python3 olgp/judge/train_member.py judge.method=$METHOD judge.size=$SIZE judge.data=$DATA judge.epochs=$EPOCH judge.ensemble=$ENSEMBLE judge.member=$MEMBER problem=$PROBLEM"

	MY_CMD="source $MY_HOME/miniforge3/etc/profile.d/conda.sh && \
	        conda activate $MY_CONDA_ENV && \
	        echo \"conda activated\" && \
	        cd $MY_WORK_DIR && \
	        export PYTHONPATH=$MY_WORK_DIR && \
	        export OMP_NUM_THREADS=2 && \
	        pwd && \
	        $STEPS"

	arg_job_name="$CLUSTER_USER-naca-judge$JOB_TAG-$SIZE-$DATA-ep$EPOCH-e$ENSEMBLE-m$MEMBER"  ### JOB NAME (lowercase, unique) ###

	echo "Job [$arg_job_name] gpu $MY_GPU_AMOUNT, method $METHOD, size $SIZE, data $DATA, epochs $EPOCH, ensemble $ENSEMBLE, member $MEMBER"
	if [ -n "$DRY_RUN" ]; then
		echo "  $MY_CMD" | tr -s ' \t'
		continue
	fi

	runai submit $arg_job_name \
		-i $MY_IMAGE \
		--gpu $MY_GPU_AMOUNT \
		--cpu $MY_CPU_AMOUNT \
		--memory 8G \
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
