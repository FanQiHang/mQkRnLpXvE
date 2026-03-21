#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --account=p200765
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --output /project/home/p200765/job_%x_%j.out

source /project/scratch/p200765/venv/bin/activate

echo "----- START ----- $(date '+%d/%m/%Y %H:%M:%S') ----- "

# 多GPU分布式训练版本 (使用DistributedDataParallel)
# 支持8-bit量化 + LoRA

export CUDA_VISIBLE_DEVICES=0,1,2,3

# 使用torchrun或python -m torch.distributed.launch
torchrun --nproc_per_node=4 --master_port=29500 run.py \
    --train_data_file ../dataset/train.jsonl \
    --eval_data_file ../dataset/valid.jsonl \
    --test_data_file ../dataset/test.jsonl \
    --output_dir /project/scratch/p200765/cure-list-test/saved_models_qwen7 \
    --model_type qwen \
    --tokenizer_name Qwen/Qwen2.5-7B-Instruct \
    --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
    --cache_dir /project/scratch/p200765/cure-list-test/models/qwen7b \
    --do_train \
    --epoch 10 \
    --gradient_accumulation_steps 8 \
    --evaluate_during_training \
    --train_batch_size 16 \
    --eval_batch_size 32 \
    --learning_rate 2e-4 \
    --max_grad_norm 1.0 \
    --seed 3 \
    --use_lora \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.1 \
    --use_8bit \
    2>&1 | tee /project/scratch/p200765/cure-list-test/saved_models_qwen7/train_ddp.log

# 如果torchrun不可用，使用以下命令：
# python -m torch.distributed.launch --nproc_per_node=4 --master_port=29500 run.py \
#     [其他参数保持不变]


# --evaluate_during_training \
# --do_eval \
# --do_test \