models=("codet5-base-multi")
codebleu_budgets=(0.4)
rounds=(10)
top_ks=(5)
candidate_ks=(50)
random_ks=(100)
ngrams=(8)
ots=("contrastive")
dists=("l2")
decisions=("contrastive")
complexes=(0)
strategies=("name_code")

# 循环组合参数并执行命令
for model in "${models[@]}"
do
    for budget in "${codebleu_budgets[@]}"
    do
        for (( r=0; r<${#rounds[@]}; r++ ))
        do
            round=${rounds[$r]}
            start_round=$((r == 0 ? 0 : rounds[$r-1]))

            # 构造脚本路径
            script_path="location_get_gradients_contrastive.py"
            if [[ $r -ne 0 ]]; then
                script_path="location_get_gradients_resume.py"
            fi

            # 构造日志文件名
            log_file="./logs/log_cb${budget}_r${round}_pk${top_ks[0]}_ek${candidate_ks[0]}_rk${random_ks[0]}_ng${ngrams[0]}_${dists[0]}_dis_${ots[0]}_${decisions[0]}_${complexes[0]}_${strategies[0]}.txt"

            # 构造命令
            cmd="CUDA_VISIBLE_DEVICES=4 nohup python -u ${script_path} --model ${model} --codebleu_budget ${budget} --round ${round}"

            if [[ $start_round -ne 0 ]]; then
                cmd+=" --start_round ${start_round}"
            fi

            cmd+=" --top_k ${top_ks[0]} --candidate_k ${candidate_ks[0]} --random_k ${random_ks[0]} --ngram ${ngrams[0]} --ot ${ots[0]} --dis ${dists[0]} --decision ${decisions[0]} --complex ${complexes[0]} --strategy ${strategies[0]} --alpha_ce 0.0 --beta 1.0 --gamma 1.0 > ${log_file}"

            # 执行命令
            echo "Executing command: ${cmd}"
            eval $cmd
        done
    done
done


