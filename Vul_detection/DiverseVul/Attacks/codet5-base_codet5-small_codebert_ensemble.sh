# 也需要知识蒸馏

python -u location_get_gradients_augment_contrastive_ensemble.py --model_size same --model1 codet5-small --model2 codet5-base --victim_model codebert --sample_num 20 --sample_codebleu_budget 0.6 --codebleu_budget 0.4 --round 10 --top_k 5 --candidate_k 50 --random_k 100 --ngram 8 --ot contrastive --dis l2 --decision contrastive --complex 0 --strategy name_code --temperature 2.0 --alpha 1.0 --loss_name kl --is_sample_20 yes --alpha_ce 0.0 --beta 1.0 --gamma 1.0

python -u distillation_transfer_attack_augment_ensemble.py --model_size same --attack_model1 codet5-small --attack_model2 codet5-base --victim_model codebert --sample_num 20 --sample_codebleu_budget 0.6 --codebleu_budget 0.4 --round 10 --top_k 5 --candidate_k 50 --random_k 100 --ngram 8 --ot contrastive --dis l2 --decision contrastive --complex 0 --strategy name_code --temperature 2.0 --alpha 1.0 --loss_name kl --is_sample_20 yes --alpha_ce 0.0 --beta 1.0 --gamma 1.0

