import json
import argparse
import torch
import numpy as np
import heapq
from sklearn.metrics.pairwise import cosine_similarity
from load_models import load_model, load_distill_model
from utils import set_seed, is_valid_variable_name
from transformers import (RobertaForMaskedLM, RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer)
from process_datasets import process_dataset, process_dataset_bert
from load_predicts import load_predict_bert
import copy
import random
from utils import select_parents, crossover, map_chromesome, mutate, is_valid_variable_name, _tokenize, \
    get_identifier_posistions_from_code, get_masked_code_by_position, get_substitues, is_valid_substitue, \
    get_codebleu_512, get_replaced_var_code_with_robustness, get_replaced_var_code_with_meaningless_char, ProgressTimer
from run_parser import get_identifiers, get_example
from run_parser import get_identifiers, extract_dataflow
from code_datasets.utils_dataset import CodeDataset, CodeDataset_CodeT5, GraphCodeDataset, CodeDataset_Qwen
from tqdm import tqdm

import os 
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

class RnnsAttacker():
    def __init__(self, args, model_tgt, tokenizer_tgt, model_mlm, tokenizer_mlm, use_bpe, threshold_pred_score) -> None:
        self.args = args
        self.model_tgt = model_tgt
        self.tokenizer_tgt = tokenizer_tgt
        self.model_mlm = model_mlm
        self.tokenizer_mlm = tokenizer_mlm
        self.use_bpe = use_bpe
        self.threshold_pred_score = threshold_pred_score
        self.variable_emb, self.variable_name = self._get_variable_info()
        
        # Precompute cosine similarity matrix
        eps = 1e-12
        norms = np.linalg.norm(self.variable_emb, axis=1, keepdims=True)
        variable_emb_temp = self.variable_emb / (norms + eps)
        self.cosine_sim_matrix = variable_emb_temp @ variable_emb_temp.T


    def _get_variable_info(self):
        # print("[DEBUG] Entering _get_variable_info")
        codes = []
        variables = []
        variable_embs = []
        
        cache_dir = os.path.join(THIS_DIR, "saved_results/rnns/embdcache")
        # emb_path = os.path.join(cache_dir, f"{self.args.common_path}_variable_emb.npy")
        # name_path = os.path.join(cache_dir, f"{self.args.common_path}_variable_names.json")
        emb_path = os.path.join(cache_dir, f"variable_emb.npy")
        name_path = os.path.join(cache_dir, f"variable_names.json")
        
        # If exist cache, load and return
        if os.path.exists(emb_path) and os.path.exists(name_path):
            # print("[INFO] Loading variable embeddings from cache...")
            variable_embs = np.load(emb_path)
            with open(name_path, "r", encoding="utf-8") as f:
                variables = json.load(f)
            # print(f"[INFO] Loaded {len(variables)} variable embeddings.")
            return variable_embs, variables
            
        # Else, recalculate embds
        # print("[INFO] Building variable embeddings from scratch...")
        
        # codebert_mlm = RobertaForMaskedLM.from_pretrained(self.args.base_model)
        # tokenizer_mlm = RobertaTokenizer.from_pretrained(self.args.base_model)
        codebert_mlm = self.model_mlm
        tokenizer_mlm = self.tokenizer_mlm
        codebert_mlm.eval()
        
        # for path in [self.args.train_data_file, self.args.test_data_file]:
        for path in [self.args.test_data_file]:

            # 这里做了修改
            with open(path, encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    js = json.loads(line)
                    code = ' '.join(js['func'].split())
                    codes.append(code)

            # with open(path) as rf:
            #     for line in rf:
            #         code = line.split(" <CODESPLIT> ")[0]
            #         codes.append(code)

        for code in codes:

            identifiers, code_tokens = get_identifiers(code, "c")

            cur_variables = []
            for name in identifiers:
                # if ' ' in name[0].strip() and not is_valid_variable_name(name[0], lang='python'):
                #     continue
                cur_variables.append(name[0])

            variables.extend(cur_variables)

        variables = list(set(variables))
        # print(f"[DEBUG] variables: \n\t{variables}")
        # print(f"[DEBUG] IN _get_variable_info, len(variables): {len(variables)}")
        
        for var in tqdm(variables, desc="Building variable embeddings"):
            sub_words = tokenizer_mlm.tokenize(var)
            # if len(sub_words) == 0:
                # continue
            # 处理长度
            sub_words = ''.join(sub_words[:self.args.len_word])

            sub_words = tokenizer_mlm.tokenize(sub_words)
            # if len(sub_words) == 0:
                # continue
        
            sub_words = [tokenizer_mlm.cls_token] + sub_words[:self.args.block_size - 2] + [tokenizer_mlm.sep_token]

            input_ids_ = torch.tensor([tokenizer_mlm.convert_tokens_to_ids(sub_words)])

            with torch.no_grad():
                orig_embeddings = codebert_mlm.roberta(input_ids_.to('cuda'))[0][0][1:-1]
                if orig_embeddings.numel() == 0:
                    print("[ERROR][EMPTY EMBEDDING]")
                    # print("  var:", var)
                    # print("  sub_words:", sub_words)
                    # print("  input_ids:", input_ids_.tolist())
                    # print("  orig_embeddings shape:", orig_embeddings.shape)
    
                mean_embedding = torch.mean(orig_embeddings, dim=0, keepdim=True).cpu().detach().numpy()[0]
                
                variable_embs.append(mean_embedding)
                   
        assert len(variable_embs) == len(variables)
        
        # Save cache file
        variable_embs = np.stack(variable_embs)
        np.save(emb_path, variable_embs)
        with open(name_path, "w", encoding="utf-8") as f:
            json.dump(variables, f, ensure_ascii=False)

        # print(f"[INFO] Cached variable embeddings to {cache_dir}")
        
        return variable_embs, variables

    # def _convert_code_to_features(self, code, tokenizer, label, args):
    #
    #     code_tokens = tokenizer.tokenize(code)[:args.block_size - 2]
    #     source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
    #     source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
    #     padding_length = args.block_size - len(source_ids)
    #     source_ids += [tokenizer.pad_token_id] * padding_length
    #     return InputFeatures(source_tokens, source_ids, 0, label)

    def _get_var_importance_score_by_uncertainty(self, args, example, code, words_list: list, sub_words: list,
                                                 variable_names: list,
                                                 tgt_model,
                                                 tokenizer, batch_size=16, max_length=512,
                                                 model_type='classification'):

        if args.model in ['codet5-base', 'codet5-small', 'codet5-base-multi', 'flan-t5-small']:
            from code_datasets.utils_codet5 import convert_defect_examples_to_features_adv as convert_code_to_features
        elif args.model in ['gpt2', 'gpt2-medium', 'codegpt']:
            from code_datasets.utils_codegpt import convert_examples_to_features_codegpt_adv as convert_code_to_features
        elif args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
            from code_datasets.utils_qwen import convert_examples_to_features_qwen_adv as convert_code_to_features
        elif args.model in ['codebert', 'roberta-large', 'roberta-base', 'codebert-insecure']:
            from code_datasets.utils_codebert import \
                convert_examples_to_features_codebert_adv as convert_code_to_features
        elif args.model in ['graphcodebert']:
            from code_datasets.utils_graphcodebert import convert_examples_to_features_adv as convert_code_to_features
        else:
            raise ValueError

        positions = get_identifier_posistions_from_code(words_list, variable_names)

        if len(positions) == 0:
            return None

        new_example = []

        masked_token_list, masked_var_list = get_replaced_var_code_with_meaningless_char(words_list, positions)
        # replace_token_positions 表示着，哪一个位置的token被替换了.

        for index, tokens in enumerate([words_list] + masked_token_list):

            new_code = ' '.join(tokens)
            # new_feature = self._convert_code_to_features(new_code, tokenizer, example[1].item(), args)
            if self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
                new_feature = convert_code_to_features(new_code, tokenizer, example[2].item(), args)
            else:
                new_feature = convert_code_to_features(new_code, tokenizer, example[1].item(), args)

            new_example.append(new_feature)

        if self.args.model in ['codet5-base', 'codet5-small', 'codet5-base-multi', 'flan-t5-small']:
            new_dataset = CodeDataset_CodeT5(new_example)
        elif self.args.model in ['gpt2', 'gpt2-medium', 'codegpt', 'codebert', 'roberta-large', 'roberta-base',
                                 'codebert-insecure']:
            new_dataset = CodeDataset(new_example)
        elif self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
            new_dataset = CodeDataset_Qwen(new_example)
        elif self.args.model in ['graphcodebert']:
            new_dataset = GraphCodeDataset(new_example, self.args)
        else:
            raise ValueError

        logits, preds = tgt_model.get_results(new_dataset, args.eval_batch_size)
        orig_probs = logits[0]
        orig_label = preds[0]

        var_pos_delt_prob_disp = {}
        var_neg_delt_prob_disp = {}
        var_importance_score_by_variance = {}
        for prob, var in zip(logits[1:], masked_var_list):
            if var in var_pos_delt_prob_disp:
                var_pos_delt_prob_disp[var].append(prob[orig_label])
                var_neg_delt_prob_disp[var].append(1 - prob[orig_label])
            else:
                var_pos_delt_prob_disp[var] = [prob[orig_label]]
                var_neg_delt_prob_disp[var] = [1 - prob[orig_label]]

        for var in var_pos_delt_prob_disp:
            MaxP = np.max(var_pos_delt_prob_disp[var] + var_neg_delt_prob_disp[var])
            VarP = (np.var(var_pos_delt_prob_disp[var]) + np.var(var_neg_delt_prob_disp[var])) / 2

            # var_importance_score_by_variance[var] = VarP/MaxP
            var_importance_score_by_variance[var] = VarP

        return var_importance_score_by_variance, positions

    def attack(self, example, code):

        if self.args.model in ['codet5-base', 'codet5-small', 'codet5-base-multi', 'flan-t5-small']:
            from code_datasets.utils_codet5 import convert_defect_examples_to_features_adv as convert_code_to_features
        elif self.args.model in ['gpt2', 'gpt2-medium', 'codegpt']:
            from code_datasets.utils_codegpt import convert_examples_to_features_codegpt_adv as convert_code_to_features
        elif self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
            from code_datasets.utils_qwen import convert_examples_to_features_qwen_adv as convert_code_to_features
        elif self.args.model in ['codebert', 'roberta-large', 'roberta-base', 'codebert-insecure']:
            from code_datasets.utils_codebert import \
                convert_examples_to_features_codebert_adv as convert_code_to_features
        elif self.args.model in ['graphcodebert']:
            from code_datasets.utils_graphcodebert import convert_examples_to_features_adv as convert_code_to_features
        else:
            raise ValueError

        logits, preds = self.model_tgt.get_results([example], self.args.eval_batch_size)

        orig_prob = logits[0]
        orig_label = preds[0]
        current_prob = max(orig_prob)

        # true_label = example[1].item()
        if self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
            true_label = example[2].item()
        else:
            true_label = example[1].item()

        # adv_code = ''
        adv_code = copy.deepcopy(code)
        temp_label = None
        true_label_prob = orig_prob[true_label]

        identifiers, code_tokens = get_identifiers(code, "c")

        variable_names = []
        for name in identifiers:
            # if ' ' in name[0].strip() and not is_valid_variable_name(name[0], lang='python'):
            #     continue
            variable_names.append(name[0])

        prog_length = len(code_tokens)

        processed_code = " ".join(code_tokens)

        words, sub_words, keys = _tokenize(processed_code, self.tokenizer_mlm)

        substituions = {}

        if not orig_label == true_label:
            is_success = -4
            return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, None, None, None, None

        if len(variable_names) == 0:
            is_success = -3
            return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, None, None, None, None

        sub_words = [self.tokenizer_tgt.cls_token] + sub_words[:self.args.block_size - 2] + [
            self.tokenizer_tgt.sep_token]

        names_to_importance_score, names_positions_dict = self._get_var_importance_score_by_uncertainty(self.args,
                                                                                                        example,
                                                                                                        processed_code,
                                                                                                        words,
                                                                                                        sub_words,
                                                                                                        variable_names,
                                                                                                        self.model_tgt,
                                                                                                        self.tokenizer_tgt,
                                                                                                        batch_size=self.args.eval_batch_size,
                                                                                                        max_length=self.args.block_size,
                                                                                                        model_type='classification')

        sorted_list_of_names = sorted(names_to_importance_score.items(), key=lambda x: x[1], reverse=True)

        ranking_order_variance = 0
        # var_size = len(names_to_importance_score.keys())

        final_words = copy.deepcopy(words)
        final_code = copy.deepcopy(code)
        nb_changed_var = 0
        nb_changed_pos = 0
        is_success = -1
        replaced_words = {}
        
        MAX_VARS_PER_SAMPLE = 15
        for myidx, name_and_score in enumerate(sorted_list_of_names[:MAX_VARS_PER_SAMPLE]):

            used_candidate = list(replaced_words.values())
            tgt_word = name_and_score[0]
            tgt_word_len = len(tgt_word)
            tgt_positions = names_positions_dict[tgt_word]

            if tgt_word not in self.variable_name:
                continue
            tgt_index = self.variable_name.index(tgt_word)


            # distances = 1 - cosine_similarity(np.array(self.variable_emb), np.array([self.variable_emb[tgt_index]]))
            distances = 1 - self.cosine_sim_matrix[tgt_index]

            variable_index_list = [i for i, distance in enumerate(distances) if
                                   distance < self.args.max_distance and len(
                                       self.variable_name[i]) <= tgt_word_len + self.args.max_length_diff]
            variable_embs = [self.variable_emb[index] for index in variable_index_list]
            valid_variable_names = [self.variable_name[index] for index in variable_index_list]

            index_list = [i for i in range(0, len(valid_variable_names))]
            random.shuffle(index_list)
            inds_1 = index_list[:self.args.substitutes_size]
            inds_2 = index_list[self.args.substitutes_size:3 * self.args.substitutes_size]
            all_substitues = [valid_variable_names[ind] for ind in inds_1]
            substituions[tgt_word] = [valid_variable_names[ind] for ind in inds_2]

            candidate = None
            new_substitutes = []
            for sub in all_substitues:
                if sub not in used_candidate:
                    new_substitutes.append(sub)

            best_candidate = tgt_word
            loop_time = 0
            momentum = None
            track = []
            # print(f"[DEBUG] Entering the {myidx}-th While Loop")
            while True:

                substitute_list = []
                replace_examples = []
                most_gap = 0.0

                for substitute in new_substitutes:
                    substitute_list.append(substitute)

                    temp_code = get_example(final_code, tgt_word, substitute, "c")

                    # new_feature = self._convert_code_to_features(temp_code, self.tokenizer_tgt, example[1].item(),
                    #                                              self.args)
                    if self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
                        new_feature = convert_code_to_features(temp_code, self.tokenizer_tgt, example[2].item(),
                                                               self.args)
                    else:
                        new_feature = convert_code_to_features(temp_code, self.tokenizer_tgt, example[1].item(),
                                                               self.args)
                    replace_examples.append(new_feature)

                if len(replace_examples) == 0:
                    break

                if self.args.model in ['codet5-base', 'codet5-small', 'codet5-base-multi', 'flan-t5-small']:
                    new_dataset = CodeDataset_CodeT5(replace_examples)
                elif self.args.model in ['gpt2', 'gpt2-medium', 'codegpt', 'codebert', 'roberta-large', 'roberta-base',
                                         'codebert-insecure']:
                    new_dataset = CodeDataset(replace_examples)
                elif self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
                    new_dataset = CodeDataset_Qwen(replace_examples)
                elif self.args.model in ['graphcodebert']:
                    new_dataset = GraphCodeDataset(replace_examples, self.args)
                else:
                    raise ValueError

                logits, preds = self.model_tgt.get_results(new_dataset, self.args.eval_batch_size)
                assert (len(logits) == len(substitute_list))
                used_candidate.extend(all_substitues)

                golden_prob_decrease_track = {}

                for index, temp_prob in enumerate(logits):
                    temp_label = preds[index]
                    if temp_label != orig_label:
                        is_success = 1
                        nb_changed_var += 1
                        nb_changed_pos += len(names_positions_dict[tgt_word])
                        candidate = substitute_list[index]
                        replaced_words[tgt_word] = candidate

                        adv_code = get_example(final_code, tgt_word, candidate, "c")

                        # 再攻击就超过阈值了
                        code_blue = get_codebleu_512(code, adv_code, self.tokenizer_tgt, self.args.model)
                        if code_blue < self.args.codebleu_budget:
                            is_success = -2
                            # 上一轮的对抗样本
                            adv_code = final_code
                            return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, names_to_importance_score, nb_changed_var, nb_changed_pos, replaced_words

                        # print("%s SUC! %s => %s (%.5f => %.5f)" % \
                        #       ('>>', tgt_word, candidate,
                        #        current_prob,
                        #        temp_prob[orig_label]), flush=True)
                        return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, names_to_importance_score, nb_changed_var, nb_changed_pos, replaced_words

                    else:
                        gap = current_prob - temp_prob[temp_label]
                        if gap > 0:
                            golden_prob_decrease_track[substitute_list[index]] = gap

                # 保存上一次操作的final_code
                the_code = copy.deepcopy(final_code)

                if len(golden_prob_decrease_track) > 0:
                    cur_iter_track = {}
                    sorted_golden_prob_decrease_track = sorted(golden_prob_decrease_track.items(), key=lambda x: x[1],
                                                               reverse=True)
                    (candidate, most_gap) = sorted_golden_prob_decrease_track[0]
                    cur_iter_track["candidate"] = list(map(lambda x: x[0], sorted_golden_prob_decrease_track[1:]))

                    nb_changed_var += 1
                    nb_changed_pos += len(names_positions_dict[tgt_word])
                    current_prob = current_prob - most_gap
                    if candidate not in valid_variable_names or best_candidate not in valid_variable_names:
                        replaced_words[tgt_word] = best_candidate
                        final_code = get_example(final_code, tgt_word, best_candidate, "c")
                        adv_code = final_code
                        break

                    candidate_index = valid_variable_names.index(candidate)
                    best_candidate_index = valid_variable_names.index(best_candidate)

                    prob_delt_emb = variable_embs[candidate_index] - variable_embs[best_candidate_index]
                    if momentum is None:
                        momentum = prob_delt_emb
                    momentum = (1 - self.args.a) * momentum + self.args.a * prob_delt_emb

                    if self.args.rnns_type == "RNNS-Delta":
                        virtual_emb = variable_embs[candidate_index] + prob_delt_emb
                    elif self.args.rnns_type == "RNNS-Smooth":
                        virtual_emb = variable_embs[candidate_index] + momentum
                    elif self.args.rnns_type == "RNNS-Raw":
                        virtual_emb = variable_embs[candidate_index]
                    else:
                        pass

                    similarity = cosine_similarity(np.array(variable_embs),
                                                   np.array([virtual_emb]))

                    inds = heapq.nlargest(len(similarity), range(len(similarity)), similarity.__getitem__)
                    new_substitutes.clear()
                    if len(replaced_words) > 0:
                        used_candidate.extend(list(replaced_words.values()))

                    for ind in inds:
                        temp_var = valid_variable_names[ind]
                        if temp_var not in used_candidate:
                            new_substitutes.append(temp_var)
                            if temp_var in substituions[tgt_word]:
                                substituions[tgt_word].remove(temp_var)
                            used_candidate.append(temp_var)
                            if len(new_substitutes) >= self.args.substitutes_size:
                                break

                    best_candidate = candidate
                    cur_iter_track["best_candidate"] = best_candidate
                    track.append(cur_iter_track)

                else:
                    if best_candidate != tgt_word:
                        replaced_words[tgt_word] = best_candidate
                        final_code = get_example(final_code, tgt_word, best_candidate, "c")
                        adv_code = final_code
                        # print("%s ACC! %s => %s (%.5f => %.5f)" % \
                        #       ('>>', tgt_word, best_candidate,
                        #        current_prob + most_gap,
                        #        current_prob), flush=True)

                    break

                loop_time += 1
                if loop_time >= self.args.iters:
                    if best_candidate != tgt_word:
                        replaced_words[tgt_word] = best_candidate
                        final_code = get_example(final_code, tgt_word, best_candidate, "c")
                        adv_code = final_code
                        # print("%s ACC! %s => %s (%.5f => %.5f)" % \
                        #       ('>>', tgt_word, best_candidate,
                        #        current_prob + most_gap,
                        #        current_prob), flush=True)
                    break

            # 没有攻击成功，超过阈值之后，不再进行攻击
            code_blue = get_codebleu_512(code, adv_code, self.tokenizer_tgt, self.args.model)
            if code_blue < self.args.codebleu_budget:
                # 上一轮的对抗样本
                is_success = -2
                adv_code = the_code
                return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, names_to_importance_score, nb_changed_var, nb_changed_pos, replaced_words
            else:
                adv_code = final_code

        return code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, names_to_importance_score, nb_changed_var, nb_changed_pos, replaced_words


def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    # parser.add_argument("--output_dir", default=None, type=str, required=True,
    #                     help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    parser.add_argument("--train_data_file", default=os.path.join(THIS_DIR, '../dataset/train.jsonl'), type=str,
                        help="train data file path.")
    parser.add_argument("--valid_data_file", default=os.path.join(THIS_DIR, '../dataset/valid.jsonl'), type=str,
                        help="eval data file path.")
    parser.add_argument("--test_data_file", default=os.path.join(THIS_DIR, '../dataset/test.jsonl'), type=str,
                        help="test data file path.")

    parser.add_argument("--model_type", default="bert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")

    parser.add_argument("--base_model", default=os.path.join(THIS_DIR, '../../../models/graphcodebert'), type=str,
                        help="Base Model")
    parser.add_argument("--csv_store_path", default=None, type=str,
                        help="Path to store the CSV file")

    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--block_size", default=64, type=int,
                        help="Optional input sequence length after tokenization."
                             "The training dataset will be truncated in block of this size for training."
                             "Default to the model max input length for single sentence inputs (take into account special tokens).")
    parser.add_argument("--eval_batch_size", default=32, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Optional directory to store the pre-trained models downloaded from s3 (instread of the default one)")

    parser.add_argument("--number_labels", type=int,
                        help="The model checkpoint for weights initialization.")

    parser.add_argument("--model",
                        default="/home/ma-user/work/attack_pre_code_model/CodeBERT/Authorship Attribution/model/model.bin",
                        type=str,
                        help="")
    parser.add_argument("--max_distance", default=0.15, type=float)
    parser.add_argument("--max_length_diff", default=3, type=float)
    parser.add_argument("--substitutes_size", default=15, type=int)
    parser.add_argument("--iters", default=4, type=int)
    parser.add_argument("--a", default=0.2, type=float)
    parser.add_argument("--rnns_type", default="RNNS-Smooth", type=str, help="")
    parser.add_argument("--len_word", default=10, type=int,
                        help="Optional Code input sequence length after tokenization.")

    parser.add_argument("--codebleu_budget", type=float, default=0.8, help="", )
    parser.add_argument("--data_flow_length", default=114, type=int,
                        help="Optional Data Flow input sequence length after tokenization.")
    parser.add_argument("--code_length", default=400, type=int,
                        help="Optional Code input sequence length after tokenization.")
                        
    args = parser.parse_args()

    args.device = torch.device("cuda")
    # Set seed
    set_seed(args.seed)

    common_path = str(args.model) + '_rnns_' + str(args.codebleu_budget)
    args.common_path = common_path
    args.start_epoch = 0
    args.start_step = 0

    '''加载模型'''
    model, tokenizer = load_model(args.model, args.device, args)

    ## Load CodeBERT (MLM) model
    codebert_mlm = RobertaForMaskedLM.from_pretrained("microsoft/codebert-base-mlm")
    tokenizer_mlm = RobertaTokenizer.from_pretrained("microsoft/codebert-base-mlm")
    codebert_mlm.to('cuda')

    # print(f"[DEBUG] Processing dataset start!")
    if args.model == 'graphcodebert':
        '''仅攻击200个样本'''
        idx_0, idx_1 = load_predict_bert('graphcodebert', args)
        idx_attack = idx_0[:100] + idx_1[:100]
        eval_dataset = process_dataset_bert(args.model, tokenizer, args, idx_attack, args.test_data_file)
    else:
        eval_dataset = process_dataset(args.model, tokenizer, args, args.test_data_file)
    # print(f"[DEBUG] Processing dataset finished!")
    source_codes = []
    with open(args.test_data_file) as f:
        for line in f:
            js = json.loads(line.strip())
            if args.model == 'graphcodebert':
                if int(js['idx']) not in idx_attack:
                    continue
            code = js['func']
            source_codes.append(code)
    assert (len(source_codes) == len(eval_dataset))
    
    # CREATE FOLDERS
    os.makedirs(os.path.join(THIS_DIR, "saved_results/rnns/tmp"), exist_ok=True)
    os.makedirs(os.path.join(THIS_DIR, "saved_results/rnns/roc"), exist_ok=True)
    os.makedirs(os.path.join(THIS_DIR, "saved_results/rnns/embdcache"), exist_ok=True)
    
    success_attack = 0
    total_cnt = 0
    # print(f"[DEBUG] Initializing RnnsAttacker start!")
    attacker = RnnsAttacker(args, model, tokenizer, codebert_mlm, tokenizer_mlm, use_bpe=1, threshold_pred_score=0)
    # print(f"[DEBUG] Initializing RnnsAttacker finished!")
    final_data = {}
    codebleu_ls = []
    query_num_ls = []
       
    progress = ProgressTimer(total_iterations=len(eval_dataset))
    
    for index, example in enumerate(eval_dataset):
        # print(f"\n[DEBUG] SAMPLE {index} start!")
        
        codes_dict = {}
        code = source_codes[index]

        code, prog_length, adv_code, true_label, orig_label, temp_label, is_success, variable_names, names_to_importance_score, nb_changed_var, nb_changed_pos, replaced_words = attacker.attack(example, code)

        '''如果找不到，则认为是攻击失败，这个baseline都做了统一'''
        '''只记录预测正确的，进行对抗样本攻击的样本是预测正确的'''
        if is_success >= -3:

            total_cnt += 1
            if is_success == 1:
                success_attack += 1
                codes_dict['state'] = 'successful'
            else:
                codes_dict['state'] = 'failed'

            # 在这里计算一次codeblue值
            codes_dict['codebleu'] = get_codebleu_512(code, adv_code, tokenizer, args.model)
            codebleu_ls.append(codes_dict['codebleu'])
            codes_dict['query_num'] = model.query
            query_num_ls.append(codes_dict['query_num'])
            codes_dict['ori_input'] = code
            codes_dict['func'] = adv_code
            codes_dict['is_success'] = is_success
            codes_dict['target'] = true_label
            codes_dict['idx'] = index
            final_data[str(index)] = codes_dict

            with open(os.path.join(THIS_DIR, "./saved_results/rnns/baseline_" + common_path + "_attack_results.json"),
                      "w") as json_file:
                json.dump(final_data, json_file)

            with open(os.path.join(THIS_DIR, "./saved_results/rnns/tmp/baseline_" + common_path + "_temp_attack_results.json"), "a+",
                      encoding="utf-8") as file:
                json_line = json.dumps(codes_dict, ensure_ascii=False)
                file.write(json_line + "\n")

        '''很关键，要改回去为0，下一个样本重新计算'''
        model.query = 0
        
        if (index+1) % 20 == 0:
            print(f"\n[TIMER] Running Progress: {progress.format(index+1)}\n")
            
        # iii += 1
        # if iii > 5:
        #     break

    '''总次数需要减去对预测错误的样本进行判断的次数'''
    final_data['query_nums'] = sum(query_num_ls) / len(query_num_ls)
    final_data['total_X_adv_number'] = total_cnt
    final_data['attack_suc_number'] = success_attack
    final_data['ASR'] = success_attack / total_cnt
    final_data['Robustness'] = 1 - success_attack / total_cnt
    final_data['codebleu_mean'] = sum(codebleu_ls) / len(codebleu_ls)
    final_data['codebleu_min'] = min(codebleu_ls)
    # 总体评估攻击的效果
    eval_dataset = process_dataset(args.model, tokenizer, args,
                                   os.path.join(THIS_DIR, "./saved_results/rnns/tmp/baseline_" + common_path + "_temp_attack_results.json") )

    pred_prob, pred_label, true_label = model.compute(eval_dataset, args.eval_batch_size)

    # print(pred_label, true_label)

    # 计算混淆矩阵
    from sklearn.metrics import confusion_matrix, f1_score, roc_curve, auc
    import numpy as np
    eval_acc = np.mean(true_label == pred_label)

    # print(eval_acc, 'eval_acc')

    # print(confusion_matrix(true_label, pred_label).ravel())

    tn, fp, fn, tp = confusion_matrix(true_label, pred_label, labels=[0, 1]).ravel()
    # 计算误报率（False Positive Rate, FPR）
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    # 计算漏报率（False Negative Rate, FNR）
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = f1_score(true_label, pred_label)

    # 计算 ROC 曲线
    fpr_, tpr_, thresholds = roc_curve(true_label, np.array(pred_prob)[:, 1])
    fnr_ls = 1 - tpr_
    index = np.argmin(np.abs(fpr_ - 0.1))
    fnr_at_fpr_0_1 = fnr_ls[index]
    index = np.argmin(np.abs(fpr_ - 0.01))
    fnr_at_fpr_0_01 = fnr_ls[index]

    roc_auc = auc(fpr_, tpr_)
    file = os.path.join(THIS_DIR, "./saved_results/rnns/roc/baseline_" + common_path + "_roc_data.npz")
    np.savez(file, fpr_=fpr_, tpr_=tpr_)

    tn, fp, fn, tp = confusion_matrix(true_label, pred_label, labels=[1, 0]).ravel()
    # 计算误报率（False Positive Rate, FPR）
    fpr_0 = fp / (fp + tn) if (fp + tn) > 0 else 0
    # 计算漏报率（False Negative Rate, FNR）
    fnr_0 = fn / (fn + tp) if (fn + tp) > 0 else 0
    recall_0 = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision_0 = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1_0 = f1_score(true_label, pred_label, pos_label=0)
    fpr_, tpr_, thresholds = roc_curve(true_label, np.array(pred_prob)[:, 0], pos_label=0)
    fnr_ls = 1 - tpr_
    index = np.argmin(np.abs(fpr_ - 0.1))
    fnr_at_fpr_0_1_ = fnr_ls[index]
    index = np.argmin(np.abs(fpr_ - 0.01))
    fnr_at_fpr_0_01_ = fnr_ls[index]

    roc_auc_0 = auc(fpr_, tpr_)
    file = os.path.join(THIS_DIR, "./saved_results/rnns/roc/baseline_" + common_path + "_roc_data_0.npz")
    np.savez(file, fpr_=fpr_, tpr_=tpr_)

    final_data['acc'] = round(eval_acc, 4)
    final_data['auc'] = round(roc_auc, 4)
    final_data['f1-score'] = round(f1, 4)
    final_data['f1-score_0'] = round(f1_0, 4)
    final_data['fpr'] = round(fpr, 4)
    final_data['fpr_0'] = round(fpr_0, 4)
    final_data['fnr'] = round(fnr, 4)
    final_data['fnr_0'] = round(fnr_0, 4)
    final_data['precision'] = round(precision, 4)
    final_data['precision_0'] = round(precision_0, 4)
    final_data['recall'] = round(recall, 4)
    final_data['recall_0'] = round(recall_0, 4)
    final_data['fnr_at_fpr_0_1'] = round(fnr_at_fpr_0_1, 4)
    final_data['fnr_at_fpr_0_01'] = round(fnr_at_fpr_0_01, 4)
    final_data['fnr_at_fpr_0_1_0'] = round(fnr_at_fpr_0_1_, 4)
    final_data['fnr_at_fpr_0_01_0'] = round(fnr_at_fpr_0_01_, 4)

    with open(os.path.join(THIS_DIR, "./saved_results/rnns/baseline_" + common_path + "_attack_results.json"), "w") as json_file:
        json.dump(final_data, json_file)


if __name__ == '__main__':
    main()
