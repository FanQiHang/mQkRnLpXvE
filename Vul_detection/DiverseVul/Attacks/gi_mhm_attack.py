from load_models import load_model, load_distill_model
from process_datasets import process_dataset, process_dataset_bert
from load_predicts import load_predict_bert
from run_parser import get_identifiers, extract_dataflow
import copy
import random
import argparse
import warnings
import torch
import os
from utils import getUID, isUID, getTensor, build_vocab, set_seed, ProgressTimer
import json
from transformers import RobertaForMaskedLM
from transformers import (RobertaConfig, RobertaTokenizer, RobertaModel)

warnings.simplefilter(action='ignore', category=FutureWarning)  # Only report warning\

from utils import select_parents, crossover, map_chromesome, mutate, is_valid_variable_name, _tokenize, \
    get_identifier_posistions_from_code, get_masked_code_by_position, get_substitues, is_valid_substitue, \
    get_codebleu_512, get_replaced_var_code_with_robustness, get_replaced_var_code_with_meaningless_char
from run_parser import get_identifiers, get_example
from run_parser import get_identifiers, extract_dataflow
from code_datasets.utils_dataset import CodeDataset, CodeDataset_CodeT5, GraphCodeDataset, CodeDataset_Qwen
from utils import build_vocab, _tokenize_our_method

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# def convert_code_to_features(code, tokenizer, label, args):
#     code_tokens = tokenizer.tokenize(code)[:args.block_size - 2]
#     source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
#     source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
#     padding_length = args.block_size - len(source_ids)
#     source_ids += [tokenizer.pad_token_id] * padding_length
#     return InputFeatures(source_tokens, source_ids, 0, label)


class MHM_Attacker():

    def __init__(self, args, model_tgt, model_mlm, tokenizer_mlm, _token2idx, _idx2token) -> None:
        self.classifier = model_tgt
        self.model_mlm = model_mlm
        self.token2idx = _token2idx
        self.idx2token = _idx2token
        self.args = args
        self.tokenizer_mlm = tokenizer_mlm

    def mcmc_random(self, tokenizer, code=None, _label=None, _n_candi=30,
                    _max_iter=100, _prob_threshold=0.95):

        identifiers, code_tokens = get_identifiers(code, "c")

        variable_names = []
        for name in identifiers:
            # if ' ' in name[0].strip() and not is_valid_variable_name(name[0], lang='python'):
            #     continue
            variable_names.append(name[0])

        variable_names = list(set(variable_names))

        if len(variable_names) == 0:
            return {'succ': False, 'tokens': code}

        processed_code = " ".join(code_tokens)
        prog_length = len(code_tokens)

        # 其他两个baseline使用的mlm的tokenizer，是因为要计算分数，这里不是用来计算分数的，而是获取uid的
        # words, sub_words, keys = _tokenize(processed_code, tokenizer)
        words, sub_words, keys = _tokenize_our_method(processed_code, tokenizer, self.args.model)
        raw_tokens = copy.deepcopy(words)

        uid = get_identifier_posistions_from_code(words, variable_names)

        if len(uid) <= 0:
            return {'succ': False, 'tokens': code}

        old_uids = {}
        old_uid = ""

        for iteration in range(1, 1 + _max_iter):

            # 这个函数需要tokens
            res = self.__replaceUID_random(_tokens=code, _label=_label, _uid=uid,
                                           _n_candi=_n_candi,
                                           _prob_threshold=_prob_threshold)
            if iteration % 10 == 0:
                self.__printRes(_iter=iteration, _res=res, _prefix="  >> ")

            if res['status'].lower() in ['s', 'a']:
                if iteration == 1:
                    old_uids[res["old_uid"]] = []
                    old_uids[res["old_uid"]].append(res["new_uid"])
                    old_uid = res["old_uid"]
                flag = 0
                for k in old_uids.keys():
                    if res["old_uid"] == old_uids[k][-1]:
                        flag = 1
                        old_uids[k].append(res["new_uid"])
                        old_uid = k
                        break
                if flag == 0:
                    old_uids[res["old_uid"]] = []
                    old_uids[res["old_uid"]].append(res["new_uid"])
                    old_uid = res["old_uid"]

                # tokens存储的是code
                code = res['tokens']

                uid[res['new_uid']] = uid.pop(res['old_uid'])

                for i in range(len(raw_tokens)):
                    if raw_tokens[i] == res['old_uid']:
                        raw_tokens[i] = res['new_uid']

                if res['status'].lower() == 's':
                    replace_info = {}
                    nb_changed_pos = 0
                    for uid_ in old_uids.keys():
                        replace_info[uid_] = old_uids[uid_][-1]
                        try:
                            nb_changed_pos += len(uid[old_uids[uid_][-1]])
                        except:
                            pass

                    return {'succ': True, 'tokens': res['tokens'],
                            'raw_tokens': raw_tokens, "prog_length": prog_length, "new_pred": res["new_pred"],
                            "is_success": 1, "old_uid": old_uid, "score_info": res["old_prob"][0] - res["new_prob"][0],
                            "nb_changed_var": len(old_uids), "nb_changed_pos": nb_changed_pos,
                            "replace_info": replace_info, "attack_type": "MHM-Origin"}

        replace_info = {}
        nb_changed_pos = 0
        for uid_ in old_uids.keys():
            replace_info[uid_] = old_uids[uid_][-1]
            try:
                nb_changed_pos += len(uid[old_uids[uid_][-1]])
            except:
                pass

        # 攻击失败
        return {'succ': False, 'tokens': code, 'raw_tokens': None, "prog_length": prog_length,
                "new_pred": res["new_pred"], "is_success": -1, "old_uid": old_uid,
                "score_info": res["old_prob"][0] - res["new_prob"][0], "nb_changed_var": len(old_uids),
                "nb_changed_pos": nb_changed_pos, "replace_info": replace_info, "attack_type": "MHM-Origin"}

    def __replaceUID_random(self, _tokens, _label=None, _uid={},
                            _n_candi=30, _prob_threshold=0.95, _candi_mode="random"):

        assert _candi_mode.lower() in ["random", "nearby"]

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
        # print(f"[DEBUG] _uid: {_uid}")
        selected_uid = random.sample(list(_uid.keys()), 1)[0]
        # selected_uid = random.sample(_uid.keys(), 1)[0]

        if _candi_mode == "random":
            # First, generate candidate set.
            # The transition probabilities of all candidate are the same.
            candi_token = [selected_uid]
            candi_tokens = [copy.deepcopy(_tokens)]
            candi_labels = [_label]
            for c in random.sample(self.idx2token, _n_candi):
                if isUID(c):
                    # candi_token.append(c)
                    # 变量名长度不能大于10
                    candi_token.append(c[:self.args.len_word])
                    candi_tokens.append(copy.deepcopy(_tokens))
                    candi_labels.append(_label)
                    # 替换变量名
                    candi_tokens[-1] = get_example(candi_tokens[-1], selected_uid, c, "c")

            new_example = []
            for tmp_tokens in candi_tokens:
                tmp_code = tmp_tokens
                # new_feature = convert_code_to_features(tmp_code, self.tokenizer_mlm, _label, self.args)
                if self.args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
                    new_feature = convert_code_to_features(tmp_code, self.tokenizer_mlm, _label, self.args)
                else:
                    new_feature = convert_code_to_features(tmp_code, self.tokenizer_mlm, _label, self.args)
                new_example.append(new_feature)

            # new_dataset = CodeDataset(new_example)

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

            prob, pred = self.classifier.get_results(new_dataset, self.args.eval_batch_size)

            for i in range(len(candi_token)):

                if pred[i] != _label:

                    code_blue = get_codebleu_512(_tokens, candi_tokens[i], self.tokenizer_mlm, self.args.model)

                    if code_blue < self.args.codebleu_budget:
                        return {"status": "r", "alpha": 1, "tokens": _tokens,
                                "old_uid": selected_uid, "new_uid": _tokens,
                                "old_prob": prob[0], "new_prob": prob[i],
                                "old_pred": pred[0], "new_pred": pred[i], "nb_changed_pos": _tokens.count(selected_uid)}
                    else:
                        return {"status": "s", "alpha": 1, "tokens": candi_tokens[i],
                                "old_uid": selected_uid, "new_uid": candi_token[i],
                                "old_prob": prob[0], "new_prob": prob[i],
                                "old_pred": pred[0], "new_pred": pred[i], "nb_changed_pos": _tokens.count(selected_uid)}

            candi_idx = 0
            min_prob = 1.0

            for idx, a_prob in enumerate(prob[1:]):

                if a_prob[_label] < min_prob:
                    candi_idx = idx + 1
                    min_prob = a_prob[_label]

            alpha = (1 - prob[candi_idx][_label] + 1e-10) / (1 - prob[0][_label] + 1e-10)

            if random.uniform(0, 1) > alpha or alpha < _prob_threshold:

                return {"status": "r", "alpha": alpha, "tokens": candi_tokens[i],
                        "old_uid": selected_uid, "new_uid": candi_token[i],
                        "old_prob": prob[0], "new_prob": prob[i],
                        "old_pred": pred[0], "new_pred": pred[i], "nb_changed_pos": _tokens.count(selected_uid)}
            else:

                return {"status": "a", "alpha": alpha, "tokens": candi_tokens[i],
                        "old_uid": selected_uid, "new_uid": candi_token[i],
                        "old_prob": prob[0], "new_prob": prob[i],
                        "old_pred": pred[0], "new_pred": pred[i], "nb_changed_pos": _tokens.count(selected_uid)}
        else:
            pass

    def __printRes(self, _iter=None, _res=None, _prefix="  => "):
        if _res['status'].lower() == 's':  # Accepted & successful
            print("%s iter %d, SUCC! %s => %s (%d => %d, %.5f => %.5f) a=%.3f" % \
                  (_prefix, _iter, _res['old_uid'], _res['new_uid'],
                   _res['old_pred'], _res['new_pred'],
                   _res['old_prob'][_res['old_pred']],
                   _res['new_prob'][_res['old_pred']], _res['alpha']), flush=True)
        elif _res['status'].lower() == 'r':  # Rejected
            print("%s iter %d, REJ. %s => %s (%d => %d, %.5f => %.5f) a=%.3f" % \
                  (_prefix, _iter, _res['old_uid'], _res['new_uid'],
                   _res['old_pred'], _res['new_pred'],
                   _res['old_prob'][_res['old_pred']],
                   _res['new_prob'][_res['old_pred']], _res['alpha']), flush=True)
        elif _res['status'].lower() == 'a':  # Accepted
            print("%s iter %d, ACC! %s => %s (%d => %d, %.5f => %.5f) a=%.3f" % \
                  (_prefix, _iter, _res['old_uid'], _res['new_uid'],
                   _res['old_pred'], _res['new_pred'],
                   _res['old_prob'][_res['old_pred']],
                   _res['new_prob'][_res['old_pred']], _res['alpha']), flush=True)


def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    # parser.add_argument("--train_data_file", default=None, type=str, required=True,
    #                     help="The input training data file (a text file).")
    # parser.add_argument("--output_dir", default=None, type=str, required=True,
    #                     help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    # parser.add_argument("--eval_data_file", default='../dataset/test.jsonl', type=str,
    #                     help="An optional input evaluation data file to evaluate the perplexity on (a text file).")

    parser.add_argument("--test_data_file", default=os.path.join(THIS_DIR, '../dataset/test.jsonl'), type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a text file).")
    parser.add_argument("--base_model", default=os.path.join(THIS_DIR, '../../../models/graphcodebert'), type=str,
                        help="Base Model")

    # parser.add_argument("--model_type", default="bert", type=str,
    #                     help="The model architecture to be fine-tuned.")
    # parser.add_argument("--model_name_or_path", default=None, type=str,
    #                     help="The model checkpoint for weights initialization.")
    # parser.add_argument("--csv_store_path", default=None, type=str,
    #                     help="results")

    parser.add_argument("--mlm", action='store_true',
                        help="Train with masked-language modeling loss instead of language modeling.")
    parser.add_argument("--is_original_mhm", action='store_true',
                        help="whether to use the original mhm")
    parser.add_argument("--mlm_probability", type=float, default=0.15,
                        help="Ratio of tokens to mask for masked language modeling loss")
    parser.add_argument("--number_labels", type=int,
                        help="The model checkpoint for weights initialization.")
    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--block_size", default=-1, type=int,
                        help="Optional input sequence length after tokenization."
                             "The training dataset will be truncated in block of this size for training."
                             "Default to the model max input length for single sentence inputs (take into account special tokens).")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Optional directory to store the pre-trained models downloaded from s3 (instread of the default one)")

    parser.add_argument("--model", default="", type=str,
                        help="")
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

    common_path = str(args.model) + '_mhm_' + str(args.codebleu_budget)

    '''加载模型'''
    model, tokenizer = load_model(args.model, args.device, args)

    codebert_mlm = RobertaForMaskedLM.from_pretrained(args.base_model)
    tokenizer_mlm = RobertaTokenizer.from_pretrained(args.base_model)
    codebert_mlm.to('cuda')

    args.start_epoch = 0
    args.start_step = 0

    if args.model == 'graphcodebert':
        '''仅攻击200个样本'''
        idx_0, idx_1 = load_predict_bert('graphcodebert', args)
        idx_attack = idx_0[:100] + idx_1[:100]
        eval_dataset = process_dataset_bert(args.model, tokenizer, args, idx_attack, args.test_data_file)
    else:
        eval_dataset = process_dataset(args.model, tokenizer, args, args.test_data_file)
    # print(f"\n[DEBUG] args.test_data_file: {args.test_data_file}")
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

    # code的tokens
    code_tokens = []
    for index, code in enumerate(source_codes):
        code_tokens.append(get_identifiers(code, "c")[1])

    id2token, token2id = build_vocab(code_tokens, 5000)
    # recoder = Recorder(args.csv_store_path)

    # attacker = MHM_Attacker(args, model, codebert_mlm, tokenizer_mlm, token2id, id2token)
    # 需要确认一下是不是 tokenizer
    attacker = MHM_Attacker(args, model, codebert_mlm, tokenizer, token2id, id2token)

    # print("ATTACKER BUILT!")

    total_cnt = 0
    final_data = {}
    codebleu_ls = []
    query_num_ls = []
    success_attack = 0
    
    # CREATE FOLDERS
    os.makedirs(os.path.join(THIS_DIR, "saved_results/mhm/tmp"), exist_ok=True)
    os.makedirs(os.path.join(THIS_DIR, "saved_results/mhm/roc"), exist_ok=True)


    progress = ProgressTimer(total_iterations=len(eval_dataset))

    for index, example in enumerate(eval_dataset):

        code = source_codes[index]

        logits, preds = model.get_results([example], args.eval_batch_size)

        orig_label = preds[0]

        if args.model in ['qwen0.5b', 'qwen1.5b', 'qwen3b', 'qwen7b']:
            ground_truth = example[2].item()
        else:
            ground_truth = example[1].item()

        if not orig_label == ground_truth:
            # 预测正确的样本才会被攻击
            model.query = 0
            continue

        else:

            codes_dict = {}

            _res = attacker.mcmc_random(tokenizer, code,
                                        _label=ground_truth, _n_candi=30,
                                        _max_iter=50, _prob_threshold=1)

            total_cnt += 1
            if _res['succ'] == True:
                success_attack += 1
                codes_dict['state'] = 'successful'
            else:
                codes_dict['state'] = 'failed'

            # 在这里计算一次codeblue值
            codes_dict['codebleu'] = get_codebleu_512(code, _res['tokens'], tokenizer, args.model)
            codebleu_ls.append(codes_dict['codebleu'])
            codes_dict['query_num'] = model.query
            query_num_ls.append(codes_dict['query_num'])
            codes_dict['ori_input'] = code
            codes_dict['func'] = _res['tokens']
            codes_dict['is_success'] = _res['succ']
            codes_dict['target'] = ground_truth
            codes_dict['idx'] = index
            final_data[str(index)] = codes_dict

            with open(os.path.join(THIS_DIR, "./saved_results/mhm/baseline_" + common_path + "_attack_results.json"),
                      "w") as json_file:
                json.dump(final_data, json_file)

            with open(os.path.join(THIS_DIR, "./saved_results/mhm/tmp/baseline_" + common_path + "_temp_attack_results.json"),
                      "a+",
                      encoding="utf-8") as file:
                json_line = json.dumps(codes_dict, ensure_ascii=False)
                file.write(json_line + "\n")

        model.query = 0
        
        if (index+1) % 20 == 0:
            print("[TIMER] Running Progress:", progress.format(index+1))
            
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
                                   os.path.join(THIS_DIR, "./saved_results/mhm/tmp/baseline_" + common_path + "_temp_attack_results.json"))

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
    file = os.path.join(THIS_DIR, "./saved_results/mhm/roc/baseline_" + common_path + "_roc_data.npz")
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
    file = os.path.join(THIS_DIR, "./saved_results/mhm/roc/baseline_" + common_path + "_roc_data_0.npz")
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

    with open(os.path.join(THIS_DIR, "./saved_results/mhm/baseline_" + common_path + "_attack_results.json"), "w") as json_file:
        json.dump(final_data, json_file)


if __name__ == "__main__":
    main()
