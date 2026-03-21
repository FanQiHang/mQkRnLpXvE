# coding=utf-8
from __future__ import absolute_import, division, print_function

import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import random
import numpy as np
from torch.utils.data.distributed import DistributedSampler

try:
    from torch.utils.tensorboard import SummaryWriter
except:
    from tensorboardX import SummaryWriter

from tqdm import tqdm, trange
import multiprocessing
from models import Model
from utils import *
import torch
import warnings
import gc

warnings.filterwarnings("ignore", category=UserWarning)

cpu_cont = multiprocessing.cpu_count()
from transformers import (WEIGHTS_NAME, AdamW, get_linear_schedule_with_warmup,
                          BertConfig, BertForMaskedLM, BertTokenizer,
                          GPT2Config, GPT2ForSequenceClassification, GPT2Tokenizer,
                          OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer,
                          RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer,
                          DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer, 
                          Qwen2Model, Qwen2Tokenizer, BitsAndBytesConfig)
from transformers import AutoModel, AutoTokenizer, AutoConfig, Qwen2Config

# PEFT imports
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    'gpt2': (GPT2Config, GPT2ForSequenceClassification, GPT2Tokenizer),
    'openai-gpt': (OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer),
    'bert': (BertConfig, BertForMaskedLM, BertTokenizer),
    'roberta': (RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer),
    'distilbert': (DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer),
    'qwen': (Qwen2Config, AutoModel, AutoTokenizer)
}


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYHTONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class TextDataset(Dataset):
    def __init__(self, tokenizer, args, file_path=None):
        self.examples = []
        with open(file_path) as f:
            for line in f:
                js = json.loads(line.strip())
                self.examples.append(convert_examples_to_features(js, tokenizer, args))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return torch.tensor(self.examples[i].input_ids), torch.tensor(self.examples[i].attention_mask), torch.tensor(
            self.examples[i].label)


def train(args, train_dataset, model, tokenizer):
    """ Train the model """
    args.train_batch_size = args.per_gpu_train_batch_size * max(1, args.n_gpu)
    train_sampler = RandomSampler(train_dataset)

    train_dataloader = DataLoader(train_dataset, sampler=train_sampler,
                                  batch_size=args.train_batch_size, num_workers=4, pin_memory=True, drop_last=True)

    args.max_steps = args.epoch * len(train_dataloader)
    args.save_steps = len(train_dataloader)
    args.warmup_steps = len(train_dataloader)
    args.logging_steps = len(train_dataloader)
    args.num_train_epochs = args.epoch
    
    model.to(args.device)
    
    # 只优化可训练的参数
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and p.requires_grad],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay) and p.requires_grad], 
         'weight_decay': 0.0}
    ]
    
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.max_steps * 0.1,
                                                num_training_steps=args.max_steps)

    # 重要：8-bit量化模型不支持DataParallel，需要使用单GPU或DistributedDataParallel
    if args.use_8bit and args.n_gpu > 1 and args.local_rank == -1:
        logger.warning("8-bit quantization does not support DataParallel. Using single GPU or switch to DDP.")
        logger.warning("Setting n_gpu to 1 to avoid device conflicts.")
        args.n_gpu = 1
    elif args.n_gpu > 1 and not args.use_8bit:
        model = torch.nn.DataParallel(model)

    # Distributed training
    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                          output_device=args.local_rank,
                                                          find_unused_parameters=False)
        model._set_static_graph()

    checkpoint_last = os.path.join(args.output_dir, 'checkpoint-last')
    scheduler_last = os.path.join(checkpoint_last, 'scheduler.pt')
    optimizer_last = os.path.join(checkpoint_last, 'optimizer.pt')
    if os.path.exists(scheduler_last):
        scheduler.load_state_dict(torch.load(scheduler_last))
    if os.path.exists(optimizer_last):
        optimizer.load_state_dict(torch.load(optimizer_last))
        
    # Train!
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.per_gpu_train_batch_size)
    logger.info("  Total train batch size (w. parallel, distributed & accumulation) = %d",
                args.train_batch_size * args.gradient_accumulation_steps * (
                    torch.distributed.get_world_size() if args.local_rank != -1 else 1))
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", args.max_steps)

    global_step = args.start_step
    tr_loss, logging_loss, avg_loss, tr_nb, tr_num, train_loss = 0.0, 0.0, 0.0, 0, 0, 0
    best_mrr = 0.0
    best_acc = 0.0
    model.zero_grad()

    # if args.local_rank == -1:
    # logger.info("  %s = %s", "Epoch", "Start")
    # test_results = test(args, model, tokenizer, eval_when_training=True, eval_data_file=args.test_data_file)
    # for key, value in test_results.items():
    #     logger.info("Testing:  %s = %s", key, round(value, 4))

    # results = evaluate(args, model, tokenizer, eval_when_training=True)
    # for key, value in results.items():
    #     logger.info("Validing:  %s = %s", key, round(value, 4))

    not_acc_inc_cnt = 0
    is_early_stop = True

    for idx in range(args.start_epoch, int(args.num_train_epochs)):

        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(idx)

        bar = tqdm(train_dataloader, total=len(train_dataloader))
        tr_num = 0
        train_loss = 0
        for step, batch in enumerate(bar):

            device = next(model.parameters()).device

            inputs = batch[0].to(device)
            att_mask = batch[1].to(device)
            labels = batch[2].to(device)

            model.train()
            loss, logits = model(inputs, att_mask, labels)

            if args.n_gpu > 1:
                loss = loss.mean()
            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            tr_loss += loss.item()
            tr_num += 1
            train_loss += loss.item()
            if avg_loss == 0:
                avg_loss = tr_loss
            avg_loss = round(train_loss / tr_num, 5)
            bar.set_description("epoch {} loss {}".format(idx, avg_loss))

            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1
                
                # 定期清理内存
                if global_step % 100 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                
                if args.local_rank in [-1, 0] and args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    logging_loss = tr_loss
                    tr_nb = global_step

        # if args.local_rank in [-1, 0]:

            # if args.local_rank == -1 and args.evaluate_during_training:
        if args.evaluate_during_training:
            logger.info("  %s = %s", "Epoch", idx)

            test_results = evaluate(args, model, tokenizer, eval_when_training=True,
                                    eval_data_file=args.test_data_file)
            for key, value in test_results.items():
                logger.info("Testing:  %s = %s", key, round(value, 4))

            results = evaluate(args, model, tokenizer, eval_when_training=True)
            for key, value in results.items():
                logger.info("Validing:  %s = %s", key, round(value, 4))

        if results['eval_f1'] >= best_acc:
            not_acc_inc_cnt = 0
            best_acc = results['eval_f1']
            logger.info("  " + "*" * 20)
            logger.info("  Best f1:%s", round(best_acc, 4))
            logger.info("  " + "*" * 20)

            checkpoint_prefix = 'checkpoint-best-acc'
            output_dir = os.path.join(args.output_dir, '{}'.format(checkpoint_prefix))
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            model_to_save = model.module if hasattr(model, 'module') else model
            output_dir = os.path.join(output_dir, '{}'.format('model.bin'))
            torch.save(model_to_save.state_dict(), output_dir)
            logger.info("Saving model checkpoint to %s", output_dir)
        else:
            not_acc_inc_cnt += 1
            logger.info("acc does not increase for %d epochs", not_acc_inc_cnt)
            if not_acc_inc_cnt > 2:
                is_early_stop = True
                break

        # if is_early_stop:
        #     break
        
        # 每个epoch结束后清理内存
        torch.cuda.empty_cache()
        gc.collect()


def evaluate(args, model, tokenizer, eval_when_training=False, eval_data_file=""):
    eval_output_dir = args.output_dir
    eval_data_file = eval_data_file if eval_data_file else args.eval_data_file

    eval_dataset = TextDataset(tokenizer, args, eval_data_file)

    if not os.path.exists(eval_output_dir) and args.local_rank in [-1, 0]:
        os.makedirs(eval_output_dir, exist_ok=True)

    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.eval_batch_size, num_workers=4,
                                 pin_memory=True)

    if args.n_gpu > 1 and eval_when_training is False:
        model = torch.nn.DataParallel(model)

    logger.info("***** Running evaluation *****")
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    nb_eval_steps = 0
    model.eval()
    logits = []
    labels = []
    for batch in eval_dataloader:
        device = next(model.parameters()).device

        inputs = batch[0].to(device)
        att_mask = batch[1].to(device)
        label = batch[2].to(device)

        with torch.no_grad():
            lm_loss, logit = model(inputs, att_mask, label)
            eval_loss += lm_loss.mean().item()
            logits.append(logit.cpu().numpy())
            labels.append(label.cpu().numpy())
        nb_eval_steps += 1

    logits = np.concatenate(logits, 0)
    labels = np.concatenate(labels, 0)
    torch.cuda.empty_cache()
    
    preds = logits[:, 0] > 0.5

    eval_acc = np.mean(labels == preds)
    eval_loss = eval_loss / nb_eval_steps
    perplexity = torch.tensor(eval_loss)

    from sklearn.metrics import f1_score
    f1 = f1_score(labels, preds)

    result = {
        "eval_loss": float(perplexity),
        "eval_acc": round(eval_acc, 4),
        "eval_f1": round(f1, 4),
    }
    return result


def test(args, model, tokenizer):
    eval_dataset = TextDataset(tokenizer, args, args.test_data_file)

    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.eval_batch_size)

    # multi-gpu evaluate - 8-bit模型不支持DataParallel
    if args.n_gpu > 1 and not args.use_8bit:
        model = torch.nn.DataParallel(model)

    logger.info("***** Running Test *****")
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    nb_eval_steps = 0
    model.eval()
    logits = []
    labels = []
    for batch in tqdm(eval_dataloader, total=len(eval_dataloader)):
        device = next(model.parameters()).device
        inputs = batch[0].to(device)
        att_mask = batch[1].to(device)
        label = batch[2].to(device)
        with torch.no_grad():
            lm_loss, logit = model(inputs, att_mask, label)
            eval_loss += lm_loss.mean().item()
            logits.append(logit.cpu().numpy())
            labels.append(label.cpu().numpy())
        nb_eval_steps += 1

    logits = np.concatenate(logits, 0)
    labels = np.concatenate(labels, 0)
    preds = logits[:, 0] > 0.5
    with open(os.path.join(args.output_dir, "predictions.txt"), 'w') as f:
        for example, pred in zip(eval_dataset.examples, preds):
            if pred:
                f.write(example.idx + '\t1\n')
            else:
                f.write(example.idx + '\t0\n')

    eval_acc = np.mean(labels == preds)
    eval_loss = eval_loss / nb_eval_steps

    from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

    class_accuracies = {}
    unique_classes = np.unique(labels)
    for cls in unique_classes:
        class_indices = np.where(labels == cls)[0]
        class_accuracies[cls] = accuracy_score(labels[class_indices], preds[class_indices])

    class_weights = {}
    for cls in unique_classes:
        class_weights[cls] = len(np.where(labels == cls)[0]) / len(labels)

    weighted_accuracy = sum(class_accuracies[cls] * class_weights[cls] for cls in unique_classes)

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = f1_score(labels, preds)
    
    from sklearn.metrics import roc_curve, auc

    fpr_, tpr_, thresholds = roc_curve(labels, logits[:, 0])
    fnr_ls = 1 - tpr_
    index = np.argmin(np.abs(fpr_ - 0.1))
    fnr_at_fpr_0_1 = fnr_ls[index]
    index = np.argmin(np.abs(fpr_ - 0.01))
    fnr_at_fpr_0_01 = fnr_ls[index]

    roc_auc = auc(fpr_, tpr_)
    file = os.path.join(args.output_dir, 'roc_data.npz')
    np.savez(file, fpr_=fpr_, tpr_=tpr_)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[1, 0]).ravel()

    fpr_0 = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr_0 = fn / (fn + tp) if (fn + tp) > 0 else 0
    recall_0 = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision_0 = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1_0 = f1_score(labels, preds, pos_label=0)
    
    fpr_, tpr_, thresholds = roc_curve(labels, 1 - logits[:, 0], pos_label=0)
    fnr_ls = 1 - tpr_
    index = np.argmin(np.abs(fpr_ - 0.1))
    fnr_at_fpr_0_1_ = fnr_ls[index]
    index = np.argmin(np.abs(fpr_ - 0.01))
    fnr_at_fpr_0_01_ = fnr_ls[index]

    roc_auc_0 = auc(fpr_, tpr_)
    file = os.path.join(args.output_dir, 'roc_data_0.npz')
    np.savez(file, fpr_=fpr_, tpr_=tpr_)

    result = {
        "eval_loss": float(eval_loss),
        "eval_acc": round(eval_acc, 4),
        "eval_weighted_acc": round(weighted_accuracy, 4),
        "eval_fpr": round(fpr, 4),
        "eval_fnr": round(fnr, 4),
        "eval_recall": round(recall, 4),
        "eval_precision": round(precision, 4),
        "f1-score": round(f1, 4),
        "eval_auc": round(roc_auc, 4),
        "eval_fpr_0": round(fpr_0, 4),
        "eval_fnr_0": round(fnr_0, 4),
        "eval_recall_0": round(recall_0, 4),
        "eval_precision_0": round(precision_0, 4),
        "f1-score_0": round(f1_0, 4),
        "eval_auc_0": round(roc_auc_0, 4),
        "fnr_at_fpr_0_1": round(fnr_at_fpr_0_1, 4),
        "fnr_at_fpr_0_01": round(fnr_at_fpr_0_01, 4),
        "fnr_at_fpr_0_1_0": round(fnr_at_fpr_0_1_, 4),
        "fnr_at_fpr_0_01_0": round(fnr_at_fpr_0_01_, 4)
    }

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_data_file", default=None, type=str, required=True,
                        help="The input training data file (a text file).")
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--eval_data_file", default=None, type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a text file).")
    parser.add_argument("--test_data_file", default=None, type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a text file).")
    parser.add_argument("--model_type", default="bert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")
    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Optional directory to store the pre-trained models downloaded from s3")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--evaluate_during_training", action='store_true',
                        help="Run evaluation during training at each logging step.")
    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight decay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=1.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform.")
    parser.add_argument("--warmup_steps", default=0, type=int,
                        help="Linear warmup over warmup_steps.")
    parser.add_argument('--logging_steps', type=int, default=50,
                        help="Log every X updates steps.")
    parser.add_argument('--save_steps', type=int, default=50,
                        help="Save checkpoint every X updates steps.")
    parser.add_argument("--no_cuda", action='store_true',
                        help="Avoid using CUDA when available")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--epoch', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="For distributed training: local_rank")
    
    # PEFT相关参数
    parser.add_argument("--use_lora", action='store_true', default=True,
                        help="Whether to use LoRA")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                        help="LoRA dropout")
    parser.add_argument("--use_8bit", action='store_true', default=True,
                        help="Whether to use 8-bit quantization")

    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    
    args.local_rank = local_rank

    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.n_gpu = 1

    args.device = device

    args.per_gpu_train_batch_size = args.train_batch_size // args.n_gpu
    args.per_gpu_eval_batch_size = args.eval_batch_size // args.n_gpu
    
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S',
                        level=logging.INFO if args.local_rank in [-1, 0] else logging.WARN)
    logger.warning("Process rank: %s, device: %s, n_gpu: %s, distributed training: %s",
                   args.local_rank, device, args.n_gpu, bool(args.local_rank != -1))

    set_seed(args.seed)

    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()

    args.start_epoch = 0
    args.start_step = 0
    checkpoint_last = os.path.join(args.output_dir, 'checkpoint-last')
    if os.path.exists(checkpoint_last) and os.listdir(checkpoint_last):
        args.model_name_or_path = os.path.join(checkpoint_last, 'pytorch_model.bin')
        args.config_name = os.path.join(checkpoint_last, 'config.json')
        idx_file = os.path.join(checkpoint_last, 'idx_file.txt')
        with open(idx_file, encoding='utf-8') as idxf:
            args.start_epoch = int(idxf.readlines()[0].strip()) + 1

        step_file = os.path.join(checkpoint_last, 'step_file.txt')
        if os.path.exists(step_file):
            with open(step_file, encoding='utf-8') as stepf:
                args.start_step = int(stepf.readlines()[0].strip())

        logger.info("reload model from {}, resume from {} epoch".format(checkpoint_last, args.start_epoch))

    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.config_name if args.config_name else args.model_name_or_path,
                                          cache_dir=args.cache_dir if args.cache_dir else None)
    config.num_labels = 1
    config.max_position_embeddings = 1024
    tokenizer = tokenizer_class.from_pretrained(args.tokenizer_name)

    # 配置8-bit量化
    if args.use_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
        )
        logger.info("Using 8-bit quantization")
    else:
        quantization_config = None

    if args.model_name_or_path:
        if args.use_8bit:
            # 8-bit量化时，不要使用device_map="auto"，而是手动指定device
            # 这样可以避免多GPU时的设备冲突
            base_model = Qwen2Model.from_pretrained(
                args.model_name_or_path,
                quantization_config=quantization_config,
                device_map={"": args.device},  # 强制使用指定设备
                trust_remote_code=True
            )
        else:
            base_model = Qwen2Model.from_pretrained(args.model_name_or_path)
    else:
        base_model = model_class(config)

    # 准备模型进行k-bit训练
    if args.use_8bit:
        base_model = prepare_model_for_kbit_training(base_model)
    
    # 应用LoRA
    if args.use_lora:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen2的注意力层
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION
        )
        base_model = get_peft_model(base_model, lora_config)
        base_model.print_trainable_parameters()
        logger.info("Using LoRA with r={}, alpha={}".format(args.lora_r, args.lora_alpha))

    model = Model(base_model, config, tokenizer, args)

    if args.local_rank == 0:
        torch.distributed.barrier()

    logger.info("Training/evaluation parameters %s", args)

    # Training
    if args.do_train:
        if args.local_rank not in [-1, 0]:
            torch.distributed.barrier()

        train_dataset = TextDataset(tokenizer, args, args.train_data_file)

        if args.local_rank == 0:
            torch.distributed.barrier()

        train(args, train_dataset, model, tokenizer)

    # Evaluation
    results = {}
    if args.do_eval and args.local_rank in [-1, 0]:
        checkpoint_prefix = 'checkpoint-best-acc/model.bin'
        output_dir = os.path.join(args.output_dir, '{}'.format(checkpoint_prefix))
        model.load_state_dict(torch.load(output_dir))
        model.to(args.device)
        result = evaluate(args, model, tokenizer)
        logger.info("***** Eval results *****")
        for key in sorted(result.keys()):
            logger.info("  %s = %s", key, str(round(result[key], 4)))

    if args.do_test and args.local_rank in [-1, 0]:
        checkpoint_prefix = 'checkpoint-best-acc/model.bin'
        output_dir = os.path.join(args.output_dir, '{}'.format(checkpoint_prefix))
        model.load_state_dict(torch.load(output_dir))
        model.to(args.device)
        result = test(args, model, tokenizer)
        logger.info("***** Test results *****")
        for key in sorted(result.keys()):
            logger.info("  %s = %s", key, str(round(result[key], 4)))

    return results


if __name__ == "__main__":
    main()