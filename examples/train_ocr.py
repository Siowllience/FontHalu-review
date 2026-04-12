
import logging
import os
import random
from collections import Counter
from glob import glob

import torch
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from torch.cuda.amp import autocast
from torch.optim import AdamW
from tqdm import tqdm
from transformers import HfArgumentParser, set_seed, get_linear_schedule_with_warmup, VisionEncoderDecoderModel, \
    ViTFeatureExtractor, BertTokenizer, VisionEncoderDecoderConfig

from fonthalu.arguments import WenxinModelArguments, WenxinDataArguments, WenxinTrainingArguments
from fonthalu.data.loaders import MM_LOADERS
from fonthalu.misc import NoOp

# cer_metric = load_metric("cer")

logger = logging.getLogger(__name__)
BUFSIZE = 40960000


def update_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
                      for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=0)
    return output


def compute_metrics(processor, pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)

    return {"cer": cer}


def do_train(model, scaler, train_data, training_args):
    loss = Counter()
    for step, batch in enumerate(train_data):
        should_grad_sync_and_apply = batch.pop('should_grad_sync_and_apply')
        gradient_accumulation_steps = batch.pop('gradient_accumulation_steps')

        if not should_grad_sync_and_apply:
            with autocast():
                if training_args.local_rank != -1:
                    with model.no_sync():
                        outputs = model(**batch, return_dict=True)
                        batch_loss = outputs.loss / gradient_accumulation_steps
                else:
                    outputs = model(**batch, return_dict=True)
                    batch_loss = outputs.loss / gradient_accumulation_steps

            scaler.scale(batch_loss).backward()
            loss.update({"loss": outputs.loss.item()})
        else:
            yield batch, gradient_accumulation_steps, loss
            loss = Counter()


# light
# @light_init(params={"training_framework": "pytorch_ddp"})
def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((WenxinModelArguments, WenxinDataArguments, WenxinTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.local_rank in [-1, 0]:
        from fonthalu.logger import TensorboardLogger
        TB_LOGGER = TensorboardLogger()
        TB_LOGGER.create(training_args.logging_dir)
        pbar = tqdm(total=training_args.max_steps)
    else:
        pbar = NoOp()
        TB_LOGGER = NoOp()
    # training_args.local_rank = 0  # for debug

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Data parameters %s", data_args)

    # set_seed(training_args.seed)
    set_seed(training_args.seed + training_args.process_index)

    config = VisionEncoderDecoderConfig.from_pretrained(model_args.model_name_or_path)
    config.fonts_dir = "fonts/zh"
    logger.info("Model configurations %s", config)
    # processor = TrOCRProcessor.from_pretrained(model_args.model_name_or_path)
    # tokenizer = processor.tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_args.model_name_or_path)
    feature_extractor = ViTFeatureExtractor.from_pretrained(model_args.model_name_or_path)

    logger.info("getting data")
    train_data = MM_LOADERS[training_args.interchange_mode](tokenizer, feature_extractor,
                                                            model_args, training_args, data_args,
                                                            config)  # infinite data generator

    assert len(train_data.loaders) == 1 and 'text_recognition' in train_data.loaders

    # config.num_labels = clue_tasks_num_labels.get(data_args.text_editing_task_name)

    # model.resize_token_embeddings(len(tokenizer))
    # model = VisionEncoderDecoderModel(config)
    model = VisionEncoderDecoderModel.from_pretrained(model_args.model_name_or_path)

    # set special tokens used for creating the decoder_input_ids from the labels
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    # make sure vocab size is set correctly
    model.config.vocab_size = model.config.decoder.vocab_size

    # set beam search parameters
    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.max_length = 64
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.length_penalty = 2.0
    model.config.num_beams = 4

    device = training_args.device
    model = model.to(device)

    best_pt = model_args.best_pt
    if best_pt:
        logger.info(f"Loading best checkpoint from: {best_pt}")
        model.load_state_dict(torch.load(best_pt, map_location=device), strict=True)

    logger.info("init trainer")
    # Initialize our Trainer

    logger.info("start training")
    # Training
    if training_args.do_train:

        # do train:
        model.train()

        scaler = torch.cuda.amp.GradScaler()

        no_decay = ["bias", "LayerNorm.weight"]

        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": training_args.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=training_args.learning_rate,
            betas=(training_args.adam_beta1, training_args.adam_beta2),
            eps=training_args.adam_epsilon,
        )
        lr_scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=training_args.warmup_steps,
                                                       num_training_steps=training_args.max_steps)

        if os.path.isfile(os.path.join(model_args.model_name_or_path, "scheduler.pt")):
            optimizer.load_state_dict(model_args.model_name_or_path + '')

        # os.environ['MASTER_ADDR'] = 'localhost'  # for debug
        # os.environ['MASTER_PORT'] = '8888'
        # torch.distributed.init_process_group(backend='nccl',init_method='env://',
        # world_size=1, rank=training_args.local_rank)  # for debug
        if training_args.local_rank != -1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[training_args.local_rank],
                output_device=training_args.local_rank,
                find_unused_parameters=True)
        model.zero_grad()

        logger.info("start iterate")
        # do train
        for global_step, (batch, gradient_accumulation_steps, losses) in enumerate(
                do_train(model, scaler, train_data, training_args)):
            with autocast():
                outputs = model(**batch, return_dict=True)
                batch_loss = outputs.loss / gradient_accumulation_steps

            scaler.scale(batch_loss).backward()
            losses.update({"loss": outputs.loss.item()})
            scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training_args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            model.zero_grad()
            pbar.update(1)

            TB_LOGGER.add_scalar('train/grad_norm', total_norm, global_step)
            for k, v in losses.items():
                TB_LOGGER.add_scalar(f'train/{k}', v / gradient_accumulation_steps, global_step)

            for k, v in train_data.all_epochs.items():
                TB_LOGGER.add_scalar(f'train_epoch/{k}', v, global_step)
            for gid, group in enumerate(optimizer.param_groups):
                TB_LOGGER.add_scalar(f'train/lr_{gid}', group['lr'], global_step)
            TB_LOGGER.step()

            if global_step % training_args.save_steps == 0 and global_step > 0:
                for image_path in random.choices(glob('font_images/*.jpg'), k=10):
                    image = Image.open(image_path).convert("RGB")
                    pixel_values = feature_extractor(image, return_tensors="pt").pixel_values
                    generated_ids = model.generate(pixel_values.cuda())
                    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

                    prop = FontProperties()
                    prop.set_file('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')
                    fig, ax = plt.subplots()
                    ax.imshow(image)
                    ax.set_title(generated_text, fontproperties=prop)

                    TB_LOGGER.add_figure(f'{os.path.basename(image_path)}', fig, global_step)

                ckpt_output_dir = os.path.join(training_args.output_dir, 'ckpt' + str(global_step))
                tokenizer.save_pretrained(ckpt_output_dir)
                config.save_pretrained(ckpt_output_dir)
                # processor.save_pretrained(ckpt_output_dir)  # for speech
                if training_args.local_rank != -1:
                    model.module.save_pretrained(ckpt_output_dir)
                else:
                    model.save_pretrained(ckpt_output_dir)

            if global_step > training_args.max_steps:
                break


if __name__ == "__main__":
    main()
