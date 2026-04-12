
import logging
import os
from collections import Counter

import torch
# from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.amp import autocast
from torch.optim import AdamW
from tqdm import tqdm
from transformers import HfArgumentParser, set_seed, get_linear_schedule_with_warmup, BertTokenizer

from fonthalu.arguments import FontHaluModelArguments, FontHaluDataArguments, FontHaluTrainingArguments
from fonthalu.data.font import draw_single_char
from fonthalu.data.loaders import MM_LOADERS
from fonthalu.misc import NoOp
from fonthalu.models.font_generation.zi2zi.configuration_zi2zi import Zi2ZiConfig
from fonthalu.models.font_generation.zi2zi.feature_extraction_zi2zi import Zi2ZiFeatureExtractor
from fonthalu.models.font_generation.zi2zi.modeling_zi2zi import Zi2ZiModel, Zi2ZiDiscriminator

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


def d_batch_forward(net_g, net_d, batch, config):
    with autocast(device_type="cuda"):
        # Generator
        outputs_g = net_g(**batch)

        # Discriminator
        outputs_d_real = net_d(batch['x_real'], batch['y_real'],
                               torch.ones_like(batch['y_labels']).float().unsqueeze(1),
                               batch['y_labels'])
        d_loss_real = outputs_d_real.loss_d

        outputs_d_fake = net_d(batch['x_real'], outputs_g.fake_y,
                               torch.zeros_like(batch['y_labels']).float().unsqueeze(1),
                               batch['y_labels'])
        d_loss_fake = outputs_d_fake.loss_d

        category_loss = (outputs_d_fake.loss_category + outputs_d_real.loss_category) * config.Lcategory_penalty / 2.0

        d_loss = d_loss_real + d_loss_fake + category_loss
        return d_loss, {
            'loss_d': d_loss.item(),
            'loss_d_real': d_loss_real.item(),
            'loss_d_fake': d_loss_fake.item(),
            'loss_d_category': category_loss.item(),
        }


def g_batch_forward(net_g, net_d, batch, config: Zi2ZiConfig):
    with autocast(device_type="cuda"):
        # Generator
        outputs_g = net_g(**batch)

        # Discriminator
        outputs_d = net_d(batch['x_real'], outputs_g.fake_y,
                          torch.ones_like(batch['y_labels']).float().unsqueeze(1),
                          batch['y_labels'])
        cheat_loss = outputs_d.loss_d
        fake_category_loss = outputs_d.loss_category * config.Lcategory_penalty

        const_loss = outputs_g.loss_constant * config.Lconst_penalty
        l1_loss = outputs_g.loss_l1 * config.L1_penalty

        loss_g = cheat_loss + l1_loss + fake_category_loss + const_loss
        return loss_g, {
            "loss_g": loss_g.item(),
            "loss_g_cheat": cheat_loss.item(),
            "loss_g_l1": l1_loss.item(),
            "loss_g_category_fake": fake_category_loss.item(),
            "loss_g_constant": const_loss.item(),
        }


def do_train(net_g, net_d, scaler, train_data, training_args, config):
    loss = Counter()
    for step, batch in enumerate(train_data):
        # about stage and sync
        # [(step // 16 % 2 == 0, (step + 1) % 16 == 0) for step in range(100)]

        should_grad_sync_and_apply = batch.pop('should_grad_sync_and_apply')
        gradient_accumulation_steps = batch.pop('gradient_accumulation_steps')

        is_in_d_stage = step // gradient_accumulation_steps % 2 == 0

        if not should_grad_sync_and_apply:
            with autocast(device_type="cuda"):
                if training_args.local_rank != -1:
                    if is_in_d_stage:
                        # with net_d.no_sync():
                        batch_loss, losses = d_batch_forward(net_g, net_d, batch, config)
                    else:
                        # with net_g.no_sync():
                        batch_loss, losses = g_batch_forward(net_g, net_d, batch, config)
                else:
                    if is_in_d_stage:
                        batch_loss, losses = d_batch_forward(net_g, net_d, batch, config)
                    else:
                        batch_loss, losses = g_batch_forward(net_g, net_d, batch, config)

                batch_loss = batch_loss / gradient_accumulation_steps
                scaler.scale(batch_loss).backward()
                loss.update(losses)
        else:
            yield batch, is_in_d_stage, gradient_accumulation_steps, loss
            loss = Counter()


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # initialize the process group
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


# light
# @light_init(params={"training_framework": "pytorch_ddp"})
def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((FontHaluModelArguments, FontHaluDataArguments, FontHaluTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.local_rank in [-1, 0]:
        from fonthalu.logger import TensorboardLogger
        TB_LOGGER = TensorboardLogger()
        TB_LOGGER.create(training_args.logging_dir)
        pbar = tqdm(total=training_args.max_steps)
    else:
        pbar = NoOp()
        TB_LOGGER = NoOp()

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

    config = Zi2ZiConfig.from_pretrained(model_args.model_name_or_path)
    logger.info("Model configurations %s", config)
    tokenizer = BertTokenizer.from_pretrained(model_args.model_name_or_path)
    feature_extractor = Zi2ZiFeatureExtractor.from_pretrained(model_args.model_name_or_path)

    logger.info("getting data")
    train_data = MM_LOADERS[training_args.interchange_mode](tokenizer, feature_extractor,
                                                            model_args, training_args, data_args,
                                                            config)  # infinite data generator

    assert len(train_data.loaders) == 1

    # setup(training_args.local_rank, training_args.n_gpu)

    device = training_args.device
    # torch.cuda.set_device(int(training_args.local_rank))
    # dist.init_process_group("nccl")
    # rank = dist.get_rank()
    # device = rank % torch.cuda.device_count()

    net_g = Zi2ZiModel.from_pretrained(model_args.model_name_or_path)
    # net_g = Zi2ZiModel(config)
    net_g = net_g.to(device)

    net_d = Zi2ZiDiscriminator(config)
    net_d = net_d.to(device)

    logger.info("start training")
    # Training
    if training_args.do_train:

        # do train:
        net_g.train()
        net_d.train()

        scaler = torch.amp.GradScaler()

        optim_g = AdamW(
            net_g.parameters(),
            lr=training_args.learning_rate,
            betas=(training_args.adam_beta1, training_args.adam_beta2),
            eps=training_args.adam_epsilon,
        )
        lr_scheduler_g = get_linear_schedule_with_warmup(optim_g, num_warmup_steps=training_args.warmup_steps,
                                                         num_training_steps=training_args.max_steps)

        optim_d = AdamW(
            net_d.parameters(),
            lr=training_args.learning_rate,
            betas=(training_args.adam_beta1, training_args.adam_beta2),
            eps=training_args.adam_epsilon,
        )
        lr_scheduler_d = get_linear_schedule_with_warmup(optim_d, num_warmup_steps=training_args.warmup_steps,
                                                         num_training_steps=training_args.max_steps)

        # if training_args.local_rank != -1:
        #     net_g = DDP(
        #         net_g,
        #         device_ids=[training_args.local_rank],
        #         output_device=training_args.local_rank,
        #         find_unused_parameters=True)
        #     net_d = DDP(
        #         net_d,
        #         device_ids=[training_args.local_rank],
        #         output_device=training_args.local_rank,
        #         find_unused_parameters=True)

        net_d.zero_grad()
        net_g.zero_grad()

        logger.info("start iterate")
        # do train
        for global_step, (batch, is_in_d_stage, gradient_accumulation_steps, losses) in enumerate(
                do_train(net_g, net_d, scaler, train_data, training_args, config)):
            with autocast(device_type="cuda"):
                if is_in_d_stage:
                    batch_loss, loss = d_batch_forward(net_g, net_d, batch, config)

                    # optim_d.zero_grad()
                    scaler.scale(batch_loss / gradient_accumulation_steps).backward()
                    scaler.unscale_(optim_d)
                    total_norm = torch.nn.utils.clip_grad_norm_(net_d.parameters(), training_args.max_grad_norm)
                    scaler.step(optim_d)
                    scaler.update()
                    lr_scheduler_d.step()

                    TB_LOGGER.add_scalar('train/grad_norm_d', total_norm, global_step)
                    for gid, group in enumerate(optim_d.param_groups):
                        TB_LOGGER.add_scalar(f'train/lr_d_{gid}', group['lr'], global_step)
                    losses.update(loss)
                else:
                    batch_loss, loss = g_batch_forward(net_g, net_d, batch, config)

                    # optim_g.zero_grad()
                    scaler.scale(batch_loss / gradient_accumulation_steps).backward()
                    scaler.unscale_(optim_g)
                    total_norm = torch.nn.utils.clip_grad_norm_(net_g.parameters(), training_args.max_grad_norm)
                    scaler.step(optim_g)
                    scaler.update()
                    lr_scheduler_g.step()

                    TB_LOGGER.add_scalar('train/grad_norm_g', total_norm, global_step)
                    for gid, group in enumerate(optim_g.param_groups):
                        TB_LOGGER.add_scalar(f'train/lr_g_{gid}', group['lr'], global_step)
                    losses.update(loss)

                for k, v in losses.items():
                    TB_LOGGER.add_scalar(f'train/{k}', v / gradient_accumulation_steps, global_step)

                for k, v in train_data.all_epochs.items():
                    TB_LOGGER.add_scalar(f'train_epoch/{k}', v, global_step)

                net_g.zero_grad()
                net_d.zero_grad()
                TB_LOGGER.step()
                pbar.update(1)

            if global_step % training_args.save_steps == 0 and global_step > 0:
                # do train:
                net_g.eval()

                src = '大威天龙大罗法咒世尊地藏波若诸佛'
                src_font = "/text/multi-lingual/TextRecognition/fonts/zh/simplified/方正新报宋简体.TTF"

                with torch.no_grad():
                    for label_idx in range(100):
                        try:
                            x_images = [draw_single_char(ch, src_font, 256) for ch in src]

                            true_font = config.fonts[label_idx]
                            y_images = [draw_single_char(ch, true_font, 256) for ch in src]
                            label_list = [label_idx for _ in src]

                            chars, x_images_filtered, y_images_filtered, y_labels_filtered = [], [], [], []
                            for ch, x_image, y_image, y_label in zip(src, x_images, y_images, label_list):
                                if x_image is not None and y_image is not None:
                                    chars.append(ch)
                                    x_images_filtered.append(x_image)
                                    y_images_filtered.append(y_image)
                                    y_labels_filtered.append(y_label)

                            if not x_images_filtered or not y_images_filtered:
                                continue

                            img_list = feature_extractor(x_images_filtered,
                                                         return_tensors='pt').pixel_values.unsqueeze(1).to(device)
                            label_list = torch.tensor(y_labels_filtered, device=device)
                            outputs = net_g.inference(img_list, label_list)

                            true_img_list = feature_extractor(y_images_filtered,
                                                              return_tensors='pt').pixel_values.unsqueeze(1).to(device)

                            new_image = torch.zeros((1, 256 * 3, 256 * len(chars))).to(device)
                            for i, (x_img, fake_img, y_img) in enumerate(zip(img_list, outputs.fake_y, true_img_list)):
                                s = i * 256
                                e = (i + 1) * 256
                                new_image[0, :256, s:e] = x_img
                                new_image[0, 256:512, s: e] = fake_img
                                new_image[0, 512:768, s:e] = y_img

                            TB_LOGGER.add_image(f"{src}:{os.path.basename(config.fonts[label_idx])}",
                                                new_image, global_step)
                        except:
                            pass

                ckpt_output_dir = os.path.join(training_args.output_dir, 'ckpt' + str(global_step))
                tokenizer.save_pretrained(ckpt_output_dir)
                config.save_pretrained(ckpt_output_dir)
                # processor.save_pretrained(ckpt_output_dir)  # for speech
                if training_args.local_rank != -1:
                    net_g.module.save_pretrained(ckpt_output_dir)
                else:
                    net_g.save_pretrained(ckpt_output_dir)

                # do train:
                net_g.train()

            if global_step > training_args.max_steps:
                break

    cleanup()


if __name__ == "__main__":
    main()
