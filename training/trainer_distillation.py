from functools import partial
import html
import re
import einops
import ftfy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import copy
import random

from pytorch_lightning import LightningModule, Trainer
import pytorch_lightning

from pytorch_lightning.loggers import TensorBoardLogger
import warnings
warnings.filterwarnings("ignore")
import tqdm

from models import *
from utils import *

from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler

from transformers import T5TokenizerFast, UMT5EncoderModel

from einops.layers.torch import Rearrange, Reduce

import datasets

from pytorch_lightning.callbacks import ModelCheckpoint

torch.backends.cuda.enable_flash_sdp(True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from typing import List
from torchvision.utils import save_image
import imageio

class MyFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):
    def index_for_timestep(self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        # schedule_timesteps = torch.round(schedule_timesteps).long().to(timestep.device)
        # timestep = torch.round(timestep).long()
        # indices = (schedule_timesteps == timestep).nonzero()

        # # The sigma index that is taken for the **very** first `step`
        # # is always the second index (or the last index if there is only 1)
        # # This way we can ensure we don't accidentally skip a sigma in
        # # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        # pos = 1 if len(indices) > 1 else 0

        # return indices[pos].item()

        return torch.argmin(
            (timestep - schedule_timesteps.to(timestep.device)).abs(), dim=0).item()

class GenerationTrainer(LightningModule):
    def __init__(self, opt, configure_model=False, load_recon_ema=False):
        super().__init__()
        self.save_hyperparameters(opt)
        self.opt = opt

        self.max_num_seen_frames = 1

        self.latent_dim = 48
        self.temporal_downsample_factor = 4
        self.spatial_downsample_factor = 16

        self.feat_dim = 1024

        self.latent_patch_size = 2

        self.configured_model = False

        self.dis_steps = 0

        self.denoising_steps = self.opt.denoising_steps

        if configure_model:
            self.configure_model()

    def configure_model(self):
        if self.configured_model:
            return

        model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

        # Recon Part (needs to load from ckpt, frozen in this stage)
        self.vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32).eval().to(self.device)

        from models.autoencoder_kl_wan import WanCausalConv3d
        with torch.no_grad():
            for name, module in self.vae.named_modules():
                if isinstance(module, WanCausalConv3d):
                    time_pad = module._padding[4]
                    module.padding = (0, module._padding[2], module._padding[0])
                    module._padding = (0, 0, 0, 0, 0, 0)
                    module.weight = torch.nn.Parameter(module.weight[:, :, time_pad:].clone())

        self.vae.requires_grad_(False)

        self.register_buffer('latents_mean', torch.tensor(self.vae.config.latents_mean).float().view(1, self.vae.config.z_dim, 1, 1, 1).to(self.device))
        self.register_buffer('latents_std', torch.tensor(self.vae.config.latents_std).float().view(1, self.vae.config.z_dim, 1, 1, 1).to(self.device))

        self.latent_scale_fn = lambda x: (x.latent_dist.sample() - self.latents_mean) / self.latents_std
        self.latent_unscale_fn = lambda x: x * self.latents_std + self.latents_mean

        self.tokenizer = T5TokenizerFast.from_pretrained(model_id, subfolder="tokenizer")

        self.text_encoder = UMT5EncoderModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float32).eval().requires_grad_(False).to(self.device)

        # LORA
        self.transformer = WanTransformer3DModel.from_pretrained(model_id, subfolder="transformer", torch_dtype=torch.float32).train().requires_grad_(True)
        
        self.transformer.to(self.device)
        self.transformer.patch_embedding.weight = nn.Parameter(F.pad(self.transformer.patch_embedding.weight, (0, 0, 0, 0, 0, 0, 0, 6 + self.latent_dim)))
        # self.transformer.rope.freqs_f[:] = self.transformer.rope.freqs_f[:1]

        weight = self.transformer.proj_out.weight.reshape(self.latent_patch_size ** 2, self.latent_dim, self.transformer.proj_out.weight.shape[1])
        bias = self.transformer.proj_out.bias.reshape(self.latent_patch_size ** 2, self.latent_dim)

        extra_weight = torch.randn(self.latent_patch_size ** 2, self.feat_dim, self.transformer.proj_out.weight.shape[1], device=self.device) * 0.02
        extra_bias = torch.zeros(self.latent_patch_size ** 2, self.feat_dim, device=self.device)
 
        self.transformer.proj_out.weight = nn.Parameter(torch.cat([weight, extra_weight], dim=1).flatten(0, 1).detach().clone())
        self.transformer.proj_out.bias = nn.Parameter(torch.cat([bias, extra_bias], dim=1).flatten(0, 1).detach().clone())

        self.transformer.requires_grad_(True)

        self.recon_decoder = WANDecoderPixelAligned3DGSReconstructionModel(self.vae, self.feat_dim, use_render_checkpointing=True, use_network_checkpointing=True).train().requires_grad_(True).to(self.device)

        self.real_score_transformer = copy.deepcopy(self.transformer).requires_grad_(False).eval()
        self.fake_score_transformer = copy.deepcopy(self.transformer).requires_grad_(True)

        class ResBlock(nn.Module):
            def __init__(self, in_ch, out_ch, downsample=False):
                super().__init__()
                self.net = nn.Sequential(
                        nn.Conv2d(in_ch, out_ch, 3, 2 if downsample else 1, 1),
                        nn.GroupNorm(8, out_ch),
                        nn.GELU(approximate="tanh"),
                        nn.Conv2d(out_ch, out_ch, 3, 1, 1),
                    )
                
                if downsample or out_ch != in_ch:
                    self.res = nn.Conv2d(in_ch, out_ch, 3, 2 if downsample else 1, 1)
                else:
                    self.res = nn.Identity()
                
            def forward(self, x, skip=None):
                if skip is not None:
                    x = (skip + self.res(x) + self.net(x)) / math.sqrt(3)
                else:
                    x = (self.res(x) + self.net(x)) / math.sqrt(2)
                return x

        # self.cls_head = nn.Sequential(
        #         ResBlock(self.feat_dim, self.feat_dim, downsample=True),
        #         ResBlock(self.feat_dim, self.feat_dim, downsample=True),
        #         ResBlock(self.feat_dim, self.feat_dim, downsample=True),
        #         ResBlock(self.feat_dim, self.feat_dim, downsample=True),
        #         nn.AdaptiveAvgPool2d((4, 4)),
        #         nn.GroupNorm(8, self.feat_dim),
        #         nn.GELU(approximate="tanh"),
        #         nn.Conv2d(self.feat_dim, 1, 4, 1, 0),
        # )

        self.cls_head = nn.Sequential(
                ResBlock(self.feat_dim, self.feat_dim, downsample=True),
                ResBlock(self.feat_dim, self.feat_dim * 2, downsample=True),
                ResBlock(self.feat_dim * 2, self.feat_dim * 4, downsample=True),
                # ResBlock(self.feat_dim * 4, self.feat_dim * 8, downsample=True),
                # nn.AdaptiveAvgPool2d((4, 4)),
                nn.GroupNorm(8, self.feat_dim * 4),
                nn.GELU(approximate="tanh"),
                nn.Conv2d(self.feat_dim * 4, 1, 3, 1, 1),
        )

        # basic init
        for m in self.cls_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # init output layer
        nn.init.zeros_(self.cls_head[-1].weight)

        self.task_embeds = nn.ParameterDict({
            'scene_2d': nn.Parameter(torch.randn(1, 32, self.transformer.config.text_dim, device=self.device) * 0.001),
            'scene_3d': nn.Parameter(torch.randn(1, 32, self.transformer.config.text_dim, device=self.device) * 0.001),
            'scene_3d_novel': nn.Parameter(torch.randn(1, 32, self.transformer.config.text_dim, device=self.device) * 0.001),
        })

        self.step_embeds = nn.ParameterList([
            nn.Parameter(torch.randn(1, 32, self.transformer.config.text_dim, device=self.device) * 0.001) for _ in range(len(self.denoising_steps))
        ])

        self.scheduler = MyFlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", shift=3)

        self.sample_scheduler = MyFlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", shift=3)

        # self.scheduler.set_shift(3)
        print(self.scheduler.timesteps[self.denoising_steps])

        self.transformer.enable_gradient_checkpointing()
        self.transformer.gradient_checkpointing = True

        self.real_score_transformer.disable_gradient_checkpointing()
        self.real_score_transformer.gradient_checkpointing = False

        self.fake_score_transformer.enable_gradient_checkpointing()
        self.fake_score_transformer.gradient_checkpointing = True

        self.register_buffer('timesteps', self.scheduler.timesteps.clone())

        self.min_step_id = torch.argmin((self.timesteps - self.scheduler.config.num_train_timesteps * 0.98).abs(), dim=0).item()
        self.max_step_id = torch.argmin((self.timesteps - self.scheduler.config.num_train_timesteps * 0.02).abs(), dim=0).item() + 1

        # self.min_step_id = int(self.scheduler.config.num_train_timesteps * 0.02)
        # self.max_step_id = int(self.scheduler.config.num_train_timesteps * 0.98)

        print(self.min_step_id, self.max_step_id)

        self.configured_model = True

        if self.opt.training.use_ema:
            self.ema_transformer = copy.deepcopy(self.transformer).eval().requires_grad_(False).to(self.device)
            self.ema_recon_decoder = copy.deepcopy(self.recon_decoder).eval().requires_grad_(False).to(self.device)

        self.use_feedback = False

    def add_feedback_for_transformer(self):
        self.use_feedback = True

        # one for last feature, one for last predicted x0, one for current noise
        self.transformer.patch_embedding.weight = nn.Parameter(F.pad(self.transformer.patch_embedding.weight, (0, 0, 0, 0, 0, 0, 0, self.feat_dim + self.latent_dim)))
        

    def configure_optimizers(self):
        params_and_lrs = []
        # modules += [self.lpips_fn.dis_blocks]
        params_and_lrs.append({"params": self.fake_score_transformer.parameters(), "lr": self.opt.training.learning_rates.dis})
        params_and_lrs.append({"params": self.transformer.parameters(), "lr": self.opt.training.learning_rates.gen})
        params_and_lrs.append({"params": self.recon_decoder.parameters(), "lr": self.opt.training.learning_rates.gen})
        params_and_lrs.append({"params": self.cls_head.parameters(), "lr": self.opt.training.learning_rates.dis})
        params_and_lrs.append({"params": self.task_embeds.parameters(), "lr": self.opt.training.learning_rates.dis})
        params_and_lrs.append({"params": self.step_embeds.parameters(), "lr": self.opt.training.learning_rates.dis})

        optimizer = torch.optim.AdamW(params_and_lrs, weight_decay=self.opt.training.weight_decay, betas=self.opt.training.betas)

        def lr_fn(step):
            if step < self.opt.training.warmup_steps:
                return step / self.opt.training.warmup_steps
            elif step < self.opt.training.decay_steps:
                return 1
            else:
                return (self.opt.training.max_steps - step) / (self.opt.training.max_steps - self.opt.training.decay_steps)

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step"}
        }
    
    def on_save_checkpoint(self, checkpoint):
        for key in list(checkpoint['state_dict'].keys()):
            if key.startswith('text_encoder') or \
               key.startswith('image_encoder') or \
               key.startswith('vae') or \
               key.startswith('real_score_transformer'):
                
                del checkpoint['state_dict'][key]
                    
    def on_load_checkpoint(self, checkpoint):
        # for key in list(checkpoint['state_dict'].keys()):
        #     if key.startswith('recon_decoder.gs_head.gs_proj'):
                
        #         checkpoint['state_dict'][key]
        pass
    
    def fetch_real_batch(self, source, mode='train'):
        if mode == 'train':
            real_loaders = self.train_loaders
        else:
            real_loaders = self.val_loaders

        i = random.choices(range(len(real_loaders[source]['p'])), real_loaders[source]['p'], k=1)[0]

        # ddp时，保证采样出的i在各个rank上相等
        all_i = self.all_gather(torch.IntTensor([i]).to(self.device))
        i = all_i[0].item()

        try:
            batch = next(real_loaders[source]['iters'][i])
        except StopIteration:
            real_loaders[source]['iters'][i] = iter(real_loaders[source]['loaders'][i])
            batch = next(real_loaders[source]['iters'][i])

        batch = self._apply_batch_transfer_handler(batch, self.device)
        return batch
    
    def encode_text(self, texts):
        max_sequence_length = 512

        texts = [text if isinstance(text, str) else "" for text in texts]

        text_inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        text_embeds = self.text_encoder(text_input_ids.to(self.device), mask.to(self.device)).last_hidden_state
        text_embeds = [u[:v] for u, v in zip(text_embeds, seq_lens)]
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in text_embeds], dim=0
        )
        return text_embeds.float()

    @torch.no_grad()
    def on_after_backward(self, *args, **kwargs):
        if self.optimizer_type == "gen":
            for name, param in self.fake_score_transformer.named_parameters():
                if param.requires_grad:
                    param.grad = None
            for name, param in self.cls_head.named_parameters():
                if param.requires_grad:
                    param.grad = None
            for name, param in self.task_embeds.named_parameters():
                if param.requires_grad:
                    param.grad = None
            for name, param in self.step_embeds.named_parameters():
                if param.requires_grad:
                    param.grad = None

    def forward_generator(self, noisy_latents, raymaps, condition_latents, t, text_embeds, cameras, render_cameras, image_height, image_width, need_3d_mode=True):

        out = self.transformer(
            hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
            timestep=t,
            encoder_hidden_states=text_embeds,
            return_dict=False,
        )[0]

        v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
               
        sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
        latents_pred_2d = noisy_latents - sigma * v_pred

        if need_3d_mode:
            scene_params = self.recon_decoder(
                                einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                einops.rearrange(self.latent_unscale_fn(latents_pred_2d.detach()), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                cameras
                            ).flatten(1, -2)

            images_pred, _ = self.recon_decoder.render(scene_params.unbind(0), render_cameras, image_height, image_width, bg_mode="white")

            latents_pred_3d = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                            einops.rearrange(images_pred, 'B T C H W -> (B T) C H W', T=images_pred.shape[1]).unsqueeze(2)
                        )).squeeze(2), '(B T) C H W -> B C T H W', T=images_pred.shape[1])

        return {
            '2d': latents_pred_2d,
            '3d': latents_pred_3d if need_3d_mode else None,
            'rgb_3d': images_pred if need_3d_mode else None,
            'scene': scene_params if need_3d_mode else None,
            'feat': feats
        }
    
    def training_step(self, fake_batch, batch_idx):
        n_novel_frames = 24
        n_normalzation_frames = None

        if self.dis_steps == 0:
            if True:
                if hasattr(self, 'batch'):
                    del self.batch

                task_id = random.choices([0, 1, 2], [1, 3, 1], k=1)[0]
                all_task_id = self.all_gather(torch.IntTensor([task_id]).to(self.device))
                task_id = all_task_id[0].item()

                task = ['scene_2d', 'scene_3d', 'scene_3d_novel'][task_id]

                data_source_id = random.choices([0, 1], [2, 1], k=1)[0]
                all_data_source_id = self.all_gather(torch.IntTensor([data_source_id]).to(self.device))
                data_source_id = all_data_source_id[0].item()

                data_source = ['scene', 'combined'][data_source_id]

                assert self.max_num_seen_frames <= 1
                if data_source == 'scene':
                    batch = self.fetch_real_batch('scene', mode='train')
                else:
                    batch = self.fetch_real_batch('combined', mode='train')

                batch['cameras'], ref_w2c, T_norm = normalize_cameras(batch['cameras'], return_meta=True, n_frame=n_normalzation_frames)
                batch['novel_cameras'] = normalize_cameras(batch['novel_cameras'], ref_w2c=ref_w2c, T_norm=T_norm, n_frame=n_normalzation_frames)
              
                with torch.no_grad():
                    images = batch['images']
                    cameras = batch['cameras']
                    
                    batch_size = cameras.shape[0]
                    n_frame = cameras.shape[1]

                    image_height = images.shape[3]
                    image_width = images.shape[4]

                    if hasattr(batch, 'masks') and batch['masks'] is not None:
                        masks = batch['masks']
                        if n_frame > 1:
                            for i in range(batch_size):

                                if masks[i].sum() >= 1 and random.random() > 0.9:
                                    batch['text'][i] = ""
                    else:

                        masks = torch.zeros(batch_size, n_frame, device=self.device)

                        if n_frame > 1:
                            for i in range(batch_size):
                                random_num_seen_frames = random.randint(0, self.max_num_seen_frames)
                                # 随机选择random_num_seen_frames个frame
                                seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                                masks[i, seen_frames] = 1

                                if random_num_seen_frames >=1 and random.random() > 0.9:
                                    batch['text'][i] = ""

                    batch['text'] = ["[Static] " + batch['text'][i] for i in range(batch_size)]

                    if task in ['scene_3d_novel']:
                        novel_cameras = batch['novel_cameras']
                        novel_images = batch['novel_images']
                    else:
                        novel_cameras = cameras
                        novel_images = images

                    if data_source == 'scene':

                        latent_priors = self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                        condition_latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame) * masks[:, None, :, None, None]

                        if task in ['scene_3d_novel']:
                            novel_latents = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                                        einops.rearrange(novel_images, 'B T C H W -> (B T) C H W').unsqueeze(2)
                                    )).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)
                        else:
                            novel_latents = latents

                        novel_images = novel_images

                    else:

                        latent_priors = self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=1)

                        # 因为不是scene来源的话，latents只会用在condition而不会过fake score，所以不用重新采样
                        condition_latents = latents.repeat(1, 1, n_frame, 1, 1) * masks[:, None, :, None, None]

                        novel_latents = None

                        novel_images = images.repeat(1, 1, n_frame, 1, 1)

                    raymaps = einops.rearrange(
                        create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor),
                        'B T H W C -> B C T H W',
                        T=n_frame
                    ) 
                    
                    text_embeds = self.encode_text(batch['text'])

                    target_denoising_step = random.choices(range(len(self.denoising_steps)), k=1)[0]
                    # ddp时，保证采样出的i在各个rank上相等，使用fsdp时，必须相等。
                    all_target_denoising_step = self.all_gather(torch.IntTensor([target_denoising_step]).to(self.device))
                    target_denoising_step = all_target_denoising_step[0].item()

                    if not hasattr(self, 'neg_text_embeds'):
                        self.neg_text_embeds = self.encode_text(["[Static] "])

                    neg_text_embeds = self.neg_text_embeds.repeat(batch_size, 1, 1)

                    batch.update(task=task, data_source=data_source, latents=latents, raymaps=raymaps, masks=masks, condition_latents=condition_latents, text_embeds=text_embeds, neg_text_embeds=neg_text_embeds, novel_images=novel_images, novel_cameras=novel_cameras, novel_latents=novel_latents, target_denoising_step=target_denoising_step)

            with torch.no_grad():

                latents = batch['latents']
                masks = batch['masks']
                condition_latents = batch['condition_latents']
                text_embeds = batch['text_embeds']
                neg_text_embeds = batch['neg_text_embeds']
                novel_cameras = batch['novel_cameras']
                novel_images = batch['novel_images']

                raymaps = batch['raymaps']

                task = batch['task']
                data_source = batch['data_source']
                target_denoising_step = batch['target_denoising_step']

                images = batch['images']
                cameras = batch['cameras']

                batch_size = cameras.shape[0]
                n_frame = cameras.shape[1]

                image_height = images.shape[3]
                image_width = images.shape[4]

                noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                noisy_latents = noise

                if self.use_feedback:
                    prev_latents_pred = torch.zeros(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                    prev_feats = torch.zeros(batch_size, self.feat_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                for i in range(target_denoising_step):
                    t_ids = torch.full((latents.shape[0],), self.denoising_steps[i], device=self.device)

                    t = self.timesteps[t_ids]

                    if self.use_feedback:
                        _condition_latents = torch.cat([condition_latents, prev_feats, prev_latents_pred], dim=1)
                    else:
                        _condition_latents = condition_latents

                    out = self.forward_generator(noisy_latents, raymaps, _condition_latents, t, text_embeds, cameras, cameras, image_height, image_width, need_3d_mode=True)

                    latents_pred = out["3d"]

                    if self.use_feedback:
                        prev_latents_pred = latents_pred
                        prev_feats = out['feat']

                    noise = torch.randn_like(latents_pred)

                    noisy_latents = self.scheduler.scale_noise(latents_pred, self.timesteps[torch.full((latents.shape[0],), self.denoising_steps[i + 1], device=self.device)], noise)

            # then we use novel cameras for distillation
            with torch.enable_grad():

                t_ids = torch.full((latents.shape[0],), self.denoising_steps[target_denoising_step], device=self.device)

                t = self.timesteps[t_ids]

                if self.use_feedback:
                    _condition_latents = torch.cat([condition_latents, prev_feats, prev_latents_pred], dim=1)
                else:
                    _condition_latents = condition_latents

                out = self.transformer(
                        hidden_states=torch.cat([noisy_latents, raymaps, _condition_latents], dim=1),
                        timestep=t,
                        encoder_hidden_states=text_embeds,
                        return_dict=False,
                    )[0]

                v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
                        
                sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
                latents_pred = noisy_latents - sigma * v_pred

                scene_params = self.recon_decoder(
                                einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                einops.rearrange(self.latent_unscale_fn(latents_pred.detach()), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                cameras
                ).flatten(1, -2)

                # outs = {'latents_pred': latents_pred.detach(), 'scene_params': scene_params.detach()}

                # 随机采样相机进行后续的distillation
                random_stride = random.randint(1, 1)
                camera_ids = torch.cat([torch.full((n_novel_frames,), i, device=self.device) for i in range(batch_size)], dim=0),\
                    torch.cat([torch.arange(n_novel_frames, device=self.device) * random_stride + torch.randint(0, n_frame - ((n_novel_frames - 1) * random_stride + 1) + 1, (1,), device=self.device) for _ in range(batch_size)], dim=0)

                novel_images_pred, novel_depths_pred = self.recon_decoder.render(scene_params.unbind(0), batch['novel_cameras'][camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)), image_height, image_width, bg_mode="random")

                latents_pred_3d = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                            einops.rearrange(novel_images_pred, 'B T C H W -> (B T) C H W', T=novel_images_pred.shape[1]).unsqueeze(2)
                        )).squeeze(2), '(B T) C H W -> B C T H W', T=novel_images_pred.shape[1])

                latents_pred_2d = latents_pred.transpose(1, 2)[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)).transpose(1, 2)

                novel_latents_pred = latents_pred_3d if task in ['scene_3d', 'scene_3d_novel'] else latents_pred_2d

                novel_raymaps = einops.rearrange(
                    create_raymaps(normalize_cameras(batch['novel_cameras'][camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)), n_frame=n_normalzation_frames), image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor), 
                    'B T H W C -> B C T H W',
                    T=n_novel_frames
                )

                if task in ['scene_3d_novel']:
                    novel_condition_latents = torch.zeros_like(novel_latents_pred)
                    novel_masks = torch.zeros_like(masks[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)))
                elif task in ['scene_2d', 'scene_3d']:
                    novel_condition_latents = condition_latents.transpose(1, 2)[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)).transpose(1, 2)
                    novel_masks = masks[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames))

            # add noise
            with torch.enable_grad():

                t_id_start = max(self.min_step_id, 0 if random.random() > 0.1 else self.denoising_steps[target_denoising_step])
                t_id_end = min(self.max_step_id, self.denoising_steps[target_denoising_step + 1] if target_denoising_step < len(self.denoising_steps) - 1 else self.scheduler.config.num_train_timesteps)
                # t_id_end = self.max_step_id

                t_ids = torch.randint(t_id_start, t_id_end, (novel_latents_pred.shape[0],), device=self.device)

                # t_ids = torch.randint(0, self.scheduler.config.num_train_timesteps, (novel_latents_pred.shape[0],), device=self.device).clamp(self.min_step_id, self.max_step_id)

                t = self.timesteps[t_ids]

                noise = torch.randn_like(novel_latents_pred)

                noisy_latents = self.scheduler.scale_noise(novel_latents_pred, t, noise)

            # real scorer
            with torch.no_grad():
                text_guidance_scale = 3.0

                _novel_raymaps = novel_raymaps

                # 分开写可以降低显存占用，速度会略微降低
                v_pred_real_scorer_text = self.real_score_transformer(
                                hidden_states=torch.cat([noisy_latents, _novel_raymaps, novel_condition_latents], dim=1),
                                timestep=t,
                                encoder_hidden_states=text_embeds,
                                return_dict=False,
                            )[0][:, :self.latent_dim]

                v_pred_real_scorer_uncond = self.real_score_transformer(
                                hidden_states=torch.cat([noisy_latents, _novel_raymaps, novel_condition_latents], dim=1),
                                timestep=t,
                                encoder_hidden_states=neg_text_embeds,
                                return_dict=False,
                            )[0][:, :self.latent_dim]

                v_pred_real_scorer = v_pred_real_scorer_uncond + text_guidance_scale * (v_pred_real_scorer_text - v_pred_real_scorer_uncond)
            
            if data_source == 'scene':
                with torch.enable_grad():     
                    out = self.fake_score_transformer(
                                    hidden_states=torch.cat([noisy_latents, novel_raymaps, novel_condition_latents], dim=1),
                                    timestep=t,
                                    encoder_hidden_states=torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1),
                                    return_dict=False
                                )[0]
                    
                v_pred_fake_scorer, fake_feats = out.split([self.latent_dim, self.feat_dim], dim=1)

                v_pred_fake_scorer = v_pred_fake_scorer.detach()

                fake_dis_score = self.cls_head(einops.rearrange(fake_feats, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))

                loss_g_gan = F.softplus(-fake_dis_score).mean()

                self.log('loss/G_gan', loss_g_gan, sync_dist=True)
            else:
                with torch.no_grad():     
                    out = self.fake_score_transformer(
                                    hidden_states=torch.cat([noisy_latents, novel_raymaps, novel_condition_latents], dim=1),
                                    timestep=t,
                                    encoder_hidden_states=torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1),
                                    return_dict=False
                                )[0]
                    
                v_pred_fake_scorer, fake_feats = out.split([self.latent_dim, self.feat_dim], dim=1)

                v_pred_fake_scorer = v_pred_fake_scorer.detach()

                loss_g_gan = 0

            with torch.no_grad():
                sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)

                latents_target = novel_latents_pred - sigma[:, None, None, None, None] * (v_pred_real_scorer - v_pred_fake_scorer)

                weights = 1 / (novel_latents_pred - 
                    ((noisy_latents - sigma[:, None, None, None, None] * v_pred_real_scorer) * (1 - novel_masks[:, None, :, None, None]) + \
                        novel_condition_latents * novel_masks[:, None, :, None, None])).abs().mean([1, 2, 3, 4])

                latents_target = latents_target * (1 - novel_masks[:, None, :, None, None]) + novel_condition_latents * novel_masks[:, None, :, None, None]

                # weights = 1 / (novel_latents_pred - 
                #     ((noisy_latents - sigma[:, None, None, None, None] * v_pred_real_scorer))).abs().mean([1, 2, 3, 4])

                weights = weights[:, None].repeat(1, n_novel_frames)

                # weights = weights * (1 - novel_masks) + 10 * weights * novel_masks
                
            loss_g_dmd = (
                F.mse_loss(novel_latents_pred, latents_target, reduction='none') * weights[:, None, :, None, None]
            ).mean()

            self.log('loss/G_dmd', loss_g_dmd, sync_dist=True)

            if False and task in ['scene_3d', 'scene_3d_novel']:
                with torch.no_grad():
                    novel_images_target = einops.rearrange(
                            self.vae.decode(self.latent_unscale_fn(
                                einops.rearrange(latents_target, 'B C T H W -> (B T) C H W', T=n_novel_frames).unsqueeze(2)
                            ), return_dict=False)[0].squeeze(2),
                            '(B T) C H W-> B T C H W', T=n_novel_frames
                        ).clamp(-1, 1)
                
                loss_g_dmd_img = (
                    F.mse_loss(novel_images_pred, novel_images_target, reduction='none') * weights[:, :, None, None, None]
                ).mean()

                self.log('loss/G_dmd_img', loss_g_dmd_img, sync_dist=True)
            else:
                loss_g_dmd_img = 0

            if task in ['scene_2d', 'scene_3d']:
                loss_g_consistency = F.mse_loss(latents_pred_3d, latents_pred_2d)
                self.log('loss/G_consistency', loss_g_consistency, sync_dist=True)
            else:
                loss_g_consistency = 0

            downsample_kernel_sizes = [4, 2, 1]
            weights = [4, 2, 1]

            weights = [weight / sum(weights) for weight in weights]

            depth_reg_loss = 0
            novel_depths_pred = novel_depths_pred.flatten(0, 1)

            for i, downsample_kernel_size in enumerate(downsample_kernel_sizes):
                downsampled_novel_depths_pred = F.avg_pool2d(novel_depths_pred, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)
                depth_reg_loss += depth_reg_fn(downsampled_novel_depths_pred) * weights[i]

            loss_g_depth = depth_reg_loss

            self.log('loss/G_depth_reg', loss_g_depth, sync_dist=True, prog_bar=True)

            loss = loss_g_dmd * 1 + \
                   loss_g_dmd_img * 10 + \
                   loss_g_gan * self.opt.training.gan_loss_weight_gen + \
                   loss_g_consistency * self.opt.training.consistency_loss_weight + \
                   loss_g_depth * 0.01

            if task in ['scene_2d', 'scene_3d', 'scene_3d_novel']:
                opacity_reg_loss = scene_params[..., 3].mean()
                self.log('loss/G_opacity_reg', opacity_reg_loss, sync_dist=True)

                loss += (opacity_reg_loss * 0.01) if self.global_step >= self.opt.training.decay_steps else (opacity_reg_loss * 0.01)

            self.optimizer_type = "gen"

            # torch.cuda.empty_cache()

            self.dis_steps = self.opt.training.num_dis_steps_per_gen_step

            # batch.update(**outs)

            # self.batch = batch

            return loss

        else:
            self.dis_steps -= 1

            if True:

                task_id = random.choices([0, 1, 2], [1, 3, 1], k=1)[0]
                all_task_id = self.all_gather(torch.IntTensor([task_id]).to(self.device))
                task_id = all_task_id[0].item()

                task = ['scene_2d', 'scene_3d', 'scene_3d_novel'][task_id]

                data_source_id = random.choices([0, 1], [2, 1], k=1)[0]
                all_data_source_id = self.all_gather(torch.IntTensor([data_source_id]).to(self.device))
                data_source_id = all_data_source_id[0].item()

                data_source = ['scene', 'combined'][data_source_id]

                assert self.max_num_seen_frames <= 1
                if data_source == 'scene':
                    batch = self.fetch_real_batch('scene', mode='train')
                else:
                    batch = self.fetch_real_batch('combined', mode='train')

                batch['cameras'], ref_w2c, T_norm = normalize_cameras(batch['cameras'], return_meta=True, n_frame=n_normalzation_frames)
                batch['novel_cameras'] = normalize_cameras(batch['novel_cameras'], ref_w2c=ref_w2c, T_norm=T_norm, n_frame=n_normalzation_frames)
              
                with torch.no_grad():
                    images = batch['images']
                    cameras = batch['cameras']
                    
                    batch_size = cameras.shape[0]
                    n_frame = cameras.shape[1]

                    image_height = images.shape[3]
                    image_width = images.shape[4]

                    if hasattr(batch, 'masks') and batch['masks'] is not None:
                        masks = batch['masks']
                        if n_frame > 1:
                            for i in range(batch_size):

                                if masks[i].sum() >= 1 and random.random() > 0.9:
                                    batch['text'][i] = ""
                    else:

                        masks = torch.zeros(batch_size, n_frame, device=self.device)

                        if n_frame > 1:
                            for i in range(batch_size):
                                random_num_seen_frames = random.randint(0, self.max_num_seen_frames)
                                # 随机选择random_num_seen_frames个frame
                                seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                                masks[i, seen_frames] = 1

                                if random_num_seen_frames >=1 and random.random() > 0.9:
                                    batch['text'][i] = ""

                    batch['text'] = ["[Static] " +  batch['text'][i] for i in range(batch_size)]

                    if task in ['scene_3d_novel']:
                        novel_cameras = batch['novel_cameras']
                        novel_images = batch['novel_images']
                    else:
                        novel_cameras = cameras
                        novel_images = images

                    if data_source == 'scene':

                        latent_priors = self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                        condition_latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame) * masks[:, None, :, None, None]

                        if task in ['scene_3d_novel']:
                            novel_latents = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                                        einops.rearrange(novel_images, 'B T C H W -> (B T) C H W').unsqueeze(2)
                                    )).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)
                        else:
                            novel_latents = latents

                    else:

                        latent_priors = self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=1)

                        # 因为不是scene来源的话，latents只会用在condition而不会过fake score，所以不用重新采样
                        condition_latents = latents.repeat(1, 1, n_frame, 1, 1) * masks[:, None, :, None, None]

                        novel_latents = None

                    raymaps = einops.rearrange(
                        create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor),
                        'B T H W C -> B C T H W',
                        T=n_frame
                    ) 
                    
                    text_embeds = self.encode_text(batch['text'])

                    target_denoising_step = random.choices(range(len(self.denoising_steps)), k=1)[0]
                    # ddp时，保证采样出的i在各个rank上相等，使用fsdp时，必须相等。
                    all_target_denoising_step = self.all_gather(torch.IntTensor([target_denoising_step]).to(self.device))
                    target_denoising_step = all_target_denoising_step[0].item()

                    # if not hasattr(self, 'neg_text_embeds'):
                    #     self.neg_text_embeds = self.encode_text(["[Static] "])

                    # neg_text_embeds = self.neg_text_embeds.repeat(batch_size, 1, 1)

                    batch.update(task=task, data_source=data_source, latents=latents, raymaps=raymaps, masks=masks, condition_latents=condition_latents, text_embeds=text_embeds, novel_images=novel_images, novel_cameras=novel_cameras, novel_latents=novel_latents, target_denoising_step=target_denoising_step)

            # batch = self.batch

            with torch.no_grad():

                latents = batch['latents']
                masks = batch['masks']
                condition_latents = batch['condition_latents']
                text_embeds = batch['text_embeds']
                novel_cameras = batch['novel_cameras']
                novel_images = batch['novel_images']

                raymaps = batch['raymaps']

                task = batch['task']
                data_source = batch['data_source']
                target_denoising_step = batch['target_denoising_step']

                images = batch['images']
                cameras = batch['cameras']

                batch_size = cameras.shape[0]
                n_frame = cameras.shape[1]

                image_height = images.shape[3]
                image_width = images.shape[4]

                noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                noisy_latents = noise

                if self.use_feedback:
                    prev_latents_pred = torch.zeros(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                    prev_feats = torch.zeros(batch_size, self.feat_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                for i in range(target_denoising_step):
                    t_ids = torch.full((latents.shape[0],), self.denoising_steps[i], device=self.device)

                    t = self.timesteps[t_ids]

                    if self.use_feedback:
                        _condition_latents = torch.cat([condition_latents, prev_feats, prev_latents_pred], dim=1)
                    else:
                        _condition_latents = condition_latents

                    out = self.forward_generator(noisy_latents, raymaps, _condition_latents, t, text_embeds, cameras, cameras, image_height, image_width, need_3d_mode=True)

                    latents_pred = out["3d"]

                    if self.use_feedback:
                        prev_latents_pred = latents_pred
                        prev_feats = out['feat']

                    noise = torch.randn_like(latents_pred)

                    noisy_latents = self.scheduler.scale_noise(latents_pred, self.timesteps[torch.full((latents.shape[0],), self.denoising_steps[i + 1], device=self.device)], noise)

            # then we use novel cameras for distillation
            with torch.no_grad():

                t_ids = torch.full((latents.shape[0],), self.denoising_steps[target_denoising_step], device=self.device)

                t = self.timesteps[t_ids]

                if self.use_feedback:
                    _condition_latents = torch.cat([condition_latents, prev_feats, prev_latents_pred], dim=1)
                else:
                    _condition_latents = condition_latents

                out = self.transformer(
                        hidden_states=torch.cat([noisy_latents, raymaps, _condition_latents], dim=1),
                        timestep=t,
                        encoder_hidden_states=text_embeds,
                        return_dict=False,
                    )[0]

                v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
                        
                sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
                latents_pred = noisy_latents - sigma * v_pred

                 # 随机采样相机进行后续的distillation
                random_stride = random.randint(1, 1)
                camera_ids = torch.cat([torch.full((n_novel_frames,), i, device=self.device) for i in range(batch_size)], dim=0),\
                    torch.cat([torch.arange(n_novel_frames, device=self.device) * random_stride + torch.randint(0, n_frame - ((n_novel_frames - 1) * random_stride + 1) + 1, (1,), device=self.device) for _ in range(batch_size)], dim=0)
                
                if task in ['scene_3d', 'scene_3d_novel']:
                    scene_params = self.recon_decoder(
                                einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                einops.rearrange(self.latent_unscale_fn(latents_pred.detach()), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                cameras
                    ).flatten(1, -2)

                    novel_images_pred, _ = self.recon_decoder.render(scene_params.unbind(0), batch['novel_cameras'][camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)), image_height, image_width, bg_mode="random")

                    latents_pred_3d = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                                einops.rearrange(novel_images_pred, 'B T C H W -> (B T) C H W', T=novel_images_pred.shape[1]).unsqueeze(2)
                            )).squeeze(2), '(B T) C H W -> B C T H W', T=novel_images_pred.shape[1])
                
                else:
                    latents_pred_2d = latents_pred.transpose(1, 2)[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)).transpose(1, 2)

                novel_latents_pred = latents_pred_3d if task in ['scene_3d', 'scene_3d_novel'] else latents_pred_2d

                novel_raymaps = einops.rearrange(
                    create_raymaps(normalize_cameras(batch['novel_cameras'][camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)), n_frame=n_normalzation_frames), image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor), 
                    'B T H W C -> B C T H W',
                    T=n_novel_frames
                )

                if task in ['scene_3d_novel']:
                    novel_condition_latents = torch.zeros_like(novel_latents_pred)
                elif task in ['scene_2d', 'scene_3d']:
                    novel_condition_latents = condition_latents.transpose(1, 2)[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)).transpose(1, 2)

            # add noise
            with torch.no_grad():
                t_id_start = max(self.min_step_id, 0 if random.random() > 0.1 else self.denoising_steps[target_denoising_step])
                t_id_end = min(self.max_step_id, self.denoising_steps[target_denoising_step + 1] if target_denoising_step < len(self.denoising_steps) - 1 else self.scheduler.config.num_train_timesteps)
                # t_id_end = self.max_step_id

                t_ids = torch.randint(t_id_start, t_id_end, (novel_latents_pred.shape[0],), device=self.device)

                # t_ids = torch.randint(0, self.scheduler.config.num_train_timesteps, (novel_latents_pred.shape[0],), device=self.device).clamp(self.min_step_id, self.max_step_id)

                t = self.timesteps[t_ids]

                noise = torch.randn_like(novel_latents_pred)

                noisy_latents = self.scheduler.scale_noise(novel_latents_pred, t, noise)

                if data_source == 'scene':

                    novel_latents = batch['novel_latents'].transpose(1, 2)[camera_ids[0], camera_ids[1]].unflatten(0, (batch_size, n_novel_frames)).transpose(1, 2)

                    real_noise = torch.randn_like(novel_latents)

                    real_noisy_latents = self.scheduler.scale_noise(novel_latents, t, real_noise)

            with torch.enable_grad():  
                if data_source == 'scene':   
                    out = self.fake_score_transformer(
                                    hidden_states=torch.cat([torch.cat([noisy_latents, novel_raymaps, novel_condition_latents], dim=1),
                                                             torch.cat([real_noisy_latents, novel_raymaps, novel_condition_latents], dim=1)], dim=0),
                                    timestep=torch.cat([t, t], dim=0),
                                    encoder_hidden_states=torch.cat([
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1),
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1)
                                    ], dim=0),
                                    return_dict=False
                                )[0] 

                    v_pred_fake_scorer = out[:, :self.latent_dim].chunk(2, dim=0)[0]

                    fake_feats, real_feats = out[:, self.latent_dim:].chunk(2, dim=0)

                    fake_dis_score = self.cls_head(einops.rearrange(fake_feats, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))
                    real_dis_score = self.cls_head(einops.rearrange(real_feats, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))

                    regularization_type = 'r1'

                    if regularization_type == 'ro+r1':
                        with torch.enable_grad():
                            small_sigma = 0.05
                            noisy_latents_var = noisy_latents + small_sigma * torch.randn_like(noise)
                            real_noisy_latents_var = real_noisy_latents + small_sigma * torch.randn_like(real_noise)

                            out_var = self.fake_score_transformer(
                                    hidden_states=torch.cat([torch.cat([noisy_latents_var, novel_raymaps, novel_condition_latents], dim=1),
                                                            torch.cat([real_noisy_latents_var], dim=1)], dim=0),
                                    timestep=torch.cat([t, t], dim=0),
                                    encoder_hidden_states=torch.cat([
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1),
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1)
                                    ], dim=0),
                                    return_dict=False
                                )[0] 
                            
                            fake_feats_var, real_feats_var = out_var[:, self.latent_dim:].chunk(2, dim=0)

                            fake_dis_score_var = self.cls_head(einops.rearrange(fake_feats_var, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))
                            real_dis_score_var = self.cls_head(einops.rearrange(real_feats_var, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))

                        loss_d_r0 = F.mse_loss(fake_dis_score, fake_dis_score_var).mean()
                        loss_d_r1 = F.mse_loss(real_dis_score, real_dis_score_var).mean()

                        self.log('loss/D_r0', loss_d_r0, sync_dist=True)
                        self.log('loss/D_r1', loss_d_r1, sync_dist=True)

                    elif regularization_type == 'r1':
                        with torch.enable_grad():
                            small_sigma = 0.05
                            real_noisy_latents_var = real_noisy_latents + small_sigma * torch.randn_like(real_noise)

                            out_var = self.fake_score_transformer(
                                    hidden_states=torch.cat([torch.cat([real_noisy_latents_var, novel_raymaps, novel_condition_latents], dim=1)], dim=0),
                                    timestep=torch.cat([t], dim=0),
                                    encoder_hidden_states=torch.cat([
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1)
                                    ], dim=0),
                                    return_dict=False
                                )[0] 
                            
                            real_feats_var = out_var[:, self.latent_dim:]

                            real_dis_score_var = self.cls_head(einops.rearrange(real_feats_var, 'B C N H W -> (B N) C H W')).unflatten(0, (batch_size, n_novel_frames))

                        loss_d_r0 = 0
                        loss_d_r1 = F.mse_loss(real_dis_score, real_dis_score_var).mean()

                        self.log('loss/D_r1', loss_d_r1, sync_dist=True)

                    else:
                        loss_d_r0 = 0
                        loss_d_r1 = 0

                    loss_d_gan = F.softplus(-real_dis_score).mean() + F.softplus(fake_dis_score).mean()

                    self.log('loss/D_gan', loss_d_gan, sync_dist=True)
                else:
                    out = self.fake_score_transformer(
                                    hidden_states=torch.cat([torch.cat([noisy_latents, novel_raymaps, novel_condition_latents], dim=1)], dim=0),
                                    timestep=torch.cat([t], dim=0),
                                    encoder_hidden_states=torch.cat([
                                        torch.cat([text_embeds, self.task_embeds[task].repeat(batch_size, 1, 1), self.step_embeds[target_denoising_step].repeat(batch_size, 1, 1)], dim=1)
                                    ], dim=0),
                                    return_dict=False
                                )[0] 

                    v_pred_fake_scorer = out[:, :self.latent_dim]

                    loss_d_gan = 0

                    loss_d_r0 = 0
                    loss_d_r1 = 0
                
            loss_d_dmd = F.mse_loss(v_pred_fake_scorer, noise - novel_latents_pred)

            loss = loss_d_dmd * 1 + loss_d_gan * self.opt.training.gan_loss_weight_dis + loss_d_r1 * 10 + loss_d_r0 * 10

            self.log('loss/D_dmd', loss_d_dmd, sync_dist=True)

            self.optimizer_type = "dis"

            # if self.dis_steps == 0:
            #     del self.batch

            return loss
    
    @torch.no_grad()
    @torch.amp.autocast(dtype=torch.bfloat16, device_type="cuda")
    def validation_step(self, fake_batch, batch_idx):
        # return
        if True:
            if True:
                data_source_id = random.choices([0, 1], [1, 1], k=1)[0]
                all_data_source_id = self.all_gather(torch.IntTensor([data_source_id]).to(self.device))
                data_source_id = all_data_source_id[0].item()

                data_source = ['scene', 'combined'][data_source_id]

                assert self.max_num_seen_frames <= 1
                if data_source == 'scene':
                    batch = self.fetch_real_batch('scene', mode='train')
                else:
                    batch = self.fetch_real_batch('combined', mode='train')

                batch['cameras'], ref_w2c, T_norm = normalize_cameras(batch['cameras'], return_meta=True, n_frame=None)
                batch['novel_cameras'] = normalize_cameras(batch['novel_cameras'], ref_w2c=ref_w2c, T_norm=T_norm, n_frame=None)

                with torch.no_grad():
                    images = batch['images']
                    cameras = batch['cameras']
                    
                    batch_size = cameras.shape[0]
                    n_frame = cameras.shape[1]

                    image_height = images.shape[3]
                    image_width = images.shape[4]

                    if hasattr(batch, 'masks') and batch['masks'] is not None:
                        masks = batch['masks']
                        if n_frame > 1:
                            for i in range(batch_size):

                                if masks[i].sum() >= 1 and random.random() > 0.9:
                                    batch['text'][i] = ""
                    else:

                        masks = torch.zeros(batch_size, n_frame, device=self.device)

                        if n_frame > 1:
                            for i in range(batch_size):
                                random_num_seen_frames = random.randint(0, self.max_num_seen_frames)
                                # 随机选择random_num_seen_frames个frame
                                seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                                masks[i, seen_frames] = 1

                                if random_num_seen_frames >=1 and random.random() > 0.9:
                                    batch['text'][i] = ""
                    
                    batch['text'] = ["[Static] " +  batch['text'][i] for i in range(batch_size)]

                    if data_source == 'scene':

                        latent_priors =self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                        condition_latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame) * masks[:, None, :, None, None]

                    else:

                        latent_priors =self.vae.encode(
                            einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                        latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=1)

                        # 因为不是scene来源的话，latents只会用在condition而不会过fake score，所以不用重新采样
                        condition_latents = latents.repeat(1, 1, n_frame, 1, 1) * masks[:, None, :, None, None]

                    raymaps = einops.rearrange(
                        create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor),
                        'B T H W C -> B C T H W',
                        T=n_frame
                    ) 
                    
                    text_embeds = self.encode_text(batch['text'])

            # 存到lightning对应的log文件夹里
            save_path = self.logger.save_dir + f"/lightning_logs/version_{self.logger.version}/images/{self.global_step}"
            os.makedirs(save_path, exist_ok=True)
            # print(save_path)
            
            # # 2D mode
            # is_3d_mode = False
            # noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            # noisy_latents = noise

            # for i in range(len(self.denoising_steps)):

            #     t_ids = torch.full((latents.shape[0],), self.denoising_steps[i], device=self.device)

            #     t = self.timesteps[t_ids]

            #     if i < len(self.denoising_steps) - 1:
            #         latents_pred = self.forward_generator(noisy_latents, raymaps, condition_latents, t, text_embeds, cameras, cameras, image_height, image_width, is_3d_mode)["3d" if is_3d_mode else "2d"]
                   
            #         noisy_latents = self.scheduler.scale_noise(latents_pred, self.timesteps[torch.full((latents.shape[0],), self.denoising_steps[i + 1], device=self.device)], torch.randn_like(latents_pred))
            #     else:
            #         out = self.transformer(
            #             hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
            #             timestep=t,
            #             encoder_hidden_states=text_embeds,
            #             return_dict=False,
            #         )[0]

            #         v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
                        
            #         sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
            #         latents_pred = noisy_latents - sigma * v_pred

            #         images_pred = einops.rearrange(
            #             self.vae.decode(self.latent_unscale_fn(
            #                 einops.rearrange(latents_pred, 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
            #             ), return_dict=False)[0].squeeze(2),
            #             '(B T) C H W-> B T C H W', T=n_frame
            #         )

            # images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            # save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_2D_Pred.png")

            with open(save_path + f"/{batch_idx}_{self.global_rank}_prompt.txt", "w") as f:
                f.write("\n".join(batch['text']))

            # 3D mode
            is_3d_mode = True
            noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            noisy_latents = noise

            if self.use_feedback:
                prev_latents_pred = torch.zeros(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                prev_feats = torch.zeros(batch_size, self.feat_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            for i in range(len(self.denoising_steps)):

                t_ids = torch.full((latents.shape[0],), self.denoising_steps[i], device=self.device)

                t = self.timesteps[t_ids]

                if self.use_feedback:
                    _condition_latents = torch.cat([condition_latents, prev_feats, prev_latents_pred], dim=1)
                else:
                    _condition_latents = condition_latents

                if i < len(self.denoising_steps) - 1:
                    out = self.forward_generator(noisy_latents, raymaps, _condition_latents, t, text_embeds, cameras, cameras, image_height, image_width, need_3d_mode=True)

                    latents_pred = out["3d"]

                    if self.use_feedback:
                        prev_latents_pred = latents_pred
                        prev_feats = out['feat']
                   
                    noisy_latents = self.scheduler.scale_noise(latents_pred, self.timesteps[torch.full((latents.shape[0],), self.denoising_steps[i + 1], device=self.device)], torch.randn_like(noise))

                    images_pred = einops.rearrange(
                                self.vae.decode(self.latent_unscale_fn(
                                    einops.rearrange(out["2d"], 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                                ), return_dict=False)[0].squeeze(2),
                                '(B T) C H W-> B T C H W', T=n_frame
                            )

                    images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

                    save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_2D_Pred_{i}.png")

                    images_pred = einops.rearrange(out['rgb_3d'], 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            
                    save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_3D_Pred_{i}.png")


                    # images_pred = einops.rearrange(
                    #             self.vae.decode(self.latent_unscale_fn(
                    #                 einops.rearrange(out["2d"], 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                    #             ), return_dict=False)[0].squeeze(2),
                    #             '(B T) C H W-> B T C H W', T=n_frame
                    #         )

                    # images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

                    # save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_2D_Pred_{i}.png")
                    
                else:
                    out = self.transformer(
                        hidden_states=torch.cat([noisy_latents, raymaps, _condition_latents], dim=1),
                        timestep=t,
                        encoder_hidden_states=text_embeds,
                        return_dict=False,
                    )[0]

                    v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
                        
                    sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
                    latents_pred = noisy_latents - sigma * v_pred

                    images_pred = einops.rearrange(
                                self.vae.decode(self.latent_unscale_fn(
                                    einops.rearrange(latents_pred, 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                                ), return_dict=False)[0].squeeze(2),
                                '(B T) C H W-> B T C H W', T=n_frame
                            )

                    images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

                    save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_2D_Pred_{i}.png")

                    scene_params = self.recon_decoder(
                                        einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                        einops.rearrange(self.latent_unscale_fn(latents_pred.detach()), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                        cameras
                                    ).flatten(1, -2)

                    images_pred, _ = self.recon_decoder.render(scene_params.unbind(0), cameras, image_height, image_width, bg_mode="white")
                    novel_images_pred, _ = self.recon_decoder.render(scene_params.unbind(0), batch['novel_cameras'], image_height, image_width, bg_mode="white")

                    interpolated_cameras = torch.stack([sample_from_dense_cameras(batch['cameras'][i].cpu(), torch.linspace(0, 1, n_frame * 20)).to(self.device) for i in range(batch_size)], dim=0)

                    interpolated_images_pred, interpolated_depths_pred = self.recon_decoder.render(scene_params.unbind(0), interpolated_cameras, image_height, image_width, bg_mode="white")

            images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            
            save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_3D_Pred_{len(self.denoising_steps) - 1}.png")

            novel_images_pred = einops.rearrange(novel_images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            save_image(novel_images_pred, save_path + f"/{batch_idx}_{self.global_rank}_3D_Novel_Pred.png")

            interpolated_images_pred = einops.rearrange(interpolated_images_pred[0].clamp(-1, 1).add(1).div(2), 'T C H W -> T H W C')
            interpolated_depths_pred = einops.rearrange(interpolated_depths_pred[0] / (interpolated_depths_pred[0].max() + 1e-4), 'T C H W -> T H W C').repeat(1, 1, 1, 3)

            interpolated_images_pred = [torch.cat([img, interpolated_depths_pred[i]], dim=1).detach().cpu().mul(255).numpy().astype(np.uint8) for i, img in enumerate(interpolated_images_pred.unbind(0))]

            imageio.mimwrite(os.path.join(save_path, f'{batch_idx}_{self.global_rank}_3D_Interpolated_Pred.mp4'), interpolated_images_pred, fps=20, quality=8, macro_block_size=1)            

        del batch
        torch.cuda.empty_cache()
   
if __name__ == "__main__":
    import argparse
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/new_dmd_joint_480p.yaml", help="path to the yaml config file")
    args, extras = parser.parse_known_args()

    try:
        num_nodes = int(os.environ["NUM_NODES"])
    except:
        os.environ["NUM_NODES"] = '1'
        num_nodes = 1
    
    print(num_nodes)

    # override default config from cli
    opt = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(extras))

    system = GenerationTrainer(opt=opt, configure_model=True)

    if opt.training.resume_path_gen is not None:
        state_dict = torch.load(opt.training.resume_path_gen, map_location="cpu", weights_only=False)['state_dict']
        system.load_state_dict(state_dict, strict=False)
        system.real_score_transformer.load_state_dict(system.transformer.state_dict(), strict=True)
        system.fake_score_transformer.load_state_dict(system.transformer.state_dict(), strict=True)
        print(f"Checkpoint from {opt.training.resume_path_gen} loaded")

        # lrs_mul = system.recon_decoder.gs_head.lrs_mul.clone()

        # system.recon_decoder.gs_head.lrs_mul = torch.Tensor(
        #         [1] * 3 + # sh 0
        #         [0.25] * 3 * ((system.recon_decoder.gs_head.sh_degree + 1) ** 2 - 1) + # other sh
        #         [0.01] * 2 + # uv_offset
        #         [1] * 1 + # depth
        #         [1] * 1 + # opacity
        #         [1] * 3 + # scales
        #         [1] * 4 # rotations
        #     ).repeat(1)

        # system.recon_decoder.gs_head.lrs_mul = system.recon_decoder.gs_head.lrs_mul / system.recon_decoder.gs_head.lrs_mul.max()

        # with torch.no_grad():
        #     system.recon_decoder.gs_head.gs_proj.weight.data = system.recon_decoder.gs_head.gs_proj.weight * lrs_mul[:, None, None, None] / system.recon_decoder.gs_head.lrs_mul[:, None, None, None]
        #     system.recon_decoder.gs_head.gs_proj.bias.data = system.recon_decoder.gs_head.gs_proj.bias * lrs_mul / system.recon_decoder.gs_head.lrs_mul

    if opt.training.resume_path_scorer is not None:
        state_dict = torch.load(opt.training.resume_path_scorer, map_location="cpu", weights_only=False)['state_dict']
        ## 只加载score的参数
        scorer_state_dict = {}
        for key in state_dict.keys():
            if key.startswith('transformer.'):
                scorer_state_dict[key[len('transformer.'):]] = state_dict[key]

        # print(scorer_state_dict.keys())

        system.real_score_transformer.load_state_dict(scorer_state_dict, strict=True)
        system.fake_score_transformer.load_state_dict(scorer_state_dict, strict=True)
        print(f"Checkpoint from {opt.training.resume_path_scorer} loaded")

    system.add_feedback_for_transformer()

    if opt.training.resume_path is not None:
        system.load_state_dict(torch.load(opt.training.resume_path, map_location="cpu", weights_only=False)['state_dict'], strict=False)
        print(f"Checkpoint from {opt.training.resume_path} loaded")

    train_loaders = {}
    val_loaders = {}

    def collate_fn_scene(samples):

        assert len(samples) == 1

        return {
            'images': torch.stack([sample['images'] for sample in samples], dim=0),  
            'cameras': torch.stack([sample['cameras'] for sample in samples], dim=0),
            'text': [sample['text'] for sample in samples],

            'novel_images': torch.stack([sample['novel_images'] for sample in samples], dim=0),
            'novel_cameras': torch.stack([sample['novel_cameras'] for sample in samples], dim=0),
        }

    def collate_fn_combined(samples):

        assert len(samples) == 1

        return {
            'images': torch.stack([sample['images'] for sample in samples], dim=0),  
            'cameras': torch.stack([sample['cameras'] for sample in samples], dim=0),
            'text': [sample['text'] for sample in samples],

            'novel_images': None,
            'novel_cameras': torch.stack([sample['novel_cameras'] for sample in samples], dim=0),
            # 'masks': None if 'masks' not in samples[0] else torch.stack([sample['masks'] for sample in samples], dim=0),
        }
    
    collate_fns = {
        'scene': collate_fn_scene,
        'combined': collate_fn_combined
    }

    for source in ['scene', 'combined']:
        train_loaders[source] = {'loaders': [], 'p': [], 'iters': []}
        val_loaders[source] = {'loaders': [], 'p': [], 'iters': []}

        for i in range(len(opt['datasets'][source])):
            train_dataset = import_str(opt['datasets'][source][i]['module'])(**opt['datasets'][source][i]['args'], fake_length=len(opt.training.gpus) * num_nodes * opt.training.num_iters_per_epoch)

            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, collate_fn=collate_fns[source], num_workers=opt['datasets'][source][i]['num_workers'], shuffle=False, drop_last=True)

            train_loaders[source]['loaders'].append(train_loader)
            train_loaders[source]['p'].append(opt['datasets'][source][i]['p'])
            train_loaders[source]['iters'].append(iter(train_loader))

    if opt.training.use_fsdp:
        from pytorch_lightning.strategies import FSDPStrategy
        from torch.distributed.fsdp import ShardingStrategy
        from models.transformer_wan2 import WanTransformerBlock
        from transformers.models.umt5.modeling_umt5 import UMT5Block
        from torch.nn import Embedding

        def custom_auto_wrap_policy(module, recurse, nonwrapped_numel):
            # 只包装 transformer blocks
            if isinstance(module, (WanTransformerBlock, UMT5Block)):
                return True
            return False
        
        class CustomFSDPStrategy(FSDPStrategy):
            @property
            def lightning_restore_optimizer(self) -> bool:
                """Override to disable Lightning restoring optimizers/schedulers.

                This is useful for plugins which manage restoring optimizers/schedulers.
                """
                return True

        strategy = CustomFSDPStrategy(
            auto_wrap_policy=custom_auto_wrap_policy,
            state_dict_type="full",
            sharding_strategy=ShardingStrategy.FULL_SHARD
        )
    else:
        from pytorch_lightning.strategies import DDPStrategy
        class CustomDDPStrategy(DDPStrategy):
            @property
            def lightning_restore_optimizer(self) -> bool:
                return True

        strategy = CustomDDPStrategy(find_unused_parameters=True)

    trainer = Trainer(
            logger=TensorBoardLogger(f"{opt.experiment_path}/logs/{opt.experiment_name}"),
            default_root_dir=f"{opt.experiment_path}/logs/{opt.experiment_name}",
            max_steps=opt.training.max_steps,
            val_check_interval=opt.training.val_check_interval,
            log_every_n_steps=1,
            accumulate_grad_batches=opt.training.accumulate_grad_batches,
            precision=opt.training.precision,
            accelerator='auto',
            devices=opt.training.gpus,
            strategy=strategy,
            benchmark=False,
            enable_checkpointing=opt.training.enable_checkpointing,
            gradient_clip_val=opt.training.gradient_clip_val,
            gradient_clip_algorithm='value',
            num_nodes=num_nodes,
        )

    system.train_loaders = train_loaders
    system.val_loaders = val_loaders

    system._strict_loading = False
    
    trainer.fit(model=system, 
                train_dataloaders=torch.utils.data.DataLoader(datasets.base.DatasetWrapper(fake_length=len(opt.training.gpus) * num_nodes * opt.training.num_iters_per_epoch), batch_size=1, num_workers=0, shuffle=False, drop_last=True), 
                val_dataloaders=torch.utils.data.DataLoader(datasets.base.DatasetWrapper(fake_length=len(opt.training.gpus) * num_nodes * 2), batch_size=1, num_workers=0, shuffle=False, drop_last=True),
                ckpt_path=opt.training.ckpt_path)