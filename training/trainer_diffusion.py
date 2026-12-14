
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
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

from torchvision.utils import save_image
import imageio

torch.backends.cuda.enable_flash_sdp(True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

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

        self.recon_decoder = WANDecoderPixelAligned3DGSReconstructionModel(self.vae, self.feat_dim, use_render_checkpointing=True, use_network_checkpointing=True).train().requires_grad_(True).to(self.device)

        self.scheduler = MyFlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", shift=3)

        self.sample_scheduler = MyFlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler", shift=3)

        self.transformer.enable_gradient_checkpointing()
        self.transformer.gradient_checkpointing = True

        self.register_buffer('timesteps', self.scheduler.timesteps.clone())

        self.configured_model = True

        self.lpips_fn = LPIPSDiscriminator(net='vgg').to(self.device)

        if self.opt.training.use_ema:
            self.ema_transformer = EMA_FSDP(self.transformer)
            self.ema_recon_decoder = EMA_FSDP(self.recon_decoder)

    #     from transformers import pipeline
        
    #     pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device='cpu')

    #     self.disp_fn = pipe.model.eval().requires_grad_(False).to(self.device)

    #     self.register_buffer("disp_image_mean", torch.Tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1), persistent=False)
    #     self.register_buffer("disp_image_std", torch.Tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1), persistent=False)

    # def get_disps(self, images):

    #     with torch.no_grad():
    #         B, C, H, W = images.shape
    #         x = F.interpolate(images, size=((H // 14) * 14, (W // 14) * 14), align_corners=False, mode='bicubic')
    #         disps = self.disp_fn(((x + 1)/2 - self.disp_image_mean) / self.disp_image_std).predicted_depth.unsqueeze(1)
    #         disps = F.interpolate(disps, size=(H, W), align_corners=False, mode='bilinear')

    #     return disps

    def configure_optimizers(self):
        params_and_lrs = []
        # modules += [self.lpips_fn.dis_blocks]

        params_and_lrs.append({"params": self.transformer.parameters(), "lr": self.opt.training.learning_rates.transformer})
        params_and_lrs.append({"params": self.recon_decoder.parameters(), "lr": self.opt.training.learning_rates.recon_decoder})
                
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
               key.startswith('disp_fn') or \
               key.startswith('lpips_fn'):

                del checkpoint['state_dict'][key]

        if self.opt.training.use_ema:
            checkpoint['ema_transformer'] = self.ema_transformer.state_dict()
            checkpoint['ema_recon_decoder'] = self.ema_recon_decoder.state_dict()
                    
    def on_load_checkpoint(self, checkpoint):
        if self.opt.training.use_ema:
            self.ema_transformer.load_state_dict(checkpoint['ema_transformer'])
            self.ema_recon_decoder.load_state_dict(checkpoint['ema_recon_decoder'])

    
    def fetch_real_batch(self, task, mode='train'):
        if mode == 'train':
            real_loaders = self.train_loaders
        else:
            real_loaders = self.val_loaders

        i = random.choices(range(len(real_loaders[task]['p'])), real_loaders[task]['p'], k=1)[0]

        # ddp时，保证采样出的i在各个rank上相等
        all_i = self.all_gather(torch.IntTensor([i]).to(self.device))
        i = all_i[0].item()

        try:
            batch = next(real_loaders[task]['iters'][i])
        except StopIteration:
            real_loaders[task]['iters'][i] = iter(real_loaders[task]['loaders'][i])
            batch = next(real_loaders[task]['iters'][i])

        batch = self._apply_batch_transfer_handler(batch, self.device)
        return batch
    
    def encode_text(self, texts):
        max_sequence_length = 512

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
    
    def training_step(self, fake_batch, batch_idx):

        if self.opt.training.use_ema:
            self.ema_transformer.update(self.transformer)
            self.ema_recon_decoder.update(self.recon_decoder)

        task_id = random.choices(range(len(self.tasks)), self.opt.datasets.task_weights, k=1)[0]

        # ddp时，保证采样出的i在各个rank上相等
        all_task_id = self.all_gather(torch.IntTensor([task_id]).to(self.device))
        task_id = all_task_id[0].item()

        task = self.tasks[task_id]

        batch = self.fetch_real_batch(task, mode='train')

        if task == 'image':
            with torch.no_grad():
                images = batch['images']
                
                batch_size = images.shape[0]
                n_frame = 1

                image_height = images.shape[3]
                image_width = images.shape[4]

                latents = einops.rearrange(self.latent_scale_fn(self.vae.encode(
                        einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2)
                    )).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                raymaps = torch.zeros(batch_size, 6, 1, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                # raymaps = raymaps * (torch.rand(batch_size, 1, 1, 1, 1, device=self.device) > 0.1)

                texts = batch['text']

                texts = [texts[i] if random.random() > 0.1 else "" for i in range(batch_size)]
                text_embeds = self.encode_text(texts)

                noise = torch.randn_like(latents)

                t_ids = torch.randint(0, self.scheduler.config.num_train_timesteps, (latents.shape[0],), device=self.device)

                t = self.timesteps[t_ids]
                    
                noisy_latents = self.scheduler.scale_noise(latents, t, noise)

                condition_latents = torch.zeros_like(latents)

            v_pred = self.transformer(
                            hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
                            timestep=t,
                            encoder_hidden_states=text_embeds,
                            return_dict=False,
                        )[0][:, :self.latent_dim]
                
            fm_loss = F.mse_loss(v_pred, (noise - latents))

            loss = 0
            loss += fm_loss

            self.log('loss/image_fm', fm_loss, sync_dist=True, prog_bar=True)

        elif task == 'video':
            with torch.no_grad():
                images = batch['images']
                
                batch_size = images.shape[0]
                n_frame = images.shape[1]

                image_height = images.shape[3]
                image_width = images.shape[4]

                latent_priors =self.vae.encode(
                        einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                raymaps = torch.zeros(batch_size, 6, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                # raymaps = raymaps * (torch.rand(batch_size, 1, 1, 1, 1, device=self.device) > 0.1)

                texts = batch['text']

                masks = torch.zeros(batch_size, n_frame, device=self.device)

                for i in range(batch_size):
                    random_num_seen_frames = random.randint(0 if texts[i] != "" else 1, self.max_num_seen_frames)
                    # 随机选择random_num_seen_frames个frame
                    seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                    masks[i, seen_frames] = 1

                texts = [texts[i] if random.random() > 0.1 else "" for i in range(batch_size)]
                text_embeds = self.encode_text(texts)

                noise = torch.randn_like(latents)

                t_ids = torch.randint(0, self.scheduler.config.num_train_timesteps, (latents.shape[0],), device=self.device)

                t = self.timesteps[t_ids]
                    
                noisy_latents = self.scheduler.scale_noise(latents, t, noise)

                condition_latents = latents * masks[:, None, :, None, None]

            v_pred = self.transformer(
                            hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
                            timestep=t,
                            encoder_hidden_states=text_embeds,
                            return_dict=False,
                        )[0][:, :self.latent_dim]
                
            fm_loss = F.mse_loss(v_pred, (noise - latents))

            loss = 0
            loss += fm_loss

            self.log('loss/video_fm', fm_loss, sync_dist=True, prog_bar=True)

        elif task == 'scene':            
            with torch.no_grad():
                batch['cameras'], ref_w2c, T_norm = normalize_cameras(batch['cameras'], return_meta=True)
                batch['novel_cameras'] = normalize_cameras(batch['novel_cameras'], ref_w2c=ref_w2c, T_norm=T_norm)
                
                images = batch['images']
                cameras = batch['cameras']
                
                batch_size = images.shape[0]
                n_frame = images.shape[1]

                image_height = images.shape[3]
                image_width = images.shape[4]

                latent_priors =self.vae.encode(
                        einops.rearrange(images, 'B T C H W -> (B T) C H W').unsqueeze(2))

                latents = einops.rearrange(self.latent_scale_fn(latent_priors).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

                raymaps = einops.rearrange(
                    create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor),
                    'B T H W C -> B C T H W',
                    T=n_frame
                )

                # raymaps = raymaps * (torch.rand(batch_size, 1, 1, 1, 1, device=self.device) > 0.1)

                texts = batch['text']

                masks = torch.zeros(batch_size, n_frame, device=self.device)

                for i in range(batch_size):
                    random_num_seen_frames = random.randint(0 if texts[i] != "" else 1, self.max_num_seen_frames)
                    # 随机选择random_num_seen_frames个frame
                    seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                    masks[i, seen_frames] = 1

                # print(masks)

                texts = [texts[i] if random.random() > 0.1 else "" for i in range(batch_size)]
                texts = ["[Static] " + texts[i] for i in range(batch_size)]
                text_embeds = self.encode_text(texts)

                noise = torch.randn_like(latents)

                t_ids = torch.randint(0, self.scheduler.config.num_train_timesteps, (latents.shape[0],), device=self.device)

                t = self.timesteps[t_ids]
                    
                noisy_latents = self.scheduler.scale_noise(latents, t, noise)

                # 重新采样，可以让后续的dmd模型避免直接恒等出已有condition latents部分。WAN2.2不需要
                condition_latents = latents * masks[:, None, :, None, None]

            out = self.transformer(
                            hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
                            timestep=t,
                            encoder_hidden_states=text_embeds,
                            return_dict=False,
                        )[0]

            v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)
                
            fm_loss = F.mse_loss(v_pred, (noise - latents))

            with torch.no_grad():
                sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
                latents_pred = noisy_latents - sigma * v_pred

            scene_params = self.recon_decoder(
                    einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                    einops.rearrange(self.latent_unscale_fn(latents_pred), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                    cameras
                ).flatten(1, -2)

            opacity_reg_loss = scene_params[..., 3].mean()

            novel_cameras = batch['novel_cameras']
            novel_images = batch['novel_images']

            novel_images_pred, novel_depths_pred = self.recon_decoder.render(scene_params.unbind(0), novel_cameras, image_height, image_width)

            t_weights = ((1 - sigma)).clamp(1/10, 1)

            # depth_loss = self.get_depth_loss(novel_images.flatten(0, 1), novel_depths_pred.flatten(0, 1)) 

            downsample_kernel_sizes = [4, 2, 1]
            weights = [4, 2, 1]

            weights = [weight / sum(weights) for weight in weights]

            mse_loss = 0
            lpips_loss = 0
            depth_reg_loss = 0
            # depth_loss = 0
            # depth_gradient_loss = 0

            novel_images_pred = novel_images_pred.flatten(0, 1)
            novel_images = novel_images.flatten(0, 1)

            novel_depths_pred = novel_depths_pred.flatten(0, 1)

            # novel_disps = normalize_disps(self.get_disps(novel_images))
            # novel_disps_pred = normalize_disps(1 / novel_depths_pred.flatten(0, 1).add(1e-4))

            for i, downsample_kernel_size in enumerate(downsample_kernel_sizes):
                downsampled_novel_images_pred = F.avg_pool2d(novel_images_pred, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)
                downsampled_novel_images = F.avg_pool2d(novel_images, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)

                downsampled_novel_depths_pred = F.avg_pool2d(novel_depths_pred, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)

                # downsampled_novel_disps = F.avg_pool2d(novel_disps, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)
                # downsampled_novel_disps_pred = F.avg_pool2d(novel_disps_pred, kernel_size=downsample_kernel_size, stride=downsample_kernel_size)

                mse_loss += (F.mse_loss(downsampled_novel_images_pred, downsampled_novel_images, reduction="none").flatten(1, -1).mean(dim=-1) * t_weights).mean() * weights[i]
                lpips_loss += (self.lpips_fn(downsampled_novel_images_pred, downsampled_novel_images).flatten(1, -1).mean(dim=-1) * t_weights).mean() * weights[i]
                depth_reg_loss += depth_reg_fn(downsampled_novel_depths_pred) * weights[i]
                # downsampled_novel_disps = downsampled_novel_disps.squeeze(1)
                # downsampled_novel_disps_pred = downsampled_novel_disps_pred.squeeze(1)

                # depth_loss += (F.smooth_l1_loss(downsampled_novel_disps_pred, downsampled_novel_disps, reduction="none").flatten(1, -1).mean(dim=-1) * t_weights).mean() * weights[i]
                # depth_gradient_loss += (gradient_loss(downsampled_novel_disps_pred, downsampled_novel_disps, torch.ones_like(downsampled_novel_disps)).flatten(1, -1).mean(dim=-1) * t_weights).mean() * weights[i]

            # with torch.no_grad():
            #     novel_latents = einops.rearrange(self.latent_scale_fn(self.vae.encode(
            #             einops.rearrange(novel_images, 'B T C H W -> (B T) C H W').unsqueeze(2)
            #         )).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

            # novel_latents_pred = einops.rearrange(self.latent_scale_fn(self.vae.encode(
            #             einops.rearrange(novel_images_pred, 'B T C H W -> (B T) C H W').unsqueeze(2)
            #         )).squeeze(2), '(B T) C H W -> B C T H W', T=n_frame)

            # latent_loss = F.mse_loss(novel_latents_pred, novel_latents, reduction="none")
            # latent_loss = (latent_loss.flatten(1, -1).mean(dim=-1) * weights).mean()

            loss = 0
            loss += fm_loss
            loss += mse_loss + lpips_loss # + latent_loss
            loss += depth_reg_loss * 0.01
            # loss += 0.01 * depth_loss
            # loss += 0.1 * depth_gradient_loss
            loss += (opacity_reg_loss * 0.01) if self.global_step >= -1 else 0

            self.log('loss/scene_fm', fm_loss, sync_dist=True, prog_bar=True)

            self.log('loss/opacity', opacity_reg_loss, sync_dist=True, prog_bar=False)

            self.log('loss/mse', mse_loss, sync_dist=True, prog_bar=True)
            self.log('loss/lpips', lpips_loss, sync_dist=True, prog_bar=True)
            # self.log('loss/depth_reg', depth_reg_loss, sync_dist=True, prog_bar=True)
            # self.log('loss/latent', latent_loss, sync_dist=True, prog_bar=True)

            # self.log('loss/depth', depth_loss, sync_dist=True, prog_bar=False)
            # self.log('loss/depth_gradient', depth_gradient_loss, sync_dist=True, prog_bar=False)
        return loss
    
    @torch.no_grad()
    @torch.amp.autocast(dtype=torch.bfloat16, device_type="cuda")
    def validation_step(self, fake_batch, batch_idx):
        # return

        batch = self.fetch_real_batch('image', mode='train')

        with torch.no_grad():
            images = batch['images']
            
            batch_size = images.shape[0]
            n_frame = 1

            image_height = images.shape[3]
            image_width = images.shape[4]

            text_embeds = self.encode_text(batch['text'])
            neg_text_embeds = self.encode_text([""]).repeat(batch_size, 1, 1)

            latents = self.latent_scale_fn(self.vae.encode(
                    einops.rearrange(images, 'B T C H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                )).squeeze(2)
            latents = einops.rearrange(latents, '(B T) C H W -> B C T H W', T=n_frame)

            raymaps = torch.zeros(batch_size, 6, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            condition_latents = torch.zeros_like(latents)
            
            noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            noisy_latents = noise 

            self.sample_scheduler.set_timesteps(50, self.device)
            timesteps = self.sample_scheduler.timesteps

            text_guidance_scale = 3.5

            for i, _t in tqdm.tqdm(enumerate(timesteps), total=len(timesteps), disable=True):
                t = _t[None].repeat(batch_size * 1)

                v_pred = self.transformer(
                                hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1).repeat(2, 1, 1, 1, 1),
                                timestep=t.repeat(2),
                                encoder_hidden_states=torch.cat([text_embeds, neg_text_embeds], dim=0),
                                return_dict=False,
                            )[0][:, :self.latent_dim]

                v_pred_text, v_pred_uncond = v_pred.chunk(2, dim=0)

                v_pred = v_pred_uncond + text_guidance_scale * (v_pred_text - v_pred_uncond)
                
                noisy_latents = self.sample_scheduler.step(v_pred, _t, noisy_latents, return_dict=False)[0]

            latents_pred = noisy_latents

            images_pred = einops.rearrange(
                self.vae.decode(self.latent_unscale_fn(
                    einops.rearrange(latents_pred, 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                ), return_dict=False)[0].squeeze(2),
                '(B T) C H W-> B T C H W', T=n_frame
            )

            images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            images = einops.rearrange(images, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            # 存到lightning对应的log文件夹里
            save_path = self.logger.save_dir + f"/lightning_logs/version_{self.logger.version}/images/{self.global_step}/image"
            os.makedirs(save_path, exist_ok=True)

            self.logger.experiment.add_image(f"{batch_idx}_GT", images, self.global_step, dataformats='NCHW')
            self.logger.experiment.add_image(f"{batch_idx}_Pred", images_pred, self.global_step, dataformats='NCHW')

            save_image(images, save_path + f"/{batch_idx}_{self.global_rank}_GT.png")
            save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_Pred.png")

            with open(save_path + f"/{batch_idx}_{self.global_rank}_prompt.txt", "w") as f:
                f.write("\n".join(batch['text']))

        batch = self.fetch_real_batch('video', mode='train')

        with torch.no_grad():
            images = batch['images']
            
            batch_size = images.shape[0]
            n_frame = images.shape[1]

            image_height = images.shape[3]
            image_width = images.shape[4]

            text_embeds = self.encode_text(batch['text'])
            neg_text_embeds = self.encode_text([""]).repeat(batch_size, 1, 1)

            latents = self.latent_scale_fn(self.vae.encode(
                    einops.rearrange(images, 'B T C H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                )).squeeze(2)
            latents = einops.rearrange(latents, '(B T) C H W -> B C T H W', T=n_frame)

            raymaps = torch.zeros(batch_size, 6, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            masks = torch.zeros(batch_size, n_frame, device=self.device)

            for i in range(batch_size):
                random_num_seen_frames = random.randint(1, self.max_num_seen_frames)
                # 随机选择random_num_seen_frames个frame
                seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                masks[i, seen_frames] = 1

            # print(masks)

            condition_latents = latents * masks[:, None, :, None, None]
            
            noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            noisy_latents = noise 

            self.sample_scheduler.set_timesteps(50, self.device)
            timesteps = self.sample_scheduler.timesteps

            text_guidance_scale = 3.5

            for i, _t in tqdm.tqdm(enumerate(timesteps), total=len(timesteps), disable=True):
                t = _t[None].repeat(batch_size * 1)

                v_pred = self.transformer(
                                hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1).repeat(2, 1, 1, 1, 1),
                                timestep=t.repeat(2),
                                encoder_hidden_states=torch.cat([text_embeds, neg_text_embeds], dim=0),
                                return_dict=False,
                            )[0][:, :self.latent_dim]

                v_pred_text, v_pred_uncond = v_pred.chunk(2, dim=0)

                v_pred = v_pred_uncond + text_guidance_scale * (v_pred_text - v_pred_uncond)
                
                noisy_latents = self.sample_scheduler.step(v_pred, _t, noisy_latents, return_dict=False)[0]

            latents_pred = noisy_latents

            images_pred = einops.rearrange(
                self.vae.decode(self.latent_unscale_fn(
                    einops.rearrange(latents_pred, 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                ), return_dict=False)[0].squeeze(2),
                '(B T) C H W-> B T C H W', T=n_frame
            )

            images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            images = einops.rearrange(images, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            self.logger.experiment.add_image(f"{batch_idx}_GT", images, self.global_step, dataformats='NCHW')
            self.logger.experiment.add_image(f"{batch_idx}_Pred", images_pred, self.global_step, dataformats='NCHW')

            # 存到lightning对应的log文件夹里
            save_path = self.logger.save_dir + f"/lightning_logs/version_{self.logger.version}/images/{self.global_step}/video"
            os.makedirs(save_path, exist_ok=True)
            # print(save_path)

            save_image(images, save_path + f"/{batch_idx}_{self.global_rank}_GT.png")
            save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_Pred.png")

            with open(save_path + f"/{batch_idx}_{self.global_rank}_prompt.txt", "w") as f:
                f.write("\n".join(batch['text']))

        batch = self.fetch_real_batch('scene', mode='train')
            
        with torch.no_grad():

            batch['cameras'], ref_w2c, T_norm = normalize_cameras(batch['cameras'], return_meta=True)
            batch['novel_cameras'] = normalize_cameras(batch['novel_cameras'], ref_w2c=ref_w2c, T_norm=T_norm)

            images = batch['images']
            cameras = batch['cameras']
            
            batch_size = images.shape[0]
            n_frame = images.shape[1]

            image_height = images.shape[3]
            image_width = images.shape[4]

            text_embeds = self.encode_text(batch['text'])
            neg_text_embeds = self.encode_text([""]).repeat(batch_size, 1, 1)

            latents = self.latent_scale_fn(self.vae.encode(
                    einops.rearrange(images, 'B T C H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                )).squeeze(2)
            latents = einops.rearrange(latents, '(B T) C H W -> B C T H W', T=n_frame)

            raymaps = create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor)
            raymaps = einops.rearrange(raymaps, 'B T H W C -> B C T H W', T=n_frame)

            masks = torch.zeros(batch_size, n_frame, device=self.device)

            for i in range(batch_size):
                random_num_seen_frames = random.randint(1, self.max_num_seen_frames)
                # 随机选择random_num_seen_frames个frame
                seen_frames = random.sample(range(n_frame), random_num_seen_frames)
                masks[i, seen_frames] = 1

            condition_latents = latents * masks[:, None, :, None, None]
            
            noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            noisy_latents = noise 

            self.sample_scheduler.set_timesteps(50, self.device)
            timesteps = self.sample_scheduler.timesteps

            text_guidance_scale = 3.5

            for i, _t in tqdm.tqdm(enumerate(timesteps), total=len(timesteps), disable=True):
                t = _t[None].repeat(batch_size * 1)

                v_pred = self.transformer(
                                hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1).repeat(2, 1, 1, 1, 1),
                                timestep=t.repeat(2),
                                encoder_hidden_states=torch.cat([text_embeds, neg_text_embeds], dim=0),
                                return_dict=False,
                            )[0][:, :self.latent_dim]

                v_pred_text, v_pred_uncond = v_pred.chunk(2, dim=0)

                v_pred = v_pred_uncond + text_guidance_scale * (v_pred_text - v_pred_uncond)
                
                noisy_latents = self.sample_scheduler.step(v_pred, _t, noisy_latents, return_dict=False)[0]

            latents_pred = noisy_latents

            images_pred = einops.rearrange(
                self.vae.decode(self.latent_unscale_fn(
                    einops.rearrange(latents_pred, 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                ), return_dict=False)[0].squeeze(2),
                '(B T) C H W-> B T C H W', T=n_frame
            )

            images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            images = einops.rearrange(images, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            self.logger.experiment.add_image(f"{batch_idx}_GT", images, self.global_step, dataformats='NCHW')
            self.logger.experiment.add_image(f"{batch_idx}_Pred", images_pred, self.global_step, dataformats='NCHW')

            # 存到lightning对应的log文件夹里
            save_path = self.logger.save_dir + f"/lightning_logs/version_{self.logger.version}/images/{self.global_step}/scene"
            os.makedirs(save_path, exist_ok=True)
            # print(save_path)

            save_image(images, save_path + f"/{batch_idx}_{self.global_rank}_GT.png")
            save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_Pred.png")

            noise = torch.randn_like(latents)

            t_ids = torch.full((latents.shape[0],), self.scheduler.config.num_train_timesteps - 1, device=self.device)

            t = self.timesteps[t_ids]
                
            noisy_latents = self.scheduler.scale_noise(latents, t, noise)

            out = self.transformer(
                            hidden_states=torch.cat([noisy_latents, raymaps, condition_latents], dim=1),
                            timestep=t,
                            encoder_hidden_states=text_embeds,
                            return_dict=False,
                        )[0]

            v_pred, feats = out.split([self.latent_dim, self.feat_dim], dim=1)

            with torch.no_grad():
                sigma = torch.stack([self.scheduler.sigmas[self.scheduler.index_for_timestep(_t)] for _t in t.unbind(0)], dim=0).to(self.device)
                latents_pred = noisy_latents - sigma * v_pred

            scene_params = self.recon_decoder(
                    einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                    einops.rearrange(self.latent_unscale_fn(latents_pred), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                    cameras
                ).flatten(1, -2)

            novel_cameras = batch['novel_cameras']
            novel_images = batch['novel_images']

            novel_images_pred, _ = self.recon_decoder.render(scene_params.unbind(0), novel_cameras, image_height, image_width)

            novel_images_pred = einops.rearrange(novel_images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
            novel_images = einops.rearrange(novel_images, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

            self.logger.experiment.add_image(f"{batch_idx}_Novel_GT", novel_images, self.global_step, dataformats='NCHW')
            self.logger.experiment.add_image(f"{batch_idx}_Novel_Pred", novel_images_pred, self.global_step, dataformats='NCHW')

            interpolated_cameras = torch.stack([sample_from_dense_cameras(batch['cameras'][i].cpu(), torch.linspace(0, 1, n_frame * 20)).to(self.device) for i in range(batch_size)], dim=0)

            interpolated_images_pred, interpolated_depths_pred = self.recon_decoder.render(scene_params.unbind(0), interpolated_cameras, image_height, image_width, bg_mode="white")

            # interpolated_depths_pred = torch.clamp(interpolated_depths_pred, min=0, max=10)

            interpolated_depths_pred = (1 - ((interpolated_depths_pred - interpolated_depths_pred.min()) / (interpolated_depths_pred.max() - interpolated_depths_pred.min())))

            interpolated_images_pred = einops.rearrange(interpolated_images_pred[0].clamp(-1, 1).add(1).div(2), 'T C H W -> T H W C')
            interpolated_depths_pred = einops.rearrange(interpolated_depths_pred[0], 'T C H W -> T H W C').repeat(1, 1, 1, 3)

            interpolated_images_pred = [torch.cat([img, interpolated_depths_pred[i]], dim=1).detach().cpu().mul(255).numpy().astype(np.uint8) for i, img in enumerate(interpolated_images_pred.unbind(0))]

            imageio.mimwrite(os.path.join(save_path, f'{batch_idx}_{self.global_rank}_3D_Interpolated_Pred.mp4'), interpolated_images_pred, fps=20, quality=8, macro_block_size=1)     

            save_image(novel_images, save_path + f"/{batch_idx}_{self.global_rank}_Novel_GT.png")
            save_image(novel_images_pred, save_path + f"/{batch_idx}_{self.global_rank}_Novel_Pred.png")

            with open(save_path + f"/{batch_idx}_{self.global_rank}_prompt.txt", "w") as f:
                f.write("\n".join(batch['text']))

        del batch
        torch.cuda.empty_cache()
        self.recon_decoder.train()
   
if __name__ == "__main__":
    import argparse
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/new_gen_joint_480p.yaml", help="path to the yaml config file")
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
    if opt.training.resume_path is not None:
        state_dict = torch.load(opt.training.resume_path, map_location="cpu", weights_only=False)['state_dict']
        # del state_dict["recon_decoder.gs_head.gs_proj.weight"]
        # del state_dict["recon_decoder.gs_head.gs_proj.bias"]
        system.load_state_dict(state_dict, strict=False)
        if system.opt.training.use_ema:
            system.ema_transformer.load_state_dict(system.transformer.state_dict(), strict=False)
            system.ema_recon_decoder.load_state_dict(system.recon_decoder.state_dict(), strict=False)

        print(f"Checkpoint from {opt.training.resume_path} loaded")

    train_loaders = {}
    val_loaders = {}
    tasks = []

    def collate_fn_scene(samples):

        assert len(samples) == 1

        return {
            'images': torch.stack([sample['images'] for sample in samples], dim=0),  
            'cameras': torch.stack([sample['cameras'] for sample in samples], dim=0),
            'text': [sample['text'] for sample in samples],

            'novel_images': torch.stack([sample['novel_images'] for sample in samples], dim=0),
            'novel_cameras': torch.stack([sample['novel_cameras'] for sample in samples], dim=0),
        }

    def collate_fn_video(samples):

        assert len(samples) == 1

        return {
            'images': torch.stack([sample['images'] for sample in samples], dim=0),  
            'text': [sample['text'] for sample in samples],
        }

    def collate_fn_image(samples):

        assert len(samples) == 1

        return {
            'images': samples[0]['images'].unsqueeze(1),  
            'text': samples[0]['text'],
        }
    
    collate_fns = {
        'scene': collate_fn_scene,
        'video': collate_fn_video,
        'image': collate_fn_image,
    }

    for task in ['image', 'video', 'scene']:
        tasks.append(task)
        train_loaders[task] = {'loaders': [], 'p': [], 'iters': []}

        for i in range(len(opt['datasets'][task])):
            train_dataset = import_str(opt['datasets'][task][i]['module'])(**opt['datasets'][task][i]['args'], fake_length=len(opt.training.gpus) * num_nodes * opt.training.num_iters_per_epoch)

            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, collate_fn=collate_fns[task], num_workers=opt['datasets'][task][i]['num_workers'], shuffle=False, drop_last=True)

            train_loaders[task]['loaders'].append(train_loader)
            train_loaders[task]['p'].append(opt['datasets'][task][i]['p'])
            train_loaders[task]['iters'].append(iter(train_loader))
            
    print("available tasks:", tasks)

    if opt.training.use_fsdp:
        from pytorch_lightning.strategies import FSDPStrategy
        from torch.distributed.fsdp import ShardingStrategy
        from models.transformer_wan2 import WanTransformer3DModel
        from transformers.models.umt5.modeling_umt5 import UMT5EncoderModel
        from torch.nn import Embedding

        def custom_auto_wrap_policy(module, recurse, nonwrapped_numel):
            # 只包装 transformer blocks
            if isinstance(module, (WanTransformer3DModel, UMT5EncoderModel)):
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
            num_nodes=num_nodes
        )
    
    system.tasks = tasks

    system.train_loaders = train_loaders
    system.val_loaders = val_loaders

    system._strict_loading = False
    
    trainer.fit(model=system, 
                train_dataloaders=torch.utils.data.DataLoader(datasets.base.DatasetWrapper(fake_length=len(opt.training.gpus) * num_nodes * opt.training.num_iters_per_epoch), batch_size=1, num_workers=0, shuffle=False, drop_last=True), 
                val_dataloaders=torch.utils.data.DataLoader(datasets.base.DatasetWrapper(fake_length=len(opt.training.gpus) * num_nodes), batch_size=1, num_workers=0, shuffle=False, drop_last=True),
                ckpt_path=opt.training.ckpt_path)