import base64
import io
from PIL import Image

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import uuid
import os
import imageio

import tqdm

import argparse
from omegaconf import OmegaConf

import time

from models import *
from utils import *

from transformers import T5TokenizerFast, UMT5EncoderModel

import random

from new_trainer_gen2 import MyFlowMatchEulerDiscreteScheduler

import json

class GenerationSystem(nn.Module):
    def __init__(self, opt, ckpt_path=None, device="cuda:0"):
        super().__init__()
        self.opt = opt
        self.device = device

        self.max_num_seen_frames = 1

        self.latent_dim = 48
        self.temporal_downsample_factor = 4
        self.spatial_downsample_factor = 16

        self.feat_dim = 1024

        self.latent_patch_size = 2

        self.denoising_steps = self.opt.denoising_steps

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

        self.register_buffer('timesteps', self.scheduler.timesteps.clone())

        # self.scheduler.set_shift(3)
        print(self.scheduler.timesteps[self.denoising_steps])

        self.transformer.disable_gradient_checkpointing()
        self.transformer.gradient_checkpointing = False

        self.add_feedback_for_transformer()

        if ckpt_path is not None:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]

            new_state_dict = {"transformer": {}, "recon_decoder": {}}

            for key in list(state_dict.keys()):
                if key.startswith(f'{"ema_" if opt.training.use_ema else ""}transformer'):
                    new_state_dict["transformer"][key.replace(f'{"ema_" if opt.training.use_ema else ""}transformer.', '')] = state_dict.pop(key)
                elif key.startswith(f'{"ema_" if opt.training.use_ema else ""}recon_decoder'):
                    new_state_dict["recon_decoder"][key.replace(f'{"ema_" if opt.training.use_ema else ""}recon_decoder.', '')] = state_dict.pop(key)

            self.transformer.load_state_dict(new_state_dict["transformer"])
            self.recon_decoder.load_state_dict(new_state_dict["recon_decoder"])

            del state_dict, new_state_dict

            print(f"Loaded {ckpt_path}.")

        self.to(self.device)

    def add_feedback_for_transformer(self):
        self.use_feedback = True

        # one for feature, one for predicted x0
        self.transformer.patch_embedding.weight = nn.Parameter(F.pad(self.transformer.patch_embedding.weight, (0, 0, 0, 0, 0, 0, 0, self.feat_dim + self.latent_dim)))

    def to(self, device):
        self.device = device
        super().to(device)
    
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
    
    @torch.no_grad()
    @torch.amp.autocast(dtype=torch.bfloat16, device_type="cuda")
    def generate(self, cameras, n_frame, image=None, text="", image_index=0, image_height=480, image_width=640, output_path=None, num_render_frames=-1):
        # return            
        with torch.no_grad():
            batch_size = 1

            cameras = cameras.to(self.device).unsqueeze(0)

            if cameras.shape[1] != n_frame:
                render_cameras = cameras.clone()
                cameras = sample_from_dense_cameras(cameras.squeeze(0), torch.linspace(0, 1, n_frame, device=self.device)).unsqueeze(0)
            else:
                render_cameras = cameras

            if num_render_frames != -1:
                render_cameras = sample_from_dense_cameras(cameras.squeeze(0), torch.linspace(0, 1, num_render_frames, device=self.device)).unsqueeze(0)
            
            cameras, ref_w2c, T_norm = normalize_cameras(cameras, return_meta=True, n_frame=None)

            render_cameras = normalize_cameras(render_cameras, ref_w2c=ref_w2c, T_norm=T_norm, n_frame=None)

            text = "[Static] " + text

            text_embeds = self.encode_text([text])
            # neg_text_embeds = self.encode_text([""]).repeat(batch_size, 1, 1)

            masks = torch.zeros(batch_size, n_frame, device=self.device)

            condition_latents = torch.zeros(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            if image is not None:
                image = image.to(self.device)

                latent = self.latent_scale_fn(self.vae.encode(
                        image.unsqueeze(0).unsqueeze(2)
                    )).squeeze(2)

                masks[:, image_index] = 1
                condition_latents[:, :, image_index] = latent

            raymaps = create_raymaps(cameras, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor)
            raymaps = einops.rearrange(raymaps, 'B T H W C -> B C T H W', T=n_frame)
            
            noise = torch.randn(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            noisy_latents = noise 

            if self.use_feedback:
                prev_latents_pred = torch.zeros(batch_size, self.latent_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

                prev_feats = torch.zeros(batch_size, self.feat_dim, n_frame, image_height // self.spatial_downsample_factor, image_width // self.spatial_downsample_factor, device=self.device)

            for i in range(len(self.denoising_steps)):
                t_ids = torch.full((noisy_latents.shape[0],), self.denoising_steps[i], device=self.device)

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
                   
                    noisy_latents = self.scheduler.scale_noise(latents_pred, self.timesteps[torch.full((noisy_latents.shape[0],), self.denoising_steps[i + 1], device=self.device)], torch.randn_like(noise))

                    # images_pred = einops.rearrange(
                    #             self.vae.decode(self.latent_unscale_fn(
                    #                 einops.rearrange(out["2d"], 'B C T H W -> (B T) C H W', T=n_frame).unsqueeze(2)
                    #             ), return_dict=False)[0].squeeze(2),
                    #             '(B T) C H W-> B T C H W', T=n_frame
                    #         )

                    # images_pred = einops.rearrange(images_pred, 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)

                    # save_image(images_pred, save_path + f"/{batch_idx}_{self.global_rank}_2D_Pred_{i}.png")

                    # images_pred = einops.rearrange(out['rgb_3d'], 'B T C H W -> B C H (T W)').clamp(-1, 1).add(1).div(2)
        
                    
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

                    scene_params = self.recon_decoder(
                                        einops.rearrange(feats, 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                        einops.rearrange(self.latent_unscale_fn(latents_pred.detach()), 'B C T H W -> (B T) C H W').unsqueeze(2), 
                                        cameras
                                    ).flatten(1, -2)

            interpolated_images_pred, interpolated_depths_pred = self.recon_decoder.render(scene_params.unbind(0), render_cameras, image_height, image_width, bg_mode="white")

            # interpolated_depths_pred = torch.clamp(interpolated_depths_pred, min=0, max=10)

            interpolated_depths_pred = (1 - ((interpolated_depths_pred - interpolated_depths_pred.min()) / (interpolated_depths_pred.max() - interpolated_depths_pred.min())))

            interpolated_images_pred = einops.rearrange(interpolated_images_pred[0].clamp(-1, 1).add(1).div(2), 'T C H W -> T H W C')
            interpolated_depths_pred = einops.rearrange(interpolated_depths_pred[0], 'T C H W -> T H W C').repeat(1, 1, 1, 3)

            interpolated_images_pred = [torch.cat([img], dim=1).detach().cpu().mul(255).numpy().astype(np.uint8) for i, img in enumerate(interpolated_images_pred.unbind(0))]

            imageio.mimwrite(output_path, interpolated_images_pred, fps=30, quality=8, macro_block_size=1) 

        scene_params = scene_params[0]    

        return scene_params, ref_w2c, T_norm

def generate(data, output_path, num_render_frames):
    if True:        
        image_prompt = data.get('image_prompt', None)
        text_prompt = data.get('text_prompt', "")
        cameras = data.get('cameras')
        resolution = data.get('resolution')
        image_index = data.get('image_index', 0)

        n_frame, image_height, image_width = resolution

        # n_frame, image_height, image_width = 24, 480, 704
        

        if not image_prompt and text_prompt == "":
            print("No image or text prompt")
            return

        # image_b64 可能是 "data:image/png;base64,...."
        
        if image_prompt:
            # image_prompt可以是路径和base64
            if os.path.exists(image_prompt):
                image_prompt = Image.open(image_prompt)
            else:
                if ',' in image_prompt:
                    image_prompt = image_prompt.split(',', 1)[1]
                
                if True:
                    image_bytes = base64.b64decode(image_prompt)
                    image_prompt = Image.open(io.BytesIO(image_bytes))

            image = image_prompt.convert('RGB')

            w, h = image.size

            if True:
                # center crop
                if image_height / h > image_width / w:
                    scale = image_height / h
                else:
                    scale = image_width / w
                    
                new_h = int(image_height / scale)
                new_w = int(image_width / scale)

                image = image.crop(((w - new_w) // 2, (h - new_h) // 2, 
                                     new_w + (w - new_w) // 2, new_h + (h - new_h) // 2)).resize((image_width, image_height))

                for camera in cameras:
                    camera['fx'] = camera['fx'] * scale 
                    camera['fy'] = camera['fy'] * scale 
                    camera['cx'] = (camera['cx'] - (w - new_w) // 2) * scale
                    camera['cy'] = (camera['cy'] - (h - new_h) // 2) * scale

                # print(h, w, new_h, new_w, cameras[0])

            image = torch.from_numpy(np.array(image)).float().permute(2, 0, 1) / 255.0 * 2 - 1
        else:
            image = None

        cameras = torch.stack([
            torch.from_numpy(np.array([camera['quaternion'][0], camera['quaternion'][1], camera['quaternion'][2], camera['quaternion'][3], camera['position'][0], camera['position'][1], camera['position'][2], camera['fx'] / image_width, camera['fy'] / image_height, camera['cx'] / image_width, camera['cy'] / image_height], dtype=np.float32))
            for camera in cameras
        ], dim=0)

        cameras[:, 4:7] = cameras[:, 4:7] / (cameras[:, 4:7].norm(dim=-1).max(dim=0)[0] + 1e-6)
        cameras[:, :4] = F.normalize(cameras[:, :4], dim=-1)

        # 记录一下生成时间
        # start_time = time.time()
        scene_params, ref_w2c, T_norm = GenerationSystem.generate(cameras, n_frame, image, text_prompt, image_index, image_height, image_width, output_path, num_render_frames)
        # end_time = time.time()
        # print(f'生成时间: {end_time - start_time} 秒')

        # splat_path = 'data/tmp.ply'

        # export_ply_for_gaussians(splat_path, scene_params, opacity_threshold=0.001)

    # except Exception as e:
    #     print(e)
    #     return

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/new_dmd_joint_480p.yaml", help="path to the yaml config file")
    parser.add_argument("--ckpt", default="/dockerdata/dmd.ckpt", help="path to the yaml config file")
    parser.add_argument("--indir", type=str, default="xxx")
    parser.add_argument("--outdir", type=str, default="xxx")
    parser.add_argument("--num_render_frames", type=int, default=720)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--round", type=int, default=4)

    args, extras = parser.parse_known_args()

    # override default config from cli
    opt = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(extras))

    json_files = []

    # 递归遍历args.indir下的所有json文件
    def get_json_files(dir):
        for path in os.listdir(dir):
            if os.path.isdir(os.path.join(dir, path)):
                get_json_files(os.path.join(dir, path))
            else:
                if path.endswith('.json'):
                    json_files.append(os.path.join(dir, path))

    get_json_files(args.indir)

    json_files = sorted(json_files)

    random.shuffle(json_files)

    GenerationSystem = GenerationSystem(opt, ckpt_path=args.ckpt, device=f"cuda:{args.gpu}")

    if True:
        for i in range(args.round):

            for json_file in tqdm.tqdm(json_files[int(len(json_files) * args.rank / args.world_size) : int(len(json_files) * (args.rank + 1) / args.world_size)]):
                try:
                    json_data = json.load(open(json_file))
                    # json_data['image_prompt'] = None
                    os.makedirs(os.path.dirname(json_file.replace(args.indir, os.path.join(args.outdir, str(i)))), exist_ok=True)
                    generate(json_data, json_file.replace(args.indir, os.path.join(args.outdir, str(i))).replace('.json', '.mp4'), args.num_render_frames)
                except KeyboardInterrupt:
                    print("KeyboardInterrupt")
                    exit()
                except Exception as e:
                    print(e)