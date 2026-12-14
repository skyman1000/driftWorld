# driftWorld

本仓库以 [FlashWorld](https://github.com/imlixinyang/FlashWorld) 为起点，研究保留双模式预训练权重、用漂移训练替换第二阶段蒸馏的可行性。初始版本保留作者提供的原始代码，尚未加入漂移训练。

| 目录 | 来源与入口 |
| --- | --- |
| [inference/](inference/) | FlashWorld [原始提交 424db44](https://github.com/imlixinyang/FlashWorld/tree/424db4487de308a39e5137afbe85e7568a96193f)，包含 Web 界面、命令行、模型及示例。参见[推理说明](inference/README.md)。 |
| [training/](training/) | 作者提供的双模式预训练与跨模式后训练代码，包含配置、模型、数据加载器与两个推理入口。请先阅读[作者的训练说明](training/README)。 |

两个目录分别包含自己的 `models/` 与 `utils.py`。请在相应目录运行命令，避免混用模块。

## 训练入口

| 阶段 | 训练器 | 配置 | 推理 |
| --- | --- | --- | --- |
| 双模式预训练 | [trainer_diffusion.py](training/trainer_diffusion.py) | [new_gen_joint_480p.yaml](training/configs/new_gen_joint_480p.yaml) | [infer_diffusion_folder.py](training/infer_diffusion_folder.py) |
| 四步后训练 | [trainer_distillation.py](training/trainer_distillation.py) | [new_dmd_joint_480p.yaml](training/configs/new_dmd_joint_480p.yaml) | [infer_distillation_folder.py](training/infer_distillation_folder.py) |

作者训练包中的路径已匿名化，不能直接启动。两份推理脚本引用的 `new_trainer_gen2` 和联合训练配置引用的 `datasets.wildrgbd` 未随包提供。使用阶段一权重时还需适配扁平参数字典。训练包 ZIP 的 SHA-256 为 `6d7ae7a0200cde8bd1e5d75a892f94eb17a9512a7a0de1a3f952e0ed7aae873e`。

## 来源与许可

原作由 Xinyang Li 等人完成。请参阅 [FlashWorld 论文](https://arxiv.org/abs/2510.13678)、[引用说明](training/README)及 [Apache 2.0 许可证](LICENSE)。

模型权重和数据需另行获取，适用各自的使用条款。作者提供了[阶段一预训练权重](https://huggingface.co/nightkiller/FlashWorldPretrain)和[公开四步权重](https://huggingface.co/imlixinyang/FlashWorld)。
