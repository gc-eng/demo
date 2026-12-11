"""Section 6.2.4 单轮 LLM 强化学习算法的共享组件。

所有算法共用同一个玩具环境（两位数加法 + 可验证奖励）和同一个 SFT 基座模型，
因此不同算法的准确率曲线可以直接横向比较。
"""
from .toy_env import AddTask, decode_response, VOCAB_SIZE, EOS, PAD, BOS
from .model import (TinyPolicy, ValueCritic, group_rollout, gae_advantages,
                    clone_frozen, eval_accuracy, save_run,
                    set_deterministic)
from .trainer import sft_pretrain, run_training, plot_history
