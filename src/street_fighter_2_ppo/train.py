from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_retro
import torch
import torch.nn as nn
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from street_fighter_2_ppo.buffer import RolloutBuffer
from street_fighter_2_ppo.model import ActorCriticCNN
from street_fighter_2_ppo.wrappers import ACTIONS, SF2DiscreteActions, SF2RewardWrapper, SF2TwoPlayerView

GAME = "StreetFighterIISpecialChampionEdition-Genesis-v0"
STATE = str(Path("states/RyuVsRyu2P.state").resolve())
WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4
NUM_PLAYERS = 2
CKPT = "models/model_elite.pt"

# ハイパーパラメータ
SEED = 123
NUM_ENVS = 64
TOTAL_STEPS = 5000000
ROLLOUT_INTERVAL = 128
LR = 0.000025
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
EPOCHS = 4
MINIBATCH_SIZE = 256
MAX_GRAD_NORM = 0.5
LR_END_FACTOR = 0.1  # 学習率の下限
FRAME_SKIP = 4
WIN_RATE_WINDOW = 100  # 勝率を計算する直近のラウンド数

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():
    env = stable_retro.make(
        GAME,
        state=STATE,
        use_restricted_actions=stable_retro.Actions.ALL,
        players=NUM_PLAYERS,
        render_mode=None,
    )
    env = SF2DiscreteActions(env)
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = SF2RewardWrapper(env)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    env = SF2TwoPlayerView(env)
    return env


# 並列ベクトル環境を作成
def make_vec_envs():
    return gym.vector.AsyncVectorEnv(
        [make_env for _ in range(NUM_ENVS)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def compute_gae(buffer, last_value):
    advantages = torch.zeros_like(buffer.values)
    rollout_size = len(buffer)
    gae = 0.0
    # 後ろから計算していく
    for t in reversed(range(rollout_size)):
        next_value = last_value if t == rollout_size - 1 else buffer.values[t + 1]
        # doneなら次状態の価値を0にする
        not_done = 1.0 - buffer.dones[t]

        delta = buffer.rewards[t] + GAMMA * next_value * not_done - buffer.values[t]
        gae = delta + GAMMA * LAMBDA * not_done * gae
        advantages[t] = gae

    returns = advantages + buffer.values  # criticの学習対象
    return advantages, returns


def update_model(model, optimizer, criterion, buffer, advantages, returns):
    # 現状Rollout x NumEnvなので平坦化
    obs = buffer.obs.flatten(0, 1)
    actions = buffer.actions.flatten(0, 1)
    old_log_probs = buffer.log_probs.flatten(0, 1)
    advantages = advantages.flatten(0, 1)
    returns = returns.flatten(0, 1)

    # advantageの正規化
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    batch_size = obs.shape[0]

    # ログ用の損失
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    total_entropy = 0.0
    num_updates = 0

    # EPOCHS回のミニバッチ学習
    for _ in range(EPOCHS):
        indices = torch.randperm(batch_size)
        for start in range(0, batch_size, MINIBATCH_SIZE):
            mb = indices[start : start + MINIBATCH_SIZE]

            logits, values = model(obs[mb])
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions[mb])
            entropy = dist.entropy().mean()
            values = values.squeeze(-1)

            # actorの損失
            ratio = torch.exp(new_log_probs - old_log_probs[mb])
            surr1 = ratio * advantages[mb]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages[mb]
            actor_loss = -torch.min(surr1, surr2).mean()

            # criticの損失
            critic_loss = criterion(values, returns[mb])

            loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy

            # 更新
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += entropy.item()
            num_updates += 1

    return {
        "actor_loss": total_actor_loss / num_updates,
        "critic_loss": total_critic_loss / num_updates,
        "entropy": total_entropy / num_updates,
    }


def save_checkpoint(path, model, optimizer, scheduler, steps):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "steps": steps,
        },
        path,
    )


def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])


def train():
    envs = make_vec_envs()
    act_dim = len(ACTIONS)
    obs_shape = (NUM_FRAMES, WIDTH, HEIGHT)

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    buffer = RolloutBuffer(ROLLOUT_INTERVAL, NUM_ENVS * NUM_PLAYERS, obs_shape, device)
    writer = SummaryWriter(log_dir="logs")

    # LRのスケジューラ
    num_updates = TOTAL_STEPS // (NUM_ENVS * ROLLOUT_INTERVAL)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=LR_END_FACTOR,
        total_iters=num_updates,
    )

    # チェックポイントの保存先
    save_dir = Path("models") / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    steps = 0
    if CKPT:
        load_checkpoint(CKPT, model, optimizer)
    episode_returns = np.zeros((NUM_ENVS, NUM_PLAYERS))  # 環境とプレイヤーごとの報酬
    recent_wins = deque(maxlen=WIN_RATE_WINDOW)  # 直近ラウンドの勝敗
    obs, _ = envs.reset(seed=SEED)
    pbar = tqdm(total=TOTAL_STEPS)
    while steps < TOTAL_STEPS:
        for step in range(ROLLOUT_INTERVAL):
            # 2人分を平らにして1人分として扱う
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).flatten(0, 1) / 255.0

            # actionの選択
            with torch.no_grad():
                logits, value = model(obs_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            next_obs, reward, terminated, truncated, infos = envs.step(
                action.cpu().numpy().reshape(NUM_ENVS, NUM_PLAYERS)
            )
            done = np.logical_or(terminated, truncated)

            # ラウンドが終わった環境の報酬を加算
            episode_returns += reward
            for player in range(NUM_PLAYERS):
                for ret in episode_returns[done, player]:
                    writer.add_scalar(f"episode/return_p{player + 1}", ret, steps)
            episode_returns[done] = 0

            # ラウンドが終わった環境の勝敗を記録
            if done.any():
                recent_wins.extend(infos["final_info"]["win"][done, 0])

            # bufferに保存
            buffer.add(
                step,
                obs_tensor,
                action,
                log_prob,
                value.squeeze(-1),
                torch.as_tensor(reward.reshape(-1), dtype=torch.float32, device=device),
                torch.as_tensor(np.repeat(done, NUM_PLAYERS), dtype=torch.float32, device=device),
            )

            obs = next_obs
            steps += NUM_ENVS
            pbar.update(NUM_ENVS)

        # 更新
        # 最後のvalueを出す
        with torch.no_grad():
            next_obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).flatten(0, 1) / 255.0
            _, last_value = model(next_obs_tensor)

        advantages, returns = compute_gae(buffer, last_value.squeeze(-1))
        losses = update_model(model, optimizer, criterion, buffer, advantages, returns)
        scheduler.step()  # 1更新ごとに LR を1段下げる

        # 学習の損失をログに
        writer.add_scalar("loss/actor", losses["actor_loss"], steps)
        writer.add_scalar("loss/critic", losses["critic_loss"], steps)
        writer.add_scalar("loss/entropy", losses["entropy"], steps)
        if recent_wins:
            writer.add_scalar("episode/win_rate_p1", np.mean(recent_wins), steps)

    pbar.close()
    save_checkpoint(save_dir / f"ckpt_{steps}.pt", model, optimizer, scheduler, steps)

    envs.close()
    writer.close()


if __name__ == "__main__":
    train()
