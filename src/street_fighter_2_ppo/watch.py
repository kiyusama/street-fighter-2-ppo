import time
from pathlib import Path

import stable_retro
import torch
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from torch.distributions import Categorical

from street_fighter_2_ppo.model import ActorCriticCNN
from street_fighter_2_ppo.wrappers import ACTIONS, SF2DiscreteActions, SF2RewardWrapper, SF2TwoPlayerView

GAME = "StreetFighterIISpecialChampionEdition-Genesis-v0"
SELF_PLAY = False  # Trueなら自己対戦
STATE = str(Path("states/RyuVsRyu2P.state" if SELF_PLAY else "states/RyuVsRyu.state").resolve())
WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4
NUM_PLAYERS = 2

SEED = 123
FRAME_SKIP = 4
EPISODES = 100
FPS = 60.0
STEP_DURATION = FRAME_SKIP / FPS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():

    env = stable_retro.make(
        GAME,
        state=STATE,
        use_restricted_actions=stable_retro.Actions.ALL,
        players=NUM_PLAYERS,
        # render_mode="rgb_array",
        render_mode="human",
    )

    # 録画する場合
    # env = RecordVideo(env, "recordings", fps=int(FPS))

    env = SF2DiscreteActions(env)
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = SF2RewardWrapper(env)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    env = SF2TwoPlayerView(env)
    return env


def watch():
    env = make_env()
    act_dim = len(ACTIONS)

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    ckpt_path = Path("models/model_elite.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    model.eval()

    for _ in range(EPISODES):
        obs, _ = env.reset(seed=SEED)
        done = False
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0

            with torch.no_grad():
                logits, _ = model(obs_tensor)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            if not SELF_PLAY:
                actions[1] = 0  # 2PはCPUなので何もしない

            obs, _, terminated, truncated, _ = env.step(actions.tolist())
            done = terminated or truncated

            time.sleep(STEP_DURATION)

    env.close()


if __name__ == "__main__":
    watch()
