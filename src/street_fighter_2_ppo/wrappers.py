import gymnasium as gym
import numpy as np

MAX_HEALTH = 176
ATTACK_WEIGHT = 1.0  # 与ダメージの重み
TIME_PENALTY = 0.001  # 1フレームごとのペナルティ
TIMEOUT_WIN_REWARD = 0.0  # 時間切れ勝ちのボーナス

# エージェントが選べる行動
ACTIONS = [
    [],
    ["UP"],
    ["DOWN"],
    ["LEFT"],
    ["RIGHT"],
    ["UP", "LEFT"],
    ["UP", "RIGHT"],
    ["DOWN", "LEFT"],
    ["DOWN", "RIGHT"],
    ["X"],
    ["Y"],
    ["Z"],
    ["A"],
    ["B"],
    ["C"],
    ["DOWN", "X"],
    ["DOWN", "Y"],
    ["DOWN", "Z"],
    ["DOWN", "A"],
    ["DOWN", "B"],
    ["DOWN", "C"],
    ["LEFT", "X"],
    ["LEFT", "Y"],
    ["LEFT", "Z"],
    ["LEFT", "A"],
    ["LEFT", "B"],
    ["LEFT", "C"],
    ["RIGHT", "X"],
    ["RIGHT", "Y"],
    ["RIGHT", "Z"],
    ["RIGHT", "A"],
    ["RIGHT", "B"],
    ["RIGHT", "C"],
    ["DOWN", "LEFT", "X"],
    ["DOWN", "LEFT", "Y"],
    ["DOWN", "LEFT", "Z"],
    ["DOWN", "RIGHT", "X"],
    ["DOWN", "RIGHT", "Y"],
    ["DOWN", "RIGHT", "Z"],
]

NUM_PLAYERS = 2

# 左右を入れ替えた行動の番号
MIRROR_ACTION = []
for combo in ACTIONS:
    mirrored = []
    for button in combo:
        if button == "LEFT":
            mirrored.append("RIGHT")
        elif button == "RIGHT":
            mirrored.append("LEFT")
        else:
            mirrored.append(button)
    MIRROR_ACTION.append(ACTIONS.index(mirrored))


class SF2DiscreteActions(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        self._actions = np.zeros((len(ACTIONS), len(buttons)), dtype=np.int8)
        for i, combo in enumerate(ACTIONS):
            for button in combo:
                self._actions[i, buttons.index(button)] = 1
        self.action_space = gym.spaces.MultiDiscrete([len(ACTIONS), len(ACTIONS)])

    def action(self, action):
        p1_action, p2_action = action
        # 1Pのボタンと2Pのボタンを並べて1つの配列にする
        return np.concatenate([self._actions[p1_action], self._actions[p2_action]])


class SF2RewardWrapper(gym.Wrapper):
    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.prev = self.env.unwrapped.data.lookup_all()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        # 1Pから見た与ダメージと被ダメージ
        dealt = self.prev["enemy_health"] - info["enemy_health"]
        taken = self.prev["health"] - info["health"]
        # 取得ラウンド数が増えたらラウンド終了(KO or 時間切れ)
        p1_win = info["matches_won"] > self.prev["matches_won"]
        p2_win = info["enemy_matches_won"] > self.prev["enemy_matches_won"]

        # 2Pは1Pの逆
        p1_reward = self.player_reward(dealt, taken, p1_win, p2_win, info["enemy_health"])
        p2_reward = self.player_reward(taken, dealt, p2_win, p1_win, info["health"])

        if p1_win or p2_win:
            info["win"] = np.array([p1_win, p2_win])
            terminated = True

        self.prev = info
        reward = np.array([p1_reward, p2_reward], dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def player_reward(self, dealt, taken, win, lose, enemy_health):
        reward = (ATTACK_WEIGHT * dealt - taken) / MAX_HEALTH
        reward -= TIME_PENALTY
        # 勝利なら追加報酬
        if win:
            timeout = enemy_health > 0
            reward += TIMEOUT_WIN_REWARD if timeout else 1.0
        elif lose:
            reward -= 1.0
        return reward


# 1Pと同じように、2Pに自分が左側の視点で見せる
class SF2TwoPlayerView(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        shape = (NUM_PLAYERS,) + env.observation_space.shape
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.two_views(obs), info

    def step(self, action):
        p1_action, p2_action = action
        obs, reward, terminated, truncated, info = self.env.step([p1_action, MIRROR_ACTION[p2_action]])
        return self.two_views(obs), reward, terminated, truncated, info

    def two_views(self, obs):
        p1_view = obs
        p2_view = np.flip(obs, axis=-1)  # 左右反転
        return np.stack([p1_view, p2_view])
