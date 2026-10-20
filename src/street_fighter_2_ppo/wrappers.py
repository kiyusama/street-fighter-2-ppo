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


class SF2DiscreteActions(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        self._actions = np.zeros((len(ACTIONS), len(buttons)), dtype=np.int8)
        for i, combo in enumerate(ACTIONS):
            for button in combo:
                self._actions[i, buttons.index(button)] = 1
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def action(self, action):
        return self._actions[action].copy()


class SF2RewardWrapper(gym.Wrapper):
    def reset(self, seed=None, options=None):
        self.prev = {"health": MAX_HEALTH, "enemy_health": MAX_HEALTH, "matches_won": 0, "enemy_matches_won": 0}
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        dealt = self.prev["enemy_health"] - info["enemy_health"]
        taken = self.prev["health"] - info["health"]
        reward = (ATTACK_WEIGHT * dealt - taken) / MAX_HEALTH
        reward -= TIME_PENALTY

        # 取得ラウンド数が増えたらラウンド終了(KO or 時間切れ)
        win = info["matches_won"] > self.prev["matches_won"]
        lose = info["enemy_matches_won"] > self.prev["enemy_matches_won"]
        # 勝利なら追加報酬
        if win or lose:
            if win:
                timeout = info["enemy_health"] > 0
                reward += TIMEOUT_WIN_REWARD if timeout else 1.0
            else:
                reward -= 1.0
            info["win"] = win
            terminated = True

        self.prev = info
        return obs, reward, terminated, truncated, info
