import gymnasium as gym

MAX_HEALTH = 176
ATTACK_WEIGHT = 3.0  # 与ダメージの重み


class SF2RewardWrapper(gym.Wrapper):
    def reset(self, seed=None, options=None):
        self.prev = {"health": MAX_HEALTH, "enemy_health": MAX_HEALTH, "matches_won": 0, "enemy_matches_won": 0}
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        dealt = self.prev["enemy_health"] - info["enemy_health"]
        taken = self.prev["health"] - info["health"]
        reward = (ATTACK_WEIGHT * dealt - taken) / MAX_HEALTH

        # 取得ラウンド数が増えたらラウンド終了(KO or 時間切れ)
        win = info["matches_won"] > self.prev["matches_won"]
        lose = info["enemy_matches_won"] > self.prev["enemy_matches_won"]
        # 勝利なら追加報酬
        if win or lose:
            reward += 1.0 if win else -1.0
            info["win"] = win
            terminated = True

        self.prev = info
        return obs, reward, terminated, truncated, info
