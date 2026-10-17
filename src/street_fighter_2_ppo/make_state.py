import gzip

import stable_retro
from stable_retro.examples.interactive import Interactive
from stable_retro.examples.retro_interactive import RetroInteractive

GAME = "StreetFighterIISpecialChampionEdition-Genesis-v0"
SAVE_PATH = "states/new.state"


# キーボードで操作,ウィンドウを閉じた時点のstateを保存
class StateMaker(RetroInteractive):
    def __init__(self):
        env = stable_retro.make(
            GAME,
            state=stable_retro.State.NONE,
            use_restricted_actions=stable_retro.Actions.ALL,
            render_mode="rgb_array",
        )
        self._buttons = env.buttons
        Interactive.__init__(self, env=env, sync=False, tps=60, aspect_ratio=4 / 3)

    def _on_close(self):
        with gzip.open(SAVE_PATH, "wb") as f:
            f.write(self._env.em.get_state())
        print(f"saved: {SAVE_PATH}")
        super()._on_close()


if __name__ == "__main__":
    StateMaker().run()
