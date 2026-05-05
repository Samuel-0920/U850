# Optional vendored LeRobot

`scripts/eval_lerobot_policy_isaac.py` loads LeRobot by adding `third_party/lerobot/src` to `PYTHONPATH` when present.

**Recommended:** clone [LeRobot](https://github.com/huggingface/lerobot) **without** `pip install -e` inside your Isaac conda env (see script header — editable installs can break pinned Isaac packages).

```bash
cd /path/to/U850
git clone https://github.com/huggingface/lerobot.git third_party/lerobot
```

Alternatively use `LEROBOT_SRC` pointing at any checkout containing `src/lerobot` (see eval script).
