#!/usr/bin/env python3
"""既存チェックポイントを現在の行動数に変換し、ε を指定値にリセットする。

使い方 (リポジトリ直下で):
    .venv/bin/python scripts/convert_checkpoint.py 4-4 8-1 8-4 --epsilon 0.25

- 各ステージの最新チェックポイントを読み、最終層の行動数を現在の
  ACTION_LABELS に合わせて保存し直す（増えた行動は既存行の平均で初期化）。
- agent_step などのメタは引き継ぎ、epsilon だけ指定値に書き換える。
- 学習プロセスが止まっている状態で実行すること。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results" / "full_run"


def convert(stage: str, epsilon: float) -> Path:
    from mario_app.agent import MarioNet, load_weights
    from mario_app.checkpoint import build_meta, manual_path, save_checkpoint
    from mario_app.env import ACTION_LABELS
    from mario_app.hyperparams import Hyperparams

    stage_dir = RESULTS / stage
    cands = sorted(stage_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"{stage}: チェックポイントがありません")
    src = cands[-1]
    old_meta = {}
    meta_path = src.with_suffix(".json")
    if meta_path.is_file():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    net = MarioNet((4, 84, 84), len(ACTION_LABELS))
    load_weights(net, src, device="cpu")

    now = datetime.now()
    agent_step = int(old_meta.get("agent_step", 0))
    meta = build_meta(
        hp=Hyperparams(epsilon=epsilon),
        epsilon=epsilon,
        agent_step=agent_step,
        episode=int(old_meta.get("episode", 0)),
        updates=int(old_meta.get("updates", 0)),
        seed=int(old_meta.get("seed", 0)),
        stage=stage,
        device="cpu",
        source=f"converted from {src.name}: actions={len(ACTION_LABELS)}, epsilon reset",
        auto=False,
        saved_at=now,
    )
    dst = manual_path(stage_dir, agent_step, now)
    save_checkpoint(net, dst, meta)
    print(f"{stage}: {src.name} -> {dst.name} "
          f"(agent_step={agent_step}, epsilon {old_meta.get('epsilon')} -> {epsilon})")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--epsilon", type=float, default=0.25)
    args = ap.parse_args()
    for stage in args.stages:
        convert(stage, args.epsilon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
