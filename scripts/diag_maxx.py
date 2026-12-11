#!/usr/bin/env python3
"""未クリアステージの診断: 何回か再生して、どこまで進んでどこで死ぬかを見る。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPEAT = 12
MAX_FRAMES = 9_000
STUCK_FRAMES = 2_500


def play(net, stage, seed, eps):
    import numpy as np
    import torch

    from mario_app.env import ACTION_LABELS, grab_screen, make_env

    rng = np.random.default_rng(seed)
    env = make_env(stage)
    obs, _ = env.reset(seed=seed)
    action = 0
    max_x = 0.0
    last_improve = 0
    cleared = False
    end_reason = "max_frames"
    last_frame = None
    best_frame = None
    for i in range(MAX_FRAMES):
        if i - last_improve > STUCK_FRAMES:
            end_reason = "stuck"
            break
        if i % REPEAT == 0:
            if eps > 0 and rng.random() < eps:
                action = int(rng.integers(len(ACTION_LABELS)))
            else:
                x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    action = int(net(x, "online")[0].argmax().item())
        obs, _r, term, trunc, info = env.step(action)
        last_frame = grab_screen(env)
        x_now = float(info.get("x_pos", 0.0))
        if x_now > max_x:
            max_x = x_now
            last_improve = i
            best_frame = last_frame
        if info.get("flag_get"):
            cleared = True
            end_reason = "clear"
            break
        if term or trunc:
            end_reason = "dead" if term else "time_up"
            break
    env.close()
    return cleared, max_x, end_reason, last_frame, best_frame


def main():
    import torch

    torch.set_num_threads(2)
    from mario_app.agent import MarioNet, load_weights
    from mario_app.env import ACTION_LABELS

    out_dir = ROOT / "results" / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for stage in ["4-4", "8-1", "8-4"]:
        done = json.loads((ROOT / "results" / "full_run" / stage / "done.json").read_text())
        ckpt = done["checkpoint"]
        net = MarioNet((4, 84, 84), len(ACTION_LABELS))
        load_weights(net, ckpt, device="cpu")
        net.eval()
        rows = []
        best = (-1, None, None)
        for a in range(40):
            cleared, max_x, reason, last_frame, best_frame = play(net, stage, 7000 + a, 0.02)
            rows.append((round(max_x), reason, cleared))
            if max_x > best[0]:
                best = (max_x, last_frame, best_frame)
        xs = sorted(r[0] for r in rows)
        reasons = {}
        for _, r, _ in rows:
            reasons[r] = reasons.get(r, 0) + 1
        report[stage] = {
            "max_x_best": xs[-1],
            "max_x_median": xs[len(xs) // 2],
            "max_x_top5": xs[-5:],
            "end_reasons": reasons,
        }
        print(stage, json.dumps(report[stage]), flush=True)
        # 一番進んだ試行の最終画面を保存 (ffmpeg経由)
        if best[1] is not None:
            import subprocess

            import numpy as np

            fr = np.asarray(best[1], dtype=np.uint8)
            h, w, _ = fr.shape
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
                 str(out_dir / f"{stage}_death.png")],
                stdin=subprocess.PIPE)
            proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            proc.wait()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
