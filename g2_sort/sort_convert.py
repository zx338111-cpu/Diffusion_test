#!/usr/bin/env python3
"""
sort_convert.py — 数据格式转换（采集数据 → π0 可读格式）

输出结构：
  data/sort_lerobot/
  ├── dataset_info.json
  ├── meta_stats.json       均值/标准差，π0 推理时归一化用
  └── episodes/
      ├── 0000.npz          state(T,14)+gripper(T,1)+action_chunk(T,50,15)+images
      └── ...

用法：
  python3 sort_convert.py --input_dir ./data/sort --output_dir ./data/sort_lerobot
"""

import argparse
import json
import numpy as np
from pathlib import Path

ACTION_HORIZON = 50
IMAGE_SIZE     = 224


def load_ep(ep_dir: Path):
    need = ["states.npy", "actions.npy", "images_head.npy",
            "images_hand_l.npy", "images_hand_r.npy", "meta.json"]
    for f in need:
        if not (ep_dir / f).exists():
            print(f"  ⚠️  {ep_dir.name} 缺 {f}，跳过")
            return None
    return {
        "states":    np.load(ep_dir / "states.npy"),      # (T,14)
        "actions":   np.load(ep_dir / "actions.npy"),     # (T,15)
        "img_head":  np.load(ep_dir / "images_head.npy"),
        "img_l":     np.load(ep_dir / "images_hand_l.npy"),
        "img_r":     np.load(ep_dir / "images_hand_r.npy"),
        "meta":      json.load(open(ep_dir / "meta.json")),
    }


def make_chunks(arr: np.ndarray, H: int) -> np.ndarray:
    T, D = arr.shape
    out  = np.zeros((T, H, D), dtype=np.float32)
    for t in range(T):
        end = min(t + H, T)
        out[t, :end - t] = arr[t:end]
        if end < t + H:
            out[t, end - t:] = arr[-1]
    return out


def to_chw_float(imgs: np.ndarray) -> np.ndarray:
    """(T,H,W,3) uint8 → (T,3,H,W) float32 [0,1]"""
    return imgs.transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir",  default="./data/sort")
    ap.add_argument("--output_dir", default="./data/sort_lerobot")
    ap.add_argument("--horizon",    type=int, default=ACTION_HORIZON)
    args = ap.parse_args()

    out_eps = Path(args.output_dir) / "episodes"
    out_eps.mkdir(parents=True, exist_ok=True)

    eps = sorted(Path(args.input_dir).glob("episode_*/"))
    print(f"发现 {len(eps)} 个 episode")

    all_states, all_actions, lang_list = [], [], []
    valid = 0

    for ep_dir in eps:
        ep = load_ep(ep_dir)
        if ep is None:
            continue
        T = len(ep["states"])
        print(f"  {ep_dir.name}  {T}帧  '{ep['meta']['prompt']}'")

        chunks = make_chunks(ep["actions"], args.horizon)  # (T,H,15)

        np.savez_compressed(
            out_eps / f"{valid:04d}.npz",
            state        = ep["states"].astype(np.float32),   # (T,14)
            gripper      = ep["actions"][:, 14:15].astype(np.float32),  # (T,1)
            action_chunk = chunks.astype(np.float32),          # (T,H,15)
            image_head   = to_chw_float(ep["img_head"]),
            image_hand_l = to_chw_float(ep["img_l"]),
            image_hand_r = to_chw_float(ep["img_r"]),
            color        = np.array([ep["meta"]["color"]], dtype=object),
            bin_id       = np.array([ep["meta"]["bin"]],   dtype=object),
        )
        all_states.append(ep["states"])
        all_actions.append(ep["actions"])
        lang_list.append(ep["meta"]["prompt"])
        valid += 1

    if valid == 0:
        print("❌ 无有效 episode"); return

    # ── 归一化统计 ──
    sc = np.concatenate(all_states,  0)
    ac = np.concatenate(all_actions, 0)
    stats = {
        "state_mean":  sc.mean(0).tolist(),
        "state_std":   sc.std(0).clip(1e-6).tolist(),
        "action_mean": ac.mean(0).tolist(),
        "action_std":  ac.std(0).clip(1e-6).tolist(),
    }
    json.dump(stats, open(Path(args.output_dir)/"meta_stats.json","w"), indent=2)

    info = {
        "num_episodes":   valid,
        "total_frames":   sum(len(s) for s in all_states),
        "action_horizon": args.horizon,
        "state_dim":      14,
        "action_dim":     15,
        "image_size":     IMAGE_SIZE,
        "control_hz":     50,
        "prompts":        list(set(lang_list)),
    }
    json.dump(info, open(Path(args.output_dir)/"dataset_info.json","w"),
              indent=2, ensure_ascii=False)

    print(f"\n✅ 转换完成  {valid} 条 episode → {args.output_dir}")
    print(f"   下一步：运行 Fine-tuning（见 sort_train_config.py）")


if __name__ == "__main__":
    main()
