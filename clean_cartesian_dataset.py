#!/usr/bin/env python3
import os
import json
import shutil
import argparse
from pathlib import Path

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, help='输入数据集目录')
    p.add_argument('--output', required=True, help='输出数据集目录')
    p.add_argument('--episodes', nargs='*', default=None,
                   help='只处理这些 episode 编号，例如 0003 0006 0014')
    p.add_argument('--gripper-index', type=int, default=7)
    p.add_argument('--binary-threshold', type=float, default=0.5)
    p.add_argument('--move-threshold', type=float, default=0.03,
                   help='起始裁剪：末端位置偏离起点超过多少米')
    p.add_argument('--lift-threshold', type=float, default=0.06,
                   help='结束裁剪：闭合后，z 相比闭合点抬升多少米')
    p.add_argument('--pre-pad', type=int, default=5)
    p.add_argument('--post-pad', type=int, default=8)
    p.add_argument('--min-frames', type=int, default=40)
    p.add_argument('--copy-untrimmed-on-fail', action='store_true')
    return p.parse_args()


def list_episodes(root: Path, specified_ids=None):
    eps = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if not d.name.startswith('episode_'):
            continue
        if specified_ids is not None:
            ep_id = d.name.split('_')[-1]
            if ep_id not in specified_ids:
                continue
        eps.append(d)
    return eps


def binarize_gripper(arr: np.ndarray, gripper_index: int, threshold: float):
    out = arr.copy()
    out[:, gripper_index] = np.where(out[:, gripper_index] >= threshold, 1.0, 0.0)
    return out


def find_trim_range(actions, move_threshold, lift_threshold, pre_pad, post_pad, min_frames):
    T = len(actions)
    pos = actions[:, :3]
    grip = actions[:, 7]

    start_pos = pos[0]
    disp = np.linalg.norm(pos - start_pos[None, :], axis=1)

    start_move = None
    idxs = np.where(disp >= move_threshold)[0]
    if len(idxs) > 0:
        start_move = int(idxs[0])

    close_idxs = np.where(grip >= 0.5)[0]
    close_idx = int(close_idxs[0]) if len(close_idxs) > 0 else None

    candidates = [x for x in [start_move, close_idx] if x is not None]
    if len(candidates) == 0:
        return None

    start_idx = max(0, min(candidates) - pre_pad)
    end_idx = T - 1

    if close_idx is not None:
        z0 = pos[close_idx, 2]
        lifted = np.where(pos[close_idx:, 2] >= z0 + lift_threshold)[0]
        if len(lifted) > 0:
            end_idx = min(T - 1, close_idx + int(lifted[0]) + post_pad)

    if end_idx - start_idx + 1 < min_frames:
        end_idx = min(T - 1, start_idx + min_frames - 1)

    if end_idx <= start_idx:
        return None

    return start_idx, end_idx


def load_video_frames(video_path: Path):
    if not HAS_CV2 or not video_path.exists():
        return None, None, None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, None, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    ok, frame = cap.read()
    while ok:
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    if len(frames) == 0:
        return None, None, None
    h, w = frames[0].shape[:2]
    return frames, fps, (w, h)


def save_video_frames(video_path: Path, frames, fps, size):
    if not HAS_CV2 or frames is None or len(frames) == 0:
        return
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for fr in frames:
        writer.write(fr)
    writer.release()


def process_episode(ep_dir: Path, out_dir: Path, args):
    actions_p = ep_dir / 'actions.npy'
    states_p = ep_dir / 'states.npy'
    joints_p = ep_dir / 'joint_positions.npy'
    meta_p = ep_dir / 'meta.json'

    if not actions_p.exists() or not states_p.exists():
        print(f'[跳过] {ep_dir.name}: 缺少 actions.npy/states.npy')
        return False

    actions = np.load(actions_p).astype(np.float32)
    states = np.load(states_p).astype(np.float32)
    joints = np.load(joints_p).astype(np.float32) if joints_p.exists() else None

    if len(actions) == 0 or actions.ndim != 2 or actions.shape[1] <= args.gripper_index:
        print(f'[跳过] {ep_dir.name}: actions 形状异常 {actions.shape}')
        return False

    actions2 = binarize_gripper(actions, args.gripper_index, args.binary_threshold)
    states2 = binarize_gripper(states, args.gripper_index, args.binary_threshold)

    trim = find_trim_range(
        actions2,
        move_threshold=args.move_threshold,
        lift_threshold=args.lift_threshold,
        pre_pad=args.pre_pad,
        post_pad=args.post_pad,
        min_frames=args.min_frames
    )

    if trim is None:
        if not args.copy_untrimmed_on_fail:
            print(f'[跳过] {ep_dir.name}: 自动裁剪失败')
            return False
        start_idx, end_idx = 0, len(actions2) - 1
        print(f'[保留整条] {ep_dir.name}: 自动裁剪失败，复制原始整条')
    else:
        start_idx, end_idx = trim

    actions_out = actions2[start_idx:end_idx+1]
    states_out = states2[start_idx:end_idx+1]
    joints_out = joints[start_idx:end_idx+1] if joints is not None else None

    if len(actions_out) < args.min_frames:
        print(f'[跳过] {ep_dir.name}: 裁剪后仅 {len(actions_out)} 帧')
        return False

    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / 'actions.npy', actions_out)
    np.save(out_dir / 'states.npy', states_out)
    if joints_out is not None:
        np.save(out_dir / 'joint_positions.npy', joints_out)

    meta = {}
    if meta_p.exists():
        with open(meta_p, 'r', encoding='utf-8') as f:
            meta = json.load(f)

    meta['num_steps'] = int(len(actions_out))
    meta['cleaning'] = {
        'binary_gripper': True,
        'binary_threshold': args.binary_threshold,
        'trim_range': [int(start_idx), int(end_idx)],
        'move_threshold': args.move_threshold,
        'lift_threshold': args.lift_threshold,
        'pre_pad': args.pre_pad,
        'post_pad': args.post_pad
    }

    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    for cam_name in ['camera_0.mp4', 'camera_1.mp4']:
        src_v = ep_dir / cam_name
        if src_v.exists():
            if HAS_CV2:
                frames, fps, size = load_video_frames(src_v)
                if frames is not None:
                    frames_out = frames[start_idx:end_idx+1]
                    save_video_frames(out_dir / cam_name, frames_out, fps or 10.0, size)
                else:
                    shutil.copy2(src_v, out_dir / cam_name)
            else:
                shutil.copy2(src_v, out_dir / cam_name)

    g_before = actions[:, 7]
    g_after = actions_out[:, 7]
    print(
        f'[完成] {ep_dir.name}: {len(actions)} -> {len(actions_out)} 帧, '
        f'gripper before [{g_before.min():.3f},{g_before.max():.3f}] '
        f'after [{g_after.min():.1f},{g_after.max():.1f}] '
        f'trim=({start_idx},{end_idx})'
    )
    return True


def main():
    args = parse_args()
    # fix argparse dashed name access
    if not hasattr(args, 'copy_untrimmed_on_fail'):
        setattr(args, 'copy_untrimmed_on_fail', False)

    in_root = Path(os.path.expanduser(args.input)).resolve()
    out_root = Path(os.path.expanduser(args.output)).resolve()

    if not in_root.exists():
        raise FileNotFoundError(f'输入目录不存在: {in_root}')

    specified = set(args.episodes) if args.episodes else None
    episodes = list_episodes(in_root, specified_ids=specified)

    print(f'输入目录: {in_root}')
    print(f'输出目录: {out_root}')
    print(f'待处理 episodes: {len(episodes)}')

    out_root.mkdir(parents=True, exist_ok=True)

    ok = 0
    for ep in episodes:
        out_ep = out_root / ep.name
        if out_ep.exists():
            shutil.rmtree(out_ep)
        success = process_episode(ep, out_ep, args)
        if success:
            ok += 1

    print(f'\n完成: {ok}/{len(episodes)} 条处理成功')
    print('建议先用输出目录训练一版，再看推理是否不再提前夹。')


if __name__ == '__main__':
    main()
