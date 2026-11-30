import argparse
import time
from pathlib import Path
import numpy as np
import torch

from standalone.network import IMUPoserInference
from standalone.rotations import r6d_to_rotation_matrix


def mask_to_iphone_airpods(imu: np.ndarray, pocket: str = "right") -> np.ndarray:
    """Keep only head (slot 4) and one pocket (slot 2=left, 3=right); zero all others."""
    masked = imu.copy()
    keep = {4, 3 if pocket == "right" else 2}
    for slot in range(5):
        if slot not in keep:
            masked[:, slot * 3 : (slot + 1) * 3] = 0.0          # accel
            masked[:, 15 + slot * 9 : 15 + (slot + 1) * 9] = 0.0  # orientation
    return masked


def mean_angle_error_deg(pred_6d: torch.Tensor, ref_6d: torch.Tensor) -> float:
    r_pred = r6d_to_rotation_matrix(pred_6d).reshape(-1, 24, 3, 3)
    r_ref = r6d_to_rotation_matrix(ref_6d).reshape(-1, 24, 3, 3)
    rel = r_pred.transpose(-1, -2) @ r_ref
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta)).mean().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="examples/synthetic_imu.npz")
    parser.add_argument("--checkpoint", default="checkpoints/imuposer_global_best.ckpt")
    parser.add_argument("--two-sensor", action="store_true", help="Simulate iPhone + AirPods only")
    args = parser.parse_args()

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = IMUPoserInference()
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()

    imu = np.load(args.input)["imu"].astype(np.float32)  # [T, 60]
    if args.two_sensor:
        imu = mask_to_iphone_airpods(imu)
    T = imu.shape[0]
    x_full = torch.from_numpy(imu).unsqueeze(0)
    ref_pose = model(x_full, torch.tensor([T]))[0]  # [T, 144]

    print(f"Input: {args.input} ({T} frames @ 25 FPS) | 2-sensor mode: {args.two_sensor}\n")
    print(f"{'Window':>8} | {'Lookahead':>10} | {'Latency (ms)':>12} | {'CPU ms/step':>11} | {'Drift vs Full (°)':>17}")
    print("-" * 70)

    # Evaluate causal/short-lookahead sliding windows on the middle frames
    eval_start, eval_end = min(30, T // 4), max(T - 25, T // 2)
    for win_len in (25, 50, 75, 125):
        for lookahead in (0, 2, 5, 10, 15, 25):
            if lookahead >= win_len:
                continue
            preds = []
            t0 = time.perf_counter()
            for t in range(eval_start, eval_end):
                end = min(T, t + lookahead + 1)
                start = max(0, end - win_len)
                chunk = x_full[:, start:end, :]
                out = model(chunk, torch.tensor([chunk.shape[1]]))[0]
                preds.append(out[t - start])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, (eval_end - eval_start))
            preds = torch.stack(preds, dim=0)
            drift_deg = mean_angle_error_deg(preds, ref_pose[eval_start:eval_end])
            print(f"{win_len:>8} | {lookahead:>4} frms | {lookahead * 40:>10} ms | {elapsed_ms:>9.2f} ms | {drift_deg:>16.3f}°")


if __name__ == "__main__":
    main()
