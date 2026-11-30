from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

from standalone.network import IMUPoserInference


class IMUPoserCoreMLWrapper(nn.Module):
    def __init__(self, base_model: IMUPoserInference):
        super().__init__()
        self.rnn_block = base_model.dip_model

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.rnn_block.linear1(imu))
        x, _ = self.rnn_block.rnn(x)
        return self.rnn_block.linear2(x)


def main():
    ckpt_path = Path("checkpoints/imuposer_global_best.ckpt")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    base_model = IMUPoserInference()
    base_model.load_state_dict(saved["state_dict"], strict=True)
    base_model.eval()

    wrapper = IMUPoserCoreMLWrapper(base_model).eval()

    sample = np.load("examples/synthetic_imu.npz")["imu"]
    x = torch.from_numpy(sample).float().unsqueeze(0)
    lens = torch.tensor([x.shape[1]], dtype=torch.long)

    with torch.no_grad():
        orig_out = base_model(x, lens)
        wrap_out = wrapper(x)
        max_diff = (orig_out - wrap_out).abs().max().item()
        print(f"Max diff between original and wrapper: {max_diff:.2e}")
        assert max_diff < 1e-5, "Wrapper output does not match original model!"

    traced = torch.jit.trace(wrapper, x)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="imu", shape=(1, 125, 60), dtype=np.float32)],
        outputs=[ct.TensorType(name="pose", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS16,
    )

    out_path = Path("outputs/IMUPoser.mlpackage")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    print(f"Saved Core ML model to {out_path}")


if __name__ == "__main__":
    main()
