"""Print the PyTorch CUDA environment."""

from __future__ import annotations

import torch


def main() -> None:
    print(f"torch={torch.__version__}")
    print(f"cuda_build={torch.version.cuda}")
    print(f"available={torch.cuda.is_available()}")
    print(f"devices={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            print(f"device[{index}]={torch.cuda.get_device_name(index)}")
            print(f"capability[{index}]={torch.cuda.get_device_capability(index)}")
        print(f"cudnn={torch.backends.cudnn.version()}")
        tensor = torch.randn(2, device="cuda")
        print(f"smoke={tensor.device}")


if __name__ == "__main__":
    main()
