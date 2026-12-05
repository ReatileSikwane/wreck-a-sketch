import torch
import torch.nn as nn

def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

class SketchCNN(nn.Module):
    def __init__(self, num_classes: int = 20):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),  # 28x28 -> 14x14
            conv_block(32, 64),  # 14x14 -> 7x7
            conv_block(64, 128),  # 7x7 -> 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    model = SketchCNN(num_classes=20)
    dummy = torch.randn(4, 1, 28, 28)
    out = model(dummy)
    n = count_parameters(model)
    print(f"output_shape: {tuple(out.shape)}")
    print(f"parameters: {n:,} (~{n * 4 / 1e6:.2f} MB as float32)")