"""
model/lipnet_model.py
-----------------------
LipNet-style architecture for sentence-level lip reading:

    Input sequence (T, C, H, W)
        |
    3D CNN front-end (spatiotemporal feature extraction)
        |
    Flatten spatial dims -> per-timestep feature vector
        |
    Bidirectional LSTM (temporal modeling)
        |
    Linear -> per-timestep class scores (log-softmax)
        |
    CTC Decoder (handled outside the model, in inference/decoder.py)

The network outputs per-frame character probabilities; CTC loss during
training (and CTC/greedy/beam decoding during inference) turns that into
a variable-length predicted sentence without needing frame-level labels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from utils.logger import get_logger

logger = get_logger(__name__)


class Conv3DBlock(nn.Module):
    """A single 3D-conv + batchnorm + ReLU + 3D-maxpool block."""

    def __init__(self, in_channels, out_channels, pool_kernel=(1, 2, 2)):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(3, 5, 5), padding=(1, 2, 2)
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=pool_kernel, stride=pool_kernel)
        self.dropout = nn.Dropout3d(config.DROPOUT)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class LipNet(nn.Module):
    """
    End-to-end lip reading network.

    Input:  (B, T, C, H, W) — batch of frame sequences
    Output: (T, B, vocab_size) log-probabilities, ready for nn.CTCLoss
            (T-first layout is what CTCLoss expects)
    """

    def __init__(self,
                 vocab_size=config.VOCAB_SIZE,
                 cnn_channels=config.CNN_OUT_CHANNELS,
                 lstm_hidden=config.LSTM_HIDDEN_SIZE,
                 lstm_layers=config.LSTM_NUM_LAYERS,
                 dropout=config.DROPOUT):
        super().__init__()

        c1, c2, c3 = cnn_channels

        # 3D CNN front-end: input channels = 1 (grayscale)
        self.conv_block1 = Conv3DBlock(1, c1, pool_kernel=(1, 2, 2))
        self.conv_block2 = Conv3DBlock(c1, c2, pool_kernel=(1, 2, 2))
        self.conv_block3 = Conv3DBlock(c2, c3, pool_kernel=(1, 2, 2))

        # After 3 pools of (2,2) spatial stride on (50,100) input -> (50/8, 100/8) = (6, 12)
        feat_h = config.LIP_IMG_HEIGHT // 8
        feat_w = config.LIP_IMG_WIDTH // 8
        self.flatten_dim = c3 * feat_h * feat_w

        self.lstm = nn.LSTM(
            input_size=self.flatten_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.fc = nn.Linear(lstm_hidden * 2, vocab_size)  # *2 for bidirectional

        logger.info(
            f"LipNet initialized | flatten_dim={self.flatten_dim} | "
            f"lstm_hidden={lstm_hidden} | vocab_size={vocab_size}"
        )

    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) float tensor

        Returns:
            log_probs: (T, B, vocab_size) — log-softmax over vocab, T-major
                       (required layout for torch.nn.CTCLoss)
        """
        # Conv3d expects (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4)

        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        # x: (B, C, T, H', W') -> reshape to (B, T, C*H'*W')
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(b, t, c * h * w)

        x, _ = self.lstm(x)              # (B, T, hidden*2)
        x = self.fc(x)                   # (B, T, vocab_size)
        log_probs = F.log_softmax(x, dim=-1)

        # CTCLoss wants (T, B, vocab_size)
        log_probs = log_probs.permute(1, 0, 2)
        return log_probs

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(device=None):
    """Factory function: builds the model and moves it to the right device."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LipNet().to(device)
    logger.info(f"Model built on device='{device}' | trainable params={model.count_parameters():,}")
    return model, device
