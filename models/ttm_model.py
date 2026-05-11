import torch
import torch.nn as nn
import torch.fft


# =========================
# Patch Embedding
# =========================
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, d_model, patch_len):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(in_channels * patch_len, d_model)

    def forward(self, x):
        # x: [B, C, T]
        B, C, T = x.shape

        num_patches = T // self.patch_len
        x = x[:, :, :num_patches * self.patch_len]

        x = x.reshape(B, C, num_patches, self.patch_len)
        x = x.permute(0, 2, 1, 3)  # [B, num_patches, C, patch_len]
        x = x.reshape(B, num_patches, C * self.patch_len)

        return self.proj(x)


# =========================
# Mixer Block
# =========================
class MixerBlock(nn.Module):
    def __init__(self, num_patches, d_model, hidden_dim):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_patches)
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        # Token Mixing
        y = self.norm1(x)
        y = y.permute(0, 2, 1)
        y = self.token_mlp(y)
        y = y.permute(0, 2, 1)
        x = x + y

        # Channel Mixing
        y = self.norm2(x)
        y = self.channel_mlp(y)
        x = x + y

        return x


# =========================
# TinyTTM Model (WITH FFT)
# =========================
class TinyTTM(nn.Module):
    def __init__(
        self,
        num_channels,
        seq_len=96,
        forecast_len=24,
        patch_len=16,
        d_model=64,
        num_layers=4,
        hidden_dim=128
    ):
        super().__init__()

        self.seq_len = seq_len
        self.forecast_len = forecast_len
        self.patch_len = patch_len

        self.num_patches = seq_len // patch_len

        self.patch_embed = PatchEmbedding(
            in_channels=num_channels,
            d_model=d_model,
            patch_len=patch_len
        )

        self.mixer_blocks = nn.ModuleList([
            MixerBlock(self.num_patches, d_model, hidden_dim)
            for _ in range(num_layers)
        ])

        self.head = nn.Linear(d_model, forecast_len * num_channels)

    def forward(self, x):
        # x: [B, C, T]

        # =========================
        # 🔥 FFT Enhancement
        # =========================
        freq = torch.fft.rfft(x, dim=2).real
        freq = torch.nn.functional.pad(freq, (0, x.shape[2] - freq.shape[2]))
        x = x + freq

        # =========================
        # Patch + Mixer
        # =========================
        x = self.patch_embed(x)

        for layer in self.mixer_blocks:
            x = layer(x)

        # Global pooling
        x = x.mean(dim=1)

        # Prediction head
        x = self.head(x)

        B = x.shape[0]
        x = x.reshape(B, -1, self.forecast_len)

        return x