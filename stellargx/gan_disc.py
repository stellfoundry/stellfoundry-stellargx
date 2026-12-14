"""Discriminators for the adversarial term of the generative decoder (stellargx/stoch_decoder.py --gan; -ae2 2026-11-06).

Two designs, both conditioned on the frame's bottleneck latent u by projection (Miyato & Koyama 2018) and both trained with
the relativistic-average GAN loss of jhtdb-gen pod_adv_decoder.py (Oommen et al., Nat. Commun. 2026):
  cnn  PatchDisc3D: the frame in real space (k_x, k_y -> x, y per (species, m, l) and theta; 2 x Nm x Nl channels on a
       theta x x x y grid, periodic in x and y), scaled by the real frame's overall RMS (one number per frame, shared by its
       fakes: the moments keep their natural sizes, so the energetic low moments dominate as in the physics; --d-norm channel
       scales each channel by the real frame's RMS of that channel instead, which makes the near-empty high moments, which even
       the AE's own decoder gets 7-24x wrong, an easy cue), 4 stride-2 stages with spectral norm, per-patch logits (jhtdb-gen
       PatchDisc in 3-D).
  vit  TokenDisc (StyleGAN-T, Sauer et al. 2023, on a frozen ViT): the frozen AE encoder's tokens after spatial-encoder blocks
       --vit-layers (patch_embed -> + spatial_pos -> blocks, the first lines of StellarFormer.encode), one small spectral-norm
       MLP head per block, per-token logits.
Both return per-patch / per-token logits (B, P); ragan_losses averages them per sample.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as sn


def ragan_losses(d_real, d_fake):
    """Relativistic average GAN from per-patch logits (B_r, P), (B_f, P) -> (loss_D, loss_G); B_r and B_f may differ."""
    r, f = d_real.mean(dim=1), d_fake.mean(dim=1)
    bce = F.binary_cross_entropy_with_logits
    ld = bce(r - f.mean(), torch.ones_like(r)) + bce(f - r.mean(), torch.zeros_like(f))
    lg = bce(r - f.mean(), torch.zeros_like(r)) + bce(f - r.mean(), torch.ones_like(f))
    return ld, lg


def real_space(G):
    """G (B, Nsp, Nm, Nl, th, kx sorted, ky, 2) -> real fields (B, Nsp Nm Nl, th, x = Nkx, y = 2 (Nky - 1)): k_x ifftshifted to FFT
    order (stat_losses.physics_of does the same), inverse FFT over k_x and inverse real FFT over the half spectrum in k_y (orthonormal)."""
    B, Nsp, Nm, Nl, th, nkx, nky, _ = G.shape
    c = torch.complex(G[..., 0].float(), G[..., 1].float())
    c = torch.fft.ifftshift(c, dim=-2)
    f = torch.fft.irfft2(c, s=(nkx, 2 * (nky - 1)), dim=(-2, -1), norm="ortho")
    return f.reshape(B, Nsp * Nm * Nl, th, nkx, 2 * (nky - 1))


def _pad(h, p):
    """Periodic in x, y (the last two axes), replicate in theta."""
    h = F.pad(h, (p, p, p, p, 0, 0), mode="circular")
    return F.pad(h, (0, 0, 0, 0, p, p), mode="replicate")


class PatchDisc3D(nn.Module):
    def __init__(self, in_ch, u_dim, ch=32):
        super().__init__()
        chans = [ch, 2 * ch, 4 * ch, 8 * ch, 8 * ch]
        self.inp = sn(nn.Conv3d(in_ch, ch, 3))
        self.down = nn.ModuleList([sn(nn.Conv3d(chans[i], chans[i + 1], 4, stride=2)) for i in range(4)])
        self.mid = sn(nn.Conv3d(chans[-1], chans[-1], 3))
        self.out = sn(nn.Conv3d(chans[-1], 1, 1))
        self.proj = sn(nn.Linear(u_dim, chans[-1]))

    def forward(self, x, u):
        h = F.leaky_relu(self.inp(_pad(x, 1)), 0.2)
        for c in self.down:
            h = F.leaky_relu(c(_pad(h, 1)), 0.2)
        h = F.leaky_relu(self.mid(_pad(h, 1)), 0.2)
        logit = self.out(h).flatten(1) + (h * self.proj(u)[:, :, None, None, None]).sum(1).flatten(1) / math.sqrt(h.shape[1])
        return logit  # (B, patches)


class CNNDisc(nn.Module):
    """--gan cnn: real-space patch discriminator; inputs scaled per channel by the real frame's RMS."""
    kind = "cnn"

    def __init__(self, n_ch, u_dim, ch=32, norm="frame"):
        super().__init__()
        self.net = PatchDisc3D(n_ch, u_dim, ch)
        self.norm = norm

    def prepare(self, model, G, geo):
        f = real_space(G)
        dims = (2, 3, 4) if self.norm == "channel" else (1, 2, 3, 4)
        return f, f.square().mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-8)

    def logits(self, feats, scale, u):
        return self.net(feats / scale, u)


def vit_tokens(model, G, layers):
    """Frozen AE encoder tokens after the spatial-encoder blocks `layers` (StellarFormer.encode up to the spatial encoder;
    T = 1): [(B, N, E)]."""
    enc = model.spatial_encoder
    if not hasattr(enc, "blocks"):
        raise SystemExit("--gan vit: the AE's spatial encoder has no .blocks (Swin release?); only the ViT StellarFormer is supported")
    B, Nsp, Nm, Nl, th, kx, ky, ri = G.shape
    x = G.permute(0, 1, 2, 3, 7, 4, 5, 6).reshape(B, model.channels, th, kx, ky)
    x = x + model.ml_channel_bias
    tokens = model.patch_embed(x)[0] + model.spatial_pos
    out, want = [], set(layers)
    for i, blk in enumerate(enc.blocks):
        tokens = blk(tokens)
        if i in want:
            out.append(tokens)
        if i >= max(layers):
            break
    return out


class TokenHead(nn.Module):
    def __init__(self, E, u_dim, hd=256):
        super().__init__()
        self.norm = nn.LayerNorm(E, elementwise_affine=False)
        self.l1, self.l2 = sn(nn.Linear(E, hd)), sn(nn.Linear(hd, hd))
        self.out, self.proj = sn(nn.Linear(hd, 1)), sn(nn.Linear(u_dim, hd))

    def forward(self, t, u):
        h = F.leaky_relu(self.l1(self.norm(t)), 0.2)
        h = F.leaky_relu(self.l2(h), 0.2)
        return self.out(h)[..., 0] + (h * self.proj(u)[:, None]).sum(-1) / math.sqrt(h.shape[-1])  # (B, N)


class ViTDisc(nn.Module):
    """--gan vit: heads on the frozen AE encoder's tokens (the encoder is not a parameter of this module)."""
    kind = "vit"

    def __init__(self, E, u_dim, layers=(0, 1, 3), hd=256):
        super().__init__()
        self.layers = tuple(int(i) for i in layers)
        self.heads = nn.ModuleList([TokenHead(E, u_dim, hd) for _ in self.layers])

    def prepare(self, model, G, geo):
        return vit_tokens(model, G, self.layers), None

    def logits(self, feats, scale, u):
        return torch.cat([h(t, u) for h, t in zip(self.heads, feats)], dim=1)


def make_disc(kind, model, ch=32, layers=(0, 1, 3), norm="frame"):
    u_dim = int(model.bottleneck.dim)
    if kind == "cnn":
        return CNNDisc(int(model.n_species * model.Nm * model.Nl), u_dim, ch, norm)
    if kind == "vit":
        return ViTDisc(int(model.spatial_pos.shape[-1]), u_dim, layers)
    raise ValueError(kind)
