import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from stagcn import TATT_1, unit_gcn, st_conv_block, output_layer
from sca_mathematical_framework import SCAMathematicalFramework


class DWTModule(nn.Module):
    """
    Discrete Wavelet Transform (Haar) over the temporal dimension.

    - Performs multi-level 1D DWT with fixed Haar filters (non-trainable)
    - Summarizes each band by mean absolute coefficient (band energy)
    - Returns band energies per node as features

    Input:  x [B, C, T, N]
    Output: features [B, (levels+1), N]  (A_L, D_L, ..., D_1)
    """
    def __init__(self, num_timesteps: int = 12, levels: int = 2):
        super(DWTModule, self).__init__()
        self.num_timesteps = num_timesteps
        self.levels = levels

        # Haar wavelet filters (low-pass and high-pass)
        sqrt2_inv = 1.0 / math.sqrt(2.0)
        lp = torch.tensor([sqrt2_inv, sqrt2_inv], dtype=torch.float32).view(1, 1, 2)
        hp = torch.tensor([sqrt2_inv, -sqrt2_inv], dtype=torch.float32).view(1, 1, 2)

        self.register_buffer('low_filter', lp)
        self.register_buffer('high_filter', hp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, N]
        batch_size, num_features, num_timesteps, num_nodes = x.shape

        # Reshape to [B*C*N, 1, T] to convolve over time
        x_reshaped = x.permute(0, 1, 3, 2).contiguous().view(-1, 1, num_timesteps)

        approx = x_reshaped
        band_energies = []  # collect detail energies per level (D_L ... D_1)

        for _ in range(self.levels):
            # Convolve + downsample via stride=2
            a = F.conv1d(approx, self.low_filter, stride=2)
            d = F.conv1d(approx, self.high_filter, stride=2)

            # Mean absolute coefficient as band energy
            d_energy = d.abs().mean(dim=-1, keepdim=True)  # [B*C*N, 1, 1]
            band_energies.append(d_energy)

            approx = a

        # Final approximation band energy
        a_energy = approx.abs().mean(dim=-1, keepdim=True)

        # Order bands: [A_L, D_L, ..., D_1]
        bands = [a_energy] + band_energies
        bands_tensor = torch.cat(bands, dim=1)  # [B*C*N, L+1, 1]
        bands_tensor = bands_tensor.squeeze(-1)  # [B*C*N, L+1]

        # Reshape back to [B, C, N, L+1] and average across feature channel C
        bands_tensor = bands_tensor.view(batch_size, num_features, num_nodes, self.levels + 1)
        bands_tensor = bands_tensor.mean(dim=1)  # [B, N, L+1]

        # Return as [B, N, (levels+1)]
        return bands_tensor


class STAGCN_DWT(nn.Module):
    """
    STAGCN enhanced with DWT (wavelet) time features and adaptive spatial graph.

    - Uses `unit_gcn` to build adaptive adjacency (spatial)
    - Extracts multi-scale temporal features via DWTModule (time)
    - Projects wavelet band energies to 32 channels and concatenates with temporal attention output
    """
    def __init__(self, ks, kt, bs, T, n, p, out, num_features, adj, n_days, use_wavelet: bool = True, levels: int = 2):
        super(STAGCN_DWT, self).__init__()
        self.ks = ks
        self.n = n
        self.adj = adj
        self.use_wavelet = use_wavelet

        # Wavelet feature module
        if use_wavelet:
            self.dwt_module = DWTModule(num_timesteps=T, levels=levels)
            self.wavelet_projection = nn.Linear(levels + 1, 32)
            self.wavelet_bn = nn.BatchNorm1d(n)

        # Original STAGCN components
        self.TATT_1 = TATT_1(c_in=1, num_nodes=n, tem_size=12)
        self.adaptivegcn = unit_gcn(in_channels=1, out_channels=64, A=adj, days=50, dims=12, num_nodes=n)

        # Modify first st_conv block to accept wavelet features if enabled
        if use_wavelet:
            bs_modified = [[bs[0][0] + 32, bs[0][1], bs[0][2]], bs[1]]
            self.st_conv1 = st_conv_block(ks, kt, n, bs_modified[0], p)
        else:
            self.st_conv1 = st_conv_block(ks, kt, n, bs[0], p)

        self.st_conv2 = st_conv_block(ks, kt, n, bs[1], p)
        self.output = output_layer(bs[1][2], kt, n, T, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use first feature channel for temporal attention
        x_primary = x[:, [0]]  # [B, 1, T, N]
        # If only one feature is available, reuse it for graph construction
        x_graph = x[:, [1]] if x.shape[1] > 1 else x_primary

        x_1 = self.TATT_1(x_primary)  # [B, 1, T, N]

        # Adaptive graph construction
        Las = self.adaptivegcn(x_graph)

        # Wavelet feature extraction and fusion
        if self.use_wavelet:
            wavelet_features = self.dwt_module(x[:, [0]])  # [B, N, L+1]

            # Project to 32 channels and add batch norm (apply along last dim L+1)
            wavelet_features = self.wavelet_projection(wavelet_features)  # [B, N, 32]
            wavelet_features = self.wavelet_bn(wavelet_features)
            wavelet_features = F.relu(wavelet_features)
            wavelet_features = wavelet_features.permute(0, 2, 1).unsqueeze(2)  # [B, 32, 1, N]

            # Expand in time and concatenate with temporal attention output
            wavelet_features = wavelet_features.expand(-1, -1, x_1.shape[2], -1)  # [B, 32, T, N]
            x_1 = torch.cat([x_1, wavelet_features], dim=1)  # [B, 1+32, T, N]

        # Spatio-temporal convolution blocks
        x_st1 = self.st_conv1(x_1, Las)
        x_st2 = self.st_conv2(x_st1, Las)
        return self.output(x_st2)



class WaveletScaleAttention(nn.Module):
    """
    Attention over wavelet scales (bands).
    Takes per-node band features [B, N, L] and produces reweighted features of same shape.
    """
    def __init__(self, num_bands: int):
        super(WaveletScaleAttention, self).__init__()
        self.attn_linear = nn.Linear(num_bands, num_bands)

    def forward(self, wavelet_feats: torch.Tensor) -> torch.Tensor:
        # wavelet_feats: [B, N, L]
        scores = self.attn_linear(wavelet_feats)  # [B, N, L]
        weights = torch.softmax(scores, dim=-1)   # [B, N, L]
        return wavelet_feats * weights            # [B, N, L]


class STAGCN_DWT_ATT(nn.Module):
    """
    STAGCN with Adaptive Spatial Graph and Wavelet Temporal (Scale) Attention.
    """
    def __init__(self, ks, kt, bs, T, n, p, out, num_features, adj, n_days, use_wavelet: bool = True, levels: int = 2):
        super(STAGCN_DWT_ATT, self).__init__()
        self.ks = ks
        self.n = n
        self.adj = adj
        self.use_wavelet = use_wavelet

        num_bands = levels + 1

        if use_wavelet:
            self.dwt_module = DWTModule(num_timesteps=T, levels=levels)
            self.scale_attn = WaveletScaleAttention(num_bands=num_bands)
            self.wavelet_projection = nn.Linear(num_bands, 32)
            self.wavelet_bn = nn.BatchNorm1d(n)

        self.TATT_1 = TATT_1(c_in=1, num_nodes=n, tem_size=12)
        self.adaptivegcn = unit_gcn(in_channels=1, out_channels=64, A=adj, days=50, dims=12, num_nodes=n)

        if use_wavelet:
            bs_modified = [[bs[0][0] + 32, bs[0][1], bs[0][2]], bs[1]]
            self.st_conv1 = st_conv_block(ks, kt, n, bs_modified[0], p)
        else:
            self.st_conv1 = st_conv_block(ks, kt, n, bs[0], p)

        self.st_conv2 = st_conv_block(ks, kt, n, bs[1], p)
        self.output = output_layer(bs[1][2], kt, n, T, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_primary = x[:, [0]]
        x_graph = x[:, [1]] if x.shape[1] > 1 else x_primary

        x_1 = self.TATT_1(x_primary)  # [B, 1, T, N]
        Las = self.adaptivegcn(x_graph)

        if self.use_wavelet:
            wav = self.dwt_module(x[:, [0]])           # [B, N, L]
            wav_att = self.scale_attn(wav)              # [B, N, L]
            wav_proj = self.wavelet_projection(wav_att) # [B, N, 32]
            wav_proj = self.wavelet_bn(wav_proj)
            wav_proj = F.relu(wav_proj)
            wav_proj = wav_proj.permute(0, 2, 1).unsqueeze(2)  # [B, 32, 1, N]
            wav_proj = wav_proj.expand(-1, -1, x_1.shape[2], -1)  # [B, 32, T, N]
            x_1 = torch.cat([x_1, wav_proj], dim=1)

        x_st1 = self.st_conv1(x_1, Las)
        x_st2 = self.st_conv2(x_st1, Las)
        return self.output(x_st2)


class STAGCN_DWT_ATT_SCA(nn.Module):
    """
    STAGCN with Adaptive Spatial Graph, Wavelet Temporal (Scale) Attention,
    and Scale-Conditioned Adaptive adjacency (SCA).

    Memory-conscious design:
    - Shared st_conv1 across scales
    - Process scales sequentially; fuse with scale attention weights
    - Blend base adaptive adjacency with per-scale adjacency
    """
    def __init__(self, ks, kt, bs, T, n, p, out, num_features, adj, n_days,
                 use_wavelet: bool = True, levels: int = 2,
                 scale_embed_dim: int = 16, blend_alpha: float = 0.5,
                 enable_math_verification: bool = False,
                 convex_alpha: float = 0.0,
                 adaptive_scale: bool = True):
        super(STAGCN_DWT_ATT_SCA, self).__init__()
        self.ks = ks
        self.n = n
        self.adj = adj
        self.use_wavelet = use_wavelet
        self.num_bands = levels + 1
        self.blend_alpha = blend_alpha
        self.enable_math_verification = enable_math_verification
        # Convex neighbor update strength α; 0.0 means no smoothing.
        self.convex_alpha = float(convex_alpha)
        # Whether to use learnable global fusion weights over wavelet scales.
        self.adaptive_scale = bool(adaptive_scale)

        if use_wavelet:
            self.dwt_module = DWTModule(num_timesteps=T, levels=levels)
            self.scale_attn = WaveletScaleAttention(num_bands=self.num_bands)
            self.wavelet_projection = nn.Linear(self.num_bands, 32)
            self.wavelet_bn = nn.BatchNorm1d(n)

            # Per-scale adjacency builders (shared across scales)
            self.scale_embed = nn.Linear(1, scale_embed_dim)
            self.scale_q = nn.Linear(scale_embed_dim, scale_embed_dim)
            self.scale_k = nn.Linear(scale_embed_dim, scale_embed_dim)
            # Learnable global logits for adaptive multi-scale fusion (one per band)
            if self.adaptive_scale:
                self.scale_logits = nn.Parameter(torch.zeros(self.num_bands, dtype=torch.float32))

        # Temporal attention and base adaptive graph
        self.TATT_1 = TATT_1(c_in=1, num_nodes=n, tem_size=12)
        self.adaptivegcn = unit_gcn(in_channels=1, out_channels=64, A=adj, days=50, dims=12, num_nodes=n)

        # Shared st_conv1 to limit params/memory; accepts extra 32 channels when wavelet is used
        if use_wavelet:
            bs_modified = [[bs[0][0] + 32, bs[0][1], bs[0][2]], bs[1]]
            self.st_conv1_shared = st_conv_block(ks, kt, n, bs_modified[0], p)
        else:
            self.st_conv1_shared = st_conv_block(ks, kt, n, bs[0], p)

        self.st_conv2 = st_conv_block(ks, kt, n, bs[1], p)
        self.output = output_layer(bs[1][2], kt, n, T, out)
        
        # Mathematical framework for verification (Section 3.1-3.3)
        # Will be initialized after model is moved to device
        self.enable_math_verification = enable_math_verification
        self._math_framework_initialized = False

        # Store a normalized adjacency for the convex neighbor update.
        # We assume `adj` has been pre-normalized in the data pipeline.
        # Shape: [N, N]
        self.register_buffer("A_norm", torch.as_tensor(adj, dtype=torch.float32))

    def convex_update(self, H: torch.Tensor) -> torch.Tensor:
        """
        Apply a single convex neighbor update:

            H_new = (H + α * A_norm @ H) / (1 + α)

        H: [B, N, D]
        A_norm: [N, N]
        """
        if self.convex_alpha <= 0.0:
            return H

        A = self.A_norm.to(H.device)  # [N, N]
        AH = torch.einsum("ij,bjd->bid", A, H)  # [B, N, D]
        return (H + self.convex_alpha * AH) / (1.0 + self.convex_alpha)

    def build_scale_adj(self, band_values: torch.Tensor) -> torch.Tensor:
        """
        band_values: [B, N] per-scale wavelet band (after attention)
        returns A_s: [B, N, N]
        """
        # Node embedding per scale
        E = F.relu(self.scale_embed(band_values.unsqueeze(-1)))  # [B, N, d]
        Q = self.scale_q(E)
        K = self.scale_k(E)
        # Similarity and row-wise softmax
        sim = torch.matmul(Q, K.transpose(-1, -2))  # [B, N, N]
        A_s = torch.softmax(F.relu(sim), dim=-2)
        return A_s

    def forward(self, x: torch.Tensor, return_scales: bool = False):
        # Use first feature for temporal attention; reuse it for graph construction
        x_primary = x[:, [0]]
        x_graph = x[:, [1]] if x.shape[1] > 1 else x_primary

        # Temporal attention branch
        x_1 = self.TATT_1(x_primary)  # [B, 1, T, N]

        # Base adaptive adjacency from time-domain feature channel
        Las_base = self.adaptivegcn(x_graph)  # [B, N, N]

        # Wavelet features and scale attention
        if self.use_wavelet:
            wav = self.dwt_module(x[:, [0]])                # [B, N, L]
            scores = self.scale_attn.attn_linear(wav)       # [B, N, L]
            weights = torch.softmax(scores, dim=-1)         # [B, N, L]
            wav_att = wav * weights                         # [B, N, L]

            # Mathematical Framework: Initialize and update probability measures μ_s (Section 3.1)
            if self.enable_math_verification and not self._math_framework_initialized:
                device = x.device
                self.math_framework = SCAMathematicalFramework(
                    num_nodes=self.n,
                    num_scales=self.num_bands,
                    device=device,
                    enable_verification=True
                ).to(device)
                self._math_framework_initialized = True
            
            if self.enable_math_verification and self._math_framework_initialized:
                self.math_framework.update_measures(wav_att)

            # Project wavelet features to channels and fuse with temporal attention output
            wav_proj = self.wavelet_projection(wav_att)      # [B, N, 32]
            wav_proj = self.wavelet_bn(wav_proj)
            wav_proj = F.relu(wav_proj)
            wav_proj = wav_proj.permute(0, 2, 1).unsqueeze(2)  # [B, 32, 1, N]
            wav_proj = wav_proj.expand(-1, -1, x_1.shape[2], -1)  # [B, 32, T, N]
            x_1 = torch.cat([x_1, wav_proj], dim=1)              # [B, 1+32, T, N]

            # Sequential per-scale processing with shared st_conv1 and fusion.
            # Collect per-scale outputs for optional adaptive multi-scale fusion
            # and for potential scale-consistency loss.
            x_fused = None  # legacy node-wise attention fusion
            per_scale_outputs = []  # list of [B, C, T, N]
            A_sequence = []  # Store for convergence verification (Theorem 2)
            
            for s in range(self.num_bands):
                band_s = wav_att[..., s]  # [B, N]
                A_s = self.build_scale_adj(band_s)  # [B, N, N]
                
                # Blend with base adjacency (Section 3.4)
                # A_blend^(s) = α · A_base + (1-α) · A_s
                A_blend = self.blend_alpha * Las_base + (1.0 - self.blend_alpha) * A_s
                
                # Mathematical Framework: Verify Theorem 1 (Bounded Operator)
                if self.enable_math_verification and self._math_framework_initialized:
                    # Use first batch item for verification
                    A_s_verify = A_s[0].detach()  # [N, N]
                    verification_results = self.math_framework.verify_scale_adjacency(A_s_verify, scale=s)
                    # Store results (can be logged or used for regularization)
                    if not verification_results.get('bounded', True):
                        # Optional: Add regularization to enforce boundedness
                        pass
                
                # Store for convergence verification
                if self.enable_math_verification and self._math_framework_initialized:
                    A_sequence.append(A_s[0].detach())  # [N, N]

                x_st1_s = self.st_conv1_shared(x_1, A_blend)  # [B, C, T, N]
                per_scale_outputs.append(x_st1_s)

                # Legacy node-wise fusion using attention weights (for ablations
                # when adaptive_scale=False): x_fused = Σ_s w_s(v) · x_s(v)
                w_s = weights[..., s].unsqueeze(1).unsqueeze(1)  # [B, 1, 1, N]
                x_weighted = x_st1_s * w_s
                if x_fused is None:
                    x_fused = x_weighted
                else:
                    x_fused = x_fused + x_weighted

            # Mathematical Framework: Verify Theorem 2 (Convergence of Fusion)
            if self.enable_math_verification and self._math_framework_initialized and len(A_sequence) > 0:
                # Get weights: average over batch and nodes, then normalize
                weights_avg = weights.mean(dim=(0, 1)).detach()  # [L+1]
                weights_avg = weights_avg / weights_avg.sum()  # Ensure Σ w_s = 1
                
                convergence_results = self.math_framework.verify_fusion_convergence(
                    A_sequence, weights_avg
                )
                # Store results (can be logged)

            # Adaptive multi-scale temporal fusion:
            # If adaptive_scale=True, fuse per-scale outputs with learnable
            # global weights over scales. Otherwise, fall back to the
            # node-wise attention fusion (x_fused) used originally.
            if self.adaptive_scale:
                # per_scale_outputs: list of [B, C, T, N], length = num_bands
                logits = self.scale_logits  # [S]
                scale_weights = torch.softmax(logits, dim=0)  # [S]

                x_after = None
                for s, x_level in enumerate(per_scale_outputs):
                    w = scale_weights[s]
                    x_weighted_level = w * x_level
                    if x_after is None:
                        x_after = x_weighted_level
                    else:
                        x_after = x_after + x_weighted_level
            else:
                x_after = x_fused
        else:
            # No wavelet path; fall back to single shared conv with base adjacency
            x_after = self.st_conv1_shared(x_1, Las_base)

        x_st2 = self.st_conv2(x_after, Las_base)

        # Optionally compute per-scale outputs for regularization:
        # for each scale feature BEFORE fusion (per_scale_outputs), we apply
        # the same second st_conv and output layer used for the final path.
        scale_outputs = None
        if return_scales and self.use_wavelet:
            scale_outputs = []
            # Only defined when wavelet path is active
            for x_level in per_scale_outputs:
                x_level_st2 = self.st_conv2(x_level, Las_base)  # [B, C, T, N]
                out_level = self.output(x_level_st2)            # [B, N, T_out]
                scale_outputs.append(out_level)

        # Convex Neighbor Update: apply once after encoder (st_conv2)
        # and before decoder (output layer). We treat each node's
        # representation as a (C*T)-dim feature vector.
        if self.convex_alpha > 0.0:
            B, C, T, N = x_st2.shape
            H = x_st2.permute(0, 3, 1, 2).contiguous().view(B, N, C * T)  # [B, N, D]
            H_updated = self.convex_update(H)  # [B, N, D]
            x_st2 = H_updated.view(B, N, C, T).permute(0, 2, 3, 1).contiguous()

        final_out = self.output(x_st2)

        if return_scales:
            # When wavelet is disabled, scale_outputs may remain None; normalize to [].
            if scale_outputs is None:
                scale_outputs = []
            return final_out, scale_outputs

        return final_out
