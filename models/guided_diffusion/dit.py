"""
Diffusion Transformer (DiT) model implementation inspired from https://github.com/facebookresearch/DiT.
Additionally supports gradient checkpointing.
"""

import math
import torch as th
import torch.nn as nn

from timm.models.vision_transformer import PatchEmbed, Attention, Mlp

from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .nn import (
    checkpoint,
    linear,
    timestep_embedding,
)


def modulate(x, shift, scale):
    """
    Modulate function for adaptive layer normalization.
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.0,
        use_checkpoint=False,
        **block_kwargs,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )

        # adaLN-Zero: adaptive layer norm with zero initialization
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        :param x: input tokens [B, N, hidden_size]
        :param c: conditioning vector [B, hidden_size]
        :return: output tokens [B, N, hidden_size]
        """
        return checkpoint(self._forward, (x, c), self.parameters(), self.use_checkpoint)

    def _forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )

        # Self-attention with adaLN-Zero
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )

        # MLP with adaLN-Zero
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )

        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.patch_size = patch_size
        self.out_channels = out_channels

    def forward(self, x, c):
        """
        :param x: input tokens [B, N, hidden_size]
        :param c: conditioning vector [B, hidden_size]
        :return: output image [B, out_channels, H, W]
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)

        # Reshape to image (Unpatchify)
        B, N, _ = x.shape
        H = W = int(math.sqrt(N))
        x = x.reshape(B, H, W, self.patch_size, self.patch_size, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, self.out_channels, H * self.patch_size, W * self.patch_size)
        return x


class DiTModel(nn.Module):
    """
    Diffusion Transformer (DiT) model.

    :param image_size: image size (assumed square)
    :param in_channels: channels in the input Tensor
    :param out_channels: channels in the output Tensor
    :param embed_dim: embedding dimension (hidden_size/dim)
    :param num_heads: number of attention heads
    :param num_res_blocks: number of transformer blocks (depth)
    :param patch_size: patch size for patch embedding
    :param dropout: dropout probability
    :param mlp_ratio: ratio of mlp hidden dim to embedding dim
    :param use_checkpoint: use gradient checkpointing
    :param use_fp16: use float16 precision
    :param num_classes: number of classes for class conditioning (None for unconditional)
    :param text_dim: dimensionality of an external text embedding (e.g. a CLIP
        text feature). When set, the embedding is concatenated with the timestep
        embedding and projected back to `embed_dim`, so the prompt conditions the
        adaLN modulation of every block. None leaves the pathway out entirely.
    """

    def __init__(
        self,
        image_size,
        in_channels,
        out_channels,
        embed_dim,
        num_heads=4,
        num_dit_blocks=1,
        patch_size=2,
        dropout=0.0,
        mlp_ratio=4.0,
        use_checkpoint=False,
        use_fp16=False,
        num_classes=None,
        num_tasks=None,
        text_dim=None,
        **kwargs,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_dit_blocks = num_dit_blocks
        self.patch_size = patch_size
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_classes = num_classes
        self.num_tasks = num_tasks
        self.text_dim = text_dim

        # Ensure image_size is divisible by patch_size
        assert (
            image_size % patch_size == 0
        ), f"image_size {image_size} must be divisible by patch_size {patch_size}"

        self.n_patches = (image_size // patch_size) ** 2

        self.patch_embed = PatchEmbed(
            img_size=image_size,
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=embed_dim,
            bias=True,
        )

        # Positional Embedding (learnable)
        self.pos_embed = nn.Parameter(th.zeros(1, self.n_patches, embed_dim))

        # Timestep embedding
        time_embed_dim = embed_dim * 4
        self.time_embed = nn.Sequential(
            linear(embed_dim, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, embed_dim),
        )

        # Class label embedding (if class-conditional)
        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, embed_dim)

        # Degradation task embedding, kept separate from the class conditioning
        # above so a task conditioned policy does not consume the label pathway.
        # Left out of the model entirely when num_tasks is None.
        if self.num_tasks is not None:
            self.task_emb = nn.Embedding(num_tasks, embed_dim)

        # Text conditioning: [t_emb, text_emb] -> embed_dim, replacing the plain
        # timestep embedding as the conditioning vector for the adaLN pathway.
        if self.text_dim is not None:
            self.text_proj = linear(embed_dim + text_dim, embed_dim)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_size=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    use_checkpoint=use_checkpoint,
                )
                for _ in range(num_dit_blocks)
            ]
        )

        # Final layer
        self.final_layer = FinalLayer(embed_dim, patch_size, out_channels)

        # Initialize weights
        self.initialize_weights()

        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self):
        # Initialize patch embedding
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.patch_embed.proj.bias is not None:
            nn.init.constant_(self.patch_embed.proj.bias, 0)

        # Initialize positional embedding
        nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize the task embedding small, so training starts close to the
        # task agnostic model and the tasks separate as the table learns
        if self.num_tasks is not None:
            nn.init.normal_(self.task_emb.weight, std=0.02)

        # Identity on the timestep half, zero on the text half: at init the
        # conditioning vector equals the plain timestep embedding, and the
        # prompt's influence grows in from zero during training.
        if self.text_dim is not None:
            nn.init.zeros_(self.text_proj.weight)
            nn.init.zeros_(self.text_proj.bias)
            with th.no_grad():
                self.text_proj.weight[:, : self.embed_dim] = th.eye(self.embed_dim)

        # Initialize adaLN modulation layers to zero
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # Initialize final layer adaLN modulation to zero
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)

        # Initialize final linear layer to zero
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def convert_to_fp16(self):
        """
        Convert the model to float16.
        """
        self.patch_embed.proj.apply(convert_module_to_f16)
        self.blocks.apply(convert_module_to_f16)
        self.final_layer.linear.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """
        Convert the model to float32.
        """
        self.patch_embed.proj.apply(convert_module_to_f32)
        self.blocks.apply(convert_module_to_f32)
        self.final_layer.linear.apply(convert_module_to_f32)

    def forward(self, x, timesteps, y=None, task_ids=None, text_emb=None):
        """
        Forward pass of DiT.

        :param x: an [N x C x H x W] Tensor of inputs
        :param timesteps: a 1-D batch of timesteps
        :param y: an [N] Tensor of labels, if class-conditional
        :param task_ids: an [N] Tensor of degradation task indices, if task-conditional
        :param text_emb: an [N x text_dim] Tensor of text embeddings, if text-conditional
        :return: an [N x C x H x W] Tensor of outputs
        """
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        assert (task_ids is not None) == (
            self.num_tasks is not None
        ), "must specify task_ids if and only if the model is task-conditional"
        assert (text_emb is not None) == (
            self.text_dim is not None
        ), "must specify text_emb if and only if the model is text-conditional"

        # Store original dtype
        input_dtype = x.dtype

        # Convert to patches and add positional embedding
        x = x.type(self.dtype)
        x = self.patch_embed(x)  # [B, n_patches, embed_dim]
        x = x + self.pos_embed  # [B, n_patches, embed_dim]

        # Timestep embedding
        t_emb = timestep_embedding(timesteps, self.embed_dim)
        t_emb = self.time_embed(t_emb)  # [B, embed_dim]

        # Text conditioning: fold the prompt into the conditioning vector
        if self.text_dim is not None:
            assert text_emb.shape == (x.shape[0], self.text_dim), (
                f"text_emb.shape {tuple(text_emb.shape)} != "
                f"({x.shape[0]}, {self.text_dim})"
            )
            t_emb = self.text_proj(th.cat([t_emb, text_emb.to(t_emb.dtype)], dim=-1))

        # Class label embedding (if applicable)
        if self.num_classes is not None:
            if y is None:
                raise ValueError("y must be provided for class-conditional model")
            assert y.shape == (x.shape[0],), f"y.shape {y.shape} != (x.shape[0],)"
            label_emb = self.label_emb(y)  # [B, embed_dim]
            c = t_emb + label_emb  # [B, embed_dim]
        else:
            c = t_emb  # [B, embed_dim]

        # Degradation task embedding (if applicable)
        if self.num_tasks is not None:
            assert task_ids.shape == (
                x.shape[0],
            ), f"task_ids.shape {task_ids.shape} != (x.shape[0],)"
            c = c + self.task_emb(task_ids)  # [B, embed_dim]

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, c)

        # Final layer
        x = self.final_layer(x, c)

        # Convert back to input dtype
        x = x.type(input_dtype)
        return x
