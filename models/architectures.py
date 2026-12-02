import torch
from torch import nn
from torch.nn import functional as F
from transformers import PerceiverConfig
from models.perceiver_nets import PerceiverDec, Perceiver
import math
from einops import repeat
from utils.utils import instantiate_from_config


# Helper function to compute timestep embeddings
def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    # Sinusoidal positional encoding for diffusion model time-step embeddings
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding



########################################################################
# PerceiverIO architectures (adapted from the transformers library)
########################################################################

class PerceiverIO(nn.Module):
    def __init__(
        self,
        pos_embed_config,           # Positional embedding configuration
        num_latents=128,            # Number of latent variables
        d_latents=256,              # Latent dimension
        d_model=768,                # Model dimension
        time_sinusoidal_dim=64,     # Time embedding dimension
        num_blocks=1,               # Number of blocks
        num_self_attends_per_block=4,   # Self-attention layers per block
        num_self_attention_heads=4,     # Number of self-attention heads
        num_cross_attention_heads=4,    # Number of cross-attention heads
        signal_num_channels=3,          # Signal channels (3D coordinates)
        proj_dim=128,                   # Projection dimension
        coord_num_channels=2,           # Coordinate channels
        # use_flash=True,                 # falsh attention
        use_flash=False,
        pos_embed_apply="both",  # This is the dimensionality to which all the inputs are initially projected
        num_classes=None,  # If num_classes is not None, we add a class embedding to the context and query tensors  (number of classes for conditional generation)
        use_mask=False,
    ):
        super().__init__()

        self.pos_embed_apply = pos_embed_apply
        self.pos_embed = instantiate_from_config(pos_embed_config)
        # After we know the output dimension of positional embeddings we use that as to define the proj_dim of the architectures
        proj_dim = self.pos_embed.output_num_channels  # 128

        self.time_sinusoidal_dim = proj_dim
        self.num_latents = num_latents

        perceiver_config = PerceiverConfig(
            num_latents=num_latents,
            d_latents=d_latents,
            d_model=d_model,
            num_blocks=num_blocks,
            num_self_attends_per_block=num_self_attends_per_block,
            num_self_attention_heads=num_self_attention_heads,
            num_cross_attention_heads=num_cross_attention_heads,
            max_position_embeddings=2048,
            output_attentions=False,
            hidden_act="gelu",
            use_mask=use_mask,
        )
        perceiver_config.use_flash = use_flash

        self.perceiver = Perceiver(
            perceiver_config,
            decoder=PerceiverDec(
                perceiver_config,
                pos_embed_num_channels=d_model,
                output_num_channels=d_model,
                position_encoding_type="none",  # we build our own position encoding
                num_channels=d_model,  # number of channels of position embedding queries
                num_heads=num_cross_attention_heads,
                use_query_residual=True,
                final_project=True,
                concat_preprocessed_input=True,  # Why does this need to be True?
            ),
        )

        self.time_embed = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        if num_classes is not None:
            self.num_classes = num_classes
            self.class_embed = nn.Sequential(
                nn.Embedding(num_classes, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
            )
            context_dim = proj_dim * 4
            query_dim = proj_dim * 4
        else:
            context_dim = proj_dim * 3
            query_dim = proj_dim * 3
        # Project context features
        self.context_x_proj = nn.Sequential(
            nn.Linear(89, proj_dim),        # 59 qm9 / 89  drugs
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        # Project context coordinates
        self.context_y_proj = nn.Sequential(
            nn.Linear(signal_num_channels, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        self.query_x_proj = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.query_y_proj = nn.Sequential(
            nn.Linear(signal_num_channels, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        self.context_cat_proj = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.query_cat_proj = nn.Sequential(
            nn.Linear(query_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.output_fc = nn.Linear(d_model + proj_dim, signal_num_channels)

        LPE_layers = 3
        LPE_dim = 16
        LPE_n_heads = 4

        encoder_layer = nn.TransformerEncoderLayer(d_model=LPE_dim, nhead=LPE_n_heads)
        self.PE_Transformer = nn.TransformerEncoder(encoder_layer, num_layers=LPE_layers)
        self.linear_A = nn.Linear(2, LPE_dim)
        self.t_to_lpe = nn.Linear(proj_dim, LPE_dim)

        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(proj_dim, 2 * d_model)
        )

    def forward(
        self,
        context_x=None,     # graph Laplacian eigenvectors(32) + atom features(43)
        context_y=None,
        t=None,
        query_x=None,
        query_y=None,
        eig_vals=None,  # graph Laplacian eigenvalues
        label=None,
        attention_mask=None,

    ):

        # Compute timestep fourier embedding and projection
        t_emb = self.time_embed(timestep_embedding(t, self.time_sinusoidal_dim))

        # SAN-2
        ### SAN positional encoding
        eig_vecs = context_x[:, :, :32]  # [B, N, K]
        h = context_x[:, :, 32:]  # [B, N, F]

        B, N, K = eig_vecs.shape
        eig_vals = eig_vals.unsqueeze(1).repeat(1, N, 1)  # [B, N, K]

        PosEnc = torch.stack((eig_vecs, eig_vals), dim=3).float()  # [B, N, K, 2]

        # mask
        empty_mask = torch.isnan(PosEnc[:, :, :, 0])  # [B, N, K]
        flat_mask = empty_mask.reshape(B * N, K)  # [B*N, K]
        PosEnc[torch.isnan(PosEnc)] = 0

        # Key transform: move K to the first dimension (sequence dimension)
        PosEnc = PosEnc.permute(2, 0, 1, 3).reshape(K, B * N, 2)  # [K, B*N, 2]
        PosEnc = self.linear_A(PosEnc)  # [K, B*N, PE_dim]

        # Inject dynamic time-step guidance (core of dynamic positional encoding)
        # Map t_emb to PE_dim and prepend it as a global token
        t_token = self.t_to_lpe(t_emb)  # [B, PE_dim]
        # Expand for every atom node: [1, B*N, PE_dim]
        t_token = t_token.unsqueeze(1).repeat(1, N, 1).reshape(1, B * N, -1)

        # New sequence: [t_token, freq_1, ..., freq_K], length K+1
        PosEnc = torch.cat([t_token, PosEnc], dim=0)  # [K+1, B*N, PE_dim]

        # Build a mask for length K+1
        t_mask = torch.zeros((B * N, 1), device=PosEnc.device, dtype=torch.bool)
        final_mask = torch.cat([t_mask, flat_mask], dim=1)  # [B*N, K+1]

        PosEnc = self.PE_Transformer(src=PosEnc, src_key_padding_mask=final_mask)
        PosEnc = PosEnc[1:]  # Remove the time token output [K, B*N, PE_dim]

        PosEnc = PosEnc.reshape(K, B, N, -1).permute(1, 2, 0, 3)  # [B, N, K, PE_dim]
        PosEnc[empty_mask] =  float('nan')
        PosEnc = torch.sum(PosEnc, dim=2)  # [B, N, PE_dim]

        context_x = torch.cat((h, PosEnc), dim=2)  # [B, N, F+PE]

        # Project context x's (coordinates) and y's (signals)

        # if self.pos_embed_apply in ["query", "both"]:
        #     context_x = self.pos_embed(context_x)

        # Project features and coordinates to the same dimension
        context_x = self.context_x_proj(context_x)
        context_y = self.context_y_proj(context_y)

        t_emb_context = repeat(t_emb, "b c -> b n c", n=context_x.shape[1])
        context_cat = torch.cat([context_x, context_y, t_emb_context], dim=2)   # features + coordinates + time embedding
        if label is not None:
            cls_emb_1d = self.class_embed(label)
            cls_emb_context = repeat(cls_emb_1d, "b c -> b n c", n=context_x.shape[1])
            context_cat = torch.cat([context_cat, cls_emb_context], dim=2)
        context_cat = self.context_cat_proj(context_cat)        # Project to model dimension proj_dim -> d_model

        # Project query x's (coordinates) and y's (signals)
        if self.pos_embed_apply in ["query", "both"]:
            query_x = self.pos_embed(query_x)
        query_x = self.query_x_proj(query_x)
        query_y = self.query_y_proj(query_y)

        t_emb_query = repeat(t_emb, "b c -> b n c", n=query_x.shape[1])
        query_cat = torch.cat([query_x, query_y, t_emb_query], dim=2)  # features + coordinates + time embedding
        if label is not None:
            cls_emb_query = repeat(cls_emb_1d, "b c -> b n c", n=query_x.shape[1])
            query_cat = torch.cat([query_cat, cls_emb_query], dim=2)
        query_cat = self.query_cat_proj(query_cat)

        # Call Perceiver with context and query tensors
        query_pred = self.perceiver(
            inputs=context_cat,
            queries=query_cat,
            attention_mask=attention_mask,
            output_attentions=False,
        )
        query_pred = query_pred.logits      # d_model

        # Time-step modulation
        gamma_beta = self.modulation(t_emb)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        query_pred = query_pred * (1 + gamma) + beta

        query_pred = self.output_fc(torch.cat([query_pred, query_y], dim=2))       # d_model + proj_dim -> 3

        return query_pred

