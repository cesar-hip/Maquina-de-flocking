import torch
from torch import nn

class MLP_parametros(nn.Module):
    def __init__(self, n_features = 196, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 264),
            nn.GELU(),
            nn.Linear(264, embed_dim), 
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)

class MLP_positional_encoder(nn.Module):
    def __init__(self, n_features = 3, embed_dim = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
            nn.GELU()
        )
    def forward(self, x):
        return self.net(x)

class bloqueMultiAtencion(nn.Module):
    def __init__(self, 
                 embed_dim = 128, 
                 num_heads = 4,
                 hidden_neurons = 128, 
                 out_dim=724):
        super().__init__()

        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.layer_norm1 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_neurons),
            nn.GELU(),
            nn.Linear(hidden_neurons, embed_dim)
        )

        self.layer_norm2 = nn.LayerNorm(embed_dim)

        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, out_dim)
        )
        
    def forward(self, x, key_padding_mask = None):
        x_att, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask)
        x = self.layer_norm1(x + x_att)
        x = self.layer_norm2(x + self.ffn(x))
        x = self.head(x)
        return x

class MaquinaFlocking(nn.Module):
    def __init__(self,  embed_dim=128,
                        n_features=196, 
                        out_dim=724, 
                        dim_espacio = 3,
                        num_heads=4,
                        hidden_neurons=128):
        super().__init__()
        self.mlp_parametros = MLP_parametros(n_features=n_features, embed_dim=embed_dim)
        self.mlp_encoder = MLP_positional_encoder(n_features=dim_espacio, embed_dim=embed_dim)
        self.bloque_atencion = bloqueMultiAtencion(
            embed_dim=embed_dim,
            num_heads=num_heads,
            hidden_neurons=hidden_neurons,
            out_dim=out_dim
        )

    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    
        h_features  = self.mlp_parametros(x)

        activas = x[..., 195] > 0.5
        x_pos = x[..., :3]

        mask_f = activas.unsqueeze(-1).float()
        n_activas = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        centroide = (x_pos * mask_f).sum(dim=1, keepdim=True) / n_activas
        x_pos_rel = (x_pos - centroide) * mask_f

        h_pos       = self.mlp_encoder(x_pos_rel)

        padding_mask = ~activas
        
        filas_vacias = padding_mask.all(dim=1)
        if filas_vacias.any():
            padding_mask = padding_mask.clone()
            padding_mask[filas_vacias, 0] = False
        
        logits = self.bloque_atencion(h_features + h_pos, key_padding_mask=padding_mask)
        return logits
