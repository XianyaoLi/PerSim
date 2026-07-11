import torch
import torch.nn as nn
import torch.nn.functional as F


class PersonaCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value):
        q = query.unsqueeze(1)
        attn_out, self.last_attn_weights = self.attn(q, key_value, key_value)
        attn_out = self.dropout(attn_out.squeeze(1))
        return self.norm(query + attn_out)


class PerSimModel(nn.Module):
    def __init__(self, num_movable, num_rooms, hidden_dim=128, use_persona=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_persona = use_persona

        self.obj_embed = nn.Embedding(num_movable, hidden_dim)
        self.time_proj = nn.Linear(1, hidden_dim)
        self.weekend_proj = nn.Linear(1, hidden_dim)

        fusion_in = hidden_dim * 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        if use_persona:
            self.trait_projs = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(5)])
            self.cross_attn = PersonaCrossAttention(hidden_dim, num_heads=4)

        self.room_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_rooms),
        )

        self.cooc_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_movable),
        )

    def encode_persona(self, persona_vec):
        tokens = []
        for i in range(5):
            tokens.append(self.trait_projs[i](persona_vec[:, i:i+1]))
        return torch.stack(tokens, dim=1)

    def forward(self, object_cat_idx, persona_vec, time_hour, is_weekend):
        obj_emb = self.obj_embed(object_cat_idx)
        time_emb = self.time_proj(time_hour.unsqueeze(-1).float() / 24.0)
        wknd_emb = self.weekend_proj(is_weekend.unsqueeze(-1).float())

        h = torch.cat([obj_emb, time_emb, wknd_emb], dim=-1)
        h = self.fusion(h)

        if self.use_persona:
            persona_tokens = self.encode_persona(persona_vec)
            h = self.cross_attn(h, persona_tokens)

        return self.room_head(h), self.cooc_head(h)
