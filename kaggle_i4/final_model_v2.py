import torch
import torch.nn as nn
import math

# ================= COMPONENTS =================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1), :]

# ================= THE V2 MODEL (Multi-Token) =================
class CompilerPolicyV2(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, dec_layers=4, heads=8, dropout=0.1, max_len=25):
        super().__init__()
        self.max_len = max_len
        
        # --- FEATURE PROJECTORS ---
        # We have 3 distinct feature groups + 1 reward
        # 1. GNN (256 dims)
        self.proj_gnn = nn.Sequential(
            nn.Linear(256, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        
        # 2. Semantic (100 dims)
        self.proj_sem = nn.Sequential(
            nn.Linear(100, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        
        # 3. Static (18 dims)
        self.proj_stat = nn.Sequential(
            nn.Linear(18, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        
        # 4. Reward (1 dim)
        self.proj_reward = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        
        # --- DECODER ---
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=heads, 
            dim_feedforward=int(hidden_dim * 4), 
            dropout=dropout, 
            activation='gelu', 
            norm_first=True, 
            batch_first=True
        )
        # Deeper decoder (4 layers) because we have richer input
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)
        
        self.final_norm = RMSNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x_gnn, x_sem, x_stat, target_speedup, target_seq=None):
        # All inputs are [Batch, Dim]
        
        # 1. Project to Tokens [Batch, 1, Hidden]
        tok_gnn = self.proj_gnn(x_gnn).unsqueeze(1)
        tok_sem = self.proj_sem(x_sem).unsqueeze(1)
        tok_stat = self.proj_stat(x_stat).unsqueeze(1)
        tok_rew = self.proj_reward(target_speedup).unsqueeze(1)
        
        # 2. Construct Memory Sequence [Batch, 4, Hidden]
        # Order: [GNN, Semantics, Static, Goal]
        memory = torch.cat([tok_gnn, tok_sem, tok_stat, tok_rew], dim=1)
        
        if target_seq is not None:
            return self.generate_training(memory, target_seq)
        else:
            return self.generate(memory, x_gnn.size(0))

    def generate_training(self, memory, target_seq):
        tgt_emb = self.embedding(target_seq)
        tgt_emb = self.pos_encoder(tgt_emb)
        mask = nn.Transformer.generate_square_subsequent_mask(target_seq.size(1)).to(target_seq.device)
        out = self.transformer_decoder(tgt=tgt_emb, memory=memory, tgt_mask=mask)
        out = self.final_norm(out)
        return self.fc_out(out)

    def generate(self, memory, batch_size):
        input_token = torch.tensor([[1]] * batch_size).to(memory.device) # <SOS>=1
        outputs = []
        for _ in range(self.max_len):
            tgt_emb = self.pos_encoder(self.embedding(input_token))
            output = self.transformer_decoder(tgt=tgt_emb, memory=memory)
            output = self.final_norm(output)
            last_step = output[:, -1, :]
            logits = self.fc_out(last_step)
            next_token = logits.argmax(1).unsqueeze(1)
            outputs.append(logits.unsqueeze(1))
            input_token = torch.cat([input_token, next_token], dim=1)
        return torch.cat(outputs, dim=1)