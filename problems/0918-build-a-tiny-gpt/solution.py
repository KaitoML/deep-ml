import torch
import torch.nn as nn

class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers: int, max_seq_len: int):
        super().__init__()
        # TODO: token_emb, pos_emb, blocks (ModuleList of TransformerEncoderLayer), ln_f, head
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, 
                nhead=num_heads,
                dim_feedforward = 4 * d_model,
                activation='gelu',
                batch_first=True,
                norm_first=True, # pre-LN
                dropout=0.0
            )
        for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        # TODO: embed + pos, run through blocks with causal mask, final LN, project to vocab
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        emb = tok + pos

        out = emb
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        for block in self.blocks:
            out = block(out, src_mask=mask)
        out = self.ln_f(out)
        out = self.head(out)
        return out
