# Image captioning: frozen CNN encoder -> Transformer decoder (autoregressive)
import torch
import torch.nn as nn


class CaptionModel(nn.Module):
    """Show-attend-and-tell style captioner with a Transformer decoder.

    1. The frozen encoder turns the image into an h x w grid of C-dim features.
    2. Each grid cell becomes one 'visual token' (linear projection to d_model
       plus a learned position embedding), so the decoder can attend to the
       head, wings or tail while it writes about them.
    3. A causal Transformer decoder predicts the next word from the words so
       far (self-attention) and the visual tokens (cross-attention).
    Input and output word embeddings are tied, which halves the parameters of
    the two biggest layers and regularises them.
    """

    def __init__(self, encoder, vocab_size, image_size, d_model=512, nhead=8,
                 num_layers=3, dim_ff=2048, dropout=0.3, max_len=40, pad_idx=0):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():  # Task 2.2: the encoder is frozen
            p.requires_grad = False
        with torch.no_grad():
            h, w = encoder(torch.zeros(1, 3, image_size, image_size)).shape[-2:]
        self.visual_proj = nn.Sequential(nn.Linear(encoder.out_channels, d_model),
                                         nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.visual_pos = nn.Parameter(torch.zeros(1, h * w, d_model))
        self.word_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.word_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.emb_drop = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.word_emb.weight  # weight tying
        self.pad_idx, self.max_len, self.scale = pad_idx, max_len, d_model ** 0.5
        # Tied embeddings must start small (std d^-1/2), else the output logits
        # are ~d times too large; the input side is rescaled by sqrt(d) instead.
        nn.init.normal_(self.word_emb.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.word_emb.weight[pad_idx].zero_()
        nn.init.trunc_normal_(self.visual_pos, std=0.02)
        nn.init.trunc_normal_(self.word_pos, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # frozen: BatchNorm statistics must not move
        return self

    def encode(self, images):
        """images -> visual tokens (B, h*w, d_model)."""
        with torch.no_grad():
            f = self.encoder(images)
        tokens = f.flatten(2).transpose(1, 2).float()
        return self.visual_proj(tokens) + self.visual_pos

    def decode(self, tokens, memory):
        """tokens (N, T) word ids, memory (N, S, d) -> logits (N, T, vocab)."""
        T = tokens.size(1)
        x = self.emb_drop(self.word_emb(tokens) * self.scale + self.word_pos[:, :T])
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).triu(1)
        x = self.decoder(x, memory, tgt_mask=causal,
                         tgt_key_padding_mask=tokens == self.pad_idx,
                         tgt_is_causal=True)
        return self.out(x)

    def forward(self, images, tokens, owner):
        """Teacher forcing. tokens: (N, T) captions of images[owner]. Returns
        logits for positions 1..T-1 (each predicts the next word)."""
        memory = self.encode(images)[owner]
        return self.decode(tokens[:, :-1], memory)

    @torch.no_grad()
    def generate(self, images, start_idx, end_idx, beam_size=3, max_len=None,
                 length_penalty=0.7, no_repeat_ngram=3):
        """Beam search (beam_size=1 is greedy). Returns a list of token-id lists.

        Keeps the `beam_size` most likely partial captions per image; a finished
        caption keeps its score. Final scores are divided by length^penalty, or
        beam search would always prefer the shortest caption. A word that would
        repeat an n-gram already in the caption is banned (no_repeat_ngram=0
        turns this off), which stops loops like "has a black and has a black".
        """
        max_len = min(max_len or self.max_len, self.max_len)
        memory = self.encode(images)
        B, k = memory.size(0), beam_size
        memory = memory.repeat_interleave(k, 0)
        seqs = torch.full((B * k, 1), start_idx, dtype=torch.long, device=memory.device)
        scores = torch.zeros(B, k, device=memory.device)
        scores[:, 1:] = float("-inf")  # all beams start identical: keep one
        done = torch.zeros(B * k, dtype=torch.bool, device=memory.device)

        for _ in range(max_len - 1):
            logp = self.decode(seqs, memory)[:, -1].float().log_softmax(-1)
            if no_repeat_ngram:
                ban_repeats(logp, seqs, done, no_repeat_ngram)
            logp[done] = float("-inf")
            logp[done, end_idx] = 0.0  # finished beams only extend with <end>, free
            V = logp.size(-1)
            cand = (scores.view(-1, 1) + logp).view(B, k * V)
            scores, flat = cand.topk(k, dim=1)
            beam, tok = flat // V, flat % V
            rows = (torch.arange(B, device=memory.device).view(-1, 1) * k + beam).view(-1)
            seqs = torch.cat([seqs[rows], tok.view(-1, 1)], 1)
            done = done[rows] | (tok.view(-1) == end_idx)
            if done.all():
                break

        lengths = torch.where(seqs[:, 1:] == end_idx, 0, 1).cumprod(1).sum(1) + 1
        final = scores.view(-1) / lengths.float() ** length_penalty
        best = final.view(B, k).argmax(1) + torch.arange(B, device=memory.device) * k
        return [s[1:].tolist() for s in seqs[best]]


def ban_repeats(logp, seqs, done, n):
    """In place: -inf for every token that would complete an n-gram seen before."""
    if seqs.size(1) < n:
        return
    for r, tokens in enumerate(seqs.tolist()):
        if done[r]:
            continue
        prefix = tokens[-(n - 1):]
        banned = [tokens[i + n - 1] for i in range(len(tokens) - n + 1)
                  if tokens[i:i + n - 1] == prefix]
        if banned:
            logp[r, banned] = float("-inf")
