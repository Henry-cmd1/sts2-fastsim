"""Stand-in models for measuring the inference server (sizes chosen to bracket v8..v10 nets)."""
import torch


def mlp(features=600, hidden=512, layers=3, outputs=1):
    mods, width = [], features
    for _ in range(layers):
        mods += [torch.nn.Linear(width, hidden), torch.nn.ReLU()]
        width = hidden
    mods.append(torch.nn.Linear(width, outputs))
    return torch.nn.Sequential(*mods)


class EntityTransformer(torch.nn.Module):
    """Tokens = cards in hand/piles, enemies, powers; input is flattened [tokens * token_dim]."""

    def __init__(self, tokens=48, token_dim=32, width=128, depth=3, heads=4, outputs=1):
        super().__init__()
        self.tokens, self.token_dim = tokens, token_dim
        self.embed = torch.nn.Linear(token_dim, width)
        layer = torch.nn.TransformerEncoderLayer(width, heads, 4 * width, batch_first=True, dropout=0.0)
        self.body = torch.nn.TransformerEncoder(layer, depth)
        self.head = torch.nn.Linear(width, outputs)

    def forward(self, x):
        x = x.view(x.shape[0], self.tokens, self.token_dim)
        h = self.body(self.embed(x))
        return self.head(h.mean(dim=1))


def transformer(**kw):
    return EntityTransformer(**kw)
