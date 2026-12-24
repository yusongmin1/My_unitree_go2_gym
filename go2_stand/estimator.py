"""SET, Algorithm 1. Each o_t predicts its own privileged token before seeing it."""
import torch
from torch import nn
from .agile_data import OBS_DIM


class SET(nn.Module):
    def __init__(self, history=20, width=128, blocks=6, heads=4):
        super().__init__()
        self.history = history
        self.obs = nn.Linear(OBS_DIM, width)
        self.priv = nn.Linear(4, width)
        self.time = nn.Embedding(history, width)
        self.norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        self.register_buffer("mean", torch.zeros(OBS_DIM + 4))
        self.register_buffer("scale", torch.ones(OBS_DIM + 4))
        self.register_buffer("mask", torch.ones(2*history, 2*history, dtype=torch.bool).triu(1))

    def forward(self, seq):
        n = seq.shape[1]
        x = (seq - self.mean) / self.scale
        pair = torch.stack((self.obs(x[..., :OBS_DIM]), self.priv(x[..., OBS_DIM:])), dim=2)
        tokens = self.norm(pair + self.time.weight[:n, None]).flatten(1, 2)
        for layer in self.layers:
            tokens = layer(tokens, src_mask=self.mask[:2*n, :2*n], is_causal=True)
        return self.head(tokens[:, ::2]) * self.scale[-4:] + self.mean[-4:]


class History:
    """Left-aligned per-environment histories. No teacher forcing in closed loop."""
    def __init__(self, model, count):
        self.model = model
        self.seq = model.mean.new_zeros(count, model.history, OBS_DIM + 4)
        self.rows = torch.arange(count, device=self.seq.device)
        self.length = torch.zeros_like(self.rows)

    @torch.no_grad()
    def step(self, obs, reset):
        self.length.masked_fill_(reset, 0)
        full = self.length == self.model.history
        self.seq = torch.where(full[:, None, None], self.seq.roll(-1, 1), self.seq)
        col = self.length.clamp_max(self.model.history-1)
        self.seq[self.rows, col, :OBS_DIM] = obs
        self.seq[self.rows, col, OBS_DIM:] = 0.
        prediction = self.model(self.seq)[self.rows, col]
        self.seq[self.rows, col, OBS_DIM:] = prediction
        self.length = col + 1
        return prediction


def valid_starts(reset, history):
    """A reset at window start is valid, any reset inside the window is not."""
    return (~reset.unfold(1, history, 1)[:, :, 1:].any(-1)).nonzero()


def fit(data, reset, updates, batch, output, skill):
    model = SET().to(data.device)
    starts = valid_starts(reset, model.history)
    if not len(starts):
        raise ValueError("No complete 20-frame windows. Increase --steps or check teacher.")
    print(f"Training SET on {len(starts)} valid windows", flush=True)
    model.mean.copy_(data.mean((0, 1)))
    model.scale.copy_(data.std((0, 1)).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    offset = torch.arange(model.history, device=data.device)
    for step in range(1, updates+1):
        rows, start = starts[torch.randint(len(starts), (batch,), device=data.device)].T
        seq = data[rows[:, None], start[:, None]+offset]
        # Perturb previous state tokens to reduce drift under autoregressive feedback.
        inputs = seq.clone()
        previous = inputs[..., -4:]
        previous.add_(torch.randn_like(previous) * (.12 * model.scale[-4:]))
        drop = torch.rand((*previous.shape[:2], 1), device=data.device) < .25
        previous.copy_(torch.where(drop, model.mean[-4:], previous))
        mse = (model(inputs) - seq[..., -4:]).square().mean((0, 1))
        loss = (mse / model.scale[-4:].square()).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == updates:
            print(f"update {step} teacher-forced RMSE h,vx,vy,vz {mse.sqrt().tolist()}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"skill": skill, "model": model.state_dict()}, output)
    return model.eval()
