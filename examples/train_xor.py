"""Train a tiny MLP on XOR with tensorlite: Linear -> ReLU -> Linear, cross-entropy, Adam.

XOR isn't linearly separable, so this needs the hidden layer: a quick end-to-end check
that layers, loss, autograd and the optimizer work together.

    python examples/train_xor.py            # seed 0
    python examples/train_xor.py --seed 3
"""
import argparse

import numpy as np

import tensorlite as tl
from tensorlite import nn, optim

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([0, 1, 1, 0])


def train(seed=0, max_steps=1000, lr=0.05, log_every=50, verbose=True):
    """Returns (steps_taken, final_loss, predictions). Stops early once solved."""
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(2, 16, seed=rng), nn.ReLU(), nn.Linear(16, 2, seed=rng))
    opt = optim.Adam(model.parameters(), lr=lr)
    x = tl.Tensor(X)
    for step in range(1, max_steps + 1):
        logits = model(x)
        loss = nn.cross_entropy(logits, Y)
        loss_value = float(loss.numpy())
        preds = logits.numpy().argmax(axis=1)
        if verbose and (step == 1 or step % log_every == 0):
            print(f"step {step:4d}  loss {loss_value:.4f}  preds {preds.tolist()}")
        if loss_value < 0.05 and np.array_equal(preds, Y):
            if verbose:
                print(f"solved at step {step}: loss {loss_value:.4f}, preds {preds.tolist()}")
            return step, loss_value, preds
        loss.backward()
        opt.step()
        opt.zero_grad()
    return max_steps, loss_value, preds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()
    train(seed=args.seed, max_steps=args.steps)
