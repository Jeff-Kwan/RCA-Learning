"""A reproducible 784–64–10 ReLU MLP and its observable activations."""

from dataclasses import dataclass

import numpy as np

from .data import normalize
from .runtime import batches, classification, softmax


EPOCHS = 10
BATCH = 256
ADAM_RATE = .001


@dataclass(slots=True)
class Teacher:
    weights_in: np.ndarray
    bias_hidden: np.ndarray
    weights_out: np.ndarray
    bias_out: np.ndarray

    def arrays(self):
        return self.weights_in, self.bias_hidden, self.weights_out, self.bias_out

    def preactivate(self, images):
        return normalize(images) @ self.weights_in + self.bias_hidden

    def activations(self, images):
        return np.maximum(self.preactivate(images), 0.)

    def logits(self, images):
        return self.activations(images) @ self.weights_out + self.bias_out

    def predict(self, images):
        return softmax(self.logits(images))

    def observe(self, images):
        pre = self.preactivate(images)
        post = np.maximum(pre, 0.)
        logits = post @ self.weights_out + self.bias_out
        probabilities = softmax(logits)
        return {"pre_activations": pre, "post_activations": post, "logits": logits,
                "probabilities": probabilities, "labels": probabilities.argmax(axis=1)}

    def save(self, path):
        names = ("weights_in", "bias_hidden", "weights_out", "bias_out")
        np.savez_compressed(path, **dict(zip(names, self.arrays(), strict=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(*(values[name] for name in ("weights_in", "bias_hidden", "weights_out", "bias_out")))


def train(observations, seed, budget):
    rng = np.random.default_rng(seed)
    with budget.phase("initialization"):
        xs = normalize(observations["fit"].images)
        ys = observations["fit"].labels
        w1 = (rng.standard_normal((784, 64), dtype=np.float32) * np.float32(np.sqrt(2 / 784)))
        w2 = (rng.standard_normal((64, 10), dtype=np.float32) * np.float32(np.sqrt(2 / 64)))
        model = Teacher(w1, np.zeros(64, np.float32), w2, np.zeros(10, np.float32))
        parameters = model.arrays()
        first = tuple(np.zeros_like(value) for value in parameters)
        second = tuple(np.zeros_like(value) for value in parameters)
    step = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        with budget.phase("adam_training"):
            order = rng.permutation(len(xs))
            for chunk in batches(len(xs), BATCH):
                ids = order[chunk]
                xb, yb = xs[ids], ys[ids]
                hidden = np.maximum(xb @ w1 + model.bias_hidden, 0.)
                diff = softmax(hidden @ w2 + model.bias_out)
                diff[np.arange(len(ids)), yb] -= 1
                diff /= len(ids)
                back = (diff @ w2.T) * (hidden > 0)
                gradients = (xb.T @ back, back.sum(axis=0), hidden.T @ diff, diff.sum(axis=0))
                step += 1
                scale = ADAM_RATE * np.sqrt(1 - .999**step) / (1 - .9**step)
                for parameter, avg, power, grad in zip(parameters, first, second, gradients, strict=True):
                    avg *= .9
                    avg += .1 * grad
                    power *= .999
                    power += .001 * grad * grad
                    parameter -= scale * avg / (np.sqrt(power) + 1e-8)
        with budget.phase("validation_logging"):
            validation = observations["validation"]
            score = classification(model.predict(validation.images), validation.labels)
            history.append({"epoch": epoch, "wall_seconds": budget.wall_elapsed(), **score})
    budget.counts["optimizer_steps"] = step
    return model, history
