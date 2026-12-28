"""One regression update in isolated alternative frameworks."""

import sys

import numpy as np


def step(name):
    x = np.linspace(-1, 1, 64, dtype=np.float32)[:, None]
    y = x**2
    if name == "keras":
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
        model = tf.keras.Sequential(
            [
                tf.keras.Input((1,)),
                tf.keras.layers.Dense(16, activation="tanh"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        before = model(x).numpy()
        loss = model.train_on_batch(x, y)
        after = model(x).numpy()
    elif name == "flax":
        import flax.linen as nn
        import jax
        import optax

        model = nn.Sequential([nn.Dense(16), nn.tanh, nn.Dense(1)])
        weights = model.init(jax.random.key(42), x)
        before = model.apply(weights, x)
        loss, grad = jax.value_and_grad(
            lambda p: ((model.apply(p, x) - y) ** 2).mean()
        )(weights)
        opt = optax.adam(0.001)
        updates, _ = opt.update(grad, opt.init(weights))
        after = model.apply(optax.apply_updates(weights, updates), x)
    else:
        raise ValueError(name)
    assert (
        np.isfinite(loss)
        and np.isfinite(after).all()
        and not np.allclose(before, after)
    )
    print(name, float(loss))


if __name__ == "__main__":
    step(sys.argv[1])
