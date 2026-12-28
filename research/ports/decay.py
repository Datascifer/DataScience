import jax
import jax.numpy as jnp

slope = jax.grad(lambda rate: jnp.exp(-rate))(1.0)
assert jnp.isclose(slope, -jnp.exp(-1.0))
print(slope)
