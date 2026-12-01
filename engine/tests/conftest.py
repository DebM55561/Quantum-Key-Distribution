"""Shared pytest configuration."""

from hypothesis import HealthCheck, settings

# Simulations are cheap but not instant, so drop the per-example deadline and
# the "too slow to generate" health check. Examples are derandomized: a failure
# in CI reproduces locally with the same inputs.
settings.register_profile(
    "default",
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("thorough", parent=settings.get_profile("default"), max_examples=500, derandomize=False)
settings.load_profile("default")
