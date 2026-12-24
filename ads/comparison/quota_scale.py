"""Production population scales shared by independent and conditional M1 inputs."""

from ads.comparison import acceptance_intake
from ads.comparison.protocol import TABLES
from process_dataset.shared.risk_bands import boundaries

OUTPUT = TABLES / "risk_quota"


def scales(domain):
    model, _ = acceptance_intake.levels(domain)
    return boundaries(model, acceptance_intake.cuts(domain))


def manifest(domain):
    """Represent absence of a finite GPD endpoint as JSON null."""
    return {
        k: [a, b, m, None if u == float("inf") else u]
        for k, (a, b, m, u) in scales(domain).items()
    }
