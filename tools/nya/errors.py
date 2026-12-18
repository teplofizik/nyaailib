class NyaError(Exception):
    """Base error for the NyaAILib Python tooling."""


class ModelError(NyaError):
    """Model specification or compilation error."""
