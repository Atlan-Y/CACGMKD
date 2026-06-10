"""Global channel importance beta computation."""
from .compute_beta import compute_beta_for_teacher
from .beta_loader import BetaValues

__all__ = ['compute_beta_for_teacher', 'BetaValues']
