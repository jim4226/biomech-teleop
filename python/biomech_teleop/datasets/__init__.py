"""Dataset adapters used by optional, reproducible benchmarks."""

from .physionet_gait import (
    ForcePlateSeries,
    KinematicsSeries,
    QCFailure,
    read_force_plate_csv,
    read_joint_angles_csv,
)

__all__ = [
    "ForcePlateSeries",
    "KinematicsSeries",
    "QCFailure",
    "read_force_plate_csv",
    "read_joint_angles_csv",
]
