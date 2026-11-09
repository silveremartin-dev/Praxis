"""
Praxis HOI (Hand-Object Interaction) and Manipulation Dataset Connectors.
Provides unified loaders for:
- DexGraspNet (Dexterous grasping on 5,355 Objaverse CAD meshes)
- DexYCB (Video demonstrations with 20 calibrated 3D YCB CAD objects)
- ARCTIC & GRAB (Bimanual dynamic manipulation sequences)
"""

from .hoi_dataset_connector import (
    HOIDatasetRegistry,
    YCBObjectCADLibrary,
    HOISequence,
    HOIDatasetConnector,
)

__all__ = [
    "HOIDatasetRegistry",
    "YCBObjectCADLibrary",
    "HOISequence",
    "HOIDatasetConnector",
]
