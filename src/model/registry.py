"""Architecture registry: maps each --architecture name to its model class and metadata.

The metadata says whether the architecture needs tabular descriptors and which block
holds its final regression layer.
"""

from typing import TYPE_CHECKING, NamedTuple

from descriptor_sets import SHORT_NAMES

if TYPE_CHECKING:
    import lightning as L


class ArchitectureInfo(NamedTuple):
    needs_descriptors: bool
    bias_init_attr: str  # name of the model's last Sequential block
    name_abbrev: str  # token in the run folder name (empty for fusion)
    description: str


ARCHITECTURE_INFO = {
    "base": ArchitectureInfo(
        needs_descriptors=False,
        bias_init_attr="fc",
        name_abbrev="base",
        description="Voxel-grid-only CNN (no tabular descriptors)",
    ),
    "base-maxpool": ArchitectureInfo(
        needs_descriptors=False,
        bias_init_attr="fc",
        name_abbrev="mp",
        description="Voxel-grid-only CNN (no tabular descriptors) with adaptive "
        "max-pool",
    ),
    "fusion": ArchitectureInfo(
        needs_descriptors=True,
        bias_init_attr="fc_fused",
        name_abbrev="",
        description="CNN + late fusion of tabular descriptors",
    ),
    "fusion-maxpool": ArchitectureInfo(
        needs_descriptors=True,
        bias_init_attr="fc_fused",
        name_abbrev="mp",
        description="CNN + late fusion of tabular descriptors with adaptive max-pool",
    ),
}


def get_architecture_info(architecture: str) -> ArchitectureInfo:
    if architecture not in ARCHITECTURE_INFO:
        choices = ", ".join(ARCHITECTURE_INFO.keys())
        raise ValueError(f"Unknown --architecture '{architecture}'. Choices: {choices}")
    return ARCHITECTURE_INFO[architecture]


# The paper's models inject the descriptors at layer 84; other layers are tagged
PAPER_INJECTION_POINT = 84


def run_name(
    architecture: str, descriptor_type: str | None, injection_point: int | None
) -> str:
    """Returns the run folder name, the model's name in the paper (e.g. cnn-mp-p+e)."""
    info = get_architecture_info(architecture)
    tokens = ["cnn", info.name_abbrev]
    if info.needs_descriptors:
        tokens.append(SHORT_NAMES[descriptor_type])
        if injection_point != PAPER_INJECTION_POINT:
            tokens.append(f"l{injection_point}")
    return "-".join(token for token in tokens if token)


def get_model_class(architecture: str) -> type["L.LightningModule"]:
    """Imports and returns the LightningModule class for `architecture`."""
    get_architecture_info(architecture)  # clear error for an unknown name

    if architecture == "base":
        from model.model_base import RetNetLit

        return RetNetLit
    elif architecture == "base-maxpool":
        from model.model_base_maxpool import RetNetLitMaxPool

        return RetNetLitMaxPool
    elif architecture == "fusion":
        from model.model_fusion import RetNetLitAdaptiveFusion

        return RetNetLitAdaptiveFusion
    elif architecture == "fusion-maxpool":
        from model.model_fusion_maxpool import RetNetLitAdaptiveFusionMaxPool

        return RetNetLitAdaptiveFusionMaxPool
