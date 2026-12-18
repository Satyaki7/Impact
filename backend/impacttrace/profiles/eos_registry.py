"""Verified EOS and material registry aligned with WoMa and SWIFT planetary hydro."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EOSSpec:
    eos_id: str
    woma_mat_id: int
    swift_mat_id: int
    material_category: str  # "iron", "silicate", "water", "atmosphere"
    family: str  # "Tillotson", "ANEOS", "SESAME", "HM80"
    reference: str
    reference_density_kg_m3: float
    color_hex: str


EOS_REGISTRY: dict[str, EOSSpec] = {
    "Til_iron": EOSSpec(
        eos_id="Til_iron",
        woma_mat_id=100,
        swift_mat_id=100,
        material_category="iron",
        family="Tillotson",
        reference="Melosh (1989); Benz & Asphaug (1999)",
        reference_density_kg_m3=7860.0,
        color_hex="#c87d4b",
    ),
    "Til_granite": EOSSpec(
        eos_id="Til_granite",
        woma_mat_id=101,
        swift_mat_id=101,
        material_category="silicate",
        family="Tillotson",
        reference="Melosh (1989); Benz & Asphaug (1999)",
        reference_density_kg_m3=2680.0,
        color_hex="#8b6d5c",
    ),
    "Til_water": EOSSpec(
        eos_id="Til_water",
        woma_mat_id=102,
        swift_mat_id=102,
        material_category="water",
        family="Tillotson",
        reference="Melosh (1989); Benz & Asphaug (1999)",
        reference_density_kg_m3=998.0,
        color_hex="#38bdf8",
    ),
    "Til_basalt": EOSSpec(
        eos_id="Til_basalt",
        woma_mat_id=103,
        swift_mat_id=103,
        material_category="silicate",
        family="Tillotson",
        reference="Benz & Asphaug (1999)",
        reference_density_kg_m3=2700.0,
        color_hex="#6e6460",
    ),
    "ANEOS_forsterite": EOSSpec(
        eos_id="ANEOS_forsterite",
        woma_mat_id=400,
        swift_mat_id=400,
        material_category="silicate",
        family="ANEOS",
        reference="Stewart et al. (2019), M-ANEOS Forsterite",
        reference_density_kg_m3=3220.0,
        color_hex="#9c7a65",
    ),
    "ANEOS_iron": EOSSpec(
        eos_id="ANEOS_iron",
        woma_mat_id=401,
        swift_mat_id=401,
        material_category="iron",
        family="ANEOS",
        reference="Stewart (2020), M-ANEOS Iron",
        reference_density_kg_m3=7874.0,
        color_hex="#d4884d",
    ),
    "ANEOS_Fe85Si15": EOSSpec(
        eos_id="ANEOS_Fe85Si15",
        woma_mat_id=402,
        swift_mat_id=402,
        material_category="iron",
        family="ANEOS",
        reference="Stewart (2020), M-ANEOS Fe85Si15",
        reference_density_kg_m3=7500.0,
        color_hex="#c6834e",
    ),
    "ANEOS_pyrolite_S22": EOSSpec(
        eos_id="ANEOS_pyrolite_S22",
        woma_mat_id=403,
        swift_mat_id=403,
        material_category="silicate",
        family="ANEOS",
        reference="Stewart (2022) / Postema et al., M-ANEOS Pyrolite S22",
        reference_density_kg_m3=3320.0,
        color_hex="#a6816b",
    ),
    "AQUA": EOSSpec(
        eos_id="AQUA",
        woma_mat_id=304,
        swift_mat_id=304,
        material_category="water",
        family="SESAME",
        reference="Haldemann et al. (2020), AQUA H2O EOS",
        reference_density_kg_m3=1000.0,
        color_hex="#0ea5e9",
    ),
    "HM80_HHe": EOSSpec(
        eos_id="HM80_HHe",
        woma_mat_id=200,
        swift_mat_id=200,
        material_category="atmosphere",
        family="HM80",
        reference="Hubbard & MacFarlane (1980)",
        reference_density_kg_m3=150.0,
        color_hex="#a5b4fc",
    ),
}


def get_eos(eos_id: str) -> EOSSpec | None:
    """Look up an Equation of State specification by its canonical registry key.

    Args:
        eos_id: EOS identifier such as `Til_iron`, `Til_granite`, or `ANEOS_forsterite`.

    Returns:
        Matching `EOSSpec` metadata dictionary.

    Raises:
        KeyError: If `eos_id` is not registered.
    """
    return EOS_REGISTRY.get(eos_id)


def list_eos() -> list[dict[str, object]]:
    """Return metadata dictionaries for all registered planetary Equations of State.

    Returns:
        List of EOS specification dictionaries including SWIFT/WoMa material IDs.
    """
    return [
        {
            "eos_id": spec.eos_id,
            "woma_mat_id": spec.woma_mat_id,
            "swift_mat_id": spec.swift_mat_id,
            "material_category": spec.material_category,
            "family": spec.family,
            "reference": spec.reference,
            "reference_density_kg_m3": spec.reference_density_kg_m3,
            "color_hex": spec.color_hex,
        }
        for spec in EOS_REGISTRY.values()
    ]
