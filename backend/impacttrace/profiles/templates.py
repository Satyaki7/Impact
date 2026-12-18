"""Scientifically documented planetary templates separating observations from modelling assumptions.

Includes Earth, Mercury, The Moon, Mars, Venus, Theia (proto-Earth impactor),
Super-Earth, and Water-Rich Ocean World, plus backward-compatible template aliases.
"""

from __future__ import annotations

from impacttrace.schemas.planet import ObservedProperty, PlanetTemplate, ProfileCreateRequest


ARCHETYPE_DISCLAIMER = (
    "Simulation body initialized from observed bulk properties combined with explicit "
    "two-/three-layer EOS modelling assumptions; does not claim to reproduce fine seismic "
    "or geochemical interior details of the named Solar System body."
)


PRIMARY_TEMPLATES: dict[str, PlanetTemplate] = {
    "earth": PlanetTemplate(
        template_id="earth",
        name="Earth",
        category="Solar System",
        description="Differentiated terrestrial planet (1.00 M⊕, ~32.5% iron-alloy core, ~67.5% silicate mantle).",
        archetype_disclaimer=ARCHETYPE_DISCLAIMER,
        observed_properties=[
            ObservedProperty(name="Mass", value="1.000 M_earth (5.9722e24 kg)", uncertainty="±0.0001%", source="IAU 2015 / CODATA"),
            ObservedProperty(name="Mean Radius", value="6,371.0 km", uncertainty="±0.1 km", source="Archinal et al. (2018)"),
            ObservedProperty(name="Bulk Density", value="5,514 kg/m³", source="Derived from GM & R"),
            ObservedProperty(name="Core Mass Fraction", value="~32.5%", uncertainty="±0.5%", source="PREM (Dziewonski & Anderson 1981)"),
            ObservedProperty(name="Rotation Period", value="23.93 hr", source="Observed sidereal day"),
        ],
        modelled_assumptions=[
            "Modelled as a 2-layer differentiated Tillotson Iron core + Granite/Silicate mantle for SPH (core fraction rounded to 30% in dry ML baseline compatibility).",
            "Surface hydrosphere (~0.02% mass) is dynamically negligible for giant impacts and omitted from bulk shell.",
        ],
        request=ProfileCreateRequest(
            name="Earth",
            mass_earth=1.0,
            iron_core_fraction=0.32,
            silicate_mantle_fraction=0.68,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=288.0,
        ),
        suggested_use="Primary target for Moon-forming, accretion, and giant-impact experiments.",
    ),
    "theia": PlanetTemplate(
        template_id="theia",
        name="Theia (Proto-Earth Impactor)",
        category="Protoplanetary Hypothesis",
        description="Canonical Mars-mass differentiated planetary embryo (0.11 M⊕, 30% iron core, 70% silicate mantle).",
        archetype_disclaimer=(
            "Theia is a hypothesized protoplanet from canonical Moon-forming impact literature "
            "(Canup & Asphaug 2001); all properties are modelled assumptions rather than direct observations."
        ),
        observed_properties=[
            ObservedProperty(name="Direct Observations", value="None (hypothesized body)", source="Canup & Asphaug (2001), Nature 412:708"),
        ],
        modelled_assumptions=[
            "Mass set to canonical ~0.11 M_earth (Mars-scale embryo); alternative hypotheses span 0.05–0.50 M_earth.",
            "Chondritic 30% iron core / 70% silicate mantle differentiation assumed.",
            "Non-rotating initial state with Tillotson Iron + Granite EOS.",
        ],
        request=ProfileCreateRequest(
            name="Theia",
            mass_earth=0.11,
            iron_core_fraction=0.30,
            silicate_mantle_fraction=0.70,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=300.0,
        ),
        suggested_use="Canonical impactor for Moon-forming giant-impact simulations with Earth.",
    ),
    "mercury": PlanetTemplate(
        template_id="mercury",
        name="Mercury",
        category="Solar System",
        description="Innermost iron-rich terrestrial planet (0.0553 M⊕, ~70% metallic core, ~30% thin silicate mantle).",
        archetype_disclaimer=ARCHETYPE_DISCLAIMER,
        observed_properties=[
            ObservedProperty(name="Mass", value="0.05527 M_earth (3.301e23 kg)", uncertainty="±0.00001 M_earth", source="MESSENGER (Mazarico et al. 2014)"),
            ObservedProperty(name="Mean Radius", value="2,439.7 km", uncertainty="±1.0 km", source="MESSENGER MLA (Archinal et al. 2018)"),
            ObservedProperty(name="Bulk Density", value="5,427 kg/m³", uncertainty="±7 kg/m³", source="Margot et al. (2018)"),
            ObservedProperty(name="Inferred Core Fraction", value="~70–72%", uncertainty="±4%", source="Hauck et al. (2013)"),
        ],
        modelled_assumptions=[
            "Represented as a 70% Tillotson Iron core + 30% Silicate mantle (light core alloying elements S/Si not resolved individually).",
            "Slow 58.6-day rotation treated as dynamically non-rotating.",
        ],
        request=ProfileCreateRequest(
            name="Mercury",
            mass_earth=0.0553,
            iron_core_fraction=0.70,
            silicate_mantle_fraction=0.30,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=440.0,
        ),
        suggested_use="Reference iron-rich body and target/remnant benchmark for mantle-stripping studies.",
    ),
    "moon": PlanetTemplate(
        template_id="moon",
        name="The Moon",
        category="Solar System",
        description="Earth's iron-poor rocky natural satellite (0.0123 M⊕, ~2% iron core, ~98% silicate mantle).",
        archetype_disclaimer=ARCHETYPE_DISCLAIMER,
        observed_properties=[
            ObservedProperty(name="Mass", value="0.01230 M_earth (7.342e22 kg)", source="GRAIL (Williams et al. 2014)"),
            ObservedProperty(name="Mean Radius", value="1,737.4 km", source="LRO / Archinal et al. (2018)"),
            ObservedProperty(name="Bulk Density", value="3,344 kg/m³", source="Williams et al. (2014)"),
            ObservedProperty(name="Inferred Core Fraction", value="~1–3%", uncertainty="±1%", source="Apollo seismic + GRAIL (Weber et al. 2011)"),
        ],
        modelled_assumptions=[
            "Modelled with a 2% Tillotson Iron core and 98% Silicate mantle.",
            "Crust/anorthosite layer is merged into the bulk silicate mantle EOS.",
        ],
        request=ProfileCreateRequest(
            name="The Moon",
            mass_earth=0.0123,
            iron_core_fraction=0.02,
            silicate_mantle_fraction=0.98,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=250.0,
        ),
        suggested_use="Low-mass iron-depleted satellite impactor or lunar-origin comparison benchmark.",
    ),
    "mars": PlanetTemplate(
        template_id="mars",
        name="Mars",
        category="Solar System",
        description="Differentiated terrestrial planet (0.1074 M⊕, ~24% iron-rich core, ~76% silicate mantle).",
        archetype_disclaimer=ARCHETYPE_DISCLAIMER,
        observed_properties=[
            ObservedProperty(name="Mass", value="0.1074 M_earth (6.417e23 kg)", source="Konopliv et al. (2016)"),
            ObservedProperty(name="Mean Radius", value="3,389.5 km", source="MOLA / Archinal et al. (2018)"),
            ObservedProperty(name="Bulk Density", value="3,933 kg/m³", source="Konopliv et al. (2016)"),
            ObservedProperty(name="Inferred Core Fraction", value="~22–25%", uncertainty="±3%", source="InSight seismic (Stähler et al. 2021)"),
        ],
        modelled_assumptions=[
            "Modelled with 24% Tillotson Iron core + 76% Silicate mantle (light core elements S/O/C/H not modelled explicitly).",
        ],
        request=ProfileCreateRequest(
            name="Mars",
            mass_earth=0.1074,
            iron_core_fraction=0.24,
            silicate_mantle_fraction=0.76,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=210.0,
        ),
        suggested_use="Borealis-basin-scale impact studies and Mars-sized planetary embryo collisions.",
    ),
    "venus": PlanetTemplate(
        template_id="venus",
        name="Venus",
        category="Solar System",
        description="Earth-sized terrestrial planet (0.815 M⊕, assumed ~31% iron core, ~69% silicate mantle).",
        archetype_disclaimer=ARCHETYPE_DISCLAIMER,
        observed_properties=[
            ObservedProperty(name="Mass", value="0.8150 M_earth (4.867e24 kg)", source="Konopliv et al. (1999)"),
            ObservedProperty(name="Mean Radius", value="6,051.8 km", source="Magellan / Archinal et al. (2018)"),
            ObservedProperty(name="Bulk Density", value="5,243 kg/m³", source="Derived from GM & R"),
            ObservedProperty(name="Moment of Inertia", value="C/MR² = 0.337 ± 0.024", source="Margot et al. (2021), Nature Astronomy"),
        ],
        modelled_assumptions=[
            "Interior core fraction (~31%) is inferred from bulk density and Margot et al. (2021) inertia factor; no direct seismic measurements exist.",
            "Dense CO2 atmosphere (~0.01% mass) is omitted from solid-body SPH mechanics.",
        ],
        request=ProfileCreateRequest(
            name="Venus",
            mass_earth=0.815,
            iron_core_fraction=0.31,
            silicate_mantle_fraction=0.69,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=737.0,
        ),
        suggested_use="Large-body hit-and-run and retrograde-spin giant-impact investigations.",
    ),
    "proto_mercury": PlanetTemplate(
        template_id="proto_mercury",
        name="Proto-Mercury (Chondritic Precursor)",
        category="Protoplanetary Hypothesis",
        description="0.22 M⊕ chondritic-composition embryo (30% Fe, 70% silicate) for testing mantle-stripping origins.",
        archetype_disclaimer="Hypothetical precursor body used to test giant-impact mantle-stripping scenarios.",
        observed_properties=[
            ObservedProperty(name="Direct Observations", value="None (hypothesized precursor)", source="Benz et al. (2007); Chau et al. (2018)"),
        ],
        modelled_assumptions=[
            "Initial mass ~2.25–4x modern Mercury mass with chondritic 30% iron core fraction.",
        ],
        request=ProfileCreateRequest(
            name="Proto-Mercury",
            mass_earth=0.22,
            iron_core_fraction=0.30,
            silicate_mantle_fraction=0.70,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=500.0,
        ),
        suggested_use="Testing whether high-velocity collisions enrich iron fraction toward Mercury's ~70% core.",
    ),
    "super_earth": PlanetTemplate(
        template_id="super_earth",
        name="Rocky Super-Earth (3 M⊕)",
        category="Exoplanet Archetype",
        description="3.0 M⊕ differentiated rocky exoplanet (30% iron core, 70% silicate mantle).",
        archetype_disclaimer="Synthetic exoplanet archetype within PlanetCollisionDataset rocky coverage.",
        observed_properties=[
            ObservedProperty(name="Class Reference", value="Typical 1.5–4 M_earth rocky super-Earths", source="Zeng et al. (2016); Dou et al. (2025)"),
        ],
        modelled_assumptions=["Earth-like 30% iron core / 70% silicate mantle differentiation."],
        request=ProfileCreateRequest(
            name="Rocky Super-Earth",
            mass_earth=3.0,
            iron_core_fraction=0.30,
            silicate_mantle_fraction=0.70,
            water_mass_fraction=0.0,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            spin_fraction_critical=0.0,
            surface_temperature_k=400.0,
        ),
        suggested_use="High-energy super-Mercury formation and hypervelocity disruption studies.",
    ),
    "water_rich": PlanetTemplate(
        template_id="water_rich",
        name="Water-Rich Ocean World (0.5 M⊕)",
        category="Volatile-Rich Archetype",
        description="0.5 M⊕ differentiated body with 20% iron core, 60% silicate mantle, and 20% H₂O ice/ocean shell.",
        archetype_disclaimer="Synthetic ocean-world archetype supported by Tillotson Water SPH and SHARD 6D catalogue.",
        observed_properties=[
            ObservedProperty(name="Class Reference", value="Volatile-rich protoplanets (10–50% H2O)", source="SHARD (Dib et al.)"),
        ],
        modelled_assumptions=[
            "3-layer Tillotson Iron + Granite + Water EOS; dry Dou ML models intentionally refuse this body.",
        ],
        request=ProfileCreateRequest(
            name="Ocean World",
            mass_earth=0.5,
            iron_core_fraction=0.20,
            silicate_mantle_fraction=0.60,
            water_mass_fraction=0.20,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            water_eos="Til_water",
            spin_fraction_critical=0.0,
            surface_temperature_k=280.0,
        ),
        suggested_use="Volatile retention and ocean-stripping SPH + SHARD 6D catalogue experiments.",
    ),
}

# Backward-compatible aliases so existing experiments/tests continue working seamlessly
_TEMPLATE_ALIASES: dict[str, str] = {
    "earth_like": "earth",
    "mercury_like": "mercury",
    "mars_embryo": "theia",
    "proto_mercury_embryo": "proto_mercury",
}

PLANET_TEMPLATES: dict[str, PlanetTemplate] = dict(PRIMARY_TEMPLATES)


def get_template(template_id: str) -> PlanetTemplate | None:
    """Look up a planetary template by canonical ID or backward-compatible alias.

    Args:
        template_id: Template key such as `earth`, `theia`, `mars`, or legacy alias `earth_like`.

    Returns:
        Matching `PlanetTemplate`, or `None` if unknown.
    """
    resolved = _TEMPLATE_ALIASES.get(template_id, template_id)
    return PRIMARY_TEMPLATES.get(resolved)


def list_templates() -> list[PlanetTemplate]:
    """Return the ordered catalog of documented Solar System and exoplanet templates.

    Returns:
        List of `PlanetTemplate` definitions.
    """
    return list(PRIMARY_TEMPLATES.values())
