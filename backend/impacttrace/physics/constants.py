"""Physical and astronomical constants in SI units (CODATA 2018 / IAU 2015)."""

G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
M_EARTH_KG = 5.972168e24  # kg
R_EARTH_M = 6.371008e6  # m (volumetric mean radius)
M_SUN_KG = 1.98840987e30  # kg
AU_M = 1.495978707e11  # m
DAY_S = 86400.0  # s
YEAR_S = 365.25 * DAY_S  # Julian year in seconds

# Reference uncompressed densities (kg/m^3) for fast analytic interior estimates
RHO_IRON_REF = 7870.0
RHO_SILICATE_REF = 3300.0
RHO_WATER_REF = 1000.0
RHO_ATMOSPHERE_REF = 150.0
