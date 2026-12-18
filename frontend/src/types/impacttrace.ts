/**
 * @file types/impacttrace.ts
 * @description Shared TypeScript interfaces mirroring backend Pydantic v2 schemas:
 * BodyProfile, SimulationPlan, SphTimeline, TargetTelemetryBundle,
 * SphColorScales, NormalizedImpactResult, and AtlasCaseSummary / AtlasSimulationRecipe.
 */

export interface Quantity {
  value: number;
  unit: string;
  uncertainty?: number | null;
  derivation?: string | null;
}

export interface Layer {
  name: string;
  material: string;
  mass_fraction: number;
  eos_id: string;
  inner_radius_m?: number;
  outer_radius_m?: number;
  color_hex?: string;
}

export interface BodyProfile {
  profile_id: string;
  revision: number;
  name: string;
  planet_class: string;
  archetype_note?: string | null;
  total_mass: Quantity;
  radius: Quantity;
  mean_density: Quantity;
  surface_gravity: Quantity;
  escape_velocity: Quantity;
  moment_of_inertia_factor: number;
  layers: Layer[];
  iron_core_fraction: number;
  silicate_mantle_fraction: number;
  water_mass_fraction: number;
  atmosphere_mass_fraction: number;
  rotation_period_hours?: number | null;
  spin_fraction_critical: number;
  surface_temperature_k: number;
  generator: Record<string, string>;
  warnings: string[];
}

export interface ObservedProperty {
  name: string;
  value: string;
  uncertainty?: string | null;
  source: string;
}

export interface PlanetTemplate {
  template_id: string;
  name: string;
  category: string;
  description: string;
  archetype_disclaimer: string;
  observed_properties: ObservedProperty[];
  modelled_assumptions: string[];
  suggested_use: string;
  request: {
    name: string;
    mass_earth: number;
    iron_core_fraction: number;
    silicate_mantle_fraction: number;
    water_mass_fraction: number;
    spin_fraction_critical: number;
    core_eos: string;
    mantle_eos: string;
    water_eos: string;
    surface_temperature_k: number;
  };
}

export type FidelityTier = "high" | "higher" | "research";
export type LegacyFidelityTier = FidelityTier | "quick" | "standard";

export interface SimulationPlan {
  fidelity: LegacyFidelityTier;
  fidelity_policy_version?: string;
  solver_id: string;
  solver_label: string;
  cpu_logical_threads: number;
  available_ram_gb: number;
  free_disk_gb?: number;
  n_particles_target: number;
  n_particles_impactor: number;
  total_particles: number;
  predicted_actual_particles?: number;
  duration_seconds: number;
  duration_hours: number;
  n_snapshots: number;
  expected_total_snapshots?: number;
  snapshot_band_min?: number;
  snapshot_band_max?: number | null;
  snapshot_schedule_mode?: "uniform" | "event_adaptive";
  estimated_steps?: number;
  estimated_runtime_seconds: number;
  estimated_runtime_low_s?: number;
  estimated_runtime_high_s?: number;
  estimated_storage_mb: number;
  estimated_ram_mb: number;
  is_empirically_calibrated?: boolean;
  feasibility_status?: "feasible" | "limited_resolution" | "infeasible";
  infeasibility_reason?: string | null;
  resolution_rationale: string;
  tradeoff_notes: string[];
}

export interface SimulationMetadata {
  requested_particles_total: number;
  actual_particles_total: number;
  actual_particles_target: number;
  actual_particles_impactor: number;
  ic_generator: string;
  ic_format: string;
  solver_id: string;
  solver_version: string;
  eos_model: string;
  hydro_formulation: string;
  gravity_method: string;
  steps_completed: number;
  sim_duration_s: number;
  output_intervals: number;
  total_snapshots: number;
  wall_seconds: number;
  cpu_threads_used: number;
  peak_memory_mb?: number | null;
  storage_mb?: number | null;
}

export interface SphTimelineManifest {
  total_particles: number;
  displayed_particles: number;
  material_ids: number[];
  body_ids?: number[];
  scene_scale_m: number;
  frame_count: number;
  timestamps_s: number[];
  snapshot_names: string[];
}

export interface TargetPopulationMetrics {
  t_max_k: number | null;
  t_mean_k: number | null;
  rho_max_kg_m3: number | null;
  rho_mean_kg_m3: number | null;
  contributing_particles: number;
  contributing_mass_kg: number;
  contributing_mass_earth: number;
  valid_temp_particles: number;
  valid_density_particles: number;
  invalid_particle_count: number;
}

export interface TargetTelemetryEntry {
  frame_index: number;
  snapshot_name: string;
  time_s: number;
  time_hours: number;
  provenance_available: boolean;
  provenance_mode: string;
  provenance_source: string;
  provenance_note: string;
  target_origin: TargetPopulationMetrics | null;
  largest_remnant_target_bound: TargetPopulationMetrics | null;
}

export interface TargetTelemetryBundle {
  provenance_available: boolean;
  bound_remnant_available: boolean;
  provenance_source: string;
  provenance_note: string;
  series: TargetTelemetryEntry[];
}

export interface SphColorScales {
  temperature: {
    normalization: "log10" | "linear";
    min_k: number;
    max_k: number;
    unit: string;
  };
  density: {
    normalization: "log10" | "linear";
    min_kg_m3: number;
    max_kg_m3: number;
    vacuum_threshold_kg_m3: number;
    unit: string;
  };
}

export interface SphTimelineFrame {
  frame_index: number;
  snapshot_name: string;
  time_s: number;
  time_hours: number;
  positions_m: [number, number, number][];
  temperatures_k: (number | null)[];
  densities_kg_m3: (number | null)[];
  t_max_k: number | null;
  rho_max_kg_m3: number | null;
}

export interface SphTimeline {
  total_particles: number;
  displayed_particles: number;
  material_ids: number[];
  body_ids?: number[];
  scene_scale_m: number;
  frame_count: number;
  target_telemetry?: TargetTelemetryBundle | null;
  color_scales?: SphColorScales | null;
  frames: SphTimelineFrame[];
}

export interface PlanetLayerMesh {
  name: string;
  material: string;
  eos_id: string;
  inner_radius_m: number;
  outer_radius_m: number;
  normalized_inner_r: number;
  normalized_outer_r: number;
  mass_fraction: number;
  color_hex: string;
}

export interface PlanetVisualizationPayload {
  method: string;
  profile_name: string;
  total_radius_m: number;
  layers: PlanetLayerMesh[];
  radial_profile_chart?: {
    radius_km: number[];
    density_kg_m3: number[];
    pressure_gpa: number[];
    temperature_k: number[];
  } | null;
}

export interface CompatibilityReport {
  model_id: string;
  status: "supported" | "limited" | "unsupported";
  mapped_features: Record<string, number>;
  feature_order: string[];
  range_checks: Record<string, string>;
  unrepresented_properties: string[];
  warnings: string[];
  rejection_reasons: string[];
  recommended_alternatives: string[];
}

export interface RemnantResult {
  remnant_id: string;
  label: string;
  mass: Quantity;
  estimated_radius?: Quantity | null;
  iron_mass_fraction?: number | null;
  silicate_mass_fraction?: number | null;
  water_mass_fraction?: number | null;
  particle_count?: number | null;
  target_origin_fraction?: number | null;
  impactor_origin_fraction?: number | null;
  mass_interval_earth?: [number, number] | null;
  iron_interval?: [number, number] | null;
}

export interface DiagnosticEntry {
  quantity: string;
  status: "computed" | "approximate" | "unavailable" | "invalid";
  formula?: string | null;
  frame?: string | null;
  initial_value?: number | null;
  final_value?: number | null;
  residual?: number | null;
  relative_error?: number | null;
  unit?: string | null;
  note: string;
}

export interface NormalizedImpactResult {
  result_id: string;
  method: string;
  collision_regime: string;
  class_probabilities?: Record<string, number> | null;
  provenance: Record<string, unknown>;
  frame?: string | null;
  remnants: RemnantResult[];
  debris?: {
    total_mass: Quantity;
    bound_mass?: Quantity | null;
    disk_mass?: Quantity | null;
    fallback_mass?: Quantity | null;
    roche_exterior_mass?: Quantity | null;
    unbound_escaping_mass?: Quantity | null;
    target_origin_fraction?: number | null;
    impactor_origin_fraction?: number | null;
    ida_canup_stewart_moon_mass_earth?: number | null;
    phase_fractions?: Record<string, number> | null;
    disk_candidate: boolean;
    disk_note?: string | null;
  } | null;
  diagnostics: Record<string, DiagnosticEntry>;
  unavailable_fields: string[];
  applicability_status: "supported" | "limited" | "unsupported";
  applicability_summary: CompatibilityReport;
  uncertainty_summary: {
    note?: string;
    prediction_intervals?: Record<string, [number, number]>;
  };
  warnings: string[];
}

export interface SchematicBodyState {
  body_id: string;
  label: string;
  radius_scene: number;
  position_scene: [number, number, number];
  velocity_scene: [number, number, number];
  iron_fraction: number;
  water_fraction: number;
  color_hex: string;
  core_color_hex: string;
  mass_earth: number;
}

export interface CollisionVisualizationPayload {
  render_mode: "ml_schematic" | "sph_actual";
  is_actual_simulation: boolean;
  evidence_badge: string;
  evidence_disclaimer: string;
  method: string;
  scale_km_per_scene_unit: number;
  collision_regime: string;
  initial_bodies: SchematicBodyState[];
  post_impact_bodies: SchematicBodyState[];
  trajectory_points: Record<string, [number, number, number][]>;
  debris_cloud_seed: number;
  debris_particle_count: number;
  debris_mass_fraction: number;
  debris_disk_candidate: boolean;
  sph_particles?: {
    total_particles: number;
    displayed_particles: number;
    positions_m: [number, number, number][];
    material_ids: number[];
    remnant_labels: number[];
    time_s: number;
  } | null;
  material_legend: { material: string; color_hex: string; mat_ids: string }[];
}

export interface PredictionResponse {
  configuration: {
    config_id: string;
    config_hash: string;
    target: BodyProfile;
    impactor: BodyProfile;
    kinematics: {
      target_mass_earth: number;
      impactor_mass_earth: number;
      total_mass_earth: number;
      mass_ratio_gamma: number;
      mutual_escape_velocity_m_s: number;
      contact_speed_m_s: number;
      normalized_impact_velocity: number;
      impact_parameter_b: number;
      impact_angle_deg: number;
      specific_impact_energy_j_kg: number;
      impact_kinetic_energy_j: number;
      swapped_roles_for_target_ordering: boolean;
    };
    warnings: string[];
  };
  result: NormalizedImpactResult;
  visualization: CollisionVisualizationPayload;
  all_model_compatibility: CompatibilityReport[];
}

export interface PresetExperiment {
  preset_id: string;
  number: number;
  title: string;
  category: string;
  description: string;
  scientific_disclaimer: string;
  target_template_id: string;
  impactor_template_id: string;
  speed_v_esc: number;
  impact_angle_deg: number;
  recommended_model_id?: string | null;
  parameters_to_explore: string[];
}


export type EvidenceCategory = "A" | "B" | "C" | "D" | "E";
export type DocxFeasibilityLevel = "L1" | "L2" | "L3" | "L4";
export type ImpactTraceDisposition =
  | "display_only"
  | "illustrative"
  | "approximate_reconstruction";

export interface AtlasEvidenceItem {
  kind:
    | "observation"
    | "published_model_assumption"
    | "inferred_collision_parameter"
    | "published_simulation_result"
    | "source_document_claim";
  statement: string;
  verification_status: "verified_literature" | "unverified_source_claim" | "pending_editorial_review";
  provenance_note?: string | null;
}

export interface AtlasCitationRecord {
  raw_citation: string;
  year?: number | null;
  doi?: string | null;
  arxiv_id?: string | null;
  source_type: "journal" | "preprint" | "mission_archive" | "catalog_reference";
  verification_status: "verified_literature" | "unverified_source_claim" | "pending_editorial_review";
}

export interface AtlasRecipeParameterProvenance {
  parameter: string;
  value: number | string;
  unit: string;
  source_kind: "published_benchmark" | "user_confirmed_assumption" | "model_scaling";
  source_citation: string;
  notes: string;
}

export interface AtlasSimulationRecipe {
  recipe_version: string;
  reconstruction_status: "parameterized_with_assumptions" | "published_parameter_set";
  supported_methods: ("sph" | "ml_prediction")[];
  recommended_method: "sph" | "ml_prediction";
  experiment_title: string;
  target_name: string;
  impactor_name: string;
  target_template_id?: string | null;
  impactor_template_id?: string | null;
  target_mass_earth: number;
  impactor_mass_earth: number;
  target_iron_fraction: number;
  impactor_iron_fraction: number;
  target_water_fraction: number;
  impactor_water_fraction: number;
  speed_v_esc: number;
  impact_angle_deg: number;
  default_fidelity: FidelityTier;
  explicit_assumptions: string[];
  parameter_provenance: AtlasRecipeParameterProvenance[];
  known_model_limitations: string[];
  reconstruction_disclaimer: string;
}

export interface AtlasCaseSummary {
  case_id: string;
  record_version: string;
  slug: string;
  title: string;
  short_title: string;
  body: string;
  object_type: string;
  planetary_system: string;
  domain_category: string;
  domain_slug: string;
  short_summary: string;
  concise_story: string;
  era_label: string;
  what_we_see_today: string;
  target_name?: string | null;
  impactor_name?: string | null;
  target_mass_earth?: number | null;
  impactor_mass_earth?: number | null;
  speed_v_esc?: number | null;
  impact_angle_deg?: number | null;
  evidence_category: EvidenceCategory;
  evidence_category_label: string;
  docx_feasibility_level: DocxFeasibilityLevel;
  disposition: ImpactTraceDisposition;
  disposition_label: string;
  can_launch_in_sandbox: boolean;
  has_unverified_2026_claims: boolean;
  citation_count: number;
}

export interface AtlasCaseRecord {
  schema_version: string;
  record_version: string;
  identification: {
    case_id: string;
    slug: string;
    title: string;
    short_title: string;
    body: string;
    object_type: string;
    planetary_system: string;
    hypothesis_name: string;
    domain_category: string;
    domain_slug: string;
  };
  assessment: {
    evidence_category: EvidenceCategory;
    evidence_category_label: string;
    observational_confidence: string;
    numerical_modeling_support: string;
    scientific_consensus: string;
    remaining_uncertainty: string;
    docx_feasibility_level: DocxFeasibilityLevel;
    docx_feasibility_note: string;
  };
  published_science: {
    short_summary: string;
    proposed_collision_history: string;
    scientific_explanation_and_competing_hypotheses: string;
    observational_evidence_and_simulation_research: string;
    original_simulation_method: string;
    original_data_or_code_public: string;
    parameters_requiring_estimation: string;
    measured_observables: AtlasEvidenceItem[];
    model_assumptions_and_inferred: AtlasEvidenceItem[];
    competing_hypotheses: string[];
    unresolved_questions: string[];
    citations: AtlasCitationRecord[];
    has_unverified_2026_claims: boolean;
    editorial_verification_note?: string | null;
  };
  impacttrace_simulation: {
    disposition: ImpactTraceDisposition;
    disposition_label: string;
    can_launch_in_sandbox: boolean;
    limitation_summary: string;
    what_impacttrace_can_demonstrate: string;
    what_impacttrace_cannot_demonstrate: string;
    missing_capabilities: string[];
    additional_software_or_data_needed: string;
    recipe?: AtlasSimulationRecipe | null;
  };
}

export interface AtlasListResponse {
  catalogue_name: string;
  subtitle: string;
  catalogue_version: string;
  total_cases: number;
  filtered_count: number;
  facets: {
    domains: { slug: string; label: string }[];
    evidence_categories: EvidenceCategory[];
    feasibility_levels: DocxFeasibilityLevel[];
    dispositions: ImpactTraceDisposition[];
  };
  cases: AtlasCaseSummary[];
}

export interface AtlasLaunchConfigResponse {
  case_id: string;
  record_version: string;
  case_title: string;
  disposition: ImpactTraceDisposition;
  recipe: AtlasSimulationRecipe;
}


export interface HardwareCapabilities {
  compute_backend: "cuda" | "cpu";
  cpu_model: string;
  cpu_logical_threads: number;
  cpu_physical_cores: number;
  configured_cpu_threads: number;
  cpu_freq_mhz: number;
  total_ram_gb: number;
  available_ram_gb: number;
  free_disk_gb: number;
  gpu_detected: boolean;
  gpu_name?: string | null;
  cuda_available: boolean;
  cuda_provider: "numba_cuda" | "cupy" | "none";
  vram_total_gb: number;
  vram_free_gb: number;
  max_recommended_particles: number;
  tier_particle_budgets: Record<string, number>;
  startup_summary: string;
}

export type RunLifecycleState =
  | "draft"
  | "submitting"
  | "queued"
  | "assigned"
  | "preparing"
  | "running"
  | "postprocessing"
  | "succeeded"
  | "failed"
  | "cancelled";
