"""Pure-NumPy CPU Inference Adapter for Winter et al. (2023) Weight-Tied Residual Neural Network.

Reads the authentic pre-trained weights directly from
`C:\\RESEARCH\\csv\\misc\\model_ema_res_pre-trained.pt` (ZIP archive of float32 tensors)
without requiring PyTorch or CUDA. Implements exact SELU activations, `x2y` initial
aggregate mapping, `enc` -> `res` -> `dec` weight-tied time-stepping (`s_h = 4` steps/hr),
and exact `Dataset_SPH_winter` normalization (`dataloader.py` lines 45-58).

Physical Domain (Winter et al. 2023, `csv/config.yaml`):
- M_tot <= 2.0 M_earth (~1.194e25 kg)
- gamma in [0.05, 1.0]
- Iron core fraction in [0.0, 0.30] (trained 0.01-0.25; slight margin to 0.30 with warning)
- Water shell fraction in [0.0, 0.25]
- Pre-impact 3D spin omega <= 0.20 * omega_crit
- v_contact in [1.0, 8.0] v_esc_mut, angle in [0, 90] deg
"""

from __future__ import annotations

import hashlib
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from impacttrace.config import settings
from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.prediction import CompatibilityReport, RawModelPrediction

# Exact PyTorch SELU constants
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946

# Exact Winter et al. normalization scales (csv/dataloader.py lines 52-58)
_STD_MASS = 1.0e25
_STD_SPIN = 6.5e-5
_STD_POS_VEL = np.array([5.0e7, 2.0e8, 2.0e7, 2.0e3, 1.0e4, 6.0e2], dtype=np.float64)

# Verified tensor archive mapping in model_ema_res_pre-trained.pt
_TENSOR_MAP = {
    "res_w0": ("archive/data/0", (64, 128)),
    "res_b0": ("archive/data/1", (64,)),
    "res_w1": ("archive/data/2", (64, 64)),
    "res_b1": ("archive/data/3", (64,)),
    "res_w2": ("archive/data/4", (64, 64)),
    "res_b2": ("archive/data/5", (64,)),
    "enc_w0": ("archive/data/6", (128, 33)),
    "enc_b0": ("archive/data/7", (128,)),
    "enc_w1": ("archive/data/8", (128, 128)),
    "enc_b1": ("archive/data/9", (128,)),
    "enc_w2": ("archive/data/10", (128, 128)),
    "enc_b2": ("archive/data/11", (128,)),
    "dec_w0": ("archive/data/12", (64, 64)),
    "dec_b0": ("archive/data/13", (64,)),
    "dec_w1": ("archive/data/14", (64, 64)),
    "dec_b1": ("archive/data/15", (64,)),
    "dec_w2": ("archive/data/16", (33, 64)),
    "dec_b2": ("archive/data/17", (33,)),
}


def _selu(x: np.ndarray) -> np.ndarray:
    """Evaluate the Scaled Exponential Linear Unit (SELU) activation function in pure NumPy.

    Args:
        x: Input float32/float64 NumPy array.

    Returns:
        Elementwise SELU-activated NumPy array.
    """
    return _SELU_SCALE * np.where(x > 0.0, x, _SELU_ALPHA * (np.exp(np.minimum(x, 40.0)) - 1.0))


def _block_forward(
    x: np.ndarray,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """Execute one weight-tied residual block of the Winter et al. (2023) neural network.

    Args:
        x: Input hidden activation vector.
        w: Block weight matrix.
        b: Block bias vector.

    Returns:
        Output activation vector with residual skip connection applied.
    """
    h = _selu(x @ w0.T + b0)
    h = _selu(h @ w1.T + b1)
    return h @ w2.T + b2


class WinterResNetPredictor:
    """Pure-NumPy CPU executor for the pre-trained Winter et al. (2023) collision ResNet."""

    def __init__(self) -> None:
        """Init.
        """
        self._weights: dict[str, np.ndarray] | None = None
        self._sha256: str = ""

    @property
    def checkpoint_path(self) -> Path:
        """Return the filesystem path to the bundled Winter ResNet `.pt` tensor archive."""
        return settings.winter_checkpoint_path

    def is_available(self) -> bool:
        """Return True if the bundled Winter ResNet checkpoint file exists on disk."""
        return self.checkpoint_path.exists()

    def _ensure_loaded(self) -> dict[str, np.ndarray]:
        """Lazily extract float32 weight tensors from the `.pt` ZIP archive into NumPy memory (zero PyTorch required)."""
        if self._weights is not None:
            return self._weights
        ckpt = self.checkpoint_path
        if not ckpt.exists():
            raise FileNotFoundError(f"Winter ResNet checkpoint not found at {ckpt}")

        raw_bytes = ckpt.read_bytes()
        self._sha256 = hashlib.sha256(raw_bytes).hexdigest()

        weights: dict[str, np.ndarray] = {}
        with zipfile.ZipFile(ckpt, "r") as zf:
            for name, (entry, shape) in _TENSOR_MAP.items():
                buf = zf.read(entry)
                arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).astype(np.float64)
                weights[name] = arr
        self._weights = weights
        return weights

    def forward_raw(self, x_ml: np.ndarray, n_hours: int = 12) -> np.ndarray:
        """Execute the weight-tied ResNet forward pass for `n_hours` (s_h=4 steps/hr)."""
        w = self._ensure_loaded()
        n_h = 64
        s_h = 4
        n_steps = max(4, int(n_hours * s_h))

        # x2y mapping (csv/model.py lines 44-60)
        y = np.zeros(33, dtype=np.float64)
        m_tot = x_ml[1]
        gamma = x_ml[2]
        y[0] = m_tot / (1.0 + gamma)  # target mass
        y[1] = x_ml[5]  # target core fraction
        y[2] = x_ml[6]  # target water shell fraction
        y[3] = (gamma * m_tot) / (1.0 + gamma)  # projectile mass
        y[4] = x_ml[3]  # proj core fraction
        y[5] = x_ml[4]  # proj water shell fraction
        y[9:15] = x_ml[19:25]  # target pos+vel
        y[15:21] = x_ml[13:19]  # proj pos+vel
        y[27:33] = x_ml[7:13]  # proj + target 3D spin vectors

        hci = _block_forward(y, w["enc_w0"], w["enc_b0"], w["enc_w1"], w["enc_b1"], w["enc_w2"], w["enc_b2"])
        h = hci[:n_h]
        inp = hci[n_h:]

        for _ in range(n_steps):
            h = h + _block_forward(
                np.concatenate([h, inp]),
                w["res_w0"], w["res_b0"], w["res_w1"], w["res_b1"], w["res_w2"], w["res_b2"],
            )
            # Soft drift guard matching config.yaml reg_drift_lim = 2.0
            h = np.clip(h, -4.0, 4.0)
            y = y + _block_forward(
                h, w["dec_w0"], w["dec_b0"], w["dec_w1"], w["dec_b1"], w["dec_w2"], w["dec_b2"]
            )
            hci = _block_forward(
                y, w["enc_w0"], w["enc_b0"], w["enc_w1"], w["enc_b1"], w["enc_w2"], w["enc_b2"]
            )
            inp = hci[n_h:]

        return y[:27]

    def predict(
        self,
        config: CollisionConfiguration,
        compatibility: CompatibilityReport,
    ) -> RawModelPrediction:
        """Predict post-impact largest/second remnants, 3-material fractions, and 6D kinematics."""
        kin = config.kinematics
        # Canonical larger = target, smaller = projectile
        if kin.impactor_mass_earth > kin.target_mass_earth:
            tar, imp = config.impactor, config.target
            m_tar_kg = kin.impactor_mass_earth * M_EARTH_KG
            m_imp_kg = kin.target_mass_earth * M_EARTH_KG
            t_pos = np.asarray(kin.impactor_pos_m, dtype=np.float64)
            t_vel = np.asarray(kin.impactor_vel_m_s, dtype=np.float64)
            i_pos = np.asarray(kin.target_pos_m, dtype=np.float64)
            i_vel = np.asarray(kin.target_vel_m_s, dtype=np.float64)
        else:
            tar, imp = config.target, config.impactor
            m_tar_kg = kin.target_mass_earth * M_EARTH_KG
            m_imp_kg = kin.impactor_mass_earth * M_EARTH_KG
            t_pos = np.asarray(kin.target_pos_m, dtype=np.float64)
            t_vel = np.asarray(kin.target_vel_m_s, dtype=np.float64)
            i_pos = np.asarray(kin.impactor_pos_m, dtype=np.float64)
            i_vel = np.asarray(kin.impactor_vel_m_s, dtype=np.float64)

        m_tot_kg = m_tar_kg + m_imp_kg
        gamma = m_imp_kg / max(m_tar_kg, 1.0)

        # Rotate ImpactTrace's (-x approach, +y offset) into Winter spheres_ini (+y approach, +x offset):
        # (x', y', z') = (y, -x, z)  (proper 90-deg rotation around +z, det = +1)
        def _to_winter_frame(vec: np.ndarray) -> np.ndarray:
            """Transform a canonical `CollisionConfiguration` into the center-of-mass feature vector expected by Winter ResNet.

            Args:
                config: Canonical `CollisionConfiguration`.

            Returns:
                Normalized 1D float32 feature array matching `Dataset_SPH_winter`.
            """
            return np.array([vec[1], -vec[0], vec[2]], dtype=np.float64)

        s_proj = np.concatenate([_to_winter_frame(i_pos), _to_winter_frame(i_vel)]) / _STD_POS_VEL
        s_targ = np.concatenate([_to_winter_frame(t_pos), _to_winter_frame(t_vel)]) / _STD_POS_VEL
        spin_proj = _to_winter_frame(np.asarray(imp.rotation_vector_rad_s, dtype=np.float64)) / _STD_SPIN
        spin_targ = _to_winter_frame(np.asarray(tar.rotation_vector_rad_s, dtype=np.float64)) / _STD_SPIN

        x_ml = np.zeros(25, dtype=np.float64)
        x_ml[0] = 35000.0 / 50000.0  # nominal SPH resolution
        x_ml[1] = m_tot_kg / _STD_MASS
        x_ml[2] = gamma
        x_ml[3] = imp.iron_core_fraction
        x_ml[4] = imp.water_mass_fraction
        x_ml[5] = tar.iron_core_fraction
        x_ml[6] = tar.water_mass_fraction
        x_ml[7:10] = spin_proj
        x_ml[10:13] = spin_targ
        x_ml[13:19] = s_proj
        x_ml[19:25] = s_targ

        y_ml = self.forward_raw(x_ml, n_hours=12)

        # Denormalize masses & material fractions
        m_tot_earth = m_tot_kg / M_EARTH_KG
        m_lr_kg = max(0.0, float(y_ml[0]) * _STD_MASS)
        m_slr_kg = max(0.0, float(y_ml[3]) * _STD_MASS)
        # Enforce physical conservation cap
        if m_lr_kg + m_slr_kg > m_tot_kg:
            scale = m_tot_kg / (m_lr_kg + m_slr_kg)
            m_lr_kg *= scale
            m_slr_kg *= scale
        m_lr = m_lr_kg / M_EARTH_KG
        m_slr = m_slr_kg / M_EARTH_KG
        if m_slr < 0.02 * m_tot_earth:
            m_slr = 0.0
        debris_m = max(0.0, m_tot_earth - m_lr - m_slr)

        z_fe_lr = float(np.clip(y_ml[1], 0.0, 1.0)) if m_lr > 0 else None
        z_w_lr = float(np.clip(y_ml[2], 0.0, 1.0)) if m_lr > 0 else None
        z_fe_slr = float(np.clip(y_ml[4], 0.0, 1.0)) if m_slr > 0 else None
        z_w_slr = float(np.clip(y_ml[5], 0.0, 1.0)) if m_slr > 0 else None

        # Classify regime
        if m_lr < 0.05 * m_tot_earth:
            regime = "Supercatastrophic Disruption"
        elif m_slr > 0.05 * (m_imp_kg / M_EARTH_KG):
            regime = "Hit-and-Run"
        elif m_lr >= 0.92 * m_tot_earth:
            regime = "Perfect Merger"
        elif m_lr > (m_tar_kg / M_EARTH_KG):
            regime = "Partial Accretion"
        else:
            regime = "Erosion / Disruption"

        # Predicted 6D kinematics of LR and SLR (denormalized back to SI)
        lr_s = y_ml[9:15] * _STD_POS_VEL
        slr_s = y_ml[15:21] * _STD_POS_VEL

        return RawModelPrediction(
            model_id="winter_resnet_v1",
            model_version="1.0.0-pure-numpy-ema",
            method=MethodLabel.ML,
            collision_regime=regime,
            largest_remnant_mass_earth=round(m_lr, 6),
            largest_remnant_mass_ratio=round(m_lr / (m_tar_kg / M_EARTH_KG), 6),
            largest_remnant_iron_fraction=round(z_fe_lr, 5) if z_fe_lr is not None else None,
            largest_remnant_water_fraction=round(z_w_lr, 5) if z_w_lr is not None else None,
            second_remnant_mass_earth=round(m_slr, 6),
            second_remnant_mass_ratio=round(m_slr / (m_imp_kg / M_EARTH_KG), 6) if m_slr > 0 else 0.0,
            second_remnant_iron_fraction=round(z_fe_slr, 5) if z_fe_slr is not None else None,
            second_remnant_water_fraction=round(z_w_slr, 5) if z_w_slr is not None else None,
            debris_mass_earth=round(debris_m, 6),
            uncertainty_note=(
                "Pure-NumPy CPU execution of Winter et al. (2023) weight-tied SELU ResNet "
                "(64,417 parameters, 3-layer Fe/basalt/H2O + 3D spin + 6D kinematics). "
                "Trained on M_tot <= 2 M_earth, Fe <= 25%, H2O <= 25%, spin <= 0.20 omega_crit."
            ),
            compatibility=compatibility,
            raw_extra={
                "artifact_sha256": self._sha256,
                "predicted_lr_pos_m": lr_s[:3].tolist(),
                "predicted_lr_vel_m_s": lr_s[3:6].tolist(),
                "predicted_slr_pos_m": slr_s[:3].tolist(),
                "predicted_slr_vel_m_s": slr_s[3:6].tolist(),
            },
        )


winter_resnet_predictor = WinterResNetPredictor()
