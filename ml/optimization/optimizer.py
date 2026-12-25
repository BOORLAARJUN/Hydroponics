"""Rule-constrained reactive & proactive nutrient optimization with safety limits."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class CropTargetRanges:
    crop_type: str
    tds_min: float
    tds_max: float
    ph_min: float
    ph_max: float
    ec_min: float
    ec_max: float
    max_tds_step_ppm: float = 150.0
    max_ph_step: float = 0.5
    max_ec_step: float = 0.3


CROP_TARGET_DEFAULTS: Dict[str, CropTargetRanges] = {
    "Lettuce (Hydroponic)": CropTargetRanges(
        crop_type="Lettuce (Hydroponic)",
        tds_min=560.0,
        tds_max=840.0,
        ph_min=5.5,
        ph_max=6.5,
        ec_min=1.2,
        ec_max=1.8,
    ),
    "Batavia Lettuce (NFT)": CropTargetRanges(
        crop_type="Batavia Lettuce (NFT)",
        tds_min=600.0,
        tds_max=900.0,
        ph_min=5.5,
        ph_max=6.5,
        ec_min=1.2,
        ec_max=2.0,
    ),
    "Lettuce (Aquaponic)": CropTargetRanges(
        crop_type="Lettuce (Aquaponic)",
        tds_min=250.0,
        tds_max=500.0,
        ph_min=6.4,
        ph_max=7.2,
        ec_min=0.5,
        ec_max=1.0,
    ),
}


@dataclass
class RecommendationItem:
    parameter: str
    action: str  # MONITOR | ADD_NUTRIENTS | DILUTE_WATER | PH_UP | PH_DOWN
    trigger_mode: str  # reactive | proactive
    severity: str  # normal | warning | critical
    current_value: Optional[float]
    predicted_value: Optional[float]
    target_min: float
    target_max: float
    explanation: str
    safety_constraints: List[str]
    dosing_note: str


@dataclass
class OptimizationResult:
    crop_type: str
    overall_status: str  # optimal | attention_needed | action_required
    recommendations: List[RecommendationItem]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "crop_type": self.crop_type,
            "overall_status": self.overall_status,
            "recommendations": [asdict(r) for r in self.recommendations],
        }


class NutrientOptimizer:
    """Evaluates current (reactive) and forecasted (proactive) water quality against crop targets."""

    def __init__(
        self,
        targets: Optional[CropTargetRanges] = None,
        validated_dosing_profile: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.targets = targets or CROP_TARGET_DEFAULTS["Lettuce (Hydroponic)"]
        self.validated_dosing_profile = validated_dosing_profile

    def _dosing_guidance(self, action: str) -> str:
        if self.validated_dosing_profile and self.validated_dosing_profile.get("validated"):
            conc = self.validated_dosing_profile.get("stock_concentration_info", "configured profile")
            vol = self.validated_dosing_profile.get("reservoir_volume_l", "unknown")
            return (
                f"Apply staged {action.lower().replace('_', ' ')} using validated profile "
                f"({conc}, reservoir {vol} L) and re-measure after 15 minutes."
            )
        return (
            "Exact chemical dose (mL/g) is intentionally omitted because validated nutrient "
            "stock composition, concentration, and reservoir volume are not configured."
        )

    def _evaluate_param(
        self,
        param: str,
        unit: str,
        curr: Optional[float],
        pred: Optional[float],
        tmin: float,
        tmax: float,
        low_action: str,
        high_action: str,
        max_step: float,
    ) -> Optional[RecommendationItem]:
        if curr is None and pred is None:
            return None

        # 1. Reactive check on current measured condition
        if curr is not None and (curr < tmin or curr > tmax):
            is_low = curr < tmin
            action = low_action if is_low else high_action
            delta = (tmin - curr) if is_low else (curr - tmax)
            severity = "critical" if delta > max_step else "warning"
            bound_str = f"below minimum {tmin} {unit}" if is_low else f"above maximum {tmax} {unit}"
            return RecommendationItem(
                parameter=param,
                action=action,
                trigger_mode="reactive",
                severity=severity,
                current_value=round(curr, 3),
                predicted_value=round(pred, 3) if pred is not None else None,
                target_min=tmin,
                target_max=tmax,
                explanation=(
                    f"Current {param} ({curr:.2f} {unit}) is {bound_str} for {self.targets.crop_type}."
                ),
                safety_constraints=[
                    f"Maximum single-step adjustment capped at {max_step} {unit}.",
                    "Wait at least 15 minutes for full mixing before re-dosing.",
                ],
                dosing_note=self._dosing_guidance(action),
            )

        # 2. Proactive check on forecasted future condition
        if pred is not None and (pred < tmin or pred > tmax):
            is_low = pred < tmin
            action = low_action if is_low else high_action
            delta = (tmin - pred) if is_low else (pred - tmax)
            severity = "warning" if delta <= max_step else "critical"
            bound_str = f"below minimum {tmin} {unit}" if is_low else f"above maximum {tmax} {unit}"
            return RecommendationItem(
                parameter=param,
                action=action,
                trigger_mode="proactive",
                severity=severity,
                current_value=round(curr, 3) if curr is not None else None,
                predicted_value=round(pred, 3),
                target_min=tmin,
                target_max=tmax,
                explanation=(
                    f"Forecasted {param} ({pred:.2f} {unit}) is projected to drift {bound_str}. "
                    f"Proactive adjustment recommended to prevent nutrient stress."
                ),
                safety_constraints=[
                    f"Maximum single-step adjustment capped at {max_step} {unit}.",
                    "Verify sensor reading before applying proactive intervention.",
                ],
                dosing_note=self._dosing_guidance(action),
            )

        # 3. Within target range -> Monitor
        return RecommendationItem(
            parameter=param,
            action="MONITOR",
            trigger_mode="proactive" if pred is not None else "reactive",
            severity="normal",
            current_value=round(curr, 3) if curr is not None else None,
            predicted_value=round(pred, 3) if pred is not None else None,
            target_min=tmin,
            target_max=tmax,
            explanation=f"{param} is within optimal target range [{tmin}, {tmax}] {unit}.",
            safety_constraints=["Continue routine monitoring."],
            dosing_note="No chemical intervention required.",
        )

    def evaluate(
        self,
        current: Dict[str, Optional[float]],
        predicted: Dict[str, Optional[float]],
    ) -> OptimizationResult:
        """Run reactive + proactive evaluation across available parameters."""
        recs: List[RecommendationItem] = []

        r_tds = self._evaluate_param(
            param="TDS",
            unit="ppm",
            curr=current.get("tds_ppm"),
            pred=predicted.get("tds_ppm"),
            tmin=self.targets.tds_min,
            tmax=self.targets.tds_max,
            low_action="ADD_NUTRIENTS",
            high_action="DILUTE_WATER",
            max_step=self.targets.max_tds_step_ppm,
        )
        if r_tds:
            recs.append(r_tds)

        r_ph = self._evaluate_param(
            param="pH",
            unit="pH",
            curr=current.get("ph"),
            pred=predicted.get("ph"),
            tmin=self.targets.ph_min,
            tmax=self.targets.ph_max,
            low_action="PH_UP",
            high_action="PH_DOWN",
            max_step=self.targets.max_ph_step,
        )
        if r_ph:
            recs.append(r_ph)

        r_ec = self._evaluate_param(
            param="EC",
            unit="mS/cm",
            curr=current.get("ec_ms_cm"),
            pred=predicted.get("ec_ms_cm"),
            tmin=self.targets.ec_min,
            tmax=self.targets.ec_max,
            low_action="ADD_NUTRIENTS",
            high_action="DILUTE_WATER",
            max_step=self.targets.max_ec_step,
        )
        if r_ec:
            recs.append(r_ec)

        severities = {r.severity for r in recs}
        if "critical" in severities:
            status = "action_required"
        elif "warning" in severities:
            status = "attention_needed"
        else:
            status = "optimal"

        return OptimizationResult(
            crop_type=self.targets.crop_type,
            overall_status=status,
            recommendations=recs,
        )
