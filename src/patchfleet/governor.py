"""Runtime conformal governor integrating the installed `stopcast` package.

Wraps `stopcast`'s zero-pickle two-sided selection-safe conformal models, online
Adaptive Conformal Inference (ACI) recalibrator, trajectory parsers, and
non-destructive Git checkpointing into a clean runtime API for patchfleet.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
from stopcast.checkpoint import (
    CheckpointRecord,
    create_checkpoint,
    list_checkpoints,
    restore_checkpoint,
)
from stopcast.conformal import OnlineACIRecalibrator
from stopcast.features import extract_trajectory_features
from stopcast.model import TwoSidedStopcastBundle
from stopcast.parsers import load_trajectory_file
from stopcast.watcher import TrajectoryAnalysis, analyze_trajectory

from patchfleet.models import GovernorAction, SupervisorDecision


def load_stopcast_bundle(bundle_path: str | Path | None = None) -> TwoSidedStopcastBundle:
    """Load a custom stopcast bundle or the packaged zero-pickle JSON conformal model."""
    if bundle_path is not None:
        p = Path(bundle_path)
        if not p.exists():
            raise FileNotFoundError(f"Stopcast conformal bundle not found: {p}")
        return TwoSidedStopcastBundle.load(p)

    pkg_resource = resources.files("stopcast.data").joinpath("default_conformal.json")
    with resources.as_file(pkg_resource) as default_path:
        return TwoSidedStopcastBundle.load(default_path)


class StopcastGovernor:
    """Selection-safe conformal supervisor for patchfleet migration & repair loops."""

    def __init__(
        self,
        bundle_path: str | Path | None = None,
        *,
        alpha: float = 0.05,
        alpha_positive: float | None = None,
        enable_aci: bool = False,
        aci_gamma: float = 0.02,
        aci_window_size: int = 200,
    ) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if alpha_positive is not None and not (0.0 <= alpha_positive <= 1.0):
            raise ValueError(f"alpha_positive must be in [0.0, 1.0], got {alpha_positive}")

        self.bundle: TwoSidedStopcastBundle = load_stopcast_bundle(bundle_path)
        self.alpha: float = float(alpha)
        self.alpha_positive: float | None = (
            float(alpha_positive) if alpha_positive is not None else None
        )
        self.enable_aci: bool = bool(enable_aci)
        self.aci: OnlineACIRecalibrator | None = None
        if self.enable_aci:
            self.aci = OnlineACIRecalibrator(
                target_alpha=self.alpha,
                gamma=aci_gamma,
                window_size=aci_window_size,
                min_step=self.bundle.abort_calibrator.min_step,
                ema_beta=self.bundle.abort_calibrator.ema_beta,
            )

    @property
    def effective_alpha(self) -> float:
        """Current target false-abort rate (tracks online ACI alpha_t when enabled)."""
        if self.aci is not None:
            return float(np.clip(self.aci.alpha_t, 1e-4, 0.99))
        return self.alpha

    def evaluate_trace(
        self,
        trace_path: str | Path,
        *,
        repo_path: str | Path | None = None,
        step_idx: int = 0,
    ) -> SupervisorDecision:
        """Evaluate an agent JSONL/JSON trace with selection-safe conformal bounds.

        Creates a non-destructive `stopcast` Git checkpoint when tests pass (or the
        positive conformal readiness guard triggers) and `repo_path` is provided.
        """
        tpath = Path(trace_path)
        repo = Path(repo_path) if repo_path is not None else None

        traj = load_trajectory_file(tpath)
        analysis: TrajectoryAnalysis = analyze_trajectory(
            traj,
            bundle=self.bundle,
            alpha_abort=self.effective_alpha,
            alpha_positive=self.alpha_positive,
        )

        if analysis.n_steps == 0 or not analysis.decisions:
            return SupervisorDecision(
                step_idx=step_idx,
                action="continue",
                fail_score=0.0,
                threshold=float(self.bundle.abort_calibrator.threshold),
                p_value=1.0,
                rollback_step=None,
                checkpoint_sha=None,
                reason="empty_trace",
            )

        last_dec = analysis.decisions[-1]
        last_step = traj.steps[-1]
        effective_step = max(step_idx, last_step.step_idx)

        abort_cal = self.bundle.abort_calibrator
        active_threshold = float(last_dec.fail_threshold)
        abort_step = analysis.first_abort_step
        rollback_step = (
            last_dec.rollback_step if last_dec.rollback_step is not None else analysis.rollback_step
        )

        # If online ACI has warmed up across a batch of repos, apply its adapted threshold.
        if self.aci is not None and len(self.aci.recent_resolved_max) >= 10:
            aci_threshold = float(self.aci.current_threshold(active_threshold))
            active_threshold = aci_threshold
            eval_decisions = [d for d in analysis.decisions if d.step_idx >= abort_cal.min_step]
            breached = [d for d in eval_decisions if d.fail_score > active_threshold]
            if breached:
                abort_step = breached[0].step_idx
                fail_probs = np.asarray([d.fail_prob for d in analysis.decisions], dtype=np.float64)
                attr = abort_cal.attribute_rollback_step(fail_probs, abort_step)
                rollback_step = int(attr["rollback_step"])
            else:
                abort_step = None
                rollback_step = None

        # Negative side: selection-safe conformal abort takes precedence.
        if abort_step is not None:
            abort_dec = analysis.decisions[abort_step]
            fail_score = float(max(last_dec.fail_score, abort_dec.fail_score))
            p_value = float(last_dec.fail_p_value)
            reasons = list(analysis.final_reasons) or list(abort_dec.reasons)
            diag = "; ".join(reasons) if reasons else "conformal failure threshold breached"
            return SupervisorDecision(
                step_idx=effective_step,
                action="abort",
                fail_score=fail_score,
                threshold=active_threshold,
                p_value=p_value,
                rollback_step=rollback_step,
                checkpoint_sha=None,
                reason=(
                    f"conformal_abort (p={p_value:.4f}, score={fail_score:.3f} > "
                    f"{active_threshold:.3f}): {diag}"
                ),
            )

        # Positive side: snapshot non-destructive Git checkpoint on green tests or positive guard.
        tests_green = last_step.test_outcome == "pass"
        positive_ready = last_dec.decision == "checkpoint"
        if tests_green or positive_ready:
            ckpt_reason = "tests_green" if tests_green else "conformal_positive_ready"
            checkpoint_sha: str | None = None
            if repo is not None:
                rec: CheckpointRecord | None = create_checkpoint(
                    repo,
                    step_idx=effective_step,
                    reason=ckpt_reason,
                )
                if rec is not None:
                    checkpoint_sha = rec.sha
            reasons = list(analysis.final_reasons)
            detail = f"{ckpt_reason}: {'; '.join(reasons)}" if reasons else ckpt_reason
            action: GovernorAction = "checkpoint"
            return SupervisorDecision(
                step_idx=effective_step,
                action=action,
                fail_score=float(last_dec.fail_score),
                threshold=active_threshold,
                p_value=float(last_dec.fail_p_value),
                rollback_step=None,
                checkpoint_sha=checkpoint_sha,
                reason=detail,
            )

        diag = "; ".join(analysis.final_reasons) if analysis.final_reasons else "healthy"
        return SupervisorDecision(
            step_idx=effective_step,
            action="continue",
            fail_score=float(last_dec.fail_score),
            threshold=active_threshold,
            p_value=float(last_dec.fail_p_value),
            rollback_step=None,
            checkpoint_sha=None,
            reason=diag,
        )

    def record_outcome(self, trace_path: str | Path, *, resolved: bool) -> float | None:
        """Feed a completed repo's ground-truth outcome into cross-repo Online ACI.

        Returns the updated `alpha_t` when `enable_aci=True`, else `None`.
        """
        if self.aci is None:
            return None
        traj = load_trajectory_file(Path(trace_path))
        X, _ = extract_trajectory_features(traj, exclude_finish=False)
        fail_probs = self.bundle.predict_fail_probs(X)
        self.aci.evaluate_and_update(
            fail_probs,
            resolved=resolved,
            fallback_threshold=float(self.bundle.abort_calibrator.threshold),
        )
        return float(self.aci.alpha_t)

    def rollback_to_last_checkpoint(self, repo_path: str | Path) -> str | None:
        """Restore the latest `stopcast` Git checkpoint in `repo_path`, if one exists."""
        repo = Path(repo_path)
        checkpoints = list_checkpoints(repo)
        if not checkpoints:
            return None
        latest = checkpoints[-1]
        restore_checkpoint(repo, latest.sha)
        return latest.sha

    @staticmethod
    def estimate_tokens_saved(
        aborted_at_step: int,
        max_steps: int,
        avg_tokens_per_step: float = 1200.0,
    ) -> float:
        """Estimate tokens saved by halting a doomed repair loop before `max_steps`."""
        remaining_steps = max(0, int(max_steps) - max(0, int(aborted_at_step)))
        return float(remaining_steps) * max(0.0, float(avg_tokens_per_step))
