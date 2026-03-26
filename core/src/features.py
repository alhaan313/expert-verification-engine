"""
Feature extraction — pulls out the signals that matter from candidate profiles.

Three main categories:
  1. profile velocity (how fast did they add skills)
  2. answer specificity (do they sound like a real person or a textbook)
  3. cross-reference consistency (does their github/SO back up their claims)

Features get revealed progressively when the agent chooses to INVESTIGATE.
"""

import numpy as np
from core.src.data_generator import Candidate, SKILL_CLUSTERS


# which domains naturally lead into each other
_ADJACENCY = {
    "frontend": {"frontend", "backend"},
    "backend": {"backend", "frontend", "devops", "data"},
    "devops": {"devops", "backend"},
    "data": {"data", "backend", "ml"},
    "ml": {"ml", "data", "backend"},
}


def _profile_velocity(c: Candidate) -> float:
    """how abruptly did skills change? big jumps = suspicious"""
    snaps = c.profile_snapshots
    if len(snaps) < 2:
        return 0.5

    max_jump = 0
    for i in range(1, len(snaps)):
        prev = set(snaps[i-1].skills)
        curr = set(snaps[i].skills)
        max_jump = max(max_jump, len(curr - prev))

    # 0-3 new skills is normal, 8+ is sketchy
    return float(np.clip((max_jump - 3) / 6, 0, 1))


def _trajectory_coherence(c: Candidate) -> float:
    """do the skill transitions make sense? frontend -> k8s overnight doesn't."""
    snaps = c.profile_snapshots
    if len(snaps) < 2:
        return 0.5

    coherent = 0
    total = 0
    for i in range(1, len(snaps)):
        prev_c = snaps[i-1].skill_cluster
        curr_c = snaps[i].skill_cluster
        total += 1
        if curr_c in _ADJACENCY.get(prev_c, {prev_c}):
            coherent += 1

    return coherent / total if total > 0 else 0.5


def _answer_specificity(c: Candidate) -> float:
    """
    real experts talk about specific tools, versions, personal experiences.
    chatgpt experts give textbook-correct but generic answers.
    """
    if not c.screening_answers:
        return 0.5

    specific_total = 0
    generic_total = 0
    for a in c.screening_answers:
        # weighting anecdotes and version refs higher — they're harder to fake
        specific_total += (
            a.personal_anecdotes * 2 +
            a.specific_tools +
            a.version_references * 3 +
            a.first_person_usage
        )
        generic_total += a.generic_statements

    denom = specific_total + generic_total
    if denom == 0:
        return 0.5
    return float(np.clip(specific_total / denom, 0, 1))


def _depth_variance(c: Candidate) -> float:
    """
    real experts: deep in some areas, weak in others (high variance).
    fraud: uniformly mediocre everywhere (low variance).
    this is probably the most underrated signal imo.
    """
    if len(c.screening_answers) < 2:
        return 0.5

    depths = [a.depth_score for a in c.screening_answers]
    var = np.var(depths)
    return float(np.clip(var / 0.08, 0, 1))


def _cross_ref_consistency(c: Candidate) -> float:
    """checks if github/SO/endorsements actually back up what they claim"""
    gh_score = np.clip(c.github_contributions / 200, 0, 1)
    relevance = c.relevant_repos / max(c.github_repos, 1)
    so_score = np.clip(c.stackoverflow_reputation / 2000, 0, 1)

    total_end = c.endorsements_colleagues + c.endorsements_recruiters + c.endorsements_unknown
    colleague_ratio = c.endorsements_colleagues / total_end if total_end > 0 else 0

    score = 0.3 * gh_score + 0.25 * relevance + 0.15 * so_score + 0.3 * colleague_ratio
    return float(np.clip(score, 0, 1))


def _endorsement_quality(c: Candidate) -> float:
    """who's endorsing them — colleagues (good) or random recruiters (suspicious)"""
    total = c.endorsements_colleagues + c.endorsements_recruiters + c.endorsements_unknown
    if total == 0:
        return 0.0
    quality = (c.endorsements_colleagues * 1.0 +
               c.endorsements_recruiters * 0.3 +
               c.endorsements_unknown * 0.0) / total
    return float(quality)


def _timeline_consistency(c: Candidate) -> float:
    """does their claimed experience match their actual profile history length"""
    if not c.profile_snapshots or c.years_experience_claimed <= 0:
        return 0.5
    ratio = len(c.profile_snapshots) / c.years_experience_claimed
    return float(np.clip(ratio, 0, 1))


def _linguistic_naturalness(c: Candidate) -> float:
    """proxy — lots of first-person + anecdotes = natural, lots of generic = maybe AI"""
    if not c.screening_answers:
        return 0.5
    personal = sum(a.first_person_usage + a.personal_anecdotes for a in c.screening_answers)
    generic = sum(a.generic_statements for a in c.screening_answers)
    total = personal + generic
    return float(personal / total) if total > 0 else 0.5


def _response_consistency(c: Candidate) -> float:
    """average consistency across answers — contradictions = red flag"""
    if not c.screening_answers:
        return 0.5
    return float(np.mean([a.consistency_score for a in c.screening_answers]))


def extract_features(candidate: Candidate, investigation_level: int = 0) -> np.ndarray:
    """
    Builds the feature vector for the RL env.

    Level 0: 3 core signals (quick glance)
    Level 1: +3 deeper signals (first investigation)
    Level 2: +3 more (deep dive)

    Unrevealed features are 0. Last element is the investigation level itself.
    Total: 10 dimensions.
    """
    # always available
    feat_velocity = _profile_velocity(candidate)
    feat_specificity = _answer_specificity(candidate)
    feat_crossref = _cross_ref_consistency(candidate)

    # level 1 stuff
    feat_coherence = _trajectory_coherence(candidate) if investigation_level >= 1 else 0.0
    feat_depth_var = _depth_variance(candidate) if investigation_level >= 1 else 0.0
    feat_endorse = _endorsement_quality(candidate) if investigation_level >= 1 else 0.0

    # level 2
    feat_timeline = _timeline_consistency(candidate) if investigation_level >= 2 else 0.0
    feat_linguistic = _linguistic_naturalness(candidate) if investigation_level >= 2 else 0.0
    feat_resp_cons = _response_consistency(candidate) if investigation_level >= 2 else 0.0

    return np.array([
        feat_velocity,
        feat_specificity,
        feat_crossref,
        feat_coherence,
        feat_depth_var,
        feat_endorse,
        feat_timeline,
        feat_linguistic,
        feat_resp_cons,
        investigation_level / 2.0,  # normalized
    ], dtype=np.float32)
