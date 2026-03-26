"""
Generates synthetic candidate profiles for training.
Both legit and fraudulent - fraudulent ones mimic the "ChatGPT expert" pattern.
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# skills that tend to go together in real careers
SKILL_CLUSTERS = {
    "frontend": [
        "HTML", "CSS", "JavaScript", "React", "Vue", "Angular",
        "TypeScript", "Webpack", "Sass", "Next.js"
    ],
    "backend": [
        "Python", "Java", "Node.js", "Django", "Flask", "Spring",
        "Express", "REST APIs", "GraphQL", "Go"
    ],
    "devops": [
        "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
        "CI/CD", "Jenkins", "Ansible", "Linux"
    ],
    "data": [
        "SQL", "Pandas", "NumPy", "Spark", "Airflow", "ETL",
        "Data Modeling", "PostgreSQL", "MongoDB", "Redis"
    ],
    "ml": [
        "TensorFlow", "PyTorch", "Scikit-learn", "NLP",
        "Computer Vision", "MLOps", "Feature Engineering",
        "Model Deployment", "Hugging Face", "LLMs"
    ],
}

# Career paths that make sense - each entry is a sequence of clusters
# a person would naturally move through over 3-4 years.
CAREER_PATHS = [
    ["frontend", "frontend", "backend"],
    ["backend", "backend", "devops"],
    ["data", "data", "ml"],
    ["backend", "data", "ml"],
    ["frontend", "backend", "devops"],
    ["backend", "backend", "backend"],
    ["ml", "ml", "ml"],
]

TITLE_PROGRESSIONS = {
    "frontend": ["Junior Frontend Dev", "Frontend Developer", "Senior Frontend Engineer"],
    "backend": ["Junior Developer", "Software Engineer", "Senior Software Engineer"],
    "devops": ["Junior DevOps", "DevOps Engineer", "Senior DevOps / SRE"],
    "data": ["Data Analyst", "Data Engineer", "Senior Data Engineer"],
    "ml": ["ML Intern", "ML Engineer", "Senior ML Engineer"],
}


@dataclass
class ProfileSnapshot:
    """A point-in-time snapshot of someone's professional profile."""
    date: str
    title: str
    skills: List[str]
    skill_cluster: str  # which domain this snapshot belongs to


@dataclass
class ScreeningAnswer:
    """
    Statistical features of a screening answer.
    We don't generate actual text — we model the measurable properties
    that distinguish real expert answers from LLM-assisted ones.
    """
    topic: str
    personal_anecdotes: int
    specific_tools: int
    version_references: int
    generic_statements: int
    first_person_usage: int
    depth_score: float
    consistency_score: float


@dataclass
class Candidate:
    id: str
    is_fraudulent: bool
    profile_snapshots: List[ProfileSnapshot]
    screening_answers: List[ScreeningAnswer]
    github_repos: int
    github_contributions: int
    relevant_repos: int
    stackoverflow_reputation: int
    endorsements_colleagues: int
    endorsements_recruiters: int
    endorsements_unknown: int
    years_experience_claimed: int


def _make_legit(cid: str) -> Candidate:
    """legit candidate — gradual growth, specific answers, real cross-refs"""
    path = random.choice(CAREER_PATHS)
    years = len(path)

    snapshots = []
    acc_skills = []
    for i, cluster in enumerate(path):
        pool = [s for s in SKILL_CLUSTERS[cluster] if s not in acc_skills]
        new = random.sample(pool, k=min(random.randint(2, 4), len(pool)))
        acc_skills.extend(new)

        titles = TITLE_PROGRESSIONS.get(cluster, TITLE_PROGRESSIONS["backend"])
        snapshots.append(ProfileSnapshot(
            date=f"{2021 + i}-01",
            title=titles[min(i, len(titles) - 1)],
            skills=list(acc_skills),
            skill_cluster=cluster,
        ))

    # answers — strong in their domain, weaker outside it
    primary = path[-1]
    answers = []
    for topic in SKILL_CLUSTERS.keys():
        strong = (topic == primary)
        answers.append(ScreeningAnswer(
            topic=topic,
            personal_anecdotes=random.randint(2, 5) if strong else random.randint(0, 1),
            specific_tools=random.randint(3, 6) if strong else random.randint(0, 2),
            version_references=random.randint(1, 3) if strong else 0,
            generic_statements=random.randint(0, 2) if strong else random.randint(2, 5),
            first_person_usage=random.randint(3, 7) if strong else random.randint(0, 2),
            depth_score=random.uniform(0.7, 1.0) if strong else random.uniform(0.1, 0.4),
            consistency_score=random.uniform(0.8, 1.0),
        ))

    return Candidate(
        id=cid, is_fraudulent=False,
        profile_snapshots=snapshots,
        screening_answers=answers,
        github_repos=random.randint(5, 40),
        github_contributions=random.randint(50, 500),
        relevant_repos=random.randint(2, 15),
        stackoverflow_reputation=random.randint(100, 5000),
        endorsements_colleagues=random.randint(5, 20),
        endorsements_recruiters=random.randint(0, 3),
        endorsements_unknown=random.randint(0, 2),
        years_experience_claimed=years + random.randint(0, 2),
    )


def _make_fraud(cid: str) -> Candidate:
    """
    fraudulent candidate — the "chatgpt expert" type.
    sudden skill jumps, generic answers, no real footprint online.
    """
    orig_cluster = random.choice(["frontend", "data", "backend"])
    target = random.choice(["ml", "devops", "backend"])

    orig_skills = random.sample(SKILL_CLUSTERS[orig_cluster], k=random.randint(2, 4))
    # the suspicious jump — way too many skills from a totally different domain
    fake_skills = random.sample(SKILL_CLUSTERS[target], k=random.randint(6, 9))
    bonus = random.choice([c for c in SKILL_CLUSTERS if c not in [orig_cluster, target]])
    bonus_skills = random.sample(SKILL_CLUSTERS[bonus], k=random.randint(2, 4))

    snapshots = [
        ProfileSnapshot(
            date="2022-01",
            title=TITLE_PROGRESSIONS[orig_cluster][0],
            skills=orig_skills,
            skill_cluster=orig_cluster,
        ),
        ProfileSnapshot(
            date="2023-06",
            title=TITLE_PROGRESSIONS[target][-1],  # straight to senior lol
            skills=orig_skills + fake_skills + bonus_skills,
            skill_cluster=target,
        ),
    ]

    # answers are the giveaway — uniformly "okay" but no real depth anywhere
    answers = []
    for topic in SKILL_CLUSTERS.keys():
        answers.append(ScreeningAnswer(
            topic=topic,
            personal_anecdotes=random.randint(0, 1),
            specific_tools=random.randint(1, 3),
            version_references=0,  # never specific about versions
            generic_statements=random.randint(4, 8),
            first_person_usage=random.randint(0, 2),
            depth_score=random.uniform(0.4, 0.7),  # flat across everything
            consistency_score=random.uniform(0.4, 0.8),
        ))

    return Candidate(
        id=cid, is_fraudulent=True,
        profile_snapshots=snapshots,
        screening_answers=answers,
        github_repos=random.randint(0, 5),
        github_contributions=random.randint(0, 30),
        relevant_repos=random.randint(0, 1),
        stackoverflow_reputation=random.randint(0, 200),
        endorsements_colleagues=random.randint(0, 3),
        endorsements_recruiters=random.randint(3, 10),
        endorsements_unknown=random.randint(2, 8),
        years_experience_claimed=random.randint(3, 7),
    )


def generate_dataset(n_candidates=200, fraud_ratio=0.35, seed=42):
    """makes a mix of legit and fraud candidates, shuffled"""
    random.seed(seed)
    np.random.seed(seed)

    n_fraud = int(n_candidates * fraud_ratio)
    n_legit = n_candidates - n_fraud

    candidates = []
    for i in range(n_legit):
        candidates.append(_make_legit(f"legit_{i:04d}"))
    for i in range(n_fraud):
        candidates.append(_make_fraud(f"fraud_{i:04d}"))

    random.shuffle(candidates)
    return candidates
