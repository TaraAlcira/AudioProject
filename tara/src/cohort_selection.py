"""
Picks the exact set of recording-session ids to actually process, as
opposed to everything sbvoicedb's filters match.

Why this exists: sbvoicedb downloads one zip per pathology (all healthy
speakers, whether you want 50 or all of them), so the only lever for a
smaller/faster run is which SESSIONS get fed into feature extraction
afterwards, not the download itself. This also doubles as a real
modelling decision worth keeping: capping healthy near your biggest
disease class size is arguably better than training on a 7-to-1
imbalance, not just faster for a first pass.

Age-matching (why it was added): the healthy pool in SVD skews young
(mean age ~27, 73% under 30) regardless of how many of it you sample,
while every pathology class skews towards 40-70. A plain random or
sex-only-stratified healthy sample inherits that skew wholesale, and
at least one of the acoustic features that best separates healthy
from pathology (egg_cq_stddev) is itself correlated with age (r~0.44).
So an age-naive healthy sample lets the model partly solve "healthy
vs pathological" by learning "young vs old" instead of a genuine
voice-pathology signal, which will not generalise.

Exact age-distribution matching is not achievable at useful sample
sizes though: the 50-59/60-69/70+ buckets have only 22/21/4 healthy
speakers available in the whole database, so matching those buckets'
true share of the pathology population caps healthy at roughly 50
speakers, no better than before. select_session_ids therefore matches
age proportions as closely as the pool allows, taking every available
speaker in the buckets that are scarce and only subsampling the
buckets that have plenty (<30, 30-39), rather than failing or silently
reverting to a random sample once a bucket runs out.

Usage (as a library):
    from src.cohort_selection import select_session_ids
    ids = select_session_ids(disease_names=[...], n_healthy=50)
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbvoicedb import Pathology, RecordingSession, SbVoiceDb

from src.config import ADULTS_ONLY, MIN_ADULT_AGE, SINGLE_DIAGNOSIS_ONLY, SVD_CACHE_DIR

# Bucket edges used for age matching. [0, 30) is lumped together because
# the disease classes barely have anyone there; the pathology-heavy
# range above 40 is split finer since that is where matching matters.
AGE_BUCKET_EDGES = (0, 30, 40, 50, 60, 70, 200)
AGE_BUCKET_LABELS = ("<30", "30-39", "40-49", "50-59", "60-69", "70+")


def _age_bucket(age: int) -> str:
    for edge, label in zip(AGE_BUCKET_EDGES[1:], AGE_BUCKET_LABELS):
        if age < edge:
            return label
    return AGE_BUCKET_LABELS[-1]


def _allocate_with_availability_cap(
    target_props: dict[str, float], available: dict[str, int], n_total: int
) -> dict[str, int]:
    """
    Split n_total across buckets as close to target_props as possible,
    without ever asking a bucket for more than it has. Buckets that
    hit their availability ceiling hand their shortfall back to the
    remaining, still-uncapped buckets, redistributed in proportion to
    those buckets' own target share, repeating until nothing more can
    be moved. This is what lets scarce older buckets be taken in full
    while younger buckets absorb whatever those buckets could not
    supply, instead of either failing outright or quietly collapsing
    back to a random (age-blind) sample.
    """
    remaining_buckets = set(target_props)
    allocation = {b: 0 for b in target_props}
    remaining_n = n_total

    while remaining_buckets and remaining_n > 0:
        share_total = sum(target_props[b] for b in remaining_buckets)
        if share_total == 0:
            break
        progress = False
        for b in list(remaining_buckets):
            want = round(remaining_n * target_props[b] / share_total)
            give = min(want, available[b] - allocation[b])
            if give > 0:
                allocation[b] += give
                remaining_n -= give
                progress = True
            if allocation[b] >= available[b]:
                remaining_buckets.discard(b)
        if not progress:
            break  # nothing left any uncapped bucket could usefully take

    return allocation


def select_session_ids(
    disease_names: list[str],
    n_healthy: int | None = None,
    healthy_stratify_by_sex: bool = True,
    healthy_age_match: bool = True,
    seed: int = 42,
) -> list[int]:
    """
    :param disease_names: German pathology names to include in full (every
        matching single-diagnosis adult speaker).
    :param n_healthy: if set, subsample this many healthy speakers instead
        of using all of them. If None, includes every healthy speaker.
    :param healthy_stratify_by_sex: within each age bucket (or overall, if
        healthy_age_match is False), sample healthy speakers in roughly
        the bucket's own m/w proportion, rather than plain random.
    :param healthy_age_match: sample healthy speakers so their age-bucket
        proportions track the selected disease speakers' age-bucket
        proportions as closely as the available pool allows (see module
        docstring for why exact matching usually is not possible). If
        False, healthy speakers are sampled age-blind, as before.
    :param seed: for reproducible sampling.
    :return: sorted list of recording_session ids to process.
    """
    # download_mode="off": this only reads metadata already in the SQLite
    # cache (populated for ALL pathologies at db creation, downloaded or
    # not) -- it never triggers an audio download.
    session_filter = RecordingSession.speaker_age >= MIN_ADULT_AGE if ADULTS_ONLY else None
    db = SbVoiceDb(
        str(SVD_CACHE_DIR),
        pathology_filter=Pathology.name.in_(disease_names),
        include_healthy=True,
        session_filter=session_filter,
        download_mode="off",
    )

    disease_ids: list[int] = []
    disease_ages: list[int] = []
    # (session_id, sex, age)
    healthy_sessions: list[tuple[int, str, int]] = []

    for session in db.iter_sessions():
        pathology_names = [p.name for p in session.pathologies]

        if not pathology_names:
            healthy_sessions.append((session.id, session.speaker.gender, session.speaker_age))
            continue

        if SINGLE_DIAGNOSIS_ONLY and len(pathology_names) > 1:
            continue  # multi-diagnosis speaker, dropped per project policy

        if pathology_names[0] in disease_names:
            disease_ids.append(session.id)
            disease_ages.append(session.speaker_age)

    random.seed(seed)

    if n_healthy is None or n_healthy >= len(healthy_sessions):
        healthy_ids = [sid for sid, _, _ in healthy_sessions]
        age_matched = False
    elif healthy_age_match and disease_ages:
        target_props: dict[str, int] = {label: 0 for label in AGE_BUCKET_LABELS}
        for age in disease_ages:
            target_props[_age_bucket(age)] += 1
        total_disease = len(disease_ages)
        target_props = {b: c / total_disease for b, c in target_props.items()}

        by_bucket: dict[str, list[tuple[int, str]]] = {label: [] for label in AGE_BUCKET_LABELS}
        for sid, sex, age in healthy_sessions:
            by_bucket[_age_bucket(age)].append((sid, sex))
        available = {b: len(sessions) for b, sessions in by_bucket.items()}

        bucket_quota = _allocate_with_availability_cap(target_props, available, n_healthy)

        healthy_ids = []
        for bucket, quota in bucket_quota.items():
            pool = by_bucket[bucket]
            if healthy_stratify_by_sex:
                by_sex: dict[str, list[int]] = {}
                for sid, sex in pool:
                    by_sex.setdefault(sex, []).append(sid)
                total = len(pool)
                remaining = quota
                sexes = list(by_sex.keys())
                for i, sex in enumerate(sexes):
                    if i == len(sexes) - 1:
                        n_this_sex = remaining
                    else:
                        n_this_sex = round(quota * len(by_sex[sex]) / total)
                        remaining -= n_this_sex
                    healthy_ids.extend(random.sample(by_sex[sex], min(n_this_sex, len(by_sex[sex]))))
            else:
                healthy_ids.extend(random.sample([sid for sid, _ in pool], quota))
        age_matched = True
    else:
        if healthy_stratify_by_sex:
            by_sex: dict[str, list[int]] = {}
            for sid, sex, _ in healthy_sessions:
                by_sex.setdefault(sex, []).append(sid)

            total = len(healthy_sessions)
            healthy_ids = []
            remaining = n_healthy
            sexes = list(by_sex.keys())
            for i, sex in enumerate(sexes):
                if i == len(sexes) - 1:
                    n_this_sex = remaining  # last group takes the rounding remainder
                else:
                    n_this_sex = round(n_healthy * len(by_sex[sex]) / total)
                    remaining -= n_this_sex
                healthy_ids.extend(random.sample(by_sex[sex], min(n_this_sex, len(by_sex[sex]))))
        else:
            all_healthy_ids = [sid for sid, _, _ in healthy_sessions]
            healthy_ids = random.sample(all_healthy_ids, n_healthy)
        age_matched = False

    print(f"Selected {len(disease_ids)} disease sessions (single-diagnosis, adults) "
          f"across {len(disease_names)} pathologies.")
    tag = "  [age+sex-matched]" if age_matched else ("  [sex-stratified]" if n_healthy else "")
    print(f"Selected {len(healthy_ids)} healthy sessions "
          f"(of {len(healthy_sessions)} available){tag}.")
    if age_matched:
        achieved: dict[str, int] = {label: 0 for label in AGE_BUCKET_LABELS}
        healthy_id_set = set(healthy_ids)
        for sid, _, age in healthy_sessions:
            if sid in healthy_id_set:
                achieved[_age_bucket(age)] += 1
        print("  age bucket: target% (disease) -> achieved count / available")
        for label in AGE_BUCKET_LABELS:
            avail = len([1 for sid, _, age in healthy_sessions if _age_bucket(age) == label])
            print(f"    {label:>6}: {target_props[label] * 100:5.1f}% -> "
                  f"{achieved[label]:3d} / {avail:3d}")

    return sorted(disease_ids + healthy_ids)
