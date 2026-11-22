"""Synthetic cities for the tests: streets whose sites carry labels with a known arrangement."""
import os

import numpy as np
import pandas as pd

# level-2 category -> level-1 domain (names as in the Overture taxonomy used by the pipeline)
TAXONOMY = {"restaurant": "food_and_drink", "casual_eatery": "food_and_drink", "fashion_and_apparel_store": "shopping",
            "food_and_beverage_store": "shopping", "professional_service": "services_and_business",
            "financial_service": "services_and_business", "personal_or_beauty_service": "lifestyle_services",
            "place_of_worship": "community_and_government", "school": "education", "hotel": "lodging"}
LABELS = list(TAXONOMY)


def street_sequences(n_streets, rng, ordered, n_min=6, n_max=30):
    """Label sequences of n_streets streets. Every street draws its own mix of categories, so categories
    share streets in both versions. ordered=True places like labels in runs; ordered=False shuffles them."""
    seqs = []
    for _ in range(n_streets):
        n = int(rng.integers(n_min, n_max + 1))
        mix = rng.dirichlet(np.full(len(LABELS), 0.25))
        lab = rng.choice(len(LABELS), size=n, p=mix)
        lab = np.sort(lab) if ordered else rng.permutation(lab)
        if ordered:                                         # runs in a random order of categories
            order = rng.permutation(len(LABELS))
            lab = np.concatenate([lab[lab == k] for k in order])
        seqs.append([LABELS[i] for i in lab])
    return seqs


def table_of_sites(seqs, spacing=10.0):
    """Places of a synthetic city in street order, as seqlib.load_pois returns them (one place per site)."""
    rows = []
    for s, seq in enumerate(seqs):
        L = spacing * (len(seq) + 1)
        for i, lab in enumerate(seq):
            rows.append(dict(poi_id=f"p{s}_{i}", street_id=f"s{s:05d}", pos=(i + 1) * spacing / L, dist_m=5.0,
                             category=lab, l1=TAXONOMY[lab], l2=lab, confidence=0.9, street_length_m=L))
    po = pd.DataFrame(rows)
    po["x"] = po.pos * po.street_length_m
    po["cid"] = pd.factorize(po.street_id)[0].astype(np.int64)
    return po


def write_city(chains_dir, city, seqs):
    """Write a synthetic city in the format of s01_build_chains (<city>_pois.parquet, <city>_chains.parquet)."""
    po = table_of_sites(seqs)
    d = os.path.join(chains_dir, city)
    os.makedirs(d, exist_ok=True)
    po[["poi_id", "street_id", "pos", "dist_m", "category", "l1", "l2", "confidence"]].to_parquet(
        os.path.join(d, f"{city}_pois.parquet"), index=False)
    ch = po.groupby("street_id").agg(street_length_m=("street_length_m", "first"), n_poi=("poi_id", "size"),
                                     categories_chain=("category", "|".join), l1_chain=("l1", "|".join),
                                     l2_chain=("l2", "|".join)).reset_index()
    ch.insert(1, "street_class", "residential")
    ch.to_parquet(os.path.join(d, f"{city}_chains.parquet"), index=False)
    return po
