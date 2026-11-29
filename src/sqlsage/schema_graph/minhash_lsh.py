"""
Universal-Hash MinHash + Banded LSH Schema & Cell-Value Grounding Indexer.

Implements:
- Character 3-gram + normalized word/bigram shingling with morphological normalization.
- Universal hash family h_i(x) = (a_i * x + b_i) mod P over Mersenne prime P = 2^61 - 1.
- Banded Locality-Sensitive Hashing (num_perm=64, bands=16, rows=4) for sub-millisecond retrieval.
- Joint indexing of relational schema entities (tables, columns) and database categorical cell values.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import random
import re

from sqlsage.schema_graph.catalog import (
    CARELAKE_DOMAIN_VALUES,
    CARELAKE_TABLES,
)

MERSENNE_PRIME: int = (1 << 61) - 1

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "calculate",
        "compute",
        "count",
        "determine",
        "do",
        "does",
        "each",
        "find",
        "for",
        "from",
        "get",
        "give",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "list",
        "logged",
        "many",
        "me",
        "much",
        "number",
        "of",
        "on",
        "or",
        "present",
        "recorded",
        "return",
        "show",
        "system",
        "table",
        "that",
        "the",
        "their",
        "there",
        "to",
        "total",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "with",
    }
)

IRREGULAR_STEMS: dict[str, str] = {
    "diagnoses": "diagnosis",
    "allergies": "allergy",
    "surgeries": "surgery",
    "studies": "study",
    "facilities": "facility",
    "supplies": "supply",
    "diabetic": "diabetes",
    "diabetics": "diabetes",
    "hypertensive": "hypertension",
    "readmitted": "readmission",
    "readmissions": "readmission",
    "readmit": "readmission",
    "hospitalized": "inpatient",
    "women": "female",
    "woman": "female",
    "men": "male",
    "man": "male",
}


@dataclass(frozen=True)
class IndexedAliasRecord:
    record_id: int
    canonical_value: str
    alias_text: str
    entity_type: str  # "table" | "column" | "cell_value" | "value"
    table: str | None
    column: str | None
    label: str
    signature: tuple[int, ...]


@dataclass(frozen=True)
class LSHMatch:
    canonical_value: str
    jaccard_score: float
    entity_type: str
    table: str | None
    column: str | None
    matched_alias: str
    matched_span: str
    label: str = ""


def normalize_token(tok: str) -> str:
    """Normalize punctuation and common English plural morphology while preserving clinical codes."""
    cleaned = tok.lower().strip(" ,;:!?()[]{}\"'`")
    if not cleaned:
        return ""
    if cleaned in IRREGULAR_STEMS:
        return IRREGULAR_STEMS[cleaned]
    # Preserve clinical codes with digits/dots/hyphens (e.g. e11.9, 8480-6, j45.909, i10)
    if any(ch.isdigit() for ch in cleaned):
        return cleaned
    if len(cleaned) > 4 and cleaned.endswith("ies"):
        return cleaned[:-3] + "y"
    if len(cleaned) > 4 and cleaned.endswith("es") and not cleaned.endswith(("ses", "xes", "zes", "ches", "shes")):
        # e.g. encounters -> encounter, procedures -> procedure, statuses -> status
        if cleaned.endswith(("statuses", "classes")):
            return cleaned[:-2]
        return cleaned[:-1]
    if len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith(("ss", "us", "is")):
        return cleaned[:-1]
    return cleaned


def tokenize_normalized(text: str, keep_stopwords: bool = False) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[.\-_][A-Za-z0-9]+)*", text.lower())
    out: list[str] = []
    for raw in raw_tokens:
        norm = normalize_token(raw)
        if not norm:
            continue
        if not keep_stopwords and norm in STOPWORDS:
            continue
        out.append(norm)
    return out


def extract_shingles(text: str) -> set[str]:
    """
    Build hybrid character 3-gram + normalized token + token-bigram shingle set.
    """
    tokens = tokenize_normalized(text, keep_stopwords=False)
    if not tokens:
        tokens = tokenize_normalized(text, keep_stopwords=True)
    if not tokens:
        return set()

    shingles: set[str] = set()
    for tok in tokens:
        shingles.add(f"tok:{tok}")
    for i in range(len(tokens) - 1):
        shingles.add(f"bg:{tokens[i]}_{tokens[i + 1]}")

    joined = " ".join(tokens)
    padded = f"^{joined}$"
    if len(padded) < 3:
        shingles.add(f"c3:{padded}")
    else:
        for i in range(len(padded) - 2):
            shingles.add(f"c3:{padded[i : i + 3]}")
    return shingles


def _shingle_to_uint61(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & MERSENNE_PRIME


class MinHashLSHIndex:
    """
    Universal-Hash MinHash Signature + Banded LSH Indexer (`num_perm=64`, `bands=16`, `rows=4`).
    """

    def __init__(
        self,
        num_perm: int = 64,
        bands: int = 16,
        rows: int | None = None,
        min_jaccard: float = 0.45,
        seed: int = 42,
    ) -> None:
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self.bands = min(bands, num_perm)
        self.rows = rows if rows is not None else max(1, num_perm // self.bands)
        if self.bands * self.rows != num_perm:
            raise ValueError(f"bands ({self.bands}) * rows ({self.rows}) must equal num_perm ({num_perm})")

        self.num_perm = num_perm
        self.min_jaccard = min_jaccard

        rng = random.Random(seed)
        self._perm_coeffs: tuple[tuple[int, int], ...] = tuple(
            (rng.randint(1, MERSENNE_PRIME - 1), rng.randint(0, MERSENNE_PRIME - 1))
            for _ in range(self.num_perm)
        )

        self._records: list[IndexedAliasRecord] = []
        self._buckets: list[dict[tuple[int, ...], set[int]]] = [defaultdict(set) for _ in range(self.bands)]

    def compute_signature(self, text_or_shingles: str | set[str]) -> tuple[int, ...]:
        shingles = extract_shingles(text_or_shingles) if isinstance(text_or_shingles, str) else text_or_shingles
        if not shingles:
            return tuple(MERSENNE_PRIME for _ in range(self.num_perm))

        base_hashes = [_shingle_to_uint61(s) for s in shingles]
        sig: list[int] = []
        for a, b in self._perm_coeffs:
            min_h = min(((a * h + b) % MERSENNE_PRIME) for h in base_hashes)
            sig.append(min_h)
        return tuple(sig)

    @staticmethod
    def estimate_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
        if not sig_a or len(sig_a) != len(sig_b):
            return 0.0
        equal_count = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return equal_count / len(sig_a)

    def _insert_record(
        self,
        canonical_value: str,
        alias_text: str,
        entity_type: str,
        table: str | None,
        column: str | None,
        label: str,
    ) -> None:
        shingles = extract_shingles(alias_text)
        if not shingles:
            return
        sig = self.compute_signature(shingles)
        rec_id = len(self._records)
        rec = IndexedAliasRecord(
            record_id=rec_id,
            canonical_value=canonical_value,
            alias_text=alias_text,
            entity_type=entity_type,
            table=table,
            column=column,
            label=label,
            signature=sig,
        )
        self._records.append(rec)

        for b_idx in range(self.bands):
            start = b_idx * self.rows
            band_key = sig[start : start + self.rows]
            self._buckets[b_idx][band_key].add(rec_id)

    def add_value(
        self,
        canonical_value: str,
        aliases: list[str] | tuple[str, ...],
        *,
        entity_type: str = "value",
        table: str | None = None,
        column: str | None = None,
        label: str = "",
    ) -> None:
        """Index a canonical entity or categorical cell value and its surface aliases."""
        seen: set[str] = set()
        for surface in [canonical_value, *aliases]:
            norm_key = surface.strip().lower()
            if norm_key and norm_key not in seen:
                seen.add(norm_key)
                self._insert_record(
                    canonical_value=canonical_value,
                    alias_text=surface,
                    entity_type=entity_type,
                    table=table,
                    column=column,
                    label=label or canonical_value,
                )

    def add_schema_table(self, table_name: str, aliases: list[str] | tuple[str, ...], description: str = "") -> None:
        self.add_value(
            canonical_value=table_name,
            aliases=list(aliases),
            entity_type="table",
            table=table_name,
            column=None,
            label=description or table_name,
        )

    def add_schema_column(
        self,
        table_name: str,
        column_name: str,
        aliases: list[str] | tuple[str, ...],
        description: str = "",
    ) -> None:
        canonical = f"{table_name}.{column_name}"
        self.add_value(
            canonical_value=canonical,
            aliases=[column_name.replace("_", " "), column_name, *aliases],
            entity_type="column",
            table=table_name,
            column=column_name,
            label=description or canonical,
        )

    def add_cell_value(
        self,
        table_name: str,
        column_name: str,
        cell_value: str,
        aliases: list[str] | tuple[str, ...],
        label: str = "",
    ) -> None:
        self.add_value(
            canonical_value=cell_value,
            aliases=list(aliases),
            entity_type="cell_value",
            table=table_name,
            column=column_name,
            label=label or f"{table_name}.{column_name}='{cell_value}'",
        )

    def _probe_candidates(self, sig: tuple[int, ...]) -> set[int]:
        candidate_ids: set[int] = set()
        for b_idx in range(self.bands):
            start = b_idx * self.rows
            band_key = sig[start : start + self.rows]
            bucket = self._buckets[b_idx].get(band_key)
            if bucket:
                candidate_ids.update(bucket)
        return candidate_ids

    def search(self, text: str, min_jaccard: float | None = None, max_ngram: int = 4) -> list[LSHMatch]:
        """
        Query banded LSH over sliding 1..max_ngram token spans in `text` and return
        deduplicated matches ranked by estimated MinHash Jaccard similarity.
        """
        threshold = self.min_jaccard if min_jaccard is None else min_jaccard
        tokens = tokenize_normalized(text, keep_stopwords=False)
        if not tokens:
            return []

        spans: list[str] = []
        seen_spans: set[str] = set()
        for n in range(min(max_ngram, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                span = " ".join(tokens[i : i + n])
                if span not in seen_spans:
                    seen_spans.add(span)
                    spans.append(span)

        best_by_key: dict[tuple[str, str, str | None, str | None], LSHMatch] = {}

        for span in spans:
            span_sig = self.compute_signature(span)
            cand_ids = self._probe_candidates(span_sig)
            for cid in cand_ids:
                rec = self._records[cid]
                score = round(self.estimate_jaccard(span_sig, rec.signature), 4)
                if score < threshold:
                    continue
                dedup_key = (rec.entity_type, rec.canonical_value, rec.table, rec.column)
                prev = best_by_key.get(dedup_key)
                # Prefer higher Jaccard score; break ties in favor of longer multi-token matches
                if prev is None or (score, len(span)) > (prev.jaccard_score, len(prev.matched_span)):
                    best_by_key[dedup_key] = LSHMatch(
                        canonical_value=rec.canonical_value,
                        jaccard_score=score,
                        entity_type=rec.entity_type,
                        table=rec.table,
                        column=rec.column,
                        matched_alias=rec.alias_text,
                        matched_span=span,
                        label=rec.label,
                    )

        return sorted(
            best_by_key.values(),
            key=lambda m: (m.jaccard_score, len(m.matched_span), m.entity_type == "cell_value"),
            reverse=True,
        )

    def match_entity(self, text: str, min_jaccard: float | None = None) -> list[tuple[str, float]]:
        """
        Return `[(canonical_value, estimated_jaccard_score), ...]` ranked descending.
        """
        matches = self.search(text, min_jaccard=min_jaccard)
        best: dict[str, float] = {}
        for m in matches:
            if m.canonical_value not in best or m.jaccard_score > best[m.canonical_value]:
                best[m.canonical_value] = m.jaccard_score
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def build_carelake_lsh_index(min_jaccard: float = 0.50) -> MinHashLSHIndex:
    """
    Construct the canonical CareLake MinHash + Banded LSH index covering:
    - All 24 enterprise tables and clinical/financial table synonyms
    - High-signal analytical columns and domain phrases
    - Categorical ICD-10, LOINC, encounter class, claim status, and demographic cell values
    """
    lsh = MinHashLSHIndex(num_perm=64, bands=16, rows=4, min_jaccard=min_jaccard)

    # 1. Index all 24 enterprise tables
    for tbl in CARELAKE_TABLES:
        lsh.add_schema_table(tbl.name, tbl.aliases, description=tbl.description)

    # 2. Index key analytical columns & domain synonyms
    column_synonyms: list[tuple[str, str, tuple[str, ...]]] = [
        ("patients", "birth_date", ("birth date", "born", "date of birth", "dob", "age")),
        ("patients", "gender", ("gender", "sex")),
        ("patients", "race", ("race", "racial category", "demographics")),
        ("patients", "zip_code", ("zip code", "zip", "postal code", "residing in zip")),
        ("patients", "first_name", ("first name", "given name")),
        ("patients", "last_name", ("last name", "surname")),
        ("encounters", "total_claim_cost", ("total claim cost", "claim cost", "encounter cost", "medical spend", "medical claim cost")),
        ("encounters", "length_of_stay_hours", ("length of stay", "length of stay hours", "los", "stay hours", "lasted")),
        ("encounters", "encounter_class", ("encounter class", "admission type", "visit class")),
        ("encounters", "start_time", ("start time", "admission date", "admitted time")),
        ("encounters", "stop_time", ("stop time", "discharge time")),
        ("conditions", "condition_code", ("condition code", "icd10 code", "diagnosis code")),
        ("conditions", "description", ("condition description", "diagnosis description")),
        ("conditions", "onset_date", ("onset date", "condition onset", "diagnosed date")),
        ("observations", "observation_code", ("observation code", "loinc code", "vital code")),
        ("observations", "observation_value", ("observation value", "vital value", "reading value")),
        ("observations", "units", ("units", "unit type", "unit of measure")),
        ("observations", "observation_date", ("observation date", "vital date")),
        ("claims", "total_billed", ("total billed", "billed amount", "claims billed", "gross billed")),
        ("claims", "total_paid", ("total paid", "claims paid", "amount paid", "paid amount", "reimbursed")),
        ("claims", "claim_status", ("claim status", "adjudication status")),
        ("medications", "medication_cost", ("medication cost", "drug cost", "prescription cost")),
        ("medications", "medication_description", ("medication description", "prescribed medication", "drug name")),
        ("procedures", "procedure_cost", ("procedure cost", "surgical cost")),
        ("procedures", "procedure_description", ("procedure description", "surgical procedure")),
        ("mart_readmission_30d", "is_30day_readmission", ("30-day readmission", "readmission rate", "readmissions")),
        ("mart_readmission_30d", "index_encounter_id", ("index encounter", "index encounters")),
        ("mart_pmpm_cost", "pmpm_cost", ("pmpm cost", "pmpm expenditure", "pmpm", "monthly pmpm")),
        ("mart_pmpm_cost", "member_month", ("member month", "member months")),
    ]
    for t_name, c_name, syns in column_synonyms:
        lsh.add_schema_column(t_name, c_name, syns)

    # 3. Index all categorical cell values (ICD-10, LOINC, encounter classes, claim statuses, demographics)
    for dv in CARELAKE_DOMAIN_VALUES:
        lsh.add_cell_value(
            table_name=dv.table,
            column_name=dv.column,
            cell_value=dv.canonical_value,
            aliases=dv.aliases,
            label=dv.label,
        )

    return lsh
