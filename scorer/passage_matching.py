"""
Ground truth = a list of golden passages, each {"text": "...", "grade": N}.

- `text` is copied directly from the source book (never from vector/keyword search
  inside the system under test — that would be circular).
- `grade` is a HUMAN judgment of how canonical/clear that passage is as an answer
  (e.g. 2 = the clearest/canonical statement, 1 = true but indirect/secondary).
  Grade is used ONLY for NDCG (ranking quality). It must never affect whether a
  passage counts as "found" for Precision/Recall — those stay grade-blind, so a
  true-but-indirect passage is never discredited just for being less clearly worded.

Overlap threshold (text similarity, 0.0-1.0) is the ONLY thing that decides whether
a retrieved chunk counts as having found a given golden passage at all.
"""
import difflib
import re


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def _normalize_golden_passages(golden_passages: list) -> list:
    """Accept either {"text":..., "grade":...} dicts or plain strings (default grade=1)."""
    normalized = []
    for p in golden_passages:
        # If p = {text:, grade: } then use grade, if not use that text and default grade to 1
        if isinstance(p, str):
            normalized.append({"text": p, "grade": 1})
        else:
            normalized.append({"text": p["text"], "grade": p.get("grade", 1)})
    return normalized


def overlap_fraction(chunk_text: str, passage_text: str) -> float:
    """What fraction of `passage_text` is found (as a contiguous run) inside `chunk_text`?"""
    chunk_n = normalize(chunk_text)
    passage_n = normalize(passage_text)

    if not passage_n:
        return 0.0
    

    matcher = difflib.SequenceMatcher(None, chunk_n, passage_n, autojunk=False)
    match = matcher.find_longest_match(0, len(chunk_n), 0, len(passage_n))

    print("chunk:", chunk_n)
    print('--------')
    print("golden passage:", passage_n)
    print('\n')
    print(f"Matcher score: {(round(matcher.ratio(), 3))}")
    print(f"Longest match size: {match.size}")
    # print(f"Longest match : {match}")
    print(f"longest match score: {round(match.size / len(passage_n), 3)}")


    return match.size / len(passage_n)




def match_retrieved_to_golden(retrieved_texts: list, golden_passages: list,
                               threshold: float = 0.1) -> dict:
    """
    retrieved_texts: chunk texts in rank order, as returned by the pipeline.
    golden_passages: list of {"text": str, "grade": int}

    Returns:
      relevance:         list[bool]  — aligned with retrieved_texts. True if this chunk's overlap
                                        with ANY golden passage >= threshold. GRADE-BLIND — used by
                                        Precision/Recall, so a true-but-indirect passage counts the
                                        same as the clearest one.
      relevance_grades:  list[int]   — aligned with retrieved_texts. The grade of the matched golden
                                        passage, used ONLY for NDCG. If a chunk clears the threshold
                                        for multiple passages at once, takes the HIGHEST grade among
                                        those it actually matched (the chunk genuinely does contain the
                                        better information, so it's credited for that).
      overlap_scores:    list[float] — aligned with retrieved_texts. Raw overlap fraction with the
                                        best-matching passage, kept for debugging/inspection only —
                                        NOT used by any metric (this was the earlier design's bug).
      matched_passages:  set[int]    — indices into golden_passages found by at least one chunk
                                        (grade-blind, for Recall's denominator).
      total_golden_passages: int
    """
    golden = _normalize_golden_passages(golden_passages)

    relevance = []
    relevance_grades = []
    overlap_scores = []
    matched_passages = set()

    print(f"Overlapping threhold {threshold}")
    print(f"Chunks above this similarity threshold will be graded on the relevance score.")
    for chunk_text in retrieved_texts:
        matched_this_chunk = []  # (overlap, grade, passage_idx) for every passage that clears threshold
        best_overlap_any = 0.0

        # For each chunk, check for which golden passage is the chunk having higher overlap (match).
        for idx, passage in enumerate(golden):
            score = overlap_fraction(chunk_text, passage["text"])
            best_overlap_any = max(best_overlap_any, score)

            if score >= threshold:
                matched_this_chunk.append((score, passage["grade"], idx))


        is_relevant = len(matched_this_chunk) > 0
        # Truth table for all chunks
        relevance.append(is_relevant)
        # Overlap scores for all chunks
        overlap_scores.append(round(best_overlap_any, 3))

        # If any passage is found relevent
        if is_relevant:
            best_grade = max(grade for _, grade, _ in matched_this_chunk)
            # Relevence grades will contain the maximum relevance score (1 or 2) of matched passages.
            relevance_grades.append(best_grade)
            for _, _, idx in matched_this_chunk:
                matched_passages.add(idx)
        else:
            relevance_grades.append(0)

    print(f""" 
Top K chunks - chunkwise grade on test set.
    total_golden_passages: {len(golden)},
    chunk-relevance: {relevance},
    chunk-relevance_grades: {relevance_grades},
    chunk-overlap-threshold: {threshold},
    chunk-overlap_scores: {overlap_scores},
    matched_passages: {matched_passages},
    
    """)
    return {
        "relevance": relevance,
        "relevance_grades": relevance_grades,
        "overlap_scores": overlap_scores,
        "matched_passages": matched_passages,
        "total_golden_passages": len(golden),
    }