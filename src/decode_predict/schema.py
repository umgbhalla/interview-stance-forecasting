"""Column contracts. Character offsets are relative to a single source turn."""

T1 = (
    "episode_id",
    "date",
    "topic",
    "stance",
    "hedge",
    "quote",
    "span_start",
    "span_end",
    "source_id",
)
T2 = ("topic", "last", "mean", "slope", "count", "recency", "hedge_share")
T3 = (
    "episode_id",
    "date",
    "axis",
    "position",
    "quote",
    "span_start",
    "span_end",
    "source_id",
    "reason",
)
T4 = ("source_id", "episode_id", "date", "question", "nearest_source_id", "cosine")
QUESTIONS = ("question_id", "topic", "date", "covered", "gold_stance")
