import os
import re
import time
import json
import requests

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from dotenv import load_dotenv


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

print("API Key loaded:", OPENROUTER_API_KEY is not None)

if not OPENROUTER_API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY not found. Please check your .env file."
    )


# ============================================================
# 2. OPENROUTER MODELS
# ============================================================

PRIMARY_MODEL = "google/gemma-4-26b-a4b-it:free"

FALLBACK_MODEL = (
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
)


# ============================================================
# 3. QDRANT SETTINGS
# ============================================================

COLLECTION_NAME = "legal_documents"

# Retrieve a reasonably large candidate pool.
RETRIEVAL_LIMIT = 20

# Give the LLM enough context to find a directly relevant passage.
FINAL_CONTEXT_LIMIT = 8

# Minimum semantic similarity used as one part of the
# availability decision.
MIN_SIMILARITY = 0.30

# Minimum evidence score used as one part of the
# availability decision.
MIN_EVIDENCE = 0.20

# Minimum combined relevance score.
MIN_COMBINED = 0.40


# ============================================================
# 4. CONNECT TO QDRANT
# ============================================================

print("Connecting to Qdrant...")

try:
    qdrant = QdrantClient(
        host="localhost",
        port=6333
    )

    # Force an actual request so connection problems are detected
    # before the query stage.
    qdrant.get_collection(
        collection_name=COLLECTION_NAME
    )

    print("Connected to Qdrant.")
    print(f"Qdrant collection: {COLLECTION_NAME}")

except Exception as e:

    print("\nUnable to connect to Qdrant.")
    print(
        "Please make sure Qdrant is running on "
        "localhost:6333 and the collection exists."
    )
    print(f"Qdrant error: {e}")

    raise SystemExit(1)


# ============================================================
# 5. LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ============================================================
# 6. GET USER QUESTION
# ============================================================

question = input("\nEnter your question: ").strip()

if not question:

    print("Please enter a question.")
    raise SystemExit(1)


# ============================================================
# 7. QUESTION TYPE DETECTION
# ============================================================

def detect_question_type(q):

    q = q.lower()

    if any(
        phrase in q
        for phrase in [
            "what is",
            "what does",
            "define",
            "meaning of",
            "what was article",
            "what is meant by"
        ]
    ):
        return "definition"

    if any(
        phrase in q
        for phrase in [
            "what right",
            "which right",
            "right was held",
            "right included",
            "right protected",
            "within the ambit",
            "what specific right",
            "which specific right"
        ]
    ):
        return "specific_right"

    if any(
        phrase in q
        for phrase in [
            "relationship between",
            "relation between",
            "how are",
            "how is",
            "interaction between",
            "relationship of",
            "relation of"
        ]
    ):
        return "relationship"

    if any(
        phrase in q
        for phrase in [
            "what did the court hold",
            "what was held",
            "what did the judgment hold",
            "held that",
            "what did the court decide",
            "what was the holding",
            "what did the court rule"
        ]
    ):
        return "holding"

    if any(
        phrase in q
        for phrase in [
            "according to the judgment",
            "according to the court",
            "what did the judgment establish",
            "according to this judgment"
        ]
    ):
        return "holding"

    return "general"


question_type = detect_question_type(question)

print("Question type:", question_type)


# ============================================================
# 8. CASE IDENTIFICATION
# ============================================================

CASE_KEYWORDS = {

    "maneka gandhi": [
        "maneka gandhi",
        "maneka_gandhi"
    ],

    "puttaswamy": [
        "puttaswamy",
        "puttaswamy"
    ],

    "lalita kumari": [
        "lalita kumari",
        "lalita_kumari"
    ],

    "common cause": [
        "common cause",
        "common_cause"
    ],

    "i.r. coelho": [
        "i.r. coelho",
        "ir coelho",
        "i.r coelho",
        "coelho"
    ]
}


def normalize_text(text):

    if text is None:
        return ""

    text = str(text).lower()

    text = text.replace("_", " ")
    text = text.replace("-", " ")

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def detect_requested_case(q):

    q = normalize_text(q)

    # Check longer/more specific identifiers first.
    case_order = [
        "maneka gandhi",
        "lalita kumari",
        "common cause",
        "i.r. coelho",
        "puttaswamy"
    ]

    for case_name in case_order:

        for identifier in CASE_KEYWORDS.get(
            case_name,
            []
        ):

            if normalize_text(identifier) in q:
                return case_name

    return None


requested_case = detect_requested_case(question)

print("Requested case:", requested_case)


# ============================================================
# 9. QUESTION EMBEDDING
# ============================================================

print("\nCreating question embedding...")

question_vector = embedding_model.encode(
    question,
    convert_to_numpy=True
).tolist()


# ============================================================
# 10. RETRIEVE CANDIDATES
# ============================================================

print("\nRetrieving candidate passages...")

try:

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=RETRIEVAL_LIMIT
    ).points

except Exception as e:

    print("\nQdrant retrieval failed.")
    print(f"Error: {e}")

    raise SystemExit(1)


if not results:

    print(
        "\nThe information is not available in the supplied documents."
    )

    raise SystemExit(0)


print(
    f"Retrieved {len(results)} candidate passages."
)


# ============================================================
# 11. CASE MATCHING
# ============================================================

def document_matches_case(result, requested_case):

    if not requested_case:
        return False

    payload = result.payload or {}

    document = normalize_text(
        payload.get("document", "")
    )

    text = normalize_text(
        payload.get("text", "")
    )

    identifiers = CASE_KEYWORDS.get(
        requested_case,
        []
    )

    for identifier in identifiers:

        identifier_normalized = normalize_text(
            identifier
        )

        if (
            identifier_normalized in document
            or identifier_normalized in text
        ):
            return True

    return False


# ============================================================
# 12. KEYWORD EXTRACTION
# ============================================================

STOPWORDS = {
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "how",
    "does",
    "did",
    "was",
    "were",
    "are",
    "is",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "and",
    "or",
    "be",
    "according",
    "this",
    "that",
    "these",
    "those",
    "between",
    "within",
    "under",
    "with",
    "for",
    "from",
    "into",
    "about",
    "court",
    "judgment",
    "case",
    "held",
    "hold",
    "right"
}


def extract_keywords(q):

    words = re.findall(
        r"[a-zA-Z0-9]+",
        q.lower()
    )

    return {
        word
        for word in words
        if len(word) > 2
        and word not in STOPWORDS
    }


question_keywords = extract_keywords(question)


# ============================================================
# 13. LEXICAL RELEVANCE
# ============================================================

def lexical_score(text):

    text_normalized = normalize_text(text)

    if not question_keywords:
        return 0.0

    matches = 0

    for keyword in question_keywords:

        if keyword in text_normalized:
            matches += 1

    return matches / len(question_keywords)


# ============================================================
# 14. QUESTION-SPECIFIC EVIDENCE SCORE
# ============================================================

def evidence_score(text):

    text = normalize_text(text)

    score = 0.0

    # --------------------------------------------------------
    # Specific-right questions
    # --------------------------------------------------------

    if question_type == "specific_right":

        strong_phrases = [
            "right protected by article 21",
            "right under article 21",
            "right within the ambit of article 21",
            "included within the ambit",
            "fundamental right protected by article 21",
            "right to go abroad",
            "right to travel",
            "right to life",
            "right to personal liberty",
            "personal liberty",
            "life and personal liberty"
        ]

        for phrase in strong_phrases:

            if phrase in text:
                score += 0.25

    # --------------------------------------------------------
    # Relationship questions
    # --------------------------------------------------------

    elif question_type == "relationship":

        strong_phrases = [
            "articles 19 and 21",
            "article 19 and article 21",
            "article 19 and 21",
            "relationship between articles 19 and 21",
            "not mutually exclusive",
            "mutually exclusive",
            "article 21 does not exclude article 19",
            "article 19 cannot be excluded",
            "article 19 cannot be completely excluded",
            "procedure established by law",
            "just fair and reasonable"
        ]

        for phrase in strong_phrases:

            if phrase in text:
                score += 0.30

    # --------------------------------------------------------
    # Definition questions
    # --------------------------------------------------------

    elif question_type == "definition":

        strong_phrases = [
            "article 21",
            "life or personal liberty",
            "procedure established by law",
            "no person shall be deprived",
            "deprived of his life",
            "deprived of personal liberty"
        ]

        for phrase in strong_phrases:

            if phrase in text:
                score += 0.20

    # --------------------------------------------------------
    # Holding questions
    # --------------------------------------------------------

    elif question_type == "holding":

        strong_phrases = [
            "held that",
            "the court held",
            "this court held",
            "we hold",
            "it was held",
            "the judgment",
            "therefore",
            "we are of the view",
            "we are of the considered view",
            "we accordingly hold"
        ]

        for phrase in strong_phrases:

            if phrase in text:
                score += 0.15

    # --------------------------------------------------------
    # General questions
    # --------------------------------------------------------

    else:

        strong_phrases = [
            "article 21",
            "fundamental right",
            "personal liberty",
            "right to life",
            "procedure established by law",
            "court held",
            "held that"
        ]

        for phrase in strong_phrases:

            if phrase in text:
                score += 0.10

    return min(score, 1.0)


# ============================================================
# 15. RERANK RESULTS
# ============================================================

ranked_results = []

for result in results:

    payload = result.payload or {}

    document = payload.get(
        "document",
        ""
    )

    text = payload.get(
        "text",
        ""
    )

    similarity = float(
        result.score
    )

    lexical = lexical_score(
        text
    )

    evidence = evidence_score(
        text
    )

    case_bonus = 0.0

    if document_matches_case(
        result,
        requested_case
    ):

        case_bonus = 0.45

    # --------------------------------------------------------
    # Combined ranking score
    #
    # Semantic relevance      = 35%
    # Lexical relevance       = 15%
    # Question evidence       = 50%
    # Case matching           = +0.45
    #
    # Case bonus is intentionally
    # outside the normalized score.
    # --------------------------------------------------------

    combined_score = (
        similarity * 0.35
        +
        lexical * 0.15
        +
        evidence * 0.50
        +
        case_bonus
    )

    ranked_results.append(
        {
            "result": result,
            "similarity": similarity,
            "lexical": lexical,
            "evidence": evidence,
            "case_bonus": case_bonus,
            "combined": combined_score
        }
    )


ranked_results.sort(
    key=lambda x: x["combined"],
    reverse=True
)


# ============================================================
# 16. PRINT RANKED CANDIDATES
# ============================================================

print("\n" + "=" * 80)
print("RANKED CANDIDATES")
print("=" * 80)

for i, item in enumerate(
    ranked_results,
    start=1
):

    result = item["result"]

    payload = result.payload or {}

    print(
        f"\nCandidate {i}"
    )

    print(
        "Document:",
        payload.get(
            "document",
            "Unknown"
        )
    )

    print(
        "Page:",
        payload.get(
            "page",
            "Unknown"
        )
    )

    print(
        f"Similarity: "
        f"{item['similarity']:.4f}"
    )

    print(
        f"Lexical: "
        f"{item['lexical']:.4f}"
    )

    print(
        f"Evidence: "
        f"{item['evidence']:.4f}"
    )

    print(
        f"Case bonus: "
        f"{item['case_bonus']:.4f}"
    )

    print(
        f"Combined: "
        f"{item['combined']:.4f}"
    )


# ============================================================
# 17. SELECT FINAL CONTEXT
# ============================================================

final_items = ranked_results[
    :FINAL_CONTEXT_LIMIT
]


if not final_items:

    print(
        "\nThe information is not available in the supplied documents."
    )

    raise SystemExit(0)


# ============================================================
# 18. EVIDENCE AVAILABILITY CHECK
# ============================================================

best = ranked_results[0]

best_similarity = best["similarity"]
best_evidence = best["evidence"]
best_combined = best["combined"]


# We allow a strong semantic match OR a strong evidence match,
# provided the overall ranking is not extremely weak.
#
# This is deliberately less restrictive than the old:
#
# similarity < 0.40 AND evidence < 0.35
#
# rule, which caused legitimate Article 21 questions to be
# rejected too aggressively.

has_reasonable_evidence = (
    best_similarity >= MIN_SIMILARITY
    or best_evidence >= MIN_EVIDENCE
)

has_reasonable_ranking = (
    best_combined >= MIN_COMBINED
)


if not has_reasonable_evidence or not has_reasonable_ranking:

    print(
        "\nThe information is not available in the supplied documents."
    )

    raise SystemExit(0)


# ============================================================
# 19. BUILD SOURCE-ID CONTEXT
# ============================================================

context_parts = []

for i, item in enumerate(
    final_items,
    start=1
):

    result = item["result"]

    payload = result.payload or {}

    document = payload.get(
        "document",
        "Unknown document"
    )

    page = payload.get(
        "page",
        "Unknown page"
    )

    text = payload.get(
        "text",
        ""
    )

    source_id = f"S{i}"

    context_parts.append(
        f"""
SOURCE ID: {source_id}

Document:
{document}

Page:
{page}

Semantic similarity:
{item["similarity"]:.4f}

Lexical relevance:
{item["lexical"]:.4f}

Evidence relevance:
{item["evidence"]:.4f}

Combined relevance:
{item["combined"]:.4f}

Passage:
{text}

------------------------------------------------------------
"""
    )


context = "\n".join(
    context_parts
)


# ============================================================
# 20. STRICT LEGAL RAG PROMPT
# ============================================================

prompt = f"""
You are a highly precise legal-document question-answering system.

You MUST answer ONLY from the supplied document passages.

DO NOT use outside legal knowledge.

QUESTION:
{question}

QUESTION TYPE:
{question_type}

REQUESTED CASE:
{requested_case if requested_case else "None"}

IMPORTANT INSTRUCTIONS:

1. Use ONLY the supplied passages.

2. Identify the passage that DIRECTLY answers the question.

3. Do not select a passage merely because it discusses the same
   constitutional article.

4. For a question asking:
   "What right was held..."
   identify the SPECIFIC RIGHT actually mentioned in the
   relevant passage.

5. Do not substitute a broad concept such as "right to life"
   merely because Article 21 generally concerns life or
   personal liberty.

6. Distinguish carefully between:

   - Court holding
   - argument of counsel
   - submission by a party
   - observation
   - quotation from another judgment
   - dissent
   - historical legal position
   - final holding

7. If a passage says:

   "according to them"
   "it was argued"
   "counsel submitted"
   "it was contended"
   "the petitioner argued"

   or similar language, DO NOT treat that passage as the
   Court's holding.

8. If the question asks what the Court held, prefer passages
   containing an explicit holding.

9. If the question asks for a specific right, identify the
   exact right stated in the strongest directly relevant passage.

10. If the question concerns a relationship between constitutional
    provisions, distinguish an earlier/historical legal position
    from the Court's later stated position when the passages
    themselves establish that distinction.

11. Do not report an historical position as the final holding
    when another supplied passage explicitly states the later
    position.

12. Do not combine unrelated passages to manufacture an answer.

13. If multiple passages support the same answer, use the strongest
    directly relevant source.

14. If the supplied passages do not clearly establish the answer,
    return an unavailable answer rather than using outside knowledge.

15. NEVER invent:

    - facts
    - case names
    - rights
    - constitutional articles
    - page numbers
    - holdings
    - citations

16. For definition questions, answer the definition itself.

17. For relationship questions, explain the relationship stated
    in the supplied passages.

18. For specific_right questions, identify the exact right.

19. For holding questions, identify the actual holding.

20. Keep the answer concise.

21. You MUST cite the SOURCE ID or IDs that directly support
    your answer.

22. Do NOT create your own document name or page number.

23. Do NOT output document names or page numbers.

24. The Python program will generate document/page citations
    from the SOURCE IDs.

25. If the answer cannot be supported by the supplied passages,
    return:

    "The information is not available in the supplied documents."

26. If the answer is unavailable, return an empty source_ids list.

IMPORTANT:
The source passages are authoritative.
Your own legal knowledge is NOT authoritative.

RETURN VALID JSON ONLY.

Required format:

{{
    "answer": "concise answer",
    "source_ids": ["S1"]
}}

If more than one source directly supports the answer, you may return:

{{
    "answer": "concise answer",
    "source_ids": ["S1", "S3"]
}}

If the information is unavailable:

{{
    "answer": "The information is not available in the supplied documents.",
    "source_ids": []
}}

CONTEXT:

{context}
"""


# ============================================================
# 21. OPENROUTER SETTINGS
# ============================================================

OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

headers = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json"
}


# ============================================================
# 22. PARSE MODEL RESPONSE
# ============================================================

def parse_model_response(raw):

    if not raw:
        return None

    raw = raw.strip()

    # --------------------------------------------------------
    # Remove markdown code fences if model adds them.
    # --------------------------------------------------------

    raw = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw,
        flags=re.IGNORECASE
    )

    raw = re.sub(
        r"\s*```$",
        "",
        raw
    )

    # --------------------------------------------------------
    # Locate JSON object.
    # --------------------------------------------------------

    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1:
        return None

    json_text = raw[
        start:end + 1
    ]

    try:

        data = json.loads(
            json_text
        )

    except json.JSONDecodeError:

        return None

    if not isinstance(data, dict):
        return None

    if "answer" not in data:
        return None

    if "source_ids" not in data:
        return None

    if not isinstance(
        data["source_ids"],
        list
    ):
        return None

    return data


# ============================================================
# 23. VALIDATE MODEL ANSWER
# ============================================================

def validate_answer(data):

    if not data:
        return False

    answer = str(
        data.get(
            "answer",
            ""
        )
    ).strip()

    source_ids = data.get(
        "source_ids",
        []
    )

    if not answer:
        return False

    if not isinstance(
        source_ids,
        list
    ):
        return False

    # --------------------------------------------------------
    # Validate unavailable response.
    # --------------------------------------------------------

    unavailable = (
        "the information is not available in the "
        "supplied documents."
    )

    if answer.lower().strip() == unavailable:

        return len(source_ids) == 0

    # --------------------------------------------------------
    # A substantive answer must cite at least one source.
    # --------------------------------------------------------

    if len(source_ids) == 0:
        return False

    # --------------------------------------------------------
    # Valid source IDs are S1 ... S8.
    # --------------------------------------------------------

    valid_source_ids = {
        f"S{i}"
        for i in range(
            1,
            len(final_items) + 1
        )
    }

    for source_id in source_ids:

        if source_id not in valid_source_ids:
            return False

    # --------------------------------------------------------
    # Remove duplicate source IDs.
    # --------------------------------------------------------

    if len(source_ids) != len(set(source_ids)):
        return False

    return True


# ============================================================
# 24. EXTRACT SOURCE IDS FROM MODEL RESPONSE
# ============================================================

def normalize_source_ids(source_ids):

    if not isinstance(
        source_ids,
        list
    ):
        return []

    normalized = []

    for source_id in source_ids:

        source_id = str(
            source_id
        ).strip().upper()

        if re.fullmatch(
            r"S\d+",
            source_id
        ):

            if source_id not in normalized:
                normalized.append(
                    source_id
                )

    return normalized


# ============================================================
# 25. OPENROUTER REQUEST
# ============================================================

def ask_openrouter(
    model,
    max_retries=3
):

    body = {
        "model": model,

        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],

        "temperature": 0,

        "max_tokens": 500,

        "response_format": {
            "type": "json_object"
        }
    }

    for attempt in range(
        max_retries
    ):

        try:

            print(
                f"\nTrying model: {model}"
            )

            print(
                f"Attempt: {attempt + 1}/{max_retries}"
            )

            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=body,
                timeout=60
            )

            print(
                "OpenRouter status:",
                response.status_code
            )

            # ------------------------------------------------
            # RATE LIMIT
            # ------------------------------------------------

            if response.status_code == 429:

                print(
                    "Model is temporarily rate-limited."
                )

                if attempt < max_retries - 1:

                    wait_time = 2 ** attempt

                    print(
                        f"Waiting {wait_time} seconds..."
                    )

                    time.sleep(
                        wait_time
                    )

                    continue

                return None

            # ------------------------------------------------
            # OTHER HTTP ERRORS
            # ------------------------------------------------

            if response.status_code >= 400:

                print(
                    "OpenRouter returned an error:"
                )

                print(
                    response.text[:1000]
                )

                # Retry temporary server errors.
                if (
                    response.status_code >= 500
                    and attempt < max_retries - 1
                ):

                    wait_time = 2 ** attempt

                    print(
                        f"Waiting {wait_time} seconds..."
                    )

                    time.sleep(
                        wait_time
                    )

                    continue

                return None

            data = response.json()

            if "choices" not in data:

                print(
                    "Unexpected OpenRouter response."
                )

                print(
                    json.dumps(
                        data,
                        indent=2
                    )[:2000]
                )

                return None

            raw_answer = (
                data["choices"][0]
                ["message"]
                ["content"]
            )

            parsed = parse_model_response(
                raw_answer
            )

            if not parsed:

                print(
                    "Model returned invalid JSON."
                )

                print(
                    "Raw response:"
                )

                print(raw_answer)

                if attempt < max_retries - 1:

                    time.sleep(
                        2 ** attempt
                    )

                    continue

                return None

            # Normalize source IDs before validation.
            parsed["source_ids"] = normalize_source_ids(
                parsed.get(
                    "source_ids",
                    []
                )
            )

            if not validate_answer(
                parsed
            ):

                print(
                    "Model answer failed validation."
                )

                print(
                    "Raw response:"
                )

                print(raw_answer)

                if attempt < max_retries - 1:

                    time.sleep(
                        2 ** attempt
                    )

                    continue

                return None

            return parsed

        except requests.exceptions.Timeout:

            print(
                "OpenRouter request timed out."
            )

            if attempt < max_retries - 1:

                wait_time = 2 ** attempt

                print(
                    f"Waiting {wait_time} seconds..."
                )

                time.sleep(
                    wait_time
                )

            else:

                return None

        except requests.exceptions.RequestException as e:

            print(
                f"OpenRouter API Error: {e}"
            )

            if attempt < max_retries - 1:

                wait_time = 2 ** attempt

                print(
                    f"Waiting {wait_time} seconds..."
                )

                time.sleep(
                    wait_time
                )

            else:

                return None

        except Exception as e:

            print(
                f"Unexpected error: {e}"
            )

            return None

    return None


# ============================================================
# 26. CALL PRIMARY MODEL
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "OPENROUTER"
)

print(
    "=" * 80
)

print(
    "OpenRouter URL:",
    OPENROUTER_URL
)

print(
    "Primary model:",
    PRIMARY_MODEL
)


answer_data = ask_openrouter(
    PRIMARY_MODEL
)


# ============================================================
# 27. FALLBACK MODEL
# ============================================================

if answer_data is None:

    print(
        "\nPrimary model unavailable or "
        "produced an invalid answer."
    )

    print(
        "Trying fallback free model..."
    )

    answer_data = ask_openrouter(
        FALLBACK_MODEL
    )


# ============================================================
# 28. BOTH MODELS FAILED
# ============================================================

if answer_data is None:

    print(
        "\nThe information could not be "
        "reliably determined from the supplied documents."
    )

    raise SystemExit(0)


# ============================================================
# 29. HANDLE UNAVAILABLE ANSWER
# ============================================================

answer_text = str(
    answer_data.get(
        "answer",
        ""
    )
).strip()

source_ids = normalize_source_ids(
    answer_data.get(
        "source_ids",
        []
    )
)

if not source_ids:

    print(
        "\n" + "=" * 80
    )

    print(
        "ANSWER"
    )

    print(
        "=" * 80
    )

    print(
        answer_text
    )

    raise SystemExit(0)


# ============================================================
# 30. MAP SOURCE IDS TO ACTUAL QDRANT RESULTS
# ============================================================

source_map = {}

for i, item in enumerate(
    final_items,
    start=1
):

    source_map[
        f"S{i}"
    ] = item


selected_source_items = []

for source_id in source_ids:

    item = source_map.get(
        source_id
    )

    if item is not None:

        selected_source_items.append(
            (
                source_id,
                item
            )
        )


# Safety check.
if not selected_source_items:

    print(
        "\nThe information could not be "
        "reliably determined from the supplied documents."
    )

    raise SystemExit(0)


# ============================================================
# 31. DISPLAY FINAL ANSWER
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "ANSWER"
)

print(
    "=" * 80
)

print(
    answer_text
)


# ============================================================
# 32. DISPLAY PYTHON-GENERATED CITATIONS
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "SUPPORTING SOURCES"
)

print(
    "=" * 80
)


for source_id, item in selected_source_items:

    result = item["result"]

    payload = result.payload or {}

    document = payload.get(
        "document",
        "Unknown document"
    )

    page = payload.get(
        "page",
        "Unknown page"
    )

    text = payload.get(
        "text",
        ""
    ).strip()

    print(
        f"\n[{source_id}]"
    )

    print(
        "Document:",
        document
    )

    print(
        "Page:",
        page
    )

    print(
        "Retrieved passage:"
    )

    print(
        text[:700]
    )

    print(
        "-" * 80
    )


# ============================================================
# 33. DISPLAY ALL FINAL RETRIEVED SOURCES
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "FINAL RETRIEVED SOURCES"
)

print(
    "=" * 80
)


for i, item in enumerate(
    final_items,
    start=1
):

    result = item["result"]

    payload = result.payload or {}

    print(
        f"\nSource S{i}"
    )

    print(
        "Document:",
        payload.get(
            "document",
            "Unknown"
        )
    )

    print(
        "Page:",
        payload.get(
            "page",
            "Unknown"
        )
    )

    print(
        f"Similarity: "
        f"{item['similarity']:.4f}"
    )

    print(
        f"Lexical relevance: "
        f"{item['lexical']:.4f}"
    )

    print(
        f"Evidence relevance: "
        f"{item['evidence']:.4f}"
    )

    print(
        f"Case bonus: "
        f"{item['case_bonus']:.4f}"
    )

    print(
        f"Combined relevance: "
        f"{item['combined']:.4f}"
    )

    print(
        "Text:"
    )

    print(
        payload.get(
            "text",
            ""
        )[:700]
    )

    print(
        "-" * 80
    )