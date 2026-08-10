import os
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

pdf_folder = "data"

# Store all pages
documents = []

# -------------------------
# STEP 1: Read all PDFs
# -------------------------
for filename in sorted(os.listdir(pdf_folder)):

    if filename.lower().endswith(".pdf"):

        pdf_path = os.path.join(pdf_folder, filename)

        if os.path.getsize(pdf_path) == 0:
            print(f"Skipping empty file: {filename}")
            continue

        pdf = fitz.open(pdf_path)

        for page_number in range(len(pdf)):

            page = pdf[page_number]

            text = page.get_text().strip()

            if text:
                documents.append({
                    "document": filename,
                    "page": page_number + 1,
                    "text": text
                })

        pdf.close()

print(f"Total pages extracted: {len(documents)}")

# -------------------------
# STEP 2: Create splitter
# -------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# -------------------------
# STEP 3: Split into chunks
# -------------------------
chunks = []

for doc in documents:

    split_texts = text_splitter.split_text(doc["text"])

    for text in split_texts:

        chunks.append({
            "document": doc["document"],
            "page": doc["page"],
            "text": text
        })

print("Loading embedding model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded.")


# --------------------------
# STEP 4: Create embeddings
# -------------------------
print("Generating embeddings...")

texts = [chunk["text"] for chunk in chunks]

vectors = embedding_model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

embeddings = []

for chunk, vector in zip(chunks, vectors):
    embeddings.append({
        "document": chunk["document"],
        "page": chunk["page"],
        "text": chunk["text"],
        "embedding": vector.tolist()
    })

print("Embeddings generated.")

# -------------------------
# STEP 5: Print results
# -------------------------
print(f"Total pages extracted: {len(documents)}")
print(f"Total chunks: {len(chunks)}")
print(f"Total embeddings: {len(embeddings)}")

if embeddings:
    print(f"Embedding dimension: {len(embeddings[0]['embedding'])}")
    print(f"First embedding values: {embeddings[0]['embedding'][:10]}")

if chunks:
    print(f"First chunk document: {chunks[0]['document']}")
    print(f"First chunk page: {chunks[0]['page']}")
    print(f"First chunk preview:\n{chunks[0]['text'][:300]}...")


# -------------------------
# STEP 6: Connect to Qdrant
# -------------------------
print("Connecting to Qdrant...")

qdrant = QdrantClient(host="localhost", port=6333)

print("Connected to Qdrant.")

# -------------------------
# STEP 7: Create Collection
# -------------------------
COLLECTION_NAME = "legal_documents"

qdrant.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)

print("Collection created.")

# -------------------------
# STEP 8: Create Points
# -------------------------
points = []

for idx, item in enumerate(embeddings):

    points.append(

        PointStruct(
            id=idx,

            vector=item["embedding"],

            payload={
                "document": item["document"],
                "page": item["page"],
                "text": item["text"]
            }
        )
    )

# -------------------------
# STEP 9: Upload to Qdrant
# -------------------------
print("Uploading vectors to Qdrant...")

BATCH_SIZE = 500

for i in range(0, len(points), BATCH_SIZE):
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points[i:i + BATCH_SIZE]
    )

print("All vectors uploaded successfully.")


# -------------------------
# STEP 10: Verify
# -------------------------
collection_info = qdrant.get_collection(COLLECTION_NAME)
print(collection_info)