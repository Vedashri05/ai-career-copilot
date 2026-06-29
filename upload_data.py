from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
import json

load_dotenv()

# Pinecone Initialization
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("career-index")

# Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")

DATA_FOLDER = "app/data"

json_files = [
    "careers.json",
    "roadmaps.json",
    "certifications.json",
    "learning_resources.json",
    "skills.json"
]

vectors = []
vector_id = 0

# Read Every JSON File
for filename in json_files:

    file_path = os.path.join(DATA_FOLDER, filename)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Process Every Object
    for item in data:

        # Convert entire JSON object into text
        text = json.dumps(item, indent=2)

        # Generate embedding
        embedding = model.encode(text).tolist()

        # Metadata for filtering later
        metadata = {
            "source": filename,
            "type": filename.replace(".json", ""),
            "role": item.get("role", ""),
            "category": item.get("category", ""),
            "text": text
        }

        vectors.append({
            "id": f"{filename}_{vector_id}",
            "values": embedding,
            "metadata": metadata
        })

        vector_id += 1

    
# ----------------------------
# Upload to Pinecone
# ----------------------------
index.upsert(vectors=vectors)

print(f"✅ Uploaded {len(vectors)} vectors successfully!")