"""Step 1: BM25 keyword search on a few banking help-desk documents."""
from rank_bm25 import BM25Okapi

# 1. Our "knowledge base": 5 short banking documents
docs = [
    "Error E1047: daily wire transfer limit exceeded. Try again tomorrow or call support.",
    "Error E1074: beneficiary account number is invalid. Check the IBAN and retry.",
    "Error E2047: session expired. Please log in again.",
    "International wire transfers take 1 to 3 business days and cost $25.",
    "To reset your online banking password, use the Forgot Password link.",
]

STOPWORDS = {"a", "an", "the", "is", "to", "my", "and", "or", "of", "in",
             "on", "for", "it", "does", "what", "your", "please"}

# 2. A tiny helper that turns text into a list of lowercase words
def tokenize(text: str, clean: bool) -> list[str]:
    text = text.lower()
    for ch in ":.,?!$":
        text = text.replace(ch," ")       
    words = text.split()
    if clean:
        words = [w for w in words if w not in STOPWORDS]
        words = [w[:-1] if w.endswith("s") and len(w) > 3 else w 
                 for w in words
                 ]
    return words


# 3. Build the BM25 index from the tokenized documents
#tokenized_docs = [tokenize(doc) for doc in docs]
#bm25 = BM25Okapi(tokenized_docs)

# 4. Search: score every document against the query and print them best first
def search(query, clean: bool):
    print(f"\nQuery: {query}")
    bm25 = BM25Okapi([tokenize(doc,clean) for doc in docs])
    print(f"\nQuery: {query}  (clean={clean})")
    scores = bm25.get_scores(tokenize(query,clean))
    for score, doc in sorted(zip(scores,docs), reverse=True):
        print(f" {score:5.2f} {doc[:65]}")

#search("what does error E1047 mean")
query = "my money transfer to another country is slow"
search(query, clean=False)
search(query,clean=True)

