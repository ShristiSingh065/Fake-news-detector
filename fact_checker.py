import ollama

from classifier import classify
from utils import search_web, build_evidence, extract_entities
print("AI FACT CHECKER")
print("="*40)

claim = input("\nEnter Claim: ")

print("\nRunning BERT...\n")

label, confidence = classify(claim)

print(f"BERT Prediction : {label}")
print(f"Confidence      : {confidence:.2f}%")

print("\nSearching Internet...\n")

results = search_web(
    claim + " fact check"
)

evidence, sources = build_evidence(results)

if len(evidence) == 0:

    print("No useful evidence found.")

    exit()

prompt = f"""
You are a professional AI fact checker.

Rules:

1. Use ONLY the provided evidence.
2. Do NOT use your own knowledge.
3. Every important entity must match.
   - Person
   - Country
   - Date
   - Organization
   - Event

4. If evidence talks about another country/event,
   return FALSE.

5. If evidence is insufficient,
   return NOT ENOUGH EVIDENCE.

Return ONLY in this format:

VERDICT: TRUE/FALSE/NOT ENOUGH EVIDENCE
CONFIDENCE: 0-100
SUMMARY:
REASON:

Claim:
{claim}

Evidence:
{evidence}
"""
claim_entities = extract_entities(claim)
evidence_entities = extract_entities(evidence)

missing = claim_entities - evidence_entities

entity_warning = ""

if missing:
    print("\nFINAL VERDICT")
    print("=" * 40)
    print("VERDICT: FALSE")
    print("CONFIDENCE: 99")
    print(f"REASON: Entity mismatch detected -> {', '.join(missing)}")

    print("\nSOURCES")
    print("=" * 40)
    for i, s in enumerate(sources, 1):
        print(f"{i}. {s}")

    exit()
response = ollama.chat(

    model="gemma3:1b",

    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]

)

print("\n")
print("FINAL VERDICT")
print("="*40)

print(response["message"]["content"])

print("\n")
print("SOURCES")
print("="*40)

for i,s in enumerate(sources,1):

    print(f"{i}. {s}")