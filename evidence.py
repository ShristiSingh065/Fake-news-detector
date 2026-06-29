from utils import search_web, build_evidence

claim = input("Enter Claim: ")

results = search_web(claim)

evidence, sources = build_evidence(results)

print("\n========================\n")

print(evidence)

print("\nSources:\n")

for s in sources:
    print(s)