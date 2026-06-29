import streamlit as st
import ollama

from classifier import classify
from utils import search_web, build_evidence, extract_entities

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="wide"
)

st.title(" AI Fake News Detector")
st.write("Check whether a news claim is true or false using Fact detector")

claim = st.text_area(
    "Enter a news claim",
    height=120,
    placeholder="Example: India won FIFA World Cup"
)

if st.button("Check Fact"):

    if claim.strip() == "":
        st.warning("Please enter a claim.")
        st.stop()

    with st.spinner("Running BERT..."):

        label, confidence = classify(claim)

    st.subheader("BERT Prediction")

    c1, c2 = st.columns(2)

    c1.metric("Prediction", label)
    c2.metric("Confidence", f"{confidence:.2f}%")

    with st.spinner("Searching the Internet..."):

        results = search_web(claim)

        evidence, sources = build_evidence(results)
        claim_entities = extract_entities(claim)
        evidence_entities = extract_entities(evidence)
        missing = claim_entities - evidence_entities

    if len(evidence) == 0:

        st.error("Couldn't find enough evidence.")

        st.stop()
    if missing:
        st.subheader("Final AI Verdict")
        st.error("VERDICT: FALSE")
        st.write("### Reason")
        st.write(f"Important entities missing from evidence: {', '.join(missing)}")
        st.subheader("Sources")
        for i, url in enumerate(sources, 1):
            st.write(f"{i}. {url}")
            st.stop()

    prompt = f"""
You are an expert fact checker.

Claim:

{claim}

Evidence:

{evidence}

Rules:

Use ONLY the evidence.

Return exactly in this format.

VERDICT:
(TRUE/FALSE/NOT ENOUGH EVIDENCE)

CONFIDENCE:
(0-100)

SUMMARY:
(2-3 lines)

REASON:
(short explanation)
"""

    with st.spinner("Analyzing evidence using Gemma..."):

        response = ollama.chat(
            model="gemma3:1b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

    st.subheader(" Final AI Verdict")

    st.success(response["message"]["content"])

    st.subheader(" Sources")

    for i, url in enumerate(sources, 1):
        st.markdown(f"{i}. {url}")