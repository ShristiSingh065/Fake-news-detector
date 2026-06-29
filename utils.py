from ddgs import DDGS
import trafilatura
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    doc = nlp(text)
    return set(ent.text.lower() for ent in doc.ents)

def search_web(query, max_results=8):
    """
    Search DuckDuckGo
    """

    with DDGS() as ddgs:
        results = list(
            ddgs.text(
                query,
                max_results=max_results
            )
        )

    return results


def extract_article(url):

    try:

        downloaded = trafilatura.fetch_url(url)

        if downloaded is None:
            return ""

        article = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False
        )

        if article is None:
            return ""

        return article[:2500]

    except Exception:

        return ""


def build_evidence(results):

    evidence = ""

    sources = []

    for result in results:

        url = result["href"]

        print(f"Reading: {url}")

        article = extract_article(url)

        if len(article) < 300:
            continue

        evidence += f"""

SOURCE:
{url}

ARTICLE:
{article}

"""

        sources.append(url)

        if len(sources) == 3:
            break

    return evidence, sources