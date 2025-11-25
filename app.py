import json
import re
from typing import List, Dict

import streamlit as st
from pypdf import PdfReader
from docx import Document
import nltk
from nltk.tokenize import sent_tokenize

# Ensure NLTK data is available
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ==================== FILE READING ====================

def extract_text_from_file(uploaded_file) -> str:
    """Read PDF / DOCX / TXT and return plain text."""
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
        return text

    elif filename.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)

    elif filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    else:
        raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT.")


# ==================== TEXT CHUNKING ====================

def chunk_text(text: str, max_chars: int = 6000) -> List[str]:
    """Split long contracts into manageable chunks by sentences."""
    sentences = sent_tokenize(text)
    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) > max_chars:
            chunks.append(current)
            current = ""
        current += sent + " "
    if current:
        chunks.append(current)
    return chunks


# ==================== DEMO LEGAL ANALYSIS ENGINE ====================

RISK_KEYWORDS = {
    "High": [
        "indemnity", "indemnification", "penalty", "liquidated damages",
        "termination", "automatic renewal", "auto-renew", "exclusive",
        "liability", "unlimited liability"
    ],
    "Medium": [
        "confidential", "confidentiality", "non-disclosure", "nda",
        "intellectual property", "ip ownership", "warranty", "limitation of liability"
    ],
    "Low": [
        "payment terms", "late fee", "interest", "governing law", "jurisdiction",
        "arbitration", "dispute resolution"
    ],
}


def classify_sentence_risk(sentence: str) -> str | None:
    s_lower = sentence.lower()
    for level, words in RISK_KEYWORDS.items():
        for w in words:
            if w in s_lower:
                return level
    return None


def generate_demo_analysis_for_chunk(chunk: str) -> Dict:
    """Heuristic, rule-based 'AI' – demo mode only, no external APIs."""
    sentences = sent_tokenize(chunk)
    risky_clauses = []

    for sent in sentences:
        risk_level = classify_sentence_risk(sent)
        if risk_level:
            clause = {
                "clause_title": risk_level + " risk clause",
                "clause_snippet": sent.strip(),
                "risk_level": risk_level,
                "risk_reason": _build_risk_reason(sent, risk_level),
                "suggestion_simple_english": _build_suggestion(sent, risk_level),
            }
            risky_clauses.append(clause)

    # Trim to top 5 per chunk
    risky_clauses = risky_clauses[:5]

    # Legal issues hints
    legal_issues = _detect_missing_clauses(chunk)

    # Overall risk based on how many risky clauses are detected
    if len(risky_clauses) >= 4:
        overall_risk = "High"
    elif len(risky_clauses) >= 2:
        overall_risk = "Medium"
    else:
        overall_risk = "Low"

    # Simple summaries
    summary_en = _build_summary_en(chunk, overall_risk, risky_clauses, legal_issues)
    summary_hi = _build_summary_hi(overall_risk, risky_clauses, legal_issues)

    return {
        "overall_risk": overall_risk,
        "risky_clauses": risky_clauses,
        "legal_issues": legal_issues,
        "summary_en": summary_en,
        "summary_hi": summary_hi,
    }


def _build_risk_reason(sentence: str, risk_level: str) -> str:
    s = sentence.lower()
    if "indemnity" in s or "indemnification" in s:
        return "This clause may force the small business to bear heavy losses or legal costs for the other party."
    if "termination" in s or "auto-renew" in s or "automatic renewal" in s:
        return "Termination or auto-renew terms may lock the business into an unfair contract or make it hard to exit."
    if "liability" in s and "unlimited" in s:
        return "Unlimited liability can expose the business to very large financial risk."
    if "confidential" in s:
        return "Confidentiality terms may be one-sided and restrict the business more than the other party."
    if "warranty" in s:
        return "Warranty language may shift quality risk entirely onto the small business."
    if "payment" in s or "late fee" in s or "interest" in s:
        return "Payment terms could lead to cash flow issues or penalties if not managed carefully."
    return f"This sentence contains a typical {risk_level.lower()}-risk legal concept that can affect the business."


def _build_suggestion(sentence: str, risk_level: str) -> str:
    if risk_level == "High":
        return "Ask to cap liability, remove one-sided indemnity, or make termination and renewal more balanced."
    if risk_level == "Medium":
        return "Clarify the clause, make obligations mutual, and ensure responsibilities are clearly defined."
    return "Discuss this clause with the other party and document all clarifications in writing."


def _detect_missing_clauses(text: str) -> List[str]:
    t = text.lower()
    issues = []

    if "dispute" not in t and "arbitration" not in t and "jurisdiction" not in t:
        issues.append("No clear dispute resolution / jurisdiction clause detected.")

    if "confidential" not in t and "non-disclosure" not in t:
        issues.append("No explicit confidentiality or NDA clause found.")

    if "termination" not in t:
        issues.append("Termination conditions are not clearly visible.")

    if "payment" not in t and "fee" not in t and "price" not in t:
        issues.append("Payment / pricing terms are not clearly visible.")

    return issues


def _build_summary_en(text: str, overall_risk: str, risky_clauses: List[Dict], legal_issues: List[str]) -> str:
    num_clauses = len(risky_clauses)
    approx_length = len(text.split())
    bullets = [
        f"Overall contract risk appears **{overall_risk}** for a small or medium business.",
        f"The document is about **{approx_length} words**, with **{num_clauses} key clauses** that may need attention.",
    ]
    if risky_clauses:
        bullets.append(f"Important topics spotted include: {', '.join(sorted(set(_topic_from_clause(c) for c in risky_clauses)))}.")
    if legal_issues:
        bullets.append("Some important clauses may be missing or incomplete (see potential legal issues list).")
    return "\n".join(f"- {b}" for b in bullets)


def _topic_from_clause(clause: Dict) -> str:
    s = clause.get("clause_snippet", "").lower()
    if "payment" in s or "fee" in s:
        return "payment terms"
    if "termination" in s or "renewal" in s:
        return "termination / renewal"
    if "indemnity" in s or "indemnification" in s:
        return "indemnity"
    if "confidential" in s:
        return "confidentiality"
    if "liability" in s:
        return "liability"
    return "general obligations"


def _build_summary_hi(overall_risk: str, risky_clauses: List[Dict], legal_issues: List[str]) -> str:
    risk_hi = {
        "Low": "कम",
        "Medium": "मध्यम",
        "High": "उच्च",
    }.get(overall_risk, "अज्ञात")

    points = [
        f"- इस कॉन्ट्रैक्ट का समग्र जोखिम स्तर **{risk_hi}** माना गया है।",
        "- कुछ धाराएँ छोटे व्यवसाय के लिए थोड़ी जोखिम भरी हो सकती हैं।",
    ]
    if risky_clauses:
        points.append(f"- लगभग {len(risky_clauses)} महत्वपूर्ण धाराएँ मिली हैं जिन्हें ध्यान से पढ़ना चाहिए।")
    if legal_issues:
        points.append("- कुछ ज़रूरी धाराएँ शायद गायब हैं या साफ़ नहीं लिखी गई हैं (नीचे सूची देखें)।")
    return "\n".join(points)


# ==================== AGGREGATION ====================

def aggregate_results(results: List[Dict]) -> Dict:
    risk_order = {"Low": 1, "Medium": 2, "High": 3}
    overall_risk = "Low"
    risky, issues, en_parts, hi_parts = [], [], [], []

    for r in results:
        r_risk = r.get("overall_risk", "Low")
        if risk_order.get(r_risk, 1) > risk_order.get(overall_risk, 1):
            overall_risk = r_risk
        risky.extend(r.get("risky_clauses", []))
        issues.extend(r.get("legal_issues", []))
        en_parts.append(r.get("summary_en", ""))
        hi_parts.append(r.get("summary_hi", ""))

    return {
        "overall_risk": overall_risk,
        "risky_clauses": risky[:10],  # cap for UI
        "legal_issues": list(dict.fromkeys(issues)),  # de-duplicate
        "summary_en": "\n".join(en_parts),
        "summary_hi": "\n".join(hi_parts),
    }


# ==================== STREAMLIT UI ====================

st.set_page_config(page_title="Legal Contract Analysis (Demo Mode)", layout="wide")

st.title("📑 Legal Contract Analysis & Risk Assessment Bot (Demo Mode)")
st.write(
    "Upload a contract (PDF / DOCX / TXT). "
    "This demo performs heuristic legal risk analysis **without external APIs**, "
    "matching hackathon constraints for offline / low-cost environments."
)

uploaded_file = st.file_uploader("Upload contract file", type=["pdf", "docx", "txt"])

if uploaded_file:
    try:
        text = extract_text_from_file(uploaded_file)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.stop()

    st.success("File loaded and parsed successfully ✅")
    st.subheader("Preview of extracted text")
    st.text_area("Preview", text[:3000], height=200)

    if st.button("Analyze Contract (Demo AI)"):
        with st.spinner("Running local legal heuristics (demo analysis)..."):
            chunks = chunk_text(text)
            per_chunk_results = [generate_demo_analysis_for_chunk(c) for c in chunks]
            final = aggregate_results(per_chunk_results)

        st.success("Demo analysis complete ✅")

        st.subheader("Overall Risk Level")
        st.metric("Risk", final.get("overall_risk", "Unknown"))

        st.subheader("Top Risky Clauses (Heuristic Demo)")
        for i, clause in enumerate(final.get("risky_clauses", []), start=1):
            with st.expander(f"Clause {i}: {clause.get('clause_title', 'Unnamed')}"):
                st.write("**Snippet:**")
                st.write(clause.get("clause_snippet", ""))
                st.write("**Risk Level:**", clause.get("risk_level", ""))
                st.write("**Why risky:**", clause.get("risk_reason", ""))
                st.write("**Suggestion (simple English):**", clause.get("suggestion_simple_english", ""))

        st.subheader("Potential Legal Issues (Heuristic Checks)")
        if final.get("legal_issues"):
            for issue in final["legal_issues"]:
                st.write("•", issue)
        else:
            st.write("No obvious missing clauses detected by demo rules.")

        st.subheader("Summary (Simple English)")
        st.write(final.get("summary_en", ""))

        st.subheader("सारांश (सरल हिंदी)")
        st.write(final.get("summary_hi", ""))

        report = json.dumps(final, indent=2, ensure_ascii=False)
        st.download_button(
            "Download JSON Report (Demo)",
            data=report.encode("utf-8"),
            file_name="contract_risk_report_demo.json",
            mime="application/json",
        )

st.info(
    "🛈 This is a **demo / offline mode** using rule-based analysis only. "
    "In a production / fully-compliant hackathon version, the same pipeline can be connected "
    "to Claude 3 or GPT-4 for advanced legal reasoning while keeping the rest of the system identical."
)
