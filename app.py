"""
ReviewIQ Pro — SaaS-Ready E-commerce Review Intelligence
=========================================================
Install:
    pip install streamlit pandas textblob plotly wordcloud matplotlib
                reportlab scikit-learn
    python -m textblob.download_corpora
Run:
    streamlit run app.py
"""

import io
import re
import textwrap
from collections import Counter
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from textblob import TextBlob
from wordcloud import WordCloud

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PAGE CONFIG & GLOBAL CSS  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="ReviewIQ Pro", page_icon="⚡", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"]   { font-family: 'Inter', sans-serif !important; }
[data-testid="stSidebar"]    { background: #0b0f1a !important; }
.block-container             { padding-top: 2rem !important; }
h1  { font-size:1.9rem !important; font-weight:800 !important; letter-spacing:-0.02em !important; }
h2  { font-size:1.15rem !important; font-weight:700 !important; }
h3  { font-size:1rem !important;   font-weight:600 !important; }
[data-testid="stMetric"]     { background:#131929; border-radius:12px; padding:14px !important;
                                border:1px solid #1e2d45 !important; }
[data-testid="stMetricLabel"]  > div { font-size:11px !important; text-transform:uppercase !important;
                                        letter-spacing:.07em !important; color:#5a7299 !important; }
[data-testid="stMetricValue"]  > div { font-size:28px !important; font-weight:800 !important; }
.stButton > button           { width:100%; border-radius:8px !important; font-weight:600 !important; }
div[data-testid="stHorizontalBlock"] > div { gap: 0.75rem !important; }
</style>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONSTANTS & REGISTRIES
# ═══════════════════════════════════════════════════════════════════════════════

ISSUE_META = {
    "Quality": {
        "kw":      "poor bad broken defective flimsy fake quality cheap cracked",
        "color":   "#FF5370", "weight": 1.5,
        "effort":  4,   # effort to fix (1=easy … 5=hard)
        "insight": ("Customers are consistently reporting quality failures. "
                    "This directly suppresses your star rating, increases return rates, "
                    "and damages long-term brand trust — the most expensive problem to recover from."),
        "root":    "Supplier inconsistency, weak QC process, or misleading product imagery.",
        "actions": ["Implement pre-shipment quality inspection with a third-party QC provider.",
                    "Update product listings with accurate photos and honest descriptions.",
                    "Introduce a defect-rate threshold: reject any batch exceeding 2% defects."],
    },
    "Delivery": {
        "kw":      "delivery late delay shipping dispatch courier arrived weeks",
        "color":   "#FFC247", "weight": 1.2,
        "effort":  3,
        "insight": ("Recurring delivery delays are eroding post-purchase satisfaction. "
                    "Customers who wait longer than expected rarely repurchase, "
                    "and negative delivery reviews have an outsized effect on new buyer confidence."),
        "root":    "Carrier SLA violations, inaccurate estimated delivery windows, or warehouse bottlenecks.",
        "actions": ["Audit carrier performance monthly; switch if SLA breach rate exceeds 10%.",
                    "Display realistic delivery windows on product pages (not best-case estimates).",
                    "Send proactive delay notifications via email/SMS before customers complain."],
    },
    "Size / Fit": {
        "kw":      "size small large fit tight loose measurements fitting chart",
        "color":   "#A78BFA", "weight": 1.3,
        "effort":  2,
        "insight": ("Sizing inconsistencies are triggering avoidable returns and low ratings. "
                    "When customers cannot trust the size chart, they abandon or leave frustrated reviews."),
        "root":    "Inaccurate size charts, lack of fit guidance, or inconsistent manufacturing tolerances.",
        "actions": ["Publish a detailed size guide with actual garment measurements (not just S/M/L).",
                    "Add a 'How does it fit?' customer Q&A section to the product page.",
                    "Audit manufacturing tolerances across production batches to ensure consistency."],
    },
    "Price / Value": {
        "kw":      "expensive overpriced price value worth costly cheap money",
        "color":   "#4DA6FF", "weight": 1.1,
        "effort":  2,
        "insight": ("Customers feel the product does not justify its price point. "
                    "This perception gap reduces conversion rates and encourages negative word-of-mouth."),
        "root":    "Price positioned above perceived value, or value differentiators not communicated clearly.",
        "actions": ["Rewrite product descriptions to lead with concrete benefits, not features.",
                    "Introduce a comparison table showing your product vs alternatives.",
                    "Consider a bundle or 'starter pack' offer to improve perceived value."],
    },
    "Support": {
        "kw":      "support service response help rude unhelpful ignored customer",
        "color":   "#4EFFA0", "weight": 1.2,
        "effort":  3,
        "insight": ("Poor support experiences are documented publicly. "
                    "One bad interaction often produces multiple negative touchpoints: "
                    "a low rating, a chargeback, and a lost customer."),
        "root":    "Slow response times, under-trained agents, or no clear escalation process.",
        "actions": ["Set a maximum 4-hour first-response SLA during business hours.",
                    "Create a support script library for the top 10 most common complaints.",
                    "Follow up proactively 48 hours after resolving an issue to confirm satisfaction."],
    },
    "Packaging": {
        "kw":      "packaging box damaged crushed wrapped container arrived broken",
        "color":   "#FF9F43", "weight": 1.0,
        "effort":  2,
        "insight": ("Products arriving damaged due to inadequate packaging generate "
                    "preventable negative reviews. Each damaged shipment costs 3–5× the packaging saving."),
        "root":    "Under-engineered packaging for product fragility, or carrier mishandling.",
        "actions": ["Conduct a drop-test on current packaging; upgrade foam/bubble wrap rating.",
                    "Add 'Fragile' and 'This Side Up' labelling to trigger careful handling.",
                    "Photograph packaged goods before dispatch to support damage dispute claims."],
    },
}

# Niche terminology overrides
NICHE_LABELS = {
    "Amazon":   {"platform": "Amazon", "orders": "orders",    "listing": "product listing"},
    "Shopify":  {"platform": "Shopify", "orders": "orders",   "listing": "store page"},
    "Generic":  {"platform": "your store", "orders": "orders","listing": "product page"},
}

STOPWORDS = set(
    "the a an and or but in on at to for of with is it was i my me this that so very "
    "have had be are not too just got get did do its they their will would from product "
    "item order bought purchase one use used also really quite".split()
)

# Reply templates keyed by detected issue
REPLY_TEMPLATES = {
    "Quality":       ("Thank you for your feedback. We sincerely apologise that the product did not meet "
                      "your quality expectations. This is not the standard we hold ourselves to. We are "
                      "investigating this with our quality team and would love to make it right — please "
                      "contact us directly so we can arrange a replacement or full refund."),
    "Delivery":      ("We truly apologise for the delay in delivering your order. We understand how "
                      "frustrating this can be, especially when you were counting on timely arrival. "
                      "We are working with our logistics partner to resolve this and will ensure faster "
                      "processing going forward. Please reach out so we can compensate you appropriately."),
    "Size / Fit":    ("Thank you for letting us know about the sizing issue. We apologise that our size "
                      "guide did not accurately represent the product. Your feedback is helping us improve "
                      "our size charts. Please contact us for a free exchange or full refund — we want you "
                      "to have a product that fits perfectly."),
    "Price / Value": ("We appreciate your honest feedback on value. We are always working to ensure our "
                      "pricing reflects the quality we deliver. If you feel the product did not match its "
                      "price point, please contact us — we would like to understand your experience better "
                      "and find a resolution that works for you."),
    "Support":       ("We are deeply sorry to hear about your experience with our support team. This is "
                      "not the standard of service we aim to provide. Your feedback has been escalated to "
                      "our management team. Please contact us directly so we can personally resolve your "
                      "concern and ensure this does not happen again."),
    "Packaging":     ("We sincerely apologise that your order arrived damaged. This is unacceptable and "
                      "we take full responsibility. We are reviewing our packaging process immediately. "
                      "Please contact us with a photo of the damage so we can send a replacement or "
                      "issue a full refund right away."),
    "General":       ("Thank you for taking the time to share your experience. We sincerely apologise "
                      "that your order did not meet your expectations. Customer satisfaction is our top "
                      "priority, and we take all feedback seriously. Please contact our support team "
                      "directly so we can resolve this issue for you as quickly as possible."),
}

SAMPLE = pd.DataFrame([
    ("Great product, super fast delivery!", 5, "Earbuds",   "2024-01-03"),
    ("Delivery was very late, ruined my gift.", 2, "Earbuds", "2024-01-05"),
    ("Very poor quality, broke after 2 days.", 1, "Phone Case","2024-01-07"),
    ("Amazing sound quality, worth every penny!", 5, "Earbuds","2024-01-09"),
    ("Size is too small, does not fit at all.", 2, "Shoes",  "2024-01-11"),
    ("Customer service was rude and unhelpful.", 1, "Phone Case","2024-01-13"),
    ("Late delivery ruined the whole experience.", 2, "Shoes","2024-01-15"),
    ("Excellent quality! Will buy again.", 5, "Earbuds",    "2024-01-17"),
    ("Too expensive for this build quality.", 2, "Phone Case","2024-01-19"),
    ("Packaging was crushed and damaged on arrival.", 2, "Shoes","2024-01-21"),
    ("Perfect fit and very comfortable.", 5, "Shoes",       "2024-01-23"),
    ("Support team resolved my issue quickly.", 4, "Earbuds","2024-01-25"),
    ("Battery life is outstanding, love it.", 5, "Earbuds", "2024-02-01"),
    ("Delivery was on time and well packed.", 4, "Phone Case","2024-02-05"),
    ("Product looks cheap, not as advertised.", 1, "Phone Case","2024-02-08"),
    ("Great value for money, highly recommend.", 5, "Shoes","2024-02-10"),
    ("Broken on arrival, very disappointed.", 1, "Earbuds", "2024-02-13"),
    ("Size chart is completely wrong.", 2, "Shoes",         "2024-02-15"),
    ("Fast support response, resolved quickly.", 4, "Phone Case","2024-02-18"),
    ("Overpriced compared to similar products.", 2, "Earbuds","2024-02-20"),
    ("Shoes feel flimsy, not worth the price.", 1, "Shoes", "2024-02-22"),
    ("Love the design, very stylish.", 5, "Phone Case",     "2024-02-24"),
    ("Shipping took 3 weeks, unacceptable delay.", 1, "Earbuds","2024-03-01"),
    ("Comfortable and lightweight, great purchase!", 5, "Shoes","2024-03-05"),
    ("The case cracked within a week of use.", 1, "Phone Case","2024-03-08"),
], columns=["review", "rating", "product", "date"])

CHART = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#6b7fa3"), margin=dict(l=8, r=8, t=28, b=8),
)
SENT_COLORS = {"Positive": "#4EFFA0", "Negative": "#FF5370", "Neutral": "#FFC247"}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. CORE BUSINESS LOGIC FUNCTIONS  (existing — unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_priority_score(count, avg_neg_polarity, weight, total_neg):
    freq = count / max(total_neg, 1)
    return round(freq * abs(avg_neg_polarity) * weight * 100, 2)


def get_health_status(risk_pct):
    if risk_pct >= 40:
        return "🔴 High Risk", "#FF5370", "Immediate action required."
    if risk_pct >= 20:
        return "🟡 Moderate Risk", "#FFC247", "Several issues need attention."
    return "🟢 Healthy", "#4EFFA0", "Good standing — maintain quality."


def executive_summary_text(issue_df, risk_pct, avg_pol):
    health_label, _, health_note = get_health_status(risk_pct)
    if issue_df.empty:
        return {"health": health_label,
                "key_insight": "No dominant issue patterns were detected in negative reviews.",
                "recommendation": "Maintain current quality standards and continue monitoring reviews."}
    top = issue_df.iloc[0]
    insight = (f"Your most critical problem is **{top['Issue']}**, affecting "
               f"**{top['Pct']}%** of negative reviews with a priority score of **{top['PriorityScore']}**. "
               f"{top['Insight']}")
    rec = (f"Addressing **{top['Issue']}** should be your immediate priority. "
           f"Resolving this issue has the highest potential to improve customer satisfaction "
           f"and reduce negative review volume.")
    return {"health": health_label, "key_insight": insight, "recommendation": rec}


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NEW FEATURE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# ── 4a. ROI / Revenue Impact ─────────────────────────────────────────────────

def compute_revenue_impact(monthly_orders, avg_order_value, risk_pct):
    """
    Conservative model:
      - Each 1% negative review rate ≈ 0.7% conversion loss
      - Revenue loss  = orders × AOV × (risk_pct × 0.007)
      - Recovery gain = 60% of that loss (realistic fix improvement)
    """
    monthly_revenue    = monthly_orders * avg_order_value
    conversion_loss_pct = risk_pct * 0.007
    revenue_loss        = round(monthly_revenue * conversion_loss_pct)
    recovery_gain       = round(revenue_loss * 0.60)
    annual_loss         = revenue_loss * 12
    return {
        "monthly_revenue":  monthly_revenue,
        "revenue_loss":     revenue_loss,
        "recovery_gain":    recovery_gain,
        "annual_loss":      annual_loss,
        "loss_pct":         round(conversion_loss_pct * 100, 2),
    }


# ── 4b. Competitor Analysis ──────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def analyse_competitor(reviews_tuple):
    """Run same analysis pipeline on competitor reviews."""
    rows = []
    for r in reviews_tuple:
        r = str(r).strip()
        if len(r) < 3:
            continue
        b   = TextBlob(r)
        pol = round(b.sentiment.polarity, 3)
        sub = round(b.sentiment.subjectivity, 3)
        label = "Positive" if pol > 0.05 else "Negative" if pol < -0.05 else "Neutral"
        rows.append({"review": r, "Sentiment": label, "Polarity": pol, "Subjectivity": sub})
    df = pd.DataFrame(rows)

    neg_df    = df[df["Sentiment"] == "Negative"]
    total_neg = len(neg_df)
    issue_rows = []
    for name, meta in ISSUE_META.items():
        kws  = meta["kw"].split()
        mask = neg_df["review"].str.lower().apply(lambda r: any(w in r for w in kws))
        cnt  = int(mask.sum())
        if cnt == 0:
            continue
        avg_pol = round(float(neg_df[mask]["Polarity"].mean()), 3)
        pct     = round(cnt / max(total_neg, 1) * 100, 1)
        score   = compute_priority_score(cnt, avg_pol, meta["weight"], total_neg)
        issue_rows.append({"Issue": name, "Count": cnt, "Pct": pct,
                           "PriorityScore": score, "Color": meta["color"]})
    issue_df = (pd.DataFrame(issue_rows).sort_values("PriorityScore", ascending=False)
                  .reset_index(drop=True) if issue_rows else pd.DataFrame())
    return df, issue_df


def render_competitor_comparison(my_df, my_issue_df, comp_df, comp_issue_df):
    """Render side-by-side competitor comparison UI."""
    my_neg   = round((my_df["Sentiment"]   == "Negative").sum() / len(my_df)   * 100, 1)
    comp_neg = round((comp_df["Sentiment"] == "Negative").sum() / len(comp_df) * 100, 1)
    my_pol   = round(float(my_df["Polarity"].mean()), 2)
    comp_pol = round(float(comp_df["Polarity"].mean()), 2)

    st.markdown("#### 📊 Side-by-Side Comparison")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Your Negative %",       f"{my_neg}%")
    c2.metric("Competitor Negative %", f"{comp_neg}%",
              delta=f"{round(comp_neg - my_neg, 1)}% vs you",
              delta_color="inverse")
    c3.metric("Your Avg Polarity",       f"{my_pol:+.2f}")
    c4.metric("Competitor Avg Polarity", f"{comp_pol:+.2f}",
              delta=f"{round(comp_pol - my_pol, 2):+.2f} vs you")

    # Verdict
    if my_neg < comp_neg:
        st.success(f"✅ You have **fewer negative reviews** ({my_neg}%) than your competitor ({comp_neg}%). "
                   f"Maintain your advantage.")
    else:
        st.error(f"⚠️ Your negative rate ({my_neg}%) is **higher** than your competitor ({comp_neg}%). "
                 f"You are losing ground — prioritise your top issues.")

    st.markdown("#### Issue Overlap — Where You Win & Lose")
    if my_issue_df.empty and comp_issue_df.empty:
        st.info("No issues detected in either dataset.")
        return

    all_issues = list(ISSUE_META.keys())
    my_pcts    = {r["Issue"]: r["Pct"] for _, r in my_issue_df.iterrows()}
    comp_pcts  = {r["Issue"]: r["Pct"] for _, r in comp_issue_df.iterrows()}

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=all_issues,
        y=[my_pcts.get(i, 0) for i in all_issues],
        name="You", marker=dict(color="#4EFFA0", opacity=0.85, line=dict(width=0)),
        text=[f"{my_pcts.get(i,0)}%" for i in all_issues], textposition="outside",
        textfont=dict(color="#e2eaf8"),
    ))
    fig.add_trace(go.Bar(
        x=all_issues,
        y=[comp_pcts.get(i, 0) for i in all_issues],
        name="Competitor", marker=dict(color="#FF5370", opacity=0.85, line=dict(width=0)),
        text=[f"{comp_pcts.get(i,0)}%" for i in all_issues], textposition="outside",
        textfont=dict(color="#e2eaf8"),
    ))
    fig.update_layout(**CHART, height=320, barmode="group",
                      xaxis=dict(tickfont=dict(color="#e2eaf8"), showgrid=False),
                      yaxis=dict(title="% of negatives", showgrid=False),
                      legend=dict(font=dict(size=12)))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Specific wins/losses
    for issue in all_issues:
        mine  = my_pcts.get(issue, 0)
        theirs = comp_pcts.get(issue, 0)
        diff   = round(mine - theirs, 1)
        if abs(diff) >= 5:
            if diff > 0:
                st.warning(f"⚠️ **{issue}**: You are worse by {diff}% — competitor has fewer complaints here.")
            else:
                st.success(f"✅ **{issue}**: You are better by {abs(diff)}% — use this as a selling point.")


# ── 4c. Priority Matrix ──────────────────────────────────────────────────────

def render_priority_matrix(issue_df):
    """2×2 Impact vs Effort scatter plot."""
    if issue_df.empty:
        st.info("No issues detected — matrix unavailable.")
        return

    fig = go.Figure()

    # Quadrant shading
    for x0, x1, y0, y1, label, color in [
        (0, 3, 3, 5, "Fix First\n(High Impact, Low Effort)",   "rgba(78,255,160,0.06)"),
        (3, 5, 3, 5, "Plan It\n(High Impact, High Effort)",    "rgba(255,194,71,0.06)"),
        (0, 3, 0, 3, "Quick Wins\n(Low Impact, Low Effort)",   "rgba(77,166,255,0.06)"),
        (3, 5, 0, 3, "Deprioritise\n(Low Impact, High Effort)","rgba(255,83,112,0.06)"),
    ]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                      fillcolor=color, line=dict(width=0))
        fig.add_annotation(x=(x0+x1)/2, y=(y0+y1)/2,
                           text=label.replace("\n", "<br>"),
                           showarrow=False, font=dict(size=10, color="#5a7299"),
                           align="center")

    for _, row in issue_df.iterrows():
        effort = ISSUE_META.get(row["Issue"], {}).get("effort", 3)
        impact = row["PriorityScore"]
        fig.add_trace(go.Scatter(
            x=[effort], y=[impact],
            mode="markers+text",
            text=[row["Issue"]],
            textposition="top center",
            textfont=dict(size=11, color="#e2eaf8"),
            marker=dict(size=18, color=row["Color"], opacity=0.9, line=dict(width=0)),
            hovertemplate=(f"<b>{row['Issue']}</b><br>"
                           f"Impact (Priority Score): {impact}<br>"
                           f"Effort: {effort}/5<extra></extra>"),
            showlegend=False,
        ))

    fig.add_vline(x=3, line=dict(color="#5a7299", dash="dash", width=1))
    fig.add_hline(y=issue_df["PriorityScore"].median(),
                  line=dict(color="#5a7299", dash="dash", width=1))
    fig.update_layout(
        **CHART, height=440,
        xaxis=dict(title="Effort to Fix  (1=Easy → 5=Hard)", range=[0, 5.5],
                   showgrid=False, tickfont=dict(color="#e2eaf8")),
        yaxis=dict(title="Business Impact (Priority Score)", showgrid=False,
                   tickfont=dict(color="#e2eaf8")),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Issues in the top-left quadrant (Fix First) give you the best ROI — high impact, low effort.")


# ── 4d. Review Clustering ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cluster_reviews(reviews_tuple, n_clusters=4):
    """TF-IDF + KMeans clustering. Returns list of (label, keywords, sample_reviews)."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.cluster import KMeans

        reviews = list(reviews_tuple)
        if len(reviews) < n_clusters * 2:
            return []

        vec    = TfidfVectorizer(max_features=200, stop_words="english", ngram_range=(1, 2))
        X      = vec.fit_transform(reviews)
        km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(X)

        terms      = vec.get_feature_names_out()
        order_cent = km.cluster_centers_.argsort()[:, ::-1]

        clusters = []
        for i in range(n_clusters):
            top_kws   = [terms[j] for j in order_cent[i, :5]]
            cluster_name = " / ".join(top_kws[:3]).title()
            samples   = [reviews[idx] for idx, l in enumerate(labels) if l == i][:3]
            count     = int((labels == i).sum())
            clusters.append({
                "id":       i + 1,
                "name":     cluster_name,
                "keywords": top_kws,
                "samples":  samples,
                "count":    count,
            })
        clusters.sort(key=lambda c: c["count"], reverse=True)
        return clusters
    except Exception:
        return []


def render_clusters(clusters):
    if not clusters:
        st.info("Not enough reviews to cluster (need at least 8). Upload a larger dataset.")
        return
    for c in clusters:
        with st.expander(f"🗂 Theme {c['id']}: **{c['name']}**  ({c['count']} reviews)"):
            st.markdown(f"**Top keywords:** `{'`  `'.join(c['keywords'])}`")
            st.markdown("**Sample reviews:**")
            for s in c["samples"]:
                st.markdown(f"> *\"{s}\"*")


# ── 4e. PDF Report ───────────────────────────────────────────────────────────

def build_pdf_report(total, pos, neg, neu, risk, avg_p, issue_df, roi=None):
    """Generate a professional PDF using reportlab. Returns bytes."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable, PageBreak)

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                leftMargin=2*cm, rightMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)

        styles  = getSampleStyleSheet()
        DARK    = colors.HexColor("#0b0f1a")
        ACCENT  = colors.HexColor("#4EFFA0")
        RED     = colors.HexColor("#FF5370")
        AMBER   = colors.HexColor("#FFC247")
        MUTED   = colors.HexColor("#5a7299")
        WHITE   = colors.white
        LIGHT   = colors.HexColor("#e2eaf8")

        def H1(text):
            return Paragraph(text, ParagraphStyle("h1p", parent=styles["Heading1"],
                             fontSize=22, textColor=LIGHT, spaceAfter=6))
        def H2(text):
            return Paragraph(text, ParagraphStyle("h2p", parent=styles["Heading2"],
                             fontSize=14, textColor=ACCENT, spaceAfter=4))
        def H3(text):
            return Paragraph(text, ParagraphStyle("h3p", parent=styles["Heading3"],
                             fontSize=11, textColor=LIGHT, spaceAfter=3))
        def Body(text):
            return Paragraph(text, ParagraphStyle("bodyp", parent=styles["Normal"],
                             fontSize=9.5, textColor=MUTED, leading=14, spaceAfter=4))
        def SP(n=8):
            return Spacer(1, n)
        def HR():
            return HRFlowable(width="100%", thickness=0.5, color=MUTED, spaceAfter=6)

        risk_label = "HIGH" if risk >= 40 else "MODERATE" if risk >= 20 else "LOW"
        health_color = RED if risk >= 40 else AMBER if risk >= 20 else ACCENT
        now = datetime.now().strftime("%B %d, %Y")

        story = []

        # ── Title page ──
        story += [SP(60),
                  H1("ReviewIQ Pro"),
                  Paragraph("Executive Client Report", ParagraphStyle("sub", fontSize=13,
                             textColor=MUTED, spaceAfter=4)),
                  Body(f"Generated: {now}"),
                  SP(16), HR(), SP(8)]

        # Risk badge table
        badge_data = [[Paragraph(f"<b>Risk Level: {risk_label}</b>",
                                  ParagraphStyle("badge", fontSize=12,
                                                 textColor=WHITE))]]
        badge_tbl = Table(badge_data, colWidths=[5*cm])
        badge_tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,-1), health_color),
            ("ROUNDEDCORNERS", [6]),
            ("ALIGN",       (0,0), (-1,-1), "CENTER"),
            ("TOPPADDING",  (0,0), (-1,-1), 8),
            ("BOTTOMPADDING",(0,0),(-1,-1), 8),
        ]))
        story += [badge_tbl, SP(40), PageBreak()]

        # ── Executive Summary ──
        story += [H2("1. Executive Summary"), HR()]
        kpi_data = [
            ["Metric", "Value"],
            ["Total Reviews",    str(total)],
            ["Positive Reviews", f"{pos} ({round(pos/total*100)}%)"],
            ["Negative Reviews", f"{neg} ({risk}%)"],
            ["Neutral Reviews",  f"{neu} ({round(neu/total*100)}%)"],
            ["Avg Polarity",     f"{avg_p:+.2f}"],
            ["Risk Level",       risk_label],
        ]
        kpi_tbl = Table(kpi_data, colWidths=[7*cm, 8*cm])
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0),  colors.HexColor("#1e2d45")),
            ("TEXTCOLOR",    (0,0), (-1,0),  ACCENT),
            ("FONTSIZE",     (0,0), (-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#0e1520"), colors.HexColor("#131929")]),
            ("TEXTCOLOR",    (0,1), (-1,-1), LIGHT),
            ("GRID",         (0,0), (-1,-1), 0.3, colors.HexColor("#1e2d45")),
            ("TOPPADDING",   (0,0), (-1,-1), 6),
            ("BOTTOMPADDING",(0,0),(-1,-1),  6),
        ]))
        story += [kpi_tbl, SP(12)]

        if not issue_df.empty:
            top = issue_df.iloc[0]
            story += [
                H3("Key Finding"),
                Body(f"The most critical issue is <b>{top['Issue']}</b>, appearing in "
                     f"{top['Pct']}% of negative reviews (Priority Score: {top['PriorityScore']})."),
                Body(top["Insight"]),
                SP(8),
            ]

        # ── Revenue Impact ──
        if roi:
            story += [SP(6), H2("2. Revenue Impact"), HR(),
                      Body(f"Monthly Revenue Base: ₹{roi['monthly_revenue']:,}"),
                      Body(f"Estimated Monthly Revenue Loss: ₹{roi['revenue_loss']:,} "
                           f"({roi['loss_pct']}% conversion drag from {risk}% negative rate)"),
                      Body(f"Potential Recovery (if issues fixed): ₹{roi['recovery_gain']:,}/month"),
                      Body(f"Annualised Revenue Risk: ₹{roi['annual_loss']:,}"),
                      SP(8)]
            section_offset = 1
        else:
            section_offset = 0

        # ── Priority Issues ──
        story += [H2(f"{2 + section_offset}. Priority Issue Ranking"), HR()]
        if issue_df.empty:
            story.append(Body("No significant issues detected in negative reviews."))
        else:
            for i, (_, row) in enumerate(issue_df.iterrows(), 1):
                story += [
                    H3(f"#{i}  {row['Issue']}  —  Score {row['PriorityScore']}"),
                    Body(f"Frequency: {row['Pct']}% of negative reviews  |  "
                         f"Avg Polarity: {row['AvgPolarity']:+.3f}"),
                    Body(row["Insight"]),
                    SP(4),
                ]

        # ── Action Plan ──
        story += [SP(6), H2(f"{3 + section_offset}. Action Plan"), HR()]
        for i, (_, row) in enumerate(issue_df.iterrows(), 1):
            story += [H3(f"Issue #{i}: {row['Issue']}"),
                      Body(f"Root Cause: {row['Root']}")]
            for j, act in enumerate(row["Actions"], 1):
                story.append(Body(f"  {j}. {act}"))
            story.append(SP(6))

        story += [SP(12), HR(),
                  Body("This report was generated by ReviewIQ Pro. Confidential.")]

        doc.build(story)
        return buf.getvalue()

    except ImportError:
        return None


# ── 4f. Response Generator ───────────────────────────────────────────────────

def detect_issue_for_review(review_text):
    """Match a review to the most relevant issue category."""
    review_lower = review_text.lower()
    for name, meta in ISSUE_META.items():
        if any(w in review_lower for w in meta["kw"].split()):
            return name
    return "General"


def generate_reply(review_text):
    """Return a template-based professional reply for a negative review."""
    issue   = detect_issue_for_review(review_text)
    template = REPLY_TEMPLATES[issue]
    return template


# ── 4g. Trend Analysis ───────────────────────────────────────────────────────

def render_trend_analysis(df):
    """Render sentiment trend over time. Skips gracefully if no date column."""
    if "date" not in df.columns:
        st.info("Add a **date** column to your CSV to enable trend analysis.")
        return
    try:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        if df.empty:
            st.info("No valid dates found in the date column.")
            return

        df["month"] = df["date"].dt.to_period("M").astype(str)
        trend = (df.groupby(["month", "Sentiment"])
                   .size()
                   .reset_index(name="count"))
        pivot = trend.pivot(index="month", columns="Sentiment", values="count").fillna(0)
        pivot = pivot.sort_index()

        fig = go.Figure()
        for sent, color in SENT_COLORS.items():
            if sent in pivot.columns:
                fig.add_trace(go.Scatter(
                    x=pivot.index.tolist(), y=pivot[sent].tolist(),
                    name=sent, mode="lines+markers",
                    line=dict(color=color, width=2),
                    marker=dict(size=7, color=color),
                    hovertemplate=f"<b>{sent}</b><br>%{{x}}: %{{y}} reviews<extra></extra>",
                ))
        fig.update_layout(**CHART, height=320,
                          xaxis=dict(title="Month", showgrid=False,
                                     tickfont=dict(color="#e2eaf8")),
                          yaxis=dict(title="Review Count", showgrid=False,
                                     tickfont=dict(color="#e2eaf8")),
                          legend=dict(font=dict(size=12)))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # Polarity trend
        pol_trend = df.groupby("month")["Polarity"].mean().reset_index()
        pol_trend.columns = ["month", "avg_polarity"]
        fig2 = go.Figure(go.Scatter(
            x=pol_trend["month"], y=pol_trend["avg_polarity"],
            mode="lines+markers",
            line=dict(color="#4EFFA0", width=2),
            marker=dict(size=7, color="#4EFFA0"),
            fill="tozeroy", fillcolor="rgba(78,255,160,0.07)",
            hovertemplate="<b>%{x}</b><br>Avg Polarity: %{y:.2f}<extra></extra>",
        ))
        fig2.add_hline(y=0, line=dict(color="#5a7299", dash="dash", width=1))
        fig2.update_layout(**CHART, height=220,
                           xaxis=dict(title="Month", showgrid=False,
                                      tickfont=dict(color="#e2eaf8")),
                           yaxis=dict(title="Avg Polarity", showgrid=False,
                                      tickfont=dict(color="#e2eaf8")))
        st.markdown("**Average Polarity Trend**")
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    except Exception as e:
        st.warning(f"Trend analysis skipped: {e}")


# ── 4h. Build Enhanced Report (txt, now includes ROI) ────────────────────────

def build_report(df, issue_df, total, pos, neg, neu, risk, avg_p, roi=None, niche="Generic"):
    now    = datetime.now().strftime("%B %d, %Y  %H:%M")
    stars  = "=" * 58
    dashes = "-" * 58
    nl = NICHE_LABELS.get(niche, NICHE_LABELS["Generic"])

    lines = [
        stars,
        f"  REVIEWIQ PRO — EXECUTIVE CLIENT REPORT",
        f"  Platform : {nl['platform']}",
        f"  Generated: {now}",
        f"  Reviews  : {total}  |  Risk: {'HIGH' if risk>=40 else 'MODERATE' if risk>=20 else 'LOW'}",
        stars, "",
        "1. EXECUTIVE SUMMARY", dashes,
    ]
    health, _, _ = get_health_status(risk)
    lines += [f"  Overall Health  : {health}",
              f"  Avg Sentiment   : {avg_p:+.2f}",
              f"  Positive        : {pos} ({round(pos/total*100)}%)",
              f"  Negative        : {neg} ({risk}%)",
              f"  Neutral         : {neu} ({round(neu/total*100)}%)", ""]

    if roi:
        lines += [
            "2. REVENUE IMPACT", dashes,
            f"  Monthly Revenue Base : ₹{roi['monthly_revenue']:,}",
            f"  Est. Monthly Loss    : ₹{roi['revenue_loss']:,}  ({roi['loss_pct']}% conversion drag)",
            f"  Recovery Potential   : ₹{roi['recovery_gain']:,}/month if top issues resolved",
            f"  Annualised Risk      : ₹{roi['annual_loss']:,}", "",
        ]
        sec = 3
    else:
        sec = 2

    lines += [f"{sec}. PRIORITY ISSUE RANKING", dashes]
    if issue_df.empty:
        lines.append("  No significant issues detected.")
    else:
        for i, (_, r) in enumerate(issue_df.iterrows(), 1):
            tag = "  🔥 TOP PRIORITY" if i == 1 else ""
            lines += [f"  #{i}  {r['Issue']}{tag}",
                      f"      Score    : {r['PriorityScore']}",
                      f"      Frequency: {r['Pct']}% of negative reviews",
                      f"      Impact   : {r['Insight']}", ""]

    lines += [f"{sec+1}. ACTION PLAN", dashes]
    for i, (_, r) in enumerate(issue_df.iterrows(), 1):
        lines += [f"  Issue #{i}: {r['Issue']}", f"  Root     : {r['Root']}"]
        for j, act in enumerate(r["Actions"], 1):
            lines.append(f"    {j}. {act}")
        lines.append("")

    lines += [f"{sec+2}. KEY INSIGHTS", dashes]
    neg_reviews = df[df["Sentiment"] == "Negative"]["review"]
    all_neg_words = [w for rv in neg_reviews
                     for w in re.findall(r"\b[a-z]{3,}\b", rv.lower())
                     if w not in STOPWORDS]
    top_words = Counter(all_neg_words).most_common(5)
    lines.append(f"  Avg polarity: {avg_p:+.2f} — "
                 + ("Good standing." if avg_p > 0.1 else
                    "Near neutral — improvements needed." if avg_p >= -0.1
                    else "Negative sentiment dominates — urgent action needed."))
    lines.append("\n  Top complaint words:")
    for w, c in top_words:
        lines.append(f"    '{w}' — {c} times")

    lines += ["", stars, "  Report by ReviewIQ Pro  |  Confidential", stars]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. CACHED CORE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def analyse(reviews: tuple):
    rows = []
    for r in reviews:
        r = str(r).strip()
        if len(r) < 3:
            continue
        b   = TextBlob(r)
        pol = round(b.sentiment.polarity, 3)
        sub = round(b.sentiment.subjectivity, 3)
        label = "Positive" if pol > 0.05 else "Negative" if pol < -0.05 else "Neutral"
        rows.append({"review": r, "Sentiment": label, "Polarity": pol, "Subjectivity": sub})
    df = pd.DataFrame(rows)

    neg_df    = df[df["Sentiment"] == "Negative"]
    total_neg = len(neg_df)

    issue_rows = []
    for name, meta in ISSUE_META.items():
        kws  = meta["kw"].split()
        mask = neg_df["review"].str.lower().apply(lambda r: any(w in r for w in kws))
        matched = neg_df[mask]
        cnt  = int(mask.sum())
        if cnt == 0:
            continue
        avg_pol = round(float(matched["Polarity"].mean()), 3)
        pct     = round(cnt / max(total_neg, 1) * 100, 1)
        score   = compute_priority_score(cnt, avg_pol, meta["weight"], total_neg)
        issue_rows.append({
            "Issue": name, "Count": cnt, "Pct": pct,
            "AvgPolarity": avg_pol, "PriorityScore": score,
            "Color": meta["color"], "Insight": meta["insight"],
            "Root": meta["root"], "Actions": meta["actions"],
        })

    issue_df = (pd.DataFrame(issue_rows).sort_values("PriorityScore", ascending=False)
                  .reset_index(drop=True) if issue_rows else pd.DataFrame())

    all_words = [w for r in df["review"]
                 for w in re.findall(r"\b[a-z]{3,}\b", r.lower())
                 if w not in STOPWORDS]
    return df, issue_df, Counter(all_words).most_common(20)


@st.cache_data(show_spinner=False)
def wordcloud_fig(text: str, cmap: str = "cool"):
    wc = WordCloud(width=800, height=280, background_color=None, mode="RGBA",
                   colormap=cmap, max_words=60).generate(text or "no data")
    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.patch.set_facecolor("none"); ax.set_facecolor("none")
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚡ ReviewIQ Pro")
    st.caption("SaaS-Ready Review Intelligence")
    st.divider()

    page = st.radio(
        "Navigate",
        ["Summary", "Issues", "Insights", "Revenue", "Competitor",
         "Matrix", "Clusters", "Trends", "Reviews", "Export"],
        format_func=lambda x: {
            "Summary":    "🏠  Executive Summary",
            "Issues":     "🔥  Issue Analysis",
            "Insights":   "📊  Deep Insights",
            "Revenue":    "💰  Revenue Impact",
            "Competitor": "🆚  Competitor Analysis",
            "Matrix":     "📐  Priority Matrix",
            "Clusters":   "🧪  Review Clusters",
            "Trends":     "📈  Trend Analysis",
            "Reviews":    "💬  Review Explorer",
            "Export":     "📤  Export Report",
        }[x],
    )
    st.divider()

    # ── Niche mode ──
    st.markdown("**Platform Mode**")
    niche = st.selectbox("Platform", ["Generic", "Amazon", "Shopify"],
                         label_visibility="collapsed")
    st.divider()

    # ── ROI inputs ──
    st.markdown("**ROI Inputs**")
    monthly_orders = st.number_input("Monthly Orders", min_value=0,
                                     value=500, step=50, label_visibility="visible")
    avg_order_value = st.number_input("Avg Order Value (₹)", min_value=0,
                                      value=800, step=100, label_visibility="visible")
    st.divider()

    # ── Data upload ──
    st.markdown("**Load Data**")
    uploaded = st.file_uploader("Your CSV", type="csv", label_visibility="collapsed")
    if st.button("⚡ Use Sample Data"):
        st.session_state.data = SAMPLE.copy()
        st.session_state.pop("comp_data", None)
        st.rerun()

    st.markdown("**Competitor CSV** *(optional)*")
    comp_uploaded = st.file_uploader("Competitor CSV", type="csv",
                                     label_visibility="collapsed", key="comp_upload")

    if "data" in st.session_state:
        if st.button("🗑 Clear All"):
            for k in ["data", "comp_data"]:
                st.session_state.pop(k, None)
            st.cache_data.clear()
            st.rerun()
    st.divider()
    st.caption("Required: `review`\nOptional: `rating` `product` `date`")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        if "review" not in raw.columns:
            st.error("CSV must have a **review** column.")
            st.stop()
        st.session_state.data = raw
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

if comp_uploaded is not None:
    try:
        comp_raw = pd.read_csv(comp_uploaded)
        if "review" not in comp_raw.columns:
            st.warning("Competitor CSV must also have a **review** column — skipping.")
        else:
            st.session_state.comp_data = comp_raw
    except Exception as e:
        st.warning(f"Could not read competitor file: {e}")

if "data" not in st.session_state:
    st.title("Turn reviews into revenue strategy")
    st.markdown("Upload a CSV or click **Use Sample Data** in the sidebar to get started.")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("🧠 Sentiment Scoring")
    c2.info("🔥 Priority Issues")
    c3.info("💰 Revenue Impact")
    c4.info("📤 PDF Reports")
    st.stop()

src = st.session_state.data
if "review" not in src.columns:
    st.error("CSV must have a **review** column.")
    del st.session_state.data
    st.stop()

with st.spinner("Analysing reviews..."):
    df, issue_df, word_freq = analyse(tuple(src["review"].astype(str).tolist()))

for col in ("rating", "product", "date"):
    if col in src.columns:
        df[col] = src[col].values[:len(df)]

total = len(df)
pos   = int((df["Sentiment"] == "Positive").sum())
neg   = int((df["Sentiment"] == "Negative").sum())
neu   = int((df["Sentiment"] == "Neutral").sum())
risk  = round(neg / total * 100, 1) if total else 0.0
avg_p = round(float(df["Polarity"].mean()), 2)
health_label, health_color, health_note = get_health_status(risk)
summary = executive_summary_text(issue_df, risk, avg_p)
roi = compute_revenue_impact(monthly_orders, avg_order_value, risk)
nl  = NICHE_LABELS.get(niche, NICHE_LABELS["Generic"])


# ═══════════════════════════════════════════════════════════════════════════════
# 8. PAGES
# ═══════════════════════════════════════════════════════════════════════════════

# ── EXECUTIVE SUMMARY ────────────────────────────────────────────────────────
if page == "Summary":
    st.title("Executive Summary")
    st.caption(f"{total} reviews · {nl['platform']} · {datetime.now():%b %d, %Y}")
    st.divider()

    with st.container(border=True):
        b1, b2 = st.columns([3, 1])
        b1.markdown(f"### {health_label}")
        b1.markdown(health_note)
        b2.markdown(
            f"<div style='text-align:right;font-size:2.5rem;font-weight:800;"
            f"color:{health_color}'>{risk}%</div>"
            f"<div style='text-align:right;font-size:11px;color:#5a7299'>negative rate</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Reviews", total)
    k2.metric("Positive",      f"{round(pos/total*100)}%", f"{pos} reviews")
    k3.metric("Negative",      f"{risk}%",                 f"{neg} reviews")
    k4.metric("Neutral",       f"{round(neu/total*100)}%", f"{neu} reviews")
    k5.metric("Avg Polarity",  f"{avg_p:+.2f}")
    st.divider()

    st.markdown("#### 🔍 Key Business Finding")
    st.info(summary["key_insight"])
    st.markdown("#### 💡 Strategic Recommendation")
    st.success(summary["recommendation"])
    st.divider()

    col_l, col_r = st.columns([1, 1.6], gap="large")
    with col_l:
        st.markdown("#### Sentiment Split")
        fig = go.Figure(go.Pie(
            labels=["Positive","Negative","Neutral"], values=[pos,neg,neu], hole=0.62,
            marker=dict(colors=["#4EFFA0","#FF5370","#FFC247"],
                        line=dict(color="#0b0f1a", width=3)),
            textinfo="percent",
            hovertemplate="<b>%{label}</b>: %{value}<extra></extra>",
        ))
        fig.add_annotation(text=f"<b>{total}</b><br>reviews", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=14, color="#e2eaf8"))
        fig.update_layout(**CHART, height=260, showlegend=True,
                          legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_r:
        st.markdown("#### Issue Priority Ranking")
        if not issue_df.empty:
            fig2 = go.Figure()
            for i, row in issue_df.iterrows():
                fig2.add_trace(go.Bar(
                    y=[f"#{i+1}  {row['Issue']}"],
                    x=[row["PriorityScore"]], orientation="h",
                    marker=dict(color=row["Color"], opacity=0.9, line=dict(width=0)),
                    text=[f"Score {row['PriorityScore']}  |  {row['Pct']}% of negatives"],
                    textposition="outside", textfont=dict(color="#e2eaf8", size=11),
                    showlegend=False,
                    hovertemplate=(f"<b>{row['Issue']}</b><br>Priority Score: {row['PriorityScore']}<br>"
                                   f"{row['Pct']}% of negatives<extra></extra>"),
                ))
            fig2.update_layout(
                **CHART, height=260,
                xaxis=dict(showgrid=False, showticklabels=False,
                           range=[0, issue_df["PriorityScore"].max()*1.5]),
                yaxis=dict(showgrid=False, autorange="reversed",
                           tickfont=dict(size=12, color="#e2eaf8")),
            )
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
        else:
            st.success("No significant issues detected.")

    st.divider()
    st.markdown("#### Polarity Distribution")
    fig3 = go.Figure()
    for s, c in SENT_COLORS.items():
        fig3.add_trace(go.Histogram(
            x=df[df["Sentiment"]==s]["Polarity"], nbinsx=20, name=s,
            marker=dict(color=c, opacity=0.7, line=dict(width=0)),
        ))
    fig3.add_vline(x=0, line=dict(color="#5a7299", dash="dash", width=1))
    fig3.update_layout(**CHART, height=200, barmode="overlay",
                       xaxis=dict(title="Polarity", showgrid=False),
                       yaxis=dict(showgrid=False, showticklabels=False),
                       legend=dict(font=dict(size=12)))
    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    if "rating" in df.columns:
        st.divider()
        st.markdown("#### Rating Breakdown")
        try:
            rc = df["rating"].astype(float).dropna().astype(int)
            rc = rc[rc.between(1,5)].value_counts().sort_index()
            fig4 = go.Figure(go.Bar(
                x=[f"{v} ★" for v in rc.index], y=rc.values,
                marker=dict(color=["#FF5370","#FF9F43","#FFC247","#4EFFA0","#4DA6FF"][:len(rc)],
                            opacity=0.9, line=dict(width=0)),
                text=rc.values, textposition="outside",
                textfont=dict(color="#e2eaf8", size=13),
            ))
            fig4.update_layout(**CHART, height=200,
                               xaxis=dict(tickfont=dict(color="#e2eaf8", size=13), showgrid=False),
                               yaxis=dict(showgrid=False, showticklabels=False))
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})
        except Exception:
            pass


# ── ISSUE ANALYSIS ───────────────────────────────────────────────────────────
elif page == "Issues":
    st.title("Issue Analysis")
    st.caption("Ranked by Priority Score = frequency × severity × business impact weight")
    st.divider()

    if issue_df.empty:
        st.success("✅ No significant issues detected. Your reviews look healthy!")
    else:
        for i, row in issue_df.iterrows():
            with st.container(border=True):
                h1, h2, h3 = st.columns([3,1,1])
                badge = "🔥 TOP PRIORITY" if i == 0 else f"#{i+1}"
                h1.markdown(f"**{badge} — {row['Issue']}**")
                h2.metric("Priority Score", row["PriorityScore"])
                h3.metric("% of Negatives", f"{row['Pct']}%", f"{row['Count']} mentions")
                st.progress(int(min(row["Pct"]*2, 100)))
                st.warning(f"**Business Insight:** {row['Insight']}")
                c1, c2 = st.columns([1,2])
                c1.error(f"**Root Cause:** {row['Root']}")
                with c2:
                    st.markdown("**Action Plan:**")
                    for j, act in enumerate(row["Actions"], 1):
                        st.markdown(f"{j}. {act}")
                st.markdown("")

        st.divider()
        st.markdown("#### Browse Reviews by Issue")
        sel = st.selectbox("Select issue", issue_df["Issue"].tolist(),
                           label_visibility="collapsed")
        if sel:
            kws  = ISSUE_META[sel]["kw"].split()
            hits = df[(df["Sentiment"]=="Negative") &
                      df["review"].str.lower().apply(lambda r: any(w in r for w in kws))].head(10)
            if hits.empty:
                st.info("No matching negative reviews found.")
            else:
                for _, r in hits.iterrows():
                    with st.container(border=True):
                        st.markdown(f"*\"{r['review']}\"*")
                        st.caption(f"Polarity: {r['Polarity']:+.2f}")


# ── DEEP INSIGHTS ────────────────────────────────────────────────────────────
elif page == "Insights":
    st.title("Deep Insights")
    st.divider()

    t1, t2, t3, t4 = st.tabs(["☁ Word Cloud","📊 Keywords","🔬 Scatter","📦 By Product"])

    with t1:
        all_text = " ".join(df["review"].tolist())
        if all_text.strip():
            f = wordcloud_fig(all_text); st.pyplot(f, use_container_width=True); plt.close(f)
        ca, cb = st.columns(2)
        for col, sent, cmap in [(ca,"Positive","Greens"),(cb,"Negative","Reds")]:
            with col:
                st.caption(f"{sent} reviews")
                sub = " ".join(df[df["Sentiment"]==sent]["review"].tolist())
                if sub.strip():
                    f2 = wordcloud_fig(sub, cmap); st.pyplot(f2, use_container_width=True); plt.close(f2)
                else:
                    st.info(f"No {sent.lower()} reviews.")

    with t2:
        if word_freq:
            words, freqs = zip(*word_freq)
            grad = [f"rgba(78,255,160,{0.3+0.7*(i/len(freqs))})" for i in range(len(freqs))][::-1]
            fig_kw = go.Figure(go.Bar(
                x=list(freqs), y=list(words), orientation="h",
                marker=dict(color=grad, line=dict(width=0)),
                text=list(freqs), textposition="outside",
                textfont=dict(color="#e2eaf8", size=12),
            ))
            fig_kw.update_layout(**CHART, height=480,
                                  yaxis=dict(autorange="reversed", showgrid=False,
                                             tickfont=dict(size=12, color="#e2eaf8")),
                                  xaxis=dict(showgrid=False, showticklabels=False))
            st.plotly_chart(fig_kw, use_container_width=True, config={"displayModeBar": False})

    with t3:
        fig_sc = go.Figure()
        for s, c in SENT_COLORS.items():
            sub = df[df["Sentiment"]==s]
            if not sub.empty:
                fig_sc.add_trace(go.Scatter(
                    x=sub["Polarity"], y=sub["Subjectivity"], mode="markers", name=s,
                    marker=dict(size=9, color=c, opacity=0.75, line=dict(width=0)),
                    text=sub["review"].str[:60]+"...",
                    hovertemplate="<b>%{text}</b><br>Pol: %{x:.2f}  Sub: %{y:.2f}<extra></extra>",
                ))
        fig_sc.add_vline(x=0,   line=dict(color="#5a7299", dash="dash", width=1))
        fig_sc.add_hline(y=0.5, line=dict(color="#5a7299", dash="dash", width=1))
        fig_sc.update_layout(**CHART, height=400,
                              xaxis=dict(title="Polarity (negative → positive)", showgrid=False),
                              yaxis=dict(title="Subjectivity", showgrid=False),
                              legend=dict(font=dict(size=12)))
        st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False})
        st.info("Bottom-left = factual negatives (fix first)  |  Top-right = emotional positives (testimonials)")

    with t4:
        if "product" in df.columns:
            prod = (df.groupby("product")
                      .agg(Reviews=("review","count"),
                           Positive=("Sentiment", lambda x:(x=="Positive").sum()),
                           Negative=("Sentiment", lambda x:(x=="Negative").sum()),
                           Avg_Polarity=("Polarity","mean"))
                      .reset_index())
            prod["Pos %"] = (prod["Positive"]/prod["Reviews"]*100).round(1)
            prod["Neg %"] = (prod["Negative"]/prod["Reviews"]*100).round(1)
            fig_p = go.Figure()
            for col, color in [("Pos %","#4EFFA0"),("Neg %","#FF5370")]:
                fig_p.add_trace(go.Bar(x=prod["product"], y=prod[col], name=col,
                                       marker=dict(color=color, opacity=0.85, line=dict(width=0)),
                                       text=prod[col].apply(lambda v: f"{v}%"),
                                       textposition="outside", textfont=dict(color="#e2eaf8")))
            fig_p.update_layout(**CHART, height=300, barmode="group",
                                 xaxis=dict(tickfont=dict(color="#e2eaf8"), showgrid=False),
                                 yaxis=dict(showgrid=False, showticklabels=False),
                                 legend=dict(font=dict(size=12)))
            st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar": False})
            out = prod[["product","Reviews","Positive","Negative"]].copy()
            out["Avg Polarity"] = prod["Avg_Polarity"].round(2)
            st.dataframe(out, use_container_width=True, hide_index=True)
        else:
            st.info("Add a **product** column to your CSV for per-product analysis.")


# ── REVENUE IMPACT ───────────────────────────────────────────────────────────
elif page == "Revenue":
    st.title("💰 Revenue Impact Analysis")
    st.caption(f"Based on {monthly_orders} monthly orders × ₹{avg_order_value} AOV  ·  {risk}% negative rate")
    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Monthly Revenue Base",    f"₹{roi['monthly_revenue']:,}")
    k2.metric("Est. Monthly Loss",        f"₹{roi['revenue_loss']:,}",
              delta=f"-{roi['loss_pct']}% conversion drag", delta_color="inverse")
    k3.metric("Recovery Potential",       f"₹{roi['recovery_gain']:,}/mo",
              delta="if top issues resolved", delta_color="normal")
    k4.metric("Annualised Revenue Risk",  f"₹{roi['annual_loss']:,}")
    st.divider()

    with st.container(border=True):
        st.markdown("#### 💡 ROI Insight")
        if roi["revenue_loss"] > 0:
            st.warning(
                f"Your current **{risk}% negative review rate** is estimated to cause "
                f"**₹{roi['revenue_loss']:,}/month** in lost conversions on your "
                f"{nl['platform']} {nl['listing']}. "
                f"Resolving your top issues could recover up to **₹{roi['recovery_gain']:,}/month** "
                f"— or **₹{roi['annual_loss']:,} annually**."
            )
        else:
            st.success("No significant revenue loss detected at current input values. "
                       "Update Monthly Orders and AOV in the sidebar for your actual numbers.")

    st.markdown("#### Revenue Waterfall")
    fig_roi = go.Figure(go.Bar(
        x=["Monthly Base", "Estimated Loss", "Recovery Potential"],
        y=[roi["monthly_revenue"], -roi["revenue_loss"], roi["recovery_gain"]],
        marker=dict(color=["#4EFFA0","#FF5370","#4DA6FF"], opacity=0.88, line=dict(width=0)),
        text=[f"₹{roi['monthly_revenue']:,}", f"-₹{roi['revenue_loss']:,}",
              f"+₹{roi['recovery_gain']:,}"],
        textposition="outside", textfont=dict(color="#e2eaf8", size=13),
    ))
    fig_roi.update_layout(**CHART, height=300,
                          xaxis=dict(tickfont=dict(color="#e2eaf8"), showgrid=False),
                          yaxis=dict(showgrid=False, showticklabels=False))
    st.plotly_chart(fig_roi, use_container_width=True, config={"displayModeBar": False})

    st.divider()
    st.markdown("#### Issue-Level Revenue Attribution")
    st.caption("Proportional revenue loss share by issue (based on priority score)")
    if not issue_df.empty:
        total_score = issue_df["PriorityScore"].sum()
        rows_roi = []
        for _, row in issue_df.iterrows():
            share = row["PriorityScore"] / max(total_score, 0.01)
            attributed_loss = round(roi["revenue_loss"] * share)
            rows_roi.append({
                "Issue":               row["Issue"],
                "Priority Score":      row["PriorityScore"],
                "Revenue Attribution": f"₹{attributed_loss:,}/mo",
                "Fix ROI Potential":   f"₹{round(attributed_loss*0.6):,}/mo",
            })
        st.dataframe(pd.DataFrame(rows_roi), use_container_width=True, hide_index=True)
    else:
        st.info("No issues detected to attribute revenue loss to.")


# ── COMPETITOR ANALYSIS ──────────────────────────────────────────────────────
elif page == "Competitor":
    st.title("🆚 Competitor Analysis")
    st.divider()

    comp_src = st.session_state.get("comp_data", None)
    if comp_src is None:
        st.info("Upload a **Competitor CSV** in the sidebar to enable this page. "
                "The file needs a `review` column.")
    else:
        with st.spinner("Analysing competitor reviews..."):
            comp_df, comp_issue_df = analyse_competitor(
                tuple(comp_src["review"].astype(str).tolist())
            )
        render_competitor_comparison(df, issue_df, comp_df, comp_issue_df)


# ── PRIORITY MATRIX ──────────────────────────────────────────────────────────
elif page == "Matrix":
    st.title("📐 Priority Matrix")
    st.caption("Effort to fix vs Business impact — focus on the top-left quadrant first")
    st.divider()
    render_priority_matrix(issue_df)


# ── REVIEW CLUSTERS ──────────────────────────────────────────────────────────
elif page == "Clusters":
    st.title("🧪 Review Theme Clustering")
    st.caption("TF-IDF + KMeans — automatic theme detection across all reviews")
    st.divider()

    n = st.slider("Number of themes", min_value=2, max_value=6, value=4)
    with st.spinner("Clustering reviews..."):
        clusters = cluster_reviews(tuple(df["review"].tolist()), n_clusters=n)
    render_clusters(clusters)


# ── TREND ANALYSIS ───────────────────────────────────────────────────────────
elif page == "Trends":
    st.title("📈 Trend Analysis")
    st.caption("Sentiment and polarity trends over time")
    st.divider()
    render_trend_analysis(df)


# ── REVIEW EXPLORER ──────────────────────────────────────────────────────────
elif page == "Reviews":
    st.title("💬 Review Explorer")
    st.divider()

    f1, f2, f3 = st.columns([1,1,2])
    sent_f = f1.selectbox("Sentiment", ["All","Positive","Negative","Neutral"])
    prod_opts = ["All"] + (sorted(df["product"].dropna().astype(str).unique().tolist())
                           if "product" in df.columns else [])
    prod_f = f2.selectbox("Product", prod_opts)
    kw_f   = f3.text_input("Search keyword", placeholder="delivery, broken, love...")

    filtered = df.copy()
    if sent_f != "All":
        filtered = filtered[filtered["Sentiment"]==sent_f]
    if prod_f != "All" and "product" in df.columns:
        filtered = filtered[filtered["product"].astype(str)==prod_f]
    if kw_f.strip():
        filtered = filtered[filtered["review"].str.contains(kw_f.strip(), case=False, na=False)]

    st.caption(f"Showing **{len(filtered)}** of {total} reviews")
    st.divider()

    if filtered.empty:
        st.info("No reviews match the current filters.")
    else:
        for idx, r in filtered.head(60).iterrows():
            c = SENT_COLORS.get(r["Sentiment"], "#6b7fa3")
            with st.container(border=True):
                col1, col2 = st.columns([5,1])
                col1.markdown(f"*\"{r['review']}\"*")
                col2.markdown(f"<span style='color:{c};font-weight:700'>{r['Sentiment']}</span>",
                              unsafe_allow_html=True)
                info = f"Polarity: `{r['Polarity']:+.2f}`"
                if "product" in df.columns and pd.notna(r.get("product")):
                    info += f"  ·  {r['product']}"
                if "rating" in df.columns and pd.notna(r.get("rating")):
                    try: info += f"  ·  {'⭐'*int(float(r['rating']))}"
                    except Exception: pass
                st.caption(info)

                # Reply generator — only for negatives
                if r["Sentiment"] == "Negative":
                    with st.expander("💬 Generate Reply"):
                        reply = generate_reply(r["review"])
                        st.text_area("Suggested Reply", value=reply, height=120,
                                     key=f"reply_{idx}", label_visibility="collapsed")
                        st.caption("Edit as needed before posting publicly.")


# ── EXPORT REPORT ────────────────────────────────────────────────────────────
elif page == "Export":
    st.title("📤 Export Report")
    st.caption("Consultant-grade reports ready to deliver to clients.")
    st.divider()

    report_txt = build_report(df, issue_df, total, pos, neg, neu, risk, avg_p,
                              roi=roi, niche=niche)
    pdf_bytes  = build_pdf_report(total, pos, neg, neu, risk, avg_p, issue_df, roi=roi)

    buf = io.StringIO()
    df[["review","Sentiment","Polarity","Subjectivity"]].to_csv(buf, index=False)

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.subheader("📄 Text Report")
            st.caption("Executive summary, priority issues, action plan & ROI — ready to send.")
            st.download_button("⬇ Download (.txt)", report_txt,
                               "reviewiq_report.txt", use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader("📊 Scored CSV")
            st.caption("All reviews with Sentiment, Polarity and Subjectivity scores.")
            st.download_button("⬇ Download (.csv)", buf.getvalue(),
                               "reviewiq_scored.csv", use_container_width=True)
    with c3:
        with st.container(border=True):
            st.subheader("📑 PDF Report")
            if pdf_bytes:
                st.caption("Professional PDF with title page, KPIs, issues & action plan.")
                st.download_button("⬇ Download Client PDF", pdf_bytes,
                                   "reviewiq_report.pdf", mime="application/pdf",
                                   use_container_width=True)
            else:
                st.caption("Install `reportlab` to enable PDF export.")
                st.code("pip install reportlab")

    st.divider()
    st.markdown("#### Text Report Preview")
    st.code(report_txt, language=None)