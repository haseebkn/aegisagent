import sys
import os
from hashlib import sha256
import streamlit as st
import pandas as pd
from duckdb import Error as DuckDBError
import json
import re
from html import escape
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.config import ARTIFACTS_DIR, CASE_DB_PATH, DB_PATH, resolve_model_dir
from scripts.dashboard_transactions import data_fingerprint, load_alert_queue, published_comparison
from scripts.case_management import (
    CaseManagementError,
    CaseStatus,
    CaseStore,
    ReviewerRole,
    event_to_dict,
)
from scripts.inference_engine import component_scores, load_models, run_inference
from scripts.single_model import FAMILIES, CalibratedDetector
from scripts.narrative_rendering import markdown_to_html
from scripts.pii import mask_pan
from scripts.privacy import safe_error_message
from scripts.sar_agent import DraftQuarantined, generate_sar_narrative, save_sar_report
from scripts.security import (
    ALERT_INGESTOR,
    AuthMode,
    AuthenticationRequired,
    SecurityError,
    auth_mode,
    local_development_principal,
)

# Page config
st.set_page_config(
    page_title="AegisAgent Investigation Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Mode & Premium Accents)
st.markdown("""
<style>
    /* Main container background and color */
    .stApp {
        background-color: #080b11;
        color: #c9d1d9;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #58a6ff !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.5px;
    }
    
    /* Custom App Title */
    .app-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #58a6ff 0%, #d2a8ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-top: 10px;
        margin-bottom: 5px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    /* Custom metric card */
    .metric-card {
        background: linear-gradient(135deg, rgba(22, 27, 34, 0.8) 0%, rgba(13, 17, 23, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px 24px;
        flex: 1;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        backdrop-filter: blur(8px);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(88, 166, 255, 0.4);
        box-shadow: 0 8px 25px rgba(88, 166, 255, 0.1);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 6px;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
    }
    
    /* Risk gauge styles */
    .gauge-breached {
        background: linear-gradient(135deg, rgba(248, 81, 73, 0.1) 0%, rgba(248, 81, 73, 0.03) 100%);
        border: 1.5px solid rgba(248, 81, 73, 0.4);
        border-radius: 12px;
        padding: 22px;
        color: #ff7b72;
        box-shadow: 0 8px 32px rgba(248, 81, 73, 0.08);
        backdrop-filter: blur(8px);
    }
    .gauge-safe {
        background: linear-gradient(135deg, rgba(56, 139, 253, 0.08) 0%, rgba(56, 139, 253, 0.02) 100%);
        border: 1.5px solid rgba(56, 139, 253, 0.3);
        border-radius: 12px;
        padding: 22px;
        color: #58a6ff;
        box-shadow: 0 8px 32px rgba(56, 139, 253, 0.05);
        backdrop-filter: blur(8px);
    }
    
    /* Sidebar adjustments */
    [data-testid="stSidebar"] {
        background-color: #090d14;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    
    /* Custom divider */
    .custom-hr {
        border: 0;
        height: 1px;
        background: linear-gradient(to right, rgba(48, 54, 61, 0.2), #58a6ff, rgba(48, 54, 61, 0.2));
        margin: 30px 0;
    }
    
    /* Compliance Document Layout */
    .report-card-container {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(22, 27, 34, 0.85) 0%, rgba(13, 17, 23, 0.9) 100%);
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(8px);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    .report-card-container:hover {
        transform: translateY(-3px);
    }
    
    /* Section-specific hovers */
    .report-card-who:hover { border-color: #58a6ff !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(88, 166, 255, 0.15) !important; }
    .report-card-what:hover { border-color: #79c0ff !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(121, 192, 255, 0.15) !important; }
    .report-card-when:hover { border-color: #56d364 !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(86, 211, 100, 0.15) !important; }
    .report-card-where:hover { border-color: #f8e3a1 !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(248, 227, 161, 0.15) !important; }
    .report-card-why:hover { border-color: #ff7b72 !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(255, 123, 114, 0.15) !important; }
    .report-card-how:hover { border-color: #d2a8ff !important; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), 0 0 15px rgba(210, 168, 255, 0.15) !important; }
    .report-card-header {
        display: flex;
        align-items: center;
        margin-bottom: 16px;
    }
    .report-card-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: rgba(var(--accent-rgb, 88, 166, 255), 0.1);
        color: var(--accent-color, #58a6ff);
        border: 1px solid rgba(var(--accent-rgb, 88, 166, 255), 0.2);
        padding: 6px 14px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .report-card-body {
        color: #e6edf3;
        font-size: 1rem;
        line-height: 1.7;
    }
    .report-card-body strong {
        color: #ffffff;
        font-weight: 600;
    }
    .report-card-body p {
        margin-bottom: 14px;
    }
    .report-card-body p:last-child {
        margin-bottom: 0;
    }
    .report-card-body ol, .report-card-body ul {
        margin-top: 8px;
        margin-bottom: 14px;
        padding-left: 24px;
    }
    .report-card-body li {
        margin-bottom: 8px;
        line-height: 1.6;
    }
    .report-card-body li:last-child {
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# Helper: Load model version telemetry
def load_telemetry(model_dir):
    metrics_file = Path(model_dir) / "training_metrics.json"
    if metrics_file.is_file():
        return json.loads(metrics_file.read_text(encoding="utf-8")), Path(model_dir).name
    return None, Path(model_dir).name

# Cache resource for models
@st.cache_resource
def load_production_models(model_dir, model_fingerprint):
    return load_models(model_dir)


@st.cache_resource
def load_case_store(path):
    # Keep session identities out of the shared resource.
    return CaseStore(path)


@st.cache_data(ttl=300, max_entries=4)
def get_db_transactions(db_path, model_dir, fingerprint, model_fingerprint, _models):
    # Version and input fingerprints bind cached scores to the displayed model/data.
    return load_alert_queue(db_path, _models)


# Main Application Title
st.markdown('<h1 class="app-title">🛡️ AegisAgent: Fraud Investigation Support Demo</h1>', unsafe_allow_html=True)
st.markdown(
    "Explore historical synthetic card transactions, inspect model alert scores, "
    "and generate a 5W+H investigation narrative draft. This demo does not make a "
    "reasonable-grounds-to-suspect (RGS) determination or submit a report to FINTRAC."
)

# Sidebar Controls
st.sidebar.header("🔍 Transaction Selection")

st.sidebar.subheader("👤 Human reviewer")
try:
    current_auth_mode = auth_mode()
except SecurityError:
    st.sidebar.error("Authentication configuration is invalid; access is denied.")
    st.stop()
if current_auth_mode is AuthMode.PRODUCTION:
    st.sidebar.error(
        "Production mode is locked: no verified identity adapter is configured yet. "
        "Clerk integration is intentionally deferred until the service boundary is stable."
    )
    st.stop()

reviewer_role = st.sidebar.selectbox(
    "Local demo role",
    options=[role.value for role in ReviewerRole],
    format_func=lambda value: value.replace("_", " ").title(),
    help="Development-only identity selection; this provider is disabled in production mode.",
)
try:
    security_principal = local_development_principal(
        roles=[reviewer_role, ALERT_INGESTOR]
    )
except AuthenticationRequired as exc:
    st.error(f"Authentication unavailable: {safe_error_message(exc)}")
    st.stop()
reviewer_id = security_principal.subject
st.sidebar.caption(
    f"Identity: `{reviewer_id}` · organization: "
    f"`{security_principal.organization_id}` · development only"
)

try:
    # Resolve and verify on each rerun, then use the same immutable version for
    # telemetry, model-cache lookup, inference, and case provenance.
    active_model_dir = resolve_model_dir(ARTIFACTS_DIR)
    telemetry, model_version = load_telemetry(active_model_dir)
    model_fingerprint = tuple(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(active_model_dir.iterdir()) if path.is_file()
    )
    models = load_production_models(str(active_model_dir), model_fingerprint)
    with st.spinner("Finding model alerts in the development data..."):
        queue = get_db_transactions(
            str(DB_PATH), str(active_model_dir), data_fingerprint(DB_PATH),
            model_fingerprint, models,
        )
except (OSError, ValueError, RuntimeError, DuckDBError):
    st.error("The model or transaction data could not be loaded. Check the model bundle, feature database and fraudTest.csv.")
    st.stop()

if not queue.transactions:
    st.info("No transactions in the development data exceed this model's alert threshold.")
    st.stop()
all_options = queue.transactions
options_labels = [
    f"{t['trans_num']} - ${t['amt']:.2f} ({t['category'] or 'Unknown'}) · score {t['alert_score']:.4f}"
    for t in all_options
]
st.sidebar.caption(f"Showing {len(all_options):,} of {queue.alert_count:,} model alerts, highest score first.")
selected_idx = st.sidebar.selectbox(
    "Choose Transaction", range(len(all_options)), format_func=lambda i: options_labels[i],
)
selected_txn = all_options[selected_idx]
st.sidebar.caption(f"Card: {mask_pan(selected_txn.get('cc_num'))}")

# Sidebar: System Metadata
st.sidebar.markdown("<div class='custom-hr'></div>", unsafe_allow_html=True)
st.sidebar.subheader("⚙️ System Metadata")
st.sidebar.write("**Model Directory:** `models_artifacts/`")
st.sidebar.write(f"**Active Version:** `{model_version}`")

detector = models[0] if isinstance(models[0], CalibratedDetector) else None
model_label = FAMILIES[detector.family] if detector else "Stacked ensemble"
comparison = published_comparison(model_version)
st.sidebar.write(f"**Detector:** {model_label}")
st.sidebar.write(f"**Decision threshold:** `{models[-1]:.4f}`")
if telemetry:
    if telemetry.get("trained_at"):
        st.sidebar.write(f"**Trained:** {pd.Timestamp(telemetry['trained_at']):%Y-%m-%d}")
    st.sidebar.caption(f"Selected on: {telemetry.get('threshold_selected_on', 'n/a')}")
    st.sidebar.markdown("**Development-holdout performance**")
    development = comparison[0] if comparison else telemetry.get("development", {})
    for label, field, legacy, fmt in (
        ("PR AUC", "pr_auc", "pr_auc_meta", ".4f"),
        ("ROC AUC", "roc_auc", "auc_meta", ".4f"),
        ("Precision", "precision", "precision", ".2%"),
        ("Recall", "recall", "recall", ".2%"),
        ("Brier", "brier", "brier", ".6f"),
        ("ECE", "ece", "ece", ".5f"),
        ("Alerts", "alerts", "alerts", ","),
        ("Alerts/day", "alerts_per_day", "alerts_per_day", ".2f"),
    ):
        value = development.get(field, telemetry.get(f"development_{legacy}"))
        if value is not None:
            st.sidebar.write(f"- {label}: `{value:{fmt}}`")
    if not detector and "development_auc_m2" in telemetry:
        with st.sidebar.expander("Base model ROC AUC"):
            for n in (2, 3, 4):
                st.write(f"Model {n}: {telemetry[f'development_auc_m{n}']:.4f}")

if comparison:
    with st.expander("Development benchmark · three detectors"):
        st.caption("Historical synthetic transactions with a separate alert threshold for each model. "
                   "The locked evaluation window was excluded.")
        st.dataframe(pd.DataFrame(comparison[1]), hide_index=True, width="stretch")
        st.caption("Lower Brier scores indicate smaller squared errors. Batch times cover 5,000 rows "
                   "on the benchmark machine. Flagged amounts are not recovered losses.")

# 1. Metrics Layer (Displaying the 4 key values with clean icons)
st.subheader("📊 Transaction Profile")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">💵 Transaction Amount</div>
        <div class="metric-value">${selected_txn['amt']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    clean_cat = selected_txn['category'].replace('_', ' ').title() if selected_txn['category'] else "N/A"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🏷️ Merchant Category</div>
        <div class="metric-value">{escape(clean_cat)}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🗺️ Geographic Distance</div>
        <div class="metric-value">{selected_txn['distance_km']:.2f} km</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    night_str = "Yes 🌙" if selected_txn['night'] == 1 else "No ☀️"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🕒 Night Indicator</div>
        <div class="metric-value">{night_str}</div>
    </div>
    """, unsafe_allow_html=True)

# 2. Inference Telemetry Section
st.markdown("<div class='custom-hr'></div>", unsafe_allow_html=True)
st.subheader(f"🧠 {model_label}")
threshold = models[-1]
df_row = pd.DataFrame([selected_txn])
try:
    meta_p, p_m2, p_m3, p_m4, triggered_alert = run_inference(df_row, *models)
    meta_score = float(meta_p[0])
    p_m2_val, p_m3_val, p_m4_val = component_scores(0, p_m2, p_m3, p_m4)
    triggered = bool(triggered_alert[0])
except Exception:
    st.error("The transaction could not be scored. Check its features and model bundle.")
    st.stop()

col_left, col_right = st.columns([3, 2], gap="large")
with col_left:
    if detector:
        st.write("##### Score calibration")
        st.write("Platt scaling" if detector.method == "platt" else "Isotonic regression")
        st.caption("Fitted on earlier synthetic transactions. Reliability can change over time.")
        st.metric("Raw detector score", f"{detector.raw_scores(df_row)[0]:.4f}")
    else:
        st.write("##### Base model scores")
        for label, value in (("Geographic", p_m2_val), ("Category", p_m3_val), ("Velocity", p_m4_val)):
            st.progress(value, text=f"{label} · {value:.4f}")

with col_right:
    st.write("##### Alert assessment")
    if not detector:
        st.warning("Use this score for ranking. It can overestimate fraud frequency among alerts.")

    # Risk gauge visualization
    risk_color = "#ff7b72" if triggered else "#58a6ff"
    gradient = "linear-gradient(to right, #58a6ff, #f0883e, #ff7b72)" if triggered else "linear-gradient(to right, #58a6ff, #388bfd)"
    status_text = "⚠️ MODEL ALERT - REVIEW REQUIRED" if triggered else "BELOW ALERT THRESHOLD"
    gauge_class = "gauge-breached" if triggered else "gauge-safe"
    
    st.markdown(f"""
    <div class="{gauge_class}">
        <h4 style="margin-top:0; color:{risk_color} !important; font-size: 1.1rem; text-transform: uppercase; letter-spacing: 1px;">{status_text}</h4>
        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-top: 10px; margin-bottom: 5px;">
            <span style="font-size: 2.2rem; font-weight: 800; color: #f0f6fc;">{meta_score:.4f}</span>
            <span style="font-size: 0.9rem; color: #8b949e;">{"Calibrated score" if detector else "Ranking score"}</span>
        </div>
        <div style="background-color: #21262d; border-radius: 4px; height: 12px; width: 100%; position: relative; border: 1px solid #30363d; overflow: hidden; margin-top: 10px;">
            <div style="background: {gradient}; height: 100%; width: {meta_score * 100:.1f}%;"></div>
            <div style="position: absolute; left: {threshold * 100}%; top: 0; bottom: 0; width: 2.5px; background-color: #f0f6fc; box-shadow: 0 0 6px #ffffff;" title="Threshold: {threshold:.4f}"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: #8b949e; margin-top: 6px;">
            <span>Lower score</span>
            <span style="color: {risk_color}; font-weight: 600;">Threshold: {threshold:.4f}</span>
            <span>Higher score</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# 3. Investigation Narrative Preview Section
st.markdown("<div class='custom-hr'></div>", unsafe_allow_html=True)
st.subheader("📋 Investigation narrative drafting assistant")


# Helper function to parse LLM response into structured card elements
def render_parsed_compliance_report(narrative):
    if not narrative:
        return
        
    # Standard clean up
    lines = narrative.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("# suspicious transaction report") or \
           stripped.lower().startswith("## fintrac-compliant") or \
           stripped == "---":
            continue
        cleaned_lines.append(line)
    
    text = "\n".join(cleaned_lines)
    
    # 5W+H sections and mapping configs
    sections = {
        "WHO": {"icon": "👤", "title": "Who (Subject Profile)", "color": "#58a6ff", "rgb": "88, 166, 255"},
        "WHAT": {"icon": "💳", "title": "What (Transaction Facts)", "color": "#79c0ff", "rgb": "121, 192, 255"},
        "WHEN": {"icon": "📅", "title": "When (Temporal Context)", "color": "#56d364", "rgb": "86, 211, 100"},
        "WHERE": {"icon": "📍", "title": "Where (Geographic Mapping)", "color": "#f8e3a1", "rgb": "248, 227, 161"},
        "WHY": {"icon": "🔍", "title": "Why (Signals for investigator assessment)", "color": "#ff7b72", "rgb": "255, 123, 114"},
        "HOW": {"icon": "⚙️", "title": "How (Ensemble Alert consensus)", "color": "#d2a8ff", "rgb": "210, 168, 255"}
    }
    
    # regex split to partition by uppercase section titles (supporting headers like ## WHO, WHO, **WHO**)
    pattern = r"(?:^|\n)(?:\d+\.\s*)?[\s#\*]*(WHO|WHAT|WHEN|WHERE|WHY|HOW)[\s#\*:\-]*(?:\n|$)"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    
    if len(parts) <= 1:
        # Fallback if partition fails
        st.markdown(f"""
        <div class="report-card-container" style="border-left: 5px solid #ff7b72; border-color: #ff7b72;">
            <div class="report-card-header">
                <span class="report-card-badge" style="background-color: rgba(255, 123, 114, 0.1); color: #ff7b72; border: 1px solid rgba(255, 123, 114, 0.2);">📋 Suspicious Activity Narrative Report</span>
            </div>
            <div class="report-card-body" style="font-family: monospace; white-space: pre-wrap;">{escape(narrative)}</div>
        </div>
        """, unsafe_allow_html=True)
        return
        
    # Render intro paragraph if any exists
    intro = parts[0].strip()
    if intro:
        st.markdown(f"<div style='margin-bottom: 20px; color: #8b949e; font-style: italic; line-height: 1.5;'>{escape(intro)}</div>", unsafe_allow_html=True)
        
    # Render sections inside cards
    for i in range(1, len(parts), 2):
        sec_name = parts[i].upper().strip()
        sec_content = parts[i+1].strip() if i+1 < len(parts) else ""
        
        if sec_name in sections:
            info = sections[sec_name]
            # Clean list formatting formatting issues (e.g. newline between numbers and texts)
            # Match only numbers followed by period and newline at the start of a line or right after a newline
            sec_content = re.sub(r"(^|\n)(\d+)\.\s*\n\s*", r"\1\2. ", sec_content)
            sec_content = re.sub(r"(^|\n)([\*\-\+])\s*\n\s*", r"\1\2 ", sec_content)
            
            html_content = markdown_to_html(sec_content)
            
            # Draw section wrapper card in a single st.markdown call
            sec_class = f"report-card-{sec_name.lower()}"
            st.markdown(f"""
            <div class="report-card-container {sec_class}" style="border-left: 5px solid {info['color']};">
                <div class="report-card-header">
                    <span class="report-card-badge" style="background-color: rgba({info['rgb']}, 0.1); color: {info['color']}; border: 1px solid rgba({info['rgb']}, 0.2);">{info['icon']}&nbsp;&nbsp;{info['title']}</span>
                </div>
                <div class="report-card-body">
                    {html_content}
                </div>
            </div>
            """, unsafe_allow_html=True)

if triggered:
    st.warning(
        "The transaction exceeded the model's alert threshold and should be reviewed. "
        "An alert is not an RGS determination and does not by itself require an STR. "
        "A reporting entity's authorized investigator must assess the facts, context, "
        "and applicable ML/TF indicators."
    )

    st.markdown("#### Human review case")
    case_store = load_case_store(CASE_DB_PATH)
    case_record = case_store.find_by_transaction(selected_txn["trans_num"], principal=security_principal)
    if case_record is not None:
        try:
            case_record, history, evidence_rows = case_store.review_snapshot(
                case_record.case_id, principal=security_principal
            )
        except CaseManagementError as exc:
            st.error(f"Cannot load case for review: {exc}")
            st.stop()

    # Streamlit reruns the script before processing a button click. Bind every
    # control to the exact alert, reviewer and case version previously displayed.
    review_context = (
        security_principal.organization_id, reviewer_id, reviewer_role,
        selected_txn["trans_num"], model_version, round(meta_score, 12), round(float(threshold), 12),
        case_record.case_id if case_record else None,
    )
    current_view = (review_context, case_record.version if case_record else None)
    case_scope = sha256(json.dumps(current_view).encode()).hexdigest()
    displayed_case = st.session_state.get("displayed_case")
    if displayed_case != current_view:
        for key in list(st.session_state):
            if key.startswith("narrative"):
                del st.session_state[key]
        st.session_state.narrative = None

    if case_record is None:
        st.session_state.displayed_case = current_view
        st.caption(
            "No case exists for this alert. Creating one records the score, threshold, "
            "model version, actor, and timestamp; it does not make an RGS determination."
        )
        if st.button(
            "Create Investigation Case",
            key=f"create:{case_scope}",
            width="stretch",
        ):
            try:
                case_store.create_alert_case(
                    trans_num=selected_txn["trans_num"],
                    model_score=meta_score,
                    threshold=threshold,
                    model_version=model_version,
                    principal=security_principal,
                    metadata={"source": "streamlit_dashboard"},
                )
                st.rerun()
            except CaseManagementError as exc:
                st.error(f"Case creation rejected: {exc}")
        st.stop()

    status_labels = {
        CaseStatus.ALERT_OPEN.value: "Alert open — awaiting assignment",
        CaseStatus.UNDER_REVIEW.value: "Under human review",
        CaseStatus.RGS_NOT_REACHED.value: "Closed — RGS not reached",
        CaseStatus.RGS_REACHED.value: "Closed — RGS reached; approved reporting workflow required",
    }
    st.write(f"**Case:** `{case_record.case_id}`")
    st.write(f"**Status:** {status_labels[case_record.status]}")
    st.write(f"**Assigned to:** `{case_record.assigned_to or 'Unassigned'}`")
    st.caption(f"Case version {case_record.version} · updated {case_record.updated_at}")

    with st.expander("Case event history"):
        history_rows = [event_to_dict(event) for event in history]
        for row in history_rows:
            row["metadata"] = json.dumps(row["metadata"], sort_keys=True)
        st.dataframe(history_rows, width="stretch", hide_index=True)

    with st.expander(f"Evidence inventory ({len(evidence_rows)})"):
        if evidence_rows:
            st.dataframe(
                [
                    {
                        "evidence_id": item.evidence_id,
                        "type": item.evidence_type,
                        "sha256": item.sha256,
                        "bytes": item.byte_size,
                        "archive_verified": bool(
                            item.archive_receipt and item.archive_receipt.get("verified")
                        ),
                        "created_at": item.created_at,
                    }
                    for item in evidence_rows
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No evidence artifacts are linked to this case.")
        if st.button("Verify Case & Evidence Integrity", key=f"verify:{case_scope}"):
            integrity = case_store.verify_integrity(case_record.case_id, principal=security_principal)
            if integrity["ok"]:
                st.success(
                    f"Verified case version {integrity['case_version']} with "
                    f"{integrity['events_verified']} events and "
                    f"{integrity['evidence_verified']} evidence artifacts. "
                    f"Chain head: `{integrity['chain_head']}`"
                )
            else:
                st.error("Integrity verification failed: " + "; ".join(integrity["issues"]))

    if (
        case_record.model_version != model_version
        or abs(case_record.model_score - meta_score) > 1e-12
        or abs(case_record.threshold - threshold) > 1e-12
    ):
        st.warning(
            "This case records a different model result. Restore the recorded model, "
            "score and threshold before taking any review action."
        )
        st.write(
            f"Recorded model `{case_record.model_version}` · score {case_record.model_score} "
            f"· threshold {case_record.threshold}"
        )
        st.write(f"Active model `{model_version}` · score {meta_score} · threshold {threshold}")
        st.stop()

    if displayed_case and displayed_case[0] == review_context and displayed_case != current_view:
        st.warning(
            f"The case changed from version {displayed_case[1]} to {current_view[1]}. "
            "Review the updated history and evidence before submitting a new action."
        )
        if st.button("Review updated case", key=f"reload:{case_scope}"):
            st.session_state.displayed_case = current_view
            st.rerun()
        st.stop()
    st.session_state.displayed_case = current_view

    if case_record.status == CaseStatus.ALERT_OPEN.value:
        review_rationale = st.text_area(
            "Assignment rationale",
            key=f"assignment:{case_scope}",
            placeholder="Document why this alert is being assigned for investigation (20+ characters).",
        )
        if st.button(
            "Assign to Me & Start Review",
            key=f"assign:{case_scope}",
            width="stretch",
        ):
            try:
                case_store.start_review(
                    case_record.case_id,
                    principal=security_principal,
                    rationale=review_rationale,
                    expected_version=case_record.version,
                )
                st.session_state.pop("displayed_case", None)
                st.rerun()
            except CaseManagementError as exc:
                st.error(f"Review transition rejected: {exc}")
        st.stop()

    if case_record.status == CaseStatus.UNDER_REVIEW.value:
        st.info(
            "Narrative drafting remains optional. The disposition below must be based on "
            "the investigator's assessment of the available facts and institutional policy."
        )
        with st.expander("Record authorized RGS disposition"):
            decision = st.radio(
                "Disposition",
                key=f"disposition:{case_scope}",
                options=("RGS not reached", "RGS reached"),
                index=None,
                horizontal=True,
            )
            decision_rationale = st.text_area(
                "Decision rationale",
                key=f"decision:{case_scope}",
                placeholder=(
                    "Document the facts and indicators supporting the human decision "
                    "(20+ characters)."
                ),
            )
            st.caption(
                "Only an identity granted the authorized_rgs_reviewer permission can save "
                "a disposition. The displayed identity comes from the local-only provider."
            )
            if st.button("Save RGS Disposition", key=f"decide:{case_scope}", width="stretch"):
                if decision is None:
                    st.error("Select a disposition before saving the decision.")
                    st.stop()
                try:
                    case_store.record_rgs_decision(
                        case_record.case_id,
                        reached=decision == "RGS reached",
                        principal=security_principal,
                        rationale=decision_rationale,
                        expected_version=case_record.version,
                    )
                    st.session_state.pop("displayed_case", None)
                    st.rerun()
                except CaseManagementError as exc:
                    st.error(f"RGS disposition rejected: {exc}")
    else:
        if case_record.status == CaseStatus.RGS_REACHED.value:
            st.warning(
                "RGS was recorded by the human reviewer. This project does not prepare, "
                "approve, submit, or track a FINTRAC filing; continue in the institution's "
                "approved reporting workflow."
            )
        else:
            st.success("Human review concluded with RGS not reached. No filing action was created.")
        st.stop()
    
    btn_col, status_col = st.columns([1, 3])
    
    with btn_col:
        generate_btn = st.button(
            "Generate Narrative Draft 🚀", key=f"generate:{case_scope}", width="stretch",
        )
        
    with status_col:
        s3_bucket = os.environ.get("COMPLIANCE_S3_BUCKET")
        if s3_bucket:
            st.markdown(f"🔒 **Configured Evidence Archive:** S3 Bucket `{s3_bucket}`")
        else:
            st.markdown(
                "ℹ️ **Remote Evidence Archive:** Not configured "
                "(`COMPLIANCE_S3_BUCKET` missing); local evidence remains hash-verifiable."
            )
            
    draft_context = dict(
        case_id=case_record.case_id,
        model_version=model_version,
        principal=security_principal,
        expected_case_version=case_record.version,
        case_store=case_store,
    )
    if generate_btn:
        st.session_state.pop("narrative", None)
        with st.spinner("Invoking narrative drafting assistant (AWS Bedrock / Claude)..."):
            try:
                draft = generate_sar_narrative(
                    selected_txn, p_m2_val, p_m3_val, p_m4_val, meta_score, **draft_context,
                )
            except (CaseManagementError, ValueError) as exc:
                st.error(f"Draft request rejected. {safe_error_message(exc)}")
            else:
                if draft is None:
                    st.error("No draft generated. Verify AWS credentials and Bedrock runtime access.")
                else:
                    st.session_state.narrative = draft

    draft = st.session_state.get("narrative")
    if draft is not None:
        if draft.report.ok:
            if generate_btn:
                st.success("Investigation narrative draft generated for human review.")
            st.markdown("#### Preview 5W+H Investigation Narrative (Draft — Not Filed)")
            render_parsed_compliance_report(draft.text)
            save_label = "Validate & Save Draft 🔒"
        else:
            st.error("Draft rejected after retries. It can only be saved as quarantine evidence.")
            st.text(draft.report.summary())
            save_label = "Preserve Rejected Response in Quarantine"

        if st.button(save_label, key=f"save:{case_scope}"):
            with st.spinner("Checking factual-grounding guardrails and saving the draft..."):
                try:
                    file_path = save_sar_report(
                        selected_txn,
                        p_m2_val,
                        p_m3_val,
                        p_m4_val,
                        meta_score,
                        draft.text,
                        **draft_context,
                    )
                    st.session_state.pop("displayed_case", None)
                    st.session_state.narrative = None
                    saved = next(
                        evidence for evidence in case_store.list_evidence(
                            case_record.case_id, principal=security_principal,
                        ) if evidence.local_path == file_path
                    )
                    st.success(
                        f"Draft preserved and linked as `{saved.evidence_id}` at `{file_path}`. "
                        f"SHA-256: `{saved.sha256}`"
                    )
                    if saved.archive_receipt and saved.archive_receipt.get("verified"):
                        archive = saved.archive_receipt
                        st.success(
                            f"S3 receipt verified: version `{archive['version_id']}`, "
                            f"request `{archive.get('request_id')}`."
                        )
                    elif saved.archive_receipt:
                        st.warning(
                            "The local evidence is linked, but remote archival is unverified: "
                            f"{saved.archive_receipt.get('error')}"
                        )
                except DraftQuarantined as exc:
                    st.session_state.pop("displayed_case", None)
                    st.session_state.narrative = None
                    st.warning(f"Rejected response preserved in quarantine. {safe_error_message(exc)}")
                except (CaseManagementError, ValueError) as exc:
                    st.error(f"Draft validation failed. {safe_error_message(exc)}")
                except Exception:
                    st.error(
                        "Failed to save the narrative draft. Review the protected server logs "
                        "using the case and transaction identifiers."
                    )
else:
    st.success(
        "This transaction does not exceed the model's alert threshold. No model alert "
        "was created; this is not a regulatory determination."
    )
