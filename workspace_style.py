"""PaperLens shared premium presentation theme; visual-only, no engine edits."""

CSS = r"""
<style>
/* Fonts are optional: the interface stays readable without network access. */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root {
    --pl-bg: #090f1c;
    --pl-panel: #121e32;
    --pl-panel-light: #17253c;
    --pl-edge: #32435e;
    --pl-text: #eff4ff;
    --pl-body: #d9e5f8;
    --pl-muted: #b4c5df;
    --pl-purple: #a79cff;
    --pl-teal: #62d4db;
}
*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif !important;
}
.stApp {
    background:
      radial-gradient(ellipse 750px 560px at 89% 0%, rgba(87,94,178,.18) 0%, transparent 72%),
      radial-gradient(ellipse 800px 750px at 8% 80%, rgba(33,103,127,.10) 0%, transparent 76%),
      linear-gradient(145deg, #0a1220 0%, #090f1d 55%, #0b1523 100%);
    color: var(--pl-text);
}
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent !important; }
[data-testid="stAppViewBlockContainer"], .block-container {
    max-width: 1380px !important;
    padding-top: 2.1rem !important;
    padding-bottom: 4.5rem !important;
}
h1, h2, h3, h4, .section-title, .workspace-name, .paper-identity-title {
    font-family: 'Manrope', 'Segoe UI', sans-serif !important;
    letter-spacing: -.035em;
    color: #f3f7ff !important;
}
h1, h2, h3 { font-weight: 800 !important; }
h2 { font-size: 1.45rem !important; }
h3 { font-size: 1.17rem !important; }
[data-testid="stMarkdownContainer"] p { line-height: 1.7; }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--pl-muted) !important; }
[data-testid="stMarkdownContainer"] a { color: #a9e2eb; }

/* Sidebar navigation and branding */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101c31 0%, #101a2c 44%, #0c1526 100%);
    border-right: 1px solid rgba(119,148,196,.17);
}
[data-testid="stSidebar"] > div { background: transparent; }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label { color: #d7e1f4; }
.workspace-brand {
    display:flex; align-items:center; gap:13px;
    margin: 3px 0 29px; padding: 9px 4px 24px;
    border-bottom: 1px solid rgba(166,183,225,.12);
}
.workspace-glyph {
    width: 47px; height: 47px; flex:none;
    border:1px solid #9a9aff;
    border-radius:14px; display:grid; place-items:center;
    color:#10162c; background:linear-gradient(140deg,#b4adff 0%, #78a5ff 52%, #62ddd0 100%);
    box-shadow:0 8px 30px rgba(97,126,236,.27);
}
.workspace-name { font-size:1.25rem; font-weight:800; line-height:1.1; }
.workspace-sub { font-size:.72rem; margin-top:5px; font-weight:500; color:#b3c4df; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    margin-bottom:10px; font-size:.69rem; font-weight:800;
    letter-spacing:.1em; color:#9caecc !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    padding: 10px 11px; border: 1px solid transparent;
    border-radius: 12px; min-height: 42px;
    color:#d9e4f6; font-weight:650; transition:background .16s,border-color .16s;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background:rgba(126,140,200,.12); border-color:rgba(165,188,245,.16);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background:linear-gradient(90deg,rgba(123,112,239,.30),rgba(79,135,197,.12));
    border-color:rgba(178,164,255,.43);
    box-shadow:inset 3px 0 0 #9a91ff;
}
[data-testid="stSidebar"] [data-testid="stRadio"] input {accent-color:#a79cff;}
[data-testid="stSidebar"] hr { margin: 21px 0 !important; }

/* Page hero */
.hero {
    position:relative; display:flex; align-items:center;
    min-height: 172px; overflow:hidden; border:1px solid #374c6a;
    border-radius:21px; margin:3px 0 26px;
    padding:29px 35px;
    background:linear-gradient(112deg,#25365a 0%,#1b2946 49%,#142a3e 100%);
    box-shadow: 0 16px 45px rgba(0,0,0,.13), inset 0 1px 0 rgba(255,255,255,.035);
}
.hero:before {
    content:''; position:absolute; width:430px; height:430px;
    top:-250px; right:-80px; pointer-events:none;
    border-radius:50%; background:radial-gradient(circle,rgba(149,123,255,.36),transparent 70%);
}
.hero-copy { position:relative; z-index:1; max-width:795px; }
.hero .eyebrow {
    display:flex; align-items:center; gap:9px;
    font-size:.73rem; font-weight:800; letter-spacing:.15em;
    color:#91f1ea; margin-bottom:15px; text-transform:uppercase;
}
.hero-eyebrow-dot {height:7px;width:7px;border-radius:99px;background:#82e0e2;box-shadow:0 0 13px #82e0e277;}
.hero h1 {margin:0 0 13px !important;font-size:2.22rem !important;line-height:1.15;letter-spacing:-.048em;}
.hero p {margin:0;max-width:770px;color:#d7e5f9;font-size:.99rem;line-height:1.7;}
.hero-index {
    position:absolute; right:39px; bottom:-24px; font:800 9.3rem/1 'Manrope','Segoe UI',sans-serif;
    letter-spacing:-.11em; color:rgba(197,214,255,.085); user-select:none; pointer-events:none;
}

/* Subheads and dashboard stats */
.section-heading {display:flex;align-items:center;gap:13px;margin:29px 0 17px;}
.section-symbol {
    height:38px; width:38px; flex:none; display:grid;place-items:center;
    border:1px solid #47627e;border-radius:12px;
    background:linear-gradient(135deg,rgba(143,136,246,.22),rgba(85,199,203,.11));
    color:#c7d5ff; font-size:1.25rem;font-weight:800;
}
.section-title {font-size:1.20rem;font-weight:800;line-height:1.3;}
.section-description {color:#b9c9e0;font-size:.85rem;line-height:1.5;margin-top:3px;}
.mini-stat {
    padding:17px 20px; min-height:148px; margin-bottom:13px;
    border:1px solid #344765;border-radius:17px;
    background:linear-gradient(160deg,#172740 0%,#121f34 100%);
    box-shadow:inset 0 1px 0 rgba(255,255,255,.03),0 9px 28px #00000014;
}
.stat-top {display:flex;justify-content:space-between;align-items:start;margin-bottom:12px;}
.stat-icon {display:grid;place-items:center;width:31px;height:31px;border-radius:10px;
    background:#26385b;color:#afc9ff;font-size:1.2rem;font-weight:800;}
.stat-spark {color:#74d7d2;font-size:.58rem;}
.mini-stat .value {color:#f5f8ff;font:800 1.9rem/1.1 'Manrope',sans-serif;letter-spacing:-.055em;}
.mini-stat .label {color:#bed0e7;font-size:.84rem;font-weight:620;margin-top:7px;}

/* Paper identity, source text, scientific reader */
.paper-identity-card {
    position:relative; margin:14px 0 25px;padding:23px 27px;
    border:1px solid #425677;border-radius:19px;
    background:linear-gradient(117deg,#1a2a46 0%,#132239 64%,#122438 100%);
    box-shadow:inset 4px 0 0 #8a86ff,0 10px 28px rgba(0,0,0,.12);
}
.paper-identity-kicker {
    color:#91e1e1;text-transform:uppercase;letter-spacing:.135em;
    font-size:.73rem;font-weight:800;margin-bottom:11px;
}
.paper-identity-title {
    color:#f7f9ff;font-size:1.53rem;font-weight:800;
    line-height:1.32;letter-spacing:-.025em;margin-bottom:11px;
}
.paper-identity-authors {color:#d7e3f8;font-size:.99rem;line-height:1.6;font-weight:560;}
.paper-textbox {
    color:#f0f5ff!important; background:linear-gradient(180deg,#172840,#111d31);
    border:1px solid #415774; border-radius:15px;
    padding:22px 24px; min-height:330px; max-height:520px; overflow:auto;
    line-height:1.85; font-size:1.0rem; white-space:normal;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.03);
}
.summary-reader {
    margin:10px 0 25px;padding:27px 31px 18px;
    background:linear-gradient(155deg,#17263d 0%,#111d32 95%);
    border:1px solid #3a5070;border-radius:21px;
    box-shadow:0 15px 38px #0000001a, inset 0 1px 0 #ffffff09;
}
.summary-reader.compact {padding:21px 25px 13px;margin:10px 0 20px;}
.reader-overline {
    display:flex;align-items:center;gap:9px;
    font-size:.71rem;letter-spacing:.14em;font-weight:800;color:#8fdfdc;
    border-bottom:1px solid #33445e;padding-bottom:15px;margin-bottom:17px;
}
.reader-indicator {display:inline-block;height:7px;width:7px;border-radius:50%;background:#8c87ff;}
.reader-copy {max-width:1050px;}
.reader-subheading {color:#f2f5ff;font-size:1.04rem;font-weight:800;margin:19px 0 9px;letter-spacing:-.01em;}
.reader-paragraph {
    color:#e4edfb !important;font-size:1.02rem !important;
    line-height:1.86 !important;letter-spacing:.002em;
    margin:0 0 18px !important;
}
.summary-reader.compact .reader-paragraph {font-size:.99rem!important;line-height:1.82!important;}
.insight-value {font-size:.995rem;line-height:1.8;color:#e7eeff;padding:7px 1px 12px;}
.source-quote-label {color:#92cacc;font-size:.69rem;font-weight:800;letter-spacing:.11em;margin:17px 0 7px;}
.source-quote {border-left:3px solid #6fbcc6;color:#d7e2f4;background:#16243a;
    padding:12px 16px;font-size:.92rem;line-height:1.76;border-radius:0 10px 10px 0;}
.evidence-card {
    border:1px solid #344761;border-radius:13px;background:#121f33;
    padding:15px 18px;margin:9px 0 13px;
}
.evidence-label {font-size:.68rem;font-weight:800;letter-spacing:.10em;color:#86d8d5;margin-bottom:9px;}
.evidence-text {font-size:.93rem;line-height:1.75;color:#e2ebfa;white-space:pre-wrap;overflow-wrap:anywhere;}

/* Native Streamlit controls, tables and tabs */
[data-testid="stExpander"] {border:1px solid #36465f!important;border-radius:14px!important;
    background:rgba(21,32,49,.8);overflow:hidden;margin-bottom:7px;}
[data-testid="stExpander"] > details > summary {padding-top:3px;padding-bottom:3px;}
[data-testid="stExpander"] > details > summary:hover {background:rgba(149,164,224,.045);}
[data-testid="stAlert"] {border-radius:13px!important;border:1px solid #3b506c !important;}
[data-testid="stDataFrame"] {border:1px solid #3c506b;border-radius:15px;overflow:hidden;
    background:#141f32;box-shadow:0 9px 28px rgba(0,0,0,.09);}
[data-testid="stDataFrame"] [role="columnheader"] {color:#f0f5ff!important;background:#1c2b44!important;font-weight:750!important;}
[data-testid="stDataFrame"] [role="row"] {border-bottom-color:#30425d!important;}
[data-testid="stFileUploader"] {border-radius:16px;}
[data-testid="stChatMessage"] {border:1px solid #344961;border-radius:17px;background:#142037;margin:8px 0;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:7px;overflow-x:auto;}
[data-testid="stTabs"] button[role="tab"] {border:1px solid #36465e;border-radius:11px 11px 0 0;
    background:#17243a;color:#d3dff3;font-weight:700;white-space:nowrap;padding:10px 16px;}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background:#25345b;color:#f5f7ff;border-color:#6968c5;box-shadow:inset 0 3px 0 #a89aff;}
[data-testid="stTabs"] [data-baseweb="tab-panel"] {padding-top:16px;}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background:linear-gradient(100deg,#807bff,#626edc);color:#fff!important;
    border:1px solid #a3a0ff;border-radius:12px;
    font-weight:750;min-height:43px;box-shadow:0 8px 22px rgba(94,100,226,.20);
}
.stButton > button[kind="secondary"], .stDownloadButton button {
    border:1px solid #405672;background:#1c2b44;color:#f0f5ff;
    border-radius:12px;font-weight:680;min-height:42px;
}
.stButton > button:hover, .stDownloadButton button:hover {
    border-color:#b3c2ff!important;filter:brightness(1.10);
}
.stButton > button:disabled {opacity:.5;cursor:not-allowed;}
/* High contrast for source text, both enabled and disabled text areas. */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
textarea, [data-testid="stChatInput"] textarea,
[data-testid="stNumberInput"] input {
    border-radius:11px!important;background:#17273e!important;color:#f3f7ff!important;
    border-color:#425575!important;
}
textarea, textarea:disabled, .stTextArea textarea,
[data-testid="stTextArea"] textarea, [data-testid="stTextArea"] textarea:disabled {
    color:#f3f7ff!important; -webkit-text-fill-color:#f3f7ff!important;opacity:1!important;
}
div[data-baseweb="input"] input {color:#f3f7ff!important;-webkit-text-fill-color:#f3f7ff!important;}
[data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label,
[data-testid="stFileUploader"] label {color:#dce7fb!important;font-weight:650;}
hr {border-color:#34435e!important;}
.footer-note {font-size:.79rem;color:#a9b9d1;padding-top:25px;border-top:1px solid #2d3e54;margin-top:34px;line-height:1.7;}

@media (max-width: 850px) {
    .hero {padding:24px 23px;min-height:154px;}
    .hero h1 {font-size:1.76rem!important;}
    .hero-index {right:9px;font-size:6.6rem;}
    .summary-reader {padding:23px 20px 13px;}
    .paper-identity-card {padding:18px 20px;}
    .paper-identity-title {font-size:1.25rem;}
    .reader-paragraph {font-size:.98rem!important;line-height:1.75!important;}
    [data-testid="stAppViewBlockContainer"], .block-container {padding-top:1rem!important;}
}
</style>
"""
