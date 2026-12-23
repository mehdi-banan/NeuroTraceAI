from __future__ import annotations

# NeuroTrace AI v5.3 — bidirectional typography and layout fix

import os
import re
import tempfile
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             balanced_accuracy_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

st.set_page_config(page_title="NeuroTrace AI | Research", page_icon="", layout="wide")
st.markdown("""
<style>
/* Global layout stays LTR; individual text runs choose direction from their content. */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    direction: ltr;
}
.block-container{padding-top:1.15rem;max-width:1600px}
[data-testid="stMetric"]{background:rgba(100,116,139,.09);padding:12px;border-radius:12px}
.nt-panel{background:rgba(100,116,139,.07);border:1px solid rgba(128,128,128,.22);padding:16px;border-radius:14px}
.nt-small{font-size:.88rem;line-height:1.65;color:var(--text-color)}
.nt-muted{opacity:.75;font-size:.82rem}
h1,h2,h3{letter-spacing:-.02em}

/* Bidi-safe prose: Persian paragraphs flow RTL; English paragraphs flow LTR. */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] blockquote,
[data-testid="stCaptionContainer"],
[data-testid="stAlert"] p,
[data-testid="stExpander"] p,
[data-testid="stTable"] td,
[data-testid="stTable"] th {
    direction: ltr;
    unicode-bidi: plaintext;
    text-align: start;
    line-height: 1.85;
}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
    direction: ltr;
    unicode-bidi: plaintext;
    text-align: start;
}
/* Explicit direction helpers for mixed-language HTML blocks. */
[dir="rtl"], .nt-rtl { direction: rtl !important; text-align: right !important; unicode-bidi: isolate; }
[dir="ltr"], .nt-ltr { direction: ltr !important; text-align: left !important; unicode-bidi: isolate; }
bdi { unicode-bidi: isolate; }
/* Technical identifiers, code, paths and numeric output must remain LTR. */
pre, code, kbd, samp,
[data-testid="stCodeBlock"],
[data-testid="stCode"] {
    direction: ltr !important;
    text-align: left !important;
    unicode-bidi: isolate;
}
input, textarea, [data-baseweb="input"] input {
    unicode-bidi: plaintext;
}
</style>
""", unsafe_allow_html=True)

st.title("NeuroTrace AI")
st.caption("Multi-Subject Motor Imagery EEG Analysis")
st.markdown("**Research pipeline** · EEGMMIDB · MNE-Python · CSP + LDA · Leave-One-Subject-Out")
st.caption("Research software; not clinically validated.")

DATA_DIR = Path(__file__).parent / "data"
LOCAL_EDF = sorted(DATA_DIR.glob("*.edf")) if DATA_DIR.exists() else []

# ---------------------------- helpers ----------------------------
def infer_metadata(filename: str):
    stem = Path(filename).stem.upper()
    sm = re.search(r"S\s*0*(\d+)", stem)
    rm = re.search(r"R\s*0*(\d+)", stem)
    subject = f"S{int(sm.group(1)):03d}" if sm else "نامشخص"
    run = f"R{int(rm.group(1)):02d}" if rm else "نامشخص"
    return subject, run


def load_edf_bytes(name: str, data: bytes):
    suffix = Path(name).suffix or ".edf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def load_edf_path(path: Path):
    return mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")


def get_eeg_names(raw):
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    return [raw.ch_names[i] for i in picks]


def prepare_epochs(raw_original, run_label, channels, target_sfreq, low, high, tmin, tmax):
    raw = raw_original.copy()
    raw.pick(channels)
    if abs(float(raw.info["sfreq"]) - float(target_sfreq)) > 1e-6:
        raw.resample(float(target_sfreq), npad="auto", verbose="ERROR")
    raw.filter(float(low), float(high), method="iir", verbose="ERROR")
    descriptions = set(str(x).strip() for x in raw.annotations.description)
    if not {"T1", "T2"}.issubset(descriptions):
        return None, f"{run_label}: هر دو رویداد T1 و T2 پیدا نشدند."
    events, _ = mne.events_from_annotations(
        raw, event_id={"T1": 1, "T2": 2}, regexp=r"^(T1|T2)$", verbose="ERROR"
    )
    if len(events) == 0:
        return None, f"{run_label}: رویداد قابل استفاده پیدا نشد."
    epochs = mne.Epochs(
        raw, events, event_id={"T1": 1, "T2": 2},
        tmin=float(tmin), tmax=float(tmax), baseline=None,
        preload=True, reject_by_annotation=True, picks="eeg", verbose="ERROR"
    )
    if len(epochs) == 0:
        return None, f"{run_label}: پس از ساخت Epoch نمونه‌ای باقی نماند."
    return epochs, None


def plot_to_app(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------- input ----------------------------
with st.sidebar:
    st.header("۱) انتخاب داده‌ها")
    st.caption("ابتدا فایل‌های EDF را انتخاب کن. هر فایل معمولاً یک آزمودنی و یک جلسه ثبت (Run) را نشان می‌دهد.")
    input_mode = st.radio("منبع فایل‌ها", ["پوشه data", "بارگذاری فایل‌ها"], index=0 if LOCAL_EDF else 1)
    if input_mode == "پوشه data":
        chosen_paths = st.multiselect("فایل‌های EDF", LOCAL_EDF, default=LOCAL_EDF,
                                      format_func=lambda p: p.name)
        uploaded_files = []
    else:
        uploaded_files = st.file_uploader("چند فایل EDF را با هم انتخاب کنید", type=["edf"], accept_multiple_files=True)
        chosen_paths = []
    st.divider()
    st.header("۲) تنظیمات پردازش")
    low = st.number_input("فرکانس پایین (Hz)", min_value=1.0, max_value=40.0, value=8.0, step=0.5, help="فرکانس‌های پایین‌تر از این مقدار تضعیف می‌شوند. مقدار فعلی 8 هرتز است.")
    high = st.number_input("فرکانس بالا (Hz)", min_value=5.0, max_value=100.0, value=30.0, step=1.0, help="فرکانس‌های بالاتر از این مقدار تضعیف می‌شوند. مقدار فعلی 30 هرتز است.")
    tmin = st.number_input("شروع Epoch پس از رویداد (ثانیه)", min_value=0.0, max_value=2.0, value=0.5, step=0.1, help="زمان شروع قطعه EEG نسبت به رویداد T1 یا T2.")
    tmax = st.number_input("پایان Epoch پس از رویداد (ثانیه)", min_value=1.0, max_value=5.0, value=3.5, step=0.1, help="زمان پایان قطعه EEG نسبت به رویداد.")
    plot_seconds = st.slider("طول پنجره نمودار (ثانیه)", 2, 15, 6)

if low >= high:
    st.error("فرکانس پایین باید از فرکانس بالا کمتر باشد.")
    st.stop()
if tmin >= tmax:
    st.error("پایان Epoch باید بعد از شروع آن باشد.")
    st.stop()

file_items = []
if input_mode == "پوشه data":
    for path in chosen_paths:
        subject, run = infer_metadata(path.name)
        file_items.append({"نام فایل": path.name, "آزمودنی": subject, "اجرا": run, "منبع": path})
else:
    for uploaded in uploaded_files or []:
        subject, run = infer_metadata(uploaded.name)
        file_items.append({"نام فایل": uploaded.name, "آزمودنی": subject, "اجرا": run, "منبع": uploaded})

if not file_items:
    st.warning("برای شروع تحلیل، چند فایل EDF انتخاب یا بارگذاری کن. در همین حال می‌توانی از راهنمای مقدماتی زیر استفاده کنی.")
    st.markdown("## راهنمای شروع برای کاربران تازه‌کار")
    st.markdown(
        """<div dir="rtl" style="text-align:right; direction:rtl; unicode-bidi:plaintext; line-height:2;">
        <bdi dir="ltr"><strong>EEG</strong></bdi>
        ثبت اختلاف ولتاژهای کوچک از الکترودهای روی پوست سر است. در این پروژه، هدف بررسی
        الگوهای <bdi dir="ltr">EEG</bdi> هنگام تصور حرکت مشت چپ و راست است؛ نه خواندن افکار
        و نه تشخیص پزشکی.
        </div>""",
        unsafe_allow_html=True,
    )
    start_cols = st.columns(3)
    card_style = "background:rgba(100,116,139,.08);border:1px solid rgba(128,128,128,.22);border-radius:12px;padding:14px;min-height:118px;text-align:right;direction:rtl;unicode-bidi:plaintext;line-height:1.8;"
    start_cols[0].markdown(
        f'<div style="{card_style}"><strong>۱. فایل EEG</strong><br><br>فایل خام ثبت فعالیت الکتریکی مغز با پسوند <bdi dir="ltr">.edf</bdi>.</div>',
        unsafe_allow_html=True,
    )
    start_cols[1].markdown(
        f'<div style="{card_style}"><strong>۲. پیش‌پردازش</strong><br><br>انتخاب کانال‌ها، فیلترکردن سیگنال و تقسیم آن به قطعه‌های زمانی <bdi dir="ltr">(Epoch)</bdi>.</div>',
        unsafe_allow_html=True,
    )
    start_cols[2].markdown(
        f'<div style="{card_style}"><strong>۳. مدل و ارزیابی</strong><br><br>استخراج ویژگی با <bdi dir="ltr">CSP</bdi>، طبقه‌بندی با <bdi dir="ltr">LDA</bdi> و ارزیابی <bdi dir="ltr">LOSO</bdi>.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### نمونه شماتیک سیگنال EEG")
    st.caption("این شکل داده ساختگی و صرفاً آموزشی است؛ نتیجه‌ای از آزمودنی واقعی نیست.")
    demo_fs = 250
    demo_t = np.arange(0, 4, 1 / demo_fs)
    demo_rng = np.random.default_rng(12)
    demo_sig = (9*np.sin(2*np.pi*10*demo_t) + 4*np.sin(2*np.pi*20*demo_t)
                + demo_rng.normal(0, 2, len(demo_t)))
    demo_fig, demo_ax = plt.subplots(figsize=(11, 2.8))
    demo_ax.plot(demo_t, demo_sig, linewidth=.8)
    demo_ax.set_xlabel("Time (s)")
    demo_ax.set_ylabel("Amplitude (µV, illustrative)")
    demo_ax.set_title("Synthetic EEG-like waveform (not real participant data)")
    demo_ax.grid(alpha=.2)
    plot_to_app(demo_fig)
    st.markdown("### الگوی نام‌گذاری فایل‌ها")
    st.code("S001R04.edf\nS001R08.edf\nS002R04.edf\nS002R08.edf\n...\nS010R12.edf")
    st.info("S001 شناسه آزمودنی و R04 شناسه Run است. برای این پروژه، Runهای R04، R08 و R12 در تحلیل Motor Imagery استفاده می‌شوند.")
    st.stop()

st.subheader("۳) شناسایی آزمودنی‌ها")
st.write("شناسه آزمودنی از نام فایل خوانده می‌شود. اگر نام فایل الگوی S001R04 ندارد، شناسه را در جدول زیر اصلاح کن.")
meta_df = pd.DataFrame([{k: v for k, v in item.items() if k != "منبع"} for item in file_items])
meta_df["آزمودنی"] = meta_df["آزمودنی"].astype(str)
meta_df["اجرا"] = meta_df["اجرا"].astype(str)
edited_meta = st.data_editor(meta_df, use_container_width=True, hide_index=True,
                             disabled=["نام فایل"], key="subject_metadata_editor",
                             column_config={"آزمودنی": st.column_config.TextColumn("شناسه آزمودنی", required=True),
                                            "اجرا": st.column_config.TextColumn("شناسه اجرا")})
for i, item in enumerate(file_items):
    item["subject"] = str(edited_meta.iloc[i]["آزمودنی"]).strip()
    item["run"] = str(edited_meta.iloc[i]["اجرا"]).strip()

valid_items = [x for x in file_items if x["subject"] and x["subject"] != "نامشخص"]
subject_count = len(set(x["subject"] for x in valid_items))
run_count = len(valid_items)
subject_file_counts = pd.Series([x["subject"] for x in valid_items]).value_counts() if valid_items else pd.Series(dtype=int)
subject_run_pairs = [(x["subject"], x["run"]) for x in valid_items]
duplicate_pairs = sorted({pair for pair in subject_run_pairs if subject_run_pairs.count(pair) > 1})
if duplicate_pairs:
    st.warning("برای یک آزمودنی، شناسه اجرای تکراری وجود دارد. پیش از تحلیل، جدول شناسه‌ها را بررسی کن: " + ", ".join(f"{a}/{b}" for a,b in duplicate_pairs))
    st.error("تحلیل متوقف شد؛ هر آزمودنی باید برای هر Run فقط یک فایل داشته باشد.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("فایل‌های انتخاب‌شده", len(file_items))
m2.metric("آزمودنی‌های شناسایی‌شده", subject_count)
m3.metric("فایل‌های دارای شناسه", run_count)
if subject_count < 2:
    st.warning("برای ارزیابی بین‌آزمودنی، حداقل دو آزمودنی لازم است؛ برای پژوهش قوی‌تر ۱۰ نفر یا بیشتر پیشنهاد می‌شود.")
if any(subject_file_counts < 2):
    st.caption("بعضی آزمودنی‌ها فقط یک فایل دارند. می‌توان تحلیل را اجرا کرد، اما چند اجرای مستقل برای هر نفر بهتر است.")

# Load data only after metadata is available.
if st.button("بارگذاری و تحلیل فایل‌ها", type="primary", use_container_width=True):
    loaded = []
    errors = []
    progress = st.progress(0)
    for idx, item in enumerate(file_items):
        try:
            if item["subject"] in ("", "نامشخص"):
                raise ValueError("شناسه آزمودنی مشخص نشده است.")
            if isinstance(item["منبع"], Path):
                raw = load_edf_path(item["منبع"])
            else:
                raw = load_edf_bytes(item["نام فایل"], item["منبع"].getvalue())
            loaded.append({"name": item["نام فایل"], "subject": item["subject"],
                           "run": item["run"], "raw": raw})
        except Exception as exc:
            errors.append(f"{item['نام فایل']}: {exc}")
        progress.progress((idx + 1) / len(file_items))
    st.session_state["nt_loaded_runs"] = loaded
    st.session_state["nt_load_errors"] = errors
    st.session_state.pop("nt_cv_results", None)
    st.rerun()

runs = st.session_state.get("nt_loaded_runs", [])
load_errors = st.session_state.get("nt_load_errors", [])

# Confirm that loaded records still belong to the current selection.
loaded_names = {(r["name"], r["subject"], r["run"]) for r in runs}
current_names = {(x["نام فایل"], x["subject"], x["run"]) for x in file_items}
if not loaded_names.issubset(current_names):
    st.warning("فهرست فایل‌ها یا شناسه‌ها نسبت به آخرین بارگذاری تغییر کرده است. برای اعمال تغییرات، دوباره دکمه بارگذاری را بزن.")
    st.stop()

for err in load_errors:
    st.error(f"بارگذاری ناموفق: {err}")

if not runs:
    st.info("هیچ فایل معتبری بارگذاری نشده است. فایل‌ها و شناسه‌ها را بررسی و دوباره بارگذاری کن.")
    st.stop()

missing_after_load = current_names - loaded_names
if missing_after_load:
    st.warning(f"{len(missing_after_load)} فایل از فهرست انتخاب‌شده بارگذاری نشده است؛ تحلیل فقط با فایل‌های موفق ادامه می‌یابد.")

# Determine common EEG channels and a common sampling rate.
channel_sets = [set(get_eeg_names(r["raw"])) for r in runs]
common_channels = sorted(set.intersection(*channel_sets)) if channel_sets else []
if len(common_channels) < 2:
    st.error("حداقل دو کانال EEG مشترک بین همه فایل‌ها لازم است. نام کانال‌ها را بررسی کن.")
    st.stop()
preferred = [ch for ch in common_channels if ch.rstrip(".").upper() in {"C3", "CZ", "C4"}]
default_channels = preferred if len(preferred) >= 2 else common_channels[:min(8, len(common_channels))]

with st.container():
    st.markdown("## آزمایشگاه EEG")
    st.caption("هر فایل به یک آزمودنی و یک اجرا نسبت داده شده است.")
    selected_channels = st.multiselect("کانال‌های مشترک برای تحلیل", common_channels,
                                       default=default_channels,
                                       help="فقط کانال‌هایی نمایش داده می‌شوند که در تمام فایل‌های انتخاب‌شده وجود دارند.")
    if len(selected_channels) < 2:
        st.warning("برای CSP حداقل دو کانال انتخاب کن.")
        st.stop()
    sfreqs = [float(r["raw"].info["sfreq"]) for r in runs]
    target_sfreq = min(sfreqs)
    if high >= target_sfreq / 2:
        st.error(f"فرکانس بالای فیلتر باید کمتر از فرکانس نایکوئیست باشد ({target_sfreq / 2:g} Hz).")
        st.stop()
    if max(sfreqs) - min(sfreqs) > 1e-6:
        st.info(f"نرخ نمونه‌برداری فایل‌ها یکسان نیست؛ همه فایل‌ها برای تحلیل به {target_sfreq:g} Hz بازنمونه‌برداری می‌شوند.")

    analysis_signature = (
        tuple(sorted((r["name"], r["subject"], r["run"]) for r in runs)),
        tuple(selected_channels), float(low), float(high),
        float(tmin), float(tmax), float(target_sfreq)
    )
    saved_cv = st.session_state.get("nt_cv_results")
    if saved_cv and saved_cv.get("signature") != analysis_signature:
        st.session_state.pop("nt_cv_results", None)
        saved_cv = None
        st.info("تنظیمات یا فایل‌های تحلیل تغییر کرده‌اند؛ نتایج قبلی پاک شد. ارزیابی را دوباره اجرا کن.")

    first = runs[0]
    raw0 = first["raw"].copy().pick(selected_channels)
    fs0 = float(raw0.info["sfreq"])
    duration0 = raw0.n_times / fs0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("آزمودنی", subject_count)
    c2.metric("فایل", len(runs))
    c3.metric("کانال تحلیل", len(selected_channels))
    c4.metric("نرخ هدف", f"{target_sfreq:g} Hz")

    tabs = st.tabs(["آموزش و راهنما", "سیگنال و طیف", "نقشه مغزی", "Motor Imagery و مدل", "ارزیابی و گزارش"])
    with tabs[0]:
        st.header("مرکز یادگیری EEG")
        st.markdown(
            "این بخش برای آشنایی مرحله‌به‌مرحله با مفاهیم و نمودارهای همین نرم‌افزار است. "
            "تصاویر شماتیک آموزشی‌اند و داده واقعی ثبت‌شده از مغز نیستند."
        )
        lessons = {
            "EEG چیست؟": (
                "EEG یا الکتروانسفالوگرافی، اختلاف ولتاژهای بسیار کوچک را از طریق الکترودهای "
                "قرارگرفته روی پوست سر ثبت می‌کند. سیگنال EEG ترکیبی از فعالیت جمعی جمعیت‌های "
                "نورونی، نویزهای فیزیولوژیک و نویز محیطی است. EEG مستقیماً افکار یا قصد فرد را "
                "نمی‌خواند؛ در این پروژه فقط الگوهای آماری مرتبط با تکلیف حرکتی بررسی می‌شوند.",
                "نکته: دامنه EEG معمولاً در مقیاس میکروولت (µV) است. شکل موج به‌تنهایی برای "
                "تشخیص بیماری یا تعیین فعالیت یک ناحیه مغز کافی نیست."
            ),
            "کانال و الکترود": (
                "الکترود محل اندازه‌گیری روی پوست سر است و کانال نام سیگنال ثبت‌شده از یک "
                "الکترود یا اختلاف بین الکترودهاست. نام‌هایی مانند C3، Cz و C4 در سیستم "
                "10–20/10–10 به نواحی مرکزی سر اشاره دارند و در پژوهش‌های حرکتی اهمیت دارند.",
                "در تحلیل چندآزمودنی، کانال‌های مشترک بین فایل‌ها انتخاب می‌شوند تا ورودی مدل "
                "برای همه افراد ساختار یکسانی داشته باشد."
            ),
            "فیلترگذاری": (
                "فیلتر باندگذر محدوده‌ای از فرکانس‌ها را نگه می‌دارد و فرکانس‌های بیرون آن "
                "را تضعیف می‌کند. تنظیم پیش‌فرض این برنامه 8 تا 30 هرتز است؛ این محدوده "
                "بخش‌هایی از ریتم‌های mu و beta را پوشش می‌دهد که در مطالعات Motor Imagery "
                "بررسی می‌شوند.",
                "فیلتر جایگزین پاک‌سازی کامل آرتیفکت نیست. انتخاب باند باید با سؤال پژوهش "
                "و پروتکل ثبت هماهنگ باشد."
            ),
            "Epoch و رویداد": (
                "رویداد (Event) زمان وقوع یک نشانه در ثبت را مشخص می‌کند. Epoch قطعه‌ای از "
                "سیگنال است که با توجه به زمان رویداد بریده می‌شود. در EEGMMIDB، این پروژه "
                "برای Runهای R04، R08 و R12 از T1 و T2 استفاده می‌کند.",
                "پنجره 0.5 تا 3.5 ثانیه یعنی هر قطعه از نیم ثانیه پس از رویداد آغاز و در "
                "سه‌ونیم ثانیه پس از رویداد تمام می‌شود."
            ),
            "PSD و فرکانس": (
                "چگالی طیفی توان (PSD) نشان می‌دهد توان سیگنال چگونه بین فرکانس‌ها توزیع "
                "شده است. قله طیف به معنی توان بیشتر در آن محدوده فرکانسی است؛ اما به‌تنهایی "
                "اثبات‌کننده یک فرایند عصبی مشخص نیست.",
                "محور افقی بر حسب هرتز (Hz) و محور عمودی در این برنامه بر حسب dB/Hz نمایش "
                "داده می‌شود. برای مقایسه باید روش محاسبه و مقیاس یکسان باشد."
            ),
            "Topomap": (
                "Topomap مقدار یک ویژگی سیگنال را روی نقشه دوبعدی محل الکترودها نمایش می‌دهد. "
                "در این برنامه، میانگین توان باند انتخابی روی موقعیت الکترودها نمایش داده می‌شود.",
                "رنگ‌ها تخمینی درون‌یابی‌شده بین الکترودها هستند؛ نقشه، تصویر مستقیم مغز یا "
                "اندازه‌گیری دقیق فعالیت یک ناحیه عمقی نیست."
            ),
            "Motor Imagery": (
                "Motor Imagery یعنی تصور انجام یک حرکت بدون اجرای آشکار آن. در پروتکل مورد "
                "استفاده، T1 به تصور حرکت مشت چپ و T2 به تصور حرکت مشت راست نگاشت می‌شود.",
                "این نگاشت مخصوص پروتکل و Runهای تعریف‌شده در EEGMMIDB است و نباید به هر "
                "فایل EEG یا هر کد رویدادی تعمیم داده شود."
            ),
            "CSP و LDA": (
                "Common Spatial Patterns (CSP) ترکیب‌های فضایی کانال‌ها را می‌آموزد تا تفاوت "
                "واریانس بین دو کلاس را برجسته کند. سپس Linear Discriminant Analysis (LDA) "
                "از ویژگی‌های استخراج‌شده برای تفکیک کلاس‌ها استفاده می‌کند.",
                "CSP باید فقط روی داده آموزشی هر Fold برازش شود. خط لوله این برنامه از "
                "Pipeline استفاده می‌کند تا یادگیری CSP داخل هر Fold انجام شود."
            ),
            "LOSO و معیارها": (
                "در Leave-One-Subject-Out (LOSO)، در هر دور تمام داده‌های یک آزمودنی برای "
                "آزمون کنار گذاشته می‌شود و مدل با آزمودنی‌های دیگر آموزش می‌بیند. این روش "
                "توان تعمیم به فرد دیده‌نشده را بهتر از تقسیم تصادفی Epochهای یک فرد می‌سنجد.",
                "Accuracy سهم پیش‌بینی‌های درست است؛ Balanced Accuracy میانگین Recall کلاس‌هاست؛ "
                "Precision کیفیت پیش‌بینی مثبت، Recall پوشش نمونه‌های واقعی و F1 میانگین "
                "هارمونیک Precision و Recall است."
            )
        }
        selected_lesson = st.selectbox("موضوع آموزشی را انتخاب کن", list(lessons.keys()))
        explanation, caution = lessons[selected_lesson]
        st.subheader(selected_lesson)
        st.write(explanation)
        st.info(caution)

        st.markdown("### راهنمای خواندن نمودارهای نرم‌افزار")
        with st.expander("۱. سیگنال EEG چندکاناله", expanded=True):
            st.write(
                "هر خط یک کانال است و محور افقی زمان را نشان می‌دهد. در نمودار فعلی دامنه هر "
                "کانال جداگانه نرمال شده و برای خوانایی با فاصله عمودی رسم شده است؛ بنابراین "
                "ارتفاع خطوط را برای مقایسه دامنه مطلق کانال‌ها استفاده نکن."
            )
            st.caption("به تغییر شکل موج، نویز ناگهانی، اشباع و تفاوت زمانی بین بخش‌ها توجه کن؛ برای قضاوت علمی، سیگنال خام و پردازش‌شده را جداگانه بررسی کن.")
        with st.expander("۲. نمودار PSD"):
            st.write(
                "قله‌های طیف نشان‌دهنده فرکانس‌هایی با توان بیشتر هستند. پهنای قله، ارتفاع آن و "
                "تغییرات بین کانال‌ها می‌توانند برای مقایسه مفید باشند؛ اما تفسیر به شرایط ثبت، "
                "مرجع‌گذاری، فیلتر و آرتیفکت‌ها وابسته است."
            )
        with st.expander("۳. نقشه Topomap"):
            st.write(
                "نقاط روی نقشه محل تقریبی الکترودها هستند. رنگ هر ناحیه از مقدار اندازه‌گیری‌شده "
                "در الکترودها و درون‌یابی بین آن‌ها حاصل می‌شود. نقشه را همراه با نوار رنگ و "
                "عنوان باند فرکانسی بخوان."
            )
        with st.expander("۴. Confusion Matrix"):
            st.write(
                "سطرها کلاس واقعی و ستون‌ها کلاس پیش‌بینی‌شده‌اند. خانه‌های قطر اصلی پیش‌بینی "
                "درست و خانه‌های خارج از قطر خطاها را نشان می‌دهند. در این پروژه کلاس‌ها T1/چپ "
                "و T2/راست هستند."
            )

        st.markdown("### واژه‌نامه سریع")
        glossary = pd.DataFrame([
            ["EDF", "قالب فایل رایج برای ذخیره سیگنال‌های زیستی"],
            ["Sampling rate", "تعداد نمونه‌های ثبت‌شده در هر ثانیه؛ واحد Hz"],
            ["Band-pass", "فیلتری که یک بازه فرکانسی را عبور می‌دهد"],
            ["Epoch", "قطعه زمانی سیگنال پیرامون یک رویداد"],
            ["PSD", "برآورد توزیع توان سیگنال بر حسب فرکانس"],
            ["CSP", "روش استخراج ویژگی فضایی برای تفکیک دو کلاس"],
            ["LDA", "طبقه‌بند خطی مبتنی بر تفکیک کلاس‌ها"],
            ["LOSO", "اعتبارسنجی با کنارگذاشتن یک آزمودنی در هر دور"],
        ], columns=["اصطلاح", "معنی"])
        st.dataframe(glossary, use_container_width=True, hide_index=True)

        st.markdown("### مسیر پیشنهادی برای شروع")
        st.markdown(
            "۱. ابتدا یک یا چند فایل EDF بارگذاری کن.  \n"
            "۲. نام آزمودنی و Run را کنترل کن.  \n"
            "۳. کانال‌های مشترک و تنظیمات فیلتر را انتخاب کن.  \n"
            "۴. در تب «سیگنال و طیف» موج و PSD را بررسی کن.  \n"
            "۵. در تب «Motor Imagery و مدل» Epochها و ارزیابی LOSO را اجرا کن.  \n"
            "۶. در تب «ارزیابی و گزارش» معیارها و Confusion Matrix را تفسیر کن."
        )
        st.warning("این آموزش برای یادگیری تحلیل پژوهشی است و جایگزین آموزش تخصصی EEG، کنترل کیفیت داده یا ارزیابی بالینی نیست.")

    with tabs[1]:
        st.subheader("سیگنال EEG چندکاناله")
        st.caption(f"نمونه نمایشی: {first['name']} | آزمودنی {first['subject']} | اجرا {first['run']}")
        start = st.slider("شروع نمایش (ثانیه)", 0.0, max(0.0, duration0 - plot_seconds), 0.0, 0.5)
        x0, x1 = int(start * fs0), min(raw0.n_times, int((start + plot_seconds) * fs0))
        data = raw0.get_data()[:, x0:x1] * 1e6
        times = np.arange(x0, x1) / fs0
        fig, ax = plt.subplots(figsize=(12, 4))
        for i, (ch, yv) in enumerate(zip(selected_channels, data)):
            scale = np.nanpercentile(np.abs(yv), 95) or 1
            ax.plot(times, yv / scale + i * 3, linewidth=.7, label=ch)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized amplitude + offset")
        ax.set_yticks(np.arange(len(selected_channels)) * 3)
        ax.set_yticklabels(selected_channels)
        ax.grid(alpha=.2)
        ax.legend(ncol=min(5, len(selected_channels)))
        plot_to_app(fig)
        st.caption("راهنمای تفسیر: محور افقی زمان بر حسب ثانیه و هر خط یک کانال است. برای خوانایی، دامنه هر کانال جداگانه نرمال شده؛ بنابراین ارتفاع خطوط، دامنه مطلق کانال‌ها را مقایسه نمی‌کند.")

        st.subheader("طیف توان فرکانسی")
        fig, ax = plt.subplots(figsize=(12, 3.5))
        for ch in selected_channels:
            sig = raw0.copy().pick([ch]).get_data()[0]
            f, p = welch(sig, fs=fs0, nperseg=min(2048, len(sig)))
            mask = (f >= low) & (f <= high)
            ax.plot(f[mask], 10 * np.log10(p[mask] + 1e-20), label=ch)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB/Hz)")
        ax.grid(alpha=.25)
        ax.legend()
        plot_to_app(fig)
        st.info("راهنمای PSD: قله‌های نمودار فرکانس‌هایی با توان بیشتر را نشان می‌دهند. محور افقی Hz و محور عمودی dB/Hz است. قله به‌تنهایی اثبات‌کننده یک فعالیت عصبی خاص نیست.")

    with tabs[2]:
        st.subheader("نقشه توپوگرافیک")
        st.write("این نقشه توزیع مکانی توان سیگنال را بر اساس موقعیت الکترودها نشان می‌دهد؛ رنگ‌ها به‌تنهایی به معنی فعال یا غیرفعال بودن یک ناحیه مغز نیستند.")
        topo = raw0.copy()
        topo.rename_channels(lambda name: name.strip().upper().rstrip("."))
        topo.set_montage("standard_1005", match_case=False, on_missing="ignore", verbose="ERROR")
        try:
            topo.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
            power, freqs = mne.time_frequency.psd_array_welch(
                topo.get_data(), sfreq=fs0, fmin=low, fmax=high,
                n_per_seg=min(1024, topo.n_times), verbose="ERROR")
            fig, ax = plt.subplots(figsize=(6, 5))
            mne.viz.plot_topomap(np.mean(power, axis=1), topo.info, axes=ax, show=False, contours=6)
            ax.set_title(f"Mean power: {low:g}–{high:g} Hz")
            plot_to_app(fig)
            st.caption("راهنمای Topomap: رنگ‌ها مقدار میانگین توان باند انتخابی را روی موقعیت الکترودها نشان می‌دهند. نواحی رنگی، تصویر مستقیم ساختار مغز نیستند.")
        except Exception as exc:
            st.warning(f"نقشه رسم نشد. ممکن است نام یا موقعیت کانال‌ها استاندارد نباشد. جزئیات: {exc}")

    with tabs[3]:
        st.subheader("ساخت Epoch و طبقه‌بندی")
        st.write(f"پنجره زمانی: {tmin:.1f} تا {tmax:.1f} ثانیه پس از رویداد | فیلتر: {low:g} تا {high:g} Hz")
        if subject_count < 2:
            st.warning("برای آزمون بین‌آزمودنی حداقل دو نفر لازم است؛ برای ارزیابی پژوهشی بهتر، ۱۰ نفر یا بیشتر جمع‌آوری کن.")
        epoch_parts, label_parts, subject_parts, epoch_summary, epoch_errors = [], [], [], [], []
        mi_runs = [r for r in runs if r["run"] in {"R04", "R08", "R12"}]
        excluded_runs = [r for r in runs if r["run"] not in {"R04", "R08", "R12"}]
        if excluded_runs:
            st.warning("برای نگاشت T1/T2 به تصور حرکت دست چپ/راست، فقط Runهای R04، R08 و R12 دیتاست EEGMMIDB وارد طبقه‌بندی می‌شوند. فایل‌های دیگر در این تحلیل کنار گذاشته شدند.")
        with st.spinner("در حال آماده‌سازی Epochها از Runهای واجد شرایط..."):
            for run in mi_runs:
                try:
                    ep, err = prepare_epochs(run["raw"], run["name"], selected_channels,
                                             target_sfreq, low, high, tmin, tmax)
                    if err:
                        epoch_errors.append(err)
                        continue
                    yy = ep.events[:, -1]
                    xx = ep.get_data(copy=True)
                    epoch_parts.append(xx)
                    label_parts.extend(yy.tolist())
                    subject_parts.extend([run["subject"]] * len(yy))
                    epoch_summary.append({"آزمودنی": run["subject"], "فایل": run["name"],
                                          "تعداد Epoch": len(yy), "T1 / چپ": int(np.sum(yy == 1)),
                                          "T2 / راست": int(np.sum(yy == 2))})
                except Exception as exc:
                    epoch_errors.append(f"{run['name']}: {exc}")
        if epoch_summary:
            st.dataframe(pd.DataFrame(epoch_summary), use_container_width=True, hide_index=True)
            X = np.concatenate(epoch_parts, axis=0)
            y = np.asarray(label_parts, dtype=int)
            groups = np.asarray(subject_parts)
            st.metric("کل Epochهای قابل استفاده", len(y))
            st.caption("هر Epoch یک قطعه زمانی EEG پیرامون یک رویداد T1 یا T2 است. جدول بالا تعداد قطعه‌های هر آزمودنی و توزیع دو کلاس را نشان می‌دهد.")
            if len(np.unique(y)) < 2:
                st.error("برای یادگیری تفکیک چپ و راست، هر دو کلاس T1 و T2 لازم‌اند.")
            elif len(np.unique(groups)) < 2:
                st.error("کمتر از دو آزمودنی دارای Epoch معتبر است؛ ارزیابی بین‌آزمودنی ممکن نیست.")
            elif len(selected_channels) < 2:
                st.error("CSP حداقل به دو کانال نیاز دارد.")
            else:
                st.subheader("ارزیابی Leave-One-Subject-Out")
                st.markdown("در هر دور، تمام فایل‌های یک آزمودنی کنار گذاشته می‌شود. مدل فقط با افراد دیگر آموزش می‌بیند و سپس روی فرد کنارگذاشته‌شده آزمون می‌شود.")
                if st.button("اجرای ارزیابی بین‌آزمودنی", type="primary", use_container_width=True):
                    n_comp = min(4, len(selected_channels))
                    pipeline = Pipeline([
                        ("csp", CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)),
                        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
                    ])
                    logo = LeaveOneGroupOut()
                    y_true, y_pred, y_subjects, fold_rows, skipped = [], [], [], [], []
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        for train_idx, test_idx in logo.split(X, y, groups):
                            test_subject = str(np.unique(groups[test_idx])[0])
                            if len(np.unique(y[train_idx])) < 2:
                                skipped.append(f"{test_subject}: داده آموزشی هر دو کلاس را ندارد.")
                                continue
                            if len(np.unique(y[test_idx])) < 2:
                                skipped.append(f"{test_subject}: داده آزمون هر دو کلاس را ندارد.")
                                continue
                            pipeline.fit(X[train_idx], y[train_idx])
                            pred = pipeline.predict(X[test_idx])
                            y_true.extend(y[test_idx].tolist())
                            y_pred.extend(pred.tolist())
                            y_subjects.extend([test_subject] * len(test_idx))
                            fold_rows.append({"آزمودنی آزمون": test_subject,
                                              "تعداد Epoch آزمون": len(test_idx),
                                              "Accuracy": accuracy_score(y[test_idx], pred),
                                              "Balanced accuracy": balanced_accuracy_score(y[test_idx], pred),
                                              "Precision macro": precision_score(y[test_idx], pred, average="macro", zero_division=0),
                                              "Recall macro": recall_score(y[test_idx], pred, average="macro", zero_division=0),
                                              "F1 macro": f1_score(y[test_idx], pred, average="macro", zero_division=0)})
                    if y_true:
                        result = {"y_true": y_true, "y_pred": y_pred, "y_subjects": y_subjects, "folds": fold_rows,
                                  "skipped": skipped, "subjects": sorted(np.unique(groups).tolist()),
                                  "n_channels": len(selected_channels), "channels": selected_channels,
                                  "signature": analysis_signature}
                        st.session_state["nt_cv_results"] = result
                        st.success("ارزیابی آزمودنی‌محور انجام شد. هیچ Epoch از آزمودنی آزمون در آموزش همان دور استفاده نشده است.")
                        st.rerun()
                    else:
                        st.error("هیچ Fold معتبری اجرا نشد. بررسی کن هر آزمودنی هر دو کلاس T1 و T2 داشته باشد و چند آزمودنی در داده باقی مانده باشند.")
                for msg in skipped if 'skipped' in locals() else []:
                    st.caption(msg)
        else:
            st.warning("Epoch معتبری ساخته نشد. نام رویدادها، Runهای انتخاب‌شده و پنجره زمانی را بررسی کن.")
        for msg in epoch_errors:
            st.caption(msg)

    with tabs[4]:
        st.subheader("نتایج و گزارش علمی")
        cv = st.session_state.get("nt_cv_results")
        if cv and cv.get("signature") == analysis_signature:
            yt, yp = np.asarray(cv["y_true"]), np.asarray(cv["y_pred"])
            a, b, c, d, e = st.columns(5)
            a.metric("Accuracy", f"{accuracy_score(yt, yp):.3f}")
            b.metric("Balanced Acc.", f"{balanced_accuracy_score(yt, yp):.3f}")
            c.metric("Precision", f"{precision_score(yt, yp, average='macro', zero_division=0):.3f}")
            d.metric("Recall", f"{recall_score(yt, yp, average='macro', zero_division=0):.3f}")
            e.metric("F1 macro", f"{f1_score(yt, yp, average='macro', zero_division=0):.3f}")
            cm = confusion_matrix(yt, yp, labels=[1, 2])
            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(cm)
            ax.set_xticks([0, 1], ["پیش‌بینی چپ", "پیش‌بینی راست"])
            ax.set_yticks([0, 1], ["واقعی چپ", "واقعی راست"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center")
            ax.set_title("Confusion Matrix")
            fig.colorbar(im, ax=ax)
            plot_to_app(fig)
            st.subheader("عملکرد برای هر آزمودنیِ آزمون")
            fold_df = pd.DataFrame(cv["folds"])
            st.dataframe(fold_df.round(3), use_container_width=True, hide_index=True)
            st.metric("میانگین Balanced Accuracy بین آزمودنی‌ها", f"{fold_df['Balanced accuracy'].mean():.3f}")
            st.caption("معیارهای کلی بالا بر اساس تمام Epochهای آزمون محاسبه شده‌اند؛ میانگین آزمودنی‌محور در اینجا به هر فرد وزن برابر می‌دهد.")
            if cv["skipped"]:
                st.warning("بعضی آزمودنی‌ها به دلیل نداشتن هر دو کلاس در آموزش یا آزمون کنار گذاشته شدند:")
                for msg in cv["skipped"]:
                    st.write(f"- {msg}")
            report = classification_report(yt, yp, labels=[1, 2], target_names=["T1 / Left", "T2 / Right"], zero_division=0, output_dict=True)
            st.subheader("گزارش طبقه‌بندی")
            st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
            pred_df = pd.DataFrame({"subject": cv["y_subjects"], "true_label": yt, "predicted_label": yp})
            st.download_button("دریافت پیش‌بینی‌ها CSV", pred_df.to_csv(index=False).encode("utf-8"),
                               file_name="neurotrace_subjectwise_predictions.csv", mime="text/csv")
            st.download_button("دریافت عملکرد آزمودنی‌ها CSV", pd.DataFrame(cv["folds"]).to_csv(index=False).encode("utf-8-sig"),
                               file_name="neurotrace_subjectwise_scores.csv", mime="text/csv")
            st.download_button("دریافت خلاصه Epochها CSV", pd.DataFrame(epoch_summary).to_csv(index=False).encode("utf-8-sig"),
                               file_name="neurotrace_epoch_summary.csv", mime="text/csv")
        else:
            st.info("ابتدا در تب «Motor Imagery و مدل» ارزیابی بین‌آزمودنی را اجرا کن.")
        with st.expander("روش‌شناسی و پارامترهای تحلیل", expanded=False):
            st.markdown("""
**داده و برچسب‌ها**
- ورودی: فایل‌های EDF دیتاست EEG Motor Movement/Imagery Database (EEGMMIDB).
- برای تحلیل Motor Imagery، Runهای R04، R08 و R12 پذیرفته می‌شوند.
- در این Runها، T1 به کلاس تصور حرکت مشت چپ و T2 به کلاس تصور حرکت مشت راست نگاشت می‌شود.

**پیش‌پردازش و مدل**
- کانال‌های EEG مشترک بین فایل‌های انتخاب‌شده به‌عنوان ورودی استفاده می‌شوند.
- در صورت اختلاف نرخ نمونه‌برداری، فایل‌ها به کمترین نرخ مشترک بازنمونه‌برداری می‌شوند.
- فیلتر باندگذر و برش Epoch با پارامترهای ثبت‌شده در پنل تنظیمات انجام می‌شود.
- خط لوله طبقه‌بندی: Common Spatial Patterns (CSP) و Linear Discriminant Analysis (LDA).

**طرح ارزیابی**
- اعتبارسنجی Leave-One-Subject-Out (LOSO)؛ تمام فایل‌ها و Epochهای آزمودنی آزمون از آموزش همان Fold حذف می‌شوند.
- نتایج تجمیعی Epochمحور و میانگین معیارهای آزمودنی‌محور جداگانه گزارش می‌شوند.
- تعداد کم آزمودنی‌ها، کیفیت ثبت، عدم توازن کلاس‌ها و تفاوت بین افراد بر تفسیر نتایج اثر می‌گذارند.

**دامنه کاربرد**
این پیاده‌سازی یک خط لوله پژوهشی است و اعتبار بالینی یا کاربرد تشخیصی آن ارزیابی نشده است.
""")

