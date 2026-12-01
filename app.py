import streamlit as st
from PIL import Image
import requests
from transformers import pipeline
import torch
from datetime import datetime

st.set_page_config(page_title="விவசாயி நண்பன் | Plant Health AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+Tamil:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans','Noto Sans Tamil',sans-serif;}
.stApp {background:linear-gradient(135deg,#f4fbf4 0%,#edf7ef 50%,#f8fbf5 100%);}
.hero {padding:2rem 2.2rem;border-radius:24px;background:linear-gradient(115deg,#123d2b,#24734a);color:white;margin-bottom:1rem;box-shadow:0 12px 35px #153d2b22}
.hero h1 {font-size:2.2rem;margin:0;font-weight:800}.hero p{opacity:.9;margin:.5rem 0 0}
.pill {display:inline-block;padding:5px 12px;border-radius:30px;background:#dff4e4;color:#155b35;font-weight:700;font-size:.8rem}
.panel {background:white;padding:1.1rem 1.3rem;border-radius:18px;border:1px solid #e2eee3;box-shadow:0 5px 18px #173c2510;margin-bottom:1rem}
.metric {font-size:1.7rem;font-weight:800;color:#17643a}
.small {color:#62756a;font-size:.88rem}
.tamil {font-family:'Noto Sans Tamil',sans-serif}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)

st.markdown("""<div class="hero">
<div class="pill">AI • FARMING • TAMIL</div>
<h1>🌿 விவசாயி நண்பன்</h1>
<p>உங்கள் பயிரின் ஆரோக்கியத்தை அறியுங்கள் · Understand your crop, protect your harvest</p>
</div>""", unsafe_allow_html=True)

MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

@st.cache_resource(show_spinner="Plant disease AI model is loading…")
def load_model():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("image-classification", model=MODEL_ID, device=device)

def get_location_weather(place):
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": place, "count": 1, "language": "en", "format": "json"}, timeout=15)
    geo.raise_for_status()
    results = geo.json().get("results", [])
    if not results:
        return None, "Location not found. Try a nearby town or district."
    loc = results[0]
    weather = requests.get("https://api.open-meteo.com/v1/forecast",
        params={"latitude":loc["latitude"],"longitude":loc["longitude"],
                "current":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "daily":"temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone":"auto"}, timeout=15)
    weather.raise_for_status()
    return (loc, weather.json()), None

def advice(label):
    s = label.lower()
    if "healthy" in s:
        return ("Healthy / ஆரோக்கியமான இலை", "தற்போது நோய் அறிகுறி தென்படவில்லை. வழக்கமான கண்காணிப்பைத் தொடரவும்.",
        "நீர்ப்பாசனத்தை சமநிலையாக வைத்தல், வயல் சுத்தம், சரியான இடைவெளி, ஆரோக்கியமான விதை/நாற்று ஆகியவற்றைத் தொடரவும்.",
        "தமிழ் பாரம்பரிய அறிவுரை: வேப்பமர இலை/விதை சார்ந்த பூச்சி மேலாண்மை முறைகள் உள்ளூர் வேளாண் அலுவலரின் வழிகாட்டுதலுடன் மட்டுமே பயன்படுத்தவும். நோய் இல்லை என்பதற்காக தேவையற்ற தெளிப்பைத் தவிர்க்கவும்.")
    if any(x in s for x in ["bacterial", "spot"]):
        return ("பாக்டீரியா இலைப்புள்ளி இருக்கலாம்", "புள்ளிகள் நீர் நனைந்தது போலத் தோன்றி பின்னர் பழுப்பு/கருமையாக மாறலாம்.",
        "பாதிக்கப்பட்ட இலைகளை அகற்றி வயலுக்கு வெளியே பாதுகாப்பாக அழிக்கவும்; இலை ஈரமாக நீண்ட நேரம் இருப்பதைத் தவிர்க்கவும்; மேலிருந்து நீர் தெளிப்பதை குறைக்கவும். பயிர்-குறிப்பிட்ட பதிவு செய்யப்பட்ட மருந்தை உள்ளூர் வேளாண் அலுவலரிடம் உறுதி செய்த பிறகே பயன்படுத்தவும்.",
        "தமிழ் பாரம்பரிய நடைமுறை: வேப்பம் சார்ந்த தயாரிப்புகள் சில பூச்சிகளுக்கு பயன்படலாம்; பாக்டீரியா நோயை குணப்படுத்தும் என உறுதி இல்லை. சாம்பல், பால், எண்ணெய் அல்லது வீட்டுக் கலவைகளை இலைகளில் தெளிப்பது சேதம்/பயிர் எரிச்சலை ஏற்படுத்தலாம்.")
    if any(x in s for x in ["mildew", "rust", "blight", "mold", "fung"]):
        return ("பூஞ்சை நோய் இருக்கலாம்", "பூஞ்சை நோய்களில் இலைப்புள்ளி, தூள் போன்ற படலம், துரு நிறத் துகள்கள் அல்லது கருகல் காணப்படலாம்.",
        "பாதிக்கப்பட்ட பகுதிகளை அகற்றி, கருவிகளை சுத்தம் செய்யவும்; காற்றோட்டம் மேம்படுத்தவும்; இலைகள் நீண்ட நேரம் ஈரமாக இருக்காமல் பார்த்துக்கொள்ளவும். சரியான பூஞ்சைக் கொல்லியைத் தேர்வு செய்ய பயிர், நோய் மற்றும் உள்ளூர் பரிந்துரையை உறுதி செய்யவும்.",
        "தமிழ் பாரம்பரிய அறிவுரை: வேப்பம் சார்ந்த முறைகள் சில பூச்சி அழுத்தத்தைக் குறைக்க உதவலாம்; பூஞ்சை நோய்க்கான நிரூபிக்கப்பட்ட சிகிச்சைக்கு மாற்றாகாது. புளித்த/கலந்த வீட்டுக் கரைசல்களைப் பயன்படுத்த வேண்டாம்.")
    return ("மேலும் உறுதிப்படுத்த வேண்டிய அறிகுறி", "AI வகைப்பாடு ஒரு சாத்தியமான நோயைக் காட்டுகிறது; படம் மட்டும் வைத்து உறுதி செய்ய முடியாது.",
    "பயிரின் பெயர், வயது, அறிகுறி தொடங்கிய நாள், வயலின் பரவல் ஆகியவற்றைக் கொண்டு அருகிலுள்ள வேளாண் விரிவாக்க மையம்/KVK-யிடம் உறுதி செய்யவும். அதுவரை பாதிக்கப்பட்ட செடிகளை தனியாகக் கண்காணித்து, வயல் சுத்தம் மற்றும் சரியான நீர்ப்பாசனத்தைப் பின்பற்றவும்.",
    "தமிழ் பாரம்பரிய அறிவுரை: வேப்பம் சார்ந்த தயாரிப்புகள் சில பூச்சிகளுக்கு உதவலாம்; குறிப்பிட்ட நோய்க்கான மருந்தாகக் கருத வேண்டாம். எந்த பாரம்பரியக் கலவையையும் பெரிய அளவில் பயன்படுத்தும் முன் வேளாண் நிபுணரிடம் ஆலோசிக்கவும்.")

left, right = st.columns([1.05, .95], gap="large")
with left:
    st.markdown("### 📷 இலைப் படத்தை ஆய்வு செய்யுங்கள்")
    upload = st.file_uploader("தெளிவான இலைப் புகைப்படத்தை பதிவேற்றவும்", type=["jpg","jpeg","png","webp"])
    if upload:
        image = Image.open(upload).convert("RGB")
        st.image(image, caption="பதிவேற்றிய பயிர் படம்", use_container_width=True)
        st.caption("குறிப்பு: முழு இலை, இயற்கை வெளிச்சம், தெளிவான focus ஆகியவை சிறந்த முடிவுக்கு உதவும்.")
        if st.button("🔍 நோயைக் கண்டறி / Analyse leaf", type="primary", use_container_width=True):
            try:
                with st.spinner("AI படம் ஆய்வு செய்கிறது…"):
                    preds = load_model()(image, top_k=3)
                st.session_state["preds"] = preds
            except Exception as e:
                st.error("மாதிரியை ஏற்ற முடியவில்லை. இணைய இணைப்பைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்.")
                st.caption(str(e)[:250])

with right:
    st.markdown("### 📍 இடம் & வானிலை")
    place = st.text_input("உங்கள் ஊர் / மாவட்டம்", value="Coimbatore, Tamil Nadu")
    if st.button("வானிலையைப் பெறு / Get weather", use_container_width=True):
        try:
            data, err = get_location_weather(place)
            if err: st.warning(err)
            else: st.session_state["weather"] = data
        except Exception:
            st.error("வானிலை சேவையை இப்போது அணுக முடியவில்லை. பின்னர் முயற்சிக்கவும்.")

    if "weather" in st.session_state:
        loc, w = st.session_state["weather"]
        c = w["current"]; d = w["daily"]
        st.markdown(f"""<div class="panel"><div class="small">📌 {loc['name']}, {loc.get('admin1','')}, {loc.get('country','')}</div>
        <div class="metric">☀️ {c['temperature_2m']}°C</div>
        <b>ஈரப்பதம் / Humidity:</b> {c['relative_humidity_2m']}%<br>
        <b>மழைப்பொழிவு / Rain:</b> {c['precipitation']} mm<br>
        <b>காற்று / Wind:</b> {c['wind_speed_10m']} km/h<br>
        <b>இன்றைய அதிக/குறைந்த வெப்பநிலை:</b> {d['temperature_2m_max'][0]}° / {d['temperature_2m_min'][0]}°C<br>
        <b>மழை வாய்ப்பு:</b> {d['precipitation_probability_max'][0]}%</div>""", unsafe_allow_html=True)
        st.caption("வானிலைத் தரவு Open-Meteo-இலிருந்து. இது பொதுவான முன்னறிவிப்பு; வயல்-நிலை அளவீடு அல்ல.")

if "preds" in st.session_state:
    st.divider()
    st.markdown("## 🧪 AI நோய் அறிக்கை / AI diagnosis")
    preds = st.session_state["preds"]
    best = preds[0]
    name, symptoms, remedy, tamil = advice(best["label"])
    a,b = st.columns([1,1])
    with a:
        st.markdown(f"""<div class="panel"><div class="small">முதன்மை AI கணிப்பு / Top prediction</div>
        <div class="metric">{best['label'].replace('___',' — ').replace('_',' ')}</div>
        <b>மாதிரி நம்பிக்கை மதிப்பு:</b> {best['score']*100:.1f}%</div>""", unsafe_allow_html=True)
        st.warning("AI முடிவு ஆரம்பக் குறிப்பு மட்டுமே; இது உறுதியான ஆய்வக நோயறிதல் அல்ல.")
    with b:
        st.markdown("**மற்ற சாத்தியமான கணிப்புகள்**")
        for p in preds[1:]:
            st.write(f"• {p['label'].replace('___',' — ').replace('_',' ')} — {p['score']*100:.1f}%")
    st.markdown(f"""<div class="panel"><h3>🌱 {name}</h3><b>அறிகுறிகள்</b><p>{symptoms}</p>
    <b>பரிந்துரைக்கப்படும் ஒருங்கிணைந்த மேலாண்மை</b><p>{remedy}</p>
    <b>🌿 தமிழ் பாரம்பரிய அறிவு</b><p>{tamil}</p></div>""", unsafe_allow_html=True)
    st.info("மருந்தின் பெயர்/அளவு/காத்திருப்பு காலம் பயிர் மற்றும் நோயைப் பொறுத்து மாறும். லேபிள், மாநில வேளாண் துறை அல்லது KVK பரிந்துரையைப் பின்பற்றுங்கள். அறுவடைக்கு முன் பாதுகாப்புக் காலத்தை மதிக்கவும்.")

with st.expander("✨ கூடுதல் அம்சங்கள் & பயன்பாட்டு குறிப்புகள்"):
    st.markdown("""
    - **பயிர் பராமரிப்பு பதிவு:** ஆய்வு தேதி, படம், AI முடிவை உங்கள் சாதனத்தில் தனியாகச் சேமித்துக் கொள்ளுங்கள்.
    - **முன்கூட்டிய கண்காணிப்பு:** ஈரப்பதம்/மழை அதிகரிக்கும் நாட்களில் வயலை அடிக்கடி பார்வையிடுங்கள்.
    - **நிபுணர் உறுதிப்படுத்தல்:** அருகிலுள்ள KVK அல்லது வேளாண் விரிவாக்க அலுவலரிடம் சந்தேகமான மாதிரியை காட்டுங்கள்.
    - **தரவு தனியுரிமை:** இந்த டெமோவில் படம் நிரந்தரமாகச் சேமிக்கப்படாது; AI மாதிரி இயக்கும்போது Hugging Face-இலிருந்து மாதிரி கோப்புகள் பதிவிறங்கும்.
    """)
st.markdown("---")
st.markdown("<div class='small' style='text-align:center'>🌾 விவசாயி நண்பன் · Educational decision-support prototype · Not a substitute for an agronomist</div>", unsafe_allow_html=True)
