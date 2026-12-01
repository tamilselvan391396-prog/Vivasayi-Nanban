# 🌿 விவசாயி நண்பன் — AI Plant Disease Assistant

A bilingual (Tamil + English) Streamlit app that classifies plant leaf photos with a pretrained Hugging Face image-classification model and provides cautious integrated-pest-management guidance, Tamil traditional-knowledge notes, and location-based weather.

## Features
- Pretrained MobileNetV2 plant disease classifier (top 3 predictions + confidence)
- Tamil and English interface text
- General disease-management suggestions and traditional-knowledge context
- Town/district lookup, current weather and daily forecast via Open-Meteo
- Responsive, attractive Streamlit UI
- No account or database required; uploaded image is not saved by this app

## Model
`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification` on Hugging Face.

The model downloads its weights on first run, so the first launch needs internet access. Model predictions are indicative and may not generalize to every crop, camera, region, or field condition. Verify with a local agricultural expert/KVK before treatment.

## Run locally
Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Publish on GitHub
1. Create a new public repository on GitHub, e.g. `vivasayi-nanban-plant-health`.
2. Extract this ZIP and open a terminal in the extracted folder.
3. Run:

```bash
git init
git add .
git commit -m "Initial plant disease assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/vivasayi-nanban-plant-health.git
git push -u origin main
```

## Deploy as a web app
1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Choose **New app**, select your GitHub repository, branch `main`, and file `app.py`.
3. Deploy. The app will install dependencies from `requirements.txt`.

This is a web app that works on mobile browsers. To package it as a native Android APK, use a separate wrapper such as a Trusted Web Activity after deploying the web app; this repository does not claim to build an APK.

## Weather and location
The user enters a town/district. Geocoding and weather are provided by the free Open-Meteo APIs. No precise GPS permission is requested.

## Safety and limitations
- This is an educational prototype, not a medical/agricultural diagnostic service.
- A leaf photo alone cannot reliably distinguish all diseases, nutrient deficiencies, pests, or environmental damage.
- Do not apply pesticides or homemade mixtures based only on an AI label. Confirm crop, disease, product registration, label dose, PPE, and pre-harvest interval with the local agriculture department/KVK.
- Traditional practices are described as cultural/agricultural context, not proven cures. Neem-based products may help manage some pests but are not a universal treatment for plant diseases.
- Always follow local laws and product labels.

## License
MIT — see `LICENSE`.
