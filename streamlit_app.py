import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Zones satellites", page_icon="🛰️")
st.title("🛰️ Classification d'images satellites")

uploaded = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png", "bmp", "gif"])

if uploaded is not None:
    st.image(uploaded.getvalue(), caption=uploaded.name, width=300)

    if st.button("Prédire", type="primary"):
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        try:
            with st.spinner("Prédiction en cours..."):
                response = requests.post(f"{API_URL}/predict", files=files, timeout=60)
        except requests.ConnectionError:
            st.error("API injoignable. Lancez d'abord main_api.")
        except requests.Timeout:
            st.error("L'API met trop de temps à répondre.")
        else:
            if response.ok:
                result = response.json()
                col1, col2 = st.columns(2)
                col1.metric("Classe prédite", result["label"])
                col2.metric("Confiance", f"{result['confidence']:.1%}")
                if result["is_uncertain"]:
                    st.warning("Prédiction incertaine (confiance sous le seuil).")
            else:
                st.error(f"Erreur {response.status_code} : {response.text}")