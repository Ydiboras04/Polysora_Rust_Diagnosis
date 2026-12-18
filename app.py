"""Part 4 - Streamlit web app: diagnosis of Polysora rust on maize leaves.

    streamlit run app.py

1. Upload a leaf photo -> Part 1 features -> prediction of the saved model.
2. Gallery of the previously analysed photos (stored in uploads/).
"""
import pickle
from pathlib import Path

import streamlit as st

from diagnosis import (UPLOAD_DIR, clear_history, decode_image, diagnose,
                       load_history, rust_overlay, save_to_history)

MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"
GALLERY_COLS = 4

st.set_page_config(page_title="Diagnostic Rouille du Maïs", page_icon="🌽",
                   layout="wide")


@st.cache_resource
def load_model(path=MODEL_PATH):
    """Load once the model bundle saved by train_models.py."""
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Sidebar: model information and alert threshold
# --------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(f"Modèle introuvable ({MODEL_PATH.name}). Lancez d'abord "
             "`python train_models.py`.")
    st.stop()
bundle = load_model()

with st.sidebar:
    st.header("Modèle")
    st.write(f"**{bundle['name']}**")
    m = bundle["test_metrics"]
    st.caption(f"Jeu de test : accuracy {m['accuracy']:.1%} · "
               f"précision {m['precision']:.1%} · rappel {m['recall']:.1%}")
    threshold = st.slider(
        "Seuil d'alerte P(malade)", 0.1, 0.9, 0.5, 0.05,
        help="Plus le seuil est bas, moins on rate de feuilles malades "
             "(rappel ↑), mais plus on traite de feuilles saines pour rien.")
    st.divider()
    if st.button("🗑️ Vider l'historique", width="stretch"):
        clear_history()
        st.rerun()

st.title("🌽 Diagnostic de la Rouille Polysora")
st.write("Téléversez la photo d'une feuille de maïs : l'application mesure la "
         "rouille, la rugosité et la densité de pustules, puis prédit si la "
         "feuille est **saine** ou **malade**.")

tab_diag, tab_gallery = st.tabs(["🔍 Diagnostic", "🖼️ Historique"])

# --------------------------------------------------------------------------
# 1. Upload and real-time prediction
# --------------------------------------------------------------------------
with tab_diag:
    uploaded = st.file_uploader("Photo de la feuille",
                                type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        data = uploaded.getvalue()
        img = decode_image(data)
        if img is None:
            st.error("Image illisible : choisissez un fichier .png, .jpg ou .jpeg valide.")
        else:
            result = diagnose(img, bundle, threshold)
            save_to_history(data, uploaded.name, result)

            col_img, col_res = st.columns([1, 1], gap="large")
            with col_img:
                st.image(data, caption=uploaded.name, width="stretch")
                with st.expander("Voir les zones de rouille détectées"):
                    st.image(rust_overlay(img), width="stretch",
                             caption="Pixels « rouille » (masque HSV) en rouge")

            with col_res:
                st.subheader("Résultat")
                if result["malade"]:
                    st.error("### ⚠️ ATTENTION : Feuille Malade (Rouille détectée)\n"
                             "Isoler la zone et prévoir un traitement fongicide.")
                else:
                    st.success("### ✅ Feuille Saine\nAucun traitement nécessaire.")
                st.progress(result["proba"],
                            text=f"Probabilité de maladie : {result['proba']:.0%} "
                                 f"(seuil {threshold:.0%})")

                f = result["features"]
                c1, c2, c3 = st.columns(3)
                c1.metric("pct_rouille", f"{f['pct_rouille']:.1%}",
                          help="Part des pixels de la feuille de teinte rouille (HSV)")
                c2.metric("rugosite", f"{f['rugosite']:.1f}",
                          help="Intensité moyenne des gradients de Sobel")
                c3.metric("densite_pustules", f"{f['densite_pustules']:.2f}",
                          help="Nombre de pustules pour 1000 pixels de feuille")

# --------------------------------------------------------------------------
# 2. Gallery of previous detections
# --------------------------------------------------------------------------
with tab_gallery:
    history = load_history()
    if not history:
        st.info("Aucune image analysée pour le moment.")
    else:
        n_sick = sum(e["malade"] for e in history)
        st.write(f"**{len(history)}** feuille(s) analysée(s) : "
                 f"**{n_sick}** malade(s), **{len(history) - n_sick}** saine(s).")
        # Thumbnails in rows of GALLERY_COLS columns, newest first
        for start in range(0, len(history), GALLERY_COLS):
            cols = st.columns(GALLERY_COLS)
            for col, entry in zip(cols, history[start:start + GALLERY_COLS]):
                with col:
                    st.image(str(UPLOAD_DIR / entry["file"]), width="stretch")
                    if entry["malade"]:
                        st.markdown(":red[**⚠️ Malade**]")
                    else:
                        st.markdown(":green[**✅ Saine**]")
                    st.caption(f"{entry['original_name']} · {entry['date']} · "
                               f"P(malade) {entry['proba']:.0%}")
