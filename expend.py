import streamlit as st
import pandas as pd, matplotlib.pyplot as plt
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from PIL import Image
import time

# Chargement du modèle .pkl
with open("regr.pkl", "rb") as file:
    model = pickle.load(file)
regressor, sc, features = model["svr"], model["sc"], model["features"]
y_test,y_pred  = model["y_test"], model["y_pred"]
R2, mae, mse = model["R2"], model["mae"], model["mse"]

# Titre et mise en page
st.set_page_config(page_title="Prédicteur de dépenses", page_icon="💳", layout="centered")
st.sidebar.title("💳 Prédiction des Dépenses par Carte de Crédit")

page = st.sidebar.radio("Navigation", ["🔮 Prédiction", "📈 Graphiques", "📊 Performances"])
if page == "🔮 Prédiction":
    st.title("🔮 Prédiction des dépenses mensuelles")
    st.caption("Renseigner les informations pour obtenir une prédiction.")
    col1, col2 = st.columns(2)

    with col1:
        reports    = st.number_input("Nombre de rapports négatifs", min_value=0, max_value=20, value=0)
        age        = st.number_input("Âge (en années)", min_value=18.00, max_value=100.00, value=35.00, step=1.00)
        income     = st.number_input("Revenu annuel (en milliers $)", min_value=0.0, max_value=200.0, value=4.0, step=0.1)
        owner      = st.selectbox("Propriétaire immobilier ?", options=["Non", "Oui"])
        selfemp    = st.selectbox("Travailleur indépendant ?", options=["Non", "Oui"])
        share      = st.number_input("Part de la dette", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    with col2:
        dependents  = st.number_input("Nombre de personnes à charge", min_value=0, max_value=10, value=1)
        months      = st.number_input("Ancienneté à l'adresse actuelle (mois)", min_value=0, max_value=600, value=48)
        majorcards  = st.number_input("Nombre de cartes principales détenues", min_value=0, max_value=10, value=1)
        active      = st.number_input("Nombre de comptes actifs", min_value=0, max_value=50, value=7)
        card        = st.selectbox("Carte de crédit accordée ?", options=["Non", "Oui"])
        
        owner_val   = 1 if owner =="Oui" else 0
        selfemp_val = 1 if selfemp =="Oui" else 0
        card_val    = 1 if card =="Oui" else 0
        
    # Prédiction
    if st.button("🚀 Prédire les dépenses",use_container_width=True):
        if card == "Non":
            st.warning("⚠️ Carte de crédit refusée, les dépenses prédites seront de 0 $.")  
        else:
            with st.spinner("Calcul en cours..."):
                row = pd.DataFrame([{"card": card_val, "reports": reports, "age": age,"income": income, "share": share, "owner": int("Oui" in owner),"selfemp": int("Oui" in selfemp), "dependents": dependents,"months": months, "majorcards": majorcards, "active": active}])
                row_scaled = sc.transform(row[features])
                prediction = regressor.predict(row_scaled)[0]
                prediction = max(prediction, 0)  # Post-condition métier : dépenses forcées à 0 si négatif
            time.sleep(1)  # Simuler un délai de calcul
            st.success("✅ Prédiction terminée !")
            st.markdown(f"### 💵 Dépenses prédites : **${prediction.item():,.2f}**")
            st.balloons()
elif page == "📈 Graphiques":
    st.title("📈 Visualisations du modèle SVR")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Réelles vs Prédites") 
        fig, ax = plt.subplots()
        ax.scatter(y_test, y_pred, alpha=0.4, color="steelblue", s=18)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
        ax.set(xlabel="Réelles", ylabel="Prédites", title="Réelles vs Prédites")
        st.pyplot(fig)
           
    st.subheader("Distribution réelles vs prédites")
    fig2, ax1= plt.subplots(figsize=(10, 5))
    ax1.hist(y_test, bins=35, color="green", edgecolor="white", alpha=0.7, label="Réelles")
    ax1.hist(y_pred, bins=35, color="tomato",   edgecolor="white", alpha=0.7, label="Prédites")
    ax1.legend(); ax1.set(xlabel="Expenditure ($)", ylabel="Fréquence")
    st.pyplot(fig2)
elif page == "📊 Performances":
    st.title("📊 Performances du modèle SVR")
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{R2:.4f}")
    c2.metric("MAE", f"{mae:.2f}")
    c3.metric("MSE", f"{mse:.2f}")
    st.divider()
    st.success("✅ Bon modèle" if R2 > 0.7 else "⚠️ Modèle acceptable" if R2 > 0.5 else "❌ Modèle faible")