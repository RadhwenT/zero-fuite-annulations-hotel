# app.py · Annulations de réservations d'hôtel · équipe Zéro Fuite (IIT Sfax, ML 2026-2027)
# Lancer en local : streamlit run app.py
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Risque d'annulation", page_icon="🏨")


# 1. Charger le Pipeline (préparation + modèle) une seule fois
@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")


modele = charger_modele()

# 2. Titre et explication
st.title("🏨 Cette réservation va-t-elle être annulée ?")
st.write("Renseignez la réservation telle qu'elle est connue **au moment où elle est faite**, puis cliquez sur "
         "**Estimer**. Le modèle (régression logistique, données de deux hôtels portugais) donne la probabilité "
         "d'annulation, pour aider à décider combien de chambres surréserver.")

MOIS = ["January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December"]
SEGMENTS = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"]
CLIENTS = ["Transient", "Transient-Party", "Contract", "Group"]

# 3. Le formulaire : une saisie par colonne utilisée par le modèle
col1, col2 = st.columns(2)
with col1:
    hotel = st.selectbox("Hôtel", ["City Hotel", "Resort Hotel"])
    lead_time = st.number_input("Jours entre la réservation et l'arrivée", min_value=0, max_value=740, value=60)
    mois = st.selectbox("Mois d'arrivée", MOIS)
    nuits_we = st.number_input("Nuits de week-end", min_value=0, max_value=20, value=1)
    nuits_semaine = st.number_input("Nuits en semaine", min_value=0, max_value=50, value=2)
    adultes = st.number_input("Adultes", min_value=0, max_value=10, value=2)
    enfants = st.number_input("Enfants (bébés compris)", min_value=0, max_value=10, value=0)
with col2:
    adr = st.number_input("Prix moyen par nuit (€)", min_value=0.0, max_value=1000.0, value=100.0, step=5.0)
    segment = st.selectbox("Canal de réservation", SEGMENTS)
    type_client = st.selectbox("Type de client", CLIENTS)
    annulations_passees = st.number_input("Annulations passées du client", min_value=0, max_value=30, value=0)
    demandes = st.slider("Demandes spéciales", min_value=0, max_value=5, value=0)
    parking = st.slider("Places de parking demandées", min_value=0, max_value=3, value=0)

# 4. Estimer au clic, après avoir refusé les saisies impossibles
if st.button("Estimer"):
    if adultes + enfants == 0:
        st.error("Saisie refusée : une réservation doit compter au moins un client.")
    elif nuits_we + nuits_semaine == 0:
        st.error("Saisie refusée : le séjour doit durer au moins une nuit.")
    else:
        reservation = pd.DataFrame([{
            "hotel": hotel, "lead_time": lead_time, "arrival_date_month": mois,
            "stays_in_weekend_nights": nuits_we, "stays_in_week_nights": nuits_semaine,
            "adults": adultes, "children": enfants, "adr": adr,
            "market_segment": segment, "customer_type": type_client,
            "previous_cancellations": annulations_passees,
            "total_of_special_requests": demandes, "required_car_parking_spaces": parking,
        }])
        proba = modele.predict_proba(reservation)[0, 1]
        st.metric("Probabilité d'annulation", f"{proba:.0%}")
        if proba >= 0.5:
            st.warning("Risque élevé : cette chambre peut être comptée dans la surréservation.")
        else:
            st.success("Risque faible : la réservation sera probablement honorée.")

# 5. Les limites, toujours visibles
st.caption("Limites : modèle appris sur les réservations 2015-2016 de deux hôtels portugais, testé sur 2017 "
           "(F1 ≈ 0,63 ; environ 6 annulations sur 10 retrouvées). Il rate souvent les annulations de dernière "
           "minute et celles des agences en ligne. Outil d'aide pour estimer la surréservation : "
           "ne pas l'utiliser pour refuser une réservation ou juger un client.")
