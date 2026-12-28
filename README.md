# 🏨 Zéro Fuite – Prédire l'annulation d'une réservation d'hôtel

Application **Streamlit** qui estime, au moment où une réservation est faite, la **probabilité qu'elle soit annulée**. Elle aide le responsable des revenus d'un hôtel à décider **combien de chambres surréserver** pour chaque date d'arrivée.

**▶ Application en ligne : [zero-fuite-annulations-hotel.streamlit.app](https://zero-fuite-annulations-hotel.streamlit.app/)**

Projet du module **Machine Learning** (2026-2027) – IIT (Institut International de Technologie), Sfax · Sujet 17 : *Annulations de réservations d'hôtel* · Équipe **Zéro Fuite** (groupe G1).

---

## Aperçu

<img src="docs/captures/application.jpg" alt="Une réservation faite 180 jours à l'avance : 69 % de risque d'annulation" width="560">

---

## Le problème

| | |
|---|---|
| **Utilisateur** | Le responsable des revenus de deux hôtels portugais (un hôtel urbain à Lisbonne, un hôtel de vacances en Algarve) |
| **Décision** | Combien de chambres surréserver pour une date d'arrivée |
| **Tâche** | Classification binaire : la réservation sera-t-elle annulée (`is_canceled`) ? |
| **Métrique** | **F1** sur la classe « annulée » : une annulation non prévue laisse une chambre vide, une fausse alerte peut obliger à reloger un client. L'accuracy est écartée, trompeuse avec des classes déséquilibrées (37 % d'annulations). |
| **Référence à battre** | Un modèle naïf qui prédit toujours « non annulée » : 61 % d'accuracy, mais F1 = 0 |

## Les données

[**Hotel Booking Demand**](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle, licence CC BY 4.0), issu de l'article d'Antonio, Almeida et Nunes (2019, *Data in Brief*) : **119 390 réservations** de 2015 à 2017.

- **Fuite de données écartée** : `reservation_status` reproduit exactement la cible ; les variables connues seulement après la réservation (chambre attribuée, modifications, liste d'attente) sont retirées.
- **Découpage temporel** : entraînement sur les arrivées de 2015-2016, test sur celles de 2017, pour simuler une utilisation réelle sur des réservations futures.
- **Préparation dans un `Pipeline`** scikit-learn ajusté sur l'entraînement uniquement : imputation, mise à l'échelle des variables numériques et encodage one-hot des variables catégorielles.

## Les résultats (test sur 2017)

| Modèle | Accuracy | Précision | Rappel | F1 |
|---|---|---|---|---|
| Référence naïve | 0,613 | 0,000 | 0,000 | 0,000 |
| Naive Bayes | 0,468 | 0,419 | 0,965 | 0,584 |
| KNN (k = 15) | 0,757 | 0,743 | 0,568 | 0,644 |
| Random Forest (100 arbres) | 0,772 | 0,808 | 0,540 | 0,647 |
| Régression logistique | 0,772 | 0,805 | 0,542 | 0,648 |
| **Régression logistique sans `deposit_type`** | **0,775** | **0,774** | **0,594** | **0,672** |

**Modèle retenu : la régression logistique**, pour son meilleur F1, et parce qu'elle est simple et lisible pour un responsable des revenus.

**Modèle de l'application** : la même régression logistique, réentraînée sur les **13 informations qu'un employé peut saisir au moment de la réservation**, sans le pays du client. Sur le test 2017 : précision 0,683, rappel 0,585, **F1 0,630**.

## L'application

Le formulaire demande : l'hôtel, le délai avant l'arrivée, le mois, le nombre de nuits, d'adultes et d'enfants, le prix par nuit, le canal de réservation, le type de client, les annulations passées, les demandes spéciales et les places de parking.

- Elle affiche la **probabilité d'annulation** et un niveau de risque (seuil de 50 %).
- Elle **refuse les saisies impossibles** : aucune personne, ou aucune nuit.
- Elle **rappelle en permanence les limites du modèle**.

### Lancer en local

```bash
git clone https://github.com/RadhwenT/zero-fuite-annulations-hotel.git
cd zero-fuite-annulations-hotel
pip install -r requirements.txt
streamlit run app.py
```

> La version de scikit-learn est fixée à **1.6.1** : c'est celle qui a servi à entraîner `model.joblib`. Une autre version risque de ne pas pouvoir charger le modèle.

### Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `app.py` | L'application Streamlit |
| `model.joblib` | Le `Pipeline` entraîné (préparation des données + régression logistique) |
| `requirements.txt` | Les dépendances (scikit-learn 1.6.1) |

## Limites et usages à éviter

- Le modèle **rate souvent les annulations de dernière minute** (25 % retrouvées pour les réservations faites moins d'une semaine avant l'arrivée), celles de l'hôtel de vacances et celles des agences en ligne.
- Il a été appris sur **deux hôtels portugais entre 2015 et 2017** : les comportements ont pu changer depuis, et il ne doit pas être utilisé pour un autre hôtel sans être réentraîné.
- **Usage à éviter** : refuser une réservation ou traiter un client différemment à cause de son score. C'est un outil d'aide pour estimer la surréservation, pas pour juger un client.

## Équipe Zéro Fuite

Radhwen Trabelsi · Abderafie Zaibi · Anas Zayeni · Hamza Dehich · Ahmad Amin Hamrouni
