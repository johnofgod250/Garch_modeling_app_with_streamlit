import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import datetime
import streamlit as st
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from arch import arch_model
import numpy as np
import statsmodels.api as sm

## Type de VM
VM=["Action", "ETF", "Cryptoactif"]
Actions=["APPLE", "TESLA", "NVIDIA","MICROSOFT", "META", "FORD", "AMAZON", "GOOGLE"]
ETF=["S&P500", "DOW JONES", "CAC40", "NIKKEI 225","NASDAQ"]
Crypto=["BITCOIN", "ETHEREUM","SOLANA", "RIPPLE","CARDANO"]
Mois=["Janvier", "Fevrier", "Mars", "Avril","Mai", "Juin", "Juillet", "Aout", "Septembre", "Octobre", "Novembre", "Decembre"]
key=range(1,13)
keys_actions=["AAPL", "TSLA", "NVDA","MSFT", "META", "F", "AMZN", "GOOGL"]
keys_etf=["^GSPC", "^DJI", "^FCHI", "^N225", "^IXIC"]
keys_crypto=["BTC-USD", "ETH-USD","SOL-USD", "XRP-USD","ADA-USD"]
p_params=range(2,7)
q_params=range(1,5)
d={v:k for k, v in list(zip(key, Mois))}
d_actions={v:k for k, v in list(zip(keys_actions, Actions))}
d_etf={v:k for k, v in list(zip(keys_etf, ETF))}
d_crypto={v:k for k, v in list(zip(keys_crypto, Crypto))}

## Fonction pour convertir les mois donnés en index chiffrés
def return_key(dico, element):
    return dico[element]

## Fonction pour charger les données avec yfinance
def load_data(ticker, start, end):
    df=yf.download(start=start, end=end, tickers=ticker)["Close"]
    df.index=pd.to_datetime(df.index).strftime("%Y-%m-%d")
    return df

## Fonction pour identifier les retards max p et q du GARCH
def inditifying_keys(df):
    mini=df[1].iloc[0]
    p=1
    q=0
    for col in range(1,df.shape[1]):
        for j in range(0, df.shape[0]):
            if df[col].iloc[j]<mini:
                mini=df[col].iloc[j]
                p=col
                q=j
    return p, q

## Titre de l'application
st.title("MODELISATION DES RENDEMENTS DES VALEURS MOBILIERES")
st.write(""" *Cette application permet de modéliser le rendement d'une valeur mobilière (Action, ETF ou cryptoactif). Elle se base sur une modelisation GARCH et fournit des prévisions de la volatilité du titre donné par l'utilisateur.*
""")
st.write("----")

## Type d'actifs à modeliser (action simple ou portefeuille d'actions) 
st.sidebar.header("VEUILLEZ SAISIR ICI LES PARAMETRES DE PREDICTION")
st.sidebar.header("Type de valeur mobilière (action, ETF ou cryptoactif)")
type_vm = st.sidebar.selectbox("Type de Valeur mobilière", VM)

## Actif à modéliser
if type_vm=="Action":
    st.sidebar.header("Selectionnez l'action que vous voulez modeliser")
    vm = st.sidebar.selectbox("Type d'action", Actions)
    ## Année d'observation initiale
    st.sidebar.header("Année initiale d'observation")
    year= st.sidebar.selectbox("Année", list(reversed(range(2010,2026))))
    ## Mois initial
    st.sidebar.header("Mois initial d'observation")
    month= st.sidebar.selectbox("Mois", Mois)
    ## Jour initial
    st.sidebar.header("Jour initial d'observation")
    if month=="Fevrier":
        day=st.sidebar.slider("Jour", 1, 28, 1)
    elif (month== "Avril") or (month== "Juin") or (month== "Septembre") or (month == "Novembre"):
        day=st.sidebar.slider("Jour", 1, 30, 1)
    else:
        day=st.sidebar.slider("Jour", 1, 31, 1)
        
    ## Chargement de la base concernée
    start= datetime.date(year, return_key(d, month), day)
    end= datetime.datetime.now()
    ticker=return_key(d_actions,vm)
    df=load_data(ticker=ticker, start=start, end=end)

    ## Affichage de l'évolution du cours de l'action choisie
    st.subheader(f"Evolution du cours de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(df[ticker])
    st.write("----")
    ## Affichage des rendements
    st.subheader(f"Graphique des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    returns= df[ticker].pct_change().dropna()
    st.line_chart(returns)
    st.write("----")
    ## Affichage de l'histogramme
    st.subheader(f"Histogramme des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.histplot(returns, kde=True)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## Affichage du carré des  rendements
    st.subheader(f"Graphique du carré des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(returns**2)
    st.write("----")
    ## Affichage de la volatilité mobile
    st.subheader(f"Graphique de la volatilité mobile à 50 jours de {vm}")
    returns_rolling_50d_volatility=returns.rolling(50).std().dropna()
    fig, ax= plt.subplots(figsize=(12,5))
    returns.plot(ax=ax, color="b", label="Rendements")
    returns_rolling_50d_volatility.plot(ax=ax, color="r", label="Volatilité mobile à 50 jours")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    ## Affichage des ACF et PACF
    st.subheader(f"Graphe des autocorrélations du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_acf(returns**2, ax=ax)
    ax.set_title("ACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    st.subheader(f"Graphe des autocorrélations partielles du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_pacf(returns**2, ax=ax)
    ax.set_title("PACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    
    ## Modelisation
    st.subheader(f"Modelisation de l'actif {vm}")
    st.write("""*Ici figurent quelques résultats de modelisation. La métrique d'évaluation des modèles utilisée est le critère d'Akaike (AIC)*""")
    st.write("----")
    ## Repartition des données
    y_train=returns
    ## Choix des retards maximaux
    st.sidebar.header("Retards p et q pour votre modèle final")
    p_select= st.sidebar.selectbox("Retard optimal (p)", p_params)
    q_select= st.sidebar.selectbox("Retard optimal (q)", q_params)
    p_= range(1,p_select,1)
    q_= range(0,q_select,1)
    aics=dict()
    for p in p_:
        aics[p]=list()
        for q in q_:
            model = arch_model(y_train, p=p, q=q, rescale=False).fit(disp=0)
            aic=model.aic
            aics[p].append(aic)
    ## Dataframe des ordres et des MAE
    frame_aics=pd.DataFrame(aics)
    st.write("**Valeurs des critères AIC des ordres p et q spécifiés**")
    st.write(frame_aics)
    st.write("**Heatmap des critères AIC des ordres p et q spécifiés**")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.heatmap(frame_aics)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## model optimal
    p_opt, q_opt=inditifying_keys(frame_aics)
    final_model=arch_model(y_train, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
    #Resultats d'estimation
    st.write("**Resultats d'estimation du modèle optimal**")
    st.write(final_model.summary())
    st.write("----")
    ## Representation de la variance conditionnelle
    st.write("**Visualition de la volatilité conditionnelle**")
    fig, ax = plt.subplots(figsize=(12,5))
    y_train.plot(ax=ax, color="b", label="Rendements journaliers")
    # Representation de 2*volatilité conditionnelle
    (2 * final_model.conditional_volatility).plot(ax=ax, color="r", label="2 SD Volatilité conditionnelle")
    # Representation de -2*volatilité conditionnelle
    (-2 * final_model.conditional_volatility.rename("")).plot(ax=ax, color="r")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Analyse des résidus
    st.subheader(f"Analyse des résidus")
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(15, 5))
    final_model.std_resid.plot(ax=ax1)
    ax1.set_title("Résidus standardisés")
    sns.histplot(final_model.std_resid, ax=ax2, kde=True)
    ax2.set_title("Histogramme des résidus standardisés")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Prévision de la volatilité
    st.sidebar.header("Selectionnez l'horizon de prévision de la volatilité")
    h= st.sidebar.selectbox("Horizon", list(range(1,11)))
    st.subheader(f"Prédiction de la volatilité")
    h_forecast = final_model.forecast(horizon=h, reindex=False).variance
    st.write(h_forecast)

    ## Prevision walk forward
    st.subheader("Prédiction de la volatilité à l'aide de l'approche *Walk-Forward Validation*")
    st.write(""" *La méthode "walk-forward" (ou walk-forward validation) est une technique rigoureuse de validation pour les séries chronologiques. Elle simule un processus de prévision dans le temps, en recalculant le modèle à chaque étape, pour refléter un vrai scénario de prévision où seuls les données passées sont connues.* """)
    # Creation d'une liste vide pour enregistrer les prévisions
    predictions = []
    # Calculer la taille des données test (On choisit ici 40% de l'échantillon initial)
    test_size = int(len(y_train) * 0.4)
    # Walk forward
    for i in range(test_size):
        # Creer les données test
        y_train_ = y_train.iloc[: -(test_size - i)]
        # Entrainer le modèle
        model = arch_model(y_train_, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
        # Générer la prédiction suivante (ici la volatilité et non la variance)
        next_pred = model.forecast(horizon=1, reindex=False).variance.values[0][0] ** 0.5
        # Ajouter la prédiction à la liste
        predictions.append(next_pred)
    # Creer une série à l'aide des prédictions
    y_test_wfv = pd.Series(predictions, index=y_train.tail(test_size).index)
    st.write("**5 dernières observations des prévisions WFV**")
    y_test_wfv=y_test_wfv.to_frame()
    y_test_wfv.columns=["Prediction"]
    st.write(y_test_wfv.tail())
    st.write("**Visualition de la volatilité conditionnelle sur les observations issues de la WFV**")
    fig, ax = plt.subplots(figsize=(15, 7))
    y_train.tail(test_size).plot(ax=ax, label="Rendements journaliers")
    (2 * y_test_wfv).plot(ax=ax, c="r", label="2 SD Volatilité conditionnelle")
    (-2 * y_test_wfv).plot(ax=ax, c="r")
    plt.xlabel("Date")
    plt.ylabel("Rendements")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")

elif type_vm=="ETF":
    st.sidebar.header("Selectionnez l'ETF que vous voulez modeliser")
    vm = st.sidebar.selectbox("Type d'ETF", ETF)
    ## Année d'observation initiale
    st.sidebar.header("Année initiale d'observation")
    year= st.sidebar.selectbox("Année", list(reversed(range(2010,2026))))
    ## Mois initial
    st.sidebar.header("Mois initial d'observation")
    month= st.sidebar.selectbox("Mois", Mois)
    ## Jour initial
    st.sidebar.header("Jour initial d'observation")
    if month=="Fevrier":
        day=st.sidebar.slider("Jour", 1, 28, 1)
    elif (month== "Avril") or (month== "Juin") or (month== "Septembre") or (month == "Novembre"):
        day=st.sidebar.slider("Jour", 1, 30, 1)
    else:
        day=st.sidebar.slider("Jour", 1, 31, 1)
        
    ## Chargement de la base concernée
    start= datetime.date(year, return_key(d, month), day)
    end= datetime.datetime.now()
    ticker=return_key(d_etf,vm)
    df=load_data(ticker=ticker, start=start, end=end)

    ## Affichage de l'évolution du cours de l'action choisie
    st.subheader(f"Evolution du cours de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(df[ticker])
    st.write("----")
    ## Affichage des rendements
    st.subheader(f"Graphique des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    returns= df[ticker].pct_change().dropna()
    st.line_chart(returns)
    st.write("----")
    ## Affichage de l'histogramme
    st.subheader(f"Histogramme des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.histplot(returns, kde=True)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## Affichage du carré des  rendements
    st.subheader(f"Graphique du carré des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(returns**2)
    st.write("----")
    ## Affichage de la volatilité mobile
    st.subheader(f"Graphique de la volatilité mobile à 50 jours de {vm}")
    returns_rolling_50d_volatility=returns.rolling(50).std().dropna()
    fig, ax= plt.subplots(figsize=(12,5))
    returns.plot(ax=ax, color="b", label="Rendements")
    returns_rolling_50d_volatility.plot(ax=ax, color="r", label="Volatilité mobile à 50 jours")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    ## Affichage des ACF et PACF
    st.subheader(f"Graphe des autocorrélations du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_acf(returns**2, ax=ax)
    ax.set_title("ACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    st.subheader(f"Graphe des autocorrélations partielles du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_pacf(returns**2, ax=ax)
    ax.set_title("PACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    
    ## Modelisation
    st.subheader(f"Modelisation de l'actif {vm}")
    st.write("""*Ici figurent quelques résultats de modelisation. La métrique d'évaluation des modèles utilisée est le critère d'Akaike (AIC)*""")
    st.write("----")
    ## Repartition des données
    y_train=returns
    ## Choix des retards maximaux
    st.sidebar.header("Retards p et q pour votre modèle final")
    p_select= st.sidebar.selectbox("Retard optimal (p)", p_params)
    q_select= st.sidebar.selectbox("Retard optimal (q)", q_params)
    p_= range(1,p_select,1)
    q_= range(0,q_select,1)
    aics=dict()
    for p in p_:
        aics[p]=list()
        for q in q_:
            model = arch_model(y_train, p=p, q=q, rescale=False).fit(disp=0)
            aic=model.aic
            aics[p].append(aic)
    ## Dataframe des ordres et des MAE
    frame_aics=pd.DataFrame(aics)
    st.write("**Valeurs des critères AIC des ordres p et q spécifiés**")
    st.write(frame_aics)
    st.write("**Heatmap des critères AIC des ordres p et q spécifiés**")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.heatmap(frame_aics)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## model optimal
    p_opt, q_opt=inditifying_keys(frame_aics)
    final_model=arch_model(y_train, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
    #Resultats d'estimation
    st.write("**Resultats d'estimation du modèle optimal**")
    st.write(final_model.summary())
    st.write("----")
    ## Representation de la variance conditionnelle
    st.write("**Visualition de la volatilité conditionnelle**")
    fig, ax = plt.subplots(figsize=(12,5))
    y_train.plot(ax=ax, color="b", label="Rendements journaliers")
    # Representation de 2*volatilité conditionnelle
    (2 * final_model.conditional_volatility).plot(ax=ax, color="r", label="2 SD Volatilité conditionnelle")
    # Representation de -2*volatilité conditionnelle
    (-2 * final_model.conditional_volatility.rename("")).plot(ax=ax, color="r")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Analyse des résidus
    st.subheader(f"Analyse des résidus")
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(15, 5))
    final_model.std_resid.plot(ax=ax1)
    ax1.set_title("Résidus standardisés")
    sns.histplot(final_model.std_resid, ax=ax2, kde=True)
    ax2.set_title("Histogramme des résidus standardisés")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Prévision de la volatilité
    st.sidebar.header("Selectionnez l'horizon de prévision de la volatilité")
    h= st.sidebar.selectbox("Horizon", list(range(1,11)))
    st.subheader(f"Prédiction de la volatilité")
    h_forecast = final_model.forecast(horizon=h, reindex=False).variance
    st.write(h_forecast)

    ## Prevision walk forward
    st.subheader("Prédiction de la volatilité à l'aide de l'approche *Walk-Forward Validation*")
    st.write(""" *La méthode "walk-forward" (ou walk-forward validation) est une technique rigoureuse de validation pour les séries chronologiques. Elle simule un processus de prévision dans le temps, en recalculant le modèle à chaque étape, pour refléter un vrai scénario de prévision où seuls les données passées sont connues.* """)
    # Creation d'une liste vide pour enregistrer les prévisions
    predictions = []
    # Calculer la taille des données test (On choisit ici 40% de l'échantillon initial)
    test_size = int(len(y_train) * 0.4)
    # Walk forward
    for i in range(test_size):
        # Creer les données test
        y_train_ = y_train.iloc[: -(test_size - i)]
        # Entrainer le modèle
        model = arch_model(y_train_, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
        # Générer la prédiction suivante (ici la volatilité et non la variance)
        next_pred = model.forecast(horizon=1, reindex=False).variance.values[0][0] ** 0.5
        # Ajouter la prédiction à la liste
        predictions.append(next_pred)
    # Creer une série à l'aide des prédictions
    y_test_wfv = pd.Series(predictions, index=y_train.tail(test_size).index)
    st.write("**5 dernières observations des prévisions WFV**")
    y_test_wfv=y_test_wfv.to_frame()
    y_test_wfv.columns=["Prediction"]
    st.write(y_test_wfv.tail())
    st.write("**Visualition de la volatilité conditionnelle sur les observations issues de la WFV**")
    fig, ax = plt.subplots(figsize=(15, 7))
    y_train.tail(test_size).plot(ax=ax, label="Rendements journaliers")
    (2 * y_test_wfv).plot(ax=ax, c="r", label="2 SD Volatilité conditionnelle")
    (-2 * y_test_wfv).plot(ax=ax, c="r")
    plt.xlabel("Date")
    plt.ylabel("Rendements")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")

else:
    st.sidebar.header("Selectionnez le cryptoactif que vous voulez modeliser")
    vm = st.sidebar.selectbox("Type de cryptoactif", Crypto)
    ## Année d'observation initiale
    st.sidebar.header("Année initiale d'observation")
    year= st.sidebar.selectbox("Année", list(reversed(range(2010,2026))))
    ## Mois initial
    st.sidebar.header("Mois initial d'observation")
    month= st.sidebar.selectbox("Mois", Mois)
    ## Jour initial
    st.sidebar.header("Jour initial d'observation")
    if month=="Fevrier":
        day=st.sidebar.slider("Jour", 1, 28, 1)
    elif (month== "Avril") or (month== "Juin") or (month== "Septembre") or (month == "Novembre"):
        day=st.sidebar.slider("Jour", 1, 30, 1)
    else:
        day=st.sidebar.slider("Jour", 1, 31, 1)
        
    ## Chargement de la base concernée
    start= datetime.date(year, return_key(d, month), day)
    end= datetime.datetime.now()
    ticker=return_key(d_crypto,vm)
    df=load_data(ticker=ticker, start=start, end=end)

    ## Affichage de l'évolution du cours de l'action choisie
    st.subheader(f"Evolution du cours de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(df[ticker])
    st.write("----")
    ## Affichage des rendements
    st.subheader(f"Graphique des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    returns= df[ticker].pct_change().dropna()
    st.line_chart(returns)
    st.write("----")
    ## Affichage de l'histogramme
    st.subheader(f"Histogramme des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.histplot(returns, kde=True)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## Affichage du carré des  rendements
    st.subheader(f"Graphique du carré des rendements de {vm} sur la période allant du {day} {month} {year} à aujourd'hui")
    st.line_chart(returns**2)
    st.write("----")
    ## Affichage de la volatilité mobile
    st.subheader(f"Graphique de la volatilité mobile à 50 jours de {vm}")
    returns_rolling_50d_volatility=returns.rolling(50).std().dropna()
    fig, ax= plt.subplots(figsize=(12,5))
    returns.plot(ax=ax, color="b", label="Rendements")
    returns_rolling_50d_volatility.plot(ax=ax, color="r", label="Volatilité mobile à 50 jours")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    ## Affichage des ACF et PACF
    st.subheader(f"Graphe des autocorrélations du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_acf(returns**2, ax=ax)
    ax.set_title("ACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    st.subheader(f"Graphe des autocorrélations partielles du carré des rendements de {vm}")
    fig, ax= plt.subplots(figsize=(12,5))
    plot_pacf(returns**2, ax=ax)
    ax.set_title("PACF")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    
    ## Modelisation
    st.subheader(f"Modelisation de l'actif {vm}")
    st.write("""*Ici figurent quelques résultats de modelisation. La métrique d'évaluation des modèles utilisée est le critère d'Akaike (AIC)*""")
    st.write("----")
    ## Repartition des données
    y_train=returns
    ## Choix des retards maximaux
    st.sidebar.header("Retards p et q pour votre modèle final")
    p_select= st.sidebar.selectbox("Retard optimal (p)", p_params)
    q_select= st.sidebar.selectbox("Retard optimal (q)", q_params)
    p_= range(1,p_select,1)
    q_= range(0,q_select,1)
    aics=dict()
    for p in p_:
        aics[p]=list()
        for q in q_:
            model = arch_model(y_train, p=p, q=q, rescale=False).fit(disp=0)
            aic=model.aic
            aics[p].append(aic)
    ## Dataframe des ordres et des MAE
    frame_aics=pd.DataFrame(aics)
    st.write("**Valeurs des critères AIC des ordres p et q spécifiés**")
    st.write(frame_aics)
    st.write("**Heatmap des critères AIC des ordres p et q spécifiés**")
    fig, ax= plt.subplots(figsize=(12,5))
    sns.heatmap(frame_aics)
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")
    ## model optimal
    p_opt, q_opt=inditifying_keys(frame_aics)
    final_model=arch_model(y_train, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
    #Resultats d'estimation
    st.write("**Resultats d'estimation du modèle optimal**")
    st.write(final_model.summary())
    st.write("----")
    ## Representation de la variance conditionnelle
    st.write("**Visualition de la volatilité conditionnelle**")
    fig, ax = plt.subplots(figsize=(12,5))
    y_train.plot(ax=ax, color="b", label="Rendements journaliers")
    # Representation de 2*volatilité conditionnelle
    (2 * final_model.conditional_volatility).plot(ax=ax, color="r", label="2 SD Volatilité conditionnelle")
    # Representation de -2*volatilité conditionnelle
    (-2 * final_model.conditional_volatility.rename("")).plot(ax=ax, color="r")
    plt.xlabel("Date")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Analyse des résidus
    st.subheader(f"Analyse des résidus")
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(15, 5))
    final_model.std_resid.plot(ax=ax1)
    ax1.set_title("Résidus standardisés")
    sns.histplot(final_model.std_resid, ax=ax2, kde=True)
    ax2.set_title("Histogramme des résidus standardisés")
    st.pyplot(fig, bbox_inches="tight")
    st.write("----")

    ## Prévision de la volatilité
    st.sidebar.header("Selectionnez l'horizon de prévision de la volatilité")
    h= st.sidebar.selectbox("Horizon", list(range(1,11)))
    st.subheader(f"Prédiction de la volatilité")
    h_forecast = final_model.forecast(horizon=h, reindex=False).variance
    st.write(h_forecast)

    ## Prevision walk forward
    st.subheader("Prédiction de la volatilité à l'aide de l'approche *Walk-Forward Validation*")
    st.write(""" *La méthode "walk-forward" (ou walk-forward validation) est une technique rigoureuse de validation pour les séries chronologiques. Elle simule un processus de prévision dans le temps, en recalculant le modèle à chaque étape, pour refléter un vrai scénario de prévision où seuls les données passées sont connues.* """)
    # Creation d'une liste vide pour enregistrer les prévisions
    predictions = []
    # Calculer la taille des données test (On choisit ici 40% de l'échantillon initial)
    test_size = int(len(y_train) * 0.4)
    # Walk forward
    for i in range(test_size):
        # Creer les données test
        y_train_ = y_train.iloc[: -(test_size - i)]
        # Entrainer le modèle
        model = arch_model(y_train_, p=p_opt, q=q_opt, rescale=False).fit(disp=0)
        # Générer la prédiction suivante (ici la volatilité et non la variance)
        next_pred = model.forecast(horizon=1, reindex=False).variance.values[0][0] ** 0.5
        # Ajouter la prédiction à la liste
        predictions.append(next_pred)
    # Creer une série à l'aide des prédictions
    y_test_wfv = pd.Series(predictions, index=y_train.tail(test_size).index)
    st.write("**5 dernières observations des prévisions WFV**")
    y_test_wfv=y_test_wfv.to_frame()
    y_test_wfv.columns=["Prediction"]
    st.write(y_test_wfv.tail())
    st.write("**Visualition de la volatilité conditionnelle sur les observations issues de la WFV**")
    fig, ax = plt.subplots(figsize=(15, 7))
    y_train.tail(test_size).plot(ax=ax, label="Rendements journaliers")
    (2 * y_test_wfv).plot(ax=ax, c="r", label="2 SD Volatilité conditionnelle")
    (-2 * y_test_wfv).plot(ax=ax, c="r")
    plt.xlabel("Date")
    plt.ylabel("Rendements")
    plt.legend()
    st.pyplot(fig, bbox_inches="tight")
    








