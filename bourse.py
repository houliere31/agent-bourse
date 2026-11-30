import os
import time
import requests
import yfinance as yf
from pydantic import BaseModel
from google import genai
from google.genai import types
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# --- 1. PARAMÈTRES DU PORTEFEUILLE VIRTUEL (50 VALEURS US LIQUIDES) ---
ACTIONS_AUTORISEES = [
    # ETF majeurs
    "SPY", "QQQ", "IWM", "DIA", "SMH", "XLF", "XLE", "XLK",
    # Tech & IA
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ADBE", "ORCL", "QCOM", "INTC", "MU", "PLTR", "UBER",
    # Finance & Paiements
    "JPM", "BAC", "GS", "V", "MA", "PYPL", "COIN",
    # Santé & Pharma
    "UNH", "LLY", "JNJ", "PFE", "ABBV", "MRK",
    # Consommation & Distribution
    "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "KO", "PEP",
    # Industrie & Énergie
    "XOM", "CVX", "BA", "CAT"
]

MONTANT_MAX_PAR_ORDRE = 2000.0
EXPOSITION_MAX_TOTALE = 50000.0  # Plafond global porté à 50 000 $ pour diversifier

# --- 2. CONNEXION AU COMPTE DE SIMULATION ALPACA ---
trading_client = TradingClient(
    os.environ["ALPACA_API_KEY"],
    os.environ["ALPACA_SECRET_KEY"],
    paper=True
)

horloge = trading_client.get_clock()
if not horloge.is_open:
    print("Marché américain fermé. Aucune analyse effectuée.")
    exit(0)

compte = trading_client.get_account()
cash_disponible = float(compte.cash)
positions = trading_client.get_all_positions()
valeur_investie = sum(float(p.market_value) for p in positions)
portefeuille_str = ", ".join(
    [f"{p.symbol}: {round(float(p.market_value), 2)}$ (gain/perte: {round(float(p.unrealized_plpc)*100, 2)}%)" for p in positions]
) or "Aucune position (100% cash)"

# --- 3. RÉCUPÉRATION GROUPÉE DES 50 COURS EN DIRECT (RAPIDE) ---
data_15m = yf.download(ACTIONS_AUTORISEES, period="1d", interval="15m", group_by="ticker", progress=False)
data_5d = yf.download(ACTIONS_AUTORISEES, period="5d", interval="1d", group_by="ticker", progress=False)

donnees_marche = ""
for symbole in ACTIONS_AUTORISEES:
    try:
        hist_jour = data_15m[symbole].dropna()
        hist_5j = data_5d[symbole].dropna()
        if len(hist_jour) >= 2 and len(hist_5j) >= 2:
            prix_actuel = round(float(hist_jour["Close"].iloc[-1]), 2)
            prix_ouv = round(float(hist_jour["Open"].iloc[0]), 2)
            var_jour = round(((prix_actuel - prix_ouv) / prix_ouv) * 100, 2)
            var_15m = round(((prix_actuel - float(hist_jour["Close"].iloc[-2])) / float(hist_jour["Close"].iloc[-2])) * 100, 2)
            var_5j = round(((prix_actuel - float(hist_5j["Close"].iloc[0])) / float(hist_5j["Close"].iloc[0])) * 100, 2)
            donnees_marche += f"- {symbole}: {prix_actuel}$ (15m: {var_15m}%, Jour: {var_jour}%, 5j: {var_5j}%)\n"
    except Exception:
        continue

# --- 4. DÉCISION DE GEMINI ---
class OrdreBourse(BaseModel):
    decision: str   # "BUY", "SELL" ou "HOLD"
    symbole: str
    montant_usd: float
    justification: str

client_ia = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={"api_version": "v1beta"}
)

prompt = f"""
État de mon portefeuille virtuel :
- Cash disponible : {round(cash_disponible, 2)} $
- Capital actuellement investi : {round(valeur_investie, 2)} $ (Plafond autorisé : {EXPOSITION_MAX_TOTALE} $)
- Positions détenues : {portefeuille_str}

Données de marché en direct sur 50 actions/ETF US :
{donnees_marche}

Ta mission : Tu es un trader actif chargé de déployer ce capital sur les meilleures opportunités parmi ces 50 titres.
Règles d'action :
1. ACHAT (BUY, entre 1000 $ et {MONTANT_MAX_PAR_ORDRE} $) : Tant que le capital investi est inférieur à {EXPOSITION_MAX_TOTALE} $, repère la meilleure opportunité parmi les 50 titres (soit un fort momentum haussier sur 15m/Jour, soit un léger repli technique de -0.5% à -3% sur une valeur solide). Privilégie la diversification entre différents secteurs (Tech, Finance, Santé, Consommation, Énergie) et évite de dépasser 4 000 $ sur une même action.
2. VENTE (SELL) : Si une position détenue affiche un gain de +2% ou plus, ou décroche nettement, vends-la pour sécuriser les gains ou limiter la perte.
3. ATTENTE (HOLD) : Uniquement si le plafond de {EXPOSITION_MAX_TOTALE} $ est atteint ou si aucune des 50 actions ne présente de mouvement exploitable.
"""

modeles_disponibles = [
    m.name for m in client_ia.models.list()
    if "gemini" in m.name.lower()
    and "generateContent" in (m.supported_actions or [])
    and not any(x in m.name.lower() for x in ["embedding", "imagen", "veo", "audio", "tts", "robotics"])
]

reponse = None
modele_utilise = ""
erreurs_log = []

for modele in modeles_disponibles:
    try:
        reponse = client_ia.models.generate_content(
            model=modele,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="Tu es un gérant de portefeuille dynamique et diversifié. Tu analyses 50 valeurs américaines et saisis activement les meilleures opportunités sectorielles.",
                response_mime_type="application/json",
                response_schema=OrdreBourse,
                temperature=0.4,
            ),
        )
        modele_utilise = modele
        break
    except Exception as e:
        erreurs_log.append(f"{modele}: {e}")
        time.sleep(2)
        continue

if reponse is None:
    raise RuntimeError("Échec sur tous les modèles : " + " | ".join(erreurs_log))

ordre = OrdreBourse.model_validate_json(reponse.text)
statut_execution = None

# --- 5. EXÉCUTION DE L'ORDRE VIRTUEL ---
if ordre.symbole in ACTIONS_AUTORISEES:
    if ordre.decision == "BUY":
        montant_securise = min(ordre.montant_usd, MONTANT_MAX_PAR_ORDRE)
        if valeur_investie + montant_securise > EXPOSITION_MAX_TOTALE:
            statut_execution = f"⚠️ Achat bloqué : plafond global de {EXPOSITION_MAX_TOTALE} $ atteint."
        elif cash_disponible >= montant_securise and montant_securise >= 1.0:
            requete_achat = MarketOrderRequest(
                symbol=ordre.symbole,
                notional=round(montant_securise, 2),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY
            )
            trading_client.submit_order(order_data=requete_achat)
            statut_execution = f"✅ ACHAT : {montant_securise} $ sur {ordre.symbole}"

    elif ordre.decision == "SELL":
        actions_detenues = [p.symbol for p in positions]
        if ordre.symbole in actions_detenues:
            trading_client.close_position(ordre.symbole)
            statut_execution = f"✅ VENTE TOTALE : {ordre.symbole}"

# --- 6. ENVOI SYSTÉMATIQUE SUR TELEGRAM TOUTES LES 15 MIN ---
if statut_execution:
    entete = "⚡ ALERTE TRADING EN DIRECT"
    detail_action = f"{statut_execution}\nInvesti : {round(valeur_investie, 2)} $ / {EXPOSITION_MAX_TOTALE} $"
else:
    entete = f"⏸️ POINT MARCHÉ (HOLD - {ordre.symbole})"
    detail_action = f"Aucune opération exécutée\nInvesti : {round(valeur_investie, 2)} $ / {EXPOSITION_MAX_TOTALE} $"

message = (
    f"{entete}\n"
    f"Modèle : {modele_utilise}\n"
    f"{detail_action}\n\n"
    f"Justification : {ordre.justification}"
)

url_tg = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
requests.post(url_tg, data={
    "chat_id": os.environ["TELEGRAM_CHAT_ID"],
    "text": message
})
