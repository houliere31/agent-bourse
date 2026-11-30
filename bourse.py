import os
import time
import requests
import yfinance as yf
from pydantic import BaseModel
from google import genai
from google.genai import types
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus

# --- 1. PARAMÈTRES DU PORTEFEUILLE STRATÈGE ---
ACTIONS_AUTORISEES = [
    "SPY", "QQQ", "IWM", "SMH", "XLF", "XLE", "XLK",
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ADBE", "ORCL", "QCOM", "MU", "PLTR", "UBER",
    "JPM", "BAC", "GS", "V", "MA", "COIN",
    "UNH", "LLY", "JNJ", "ABBV", "MRK",
    "WMT", "COST", "HD", "MCD", "NKE", "KO",
    "XOM", "CVX", "BA", "CAT"
]

MONTANT_MAX_PAR_ORDRE = 2000.0
EXPOSITION_MAX_TOTALE = 50000.0
TAKE_PROFIT_PCT = 0.04  # Vente auto à +4%
STOP_LOSS_PCT = 0.02    # Sécurité auto à -2%

# --- 2. CONNEXION ALPACA & MÉMOIRE DES ORDRES ---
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
    [f"{p.symbol}: {round(float(p.market_value), 2)}$ (P&L: {round(float(p.unrealized_plpc)*100, 2)}%)" for p in positions]
) or "Aucune position"

derniers_ordres = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.ALL, limit=5))
historique_ordres_str = ", ".join(
    [f"{o.side.name} {o.symbol} ({o.status.name})" for o in derniers_ordres]
) or "Aucun ordre récent"

# --- 3. CALCUL DES INDICATEURS TECHNIQUES (RSI, SMA, VOLUME) ---
def calculer_rsi(series, periode=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=periode).mean()
    perte = (-delta.clip(upper=0)).rolling(window=periode).mean()
    rs = gain / perte
    return 100 - (100 / (1 + rs))

data_15m = yf.download(ACTIONS_AUTORISEES, period="5d", interval="15m", group_by="ticker", progress=False)

donnees_marche = ""
actions_actives = []

for symbole in ACTIONS_AUTORISEES:
    try:
        df = data_15m[symbole].dropna()
        if len(df) >= 50:
            prix = float(df["Close"].iloc[-1])
            prix_prev_15m = float(df["Close"].iloc[-2])
            var_15m = round(((prix - prix_prev_15m) / prix_prev_15m) * 100, 2)
            
            sma20 = float(df["Close"].rolling(20).mean().iloc[-1])
            sma50 = float(df["Close"].rolling(50).mean().iloc[-1])
            rsi14 = round(float(calculer_rsi(df["Close"]).iloc[-1]), 1)
            
            vol_moyen = float(df["Volume"].rolling(20).mean().iloc[-1])
            vol_ratio = round(float(df["Volume"].iloc[-1]) / vol_moyen, 2) if vol_moyen > 0 else 1.0
            
            tendance = "HAUSSIÈRE" if prix > sma20 > sma50 else ("BAISSIÈRE" if prix < sma20 < sma50 else "NEUTRE")
            
            donnees_marche += (
                f"- {symbole}: {round(prix, 2)}$ | 15m: {var_15m}% | RSI: {rsi14} | "
                f"Tendance: {tendance} (SMA20: {round(sma20, 2)}) | Vol: {vol_ratio}x\n"
            )
            if abs(var_15m) >= 0.4 or rsi14 < 35 or rsi14 > 70:
                actions_actives.append((abs(var_15m), symbole))
    except Exception:
        continue

actions_actives.sort(reverse=True)
actus_str = ""
for _, sym in actions_actives[:3]:
    try:
        news = yf.Ticker(sym).news[:2]
        titres = [n.get("title", "") for n in news if n.get("title")]
        if titres:
            actus_str += f"- {sym} : {' / '.join(titres)}\n"
    except Exception:
        continue

# --- 4. ANALYSE STRATÉGIQUE PAR GEMINI ---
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
PORTEFEUILLE ACTUEL :
- Cash disponible : {round(cash_disponible, 2)} $
- Capital investi : {round(valeur_investie, 2)} $ / {EXPOSITION_MAX_TOTALE} $ max
- Positions détenues : {portefeuille_str}
- Mémoire des 5 derniers ordres : {historique_ordres_str}

ACTUALITÉS CHAUDES DU MOMENT :
{actus_str or "Aucune actualité majeure détectée."}

INDICATEURS TECHNIQUES EN DIRECT (Bougies 15 min) :
{donnees_marche}

STRATÉGIE DE TRADING QUANTITATIF :
1. ACHAT (decision = "BUY", montant_usd entre 1000 et {MONTANT_MAX_PAR_ORDRE}) :
   - Cherche une action avec une tendance HAUSSIÈRE (Prix > SMA20 > SMA50), un RSI sain (entre 40 et 65) et un volume soutenu (Vol > 1.2x), OU un rebond technique sur une valeur solide survendue (RSI < 32).
   - Évite d'acheter si le RSI dépasse 72 (surchauffe) ou si l'action est déjà dans tes 2 derniers ordres récents.
   - Ne dépasse pas 4 000 $ sur une même action et ne mets JAMAIS HOLD si tu identifies un signal valide et que le plafond de {EXPOSITION_MAX_TOTALE} $ n'est pas atteint.
2. VENTE MANUELLE (decision = "SELL") :
   - Uniquement si une position détenue casse nettement sa SMA20 à la baisse avec un RSI faible (< 35) ou suite à une mauvaise actualité. (Note : chaque achat dispose déjà d'un Take-Profit auto à +4% et d'un Stop-Loss auto à -2%).
3. ATTENTE (decision = "HOLD") :
   - Si le plafond de {EXPOSITION_MAX_TOTALE} $ est atteint ou si aucune des 50 actions ne présente de mouvement exploitable.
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
                system_instruction="Tu es un gérant quantitatif discipliné. Tu croises le RSI, les moyennes mobiles (SMA20/50), les volumes et les actualités pour prendre des décisions chirurgicales.",
                response_mime_type="application/json",
                response_schema=OrdreBourse,
                temperature=0.2,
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

# --- 5. EXÉCUTION AVEC BRACKET ORDER (STOP-LOSS & TAKE-PROFIT AUTO) ---
if ordre.symbole in ACTIONS_AUTORISEES:
    if ordre.decision == "BUY":
        montant_securise = min(ordre.montant_usd, MONTANT_MAX_PAR_ORDRE)
        if valeur_investie + montant_securise > EXPOSITION_MAX_TOTALE:
            statut_execution = f"⚠️ Achat bloqué : plafond global de {EXPOSITION_MAX_TOTALE} $ atteint."
        elif cash_disponible >= montant_securise and montant_securise >= 1.0:
            dernier_prix = float(data_15m[ordre.symbole]["Close"].dropna().iloc[-1])
            qte_entier = int(montant_securise // dernier_prix)
            
            if qte_entier >= 1:
                tp_prix = round(dernier_prix * (1 + TAKE_PROFIT_PCT), 2)
                sl_prix = round(dernier_prix * (1 - STOP_LOSS_PCT), 2)
                requete_achat = MarketOrderRequest(
                    symbol=ordre.symbole,
                    qty=qte_entier,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=tp_prix),
                    stop_loss=StopLossRequest(stop_price=sl_prix)
                )
                trading_client.submit_order(order_data=requete_achat)
                statut_execution = (
                    f"✅ ACHAT STRATÈGE : {qte_entier} x {ordre.symbole} (~{round(qte_entier*dernier_prix, 2)}$)\n"
                    f"🎯 Take-Profit : {tp_prix}$ (+4%) | 🛡️ Stop-Loss : {sl_prix}$ (-2%)"
                )
            else:
                requete_achat = MarketOrderRequest(
                    symbol=ordre.symbole,
                    notional=round(montant_securise, 2),
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(order_data=requete_achat)
                statut_execution = f"✅ ACHAT FRACTIONNÉ : {montant_securise}$ sur {ordre.symbole}"

    elif ordre.decision == "SELL":
        actions_detenues = [p.symbol for p in positions]
        if ordre.symbole in actions_detenues:
            trading_client.cancel_orders()
            time.sleep(1)
            trading_client.close_position(ordre.symbole)
            statut_execution = f"✅ VENTE MANUELLE : {ordre.symbole}"

# --- 6. ACTUALISATION DU PORTEFEUILLE & RAPPORT TELEGRAM ---
if statut_execution and statut_execution.startswith("✅"):
    time.sleep(2)  # Laisse le temps à Alpaca d'exécuter l'ordre au marché

positions_ajour = trading_client.get_all_positions()
valeur_investie_ajour = sum(float(p.market_value) for p in positions_ajour)
gain_total_usd = sum(float(p.unrealized_pl) for p in positions_ajour)

if positions_ajour:
    lignes_positions = []
    for p in positions_ajour:
        val = round(float(p.market_value), 2)
        pl_usd = round(float(p.unrealized_pl), 2)
        pl_pct = round(float(p.unrealized_plpc) * 100, 2)
        icone = "🟢" if pl_usd >= 0 else "🔴"
        signe = "+" if pl_usd >= 0 else ""
        lignes_positions.append(f"{icone} {p.symbol} : {val}$ ({signe}{pl_pct}% / {signe}{pl_usd}$)")
    signe_tot = "+" if gain_total_usd >= 0 else ""
    bloc_portefeuille = (
        f"📊 MON PORTEFEUILLE ({round(valeur_investie_ajour, 2)}$ / {EXPOSITION_MAX_TOTALE}$ | P&L: {signe_tot}{round(gain_total_usd, 2)}$) :\n"
        + "\n".join(lignes_positions)
    )
else:
    bloc_portefeuille = f"📊 MON PORTEFEUILLE : Aucune action détenue (0$ / {EXPOSITION_MAX_TOTALE}$)"

if statut_execution:
    entete = "⚡ ALERTE TRADING STRATÈGE"
    detail_action = statut_execution
else:
    entete = f"⏸️ ANALYSE MARCHÉ (HOLD - {ordre.symbole})"
    detail_action = "Aucune opération exécutée"

message = (
    f"{entete}\n"
    f"Modèle : {modele_utilise}\n"
    f"{detail_action}\n\n"
    f"{bloc_portefeuille}\n\n"
    f"Stratégie : {ordre.justification}"
)

url_tg = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
requests.post(url_tg, data={
    "chat_id": os.environ["TELEGRAM_CHAT_ID"],
    "text": message
})