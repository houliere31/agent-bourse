import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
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

MONTANT_MIN_PAR_ORDRE = 600.0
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
equity_totale = float(compte.equity)
last_equity = float(compte.last_equity)
positions = trading_client.get_all_positions()
valeur_investie = sum(float(p.market_value) for p in positions)

portefeuille_str = ", ".join(
    [f"{p.symbol}: {p.qty} actions / {round(float(p.market_value), 2)}$ (P&L: {round(float(p.unrealized_plpc)*100, 2)}%)" for p in positions]
) or "Aucune position"

derniers_ordres = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.ALL, limit=5))
historique_ordres_str = ", ".join(
    [f"{o.side.name} {o.symbol} ({o.status.name})" for o in derniers_ordres]
) or "Aucun ordre récent"

# --- 3. DÉTECTION DES VENTES AUTOMATIQUES RÉCENTES (STOP-LOSS / TAKE-PROFIT) ---
il_y_a_20_min = datetime.now(timezone.utc) - timedelta(minutes=20)
ordres_clos_recents = trading_client.get_orders(
    filter=GetOrdersRequest(
        status=QueryOrderStatus.CLOSED,
        after=il_y_a_20_min
    )
)

alertes_ventes_auto = []
for o in ordres_clos_recents:
    if o.side == OrderSide.SELL and str(o.status).lower().endswith("filled"):
        prix_vente = round(float(o.filled_avg_price or 0), 2)
        qte_vendue = float(o.filled_qty or 0)
        total_vente = round(prix_vente * qte_vendue, 2)
        alertes_ventes_auto.append(
            f"🔔 VENTE EXÉCUTÉE (Alpaca) : {qte_vendue} x {o.symbol} à {prix_vente}$ (Total : {total_vente}$)"
        )

# --- 4. RADAR MACRO (VIX + TENDANCE S&P 500) ---
radar_macro_str = "Données macro indisponibles"
try:
    vix_hist = yf.Ticker("^VIX").history(period="2d")
    spy_hist = yf.Ticker("SPY").history(period="2d")
    if len(vix_hist) >= 1 and len(spy_hist) >= 2:
        vix_val = round(float(vix_hist["Close"].iloc[-1]), 2)
        spy_var = round(((float(spy_hist["Close"].iloc[-1]) - float(spy_hist["Close"].iloc[-2])) / float(spy_hist["Close"].iloc[-2])) * 100, 2)
        climat = "PANIQUE / FORTE VOLATILITÉ (Mode Défensif)" if vix_val >= 25 else ("NERVOSITÉ MODÉRÉE" if vix_val >= 18 else "MARCHÉ CALME / FAVORABLE")
        radar_macro_str = f"VIX (Indice de la peur) : {vix_val} | S&P 500 (SPY) : {spy_var}% | Climat : {climat}"
except Exception:
    pass

# --- 5. CALCUL DES INDICATEURS TECHNIQUES (RSI, SMA, VOLUME) ---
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

# --- 6. ANALYSE STRATÉGIQUE PAR GEMINI (CONVICTION + VENTE PARTIELLE) ---
class OrdreBourse(BaseModel):
    decision: str       # "BUY", "SELL", "PARTIAL_SELL" ou "HOLD"
    symbole: str
    conviction: int     # Note de confiance de 1 à 10
    justification: str

client_ia = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={"api_version": "v1beta"}
)

prompt = f"""
RADAR MACROÉCONOMIQUE :
{radar_macro_str}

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
1. ACHAT (decision = "BUY") :
   - Évalue ta note de conviction de 1 à 10 (le script ajustera automatiquement la mise entre {MONTANT_MIN_PAR_ORDRE}$ et {MONTANT_MAX_PAR_ORDRE}$ selon cette note).
   - Cherche une action avec une tendance HAUSSIÈRE (Prix > SMA20 > SMA50), un RSI sain (entre 40 et 65) et un volume soutenu (Vol > 1.2x), OU un rebond technique sur une valeur solide survendue (RSI < 32).
   - Si le VIX >= 25 (mode défensif), privilégie les valeurs refuges (UNH, JNJ, WMT, COST, KO, XLE) et évite les valeurs Tech volatiles.
   - Évite d'acheter si le RSI > 72 ou si l'action est dans tes 2 derniers ordres récents. Ne mets JAMAIS HOLD si un signal valide existe et que le plafond de {EXPOSITION_MAX_TOTALE} $ n'est pas atteint.
2. VENTE PARTIELLE (decision = "PARTIAL_SELL") :
   - Si une position détenue gagne entre +2.2% et +3.5% et montre un début d'essoufflement (RSI > 68), vends 50% de la position pour sécuriser un gain tout en laissant courir le reste.
3. VENTE TOTALE (decision = "SELL") :
   - Si une position détenue casse nettement sa SMA20 à la baisse avec un RSI faible (< 35) ou suite à une mauvaise actualité.
4. ATTENTE (decision = "HOLD") :
   - Uniquement si le plafond de {EXPOSITION_MAX_TOTALE} $ est atteint ou si aucun titre ne présente de signal exploitable.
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
                system_instruction="Tu es un gérant quantitatif discipliné. Tu adaptes ton exposition au climat macro (VIX) et notes objectivement la conviction de chaque opportunité de 1 à 10.",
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
conviction_bornee = max(1, min(10, ordre.conviction))
statut_execution = None

# --- 7. EXÉCUTION DYNAMIQUE (MISE SELON CONVICTION & VENTE PARTIELLE) ---
if ordre.symbole in ACTIONS_AUTORISEES:
    if ordre.decision == "BUY":
        # Calcul de la mise dynamique selon la note de conviction (de 600$ à 2000$)
        ratio_conviction = (conviction_bornee - 1) / 9.0
        montant_calcule = round(MONTANT_MIN_PAR_ORDRE + ratio_conviction * (MONTANT_MAX_PAR_ORDRE - MONTANT_MIN_PAR_ORDRE), 2)
        
        if valeur_investie + montant_calcule > EXPOSITION_MAX_TOTALE:
            statut_execution = f"⚠️ Achat bloqué : plafond global de {EXPOSITION_MAX_TOTALE} $ atteint."
        elif cash_disponible >= montant_calcule and montant_calcule >= 1.0:
            dernier_prix = float(data_15m[ordre.symbole]["Close"].dropna().iloc[-1])
            qte_entier = int(montant_calcule // dernier_prix)
            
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
                    f"✅ ACHAT (Conviction {conviction_bornee}/10) : {qte_entier} x {ordre.symbole} (~{round(qte_entier*dernier_prix, 2)}$)\n"
                    f"🎯 Take-Profit : {tp_prix}$ (+4%) | 🛡️ Stop-Loss : {sl_prix}$ (-2%)"
                )
            else:
                requete_achat = MarketOrderRequest(
                    symbol=ordre.symbole,
                    notional=montant_calcule,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(order_data=requete_achat)
                statut_execution = f"✅ ACHAT FRACTIONNÉ (Conviction {conviction_bornee}/10) : {montant_calcule}$ sur {ordre.symbole}"

    elif ordre.decision == "PARTIAL_SELL":
        pos_vendue = next((p for p in positions if p.symbol == ordre.symbole), None)
        if pos_vendue:
            qte_totale = float(pos_vendue.qty)
            qte_a_vendre = int(qte_totale // 2) if qte_totale >= 2 else round(qte_totale * 0.5, 4)
            if qte_a_vendre > 0:
                # Annule les ordres liés pour libérer les titres avant la vente partielle
                ordres_ouverts = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[ordre.symbole]))
                for o_ouvert in ordres_ouverts:
                    trading_client.cancel_order_by_id(o_ouvert.id)
                time.sleep(1)
                requete_vente_partielle = MarketOrderRequest(
                    symbol=ordre.symbole,
                    qty=qte_a_vendre,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(order_data=requete_vente_partielle)
                pl_pct = round(float(pos_vendue.unrealized_plpc) * 100, 2)
                statut_execution = f"✅ VENTE PARTIELLE (50%) : {qte_a_vendre} x {ordre.symbole} (Gain latent : +{pl_pct}%)"

    elif ordre.decision == "SELL":
        pos_vendue = next((p for p in positions if p.symbol == ordre.symbole), None)
        if pos_vendue:
            pl_usd = round(float(pos_vendue.unrealized_pl), 2)
            pl_pct = round(float(pos_vendue.unrealized_plpc) * 100, 2)
            signe = "+" if pl_usd >= 0 else ""
            ordres_ouverts = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[ordre.symbole]))
            for o_ouvert in ordres_ouverts:
                trading_client.cancel_order_by_id(o_ouvert.id)
            time.sleep(1)
            trading_client.close_position(ordre.symbole)
            statut_execution = f"✅ VENTE TOTALE IA : {ordre.symbole} ({signe}{pl_pct}% / {signe}{pl_usd}$)"

# --- 8. ACTUALISATION DU PORTEFEUILLE & RAPPORT TELEGRAM ---
if statut_execution and statut_execution.startswith("✅"):
    time.sleep(2)

compte_ajour = trading_client.get_account()
equity_ajour = float(compte_ajour.equity)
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
        f"📊 MON PORTEFEUILLE ({round(valeur_investie_ajour, 2)}$ / {EXPOSITION_MAX_TOTALE}$ | P&L latent: {signe_tot}{round(gain_total_usd, 2)}$) :\n"
        + "\n".join(lignes_positions)
    )
else:
    bloc_portefeuille = f"📊 MON PORTEFEUILLE : Aucune action détenue (0$ / {EXPOSITION_MAX_TOTALE}$)"

bloc_ventes_auto = "\n".join(alertes_ventes_auto) + "\n" if alertes_ventes_auto else ""

if alertes_ventes_auto or (statut_execution and "VENTE" in statut_execution):
    entete = "🚨 ALERTE VENTE EXÉCUTÉE"
    detail_action = f"{bloc_ventes_auto}{statut_execution or 'Vente déclenchée par Take-Profit / Stop-Loss'}"
elif statut_execution:
    entete = "⚡ ALERTE TRADING STRATÈGE"
    detail_action = statut_execution
else:
    entete = f"⏸️ ANALYSE MARCHÉ (HOLD - {ordre.symbole} | Conv. {conviction_bornee}/10)"
    detail_action = "Aucune opération exécutée"

# --- 9. BILAN DE CLÔTURE SPÉCIAL (SI HEURE DE PARIS >= 21h40) ---
heure_paris = datetime.now(ZoneInfo("Europe/Paris"))
bloc_cloture = ""

if heure_paris.hour == 21 and heure_paris.minute >= 40:
    pnl_jour_usd = round(equity_ajour - last_equity, 2)
    pnl_jour_pct = round(((equity_ajour - last_equity) / last_equity) * 100, 2) if last_equity > 0 else 0.0
    pnl_depuis_debut = round(equity_ajour - 100000.0, 2)
    signe_j = "+" if pnl_jour_usd >= 0 else ""
    signe_d = "+" if pnl_depuis_debut >= 0 else ""
    
    # Compte les ventes clôturées sur la journée
    debut_journee_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    ordres_jour = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=debut_journee_utc))
    nb_achats_jour = sum(1 for o in ordres_jour if o.side == OrderSide.BUY and str(o.status).lower().endswith("filled"))
    nb_ventes_jour = sum(1 for o in ordres_jour if o.side == OrderSide.SELL and str(o.status).lower().endswith("filled"))
    
    bloc_cloture = (
        f"\n\n🏁 BILAN DE CLÔTURE DU JOUR ({heure_paris.strftime('%d/%m/%Y')})\n"
        f"• Performance du jour : {signe_j}{pnl_jour_usd}$ ({signe_j}{pnl_jour_pct}%)\n"
        f"• Activité du jour : {nb_achats_jour} achat(s) | {nb_ventes_jour} vente(s)\n"
        f"• Capital total : {round(equity_ajour, 2)}$ ({signe_d}{pnl_depuis_debut}$ vs 100 000$)"
    )

message = (
    f"{entete}\n"
    f"🌍 {radar_macro_str}\n"
    f"{detail_action}\n\n"
    f"{bloc_portefeuille}\n\n"
    f"Stratégie : {ordre.justification}"
    f"{bloc_cloture}"
)

url_tg = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
requests.post(url_tg, data={
    "chat_id": os.environ["TELEGRAM_CHAT_ID"],
    "text": message
})