"""
=============================================================
  بوت إشارات الخيارات الثنائية - Telegram Binary Options Bot
  المنصة: Pocket Option (تنفيذ يدوي)
  المطور: مخصص لـ Zoubir
=============================================================
"""

import os
import asyncio
import logging
from datetime import datetime, timezone

import pandas as pd
import pandas_ta as ta
import yfinance as yf
from telegram import Bot, Update
from telegram.ext import Application, CommandHandler, ContextTypes
from apscheduler.schedulers.asyncio import AsyncIOScheduler

# ─── إعدادات ─────────────────────────────────────────────
BOT_TOKEN  = os.getenv("BOT_TOKEN")   # من BotFather
CHANNEL_ID = os.getenv("CHANNEL_ID")  # مثال: @mysignalschannel أو -100xxxxxxxxxx
ADMIN_ID   = os.getenv("ADMIN_ID")    # معرفك الرقمي في تلغرام (اختياري)

# الأصول المتابعة (متاحة على Pocket Option)
ASSETS = {
    "EUR/USD 🇪🇺": "EURUSD=X",
    "GBP/USD 🇬🇧": "GBPUSD=X",
    "USD/JPY 🇯🇵": "JPY=X",
    "AUD/USD 🇦🇺": "AUDUSD=X",
    "USD/CAD 🇨🇦": "CAD=X",
    "BTC/USD ₿":   "BTC-USD",
    "ETH/USD Ξ":   "ETH-USD",
    "XAU/USD 🥇":  "GC=F",   # الذهب
}

INTERVAL       = "5m"   # شمعة 5 دقائق
EXPIRY_MINUTES = 5       # مدة الصفقة
MIN_CONFIDENCE = 60      # الحد الأدنى للثقة لإرسال الإشارة (%)

# ─── Logging ──────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
#  منطق الإشارات
# ═══════════════════════════════════════════════════════════

def fetch_data(ticker: str) -> pd.DataFrame | None:
    """تحميل بيانات السعر من Yahoo Finance"""
    try:
        df = yf.download(ticker, period="3d", interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 50:
            return None
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        return df
    except Exception as e:
        logger.error(f"fetch_data({ticker}): {e}")
        return None


def compute_signal(df: pd.DataFrame) -> dict | None:
    """
    استراتيجية مركّبة:
      - RSI (14)          → Oversold/Overbought
      - MACD (12/26/9)   → Crossover
      - Bollinger (20,2) → Price vs Bands
      - EMA (9/21)       → Trend direction
    """
    close = df["Close"].squeeze()

    rsi    = ta.rsi(close, length=14)
    macd_r = ta.macd(close, fast=12, slow=26, signal=9)
    bb     = ta.bbands(close, length=20, std=2)
    ema9   = ta.ema(close, length=9)
    ema21  = ta.ema(close, length=21)

    if any(x is None for x in [rsi, macd_r, bb, ema9, ema21]):
        return None

    # آخر قيم
    r      = rsi.iloc[-1]
    macd   = macd_r["MACD_12_26_9"].iloc[-1]
    sig    = macd_r["MACDs_12_26_9"].iloc[-1]
    hist   = macd_r["MACDh_12_26_9"].iloc[-1]
    price  = close.iloc[-1]
    bbu    = bb["BBU_20_2.0"].iloc[-1]
    bbl    = bb["BBL_20_2.0"].iloc[-1]
    bbm    = bb["BBM_20_2.0"].iloc[-1]
    e9     = ema9.iloc[-1]
    e21    = ema21.iloc[-1]

    # نقاط لكل اتجاه
    call_score = 0
    put_score  = 0
    reasons    = []

    # RSI
    if r < 30:
        call_score += 35
        reasons.append(f"RSI ذروة البيع ({r:.1f})")
    elif r < 45:
        call_score += 15
        reasons.append(f"RSI منخفض ({r:.1f})")
    elif r > 70:
        put_score += 35
        reasons.append(f"RSI ذروة الشراء ({r:.1f})")
    elif r > 55:
        put_score += 15
        reasons.append(f"RSI مرتفع ({r:.1f})")

    # MACD
    if macd > sig and hist > 0:
        call_score += 30
        reasons.append("MACD تقاطع صاعد")
    elif macd < sig and hist < 0:
        put_score += 30
        reasons.append("MACD تقاطع هابط")

    # Bollinger Bands
    if price <= bbl:
        call_score += 25
        reasons.append("السعر عند الحد السفلي (BB)")
    elif price <= bbm:
        call_score += 10
    elif price >= bbu:
        put_score += 25
        reasons.append("السعر عند الحد العلوي (BB)")
    elif price >= bbm:
        put_score += 10

    # EMA Trend
    if e9 > e21:
        call_score += 10
        reasons.append("EMA9 فوق EMA21 (اتجاه صاعد)")
    elif e9 < e21:
        put_score += 10
        reasons.append("EMA9 تحت EMA21 (اتجاه هابط)")

    # القرار
    if call_score > put_score:
        direction = "CALL ⬆️"
        confidence = min(call_score, 95)
    elif put_score > call_score:
        direction = "PUT ⬇️"
        confidence = min(put_score, 95)
    else:
        return None

    if confidence < MIN_CONFIDENCE:
        return None

    return {
        "direction":  direction,
        "confidence": confidence,
        "reasons":    reasons,
        "price":      price,
        "rsi":        r,
    }


# ═══════════════════════════════════════════════════════════
#  تنسيق الرسائل
# ═══════════════════════════════════════════════════════════

def confidence_bar(score: int) -> str:
    filled = score // 20
    return "🟢" * filled + "⚫" * (5 - filled)


def format_signal(symbol: str, signal: dict) -> str:
    now = datetime.now(timezone.utc).strftime("%H:%M UTC")
    bars = confidence_bar(signal["confidence"])
    reasons_txt = "\n".join(f"  ▸ {r}" for r in signal["reasons"])

    arrow = "🔴" if "PUT" in signal["direction"] else "🟢"

    return (
        f"{arrow} *إشارة جديدة*\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 الأصل: `{symbol}`\n"
        f"🕐 الوقت: {now}\n"
        f"💹 السعر: `{signal['price']:.5f}`\n"
        f"🎯 الاتجاه: *{signal['direction']}*\n"
        f"⏱ الانتهاء: *{EXPIRY_MINUTES} دقائق*\n"
        f"\n"
        f"📈 الثقة: {bars} *{signal['confidence']}%*\n"
        f"\n"
        f"🔍 *الأسباب:*\n{reasons_txt}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ _للتنفيذ يدوياً على Pocket Option_\n"
        f"_الإشارات لأغراض تعليمية فقط_"
    )


# ═══════════════════════════════════════════════════════════
#  المهام المجدولة
# ═══════════════════════════════════════════════════════════

async def run_signals(bot: Bot):
    """تشغيل دورة الإشارات على كل الأصول"""
    logger.info("🔍 فحص الإشارات...")
    sent = 0

    for symbol, ticker in ASSETS.items():
        df = fetch_data(ticker)
        if df is None:
            continue

        signal = compute_signal(df)
        if signal is None:
            continue

        msg = format_signal(symbol, signal)
        try:
            await bot.send_message(
                chat_id=CHANNEL_ID,
                text=msg,
                parse_mode="Markdown"
            )
            sent += 1
            logger.info(f"✅ إشارة مرسلة: {symbol} {signal['direction']}")
        except Exception as e:
            logger.error(f"send_message error: {e}")

        await asyncio.sleep(1.5)  # تفادي rate limit

    if sent == 0:
        logger.info("لا توجد إشارات قوية بما يكفي هذه الجولة.")
    else:
        logger.info(f"تم إرسال {sent} إشارة(ات).")


async def send_heartbeat(bot: Bot):
    """رسالة تأكيد حياة البوت كل 6 ساعات (اختيارية)"""
    if not ADMIN_ID:
        return
    try:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        await bot.send_message(
            chat_id=int(ADMIN_ID),
            text=f"✅ البوت يعمل بشكل طبيعي\n🕐 {now}"
        )
    except Exception as e:
        logger.error(f"heartbeat error: {e}")


# ═══════════════════════════════════════════════════════════
#  أوامر تلغرام
# ═══════════════════════════════════════════════════════════

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 *بوت إشارات الخيارات الثنائية*\n\n"
        "البوت يرسل إشارات CALL/PUT كل 5 دقائق تلقائياً.\n\n"
        "الأوامر:\n"
        "/status — حالة البوت\n"
        "/signal — إشارة فورية الآن\n"
        "/assets — قائمة الأصول",
        parse_mode="Markdown"
    )


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    await update.message.reply_text(
        f"✅ *البوت شغّال* 24/7\n"
        f"🕐 {now}\n"
        f"📊 أصول مراقبة: {len(ASSETS)}\n"
        f"⏱ فترة الفحص: كل {EXPIRY_MINUTES} دقائق",
        parse_mode="Markdown"
    )


async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⏳ جاري تحليل الأسواق...")
    await run_signals(context.bot)


async def cmd_assets(update: Update, context: ContextTypes.DEFAULT_TYPE):
    assets_list = "\n".join(f"  • {s}" for s in ASSETS.keys())
    await update.message.reply_text(
        f"📊 *الأصول المراقبة:*\n{assets_list}",
        parse_mode="Markdown"
    )


# ═══════════════════════════════════════════════════════════
#  نقطة الدخول
# ═══════════════════════════════════════════════════════════

def main():
    if not BOT_TOKEN:
        raise ValueError("BOT_TOKEN غير موجود في المتغيرات البيئية!")
    if not CHANNEL_ID:
        raise ValueError("CHANNEL_ID غير موجود في المتغيرات البيئية!")

    app = Application.builder().token(BOT_TOKEN).build()

    # الأوامر
    app.add_handler(CommandHandler("start",  cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("assets", cmd_assets))

    # المجدول
    scheduler = AsyncIOScheduler(timezone="UTC")

    # إشارات كل 5 دقائق
    scheduler.add_job(
        lambda: asyncio.create_task(run_signals(app.bot)),
        trigger="interval",
        minutes=EXPIRY_MINUTES,
        id="signals_job",
        replace_existing=True,
    )

    # نبضة حياة كل 6 ساعات
    scheduler.add_job(
        lambda: asyncio.create_task(send_heartbeat(app.bot)),
        trigger="interval",
        hours=6,
        id="heartbeat_job",
        replace_existing=True,
    )

    scheduler.start()

    logger.info("🚀 البوت انطلق!")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
