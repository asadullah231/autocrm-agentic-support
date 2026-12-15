"""AutoCRM Agentic Support: a WhatsApp-style sales and support agent for Pakistani wholesalers.

Shopkeepers (retailers) message the wholesaler in Roman Urdu, Urdu or English. Three agents run
on every message:
  1. Support RAG Agent        - answers from the wholesaler's knowledge base (rates, delivery,
                                udhaar / credit, payments, damaged goods, timings)
  2. Lead Qualification Agent - reads buying intent, order size, PKR budget, shop name and phone,
                                then scores the lead Hot / Warm / Cold
  3. CRM Action Agent         - deterministic code: adds qualified leads, opens support tickets
                                and drafts a WhatsApp follow-up the owner approves before sending

With an OpenRouter key (OPENROUTER_API_KEY) or an Anthropic key (ANTHROPIC_API_KEY), set as a
Streamlit secret, environment variable or in the sidebar, agents 1 and 2 use Claude. Without a
key, or if a call fails, a built-in rule engine takes over, so the app never stops working.
All rates, names and numbers in this demo are made up.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

try:  # the app must start even if the SDK is missing
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

MODEL = "claude-opus-5-5"                       # direct Anthropic API
OPENROUTER_MODEL = "anthropic/claude-opus-5.5"  # same model through OpenRouter
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HOT, WARM = 70, 40  # lead score thresholds


# ---------------------------------------------------------------------------------------------
# Knowledge bases: one per kind of wholesaler. "tags" holds the Roman Urdu / English words
# customers use, so retrieval works on "udhaar milta hai?" as well as "do you give credit?".
# ---------------------------------------------------------------------------------------------
def doc(title: str, tags: str, en: str, ur: str) -> dict:
    return {"title": title, "tags": tags, "en": en, "ur": ur}


KNOWLEDGE_BASES: dict[str, dict] = {
    "FMCG Wholesaler (Lahore)": {
        "business": "Barkat Traders",
        "city": "Lahore",
        "products": ["ghee", "oil", "atta", "cheeni", "sugar", "flour", "chawal", "rice", "daal",
                     "chai", "tea", "sabun", "soap", "biscuit"],
        "docs": [
            doc("Rate list", "rate rates price prices pricing qeemat keemat cost discount ghee oil "
                "atta cheeni sugar flour carton peti bori list",
                "Today's demo rates: banaspati ghee 16 kg tin Rs 8,400, cooking oil 5 L Rs 2,650, chakki "
                "atta 20 kg Rs 2,350, cheeni 50 kg bag Rs 7,250. 3% discount on 25+ cartons.",
                "Aaj ke demo rate: ghee 16 kg tin Rs 8,400, cooking oil 5 litre Rs 2,650, chakki atta "
                "20 kg Rs 2,350, cheeni 50 kg bori Rs 7,250. 25 carton se zyada par 3% discount."),
            doc("Delivery", "delivery deliver bhej bhejna bhejo pohanch pohanchega shipping cargo "
                "shehar city gari rider bahar",
                "Free delivery inside Lahore on orders above Rs 50,000, same or next day. Other cities "
                "by cargo in 2-4 days, freight paid by the buyer.",
                "Lahore ke andar Rs 50,000 se upar order par free delivery, usi din ya agle din. Dusre "
                "shehron mein cargo se 2-4 din, kiraya customer ka."),
            doc("Minimum order", "minimum moq least chota small quantity kamse",
                "Minimum order is Rs 20,000 or 10 cartons.",
                "Kam se kam order Rs 20,000 ya 10 carton."),
            doc("Udhaar / credit", "udhaar udhar credit baqaya balance qist installment khata khaata "
                "terms",
                "Registered shops get 15 days credit up to Rs 2 lakh after 3 cash orders. New customers "
                "pay cash or advance.",
                "Registered dukaan ko 3 cash orders ke baad 15 din ka udhaar milta hai, Rs 2 lakh tak. "
                "Naye customer cash ya advance dete hain."),
            doc("Payment", "payment pay jazzcash easypaisa bank transfer cash account paise raqam",
                "We accept cash on delivery, bank transfer, JazzCash and Easypaisa.",
                "Cash on delivery, bank transfer, JazzCash aur Easypaisa, sab chalta hai."),
            doc("Damaged or wrong goods", "kharab damage damaged toota tuta leak expire expired galat "
                "ghalat wrong return wapis replace replacement shikayat complaint",
                "Report damaged, expired or wrong items within 48 hours with a photo. We replace them "
                "in the next delivery.",
                "Kharab, expire ya galat maal 48 ghante ke andar photo ke saath batayein. Agli delivery "
                "mein badal diya jayega."),
            doc("Timings", "timing timings khula band open close hours dukan godam jumma friday itwar "
                "sunday",
                "Open Monday to Saturday, 9 am to 8 pm (Friday break 1-2:30 pm). Closed on Sunday.",
                "Peer se Hafta subah 9 se raat 8 baje tak khula hai (Jumma 1 se 2:30 break). Itwar "
                "chutti."),
        ],
    },
    "Mobile Accessories (Karachi)": {
        "business": "Star Mobile Accessories",
        "city": "Karachi",
        "products": ["charger", "chargers", "handsfree", "cable", "cables", "cover", "covers",
                     "powerbank", "airpods", "earbuds", "protector"],
        "docs": [
            doc("Rate list", "rate rates price prices pricing qeemat keemat cost discount charger "
                "handsfree cable cover power bank dozen darjan",
                "Demo wholesale rates: fast charger Rs 6,000 per dozen, handsfree Rs 2,400 per dozen, "
                "data cable Rs 1,800 per dozen, 10,000 mAh power bank Rs 2,100 each. 5% off on 20+ dozen.",
                "Demo rate: fast charger Rs 6,000 darjan, handsfree Rs 2,400 darjan, data cable Rs 1,800 "
                "darjan, 10,000 mAh power bank Rs 2,100 ka ek. 20 darjan se upar 5% discount."),
            doc("Delivery", "delivery deliver bhej bhejna bhejo pohanch shipping courier tcs leopards "
                "shehar city bahar",
                "Free next-day delivery in Karachi on orders above Rs 30,000. Other cities by TCS or "
                "Leopards in 2-3 days.",
                "Karachi mein Rs 30,000 se upar order par agle din free delivery. Dusre shehron mein TCS "
                "ya Leopards se 2-3 din."),
            doc("Check warranty", "warranty guarantee check kharab faulty defective chalta return wapis "
                "replace replacement shikayat",
                "7-day check warranty: faulty pieces are replaced if returned in original packing "
                "within 7 days.",
                "7 din ki check warranty: kharab piece original packing mein 7 din ke andar wapis "
                "karein, badal diya jayega."),
            doc("Minimum order", "minimum moq least chota small quantity",
                "Minimum order is 5 dozen, items can be mixed.",
                "Kam se kam order 5 darjan, cheezein mix kar sakte hain."),
            doc("Payment & credit", "payment pay jazzcash easypaisa bank cash advance udhaar udhar "
                "credit baqaya",
                "New customers pay 50% advance and the rest on delivery. Regular dealers get 7 days "
                "credit. Bank, JazzCash and Easypaisa accepted.",
                "Naye customer 50% advance aur baqi delivery par dete hain. Purane dealers ko 7 din ka "
                "udhaar. Bank, JazzCash aur Easypaisa chalta hai."),
            doc("Timings", "timing timings khula band open close hours dukan jumma friday itwar sunday",
                "Open Monday to Saturday, 11 am to 9 pm.",
                "Peer se Hafta subah 11 se raat 9 baje tak khula hai."),
        ],
    },
    "Textile Wholesaler (Faisalabad)": {
        "business": "Faisalabad Fabric House",
        "city": "Faisalabad",
        "products": ["lawn", "cotton", "khaddar", "suit", "suits", "kapra", "fabric", "linen"],
        "docs": [
            doc("Rate list", "rate rates price prices pricing qeemat keemat cost discount lawn suit "
                "cotton khaddar than meter metre kapra",
                "Demo rates: 3-piece lawn suit Rs 1,850, cotton wash & wear Rs 380 per metre, khaddar "
                "Rs 520 per metre (1 than = 40 m). 4% off on 50+ suits.",
                "Demo rate: 3-piece lawn suit Rs 1,850, cotton wash & wear Rs 380 meter, khaddar Rs 520 "
                "meter (1 than = 40 meter). 50 suit se upar 4% discount."),
            doc("Minimum order", "minimum moq least chota small quantity design",
                "Minimum 1 than (40 m) per design, or 20 suits.",
                "Har design ka kam se kam 1 than (40 meter), ya 20 suit."),
            doc("Delivery", "delivery deliver bhej bhejna bhejo pohanch shipping cargo shehar city "
                "bahar pickup",
                "Same-day pickup or delivery in Faisalabad. Other cities by cargo in 2-3 days.",
                "Faisalabad mein usi din pickup ya delivery. Dusre shehron mein cargo se 2-3 din."),
            doc("Custom prints", "custom design print printing branding label apna bulk",
                "Custom prints from 500 suits, ready 3-4 weeks after the design is approved.",
                "Apna design 500 suit se shuru, design pass hone ke 3-4 hafte baad tayyar."),
            doc("Payment & credit", "payment pay jazzcash easypaisa bank advance udhaar udhar credit "
                "baqaya",
                "30% advance on custom orders. Regular shops get 30 days credit after approval. Bank "
                "transfer, JazzCash and Easypaisa accepted.",
                "Custom order par 30% advance. Purani dukaanon ko approval ke baad 30 din ka udhaar. "
                "Bank, JazzCash aur Easypaisa chalta hai."),
            doc("Faulty cloth", "kharab damage defect faulty rang color colour shade galat ghalat "
                "wrong return wapis replace shikayat",
                "Report colour or weaving faults within 3 days of delivery; faulty pieces are replaced.",
                "Rang ya bunai ki kharabi delivery ke 3 din ke andar batayein, kharab piece badal diya "
                "jayega."),
        ],
    },
}

# ---------------------------------------------------------------------------------------------
# Rule engine vocabulary (Roman Urdu + English). Matched on whole words.
# ---------------------------------------------------------------------------------------------
BUY_WORDS = ["chahiye", "chahye", "chahiay", "lena hai", "leni hai", "lene hain", "order dena",
             "order karna", "order", "bhej do", "bhej dein", "bhejo", "bhijwa", "mangwana",
             "mangwani", "mangwane", "khareedna", "kharidna", "book", "booking", "supply", "stock",
             "quotation", "quote", "buy", "purchase", "need", "i want", "we want", "interested"]
PRICE_WORDS = ["rate", "rates", "rate list", "price", "prices", "pricing", "qeemat", "keemat",
               "kitne ka", "kitne ki", "kitne ke", "kitne mein", "discount", "cost", "how much"]
URGENT_WORDS = ["aaj", "kal", "abhi", "foran", "fori", "jaldi", "urgent", "asap", "today",
                "tomorrow", "this week", "is hafte", "immediately"]
CALLBACK_WORDS = ["call karo", "call karein", "call kar", "phone karo", "phone karein", "call me",
                  "callback", "call back"]
HUMAN_WORDS = ["malik se", "seth se", "owner se", "insaan se", "bande se", "banday se",
               "baat karni", "baat karao", "baat karwa", "human", "real person", "manager",
               "representative"] + CALLBACK_WORDS
ISSUE_WORDS = ["kharab", "toota", "tuta", "tooti", "leak", "expire", "expired", "galat", "ghalat",
               "kam aya", "kam aaya", "kam maal", "kam nikla", "nahi aya", "nahi aaya", "nahin aaya",
               "nahi pohancha", "der se", "shikayat", "complaint", "damaged", "damage", "broken",
               "refund", "paisa wapis", "paise wapis", "defective", "faulty", "missing",
               "wrong item", "charged twice", "farq", "fraud", "scam", "dhoka", "late"]
QTY_UNITS = (r"cartons?|peti|petiyan|bori|boriyan|bags?|tins?|dabb[ae]|dozen|darjan|pieces?|pcs|"
             r"kg|than|suits?|units?|metres?|meters?")
STOP_WORDS = set(
    "a an the is are am i you we to of for and or in on at my me your our it this that do does can "
    "could would will with what how when where which who please hi hello hey thanks thank "
    "hai hain ka ki ke ko se mein me aur ya kya bhai jee ji sahab mera meri mujhe aap ap hum yeh ye "
    "wo woh kar karo do de dein ho hun hoon tha thi bhi to tak hi order".split())
# Common Urdu-script words mapped to the Roman Urdu the rule engine knows (Claude reads Urdu itself).
URDU_WORDS = {"ریٹ": "rate", "قیمت": "qeemat", "گھی": "ghee", "تیل": "oil", "آٹا": "atta",
              "چینی": "cheeni", "ادھار": "udhaar", "ڈیلیوری": "delivery", "خراب": "kharab",
              "چاہیے": "chahiye", "آرڈر": "order", "کارٹن": "carton", "بوری": "bori", "بجٹ": "budget",
              "لاکھ": "lakh", "ہزار": "hazar", "مالک": "malik se", "بات": "baat karni",
              "شکایت": "shikayat", "واپس": "wapis", "ٹوٹا": "toota", "لیک": "leak", "کل": "kal",
              "آج": "aaj", "جلدی": "jaldi", "ادائیگی": "payment", "جاز": "jazzcash", "اوقات": "timing"}
UR_MARKERS = {"hai", "hain", "ka", "ki", "ke", "kya", "kitne", "kitna", "chahiye", "bhai", "mera",
              "meri", "mujhe", "aap", "ap", "kab", "nahi", "nahin", "hun", "hoon", "karo", "karein",
              "kar", "yaar", "bhej", "lena", "milta", "milega", "se", "mein", "aur", "ko", "wala",
              "raha", "rahe", "gaya", "aye", "aaye", "tak", "din", "baat", "kal", "aaj", "jee", "ji"}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s-]{8,14}\d)")
BUDGET_RE = re.compile(
    r"(?:\bbudget(?:\s+(?:is|of|hai|tak))?\s*:?\s*(?:rs\.?|pkr|\$)?|\b(?:rs\.?|pkr)|\$)\s*"
    r"(\d[\d,]*(?:\.\d+)?)\s*(k|hazar|hazaar|thousand|lakh|lac|crore|cr)?\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(hazar|hazaar|thousand|lakh|lac|crore)\b",
                       re.IGNORECASE)
MULTIPLIER = {"k": 1e3, "hazar": 1e3, "hazaar": 1e3, "thousand": 1e3, "lakh": 1e5, "lac": 1e5,
              "crore": 1e7, "cr": 1e7}
QTY_RE = re.compile(rf"\b(\d[\d,]*)\s*({QTY_UNITS})\b", re.IGNORECASE)
NAME_PATTERNS = [
    re.compile(r"(?i)\b(?:mera naam|my name is|name is|naam)\s*(?:hai|is|:)?\s+([a-z]+(?:\s+[a-z]+)?)"),
    re.compile(r"\b(?i:i am|i'm|this is|main)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)"),
]
NAME_TAIL = {"hai", "hun", "hoon", "from", "se", "ka", "ki", "aur", "and", "bol", "here"}
NOT_NAMES = {"interested", "looking", "ready", "bhi", "ne", "to", "yahan", "planning", "not", "very",
             "trying", "from", "ek", "aik", "apna", "shop", "store"}
SHOP_RE = re.compile(
    r"\b((?:[A-Za-z]+\s){1,2}(?:kiryana store|karyana store|general store|medical store|kiryana|"
    r"karyana|store|traders|mart|agency|enterprises|mobile shop|cloth house))\b", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------
# Helpers and state
# ---------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def romanize(text: str) -> str:
    """Appends Roman Urdu equivalents of known Urdu-script words, so rules also read Urdu."""
    extra = [roman for urdu, roman in URDU_WORDS.items() if urdu in text]
    digits = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    return digits + (" " + " ".join(extra) if extra else "")


def contains(text: str, words: list[str]) -> list[str]:
    low = text.lower()
    return [w for w in words if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low)]


def language(text: str) -> str:
    """'ur' for Urdu script or Roman Urdu, else 'en'. Replies follow the customer's language."""
    if re.search(r"[؀-ۿ]", text):
        return "ur"
    return "ur" if len(set(re.findall(r"[a-z]+", text.lower())) & UR_MARKERS) >= 2 else "en"


def init_state() -> None:
    if "ready" in st.session_state:
        return
    st.session_state.ready = True
    st.session_state.messages = []  # current visitor's chat
    st.session_state.visitor = new_visitor()
    st.session_state.past_conversations = 3  # mock history
    st.session_state.leads = [
        {"Lead ID": "L-101", "Customer Name": "Hamza Ali", "Shop / City": "Hamza Kiryana, Shahdara",
         "Contact": "+92 300 0000101", "Intent Score": 88, "Lead Category": "Hot",
         "Status": "Call today", "Order": "40 carton ghee", "Budget": "Rs 340,000",
         "Updated": "2026-12-14 09:12"},
        {"Lead ID": "L-102", "Customer Name": "Nadia Bibi", "Shop / City": "Nadia General Store, Gujranwala",
         "Contact": "+92 321 0000102", "Intent Score": 58, "Lead Category": "Warm",
         "Status": "Send rate list", "Order": "10 bori cheeni", "Budget": "-",
         "Updated": "2026-12-14 10:40"},
        {"Lead ID": "L-103", "Customer Name": "Imran Qureshi", "Shop / City": "Qureshi Mart, Kasur",
         "Contact": "+92 333 0000103", "Intent Score": 24, "Lead Category": "Cold",
         "Status": "Newsletter", "Order": "-", "Budget": "-", "Updated": "2026-12-13 17:05"},
    ]
    st.session_state.tickets = [
        {"Ticket ID": "TKT-1001", "Customer": "Bilal Traders", "Issue": "5 tin ghee leak ho kar aaye",
         "Priority": "High", "Status": "Open", "Created": "2026-12-14 08:30"},
        {"Ticket ID": "TKT-1002", "Customer": "Sana Store",
         "Issue": "Baqaya hisaab mein farq, malik se baat karni hai", "Priority": "Medium",
         "Status": "Open", "Created": "2026-12-13 19:45"},
    ]
    st.session_state.followups = []  # WhatsApp drafts waiting for the owner's approval
    st.session_state.next_lead = 104
    st.session_state.next_ticket = 1003


def new_visitor() -> dict:
    return {"name": "", "shop": "", "email": "", "phone": "", "budget": "", "order": "",
            "score": 0, "lead_id": None, "ticket_id": None}


# ---------------------------------------------------------------------------------------------
# Agent 1: Support RAG Agent
# ---------------------------------------------------------------------------------------------
def tokens(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP_WORDS or w.isdigit():
            continue
        out.add(w)
        if len(w) > 4 and w.endswith("s"):
            out.add(w[:-1])
    return out


def retrieve(query: str, kb: dict, k: int = 2) -> list[dict]:
    """Keyword retrieval over the knowledge base: title and tag words count double."""
    q = tokens(query)
    scored = []
    for d in kb["docs"]:
        score = 2 * len(q & tokens(d["title"] + " " + d["tags"])) + len(q & tokens(d["en"]))
        if score >= 2:
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return []
    best = scored[0][0]
    return [d for s, d in scored[:k] if s * 2 >= best]


def support_rules(message: str, kb: dict, docs: list[dict], lead: dict, lang: str) -> str:
    low = message.lower()
    if re.fullmatch(r"\s*(hi|hello|hey|salam|slam|aoa|assalam\S*(\s+o\s*alaikum)?|asalam\S*)\W*\s*", low):
        return (f"Wa alaikum assalam! {kb['business']} mein khush aamdeed. Rate, delivery, udhaar ya "
                "order ke baare mein poochein." if lang == "ur" else
                f"Hello and welcome to {kb['business']}! Ask me about rates, delivery, credit or "
                "your order.")
    if docs:
        key = "ur" if lang == "ur" else "en"
        lines = [f"**{d['title']}:** {d[key]}" for d in docs]
        head = "Yeh rahi maloomat:" if lang == "ur" else "Here is what I found:"
        return head + "\n\n" + "\n\n".join(lines)
    if lead["intent_score"] >= WARM:
        return ("Shukriya! Aap ki inquiry note kar li hai. Aaj ka rate list aur delivery ki tafseel "
                "hamari team bhej degi." if lang == "ur" else
                "Thanks for your interest! Our team will send today's rate list and delivery details.")
    if lead.get("needs_human"):
        return ("Aap ki baat samajh gaye. Hamari team ka banda aap se raabta karega."
                if lang == "ur" else "Understood. A member of our team will get in touch with you.")
    return ("Yeh maloomat abhi mere paas nahi hai. Apna naam aur number bhej dein, hamari team raabta "
            "karegi, ya 'malik se baat karni hai' likhein." if lang == "ur" else
            "I don't have that detail yet. Share your name and phone number and our team will "
            "contact you, or type 'talk to a human'.")


def support_llm(client, message: str, history: list[dict], kb: dict, docs: list[dict]) -> str:
    context = "\n".join(f"- {d['title']}: {d['en']}" for d in (docs or kb["docs"]))
    system = (
        f"You are the WhatsApp sales and support assistant of {kb['business']}, a wholesale "
        f"business in {kb['city']}, Pakistan. Customers are shopkeepers. Reply in the customer's "
        "own language and script: Roman Urdu if they write Roman Urdu, Urdu script if they write "
        "Urdu, English if they write English. Answer ONLY from the knowledge base below; prices are "
        "in PKR (Rs). If the answer is not there, say so briefly and offer to connect them with the "
        "owner. Be warm, short and practical, like a good shop manager on WhatsApp (at most 4 "
        "sentences). Never invent rates, stock, policies or order details. If they want to order "
        "and have not shared a phone number and shop name, ask for them."
        "\n\nKNOWLEDGE BASE:\n" + context
    )
    turns = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    turns.append({"role": "user", "content": message})
    text = call_claude(client, system, turns, max_tokens=600).strip()
    if not text:
        raise ValueError("empty support reply")
    return text


# ---------------------------------------------------------------------------------------------
# Agent 2: Lead Qualification Agent
# ---------------------------------------------------------------------------------------------
LEAD_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Person's name, or empty string"},
        "shop": {"type": "string", "description": "Shop or business name (and area), or empty"},
        "email": {"type": "string", "description": "Email, or empty string"},
        "phone": {"type": "string", "description": "Phone number as written, or empty string"},
        "budget": {"type": "string", "description": "Budget as 'Rs 400,000' (convert lakh/hazar), or empty"},
        "order": {"type": "string", "description": "Items and quantities wanted, e.g. '50 carton ghee', or empty"},
        "buying_intent": {"type": "string", "enum": ["high", "medium", "low", "none"]},
        "intent_score": {"type": "integer", "description": "0-100 likelihood to place an order soon"},
        "needs_human": {"type": "boolean",
                        "description": "True if they ask for the owner or a person, or report damaged, "
                                       "missing, wrong or expired goods, a billing difference or any "
                                       "issue the bot cannot solve"},
        "issue_summary": {"type": "string", "description": "One line for a support ticket, or empty"},
    },
    "required": ["name", "shop", "email", "phone", "budget", "order", "buying_intent",
                 "intent_score", "needs_human", "issue_summary"],
    "additionalProperties": False,
}


def parse_budget(message: str) -> str:
    m = BUDGET_RE.search(message) or AMOUNT_RE.search(message)
    if not m:
        return ""
    try:
        value = float(m.group(1).replace(",", "")) * MULTIPLIER.get((m.group(2) or "").lower(), 1)
    except ValueError:
        return ""
    if value < 100:
        return ""
    return f"${int(value):,}" if "$" in m.group(0) else f"Rs {int(value):,}"


def parse_name(message: str) -> str:
    for pattern in NAME_PATTERNS:
        m = pattern.search(message)
        if not m:
            continue
        words = [w for w in m.group(1).split() if w.lower() not in NAME_TAIL]
        if words and words[0].lower() not in NOT_NAMES:
            return " ".join(w.capitalize() for w in words)
    return ""


def qualify_rules(message: str, kb: dict) -> dict:
    found: dict = {"name": parse_name(message), "shop": "", "email": "", "phone": "",
                   "budget": parse_budget(message), "order": "", "signals": []}
    if m := EMAIL_RE.search(message):
        found["email"] = m.group(0).rstrip(".")
    if m := PHONE_RE.search(message):
        if 10 <= len(re.sub(r"\D", "", m.group(0))) <= 15:
            found["phone"] = m.group(0).strip()
    if m := SHOP_RE.search(message):
        shop = m.group(1).strip()
        if shop.split()[0].lower() not in {"mera", "meri", "my", "our", "the", "apna", "aap", "is"}:
            found["shop"] = shop.title()

    buy, price = contains(message, BUY_WORDS), contains(message, PRICE_WORDS)
    urgent, issue = contains(message, URGENT_WORDS), contains(message, ISSUE_WORDS)
    human = contains(message, HUMAN_WORDS)
    qty = QTY_RE.search(message)
    if issue:  # "mera order kharab aaya" is support, not a new sale
        buy, urgent, qty = [], [], None
    if qty:
        product = next((p for p in kb["products"] if contains(message, [p])), "")
        found["order"] = f"{qty.group(1)} {qty.group(2).lower()} {product}".strip()

    score = 0
    if buy:
        score += 35
        found["signals"].append("buying words: " + ", ".join(buy[:3]))
    if qty:
        score += 10
        found["signals"].append(f"bulk quantity: {found['order']}")
    if price:
        score += 15
        found["signals"].append("asked for rates")
    if found["budget"]:
        score += 20
        found["signals"].append(f"budget: {found['budget']}")
    if found["email"] or found["phone"]:
        score += 15
        found["signals"].append("contact shared")
    if urgent:
        score += 15
        found["signals"].append("urgency: " + ", ".join(urgent[:2]))
    if (buy or qty) and not issue and set(human) <= set(CALLBACK_WORDS):
        if human:
            found["signals"].append("asked for a sales callback")
        human = []  # "call karo" from a buyer is a sales callback (lead), not a support ticket
    found["intent_score"] = min(score, 100)
    found["needs_human"] = bool(human or issue)
    found["issue_summary"] = message.strip()[:120] if found["needs_human"] else ""
    if human:
        found["signals"].append("asked for a person")
    if issue:
        found["signals"].append("issue: " + ", ".join(issue[:3]))
    return found


def qualify_llm(client, message: str, history: list[dict], kb: dict) -> dict:
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    system = (
        f"You are the lead qualification agent of {kb['business']}, a wholesaler in {kb['city']}, "
        "Pakistan. Customers are shopkeepers writing in Roman Urdu, Urdu or English. From the latest "
        "message (with recent context) extract name, shop name, phone, email, PKR budget (convert "
        "lakh / hazar to rupees), the order (items and quantities) and buying intent. Score intent "
        "0-100: 70+ means ready to order soon (quantity, budget or urgency given), 40-69 interested "
        "(asking rates for specific items), below 40 browsing or support only. Only extract details "
        "the customer actually wrote. Set needs_human for requests to talk to the owner or a person, "
        "damaged / leaking / expired / wrong / missing goods, billing differences, or anything the "
        "bot cannot resolve."
    )
    user = f"Recent conversation:\n{convo or '(none)'}\n\nLatest customer message:\n{message}"
    text = call_claude(client, system, [{"role": "user", "content": user}], max_tokens=500,
                       schema=LEAD_SCHEMA).strip()
    if text.startswith("```"):  # tolerate a fenced JSON reply
        text = text.strip("`").removeprefix("json").strip()
    data = json.loads(text)
    data["intent_score"] = max(0, min(100, int(data.get("intent_score", 0))))
    return data


def merge_lead(rules: dict, llm: dict | None) -> dict:
    """Rules always run; the LLM result, when valid, refines them."""
    out = dict(rules)
    if llm:
        for key in ("name", "shop", "email", "phone", "budget", "order", "issue_summary"):
            if str(llm.get(key, "")).strip():
                out[key] = str(llm[key]).strip()
        if out["email"] and not EMAIL_RE.fullmatch(out["email"]):
            out["email"] = rules["email"]  # never trust a malformed email
        out["intent_score"] = max(llm["intent_score"], rules["intent_score"] // 2)
        out["needs_human"] = bool(llm.get("needs_human")) or rules["needs_human"]
        out["signals"] = rules["signals"] + [f"AI intent: {llm.get('buying_intent', '?')}"]
    return out


def category(score: int) -> str:
    return "Hot" if score >= HOT else "Warm" if score >= WARM else "Cold"


# ---------------------------------------------------------------------------------------------
# Agent 3: CRM Action Agent (deterministic: the CRM is only ever changed by code)
# ---------------------------------------------------------------------------------------------
def whatsapp_number(contact: str) -> str:
    digits = re.sub(r"\D", "", contact)
    if digits.startswith("0") and len(digits) == 11:
        digits = "92" + digits[1:]
    return digits if 11 <= len(digits) <= 15 else ""


def followup_text(v: dict, cat: str, kb: dict) -> str:
    who = (v["name"].split()[0] + " ji") if v["name"] else "ji"
    if cat == "Hot":
        order = v["order"] or "order"
        return (f"Assalam o Alaikum {who}! {kb['business']} se. Aap ki {order} ki inquiry mil gayi hai. "
                "Aaj ke rate par order confirm kar dein to kal tak delivery ho jayegi. Shukriya!")
    return (f"Assalam o Alaikum {who}! {kb['business']} ka aaj ka rate list hazir hai. Kuch bhi "
            "chahiye ho to isi number par message kar dein. Shukriya!")


def crm_actions(lead: dict, kb: dict) -> list[str]:
    s, v = st.session_state, st.session_state.visitor
    actions: list[str] = []
    for key in ("name", "shop", "email", "phone", "budget", "order"):
        if lead.get(key):
            v[key] = lead[key]
    v["score"] = max(v["score"], lead["intent_score"])  # intent over the whole conversation
    cat, contact = category(v["score"]), v["phone"] or v["email"]

    if contact and cat in ("Hot", "Warm"):
        row = {"Customer Name": v["name"] or "WhatsApp customer", "Shop / City": v["shop"] or "-",
               "Contact": contact, "Intent Score": v["score"], "Lead Category": cat,
               "Status": "Call today" if cat == "Hot" else "Send rate list",
               "Order": v["order"] or "-", "Budget": v["budget"] or "-", "Updated": now()}
        existing = next((r for r in s.leads if r["Lead ID"] == v["lead_id"]), None)
        if existing:
            existing.update(row)
            actions.append(f"Updated lead {v['lead_id']} ({cat}, score {v['score']})")
        else:
            v["lead_id"] = f"L-{s.next_lead}"
            s.next_lead += 1
            s.leads.insert(0, {"Lead ID": v["lead_id"], **row})
            actions.append(f"Added {cat} lead {v['lead_id']} to the CRM")
        draft = {"Lead ID": v["lead_id"], "To": contact, "Text": followup_text(v, cat, kb),
                 "WhatsApp": whatsapp_number(v["phone"])}
        old = next((f for f in s.followups if f["Lead ID"] == v["lead_id"]), None)
        if old:
            old.update(draft)
        else:
            s.followups.insert(0, draft)
            actions.append(f"Drafted WhatsApp follow-up for {v['lead_id']} (waits for owner approval)")
    elif cat == "Hot":
        actions.append("Ready to order but no phone yet: bot asks for name, shop and number")

    if lead.get("needs_human"):
        issue = lead.get("issue_summary") or "Customer asked to talk to the owner"
        serious = contains(issue, ISSUE_WORDS + URGENT_WORDS)
        existing = next((t for t in s.tickets if t["Ticket ID"] == v["ticket_id"]), None)
        if existing:
            existing["Issue"] = issue[:120]
            actions.append(f"Updated ticket {v['ticket_id']}")
        else:
            v["ticket_id"] = f"TKT-{s.next_ticket}"
            s.next_ticket += 1
            s.tickets.insert(0, {"Ticket ID": v["ticket_id"],
                                 "Customer": v["shop"] or v["name"] or "WhatsApp customer",
                                 "Issue": issue[:120], "Priority": "High" if serious else "Medium",
                                 "Status": "Open", "Created": now()})
            actions.append(f"Opened support ticket {v['ticket_id']}")
    return actions


# ---------------------------------------------------------------------------------------------
# Model clients: OpenRouter or the Anthropic API
# ---------------------------------------------------------------------------------------------
def secret(name: str) -> str:
    try:
        value = str(st.secrets.get(name, "")).strip()
    except Exception:  # no secrets file is fine
        value = ""
    return value or os.environ.get(name, "").strip()


def api_key() -> tuple[str, str]:
    """Returns (provider, key). provider is "openrouter", "anthropic" or "" for none."""
    key = st.session_state.get("sidebar_key", "").strip()
    if key:
        return ("openrouter" if key.startswith("sk-or-") else "anthropic"), key
    if key := secret("OPENROUTER_API_KEY"):
        return "openrouter", key
    if key := secret("ANTHROPIC_API_KEY"):
        return "anthropic", key
    return "", ""


class OpenRouterClient:
    def __init__(self, key: str, model: str):
        self.key, self.model = key, model


@st.cache_resource(show_spinner=False)
def make_anthropic_client(key: str):
    return anthropic.Anthropic(api_key=key, timeout=30.0, max_retries=1)


def get_client():
    provider, key = api_key()
    if not key or (provider == "anthropic" and anthropic is None):
        return None
    try:
        if provider == "openrouter":  # plain object, rebuilt each run (not cached)
            return OpenRouterClient(key, secret("OPENROUTER_MODEL") or OPENROUTER_MODEL)
        return make_anthropic_client(key)
    except Exception:
        return None


def engine_name(client) -> str:
    if client is None:
        return "Rule engine"
    if isinstance(client, OpenRouterClient):
        return f"Claude via OpenRouter ({client.model})"
    return f"Claude ({MODEL})"


def call_openrouter(client: OpenRouterClient, system: str, messages: list[dict], max_tokens: int,
                    schema: dict | None) -> str:
    body: dict = {"model": client.model, "max_tokens": max_tokens,
                  "messages": [{"role": "system", "content": system}] + messages}
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "lead", "strict": True, "schema": schema}}
    r = requests.post(OPENROUTER_URL, json=body, timeout=45, headers={
        "Authorization": f"Bearer {client.key}", "X-Title": "AutoCRM Agentic Support"})
    r.raise_for_status()
    choice = r.json()["choices"][0]
    if choice.get("finish_reason") in ("content_filter", "refusal"):
        raise RuntimeError("model declined")
    return choice["message"].get("content") or ""


def call_claude(client, system: str, messages: list[dict], max_tokens: int,
                schema: dict | None = None) -> str:
    """One model call; returns the reply text. Any failure raises, and the caller falls back."""
    if isinstance(client, OpenRouterClient):
        return call_openrouter(client, system, messages, max_tokens, schema)
    output_config: dict = {"effort": "low"}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        # Passed as raw body fields so the call works across SDK versions.
        extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
        extra_body={"output_config": output_config, "fallbacks": "default"},
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("model declined")
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


# ---------------------------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------------------------
def orchestrate(message: str, kb: dict) -> tuple[str, dict]:
    history = st.session_state.messages[:-1]  # the new message is already appended
    lang = language(message)
    readable = romanize(message)  # rules read Urdu script through this; Claude gets the original
    docs = retrieve(readable, kb)
    rules = qualify_rules(readable, kb)
    client = get_client()
    mode, errors, llm_lead, reply = engine_name(client), [], None, None

    if client is not None:
        with ThreadPoolExecutor(max_workers=2) as pool:  # agents 1 and 2 in parallel
            f_support = pool.submit(support_llm, client, message, history, kb, docs)
            f_lead = pool.submit(qualify_llm, client, message, history, kb)
            try:
                reply = f_support.result()
            except Exception as exc:
                errors.append(f"Support agent fell back to rules ({type(exc).__name__})")
            try:
                llm_lead = f_lead.result()
            except Exception as exc:
                errors.append(f"Lead agent fell back to rules ({type(exc).__name__})")

    lead = merge_lead(rules, llm_lead)
    if reply is None:
        reply = support_rules(message, kb, docs, lead, lang)
    actions = crm_actions(lead, kb)

    v, ur = st.session_state.visitor, lang == "ur"
    contact = v["phone"] or v["email"]
    if any(a.startswith("Added") for a in actions):
        first = f" {v['name'].split()[0]}" if v["name"] else ""
        reply += (f"\n\nShukriya{first}! Aap ki order inquiry sales team ko bhej di hai. Woh "
                  f"**{contact}** par jaldi raabta karenge." if ur else
                  f"\n\nThanks{first}! I've passed your order to our sales team. They will contact "
                  f"you at **{contact}** shortly.")
    if v["ticket_id"] and lead["needs_human"]:
        tail = ("." if contact else (": apna number bhej dein taake hum raabta kar saken." if ur
                                     else ": please share your phone number so we can reach you."))
        reply += (f"\n\nAap ki shikayat ka ticket **{v['ticket_id']}** ban gaya hai. Hamari team jaldi "
                  "raabta karegi" + tail if ur else
                  f"\n\nI've opened support ticket **{v['ticket_id']}**. Our team will contact you "
                  "shortly" + tail)
    elif category(v["score"]) == "Hot" and not contact and client is None:
        reply += ("\n\nOrder pakka karne ke liye apna naam, dukaan ka naam aur number bhej dein."
                  if ur else "\n\nTo confirm the order, please share your name, shop name and phone.")

    trace = {
        "mode": mode,
        "language": "Roman Urdu / Urdu" if ur else "English",
        "Agent 1 - Support RAG": [d["title"] for d in docs] or ["no matching article"],
        "Agent 2 - Lead Qualification": {
            "score": lead["intent_score"], "conversation score": v["score"],
            "category": category(v["score"]), "needs human": lead["needs_human"],
            "signals": lead["signals"] or ["none"],
        },
        "Agent 3 - CRM Actions": actions or ["no CRM change"],
        "notes": errors,
    }
    return reply, trace


# ---------------------------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------------------------
def render_trace(trace: dict) -> None:
    with st.expander("Agent trace", expanded=False):
        st.caption(f"Engine: {trace['mode']} · Language: {trace.get('language', '-')}")
        st.markdown("**Agent 1 - Support RAG:** " + ", ".join(trace["Agent 1 - Support RAG"]))
        q = trace["Agent 2 - Lead Qualification"]
        st.markdown(f"**Agent 2 - Lead Qualification:** score {q['score']} this message, "
                    f"{q['conversation score']} overall ({q['category']}); "
                    f"needs human: {'yes' if q['needs human'] else 'no'}")
        st.caption("Signals: " + "; ".join(q["signals"]))
        st.markdown("**Agent 3 - CRM Actions:** " + "; ".join(trace["Agent 3 - CRM Actions"]))
        for note in trace["notes"]:
            st.caption(note)


def color_category(value: str) -> str:
    return {"Hot": "background-color:#ffe3e3;color:#c92a2a;font-weight:600",
            "Warm": "background-color:#fff3bf;color:#a06000;font-weight:600",
            "Cold": "background-color:#e7f5ff;color:#1864ab"}.get(value, "")


ERROR_TRACE = {"mode": "error", "Agent 1 - Support RAG": ["-"],
               "Agent 2 - Lead Qualification": {"score": 0, "conversation score": 0,
                                                "category": "Cold", "needs human": False,
                                                "signals": ["-"]},
               "Agent 3 - CRM Actions": ["-"]}


def main() -> None:
    st.set_page_config(page_title="AutoCRM Agentic Support", page_icon="🤖", layout="wide")
    init_state()
    st.markdown(
        "<style>[data-testid='stMetricLabel'] *{white-space:normal!important;"
        "overflow:visible!important;text-overflow:clip!important}</style>",
        unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Settings")
        business_type = st.selectbox("Wholesaler", list(KNOWLEDGE_BASES), key="business_type")
        kb = KNOWLEDGE_BASES[business_type]
        st.text_input("OpenRouter or Anthropic API key (optional)", type="password", key="sidebar_key",
                      help="Leave empty to use the built-in rule engine. On Streamlit Cloud, set "
                           "OPENROUTER_API_KEY (or ANTHROPIC_API_KEY) in the app's Secrets instead.")
        client = get_client()
        st.caption("AI engine: " + (engine_name(client) if client else "built-in rule engine"))
        if st.button("➕ New customer chat", width="stretch"):
            if st.session_state.messages:
                st.session_state.past_conversations += 1
            st.session_state.messages = []
            st.session_state.visitor = new_visitor()
            st.rerun()
        st.divider()
        st.markdown("**Try these:**")
        st.caption("• Assalam o alaikum, ghee ka rate kya hai?\n\n"
                   "• Lahore se bahar delivery kitne din mein hoti hai?\n\n"
                   "• Bhai 50 carton ghee chahiye kal tak, budget 4 lakh. Mera naam Ali Raza, "
                   "Raza Kiryana Store, 0300 0001234\n\n"
                   "• Udhaar milta hai?\n\n"
                   "• 5 tin leak ho kar aaye hain, malik se baat karni hai\n\n"
                   "• Do you deliver to Multan?")
        st.caption("Demo data: all rates, names and numbers are made up.")

    st.title("🤖 AutoCRM Agentic Support")
    st.caption(f"WhatsApp-style sales and support agent for **{kb['business']}** ({kb['city']}). "
               "Shopkeepers chat in Roman Urdu, Urdu or English; three agents answer, qualify the "
               "lead and update the CRM: Support RAG → Lead Qualification → CRM Action.")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("💬 Customer Chat")
        chat = st.container(height=520, border=True)
        with chat:
            with st.chat_message("assistant"):
                st.markdown(f"Assalam o Alaikum! {kb['business']} mein khush aamdeed. Rate, delivery, "
                            "udhaar ya order ke baare mein poochein. *(Roman Urdu, Urdu or English)*")
            for m in st.session_state.messages:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    if m.get("trace"):
                        render_trace(m["trace"])
        prompt = st.chat_input("Message likhein... (Roman Urdu, Urdu or English)")
        if prompt and prompt.strip():
            text = prompt.strip()[:2000]
            st.session_state.messages.append({"role": "user", "content": text})
            with chat:
                with st.chat_message("user"):
                    st.markdown(text)
                with st.chat_message("assistant"):
                    with st.spinner("Agents kaam kar rahe hain..."):
                        try:
                            reply, trace = orchestrate(text, kb)
                        except Exception as exc:  # last line of defence: never crash
                            reply = ("Maazrat, kuch masla aa gaya. Dobara likhein, ya 'malik se baat "
                                     "karni hai' likhein, hum ticket bana denge.")
                            trace = {**ERROR_TRACE, "notes": [type(exc).__name__]}
                    st.markdown(reply)
                    render_trace(trace)
            st.session_state.messages.append({"role": "assistant", "content": reply, "trace": trace})

    with right:
        st.subheader("📊 Live CRM & Lead Triage")
        s = st.session_state
        conversations = s.past_conversations + (1 if s.messages else 0)
        hot = sum(1 for r in s.leads if r["Lead Category"] == "Hot")
        open_tickets = sum(1 for t in s.tickets if t["Status"] == "Open")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Conversations", conversations)
        c2.metric("Qualified Hot Leads", hot)
        c3.metric("Open Tickets", open_tickets)

        st.markdown("**🎯 Lead Database**")
        leads = pd.DataFrame(s.leads)[["Customer Name", "Contact", "Intent Score", "Lead Category",
                                       "Status", "Shop / City", "Order", "Budget", "Lead ID"]]
        st.dataframe(
            leads.style.map(color_category, subset=["Lead Category"]),
            hide_index=True, width="stretch",
            column_config={"Intent Score": st.column_config.ProgressColumn(
                "Intent Score", min_value=0, max_value=100, format="%d")},
        )

        st.markdown("**🎫 Support Ticket Log**")
        st.dataframe(pd.DataFrame(s.tickets), hide_index=True, width="stretch")

        st.markdown("**📲 WhatsApp follow-ups** (owner approves before sending)")
        if not s.followups:
            st.caption("Drafts for new Hot and Warm leads appear here.")
        for f in s.followups:
            with st.container(border=True):
                st.caption(f"{f['Lead ID']} → {f['To']}")
                st.code(f["Text"], language=None, wrap_lines=True)
                if f["WhatsApp"]:
                    st.link_button("Open in WhatsApp", key=f"wa_{f['Lead ID']}",
                                   url=f"https://wa.me/{f['WhatsApp']}?text={quote(f['Text'])}")

        v = s.visitor
        st.markdown("**👤 Current customer**")
        st.caption(f"Name: {v['name'] or '-'} · Shop: {v['shop'] or '-'} · "
                   f"Contact: {v['phone'] or v['email'] or '-'} · Order: {v['order'] or '-'} · "
                   f"Score: {v['score']} ({category(v['score'])}) · "
                   f"Lead: {v['lead_id'] or '-'} · Ticket: {v['ticket_id'] or '-'}")


main()
