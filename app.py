"""AutoCRM Agentic Support: AI customer support chat with a live lead and ticket CRM.

Three agents run on every customer message:
  1. Support RAG Agent       - answers from the built-in knowledge base
  2. Lead Qualification Agent - detects buying intent, contact details, budget, lead score
  3. CRM Action Agent        - deterministic code: adds qualified leads, opens support tickets

With an OpenRouter key (OPENROUTER_API_KEY) or an Anthropic key (ANTHROPIC_API_KEY), set as a
Streamlit secret, environment variable or in the sidebar, agents 1 and 2 use Claude. Without a key, or if a call fails, a built-in rule engine takes over, so
the app keeps working during evaluation.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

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
# Knowledge base (one per business type, so the demo fits e-commerce, agencies and local shops)
# ---------------------------------------------------------------------------------------------
KNOWLEDGE_BASES: dict[str, dict] = {
    "E-commerce Store": {
        "business": "NovaMart Online Store",
        "docs": [
            ("Pricing", "Our products range from $15 to $450. Bulk orders of 20+ units get 12% off. "
             "Seasonal sale: 10% off with code NOVA10 until the end of the month."),
            ("Shipping", "Free shipping on orders over $50. Standard delivery takes 3-5 business days, "
             "express delivery 1-2 days for $9.99. We ship nationwide and to 25 countries."),
            ("Returns & refunds", "Returns are accepted within 30 days in original packaging. Refunds reach "
             "the original payment method within 5-7 business days after we receive the item."),
            ("Order tracking", "A tracking link is emailed as soon as the order ships. You can also track "
             "it under My Orders with your order number."),
            ("Payment methods", "We accept Visa, Mastercard, PayPal, bank transfer and cash on delivery."),
            ("Warranty", "Electronics carry a 1-year warranty against manufacturing defects."),
            ("Support hours", "Human support is available Monday to Saturday, 9 am to 9 pm."),
        ],
    },
    "B2B Agency": {
        "business": "Brightline Digital Agency",
        "docs": [
            ("Services", "We offer website development, e-commerce stores, SEO, paid ads management, "
             "social media marketing and AI chatbot integration."),
            ("Pricing", "Websites start at $1,500. E-commerce stores start at $3,000. SEO retainers start "
             "at $800 per month and paid ads management at $600 per month plus ad spend."),
            ("Process & timeline", "Discovery call, proposal within 48 hours, then delivery: a standard "
             "website takes 3-4 weeks, an e-commerce store 5-8 weeks."),
            ("Free consultation", "We offer a free 30-minute strategy call. Share your email or phone and "
             "a consultant will reach out within one business day."),
            ("Contracts & payment", "Projects are billed 50% upfront and 50% on delivery. Retainers are "
             "monthly with a 3-month minimum."),
            ("Support & maintenance", "Every project includes 30 days of free support. Maintenance plans "
             "start at $150 per month."),
        ],
    },
    "Local Business": {
        "business": "CityCare Dental Clinic",
        "docs": [
            ("Services & pricing", "Checkup and cleaning $60, teeth whitening $250, fillings from $90, "
             "root canal from $400, braces consultation free."),
            ("Opening hours", "Open Monday to Saturday, 10 am to 8 pm. Closed on Sundays."),
            ("Appointments", "Book by sharing your name and phone number. Same-day appointments are "
             "often available before 2 pm."),
            ("Location & parking", "We are on Main Boulevard, Block C, with free parking for patients."),
            ("Payment & insurance", "We accept cash, cards and most major insurance plans. Installment "
             "plans are available for treatments above $300."),
            ("Emergencies", "For severe pain or swelling, ask for a human and we will call you back "
             "within 15 minutes during opening hours."),
        ],
    },
}

# ---------------------------------------------------------------------------------------------
# Rule engine vocabulary
# ---------------------------------------------------------------------------------------------
BUY_WORDS = ["buy", "purchase", "order", "subscribe", "sign up", "signup", "hire", "book",
             "interested", "want to start", "get started", "need a", "looking for", "proposal",
             "quote", "demo", "contract", "appointment", "deal", "i need", "we need", "need one",
             "i want", "we want", "do you build", "can you build", "do you offer", "can you make"]
PRICE_WORDS = ["price", "pricing", "cost", "how much", "rate", "plan", "package", "discount", "bulk"]
URGENT_WORDS = ["asap", "urgent", "today", "this week", "immediately", "right away", "tomorrow"]
HUMAN_WORDS = ["human", "real person", "agent", "representative", "manager", "talk to someone",
               "speak to someone", "call me", "callback", "call back", "supervisor"]
ISSUE_WORDS = ["refund", "broken", "damaged", "not working", "doesn't work", "complaint", "late",
               "never arrived", "not received", "wrong item", "charged twice", "cancel my order",
               "defective", "missing", "pain", "swelling", "angry", "scam"]
STOP_WORDS = set("a an the is are am i you we to of for and or in on at my me your our it this that "
                 "do does can could would will with what how when where which who please hi hello "
                 "hey thanks thank".split())

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s-]{8,14}\d)")
BUDGET_RE = re.compile(
    r"(?:\$|usd|rs\.?|pkr|budget(?: is| of)?:?)\s*([\d,]+(?:\.\d+)?)\s*(k|thousand|lac|lakh|m)?",
    re.IGNORECASE)
NAME_RE = re.compile(r"\b(?i:my name is|i am|i'm|this is|name:)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)")
NOT_NAMES = {"Interested", "Looking", "Planning", "Not", "Very", "Here", "Ready", "Trying", "From"}
# Words that mean the same thing for retrieval
SYNONYMS = {"price": "pricing", "prices": "pricing", "cost": "pricing", "costs": "pricing",
            "rate": "pricing", "rates": "pricing", "fee": "pricing", "fees": "pricing",
            "charge": "pricing", "much": "pricing", "ship": "shipping", "delivery": "shipping",
            "deliver": "shipping", "arrive": "shipping", "return": "returns", "refund": "returns",
            "refunds": "returns", "exchange": "returns", "track": "tracking", "pay": "payment",
            "card": "payment", "cod": "payment", "hour": "hours", "open": "hours", "timing": "hours",
            "book": "appointments", "appointment": "appointments", "insurance": "payment",
            "seo": "services", "website": "services", "ads": "services", "marketing": "services",
            "store": "services", "build": "services", "timeline": "process", "long": "process"}


# ---------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def init_state() -> None:
    if "ready" in st.session_state:
        return
    st.session_state.ready = True
    st.session_state.messages = []  # current visitor's chat
    st.session_state.visitor = new_visitor()
    st.session_state.past_conversations = 3  # mock history
    st.session_state.leads = [
        {"Lead ID": "L-101", "Customer Name": "Ayesha Khan", "Contact": "ayesha.k@example.com",
         "Intent Score": 88, "Lead Category": "Hot", "Status": "New - sales follow-up",
         "Budget": "$3,000", "Updated": "2026-12-14 09:12"},
        {"Lead ID": "L-102", "Customer Name": "Bilal Ahmed", "Contact": "+92 300 0000001",
         "Intent Score": 55, "Lead Category": "Warm", "Status": "Nurture",
         "Budget": "-", "Updated": "2026-12-14 10:40"},
        {"Lead ID": "L-103", "Customer Name": "Sara Malik", "Contact": "sara.m@example.com",
         "Intent Score": 25, "Lead Category": "Cold", "Status": "Newsletter",
         "Budget": "-", "Updated": "2026-12-13 17:05"},
    ]
    st.session_state.tickets = [
        {"Ticket ID": "TKT-1001", "Customer": "Usman Tariq", "Issue": "Order arrived damaged, wants refund",
         "Priority": "High", "Status": "Open", "Created": "2026-12-14 08:30"},
        {"Ticket ID": "TKT-1002", "Customer": "Hina Raza", "Issue": "Asked to speak to a manager about billing",
         "Priority": "Medium", "Status": "Open", "Created": "2026-12-13 19:45"},
    ]
    st.session_state.next_lead = 104
    st.session_state.next_ticket = 1003


def new_visitor() -> dict:
    return {"name": "", "email": "", "phone": "", "budget": "", "score": 0,
            "lead_id": None, "ticket_id": None}


# ---------------------------------------------------------------------------------------------
# Agent 1: Support RAG Agent
# ---------------------------------------------------------------------------------------------
def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for w in words:
        if w in STOP_WORDS or w.isdigit():
            continue
        out.add(SYNONYMS.get(w, w))
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return out


def retrieve(query: str, kb: dict, k: int = 2) -> list[tuple[str, str]]:
    """Keyword-overlap retrieval over the knowledge base (title words count double)."""
    q = tokens(query)
    scored = []
    for title, body in kb["docs"]:
        score = 2 * len(q & tokens(title)) + len(q & tokens(body))
        if score:
            scored.append((score, title, body))
    scored.sort(reverse=True)
    return [(t, b) for _, t, b in scored[:k]]


def support_rules(message: str, kb: dict, docs: list[tuple[str, str]], lead: dict) -> str:
    if lead["intent_score"] >= WARM and not docs:
        return ("Thanks for your interest! I can share pricing, delivery and service details, and "
                "our team can prepare a personalised offer for you.")
    if re.fullmatch(r"\s*(hi|hello|hey|salam|assalam.*|aoa)\W*\s*", message.lower()):
        return (f"Hello and welcome to {kb['business']}! I can help with pricing, services, "
                "delivery, returns and more. What can I do for you?")
    if not docs:
        return ("I don't have that detail in my knowledge base. I can connect you with our team: "
                "just share your email or phone number, or type 'talk to a human'.")
    lines = [f"**{title}:** {body}" for title, body in docs]
    return "Here is what I found:\n\n" + "\n\n".join(lines)


def support_llm(client, message: str, history: list[dict], kb: dict,
                docs: list[tuple[str, str]]) -> str:
    context = "\n".join(f"- {t}: {b}" for t, b in (docs or kb["docs"]))
    system = (
        f"You are the customer support assistant of {kb['business']}. Answer ONLY from the "
        "knowledge base below. If the answer is not there, say so briefly and offer to connect "
        "the customer with a human. Be warm and concise (at most 4 sentences). Reply in the "
        "customer's language. Never invent prices, policies or order details. If the customer "
        "shows buying interest and has not shared contact details, invite them to share an email "
        "or phone number.\n\nKNOWLEDGE BASE:\n" + context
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
        "name": {"type": "string", "description": "Customer name, or empty string if unknown"},
        "email": {"type": "string", "description": "Email, or empty string"},
        "phone": {"type": "string", "description": "Phone number, or empty string"},
        "budget": {"type": "string", "description": "Budget as stated, or empty string"},
        "buying_intent": {"type": "string", "enum": ["high", "medium", "low", "none"]},
        "intent_score": {"type": "integer", "description": "0-100 likelihood to buy soon"},
        "needs_human": {"type": "boolean",
                        "description": "True if the customer asks for a person or has a complaint, "
                                       "refund, damaged order or other issue the bot cannot solve"},
        "issue_summary": {"type": "string", "description": "One line for a support ticket, or empty"},
    },
    "required": ["name", "email", "phone", "budget", "buying_intent", "intent_score",
                 "needs_human", "issue_summary"],
    "additionalProperties": False,
}


def contains(text: str, words: list[str]) -> list[str]:
    low = text.lower()
    return [w for w in words if w in low]


def qualify_rules(message: str) -> dict:
    found: dict = {"name": "", "email": "", "phone": "", "budget": "", "signals": []}
    if m := EMAIL_RE.search(message):
        found["email"] = m.group(0).rstrip(".")
    if m := PHONE_RE.search(message):
        digits = re.sub(r"\D", "", m.group(0))
        if 10 <= len(digits) <= 15:
            found["phone"] = m.group(0).strip()
    if (m := NAME_RE.search(message)) and m.group(1).split()[0] not in NOT_NAMES:
        found["name"] = m.group(1)
    if m := BUDGET_RE.search(message):
        found["budget"] = m.group(0).strip()

    score = 0
    buy, price, urgent = contains(message, BUY_WORDS), contains(message, PRICE_WORDS), contains(message, URGENT_WORDS)
    if contains(message, ISSUE_WORDS):  # "my order arrived damaged" is support, not buying
        buy = [w for w in buy if w not in ("order", "i want", "we want", "i need", "we need")]
        urgent = []
    if buy:
        score += 35
        found["signals"].append("buying words: " + ", ".join(buy[:3]))
    if price:
        score += 15
        found["signals"].append("pricing question")
    if found["budget"]:
        score += 20
        found["signals"].append("budget shared")
    if found["email"] or found["phone"]:
        score += 15
        found["signals"].append("contact shared")
    if urgent:
        score += 15
        found["signals"].append("urgency")
    human, issue = contains(message, HUMAN_WORDS), contains(message, ISSUE_WORDS)
    if buy and not issue and set(human) <= {"call me", "callback", "call back"}:
        human = []  # "call me" from a buyer is a sales callback (lead), not a support ticket
        if contains(message, ["call me", "callback", "call back"]):
            found["signals"].append("asked for a sales callback")
    found["intent_score"] = min(score, 100)
    found["needs_human"] = bool(human or issue)
    found["issue_summary"] = message.strip()[:120] if found["needs_human"] else ""
    if human:
        found["signals"].append("asked for a human")
    if issue:
        found["signals"].append("issue: " + ", ".join(issue[:3]))
    return found


def qualify_llm(client, message: str, history: list[dict]) -> dict:
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    system = (
        "You are a lead qualification agent for a sales and support team. Read the latest "
        "customer message (with recent context) and extract contact details, budget and buying "
        "intent. Score intent 0-100: 70+ means ready to buy or book soon, 40-69 interested, below "
        "40 browsing or support only. Only extract details the customer actually wrote. Set "
        "needs_human for requests for a person, complaints, refunds, damaged or missing orders, "
        "billing disputes or anything the support bot cannot resolve."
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
        for key in ("name", "email", "phone", "budget", "issue_summary"):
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
def crm_actions(lead: dict) -> list[str]:
    s, v = st.session_state, st.session_state.visitor
    actions: list[str] = []
    for key in ("name", "email", "phone", "budget"):
        if lead.get(key):
            v[key] = lead[key]
    v["score"] = max(v["score"], lead["intent_score"])  # intent over the whole conversation
    cat, contact = category(v["score"]), v["email"] or v["phone"]

    if contact and cat in ("Hot", "Warm"):
        row = {"Customer Name": v["name"] or "Website visitor", "Contact": contact,
               "Intent Score": v["score"], "Lead Category": cat,
               "Status": "New - sales follow-up" if cat == "Hot" else "Nurture",
               "Budget": v["budget"] or "-", "Updated": now()}
        existing = next((r for r in s.leads if r["Lead ID"] == v["lead_id"]), None)
        if existing:
            existing.update(row)
            actions.append(f"Updated lead {v['lead_id']} ({cat}, score {v['score']})")
        else:
            v["lead_id"] = f"L-{s.next_lead}"
            s.next_lead += 1
            s.leads.insert(0, {"Lead ID": v["lead_id"], **row})
            actions.append(f"Added {cat} lead {v['lead_id']} to the CRM")
    elif cat == "Hot":
        actions.append("High intent but no contact yet: bot asks for email or phone")

    if lead.get("needs_human"):
        issue = lead.get("issue_summary") or "Customer asked for human support"
        urgent = contains(issue, ISSUE_WORDS + URGENT_WORDS)
        existing = next((t for t in s.tickets if t["Ticket ID"] == v["ticket_id"]), None)
        if existing:
            existing["Issue"] = issue[:120]
            actions.append(f"Updated ticket {v['ticket_id']}")
        else:
            v["ticket_id"] = f"TKT-{s.next_ticket}"
            s.next_ticket += 1
            s.tickets.insert(0, {"Ticket ID": v["ticket_id"], "Customer": v["name"] or "Website visitor",
                                 "Issue": issue[:120], "Priority": "High" if urgent else "Medium",
                                 "Status": "Open", "Created": now()})
            actions.append(f"Opened support ticket {v['ticket_id']}")
    return actions


# ---------------------------------------------------------------------------------------------
# Claude client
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
    docs = retrieve(message, kb)
    rules = qualify_rules(message)
    client = get_client()
    mode, errors, llm_lead, reply = "Rule engine", [], None, None

    if client is not None:
        mode = engine_name(client)
        with ThreadPoolExecutor(max_workers=2) as pool:  # agents 1 and 2 in parallel
            f_support = pool.submit(support_llm, client, message, history, kb, docs)
            f_lead = pool.submit(qualify_llm, client, message, history)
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
        reply = support_rules(message, kb, docs, lead)
    actions = crm_actions(lead)

    v = st.session_state.visitor
    if any(a.startswith("Added") for a in actions):
        who = f", {v['name'].split()[0]}" if v["name"] else ""
        reply += (f"\n\nThanks{who}! I've shared your request with our sales team. They will contact "
                  f"you at **{v['email'] or v['phone']}** shortly.")
    if v["ticket_id"] and lead["needs_human"]:
        reply += (f"\n\nI've created support ticket **{v['ticket_id']}**. A member of our team will "
                  "contact you shortly" + ("." if (v["email"] or v["phone"]) else
                                           ": please share your email or phone so we can reach you."))
    elif category(v["score"]) == "Hot" and not (v["email"] or v["phone"]) and client is None:
        reply += "\n\nWould you like a personalised quote? Share your email or phone and our team will reach out."

    trace = {
        "mode": mode,
        "Agent 1 - Support RAG": [t for t, _ in docs] or ["no matching article"],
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
        st.caption(f"Engine: {trace['mode']}")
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


def main() -> None:
    st.set_page_config(page_title="AutoCRM Agentic Support", page_icon="🤖", layout="wide")
    init_state()
    st.markdown(
        "<style>[data-testid='stMetricLabel'] *{white-space:normal!important;"
        "overflow:visible!important;text-overflow:clip!important}</style>",
        unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Settings")
        business_type = st.selectbox("Business type", list(KNOWLEDGE_BASES), key="business_type")
        kb = KNOWLEDGE_BASES[business_type]
        st.text_input("OpenRouter or Anthropic API key (optional)", type="password", key="sidebar_key",
                      help="Leave empty to use the built-in rule engine. On Streamlit Cloud, set "
                           "OPENROUTER_API_KEY (or ANTHROPIC_API_KEY) in the app's Secrets instead.")
        client = get_client()
        st.caption("AI engine: " + (engine_name(client) if client else "built-in rule engine"))
        if st.button("➕ New visitor conversation", width="stretch"):
            if st.session_state.messages:
                st.session_state.past_conversations += 1
            st.session_state.messages = []
            st.session_state.visitor = new_visitor()
            st.rerun()
        st.divider()
        st.markdown("**Try these:**")
        st.caption("• What are your prices?\n\n• How long does shipping take?\n\n"
                   "• I want to buy 30 units this week, budget $2000. I'm Ali, ali@example.com\n\n"
                   "• My order arrived damaged, I want a refund\n\n• Can I talk to a human?")

    st.title("🤖 AutoCRM Agentic Support")
    st.caption(f"24/7 AI support for **{kb['business']}** with automatic lead qualification "
               "and ticketing. Support RAG Agent → Lead Qualification Agent → CRM Action Agent.")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("💬 Customer Chat")
        chat = st.container(height=520, border=True)
        with chat:
            with st.chat_message("assistant"):
                st.markdown(f"Hi! I'm the {kb['business']} assistant. Ask me about prices, "
                            "services, delivery or returns, or tell me what you need.")
            for m in st.session_state.messages:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    if m.get("trace"):
                        render_trace(m["trace"])
        prompt = st.chat_input("Type your message...")
        if prompt and prompt.strip():
            text = prompt.strip()[:2000]
            st.session_state.messages.append({"role": "user", "content": text})
            with chat:
                with st.chat_message("user"):
                    st.markdown(text)
                with st.chat_message("assistant"):
                    with st.spinner("Agents working..."):
                        try:
                            reply, trace = orchestrate(text, kb)
                        except Exception as exc:  # last line of defence: never crash
                            reply = ("Sorry, something went wrong on my side. Please try again, or "
                                     "type 'talk to a human' and we will open a ticket.")
                            trace = {"mode": "error", "Agent 1 - Support RAG": ["-"],
                                     "Agent 2 - Lead Qualification": {
                                         "score": 0, "conversation score": 0, "category": "Cold",
                                         "needs human": False, "signals": ["-"]},
                                     "Agent 3 - CRM Actions": ["-"],
                                     "notes": [f"{type(exc).__name__}"]}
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
        leads = pd.DataFrame(s.leads)[["Customer Name", "Contact", "Intent Score",
                                       "Lead Category", "Status", "Budget", "Lead ID"]]
        st.dataframe(
            leads.style.map(color_category, subset=["Lead Category"]),
            hide_index=True, width="stretch",
            column_config={"Intent Score": st.column_config.ProgressColumn(
                "Intent Score", min_value=0, max_value=100, format="%d")},
        )

        st.markdown("**🎫 Support Ticket Log**")
        st.dataframe(pd.DataFrame(s.tickets), hide_index=True, width="stretch")

        v = s.visitor
        st.markdown("**👤 Current visitor**")
        st.caption(f"Name: {v['name'] or '-'} · Contact: {v['email'] or v['phone'] or '-'} · "
                   f"Score: {v['score']} ({category(v['score'])}) · "
                   f"Lead: {v['lead_id'] or '-'} · Ticket: {v['ticket_id'] or '-'}")


main()
