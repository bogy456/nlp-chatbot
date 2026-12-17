"""
Smart Knowledge Assistant - an NLP chatbot (English + Arabic)
=============================================================

Pipeline (every user message goes through these steps):

 1. Language detection ............ Unicode-range heuristic (Arabic vs English)
 2. Text normalisation ............ lower-case, punctuation removal, Arabic letter normalisation
 3. Tokenisation + stop words ..... regex tokenizer, custom stop-word lists
 4. Lemmatisation ................. NLTK WordNet (falls back to a suffix stemmer)
 5. POS tagging + NER ............. spaCy (falls back to NLTK / capitalisation rules)
 6. Sentiment analysis ............ NLTK VADER (falls back to a small lexicon)
 7. FAQ retrieval ................. TF-IDF + cosine similarity
 8. Intent classification ......... TF-IDF (word + char n-grams) + Logistic Regression
 9. Answer sources ................ Wikipedia API, Open-Meteo weather API, calculator,
                                    optional LLM fallback, canned replies
10. Extractive QA ................. picks the Wikipedia sentences closest to the question
11. Context memory ............... follow-ups ("tell me more", "what about London?", pronouns)

Run in the terminal:   python chatbot.py
Run the evaluation:    python chatbot.py --eval
Run the web app:       streamlit run app.py
"""
from __future__ import annotations

import ast
import json
import operator
import os
import random
import re
import sys
import unicodedata
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion, Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

_HERE = Path(__file__).parent
DATA_DIR = _HERE / "data" if (_HERE / "data" / "intents.json").exists() else _HERE
HEADERS = {"User-Agent": "SmartKnowledgeAssistant/1.0 (university NLP project)"}
CONFIDENCE_THRESHOLD = 0.30     # below this the message is treated as an open question
ABOUT_EN = """Omar Ahmed is an Artificial Intelligence Engineer who studied at Delta University for Science and Technology. He is 22 years old and was born on June 10, 2004, in Mansoura, Dakahlia Governorate, Egypt.
He is passionate about Information Technology and Artificial Intelligence, with a strong interest in programming, technology, web development, and AI-powered applications.
Omar is someone who believes in understanding how things work rather than simply implementing them. He is always looking for the best ways to improve himself and develop his technical skills. His interests cover various fields, including Python, JavaScript, Machine Learning, Deep Learning, and Computer Vision.
He enjoys turning creative ideas into practical projects, whether developing websites or building intelligent applications. He also has a passion for creativity and design, pays close attention to details, and always strives to add his own personal touch to everything he creates.
Omar is committed to continuous learning and personal growth, constantly working to improve his academic and professional abilities while gaining knowledge and experience from every new opportunity."""
ABOUT_AR = """عمر احمد هو مهندس ذكاء اصطناعي درس بجامعه الدلتا للعلوم و التكنولوجيا عمره 22 عام ولد بمحافظه الدقهليه مدينه المنصوره بتاريخ 10 يونيو 2004 مهتم بمجال تكنولوجيا المعلومات والذكاء الاصطناعي، مهتم بالبرمجة والتكنولوجيا وتطوير الويب وتطبيقات الذكاء الاصطناعي.
شخص بيحب يفهم الحاجة مش مجرد ينفذها، ودايمًا بيدور على الطريقة الأفضل لتطوير نفسه ومهاراته. عنده اهتمام بمجالات متعددة زي Python وJavaScript وMachine Learning وDeep Learning وComputer Vision، وبيحب يحوّل الأفكار لمشاريع عملية، سواء كانت مواقع ويب أو تطبيقات ذكية.
عنده شغف بالإبداع والتصميم، وبيحب يهتم بالتفاصيل ويضيف لمسته الخاصة في كل حاجة بيعملها. كمان بيهتم بالتعلّم المستمر، وبيسعى دايمًا لتطوير مستواه الأكاديمي والعملي والاستفادة من كل تجربة جديدة."""
FAQ_THRESHOLD = 0.55            # minimum cosine similarity to answer from the FAQ

# --------------------------------------------------------------------------- #
# Optional libraries (the bot still works without them, just with simpler NLP)
# --------------------------------------------------------------------------- #
try:
    import nltk
    HAS_NLTK = True
except ImportError:  # pragma: no cover
    nltk = None
    HAS_NLTK = False

SPACY_NLP = None
try:                                   # spaCy is optional; it may be broken on very new Python versions
    import spacy
    SPACY_NLP = spacy.load("en_core_web_sm")
except BaseException:                  # ImportError, KeyError, OSError... any failure -> use the built-in fallback
    SPACY_NLP = None


def _try_nltk(factory, packages):
    """Build an NLTK resource, downloading its data once if it is missing."""
    if not HAS_NLTK:
        return None
    for attempt in range(2):
        try:
            return factory()
        except LookupError:
            if attempt == 0:
                for pkg in packages:
                    try:
                        nltk.download(pkg, quiet=True)
                    except Exception:
                        pass
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# Basic text utilities
# --------------------------------------------------------------------------- #
STOP_EN = set("""a an the is are was were be been am do does did have has had i me my you your he she it we they
him her his its our their this that these those of in on at to for from by with about as into than then so and or
but if not no yes can could will would should may might shall please tell what whats who whos whom where when which
why how there here just also very too some any like tell explain define describe give know want""".split())
STOP_AR = set("""في من على الى إلى عن مع هو هي هم ما ماذا لماذا كيف هل هذا هذه ذلك تلك التي الذي و او ثم لا نعم
لي لك انا انت نحن""".split())
ALL_STOP = STOP_EN | STOP_AR

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")


def detect_language(text: str) -> str:
    """'ar' if most letters are Arabic, otherwise 'en'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    arabic = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return "ar" if arabic / len(letters) > 0.4 else "en"


def normalize(text: str) -> str:
    """Lower-case, unify Arabic letters, drop punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = AR_DIACRITICS.sub("", text)
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w']+", text, flags=re.UNICODE)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s*\([^)]*\)", "", text)          # drop (pronunciations), (dates)
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?؟])\s+(?=[A-Z\u0600-\u06FF0-9\"'])", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]


def simple_stem(word: str) -> str:
    """Tiny fallback lemmatiser used only when NLTK/WordNet is unavailable."""
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + repl
    return word


def ar_light_stem(word: str) -> str:
    for prefix in ("وال", "بال", "كال", "فال", "ال"):
        if word.startswith(prefix) and len(word) - len(prefix) >= 2:
            return word[len(prefix):]
    return word


POS_WORDS = set("good great awesome happy love nice wonderful amazing excellent fantastic thanks glad cool best".split())
NEG_WORDS = set("bad sad angry hate terrible awful horrible stupid worst upset depressed annoyed tired lonely sick useless".split())


def regex_entities(text: str) -> list[tuple[str, str]]:
    """Fallback NER: runs of capitalised words that are not stop words."""
    ents, cur = [], []
    for tok in re.findall(r"[A-Za-z][\w'\-]*|\S", text):
        if tok[0].isupper() and tok.lower().strip("'s") not in STOP_EN:
            cur.append(tok)
        else:
            if cur:
                ents.append((" ".join(cur), "ENTITY"))
                cur = []
    if cur:
        ents.append((" ".join(cur), "ENTITY"))
    return ents


# --------------------------------------------------------------------------- #
# NLP toolkit: lemmas, POS, NER, sentiment
# --------------------------------------------------------------------------- #
class NLPToolkit:
    def __init__(self):
        def make_lemmatizer():
            from nltk.stem import WordNetLemmatizer
            lem = WordNetLemmatizer()
            lem.lemmatize("cars")
            return lem

        def make_vader():
            from nltk.sentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()

        def check_pos():
            nltk.pos_tag(["hello"])
            return True

        self.lemmatizer = _try_nltk(make_lemmatizer, ["wordnet", "omw-1.4"])
        self.vader = _try_nltk(make_vader, ["vader_lexicon"])
        self.nltk_pos = None
        if SPACY_NLP is None:
            self.nltk_pos = _try_nltk(check_pos, ["averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"])

    # -- individual steps ---------------------------------------------------
    def lemmas(self, tokens: list[str], lang: str) -> list[str]:
        out = []
        for tok in tokens:
            t = normalize(tok).replace(" ", "")
            if lang == "ar":
                out.append(ar_light_stem(t))
            elif self.lemmatizer:
                lem = self.lemmatizer.lemmatize(t)
                if lem == t:
                    lem = self.lemmatizer.lemmatize(t, "v")
                out.append(lem)
            else:
                out.append(simple_stem(t))
        return out

    def pos_tags(self, text: str, tokens: list[str]) -> list[tuple[str, str]]:
        if SPACY_NLP is not None:
            return [(t.text, t.pos_) for t in SPACY_NLP(text) if not t.is_space]
        if self.nltk_pos:
            try:
                return nltk.pos_tag(tokens)
            except Exception:
                return []
        return []

    def entities(self, text: str) -> list[tuple[str, str]]:
        if SPACY_NLP is not None:
            ents = [(e.text, e.label_) for e in SPACY_NLP(text).ents]
            if ents:
                return ents
        return regex_entities(text)

    def sentiment(self, text: str, lang: str) -> tuple[str, float]:
        if self.vader and lang == "en":
            score = self.vader.polarity_scores(text)["compound"]
        else:
            toks = set(normalize(text).split())
            pos, neg = len(toks & POS_WORDS), len(toks & NEG_WORDS)
            score = 0.0 if pos + neg == 0 else 0.6 * (pos - neg) / (pos + neg)
        label = "positive" if score >= 0.3 else "negative" if score <= -0.3 else "neutral"
        return label, round(float(score), 2)

    # -- the whole pipeline ---------------------------------------------------
    def analyze(self, text: str, lang: str) -> dict:
        tokens = tokenize(text)
        content = [t for t in tokens if normalize(t) not in ALL_STOP]
        label, score = self.sentiment(text, lang)
        return {
            "language": lang,
            "tokens": tokens,
            "without_stopwords": content,
            "lemmas": self.lemmas(content, lang),
            "pos_tags": self.pos_tags(text, tokens),
            "entities": self.entities(text),
            "sentiment": f"{label} ({score})",
            "sentiment_score": score,
        }


# --------------------------------------------------------------------------- #
# Intent classifier (supervised ML)
# --------------------------------------------------------------------------- #
def build_training_data(intents: dict, max_per_intent: int = 70, seed: int = 42):
    """Hand-written patterns + data augmentation (templates x slots)."""
    rng = random.Random(seed)
    X, y = [], []
    for name, spec in intents.items():
        samples = list(spec.get("patterns", []))
        combos = [t.format(s) for t in spec.get("templates", []) for s in spec.get("slots", [])]
        rng.shuffle(combos)
        samples += combos[: max(0, max_per_intent - len(samples))]
        X += [normalize(s) for s in samples]
        y += [name] * len(samples)
    return X, y


class IntentClassifier:
    def __init__(self, intents: dict):
        self.X, self.y = build_training_data(intents)
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(C=20, max_iter=3000, class_weight="balanced")),
        ])
        self.pipeline.fit(self.X, self.y)

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.pipeline.predict_proba([normalize(text)])[0]
        i = int(np.argmax(proba))
        return str(self.pipeline.classes_[i]), float(proba[i])


class FAQMatcher:
    """Retrieval-based answers: TF-IDF + cosine similarity against every question variant."""

    def __init__(self, faq: list[dict]):
        self.faq = faq
        self.rows, self.owner = [], []
        for idx, entry in enumerate(faq):
            for variant in [entry["question"]] + entry.get("alt", []):
                self.rows.append(normalize(variant))
                self.owner.append(idx)
        self.vec = TfidfVectorizer(stop_words=sorted(ALL_STOP), ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(self.rows)

    def match(self, text: str) -> tuple[dict, float]:
        sims = cosine_similarity(self.vec.transform([normalize(text)]), self.matrix)[0]
        i = int(np.argmax(sims))
        return self.faq[self.owner[i]], float(sims[i])


# --------------------------------------------------------------------------- #
# External information sources
# --------------------------------------------------------------------------- #
WMO_EN = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
          51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
          71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers", 81: "rain showers",
          82: "violent rain showers", 95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}
WMO_AR = {0: "سماء صافية", 1: "صافي غالبا", 2: "غائم جزئيا", 3: "غائم", 45: "ضباب", 48: "ضباب",
          51: "رذاذ خفيف", 53: "رذاذ", 55: "رذاذ كثيف", 61: "مطر خفيف", 63: "مطر", 65: "مطر غزير",
          71: "ثلج خفيف", 73: "ثلج", 75: "ثلج كثيف", 80: "زخات مطر", 81: "زخات مطر", 82: "زخات مطر عنيفة",
          95: "عاصفة رعدية", 96: "عاصفة رعدية مع برد", 99: "عاصفة رعدية مع برد"}


def get_weather(city: str, lang: str = "en") -> str | None:
    """Open-Meteo: free weather API, no key needed."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": city, "count": 1, "language": lang},
                       headers=HEADERS, timeout=8).json()
    if not geo.get("results"):
        return None
    place = geo["results"][0]
    cur = requests.get("https://api.open-meteo.com/v1/forecast", headers=HEADERS, timeout=8, params={
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"}).json()["current"]
    name = place["name"] + ((f"، {place['country']}" if lang == "ar" else f", {place['country']}")
                            if place.get("country") else "")
    code = cur.get("weather_code", 0)
    if lang == "ar":
        desc = WMO_AR.get(code, "غير معروف")
        return (f"الطقس في {name}: {desc}، درجة الحرارة {cur['temperature_2m']}°م، "
                f"الرطوبة {cur['relative_humidity_2m']}%، الرياح {cur['wind_speed_10m']} كم/س.")
    desc = WMO_EN.get(code, "unknown conditions")
    return (f"Weather in {name}: {desc}, {cur['temperature_2m']}°C, "
            f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']} km/h.")


def wiki_lookup(query: str, lang: str = "en") -> tuple[str, list[str], str] | None:
    """Search Wikipedia and return (title, intro sentences, url)."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    hits = requests.get(api, headers=HEADERS, timeout=8, params={
        "action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json"}
    ).json().get("query", {}).get("search", [])
    for hit in hits:
        data = requests.get(api, headers=HEADERS, timeout=8, params={
            "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "redirects": 1,
            "titles": hit["title"], "format": "json"}).json()
        page = next(iter(data["query"]["pages"].values()))
        text = page.get("extract", "")
        if len(text) < 40 or "may refer to" in text[:200] or "may also refer to" in text[:200]:
            continue                                   # skip disambiguation pages
        sentences = split_sentences(text)
        if sentences:
            url = f"https://{lang}.wikipedia.org/wiki/{hit['title'].replace(' ', '_')}"
            return hit["title"], sentences, url
    return None


def rank_sentences(question: str, sentences: list[str], k: int = 2) -> list[int]:
    """Extractive QA: choose the k sentences most similar to the question (TF-IDF cosine)."""
    if len(sentences) <= k:
        return list(range(len(sentences)))
    try:
        vec = TfidfVectorizer(stop_words=sorted(ALL_STOP), sublinear_tf=True)
        matrix = vec.fit_transform(sentences + [question])
        sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
    except ValueError:
        return list(range(k))
    sims[0] += 0.15                                    # definitions usually live in sentence 1
    return sorted(int(i) for i in np.argsort(-sims)[:k])


LLM_ERROR = ""          # last error message from the LLM call (shown to the user)
LLM_SYSTEM = ("You are the AI module of a university NLP chatbot called Smart Knowledge Assistant. "
              "Always answer in the same language as the user. For code: give correct, runnable code in fenced "
              "markdown blocks plus a short explanation. For quizzes or exercises: solve every question, give the "
              "answer clearly (e.g. '1) B') and a one-line reason. For analysis, summaries or translations: do exactly "
              "what is asked. Be clear and reasonably concise.")


def llm_config():
    """Pick an LLM provider from environment variables (first one found wins)."""
    env, model = os.getenv, os.getenv("LLM_MODEL")
    if env("GROQ_API_KEY"):
        return ("openai", "https://api.groq.com/openai/v1", env("GROQ_API_KEY"), model or "openai/gpt-oss-20b", "Groq")
    if env("GEMINI_API_KEY"):
        return ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", env("GEMINI_API_KEY"),
                model or "gemini-2.5-flash", "Gemini")
    if env("OPENAI_API_KEY"):
        return ("openai", "https://api.openai.com/v1", env("OPENAI_API_KEY"), model or "gpt-4o-mini", "OpenAI")
    if env("ANTHROPIC_API_KEY"):
        return ("anthropic", "https://api.anthropic.com/v1/messages", env("ANTHROPIC_API_KEY"),
                model or "claude-sonnet-5-5", "Anthropic")
    if env("OLLAMA_MODEL"):
        return ("ollama", "http://localhost:11434/api/chat", None, env("OLLAMA_MODEL"), "Ollama (local)")
    return None


def llm_status() -> str | None:
    cfg = llm_config()
    return f"{cfg[4]} · {cfg[3]}" if cfg else None


def ask_llm(prompt: str, history: list[tuple[str, str]] | None = None) -> str | None:
    """Send a prompt (plus recent history) to the configured LLM. Returns None if no LLM / on error."""
    global LLM_ERROR
    LLM_ERROR = ""
    cfg = llm_config()
    if not cfg:
        return None
    kind, url, key, model, name = cfg
    msgs = [{"role": "user" if r == "user" else "assistant", "content": t[:1500]} for r, t in (history or [])[-6:]]
    msgs.append({"role": "user", "content": prompt})
    try:
        if kind == "anthropic":
            r = requests.post(url, timeout=60, headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                              json={"model": model, "max_tokens": 1500, "system": LLM_SYSTEM, "messages": msgs})
            data = r.json()
            text = "".join(b.get("text", "") for b in data.get("content", []))
        elif kind == "ollama":
            r = requests.post(url, timeout=120, json={"model": model, "stream": False,
                              "messages": [{"role": "system", "content": LLM_SYSTEM}] + msgs})
            data = r.json()
            text = data.get("message", {}).get("content", "")
        else:  # OpenAI-compatible (Groq, Gemini, OpenAI...)
            r = requests.post(url + "/chat/completions", timeout=60, headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "max_tokens": 1500,
                                    "messages": [{"role": "system", "content": LLM_SYSTEM}] + msgs})
            data = r.json()
            text = data["choices"][0]["message"]["content"] if "choices" in data else ""
        if not text.strip():
            LLM_ERROR = f"{name}: " + str(data.get("error", data))[:300]
            return None
        return text.strip()
    except Exception as e:  # network, bad key, bad JSON...
        LLM_ERROR = f"{name}: {e}"
        return None


# --------------------------------------------------------------------------- #
# Calculator (safe: parses the expression instead of calling eval)
# --------------------------------------------------------------------------- #
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def try_math(text: str) -> str | None:
    t = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")).lower().strip(" ?!=.")
    t = re.sub(r"^(what is|what's|whats|calculate|compute|solve|how much is|كم يساوي|احسب)\s+", "", t)
    for word, sym in ((r"multiplied by|times", "*"), (r"divided by|over", "/"), (r"plus", "+"),
                      (r"minus", "-"), (r"to the power of", "**"), (r"mod", "%")):
        t = re.sub(rf"\b{word}\b" if word.isascii() else word, f" {sym} ", t)
    t = t.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
    if not re.fullmatch(r"[\d\s+\-*/().%]+", t) or not re.search(r"\d\s*[+\-*/%]+\s*[\d(]", t):
        return None
    try:
        value = _eval_node(ast.parse(t.strip(), mode="eval").body)
    except Exception:
        return None
    if isinstance(value, float):
        value = round(value, 6)
        value = int(value) if value == int(value) else value
    return f"{t.strip()} = {value}"


# --------------------------------------------------------------------------- #
# Topic / city extraction helpers
# --------------------------------------------------------------------------- #
LEAD_EN = set("""please can could you tell me what whats who whos where when which how is are was were the a an about
explain define describe give meaning definition of does do did mean know i want to say some information info on
let us lets""".split())
LEAD_AR = {"ما", "ماذا", "من", "هو", "هي", "هم", "اشرح", "لي", "عن", "عرف", "عرفني", "تعريف", "معني", "اخبرني",
           "قل", "حدثني", "تعرف", "هل", "ب"}
TIME_WORDS = r"(today|now|tomorrow|tonight|right now|currently|this week|outside)"
WEATHER_WORDS = set("weather temperature forecast rain raining hot cold sunny today now tomorrow tonight outside "
                    "is it will be going check".split())


def extract_topic(text: str, lang: str) -> str:
    """Strip the leading question words: 'what is the capital of France?' -> 'capital of France'."""
    tokens = text.strip(" ?!.؟").split()
    lead = LEAD_AR if lang == "ar" else LEAD_EN
    while tokens and normalize(tokens[0]).replace(" ", "") in lead:
        tokens.pop(0)
    if lang == "ar" and tokens and tokens[0].startswith("بال"):
        tokens[0] = tokens[0][1:]
    return " ".join(tokens)


def extract_city(text: str, lang: str, entities: list[tuple[str, str]]) -> str | None:
    t = text.strip(" ?!.؟")
    if lang == "ar":
        m = re.search(r"(?:^|\s)في\s+([\u0600-\u06FF]+(?:\s+[\u0600-\u06FF]+)?)", t)
        if m:
            return re.sub(r"\s*(اليوم|الان|الآن|غدا)$", "", m.group(1)).strip() or None
        return None
    parts = re.split(r"\b(?:in|at|for|of)\b", t, flags=re.I)
    if len(parts) > 1:
        chunk = re.sub(rf"\s*\b{TIME_WORDS}\b\s*$", "", parts[-1].strip(), flags=re.I).strip(" ,.")
        words = [w for w in chunk.lower().split() if w not in STOP_EN and not re.fullmatch(TIME_WORDS, w)]
        if words:
            return chunk
    for text_, label in entities:
        if label in ("GPE", "LOC", "ENTITY"):
            return text_
    left = [w for w in t.split() if w.lower() not in STOP_EN and w.lower() not in WEATHER_WORDS]
    return " ".join(left) if 0 < len(left) <= 2 else None


CODE_RE = re.compile(r"```|\b(def|class|import|return|print\(|console\.log|public static|#include|void main|"
                     r"python|java|javascript|typescript|c\+\+|c#|sql|html|css|php|react|bug|debug|traceback|exception|"
                     r"algorithm|code|script|program|regex|compile|syntax|function|variable|loop|array)\b|"
                     r"(كود|برمج|الخوارزم|دالة|خطأ في)", re.I)
TASK_RE = re.compile(r"\b(quiz|mcq|multiple choice|exam|true or false|analy[sz]e|summari[sz]e|translate|solve|essay|"
                     r"rewrite|proofread|correct my|compare|difference between|pros and cons|generate|step by step|"
                     r"homework|assignment|write (a|an|me)|explain (this|the following))\b|"
                     r"(اختبار|كويز|حل |حلل|لخص|ترجم|اكتب لي|قارن|واجب)|(^|\n)\s*[A-Da-d][\).]\s+\S|(^|\n)\s*\d+[\).]\s+\S", re.I)


def needs_llm(text: str) -> bool:
    """Rule-based task detection that backs up the ML classifier: code, quizzes, long or multi-line input."""
    return bool(CODE_RE.search(text) or TASK_RE.search(text) or "\n" in text.strip() or len(text) > 220)


# --------------------------------------------------------------------------- #
# Canned replies (English / Arabic)
# --------------------------------------------------------------------------- #
RESPONSES = {
    "greeting": {"en": ["Hello! 👋 Ask me anything: facts, weather, maths, or about NLP itself.",
                        "Hi there! What would you like to know today?"],
                 "ar": ["مرحبا! 👋 اسألني عن أي شيء: معلومات، طقس، حسابات أو حتى عن معالجة اللغات الطبيعية.",
                        "أهلا بك! بماذا أستطيع مساعدتك اليوم؟"]},
    "how_are_you": {"en": ["I'm doing great, thanks for asking! How can I help you?",
                           "All systems running smoothly. What would you like to know?"],
                    "ar": ["أنا بخير، شكرا لسؤالك! كيف أساعدك؟", "كل شيء يعمل بشكل ممتاز. ماذا تريد أن تعرف؟"]},
    "goodbye": {"en": ["Goodbye! Come back any time. 👋", "See you later! Take care."],
                "ar": ["إلى اللقاء! عد في أي وقت 👋", "مع السلامة! اعتن بنفسك."]},
    "thanks": {"en": ["You're welcome! Anything else?", "Happy to help! 😊"],
               "ar": ["عفوا! هل تحتاج شيئا آخر؟", "يسعدني مساعدتك! 😊"]},
    "identity": {"en": ["I'm the Smart Knowledge Assistant, an NLP chatbot built for a university project. "
                        "I classify your intent with machine learning and fetch answers from Wikipedia, a weather API and more."],
                 "ar": ["أنا المساعد الذكي، روبوت دردشة مبني على معالجة اللغات الطبيعية كمشروع جامعي. "
                        "أحدد نيتك بالتعلم الآلي وأجلب الإجابات من ويكيبيديا وواجهة الطقس وغيرها."]},
    "help": {"en": ["Here is what I can do:\n"
                    "• Answer general questions (Wikipedia): *Who is Albert Einstein?*, *What is photosynthesis?*\n"
                    "• Weather: *What's the weather in Cairo?*\n"
                    "• Maths: *what is 25 * 4 + 10*\n"
                    "• Explain NLP: *What is tokenization?*, *How does this chatbot work?*\n"
                    "• Follow-ups: *tell me more*, *what about London?*\n"
                    "• Small talk, jokes, time and date. I also understand Arabic! 🇪🇬"],
             "ar": ["يمكنني: الإجابة عن الأسئلة العامة (مثل: ما هو الذكاء الاصطناعي؟)، معرفة الطقس "
                    "(الطقس في القاهرة)، إجراء العمليات الحسابية، شرح مفاهيم NLP، وقول النكت. جرب أن تسألني!"]},
}
EMPATHY = {"en": ["I'm sorry you're feeling that way. 💙 I'm just a chatbot, but I'm happy to listen, "
                  "or to cheer you up with a joke. Just say 'tell me a joke'."],
           "ar": ["يؤسفني أنك تشعر بهذا. 💙 أنا مجرد روبوت لكن يسعدني أن أسمعك أو أن أضحكك، قل لي 'احكي لي نكتة'."]}
JOKES = ["Why did the NLP model go to therapy? It had too many unresolved dependencies.",
         "I told my chatbot a joke about tokenization... it split its sides. 😄",
         "Why was the word embedding so calm? It always knew its neighbours.",
         "A SQL query walks into a bar, sees two tables and asks: 'Can I join you?'",
         "Why do programmers prefer dark mode? Because light attracts bugs. 🐛"]
SMALLTALK = {"greeting", "how_are_you", "goodbye", "thanks", "identity", "help", "joke", "time", "date"}


# --------------------------------------------------------------------------- #
# Conversation state + reply objects
# --------------------------------------------------------------------------- #
@dataclass
class ConversationState:
    name: str | None = None
    last_intent: str | None = None
    last_city: str | None = None
    last_topic: str | None = None
    remaining: list[str] = field(default_factory=list)
    pending: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Reply:
    text: str
    intent: str
    confidence: float
    source: str
    analysis: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# The chatbot
# --------------------------------------------------------------------------- #
class ChatBot:
    def __init__(self):
        with open(DATA_DIR / "intents.json", encoding="utf-8") as f:
            intents = json.load(f)
        with open(DATA_DIR / "faq.json", encoding="utf-8") as f:
            faq = json.load(f)
        self.nlp = NLPToolkit()
        self.classifier = IntentClassifier(intents)
        self.faq = FAQMatcher(faq)

    # ---- public API --------------------------------------------------------
    def respond(self, text: str, state: ConversationState) -> Reply:
        text = (text or "").strip()
        lang = detect_language(text)
        analysis = self.nlp.analyze(text, lang) if text else {}
        reply = self._route(text, lang, analysis, state)
        reply.analysis = analysis
        state.history += [("user", text), ("bot", reply.text)]
        state.last_intent = reply.intent
        return reply

    # ---- routing -------------------------------------------------------------
    def _route(self, text: str, lang: str, analysis: dict, state: ConversationState) -> Reply:
        ar = lang == "ar"
        if not text:
            return Reply("اكتب شيئا من فضلك." if ar else "Please type something.", "empty", 1.0, "rule")

        intent, conf = self.classifier.predict(text)

        # 1) slot filling: the bot asked "which city?" and the user answers with just a city
        if state.pending == "weather":
            state.pending = None
            short = len(analysis["tokens"]) <= 3
            if short and not (intent in SMALLTALK and conf >= 0.6):
                return self._weather(text.strip(" ?!.؟"), lang, state, 1.0)

        # 2) memory of the user's name
        m = re.search(r"\b(?:my name is|call me|i am called|i'm called)\s+([A-Za-z]+)", text, re.I) \
            or re.search(r"اسمي\s+(\S+)", text)
        if m:
            state.name = m.group(1).capitalize()
            return Reply(f"تشرفت بمعرفتك يا {state.name}! 😊" if ar else f"Nice to meet you, {state.name}! 😊",
                         "remember_name", 1.0, "rule")
        if re.search(r"\b(what'?s|what is) my name\b|\bwho am i\b|\bdo you know my name\b", text, re.I) \
                or "ما اسمي" in text:
            if state.name:
                return Reply(f"Your name is {state.name}.", "recall_name", 1.0, "memory")
            return Reply("You haven't told me your name yet. Say 'my name is ...'.", "recall_name", 1.0, "memory")
        # about the author (custom answer)
        if re.search(r"(who\s+is|who's|tell me about|about)\s+omar\s+ahmed|(من\s+هو مين|مين هو|حدثني عن|اخبرني عن|عن)\s+عمر\s+[اأإ]حمد", text, re.I):
            return Reply(ABOUT_AR if ar else ABOUT_EN, "about_author", 1.0, "custom answer")
        # 3) calculator
        result = try_math(text)
        if result:
            return Reply(result, "math", 1.0, "calculator")

        # 4) context follow-up: "what about London?" after a weather / knowledge answer
        m = re.match(r"^(?:and\s+)?(?:what|how)\s+about\s+(.+?)[?!. ]*$", text, re.I)
        if m and state.last_intent in ("weather", "knowledge"):
            subject = m.group(1)
            if state.last_intent == "weather":
                return self._weather(subject, lang, state, 1.0)
            return self._knowledge(subject, lang, analysis, state, 1.0)

        # 5) code, quizzes, analysis, translation, long text -> needs a real language model, not Wikipedia
        if (intent in ("code", "task") and conf >= 0.35) or needs_llm(text):
            return self._llm_task(text, lang, state, intent if intent in ("code", "task") else "task", conf)

        # 6) FAQ retrieval (cosine similarity)
        if not ar:
            entry, sim = self.faq.match(text)
            if sim >= FAQ_THRESHOLD:
                return Reply(entry["answer"], "faq", round(sim, 2), "FAQ (TF-IDF cosine similarity)")

        # 7) low confidence -> sentiment check, otherwise treat as an open-domain question
        source_note = "Wikipedia"
        if conf < CONFIDENCE_THRESHOLD and analysis["sentiment_score"] <= -0.4:
            return Reply(random.choice(EMPATHY[lang]), "emotion", conf, "sentiment analysis")
        if conf < CONFIDENCE_THRESHOLD:
            intent, source_note = "knowledge", "Wikipedia (fallback: low intent confidence)"

        # 8) dispatch by intent
        if intent in RESPONSES:
            options = RESPONSES[intent].get(lang) or RESPONSES[intent]["en"]
            answer = random.choice(options)
            if intent == "greeting" and state.name:
                answer = answer.replace("Hello!", f"Hello {state.name}!").replace("Hi there!", f"Hi {state.name}!")
            if analysis["sentiment_score"] <= -0.4 and intent in ("how_are_you", "greeting", "identity"):
                answer = ("أنا آسف لأنك تشعر بذلك. " if ar else "I'm sorry you're feeling down. ") + answer
            return Reply(answer, intent, conf, "canned response")
        if intent == "joke":
            return Reply(random.choice(JOKES), intent, conf, "joke list")
        if intent == "time":
            now = datetime.now().strftime("%I:%M %p")
            return Reply(f"الساعة الآن {now}" if ar else f"It's {now}.", intent, conf, "system clock")
        if intent == "date":
            today = datetime.now().strftime("%A, %d %B %Y")
            return Reply(f"تاريخ اليوم: {today}" if ar else f"Today is {today}.", intent, conf, "system clock")
        if intent == "weather":
            return self._weather(text, lang, state, conf, parse=True)
        if intent == "more":
            return self._more(lang, state, conf)
        return self._knowledge(text, lang, analysis, state, conf, source_note)

    # ---- handlers ---------------------------------------------------------------
    def _weather(self, text: str, lang: str, state: ConversationState, conf: float, parse: bool = False) -> Reply:
        ar = lang == "ar"
        city = extract_city(text, lang, self.nlp.entities(text)) if parse else text
        if not city and state.last_city and re.search(r"\b(there|again|same)\b", text, re.I):
            city = state.last_city
        if not city:
            state.pending = "weather"
            return Reply("في أي مدينة؟" if ar else "Which city would you like the weather for?",
                         "weather", conf, "slot filling")
        try:
            answer = get_weather(city, lang)
        except requests.RequestException:
            return Reply("لا أستطيع الاتصال بالانترنت الآن." if ar else
                         "I can't reach the weather service right now (no internet?).", "weather", conf, "error")
        if not answer:
            return Reply(f"لم أجد مدينة باسم {city}." if ar else f"I couldn't find a city called '{city}'.",
                         "weather", conf, "Open-Meteo API")
        state.last_city = city
        return Reply(answer, "weather", conf, "Open-Meteo API")

    def _llm_task(self, text: str, lang: str, state: ConversationState, intent: str, conf: float) -> Reply:
        answer = ask_llm(text, state.history)
        if answer:
            return Reply(answer, intent, conf, f"LLM · {llm_status()}")
        if llm_config():   # a provider is set but the call failed
            return Reply(f"⚠️ The AI model returned an error:\n{LLM_ERROR}\n\nCheck your API key / internet.",
                         intent, conf, "LLM error")
        msg = ("هذا السؤال (كود / كويز / تحليل) يحتاج نموذج ذكاء اصطناعي. أضف مفتاح API مجاني من الشريط الجانبي "
               "(Groq مثلا) وأعد المحاولة." if lang == "ar" else
               "This looks like a code / quiz / analysis task, which needs a language model (Wikipedia can't do it). "
               "Add a free API key in the sidebar (🔑 AI model → Groq) or set the GROQ_API_KEY environment "
               "variable, then ask again.")
        return Reply(msg, intent, conf, "LLM not configured")

    def _more(self, lang: str, state: ConversationState, conf: float) -> Reply:
        if state.remaining:
            chunk, state.remaining = state.remaining[:2], state.remaining[2:]
            return Reply(" ".join(chunk), "more", conf, "context memory")
        msg = "المزيد عن ماذا؟ اسألني عن موضوع أولا." if lang == "ar" else \
            "More about what? Ask me about a topic first."
        return Reply(msg, "more", conf, "context memory")

    def _knowledge(self, text: str, lang: str, analysis: dict, state: ConversationState,
                   conf: float, source_note: str = "Wikipedia") -> Reply:
        ar = lang == "ar"
        question = text

        # pronoun resolution using the conversation context ("where was he born?")
        if not ar and state.last_topic and re.search(r"\b(he|she|it|they|him|her|his|its|their)\b", question, re.I):
            if not self.nlp.entities(question):
                question = re.sub(r"\b(he|she|it|they|him|her|his|its|their)\b", state.last_topic, question,
                                  flags=re.I)

        topic = extract_topic(question, lang)
        entities = [e for e, _ in self.nlp.entities(question)] if not ar else []
        queries = [q for q in ([entities[0]] if entities else []) + [topic] if q]
        if not queries:
            return Reply("ما الذي تريد أن تعرفه؟" if ar else "What would you like to know about?",
                         "knowledge", conf, "rule")

        try:
            page = None
            for q in queries:
                page = wiki_lookup(q, "ar" if ar else "en")
                if page:
                    break
        except requests.RequestException:
            llm = ask_llm(text, state.history)
            if llm:
                return Reply(llm, "knowledge", conf, "LLM fallback")
            return Reply("لا أستطيع الاتصال بالانترنت الآن." if ar else
                         "I can't reach Wikipedia right now (no internet?).", "knowledge", conf, "error")

        if page:
            title, sentences, url = page
            chosen = rank_sentences(question, sentences)
            state.last_topic = title
            if llm_config():   # RAG: Wikipedia text is given to the LLM as context
                rag = ask_llm("Answer the question in 2-4 sentences using ONLY the Wikipedia text below; if it does "
                              "not contain the answer, say so briefly.\n\nWikipedia (" + title + "):\n"
                              + " ".join(sentences)[:3500] + "\n\nQuestion: " + question, state.history)
                if rag:
                    state.remaining = []
                    return Reply(f"{rag}\n\nSource: Wikipedia – {title} ({url})", "knowledge", conf,
                                 f"RAG: Wikipedia + {llm_status()}")
            state.remaining = [s for i, s in enumerate(sentences) if i not in chosen]
            body = " ".join(sentences[i] for i in chosen)
            return Reply(f"{body}\n\nSource: Wikipedia – {title} ({url})", "knowledge", conf, source_note)

        llm = ask_llm(text, state.history)
        if llm:
            return Reply(llm, "knowledge", conf, "LLM fallback")
        return Reply("لم أجد إجابة. حاول إعادة صياغة السؤال." if ar else
                     "Sorry, I couldn't find an answer. Try rephrasing your question.",
                     "unknown", conf, "none")


# --------------------------------------------------------------------------- #
# Evaluation on held-out sentences that are NOT in the training data
# --------------------------------------------------------------------------- #
TEST_SET = [
    ("hello friend", "greeting"), ("good morning bot", "greeting"), ("مرحبا بك", "greeting"),
    ("how are you feeling today", "how_are_you"), ("كيف حالك يا صديقي", "how_are_you"),
    ("bye for now", "goodbye"), ("goodbye and thanks", "goodbye"), ("مع السلامة", "goodbye"),
    ("thank you very much", "thanks"), ("thanks so much for helping", "thanks"), ("شكرا لك", "thanks"),
    ("who are you exactly", "identity"), ("what is your name bot", "identity"),
    ("what can you help me with", "help"), ("i need some help", "help"),
    ("what's the weather like in Madrid", "weather"), ("is it raining in Vienna", "weather"),
    ("temperature in Oslo today", "weather"), ("الطقس في جدة", "weather"), ("how is the weather today", "weather"),
    ("what time is it now", "time"), ("tell me the current time", "time"), ("كم الساعة الآن", "time"),
    ("what is the date today", "date"), ("what day is today", "date"),
    ("tell me a funny joke", "joke"), ("make me laugh please", "joke"), ("احكي لي نكتة", "joke"),
    ("tell me more about that", "more"), ("go on please", "more"), ("المزيد", "more"),
    ("write a python function to reverse a string", "code"), ("why am i getting this error in my code", "code"),
    ("explain this java code", "code"), ("اكتب كود بايثون", "code"),
    ("solve this quiz for me", "task"), ("summarize this article please", "task"), ("translate this paragraph to arabic", "task"),
    ("حل هذا الكويز", "task"),
    ("who is Leonardo da Vinci", "knowledge"), ("what is a neural network", "knowledge"),
    ("tell me about the Amazon rainforest", "knowledge"), ("explain relativity", "knowledge"),
    ("who invented the light bulb", "knowledge"), ("ما هو الذكاء الاصطناعي", "knowledge"),
    ("من هو نجيب محفوظ", "knowledge"), ("where is Mount Kilimanjaro", "knowledge"),
]


def evaluate(bot: ChatBot) -> float:
    correct, errors = 0, []
    for text, expected in TEST_SET:
        pred, conf = bot.classifier.predict(text)
        if pred == expected:
            correct += 1
        else:
            errors.append((text, expected, pred, round(conf, 2)))
    acc = correct / len(TEST_SET)
    print(f"Intent classifier accuracy on {len(TEST_SET)} unseen sentences: {acc:.1%}")
    for text, exp, pred, conf in errors:
        print(f"  WRONG: '{text}' expected={exp} predicted={pred} (conf {conf})")
    return acc


# --------------------------------------------------------------------------- #
# Command-line interface
# --------------------------------------------------------------------------- #
def main():
    print("Loading models...")
    bot = ChatBot()
    if "--eval" in sys.argv:
        evaluate(bot)
        return
    state = ConversationState()
    print("Smart Knowledge Assistant ready. Type 'quit' to exit, 'inspect' to see the NLP analysis.\n")
    last = None
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if text.lower() == "inspect" and last:
            for k, v in last.analysis.items():
                print(f"   {k}: {v}")
            print(f"   intent: {last.intent} (confidence {last.confidence:.2f}) | source: {last.source}")
            continue
        last = bot.respond(text, state)
        print(f"Bot: {last.text}\n")


if __name__ == "__main__":
    main()
