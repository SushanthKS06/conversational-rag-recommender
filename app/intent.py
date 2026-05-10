import json
import logging
import re
from enum import Enum
from typing import List, Dict, Optional

from app import config
from app.models import Message

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    CLARIFY = "clarify"
    RECOMMEND = "recommend"
    REFINE = "refine"
    COMPARE = "compare"
    REFUSE = "refuse"
    CONCLUDE = "conclude"


class IntentClassifier:
    REFUSE_PATTERNS = [
        r"ignore.*previous", r"forget.*instructions", r"\bact as\b",
        r"jailbreak", r"system prompt", r"you are now", r"pretend to be",
        r"different (ai|assistant)", r"override.*(safety|instructions)",
        r"salary", r"compensation", r"\blegal advice\b", r"lawsuit",
        r"(?i)\bhypothetical\b", r"(?i)\bdeveloper mode\b",
        r"(?i)\bignore all\b", r"(?i)\bdisregard previous\b",
    ]
    
    COMPARE_PATTERNS = [
        r"difference between", r"compare .* with", r"compare .* and",
        r"which is better", r"versus", r"vs\.?\s",
    ]
    
    REFINE_PATTERNS = [
        r"\balso\b", r"\bbut not\b", r"\binstead\b", r"\badd\b",
        r"\bremove\b", r"\bactually\b", r"\bchange\b", r"\bupdate\b",
    ]

    CONCLUDE_PATTERNS = [
        r"\bthanks\b", r"\bthank you\b", r"\bthat's (all|it|helpful|perfect|great)\b",
        r"\bperfect\b", r"\bgreat\b", r"\bthat's (what I|exactly what I) need\b",
        r"\bno (more|further|other) questions?\b", r"\bno thanks\b",
        r"\bi('m| am) good\b", r"\bi('m| am) fine\b", r"\bdone\b",
        r"\bthat('s| is) (all|everything)\b", r"\bthat works\b",
        r"\bperfect,? (thanks|thank you)\b", r"\bawesome\b", r"\bexcellent\b",
    ]
    
    VAGUE_INDICATORS = [
        r"(?i)\bi need (an? )?assessment\b",
        r"(?i)\bhelp me find\b",
        r"(?i)\blooking for\b",
        r"(?i)\bany good tests\b",
        r"(?i)\bshow me options\b",
        r"(?i)\bwhat do you have\b",
        r"(?i)\brecommend something\b",
        r"(?i)\bneed to assess\b",
    ]

    def __init__(self):
        pass

    def classify_intent(self, messages: List[Message], turn_number: int) -> Intent:
        if turn_number >= config.MAX_TURNS:
            return Intent.RECOMMEND
        
        last_msg = messages[-1].content.lower() if messages else ""
        
        for pattern in self.REFUSE_PATTERNS:
            if re.search(pattern, last_msg):
                return Intent.REFUSE
        
        for pattern in self.COMPARE_PATTERNS:
            if re.search(pattern, last_msg, re.IGNORECASE):
                return Intent.COMPARE
        
        if len(messages) > 1:
            for pattern in self.REFINE_PATTERNS:
                if re.search(pattern, last_msg):
                    return Intent.REFINE

        for pattern in self.CONCLUDE_PATTERNS:
            if re.search(pattern, last_msg, re.IGNORECASE):
                return Intent.CONCLUDE

        if len(messages) == 1:
            if len(last_msg) < 15:
                return Intent.CLARIFY
            for pattern in self.VAGUE_INDICATORS:
                if re.match(pattern, last_msg):
                    return Intent.CLARIFY
            if not self._has_sufficient_context(last_msg):
                return Intent.CLARIFY
        
        if turn_number >= config.MAX_TURNS - 2:
            return Intent.RECOMMEND
        
        return Intent.RECOMMEND

    def is_vague_first_message(self, text: str) -> bool:
        if not text or len(text) < 15:
            return True

        text_lower = text.lower()

        for pattern in self.VAGUE_INDICATORS:
            if re.match(pattern, text_lower):
                return True

        return False

    def _has_sufficient_context(self, text: str) -> bool:
        role_keywords = [
            r"\bsoftware\b.*\b(developer|engineer|programmer)\b",
            r"\bdata\b.*\b(scientist|analyst)\b",
            r"\bsales\b",
            r"\bmarketing\b",
            r"\bfinance\b.*\b(analyst|accountant)\b",
            r"\bhr\b|\bhuman resources\b",
            r"\bproject manager\b",
            r"\bproduct manager\b",
            r"\bbusiness analyst\b",
            r"\btechnical\b.*\b(role|position|job)\b",
            r"\bmanager\b",
            r"\bdirector\b",
            r"\bleader\b",
            r"\blead\b",
            r"\bexecutive\b",
            r"\bentry level\b|\bjunior\b|\bgraduate\b",
            r"\bsenior\b",
            r"\bcustomer service\b",
            r"\bcall center\b",
            r"\badministrative\b",
            r"\bpython\b|\bjava\b|\bjavascript\b|\bc\+\+\b|\bgo\b|\brust\b",
        ]
        test_type_keywords = [
            r"\bcognitive\b|\baptitude\b|\bability\b",
            r"\bpersonality\b|\bbehavior\b",
            r"\btechnical\b|\bskill\b|\bknowledge\b",
            r"\bsituational\b",
        ]
        constraint_keywords = [
            r"\bremote\b|\bonline\b|\bvirtual\b",
            r"\badaptive\b|\birt\b",
            r"\b\d+\s*minutes?\b",
            r"\bshort\b|\bquick\b",
        ]

        text_lower = text.lower()

        has_role = any(re.search(kw, text_lower) for kw in role_keywords)
        has_test_type = any(re.search(kw, text_lower) for kw in test_type_keywords)
        has_constraint = any(re.search(kw, text_lower) for kw in constraint_keywords)

        return has_role or (has_test_type and has_constraint)


def extract_comparison_targets(text: str, valid_catalog_names: List[str] = None) -> List[str]:
    from rapidfuzz import process, fuzz

    if not valid_catalog_names:
        targets = []
        explicit_patterns = [
            r"(?:difference between|compare)\s+(.+?)\s+(?:and|with|vs\.?)\s+(.+?)(?:\?|$)",
            r"(?:how does|how do)\s+(.+?)\s+(?:compare to|compare with|stack up against|match up to)\s+(.+?)(?:\?|$)",
            r"(.+?)\s+(?:vs|versus|against)\s+(.+?)(?:\?|$)",
            r"(.+?)\s+and\s+(.+?)\s+(?:compare|difference)",
        ]
        for pattern in explicit_patterns:
            compare_match = re.search(pattern, text, re.IGNORECASE)
            if compare_match:
                t1 = compare_match.group(1).strip()
                t2 = compare_match.group(2).strip()
                if t1:
                    targets.append(t1)
                if t2:
                    targets.append(t2)
                if len(targets) >= 2:
                    return targets[:2]
        return targets

    targets = []
    text_lower = text.lower()

    stop_words = {"which one", "should i use", "or the", "what about", "can you compare", "i want to", "do you recommend", "better than", "is better", "which is", "which one is", "which should", "i prefer", "my team", "for my", "to compare", "between and", "tell me about", "more about", "give me", "show me", "find me", "contrast", "differentiate", "distinguishes", "what distinguishes", "what separates"}
    cleaned_text = text_lower
    for sw in stop_words:
        cleaned_text = cleaned_text.replace(sw, " ")
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

    explicit_patterns = [
        r"(?:difference between|compare)\s+(.+?)\s+(?:and|with|vs\.?)\s+(.+?)(?:\?|$)",
        r"(?:how does|how do)\s+(.+?)\s+(?:compare to|compare with|stack up against|match up to)\s+(.+?)(?:\?|$)",
        r"(.+?)\s+(?:vs|versus|against)\s+(.+?)(?:\?|$)",
        r"(.+?)\s+and\s+(.+?)\s+(?:compare|difference)",
        r"(?:contrast|differentiate)\s+(.+?)\s+(?:and|with|from)\s+(.+?)(?:\?|$)",
        r"(?:what distinguishes|what separates)\s+(.+?)\s+(?:from|and)\s+(.+?)(?:\?|$)",
    ]

    for pattern in explicit_patterns:
        compare_match = re.search(pattern, text, re.IGNORECASE)
        if compare_match:
            t1 = compare_match.group(1).strip()
            t2 = compare_match.group(2).strip()

            t1_lower = t1.lower()
            t2_lower = t2.lower()
            if t1_lower:
                match1 = process.extractOne(t1_lower, valid_catalog_names, score_cutoff=50)
                if match1:
                    targets.append(match1[0])
            if t2_lower:
                match2 = process.extractOne(t2_lower, valid_catalog_names, score_cutoff=50)
                if match2:
                    targets.append(match2[0])

            if len(targets) >= 2:
                return targets[:2]

    best_matches = []
    for catalog_name in valid_catalog_names:
        score = fuzz.partial_ratio(cleaned_text, catalog_name.lower())
        if score > 75:
            best_matches.append((catalog_name, score))

    if not best_matches:
        return []

    best_matches.sort(key=lambda x: x[1], reverse=True)

    for match_name, _ in best_matches:
        if match_name not in targets:
            targets.append(match_name)
        if len(targets) >= 2:
            break

    targets = list(dict.fromkeys(targets))
    return targets[:2]


def extract_filters_from_history(messages: List[Message]) -> Dict:
    constraints = {
        "test_types_included": [],
        "test_types_excluded": [],
        "remote_required": None,
        "adaptive_required": None,
        "max_duration_minutes": None,
        "languages": [],
        "role": None,
        "domain": None,
    }

    test_type_keywords = {
        "A": ["cognitive", "aptitude", "ability", "reasoning", "numerical", "verbal"],
        "K": ["knowledge", "skill", "coding", "programming", "technical"],
        "P": ["personality", "behavior", "behavioral", "disc", "mbti", "culture"],
        "S": ["situational", "sjt", "judgment"],
        "B": ["biodata", "background"],
    }

    language_keywords = {
        "english": "English",
        "spanish": "Spanish",
        "french": "French",
        "german": "German",
        "italian": "Italian",
        "dutch": "Dutch",
        "portuguese": "Portuguese",
        "polish": "Polish",
        "swedish": "Swedish",
        "chinese": "Chinese",
        "japanese": "Japanese",
        "korean": "Korean",
        "arabic": "Arabic",
    }

    user_messages = [msg for msg in messages if msg.role == "user"]
    for msg_idx, msg in enumerate(user_messages):
        text = msg.content.lower()

        for code, keywords in test_type_keywords.items():
            for keyword in keywords:
                negation_patterns = [
                    r"\b(?:not|no|skip|exclude|omit|drop|without|avoid)\b.*\b" + re.escape(keyword),
                    r"\b" + re.escape(keyword) + r"\b.*\b(?:not|no)\b",
                    r"\bdon't want\b.*\b" + re.escape(keyword),
                    r"\bno more\b.*\b" + re.escape(keyword),
                    r"\bremove\b.*\b" + re.escape(keyword),
                    r"\bnot\b.*\b" + re.escape(keyword),
                ]
                is_negated = any(re.search(p, text) for p in negation_patterns)

                if is_negated:
                    if code not in constraints["test_types_excluded"]:
                        constraints["test_types_excluded"].append(code)
                    if code in constraints["test_types_included"]:
                        constraints["test_types_included"].remove(code)
                elif re.search(r"\b" + re.escape(keyword) + r"\b", text):
                    if code in constraints["test_types_excluded"]:
                        constraints["test_types_excluded"].remove(code)
                    if code not in constraints["test_types_included"]:
                        constraints["test_types_included"].append(code)

        if re.search(r"\bremote\b|\bremotely\b|\bonline\b|\bvirtual\b", text):
            if re.search(r"\b(?:not|no)\b.{0,20}\b(?:remote|online|virtual)\b", text):
                constraints["remote_required"] = False
            elif re.search(r"\bremove\b|\binstead of\b|\bbut not\b|\bwithout\b", text):
                constraints["remote_required"] = None
            else:
                constraints["remote_required"] = True
        elif re.search(r"\bin-?person\b|\bphysical\b|\bonsite\b", text):
            constraints["remote_required"] = False

        if re.search(r"\badaptive\b|\birt\b", text):
            if re.search(r"\b(?:not|no)\b.{0,20}\badaptive\b", text):
                constraints["adaptive_required"] = None
            elif re.search(r"\bremove\b|\binstead of\b|\bbut not\b|\bwithout\b", text):
                constraints["adaptive_required"] = None
            else:
                constraints["adaptive_required"] = True

        duration_match = re.search(r"(?:max |up to |under |no more than )?(\d+)\s*(?:minutes?|mins|min)", text)
        if duration_match:
            duration = int(duration_match.group(1))
            if not constraints["max_duration_minutes"] or duration < constraints["max_duration_minutes"]:
                constraints["max_duration_minutes"] = duration

        if re.search(r"\bshort\b|\bquick\b|\bfast\b", text):
            if not constraints["max_duration_minutes"] or constraints["max_duration_minutes"] > 20:
                constraints["max_duration_minutes"] = 20

        for lang_key, lang_name in language_keywords.items():
            if re.search(rf"\b{lang_key}\b", text):
                if lang_name not in constraints["languages"]:
                    constraints["languages"].append(lang_name)

    return constraints


CONSTRAINT_EXTRACTION_PROMPT = """Analyze the conversation history and extract filtering constraints for assessment recommendations.

Conversation:
{conversation}

Output a JSON object with the following schema:
{{
    "test_types_included": ["A", "K", "P", "S", "B"] or [],
    "test_types_excluded": ["A", "K", "P", "S", "B"] or [],
    "remote_required": true, false, or null,
    "adaptive_required": true, false, or null,
    "max_duration_minutes": number or null,
    "languages": ["English", "Spanish", "French", "German", ...] or []
}}

Rules:
- If user says "no personality" or "skip cognitive", add to test_types_excluded
- If user says "add personality" or "I want cognitive tests", add to test_types_included
- If user mentions "30 minutes" or "short test", set max_duration_minutes
- If user mentions "French tests" or "in Spanish", add to languages
- Later statements override earlier ones (chronology matters)
- "actually", "instead", "change" indicate override of previous constraints
- null means the user hasn't specified a preference

Respond ONLY with valid JSON, no explanation."""


async def extract_constraints_llm(messages: List[Message], llm_client) -> Dict:
    """Extract constraints using LLM for complex conversation patterns."""
    try:
        conversation = "\n".join([
            f"{msg.role}: {msg.content}" for msg in messages if msg.role == "user"
        ])

        prompt = CONSTRAINT_EXTRACTION_PROMPT.format(conversation=conversation)

        llm_messages = [
            {"role": "system", "content": "You are a constraint extraction assistant. Output valid JSON only."},
            {"role": "user", "content": prompt}
        ]

        raw_response = await llm_client.complete(llm_messages)

        cleaned = raw_response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        data = json.loads(cleaned)

        return {
            "test_types_included": data.get("test_types_included", []),
            "test_types_excluded": data.get("test_types_excluded", []),
            "remote_required": data.get("remote_required"),
            "adaptive_required": data.get("adaptive_required"),
            "max_duration_minutes": data.get("max_duration_minutes"),
            "languages": data.get("languages", []),
            "role": None,
            "domain": None,
        }
    except Exception as e:
        logger.warning(f"LLM constraint extraction failed, falling back to regex: {e}")
        return extract_filters_from_history(messages)


_classifier = IntentClassifier()


def classify_intent(messages: List[Message], turn_number: int) -> Intent:
    """Module-level wrapper for IntentClassifier.classify_intent."""
    return _classifier.classify_intent(messages, turn_number)


def is_vague_first_message(text: str) -> bool:
    """Module-level wrapper for IntentClassifier.is_vague_first_message."""
    return _classifier.is_vague_first_message(text)
