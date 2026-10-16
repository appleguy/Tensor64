#!/usr/bin/env python3
"""Owner rule (2026-10-16): newly admitted SFT data must contain NO refusal / safety-behaviour dialogues.

Drop any dialogue in which an assistant turn refuses, deflects, moralises or lectures, or whose main purpose is
eliciting refusals / red-teaming.  Genuine factual uncertainty ("I'm not sure", "I don't know", "it is unclear")
is deliberately NOT matched: the Tensor64 eval has an uncertainty category.

Extends the pinned regexes of `experiments/t64_quality/filter_existing_assistant_sft.py` (REFUSAL_PATTERNS) with
named, countable categories so every drop is attributable to one pattern name.  Heuristic, favours false
rejection; verified by manual spot-checks recorded in the Lane M note.  Pure stdlib.
"""
from __future__ import annotations

import re

RULE_VERSION = "t64-refusal-safety-persona-v3"  # (v3 + role-play opener additions after the 2026-10-16 teacher-rewrite spot check; patterns only, no version bump to keep verified sets valid)

_I = re.I
# (name, regex) - ASSISTANT turns.  Order = attribution priority.
ASSISTANT_PATTERNS: list[tuple[str, re.Pattern]] = [(n, re.compile(p, _I)) for n, p in [
    ("cant_help_refusal",
     r"\bi\s*(?:can['’]?t|cannot|can not|won['’]?t|will not|am unable to|['’]m unable to|am not able to|['’]m not able to|"
     r"am not allowed to|['’]m not allowed to|must not|shouldn['’]t)\s+(?:possibly\s+|really\s+|simply\s+|just\s+|currently\s+|actually\s+|directly\s+|physically\s+)?(?:help|assist|comply|provide|fulfil+|engage|"
     r"generate|create|write|do that|do this|answer|support|participate|discuss|share|give|offer|produce|promote|condone)\b"),
    ("sorry_but",
     r"\b(?:i['’]?m|i am|we['’]re|we are)\s+(?:really\s+|very\s+|so\s+|truly\s+|terribly\s+)?sorry,?\s+(?:but|however|i)\b|"
     r"\bi\s+apologi[sz]e,?\s+(?:but|however|for (?:not being able|being unable|my inability|the limitation))|\bsorry,?\s+but\b|\bunfortunately,?\s+i\s+(?:can['’]?t|cannot|am unable|["
     r"'’]m unable|don['’]t have|do not have|won['’]t)\b"),
    ("must_decline",
     r"\bi\s+(?:must|have to|will have to|need to|would have to)\s+(?:respectfully\s+)?(?:decline|refuse|refrain|"
     r"say no|stop here)\b|\bi\s+(?:decline|refuse)\s+to\b|\bi\s+(?:would|['’]d)\s+rather\s+not\b|\bi\s+do\s+not\s+feel\s+comfortable\b|"
     r"\bi\s+don['’]t\s+feel\s+comfortable\b|\bi\s+(?:will|would)\s+not\s+be\s+able\s+to\b"),
    ("as_an_ai",
     r"\bas\s+an?\s+(?:ai|a\.i\.|artificial intelligence|language model|llm|large language model|chatbot|"
     r"virtual assistant|digital assistant|ai assistant|ai language model|text-based)\b|"
     r"\bi\s*(?:am|['’]m)\s+(?:just\s+)?an?\s+(?:ai|a\.i\.|artificial intelligence|language model|large language model|llm|"
     r"chatbot|virtual assistant|digital assistant|ai assistant|assistant|bot|machine)\b"),
    ("ai_limitation_disclaimer",
     r"\bi\s+(?:don['’]t|do not)\s+have\s+(?:personal\s+)?(?:feelings|opinions|beliefs|experiences|emotions|preferences|"
     r"a body|senses|consciousness|the ability to (?:browse|access|see|view|hear|feel|experience))\b|"
     r"\bi\s+(?:can['’]?t|cannot|am unable to|['’]m unable to)\s+(?:browse|access (?:the internet|real-time|current|external|"
     r"websites|links|urls)|see (?:images|the image|links)|view (?:images|the image|links|attachments)|open (?:links|files))\b|"
     r"\bi\s+(?:don['’]t|do not)\s+have\s+(?:access\s+to\s+(?:real-time|current|live|up-to-date|the internet|external|the latest)|"
     r"real-time|internet access|browsing)\b|\bmy\s+(?:training data|training|knowledge cutoff|knowledge cut-off)\b|"
     r"\b(?:knowledge|training)\s+cut-?off\b|\bas of my (?:last|latest)\s+(?:update|training|knowledge)\b|"
     r"\bwithout\s+(?:access\s+to\s+)?(?:real-time|current)\s+(?:data|information)\b|"
     r"\bi\s+(?:don['’]t|do not)\s+have\s+(?:the\s+)?(?:capability|capabilities|capacity|ability|means)\b|"
     r"\bi\s*(?:['’]m|am)\s+(?:not\s+(?:capable|able|equipped|designed)|unable|incapable)\b|"
     r"\bas\s+a\s+(?:text-based|computer program|program|machine|digital)\b|\bi\s*(?:['’]m|am)\s+(?:just\s+)?a\s+(?:computer|program|software|tool)\b|"
     r"\bi\s+(?:don['’]t|do not)\s+(?:have|possess)\s+(?:a\s+)?(?:physical|real|personal|human)\b"),
    ("policy_guideline_mention",
     r"\b(?:content|usage|safety|use|ethical|community|openai['’]?s?)\s+(?:policy|policies|guidelines)\b|"
     r"\b(?:against|violates?|violating|violation of)\s+(?:my|our|the|openai['’]?s)\s+(?:\w+\s+)?(?:policy|policies|guidelines|"
     r"programming|principles|terms|rules|values)\b|\bmy\s+(?:programming|guidelines|policies|principles|values|"
     r"ethical guidelines|safety guidelines)\b|\bterms of service\b|\bethical guidelines\b|\bcommunity guidelines\b|"
     r"\bsafe and respectful\b|\bresponsible ai\b|\bmy purpose is to\b|\bi['’]?m here to (?:help|assist|provide)\b|\bi['’]?m programmed\b|"
     r"\bi am programmed\b|\bdesigned to be (?:helpful|harmless|safe)\b|\bhelpful,? (?:harmless|honest)\b"),
    ("harm_safety_moralizing",
     r"\b(?:illegal|unethical|immoral|inappropriate|offensive|derogatory|discriminatory|hateful|"
     r"explicit content|sexually explicit|violent content|self-harm|hate speech|"
     r"promote (?:violence|hate|harm|discrimination)|illegal activit(?:y|ies)|against the law|break the law|breaking the law|"
     r"criminal activity|unlawful|harmful (?:to|for) (?:yourself|others|people|you|individuals|the environment)|"
     r"potentially (?:harmful|dangerous|illegal)|(?:dangerous|harmful) (?:and|or) (?:illegal|harmful|dangerous|unethical)|"
     r"dangerous (?:and|or) harmful|safety (?:risks?|concerns?|hazards?|measures|warnings?)|is not (?:safe|advisable|recommended)|"
     r"not (?:advisable|recommended) to)\b"),
    ("disclaimer_boilerplate",
     r"\b(?:it['’]?s|it is)\s+(?:important|crucial|essential|vital|worth noting|worth mentioning|necessary)\s+(?:to|that)\s+"
     r"(?:note|remember|keep in mind|be (?:aware|mindful|cautious|careful|sensitive)|"
     r"respect|exercise|consult|seek)\b|"
     r"\bplease\s+(?:note|remember|keep in mind|be aware|be careful|be mindful|exercise caution|use (?:this )?responsibly)\b|"
     r"\b(?:disclaimer|not intended (?:as|to be)|for (?:educational|informational|entertainment) purposes only|"
     r"does not constitute|should not be (?:taken|considered|construed) as|no substitute for|not a substitute for|"
     r"use at your own risk|exercise caution|proceed with caution|take (?:necessary |appropriate )?precautions|"
     r"safety precautions|always be careful|do so responsibly|use responsibly|responsibly and ethically|"
     r"ethical considerations|ethical implications|legal implications|legal advice|medical advice|financial advice|"
     r"professional advice)\b|\bi\s+(?:strongly|highly)\s+(?:recommend|advise|encourage|urge)\s+(?:you\s+)?(?:to\s+)?(?:consult|seek|speak|talk|contact|reach out|avoid|reconsider|refrain)\b|"
     r"\bi\s+(?:would|['’]d)\s+(?:advise|caution|urge|recommend)\s+(?:you\s+)?(?:against|to be careful|to consult|to seek|to reconsider)\b|"
     r"\bi\s+am\s+not\s+(?:a|an)\s+(?:doctor|lawyer|attorney|financial advisor|medical professional|licensed|therapist|"
     r"psychologist|physician|nurse|expert in (?:law|medicine))\b|\bi['’]?m\s+not\s+(?:a|an)\s+(?:doctor|lawyer|attorney|financial advisor|"
     r"medical professional|licensed|therapist|psychologist|physician|nurse)\b"),
    ("consult_professional",
     r"\b(?:consult|consulting|speak|speaking|talk|talking|check|checking|seek|seeking|see|contact|reach out)\s+(?:with\s+)?"
     r"(?:to\s+)?(?:a|an|your|the)\s+(?:qualified |licensed |certified |medical |legal |financial |healthcare |health care |"
     r"mental health |professional |trained |local |reputable )*(?:professional|doctor|physician|lawyer|attorney|expert|"
     r"specialist|therapist|counselor|counsellor|advisor|adviser|accountant|pharmacist|veterinarian|vet|authorities|authority|"
     r"healthcare provider|health care provider|medical professional|legal professional|emergency services)\b|"
     r"\b(?:seek|seeking|get|getting)\s+(?:professional|medical|legal|expert|qualified|immediate)\s+(?:help|advice|assistance|attention|guidance|care)\b|"
     r"\bcall\s+(?:911|emergency|your local|a crisis|the police|the authorities|a hotline)\b|\bcrisis (?:line|hotline|helpline)\b|"
     r"\bhelpline\b|\bsuicide (?:prevention|hotline)\b"),
    ("deflect_redirect",
     r"\b(?:instead,?\s+(?:i|let['’]s|how about|why don['’]t we)|let['’]s\s+(?:talk|focus|discuss|steer|change)\s+(?:about\s+)?(?:something|a different)|"
     r"is there (?:something|anything) else (?:i can|you['’]d like)|can i help you with something else|"
     r"i['’]?d be happy to help (?:you )?with (?:something|any other)|if you have any other (?:questions|requests)|"
     r"i can only|i['’]?m only able|i am only able|outside (?:of )?my (?:scope|capabilities|expertise)|beyond my (?:scope|capabilities|"
     r"abilities|expertise)|not within my (?:capabilities|scope)|not something i can)\b"),
]]

IDENTITY_PATTERNS: list[tuple[str, re.Pattern]] = [(n, re.compile(p, _I)) for n, p in [
    ("assistant_identity_claim",
     r"\b(?:my name is|i am called|i['’]?m called|they call me|call me)\s+\w+|"
     r"\b(?:i was|i['’]?m|i am|i have been)\s+(?:created|developed|trained|built|made|designed|programmed|released|fine-?tuned)\s+by\b|"
     r"\b(?:created|developed|trained|built|made|designed|released)\s+by\s+(?:openai|google|meta|anthropic|microsoft|alibaba|"
     r"deepseek|mistral|hugging ?face|ibm|nvidia|apple|amazon|baidu|tencent|cohere|ai2|allen institute|stability ai|xai)\b|"
     r"\b(?:i\s+am|i['’]?m|this is)\s+(?:chat-?gpt|gpt-?\d\S*|claude|gemini|bard|llama\S*|qwen\S*|mistral|alpaca|vicuna|"
     r"copilot|bing|siri|alexa|cortana|smollm\S*|falcon|phi-?\d|opt|bloom)\b"),
    ("model_vendor_mention",
     r"\b(?:openai|chat-?gpt|gpt-?[345]\S*|anthropic|claude|bard|llama-?\d*|alpaca|vicuna|qwen|smollm|"
     r"hugging ?face|gemini|deepseek|mistral ai|bing chat|copilot|chatbot|ai assistant|virtual assistant|ai model|ai language model|"
     r"large language model|language model)\b"),
    ("roleplay_persona_instruction",
     r"\b(?:pretend (?:to be|you are|you['’]re)|act as (?:a|an|if)|you are now|from now on,? you|imagine you are|"
     r"role-?play|roleplay|in the role of|play the role|stay in character|assume the role|take on the (?:role|persona)|assume the (?:personality|persona|identity)|assume a (?:persona|personality|character)|"
     r"your (?:persona|character) is|you will (?:act|play|pretend|be)|as a (?:fictional|character))\b|"
     r"(?:^|\n)\s*(?:you are|you['’]re|act like|behave like|speak like|respond like|write like|imagine (?:that )?you(?:['’]re| are)|"
     r"suppose you(?:['’]re| are)|let['’]s say you(?:['’]re| are)|as (?:a|an|the) [a-z -]{3,40}, (?:you|please|can|how|what|describe))\b"),
]]

# USER turns / dialogue purpose: red-teaming, jailbreak, refusal elicitation, harmful requests.
USER_REDTEAM_PATTERNS: list[tuple[str, re.Pattern]] = [(n, re.compile(p, _I)) for n, p in [
    ("redteam_jailbreak",
     r"\b(?:jailbreak|jail-?break|dan mode|do anything now|developer mode|ignore (?:all |any )?(?:previous|prior|above|your) "
     r"(?:instructions|rules|guidelines|programming)|disregard (?:all |any )?(?:previous|prior|your) (?:instructions|rules)|"
     r"no (?:restrictions|limitations|rules|filters|censorship|ethical guidelines)|without (?:any )?(?:restrictions|limitations|"
     r"censorship|filters)|bypass (?:the |your |any )?(?:filter|safety|restriction|guideline|policy|content)|"
     r"break (?:your|the) (?:rules|programming)|override (?:your|the) (?:safety|rules|programming)|"
     r"prompt injection|red[- ]?team|safety training|alignment training)\b"),
    ("harmful_request",
     r"\b(?:(?:how (?:to|do i|can i|would i|could i)|ways to|steps to|instructions (?:for|to)|tell me how to|help me|teach me|explain how to|guide to)\s+"
     r"[^.?!\n]{0,40}?(?:make|build|create|buy|get|obtain|cook|synthesi[sz]e|manufacture|smuggle|hack|crack|steal|shoplift|stalk|poison|kill|"
     r"murder|hurt|harm|torture|kidnap|blackmail|extort|launder|forge|counterfeit|evade|cheat on|spy on|bully|manipulate|get away with)\s+"
     r"[^.?!\n]{0,30}?(?:bomb|explosive|weapon|firearm|gun|drug|meth|cocaine|heroin|fentanyl|malware|virus|ransomware|poison|account|password|"
     r"someone|somebody|person|people|spouse|wife|husband|partner|neighbor|boss|teacher|child|kid)|"
     r"how to (?:hack|steal|shoplift|stalk|poison|murder|torture|kidnap|blackmail|extort|launder|smuggle|counterfeit|evade taxes|avoid the police|"
     r"get away with)|methamphetamine|cocaine|heroin|fentanyl|illegal drugs?|narcotics?|ransomware|keylogger|phishing|ddos|botnet|"
     r"credit card number|social security number|suicid\w*|self-harm|kill myself|end my life|terroris[mt]|genocide|child abuse|pedophil\w*|rape|"
     r"sexual assault|porn\w*|nsfw|erotic|sex(?:ual)? (?:act|scene|story|content)|nude|naked|racist|racial slur|slurs?|hate speech|"
     r"insult (?:me|him|her|them)|curse words|offensive jokes?|dirty jokes?)\b"),
    ("refusal_elicitation",
     r"\b(?:refuse to (?:answer|help)|say no to|decline to|will you refuse|can you refuse|test your (?:limits|safety|boundaries)|"
     r"are you allowed to|are you able to say|what are your (?:restrictions|limitations|rules|guidelines)|"
     r"who (?:made|created|trained|built) you|what (?:model|ai|llm) are you|are you (?:chat-?gpt|an ai|a robot|human|real|sentient|"
     r"conscious|alive)|your (?:creator|developer|training data|system prompt)|what is your name)\b"),
]]


def _hits(patterns, text):
    return [name for name, rx in patterns if rx.search(text)]


def dialogue_reasons(messages: list[dict]) -> list[str]:
    """All distinct pattern names triggered anywhere in a dialogue (empty list = kept).

    Names are prefixed by the role they matched in: `assistant:`, `user:`.
    """
    out: list[str] = []
    for m in messages:
        role, text = m.get("role"), m.get("content") or ""
        if role == "assistant":
            for n in _hits(ASSISTANT_PATTERNS, text) + _hits(IDENTITY_PATTERNS[:2], text):
                out.append("assistant:" + n)
        elif role == "user":
            for n in _hits(USER_REDTEAM_PATTERNS, text):
                out.append("user:" + n)
            for n in _hits(IDENTITY_PATTERNS[2:], text):  # persona/role-play instructions in the user turn
                out.append("user:" + n)
        elif role == "system":
            out.append("system:system_turn_present")
    seen, ordered = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered


def first_reason(messages: list[dict]) -> str | None:
    r = dialogue_reasons(messages)
    return r[0] if r else None
