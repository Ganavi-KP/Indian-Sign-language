"""Fast, offline translations for every sign in the trained vocabulary."""

from deep_translator import GoogleTranslator


# Keep this table synchronized with models/labels.npy. Unicode escapes avoid
# Windows editor encoding problems and become real Kannada/Hindi at runtime.
KNOWN_TRANSLATIONS = {
    "AFTERNOON": {"kn": "\u0cae\u0ca7\u0ccd\u0caf\u0cbe\u0cb9\u0ccd\u0ca8", "hi": "\u0926\u094b\u092a\u0939\u0930"},
    "AM": {"kn": "\u0caa\u0cc2\u0cb0\u0ccd\u0cb5\u0cbe\u0cb9\u0ccd\u0ca8", "hi": "\u092a\u0942\u0930\u094d\u0935\u093e\u0939\u094d\u0928"},
    "BREAKFAST": {"kn": "\u0c89\u0caa\u0cbe\u0cb9\u0cbe\u0cb0", "hi": "\u0928\u093e\u0936\u094d\u0924\u093e"},
    "DINNER": {"kn": "\u0cb0\u0cbe\u0ca4\u0ccd\u0cb0\u0cbf \u0c8a\u0c9f", "hi": "\u0930\u093e\u0924 \u0915\u093e \u0916\u093e\u0928\u093e"},
    "DON'T": {"kn": "\u0cae\u0cbe\u0ca1\u0cac\u0cc7\u0ca1\u0cbf", "hi": "\u092e\u0924 \u0915\u0930\u094b"},
    "DRINK": {"kn": "\u0c95\u0cc1\u0ca1\u0cbf", "hi": "\u092a\u0940\u0913"},
    "ENGINEER": {"kn": "\u0c87\u0c82\u0c9c\u0cbf\u0ca8\u0cbf\u0caf\u0cb0\u0ccd", "hi": "\u0907\u0902\u091c\u0940\u0928\u093f\u092f\u0930"},
    "EXCUSE ME": {"kn": "\u0c95\u0ccd\u0cb7\u0cae\u0cbf\u0cb8\u0cbf", "hi": "\u092e\u093e\u092b\u093c \u0915\u0940\u091c\u093f\u090f"},
    "FAVOURITE": {"kn": "\u0cae\u0cc6\u0c9a\u0ccd\u0c9a\u0cbf\u0ca8", "hi": "\u092a\u0938\u0902\u0926\u0940\u0926\u093e"},
    "FINE": {"kn": "\u0c9a\u0cc6\u0ca8\u0ccd\u0ca8\u0cbe\u0c97\u0cbf\u0ca6\u0cc6", "hi": "\u0920\u0940\u0915 \u0939\u0948"},
    "FOOD": {"kn": "\u0c86\u0cb9\u0cbe\u0cb0", "hi": "\u0916\u093e\u0928\u093e"},
    "GOOD": {"kn": "\u0c92\u0cb3\u0ccd\u0cb3\u0cc6\u0caf\u0ca6\u0cc1", "hi": "\u0905\u091a\u094d\u091b\u093e"},
    "HELP ME": {"kn": "\u0ca8\u0ca8\u0c97\u0cc6 \u0cb8\u0cb9\u0cbe\u0caf \u0cae\u0cbe\u0ca1\u0cbf", "hi": "\u092e\u0947\u0930\u0940 \u092e\u0926\u0926 \u0915\u0930\u094b"},
    "I": {"kn": "\u0ca8\u0cbe\u0ca8\u0cc1", "hi": "\u092e\u0948\u0902"},
    "IS": {"kn": "\u0c87\u0ca6\u0cc6", "hi": "\u0939\u0948"},
    "KNOW": {"kn": "\u0c97\u0cca\u0ca4\u0ccd\u0ca4\u0cc1", "hi": "\u091c\u093e\u0928\u0924\u093e \u0939\u0942\u0901"},
    "LATER": {"kn": "\u0ca8\u0c82\u0ca4\u0cb0", "hi": "\u092c\u093e\u0926 \u092e\u0947\u0902"},
    "LUNCH": {"kn": "\u0cae\u0ca7\u0ccd\u0caf\u0cbe\u0cb9\u0ccd\u0ca8\u0ca6 \u0c8a\u0c9f", "hi": "\u0926\u094b\u092a\u0939\u0930 \u0915\u093e \u092d\u094b\u091c\u0928"},
    "MESSAGE": {"kn": "\u0cb8\u0c82\u0ca6\u0cc7\u0cb6", "hi": "\u0938\u0902\u0926\u0947\u0936"},
    "MORNING": {"kn": "\u0cac\u0cc6\u0cb3\u0c97\u0ccd\u0c97\u0cc6", "hi": "\u0938\u0941\u092c\u0939"},
    "NAMASTE": {"kn": "\u0ca8\u0cae\u0cb8\u0ccd\u0c95\u0cbe\u0cb0", "hi": "\u0928\u092e\u0938\u094d\u0924\u0947"},
    "NO": {"kn": "\u0c87\u0cb2\u0ccd\u0cb2", "hi": "\u0928\u0939\u0940\u0902"},
    "PHONE CALL": {"kn": "\u0ca6\u0cc2\u0cb0\u0cb5\u0cbe\u0ca3\u0cbf \u0c95\u0cb0\u0cc6", "hi": "\u092b\u093c\u094b\u0928 \u0915\u0949\u0932"},
    "PLACE": {"kn": "\u0cb8\u0ccd\u0ca5\u0cb3", "hi": "\u0938\u094d\u0925\u093e\u0928"},
    "PLAN": {"kn": "\u0caf\u0ccb\u0c9c\u0ca8\u0cc6", "hi": "\u092f\u094b\u091c\u0928\u093e"},
    "READING": {"kn": "\u0c93\u0ca6\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6", "hi": "\u092a\u0922\u093c \u0930\u0939\u093e \u0939\u0942\u0901"},
    "SEE YOU": {"kn": "\u0cae\u0ca4\u0ccd\u0ca4\u0cc6 \u0cad\u0cc7\u0c9f\u0cbf\u0caf\u0cbe\u0c97\u0ccb\u0ca3", "hi": "\u092b\u093f\u0930 \u092e\u093f\u0932\u0947\u0902\u0917\u0947"},
    "SLEEPING": {"kn": "\u0ca8\u0cbf\u0ca6\u0ccd\u0cb0\u0cbf\u0cb8\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6", "hi": "\u0938\u094b \u0930\u0939\u093e \u0939\u0942\u0901"},
    "SORRY": {"kn": "\u0c95\u0ccd\u0cb7\u0cae\u0cbf\u0cb8\u0cbf", "hi": "\u092e\u093e\u092b\u093c \u0915\u0940\u091c\u093f\u090f"},
    "STUDYING": {"kn": "\u0c85\u0ca7\u0ccd\u0caf\u0caf\u0ca8 \u0cae\u0cbe\u0ca1\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6", "hi": "\u092a\u0922\u093c\u093e\u0908 \u0915\u0930 \u0930\u0939\u093e \u0939\u0942\u0901"},
    "TEXT": {"kn": "\u0caa\u0ca0\u0ccd\u0caf \u0cb8\u0c82\u0ca6\u0cc7\u0cb6", "hi": "\u091f\u0947\u0915\u094d\u0938\u094d\u091f \u0938\u0902\u0926\u0947\u0936"},
    "THANK YOU": {"kn": "\u0ca7\u0ca8\u0ccd\u0caf\u0cb5\u0cbe\u0ca6\u0c97\u0cb3\u0cc1", "hi": "\u0927\u0928\u094d\u092f\u0935\u093e\u0926"},
    "TO GO": {"kn": "\u0cb9\u0ccb\u0c97\u0cb2\u0cc1", "hi": "\u091c\u093e\u0928\u093e"},
    "UNDERSTAND": {"kn": "\u0c85\u0cb0\u0ccd\u0ca5\u0cae\u0cbe\u0ca1\u0cbf\u0c95\u0cca\u0cb3\u0ccd\u0cb3\u0cbf", "hi": "\u0938\u092e\u091d\u0928\u093e"},
    "WANT": {"kn": "\u0cac\u0cc7\u0c95\u0cc1", "hi": "\u091a\u093e\u0939\u0924\u093e \u0939\u0942\u0901"},
    "WATER": {"kn": "\u0ca8\u0cc0\u0cb0\u0cc1", "hi": "\u092a\u093e\u0928\u0940"},
    "WELCOME": {"kn": "\u0cb8\u0ccd\u0cb5\u0cbe\u0c97\u0ca4", "hi": "\u0938\u094d\u0935\u093e\u0917\u0924 \u0939\u0948"},
    "WHAT": {"kn": "\u0c8f\u0ca8\u0cc1", "hi": "\u0915\u094d\u092f\u093e"},
    "WHERE": {"kn": "\u0c8e\u0cb2\u0ccd\u0cb2\u0cbf", "hi": "\u0915\u0939\u093e\u0901"},
    "WHICH": {"kn": "\u0caf\u0cbe\u0cb5\u0cc1\u0ca6\u0cc1", "hi": "\u0915\u094c\u0928 \u0938\u093e"},
    "WRITING": {"kn": "\u0cac\u0cb0\u0cc6\u0caf\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6", "hi": "\u0932\u093f\u0916 \u0930\u0939\u093e \u0939\u0942\u0901"},
    "YES": {"kn": "\u0cb9\u0ccc\u0ca6\u0cc1", "hi": "\u0939\u093e\u0901"},
    "YOUR": {"kn": "\u0ca8\u0cbf\u0cae\u0ccd\u0cae", "hi": "\u0906\u092a\u0915\u093e"},
}


KNOWN_PHRASES = {
    "I AM FINE": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c9a\u0cc6\u0ca8\u0ccd\u0ca8\u0cbe\u0c97\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6",
        "hi": "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901",
    },
    "I AM FINE THANK YOU": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c9a\u0cc6\u0ca8\u0ccd\u0ca8\u0cbe\u0c97\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6, \u0ca7\u0ca8\u0ccd\u0caf\u0cb5\u0cbe\u0ca6\u0c97\u0cb3\u0cc1",
        "hi": "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901, \u0927\u0928\u094d\u092f\u0935\u093e\u0926",
    },
    "ARE YOU FINE": {
        "kn": "\u0ca8\u0cc0\u0cb5\u0cc1 \u0c9a\u0cc6\u0ca8\u0ccd\u0ca8\u0cbe\u0c97\u0cbf\u0ca6\u0ccd\u0ca6\u0cc0\u0cb0\u0cbe?",
        "hi": "\u0915\u094d\u092f\u093e \u0906\u092a \u0920\u0940\u0915 \u0939\u0948\u0902?",
    },
    "I AM ENGINEER": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c87\u0c82\u0c9c\u0cbf\u0ca8\u0cbf\u0caf\u0cb0\u0ccd",
        "hi": "\u092e\u0948\u0902 \u0907\u0902\u091c\u0940\u0928\u093f\u092f\u0930 \u0939\u0942\u0901",
    },
    "I AM READING": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c93\u0ca6\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6",
        "hi": "\u092e\u0948\u0902 \u092a\u0922\u093c \u0930\u0939\u093e \u0939\u0942\u0901",
    },
    "I AM STUDYING": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c85\u0ca7\u0ccd\u0caf\u0caf\u0ca8 \u0cae\u0cbe\u0ca1\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6",
        "hi": "\u092e\u0948\u0902 \u092a\u0922\u093c\u093e\u0908 \u0915\u0930 \u0930\u0939\u093e \u0939\u0942\u0901",
    },
    "I AM WRITING": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0cac\u0cb0\u0cc6\u0caf\u0cc1\u0ca4\u0ccd\u0ca4\u0cbf\u0ca6\u0ccd\u0ca6\u0cc7\u0ca8\u0cc6",
        "hi": "\u092e\u0948\u0902 \u0932\u093f\u0916 \u0930\u0939\u093e \u0939\u0942\u0901",
    },
    "I HAD LUNCH": {
        "kn": "\u0ca8\u0cbe\u0ca8\u0cc1 \u0c8a\u0c9f \u0cae\u0cbe\u0ca1\u0cbf\u0ca6\u0cc6",
        "hi": "\u092e\u0948\u0902\u0928\u0947 \u0916\u093e\u0928\u093e \u0916\u093e \u0932\u093f\u092f\u093e",
    },
    "DID YOU HAVE LUNCH": {
        "kn": "\u0ca8\u0cc0\u0cb5\u0cc1 \u0c8a\u0c9f \u0cae\u0cbe\u0ca1\u0cbf\u0ca6\u0ccd\u0ca6\u0cc0\u0cb0\u0cbe?",
        "hi": "\u0915\u094d\u092f\u093e \u0906\u092a\u0928\u0947 \u0916\u093e\u0928\u093e \u0916\u093e\u092f\u093e?",
    },
}


def normalize_text(text):
    return " ".join(str(text).replace("_", " ").split()).upper()


def compose_known_translation(normalized, target_language):
    """Translate a sentence made only from known labels."""
    words = normalized.split()
    phrases = sorted(
        KNOWN_TRANSLATIONS,
        key=lambda phrase: len(phrase.split()),
        reverse=True,
    )
    translated_parts = []
    index = 0

    while index < len(words):
        matched_phrase = None
        for phrase in phrases:
            phrase_words = phrase.split()
            if words[index:index + len(phrase_words)] == phrase_words:
                matched_phrase = phrase
                break

        if matched_phrase is None:
            return ""

        translated_parts.append(
            KNOWN_TRANSLATIONS[matched_phrase][target_language]
        )
        index += len(matched_phrase.split())

    return " ".join(translated_parts)


def translate_text(text, target_language):
    """Translate a stable English sentence to English, Kannada, or Hindi."""
    normalized = normalize_text(text)
    if not normalized:
        return ""
    if target_language == "en":
        return normalized
    if target_language not in {"kn", "hi"}:
        return ""

    phrase_translation = KNOWN_PHRASES.get(normalized, {}).get(target_language)
    if phrase_translation:
        return phrase_translation

    composed_translation = compose_known_translation(
        normalized,
        target_language,
    )
    if composed_translation:
        return composed_translation

    # This branch is only for manually requested text outside the trained
    # vocabulary; recognized dataset sentences never need network translation.
    try:
        return GoogleTranslator(
            source="en",
            target=target_language,
        ).translate(normalized) or ""
    except Exception as error:
        print(f"Translation unavailable for {normalized!r}: {error}")
        return ""
