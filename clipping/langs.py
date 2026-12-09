"""Languages Clipping can dub a clip into (OmniVoice speaks them all).

code -> name, OmniVoice's id, caption font (None: the style's own Latin font), how captions
are cut (no spaces between words: by character), right-to-left, and whether captions may be
written in capitals.
"""

XLANGS = {
    "en": dict(name="English", omni="en", font=None),
    "ur": dict(name="Urdu", omni="ur", font=None),          # captions in Roman Urdu (Latin)
    "hi": dict(name="Hindi", omni="hi", font="Noto Sans Devanagari", upper=False),
    "ar": dict(name="Arabic", omni="arb", font="Noto Naskh Arabic", rtl=True, upper=False),
    "fa": dict(name="Persian", omni="fa", font="Noto Naskh Arabic", rtl=True, upper=False),
    "tr": dict(name="Turkish", omni="tr", font=None, upper=False),        # Turkish i/İ: no capitals
    "es": dict(name="Spanish", omni="es", font=None),
    "fr": dict(name="French", omni="fr", font=None),
    "de": dict(name="German", omni="de", font=None),
    "it": dict(name="Italian", omni="it", font=None),
    "pt": dict(name="Portuguese", omni="pt", font=None),
    "nl": dict(name="Dutch", omni="nl", font=None),
    "pl": dict(name="Polish", omni="pl", font="Noto Sans"),
    "ru": dict(name="Russian", omni="ru", font="Noto Sans"),
    "vi": dict(name="Vietnamese", omni="vi", font="Noto Sans", upper=False),
    "id": dict(name="Indonesian", omni="id", font=None),
    "zh": dict(name="Chinese (Mandarin)", omni="zh", font="Noto Sans CJK SC", nospace=True, upper=False),
    "ja": dict(name="Japanese", omni="ja", font="Noto Sans CJK JP", nospace=True, upper=False),
    "ko": dict(name="Korean", omni="ko", font="Noto Sans CJK KR", upper=False),
}
