import re
import html
import unicodedata
from fractions import Fraction

#=========================
# Normalise data
#=========================

def normalise_data(text):

    if not isinstance(text, str):
        return text

    # Decode HTML
    text = html.unescape(text)

    # Normalise degree symbol before NFKC
    text = text.replace("º", "°")
    text = text.replace("″", '"')

    # Normalise Unicode
    text = unicodedata.normalize("NFKC", text)

    # Standardise common punctuation
    common_punctuation = str.maketrans({
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',

        "‘": "'",
        "’": "'",
        "‚": "'",

        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",

        "×": "x",
    })
    text = text.translate(common_punctuation)

    # Remove non-whitespace Unicode control characters
    text = "".join(character for character in text if unicodedata.category(character) != "Cc" or character.isspace())

    # Lowercase
    text = text.lower()

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


#=========================
# Normalise units
#=========================

def normalise_units(text):

    if not isinstance(text, str):
        return text

    # Normalise brightness units
    text = re.sub(r"(?<![a-z])cd\s*(?:/|-|per)\s*m\s*(?:\^?\s*2|â\s*2)\b", "nit", text)

    # Normalise inch units
    text = re.sub(r'(?<=\d)\s*"', "inch", text)

    # Normalise temperature units
    text = re.sub(r"(?<=\d)\s*(?:°\s*|degrees?\s*)(?:fahrenheit\b|f\b)", "degf", text)
    text = re.sub(r"(?<=\d)\s*(?:°\s*|degrees?\s*)(?:celsius\b|c\b)", "degc", text)

    # Normalise angle units
    text = re.sub(r"(?<=\d)\s*(?:°|degrees?\b)", "deg", text)

    # Canonical units
    unit_patterns = [
        (r"inch(?:es)?\b", "inch"),
        (r"hertz\b", "hz"),
        (r"pounds?\b|lbs?\.?(?!\w)", "lb"),
        (r"millimeters?\b|millimetres?\b", "mm"),
        (r"centimeters?\b|centimetres?\b", "cm"),
        (r"kilograms?\b|kilogrammes?\b", "kg"),
        (r"milliseconds?\b", "ms"),
        (r"watts?\b", "watt"),
        (r"nits?\b", "nit"),
        (r"lumens?\b", "lm"),
        (r"hours?\b|hrs?\b", "hours"),
        (r"days?\b", "day"),
        (r"months?\b", "month"),
        (r"years?\b|yrs?\b", "year"),
    ]

    for pattern, replacement in unit_patterns:
        text = re.sub(rf"(?<=\d)([\s-]*)({pattern})", lambda match: match.group(1) + replacement, text)

    return text


#=========================
# Normalise fractions
#=========================

def normalise_fractions(text):

    if not isinstance(text, str):
        return text

    mixed_pattern = re.compile(r"(?<![\w./])(\d+)[- ](\d+)/(\d+)(?![\d/])")
    number = r"\d+(?:[.,]\d+)?(?:[- ]\d+/\d+)?"
    valid_dimensions = re.compile(rf"{number}(?:\s*x\s*{number})*")
    dimension_pattern = re.compile(r"(?<![\w./])[\d\s.,/x-]+inch\b")

    def replace_fraction(match):

        whole, numerator, denominator = map(int, match.groups())

        if denominator == 0 or numerator >= denominator:
            return match.group(0)

        decimal_value = whole + Fraction(numerator, denominator)

        return str(float(decimal_value))

    def replace_dimensions(match):

        dimension_text = match.group(0)
        dimensions = dimension_text[:-4].strip()

        if not valid_dimensions.fullmatch(dimensions):
            return dimension_text

        return mixed_pattern.sub(replace_fraction, dimension_text)

    return dimension_pattern.sub(replace_dimensions, text)


#=========================
# Normalise spaces and
# characters before
# known units
#=========================

def normalise_unit_separators(text):

    if not isinstance(text, str):
        return text

    units = (
        r"hours|month|year|"
        r"degf|degc|deg|"
        r"inch|watt|"
        r"khz|mhz|hz|"
        r"nit|day|"
        r"lb|kg|mm|cm|ms|lm|kw"
    )

    text = re.sub(rf"(?<=\d)[^a-z0-9]+(?=(?:{units})\b)", "", text)
    
    # Normalise %
    text = re.sub(r"(?<=\d)\s+%", "%", text)

    return text


#=========================
# Full preprocessing
# algorithm
#=========================

def preprocess_text(text):

    text = normalise_data(text)
    text = normalise_units(text)
    text = normalise_fractions(text)
    text = normalise_unit_separators(text)

    return text


def preprocess_data(data):

    processed_data = {}

    for model_id, products in data.items():
        processed_products = []
        for product in products:
            # Normalise product title
            title = preprocess_text(product.get("title", ""))
            # Normalise feature map
            features = {}
            for key, value in product.get("featuresMap", {}).items():
                normalised_key = normalise_data(key)
                normalised_value = preprocess_text(value)
                features[normalised_key] = normalised_value
            # Process data cleaning
            processed_product = product.copy()
            processed_product["title"] = title
            processed_product["featuresMap"] = features
            processed_products.append(processed_product)
        processed_data[model_id] = processed_products

    return processed_data