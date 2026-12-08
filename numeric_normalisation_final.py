import re
import numpy as np

#=========================
# Numerical plausibility
#=========================

max_length_cm = 400.0

def is_plausible_measurement(value, category):

    if not np.isfinite(value):
        return False

    if category == "length":
        return value <= max_length_cm

    return True


#=========================
# Unit conversion
#=========================

unit_conversion = {
    "inch": ("length", 2.54),
    "cm": ("length", 1.0),
    "mm": ("length", 0.1),
    "m": ("length", 100.0),

    "lb": ("weight", 0.45359237),
    "kg": ("weight", 1.0),
    "g": ("weight", 0.001),

    "hz": ("frequency", 1.0),
    "khz": ("frequency", 1000.0),
    "mhz": ("frequency", 1000000.0),

    "watt": ("power", 1.0),
    "w": ("power", 1.0),
    "kw": ("power", 1000.0),

    "v": ("voltage", 1.0),
    "mv": ("voltage", 0.001),

    "ms": ("time", 0.001),
    "s": ("time", 1.0),
    "hours": ("time", 3600.0),
    "day": ("time", 86400.0),

    "nit": ("luminance", 1.0),
    "lm": ("luminous_flux", 1.0),

    "%": ("percentage", 1.0),

    "deg": ("angle", 1.0),
    "degc": ("temperature", 1.0),
    "degf": ("temperature", 1.0),

    "month": ("month", 1.0),
    "year": ("year", 1.0),
}


#=========================
# Canonical units
#=========================

canonical_units = {
    "length": "cm",
    "weight": "kg",
    "frequency": "hz",
    "power": "watt",
    "voltage": "v",
    "time": "s",
    "luminance": "nit",
    "luminous_flux": "lm",
    "percentage": "%",
    "angle": "deg",
    "temperature": "degc",
    "month": "month",
    "year": "year",
}


#=========================
# Numeric normalisation
#=========================

def extract_numeric_values(value):

    if not isinstance(value, str):
        return []

    units = sorted(unit_conversion.keys(), key=len, reverse=True)
    unit_pattern = "|".join(re.escape(unit) for unit in units)

    pattern = re.compile(rf"^\s*([+-]?\d+(?:\.\d+)?)\s*({unit_pattern})?\s*$")

    match = pattern.fullmatch(value)

    if match is None:
        return []

    number = float(match.group(1))
    unit = match.group(2)

    return [(number, unit)]


def convert_numeric_value(number, unit):

    if unit is None:
        return number, None

    if unit not in unit_conversion:
        return None, None

    category, factor = unit_conversion[unit]

    if unit == "degf":
        return (number - 32) * 5 / 9, "temperature"

    return number * factor, category


def format_numeric_value(value, decimals=4):

    if not np.isfinite(value):
        return None

    rounded = round(float(value), decimals)

    return f"{rounded:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{rounded:.0f}"


def normalise_numeric_model_word(token):

    extracted = extract_numeric_values(token)

    if len(extracted) != 1:
        return token

    number, unit = extracted[0]

    if unit is None:
        return token

    converted_value, category = convert_numeric_value(number, unit)

    if category is None:
        return token

    formatted_value = format_numeric_value(converted_value)

    if formatted_value is None:
        return token

    canonical_unit = canonical_units[category]

    return formatted_value + canonical_unit


#=========================
# Shared numerical 
# patterns
#=========================

number_pattern = r"\d+(?:\.\d+)?"

length_units = sorted([unit for unit, (category, _) in unit_conversion.items() 
                       if category == "length"], key=len, reverse=True)
length_unit_pattern = "|".join(re.escape(unit) for unit in length_units)

all_units = sorted(unit_conversion.keys(), key=len, reverse=True)
all_unit_pattern = "|".join(re.escape(unit) for unit in all_units)

composite_pattern = re.compile(
    rf"(?<![a-zA-Z0-9.])"
    rf"({number_pattern}(?:\s*x\s*{number_pattern})+)"
    rf"\s*({length_unit_pattern})?"
    rf"(?![a-zA-Z0-9])"
)

numeric_measurement_pattern = re.compile(
    rf"(?<![a-zA-Z0-9.,])"
    rf"([+-]?\d+(?:\.\d+)?)"
    rf"\s*({all_unit_pattern})"
    rf"(?![a-zA-Z0-9])"
)


#=========================
# Model identifier helpers
#=========================

def normalise_model_number(token):

    if not isinstance(token, str):
        return token

    token = token.lower()

    # Only consider tokens containing letters and numbers
    if not re.search(r"[a-z]", token):
        return token

    if not re.search(r"\d", token):
        return token

    # Only remove hyphens within alphanumeric tokens
    if not re.fullmatch(r"[a-z0-9-]+", token):
        return token

    return token.replace("-", "")


def is_model_number(token):

    if not isinstance(token, str):
        return False

    token = token.lower().strip()

    # Only consider alphanumeric tokens (with hyphens)
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", token):
        return False

    compact = token.replace("-", "")

    if not re.search(r"[a-z]", compact):
        return False

    if not re.search(r"\d", compact):
        return False

    numeric = extract_numeric_values(compact)

    if numeric and numeric[0][1] is not None:
        return False

    if re.fullmatch(r"\d+(?:p|k)", compact):
        return False

    letters = sum(character.isalpha() for character in compact)
    digits = sum(character.isdigit() for character in compact)

    if letters < 2 or digits < 2:
        return False

    return True


#=========================
# Rounding and product 
# normalisation
#=========================

continuous_categories = {'length',
                         'weight',
                         'power',
                         'voltage',
                         'luminance',
                         'luminous_flux',
                         'percentage',
                         'angle',
                         'temperature'
                        }


def rounded(word, decimals):

    # Retain the number if it has 4 decimal places
    if decimals == 4:
        return word

    def format_value(value):

        rounded_value = round(float(value), decimals)

        return str(rounded_value).removesuffix(".0")

    # Identify composite measurements
    composite_match = re.fullmatch(r"(\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)+)cm", word)

    # Round each dimension separately
    if composite_match:
        dimensions = composite_match.group(1).split("x")
        rounded_dimensions = [format_value(dimension) for dimension in dimensions]

        return "x".join(rounded_dimensions) + "cm"

    values = extract_numeric_values(word)

    # Round measurements
    if values:
        value, unit = values[0]
        if unit:
            category = unit_conversion[unit][0]
            if category in continuous_categories:
                return format_value(value) + unit

    return word

    
def normalise_product(product, decimals):

    def text(s):

        def composite(m):

            if not m.group(2):
                return m.group(0)

            vals = [convert_numeric_value(float(x), m.group(2))[0] 
                    for x in re.findall(number_pattern, m.group(1))]

            # Remove excessive composite measurements
            if not all(is_plausible_measurement(v, "length") for v in vals):
                return " "

            return ("x".join(format_numeric_value(x, decimals) for x in vals) + "cm")

        # Protect composite dimensions from scalar conversion
        spans = []

        def protect(m):

            spans.append(composite(m))

            return f"\x00{len(spans)-1}\x00"

        s = composite_pattern.sub(protect, str(s))

        def scalar(m):

            v, cat = convert_numeric_value(float(m.group(1)), m.group(2))

            if not is_plausible_measurement(v, cat):
                return " "

            return (format_numeric_value(v, decimals if cat in continuous_categories else 4) + canonical_units[cat])

        s = numeric_measurement_pattern.sub(scalar, s)

        # Restore composite dimensions
        s = re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m[1])], s)

        # Model number normalisation
        s = re.sub(r"(?<![\w.])[a-z0-9]+(?:-[a-z0-9]+)*(?![\w.])", lambda m: (normalise_model_number(m[0])
                                                                              if is_model_number(m[0]) else m[0]), s)

        # Remove whitespace
        s = re.sub(r"\s+", " ", s).strip()

        return s

    return {**product,
            "title": text(product["title"]),
            "featuresMap": {k: text(v) for k, v in product["featuresMap"].items()}
           }
