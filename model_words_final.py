import re

from numeric_normalisation_final import (
    number_pattern, composite_pattern, numeric_measurement_pattern,
    canonical_units, extract_numeric_values, convert_numeric_value,
    format_numeric_value, normalise_numeric_model_word,
    is_model_number, normalise_model_number
)

numeric_ratio_pattern = re.compile(
    r"(?<![\w.,])"
    r"(\d{1,3}(?:,\d{3})+|\d+)"
    r"\s*:\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+)"
    r"(?![\w.,])"
)


model_word_pattern = re.compile(
    r"[a-zA-Z0-9]*"
    r"(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))"
    r"[a-zA-Z0-9]*"
)



#=========================
# Find already 
# normalised model words
#=========================

canonical_number_pattern = r"-?(?:0|[1-9]\d*)(?:\.\d{0,3}[1-9])?"
canonical_unit_pattern = "|".join(re.escape(unit) 
                                  for unit in sorted(set(canonical_units.values()), key=len, reverse=True))
canonical_measurement_pattern = re.compile(rf"{canonical_number_pattern}(?:{canonical_unit_pattern})")
canonical_composite_pattern = re.compile(rf"{canonical_number_pattern}(?:x{canonical_number_pattern})+cm")


def measurement_word(token):
    
    if canonical_measurement_pattern.fullmatch(token):
        return token

    return normalise_numeric_model_word(token)


#=========================
# Extract composite 
# numeric words
#=========================

def extract_composite_numeric_words(text, return_spans=False):

    if not isinstance(text, str):
        return [] if return_spans else set()

    extracted = []

    for match in composite_pattern.finditer(text):
        if canonical_composite_pattern.fullmatch(match.group(0)):
            extracted.append((match.group(0), match.span()))
            continue

        numbers = [float(number) for number in re.findall(number_pattern, match.group(1))]
        unit = match.group(2)
        if unit is not None:
            converted_numbers = []
            for number in numbers:
                converted, category = convert_numeric_value(number, unit)
                if category != "length":
                    break
                converted_numbers.append(converted)
            if len(converted_numbers) != len(numbers):
                continue
            numbers = converted_numbers
            unit = canonical_units["length"]

        formatted_numbers = [format_numeric_value(number) for number in numbers]

        if any(number is None for number in formatted_numbers):
            continue

        model_word = "x".join(formatted_numbers)

        if unit is not None:
            model_word += unit

        extracted.append((model_word, match.span()))

    if return_spans:
        return extracted

    return {word for word, span in extracted}


#=========================
# Extract numeric ratios
#=========================

def extract_numeric_ratios(text, return_spans=False):

    if not isinstance(text, str):
        return [] if return_spans else set()

    extracted = []

    for match in numeric_ratio_pattern.finditer(text):
        numerator = str(int(match.group(1).replace(",", "")))
        denominator = str(int(match.group(2).replace(",", "")))
        model_word = f"{numerator}:{denominator}"
        extracted.append((model_word, match.span()))

    if return_spans:
        return extracted

    return {word for word, span in extracted}


#=========================
# Normalise extracted 
# model word
#=========================

def normalise_extracted_model_word(token):

    if not isinstance(token, str):
        return token

    token = token.lower()

    # Numeric measurements with explicit units
    numeric = extract_numeric_values(token)

    if numeric:
        number, unit = numeric[0]
        if unit is not None:
            return measurement_word(token)

    # Model numbers
    if is_model_number(token):
        return normalise_model_number(token)

    # Other model words remain unchanged
    return token


#=========================
# Extract numeric 
# measurements
#=========================

def extract_numeric_measurements(text, return_spans=False):

    if not isinstance(text, str):
        return [] if return_spans else set()

    extracted = []

    for match in numeric_measurement_pattern.finditer(text):
        token = match.group(0)
        normalised = measurement_word(token)
        extracted.append((normalised, match.span()))

    if return_spans:
        return extracted

    return {word for word, span in extracted}


#=========================
# Extract model words 
# title
#=========================

def extract_model_words_title(text):

    if not isinstance(text, str):
        return set()

    model_words = set()

    composite_matches = extract_composite_numeric_words(text, return_spans=True)
    masked_text = list(text)

    for word, (start, end) in composite_matches:
        model_words.add(word)
        for position in range(start, end):
            masked_text[position] = " "

    masked_text = "".join(masked_text)

    ratio_matches = extract_numeric_ratios(masked_text, return_spans=True)
    masked_text = list(masked_text)

    for word, (start, end) in ratio_matches:
        model_words.add(word)
        for position in range(start, end):
            masked_text[position] = " "

    masked_text = "".join(masked_text)

    numeric_matches = extract_numeric_measurements(masked_text, return_spans=True)
    masked_text = list(masked_text)

    for word, (start, end) in numeric_matches:
        model_words.add(word)
        for position in range(start, end):
            masked_text[position] = " "

    masked_text = "".join(masked_text)

    for match in model_word_pattern.finditer(masked_text):
        token = match.group(0)
        # Exclude isolated numbers surrounded by punctuation
        if re.fullmatch(r"[^a-zA-Z0-9]*\d+[^a-zA-Z0-9]*", token):
            continue
        model_words.add(normalise_extracted_model_word(token))

    return model_words


#=========================
# Extract model words 
# key value pairs
#=========================

def extract_model_words_key_value_pairs(value):

    if not isinstance(value, str):
        return set()

    value = value.strip()

    # Unitless numeric values
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return {value}

    # Numeric measurements with explicit units
    numeric = extract_numeric_values(value)

    if not numeric:
        return set()

    number, unit = numeric[0]

    if unit is None:
        return set()

    return {measurement_word(value)}


#=========================
# Prepare product 
# model words
#=========================

def prepare_product_model_words(product):

    # Title model words
    title_words = extract_model_words_title(product.get("title", ""))

    # Feature value model words
    feature_title_words = set()
    numeric_words_by_key = {}

    features = product.get("featuresMap", {})

    if not isinstance(features, dict):
        return {
            "title_words": title_words,
            "feature_title_words": feature_title_words,
            "numeric_words_by_key": numeric_words_by_key
        }

    for key, value in features.items():
        if not isinstance(value, str):
            continue

        # Model words extracted from feature values
        feature_title_words.update(extract_model_words_title(value))
        
        # Numeric model words
        numeric_words = (extract_model_words_key_value_pairs(value) | extract_composite_numeric_words(value)
            | extract_numeric_ratios(value) | extract_numeric_measurements(value))

        if numeric_words:
            numeric_words_by_key[key] = numeric_words

    return {
        "title_words": title_words,
        "feature_title_words": feature_title_words,
        "numeric_words_by_key": numeric_words_by_key
    }


#=========================
# Prepare binary vectors
#=========================

def prepare_model_words(data):

    if isinstance(data, dict):
        products = [product for product_list in data.values() for product in product_list]
    elif isinstance(data, list):
        products = data
    else:
        raise TypeError("Data must be a dictionary or list.")

    prepared_products = [prepare_product_model_words(product) for product in products]

    return prepared_products


#=========================
# Create title vocabulary
#=========================

def create_title_vocabulary(prepared_products):

    title_vocabulary = set()
    for product in prepared_products:
        title_vocabulary.update(product["title_words"])

    return title_vocabulary

#=========================
# Model identifiers and 
# product word sets
#=========================

def extract_title_model_numbers(product):

    # Use the preprocessed title before numerical conversion
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", product["title"])
    models = set()

    for token in tokens:
        if is_model_number(token):
            models.add(normalise_model_number(token))

    return models


def construct_product_model_words(prepared_product, title_vocabulary):

    # Retain all title model words
    words = set(prepared_product["title_words"])

    # Retain feature words only if observed in training titles
    words.update(prepared_product["feature_title_words"] & title_vocabulary)

    # Retain numerical feature words independently of the title vocabulary
    for numeric_words in prepared_product["numeric_words_by_key"].values():
        words.update(numeric_words)

    return words


def word_sets(prepared_products, models, indices, title_vocabulary):

    product_words = []

    for index in indices:
        words = construct_product_model_words(prepared_products[index], title_vocabulary)
        words.update(models[index])
        product_words.append(words)

    return product_words


def prepare_binary_vectors(data):

    return prepare_model_words(data)
