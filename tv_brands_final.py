import re
from functools import lru_cache

#=========================
# List of brand names
#=========================

tv_brands = {
    "acer": ["acer", "acer inc"],
    "admiral": ["admiral"],
    "aga": ["aga", "aga ab"],
    "aiwa": ["aiwa"],
    "akai": ["akai"],
    "alba": ["alba"],
    "amstrad": ["amstrad"],
    "andrea smith electronics": ["andrea smith electronics"],
    "apex digital": ["apex digital", "apex"],
    "apple": ["apple", "apple inc"],
    "arcam": ["arcam"],
    "arise india": ["arise india"],
    "audiovox": ["audiovox", "voxx international"],
    "avegon": ["avegon"],
    "awa": ["awa"],
    "baird": ["baird"],
    "bang & olufsen": ["bang & olufsen", "bang and olufsen"],
    "beko": ["beko"],
    "benq": ["benq"],
    "binatone": ["binatone"],
    "blaupunkt": ["blaupunkt"],
    "bpl": ["bpl", "bpl group"],
    "brionvega": ["brionvega"],
    "bush": ["bush"],
    "canadian general electric": ["canadian general electric"],
    "cello": ["cello", "cello electronics"],
    "changhong": ["changhong"],
    "chimei": ["chimei"],
    "compal": ["compal", "compal electronics"],
    "conar instruments": ["conar instruments"],
    "conrac": ["conrac"],
    "continental edison": ["continental edison"],
    "cossor": ["cossor"],
    "craig": ["craig"],
    "crosley": ["crosley"],
    "curtis mathes": ["curtis mathes", "curtis mathes corporation"],
    "daewoo": ["daewoo"],
    "dell": ["dell"],
    "delmonico": ["delmonico", "delmonico international corporation"],
    "dumont": ["dumont", "dumont laboratories"],
    "durabrand": ["durabrand"],
    "durastar": ["durastar"],
    "dynatron": ["dynatron"],
    "english electric": ["english electric"],
    "english electric valve company": ["english electric valve company"],
    "ekco": ["ekco"],
    "electrohome": ["electrohome"],
    "element": ["element", "element electronics"],
    "emerson": ["emerson", "emerson radio & phonograph"],
    "emi": ["emi"],
    "farnsworth": ["farnsworth"],
    "ferguson": ["ferguson", "ferguson electronics"],
    "ferranti": ["ferranti"],
    "finlux": ["finlux"],
    "fisher": ["fisher", "fisher electronics"],
    "fujitsu": ["fujitsu"],
    "funai": ["funai"],
    "geloso": ["geloso"],
    "general electric": ["general electric"],
    "general electric company": ["general electric company"],
    "goodmans": ["goodmans", "goodmans industries"],
    "google": ["google"],
    "gradiente": ["gradiente"],
    "graetz": ["graetz"],
    "grundig": ["grundig"],
    "haier": ["haier"],
    "hallicrafters": ["hallicrafters"],
    "hannspree": ["hannspree", "hannstar display corporation"],
    "heathkit": ["heathkit", "heath company"],
    "hinari": ["hinari", "hinari domestic appliances"],
    "hisense": ["hisense"],
    "hitachi": ["hitachi"],
    "hoffman television": ["hoffman television"],
    "itel": ["itel"],
    "itt": ["itt", "itt corporation"],
    "jensen": ["jensen", "jensen loudspeakers"],
    "jvc": ["jvc"],
    "kec": ["kec"],
    "kenmore": ["kenmore"],
    "kent television": ["kent television"],
    "kolin": ["kolin"],
    "kloss video": ["kloss video"],
    "kogan": ["kogan"],
    "kolster-brandes": ["kolster-brandes", "kolster brandes"],
    "konka": ["konka"],
    "lanix": ["lanix"],
    "le.com": ["le.com"],
    "lg": ["lg", "lg electronics"],
    "lloyds": ["lloyds", "lloyd's electronics"],
    "loewe": ["loewe"],
    "luxor": ["luxor"],
    "magnavox": ["magnavox"],
    "marantz": ["marantz"],
    "marconiphone": ["marconiphone"],
    "matsui": ["matsui"],
    "memorex": ["memorex"],
    "micromax": ["micromax"],
    "metz": ["metz"],
    "mitsubishi": ["mitsubishi"],
    "mivar": ["mivar"],
    "motorola": ["motorola"],
    "muntz": ["muntz"],
    "murphy": ["murphy", "murphy radio"],
    "nec": ["nec"],
    "nokia": ["nokia"],
    "nordmende": ["nordmende"],
    "onida": ["onida"],
    "orion": ["orion"],
    "packard bell": ["packard bell"],
    "panasonic": ["panasonic"],
    "pensonic": ["pensonic"],
    "philco": ["philco"],
    "philips": ["philips"],
    "pioneer": ["pioneer"],
    "planar": ["planar", "planar systems"],
    "polaroid": ["polaroid"],
    "polytron": ["polytron"],
    "proline": ["proline"],
    "proscan": ["proscan"],
    "pye": ["pye"],
    "pyle": ["pyle", "pyle usa"],
    "quasar": ["quasar"],
    "radioshack": ["radioshack"],
    "radiowealth": ["radiowealth"],
    "rauland-borg": ["rauland-borg", "rauland borg"],
    "rca": ["rca"],
    "realistic": ["realistic"],
    "rediffusion": ["rediffusion"],
    "saba": ["saba"],
    "salora": ["salora"],
    "salora international": ["salora international"],
    "samsung": ["samsung"],
    "sansui": ["sansui"],
    "sanyo": ["sanyo"],
    "schneider": ["schneider", "schneider electric"],
    "seiki": ["seiki", "seiki digital"],
    "seleco": ["seleco", "sèleco"],
    "setchell carlson": ["setchell carlson"],
    "setron": ["setron"],
    "sharp": ["sharp"],
    "siemens": ["siemens"],
    "singer": ["singer"],
    "skyworth": ["skyworth"],
    "sony": ["sony"],
    "soyo": ["soyo"],
    "stromberg-carlson": ["stromberg-carlson", "stromberg carlson"],
    "supersonic": ["supersonic"],
    "sylvania": ["sylvania"],
    "symphonic": ["symphonic"],
    "tandy": ["tandy"],
    "tanin": ["tanin"],
    "tatung": ["tatung", "tatung company"],
    "tcl": ["tcl", "tcl corporation"],
    "technics": ["technics"],
    "teco": ["teco"],
    "teleavia": ["teleavia"],
    "telefunken": ["telefunken"],
    "teletronics": ["teletronics"],
    "thomson": ["thomson", "thomson sa"],
    "thorn": ["thorn", "thorn electrical industries"],
    "thorn emi": ["thorn emi"],
    "toshiba": ["toshiba"],
    "tpv": ["tpv", "tpv technology"],
    "tp vision": ["tp vision"],
    "ultra": ["ultra"],
    "union": ["union"],
    "united states television manufacturing": ["united states television manufacturing corp"],
    "vestel": ["vestel"],
    "videocon": ["videocon"],
    "videoton": ["videoton"],
    "vizio": ["vizio"],
    "vu": ["vu", "vu televisions"],
    "walton": ["walton"],
    "westinghouse": [
        "westinghouse",
        "westinghouse electric corporation",
        "westinghouse electronics"
    ],
    "white-westinghouse": ["white-westinghouse", "white westinghouse"],
    "xiaomi": ["xiaomi"],
    "zanussi": ["zanussi"],
    "zenith": ["zenith", "zenith radio"],
    "zonda": ["zonda"]
}


#=========================
# Brand extraction (title)
#=========================

@lru_cache(maxsize=10000)
def extract_brand_from_title(title):

    title = str(title or "").lower()
    matches = []

    for brand, variants in tv_brands.items():
        for variant in variants:
            pattern = rf"(?<!\w){re.escape(variant.lower())}(?!\w)"
            for match in re.finditer(pattern, title):
                matches.append((match.start(), match.end(), brand))

    if not matches:
        return None

    matches.sort(key=lambda x: x[1] - x[0], reverse=True)
    selected_matches = []

    for start, end, brand in matches:
        overlap = any(start >= selected_start and end <= selected_end 
                      for selected_start, selected_end, _ in selected_matches)
        if not overlap:
            selected_matches.append((start, end, brand))

    matched_brands = {brand for _, _, brand in selected_matches}

    if len(matched_brands) == 1:
        return next(iter(matched_brands))

    return None


def extract_brand(product):

    title = product.get("title") or ""

    return extract_brand_from_title(title)