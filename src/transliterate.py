"""
Natural Phonetic Transliteration Engine: Devanagari Hindi -> Romanised Hindi (Hinglish)
Produces clean, intuitive, military-readable Romanised Hindi text without diacritics.
"""

import re

VOWELS = {
    'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo',
    'ऋ': 'ri', 'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au',
    'अं': 'an', 'अः': 'ah'
}

MATRAS = {
    'ा': 'aa', 'ि': 'i', 'ी': 'ee', 'ु': 'u', 'ू': 'oo',
    'ृ': 'ri', 'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au',
    'ं': 'n', 'ँ': 'n', 'ः': 'h', '्': ''
}

CONSONANTS = {
    'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'ng',
    'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'ny',
    'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
    'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
    'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
    'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v',
    'श': 'sh', 'ष': 'sh', 'स': 's', 'ह': 'h',
    'क़': 'q', 'ख़': 'kh', 'ग़': 'gh', 'ज़': 'z', 'फ़': 'f',
    'ड़': 'd', 'ढ़': 'dh'
}

PUNCTUATIONS = {
    '।': '.',
    '॥': '.'
}

COMMON_WORD_MAP = {
    'हम': 'hum',
    'वे': 'woh',
    'वह': 'woh',
    'यह': 'yeh',
    'ये': 'yeh',
    'है': 'hai',
    'हैं': 'hain',
    'था': 'tha',
    'थी': 'thi',
    'थे': 'the',
    'रहे': 'rahe',
    'रहा': 'raha',
    'रही': 'rahi',
    'कर': 'kar',
    'करने': 'karne',
    'गए': 'gaye',
    'गई': 'gayi',
    'गया': 'gaya',
    'और': 'aur',
    'पर': 'par',
    'में': 'mein',
    'से': 'se',
    'को': 'ko',
    'का': 'ka',
    'की': 'ki',
    'के': 'ke',
    'लिए': 'liye',
    'तैयार': 'taiyaar',
    'चौकी': 'chowki',
    'गश्त': 'gasht',
    'सैनिक': 'sainik',
    'सीमा': 'seema',
    'नहीं': 'nahin',
    'क्या': 'kya',
    'कहाँ': 'kahan',
    'कब': 'kab',
    'क्यों': 'kyun',
    'कैसे': 'kaise',
    'आगे': 'aage',
    'पीछे': 'peeche',
    'रुको': 'ruko',
    'जाओ': 'jao',
    'आओ': 'aao',
    'सुनो': 'suno',
    'देखो': 'dekho'
}


def devanagari_to_roman(text: str) -> str:
    """
    Converts Devanagari Hindi text to natural conversational Romanised Hindi (Hinglish).
    """
    if not text:
        return ""

    # Tokenize words to match against dictionary first for perfect colloquial spellings
    words = text.split()
    converted_words = []

    for w in words:
        # If the token has no Devanagari characters (e.g. numbers, English words, punctuation)
        if not re.search(r'[\u0900-\u097F]', w):
            converted_words.append(w.replace('।', '.'))
            continue

        clean_w = re.sub(r'[^\u0900-\u097F]', '', w)
        punct_prefix = re.match(r'^[^\u0900-\u097F]+', w)
        punct_suffix = re.search(r'[^\u0900-\u097F]+$', w)
        
        pre = punct_prefix.group(0) if punct_prefix else ""
        suf = punct_suffix.group(0) if punct_suffix else ""
        if suf == '।':
            suf = '.'

        if clean_w in COMMON_WORD_MAP:
            converted_words.append(pre + COMMON_WORD_MAP[clean_w] + suf)
            continue

        # Character by character phonetic parsing
        out = []
        i = 0
        n = len(clean_w)
        while i < n:
            char = clean_w[i]
            # Nukta check
            if i + 1 < n and clean_w[i+1] == '़':
                comb = char + '़'
                if comb in CONSONANTS:
                    char = comb
                    i += 1

            if char in VOWELS:
                out.append(VOWELS[char])
            elif char in CONSONANTS:
                cons = CONSONANTS[char]
                if i + 1 < n and clean_w[i+1] in MATRAS:
                    matra = clean_w[i+1]
                    i += 1
                    if matra == '्':
                        out.append(cons)
                    elif matra in ('ं', 'ँ'):
                        out.append(cons + 'an')
                    else:
                        out.append(cons + MATRAS[matra])
                else:
                    # Schwa deletion rule:
                    # Hindi does not pronounce terminal 'a' (e.g. राम is Ram, not Rama)
                    if i + 1 == n:
                        out.append(cons)
                    elif i + 2 < n and clean_w[i+1] in CONSONANTS and clean_w[i+2] in MATRAS and clean_w[i+2] != '्':
                        out.append(cons + 'a')
                    elif i + 1 < n and clean_w[i+1] in CONSONANTS:
                        out.append(cons + 'a')
                    else:
                        out.append(cons)
            elif char in MATRAS:
                out.append(MATRAS[char])
            else:
                out.append(char)
            i += 1

        w_roman = ''.join(out)
        # Minor phonetic cleanups
        w_roman = re.sub(r'aee\b', 'ai', w_roman)
        w_roman = re.sub(r'aa(?=[aeiou])', 'a', w_roman)
        converted_words.append(pre + w_roman + suf)

    res = " ".join(converted_words)
    res = res.replace('।', '.')
    return res


if __name__ == '__main__':
    sample = "हम चौकी 3 पर इकट्ठे हुए हैं और गश्त करने के लिए तैयार हैं।"
    print("Devanagari:", sample)
    print("Romanised Hindi:", devanagari_to_roman(sample))
