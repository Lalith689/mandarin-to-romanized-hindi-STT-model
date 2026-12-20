"""
Border Dialect & Military Topolect Normalizer:
Specialized for Mandarin dialects spoken along the Sino-Indian border (LAC):
- Southwestern Mandarin (Sichuanese, Yunnanese, Guizhou)
- Central Plains Mandarin (Henan, Shaanxi, Southern Xinjiang border units)
- Northwestern / Lan-Yin Mandarin
- PLA Western Theater Command Border Patrol Field Lingua & Slang
"""

import re
from typing import Tuple, Dict, List

# Lexicon mapping dialectal phrases & border terms to standard Chinese & Romanised Hindi equivalents
DIALECT_DICTIONARY = {
    # Southwestern Mandarin (Sichuanese / Yunnanese) Colloquialisms
    "啥子": {"std": "什么", "meaning_hi": "kya", "dialect": "Southwestern Mandarin (Sichuan/Yunnan)"},
    "干啥子": {"std": "做什么", "meaning_hi": "kya kar rahe ho", "dialect": "Southwestern Mandarin"},
    "搞啥子": {"std": "做什么", "meaning_hi": "kya kar rahe ho", "dialect": "Southwestern Mandarin"},
    "咋个": {"std": "怎么", "meaning_hi": "kaise / kyun", "dialect": "Southwestern Mandarin (Yunnan/Sichuan)"},
    "咋个搞": {"std": "怎么做", "meaning_hi": "kaise karna hai", "dialect": "Southwestern Mandarin"},
    "咋个办": {"std": "怎么办", "meaning_hi": "kya karein / kaise sambhalein", "dialect": "Southwestern Mandarin"},
    "要得": {"std": "好的", "meaning_hi": "theek hai / samajh gaya", "dialect": "Southwestern Mandarin"},
    "莫得": {"std": "没有", "meaning_hi": "nahi hai / kuch nahi mila", "dialect": "Southwestern Mandarin"},
    "莫得问题": {"std": "没有问题", "meaning_hi": "koi dikkat nahi", "dialect": "Southwestern Mandarin"},
    "巴适": {"std": "很好", "meaning_hi": "bahut badhiya / sab clear hai", "dialect": "Southwestern Mandarin"},
    "这哒": {"std": "这里", "meaning_hi": "yahan / is jagah", "dialect": "Southwestern Mandarin"},
    "那哒": {"std": "那里", "meaning_hi": "wahan / us jagah", "dialect": "Southwestern Mandarin"},
    "老子": {"std": "我", "meaning_hi": "main", "dialect": "Southwestern Mandarin (colloquial)"},
    "顶上去": {"std": "前推支援", "meaning_hi": "aage badho aur support karo", "dialect": "PLA Field Slang"},
    "雄样": {"std": "警惕", "meaning_hi": "chaukanna / alert", "dialect": "Southwestern Mandarin"},
    "啷个": {"std": "怎么", "meaning_hi": "kaise", "dialect": "Southwestern Mandarin (Chongqing/Guizhou)"},
    "啷个回事": {"std": "怎么回事", "meaning_hi": "kya maajra hai / kya chal raha hai", "dialect": "Southwestern Mandarin"},
    "整一个": {"std": "布置一个", "meaning_hi": "ek lagao / taiyaar karo", "dialect": "Southwestern Mandarin"},
    "整快点": {"std": "做快点", "meaning_hi": "jaldi karo", "dialect": "Southwestern Mandarin"},

    # Central Plains Mandarin (Henan / Shaanxi / Southern Xinjiang Military District)
    "弄啥": {"std": "干什么", "meaning_hi": "kya kar rahe ho", "dialect": "Central Plains Mandarin (Henan/Shaanxi)"},
    "弄啥哩": {"std": "在干什么", "meaning_hi": "kya kar rahe ho yahan", "dialect": "Central Plains Mandarin"},
    "中不中": {"std": "行不行", "meaning_hi": "theek hai ya nahi / chalega?", "dialect": "Central Plains Mandarin"},
    "不中": {"std": "不行", "meaning_hi": "nahi chalega / mana hai", "dialect": "Central Plains Mandarin"},
    "恁俩": {"std": "你们两个", "meaning_hi": "tum dono", "dialect": "Central Plains Mandarin"},
    "俺俩": {"std": "我们两个", "meaning_hi": "hum dono", "dialect": "Central Plains Mandarin"},

    # Northwestern / Lan-Yin Mandarin
    "啥哩": {"std": "什么", "meaning_hi": "kya", "dialect": "Northwestern Mandarin"},
    "哈数": {"std": "分寸", "meaning_hi": "dhyan / andaaza", "dialect": "Northwestern Mandarin"},
    "么搞头": {"std": "没希望", "meaning_hi": "koi fayda nahi", "dialect": "Northwestern Mandarin"},

    # Sino-Indian Border Tactical / Military Field Terms
    "哨所": {"std": "哨所", "meaning_hi": "chowki / border post", "dialect": "Border Tactical Term"},
    "哨卡": {"std": "检查站", "meaning_hi": "checkpost / barricade", "dialect": "Border Tactical Term"},
    "哨楼": {"std": "哨楼", "meaning_hi": "watchtower", "dialect": "Border Tactical Term"},
    "巡逻": {"std": "巡逻", "meaning_hi": "gasht / patrol", "dialect": "Border Tactical Term"},
    "巡边": {"std": "巡逻边界", "meaning_hi": "border patrol", "dialect": "Border Tactical Term"},
    "前推": {"std": "向前推进", "meaning_hi": "aage badhao / advance position", "dialect": "Border Tactical Term"},
    "后撤": {"std": "向后撤离", "meaning_hi": "peeche hato / pull back", "dialect": "Border Tactical Term"},
    "撤退": {"std": "撤退", "meaning_hi": "peeche hatna", "dialect": "Border Tactical Term"},
    "越界": {"std": "越过边界", "meaning_hi": "border cross karna / LAC paar karna", "dialect": "Border Tactical Term"},
    "越线": {"std": "越过实控线", "meaning_hi": "LAC paar karna", "dialect": "Border Tactical Term"},
    "实控线": {"std": "实际控制线", "meaning_hi": "LAC (Line of Actual Control)", "dialect": "Border Tactical Term"},
    "铁丝网": {"std": "铁丝网", "meaning_hi": "kantedar taar (barbed wire)", "dialect": "Border Tactical Term"},
    "拒马": {"std": "铁马路障", "meaning_hi": "heavy barricade", "dialect": "Border Tactical Term"},
    "地堡": {"std": "地下掩体", "meaning_hi": "bunker", "dialect": "Border Tactical Term"},
    "掩体": {"std": "防御掩体", "meaning_hi": "morcha / shelter", "dialect": "Border Tactical Term"},
    "无人机": {"std": "无人侦察机", "meaning_hi": "drone / UAV", "dialect": "Border Tactical Term"},
    "直升机": {"std": "直升机", "meaning_hi": "helicopter", "dialect": "Border Tactical Term"},
    "印军": {"std": "印度军队", "meaning_hi": "Indian army", "dialect": "Border Tactical Term"},
    "印度兵": {"std": "印度士兵", "meaning_hi": "Indian fauji / soldiers", "dialect": "Border Tactical Term"},
    "对面": {"std": "对方", "meaning_hi": "saamne wale / doosri taraf", "dialect": "Border Tactical Term"},
    "有没有动静": {"std": "有没有人活动", "meaning_hi": "kya koi harkat hai", "dialect": "Border Tactical Term"},
    "警惕": {"std": "小心", "meaning_hi": "satark", "dialect": "NLLB Vocab Fix"},
    "扎好": {"std": "绑好", "meaning_hi": "baandh do", "dialect": "Dialect Vocab Fix"},
    "警戒": {"std": "警戒戒备", "meaning_hi": "high alert / chaukanna", "dialect": "Border Tactical Term"},
    "扎营": {"std": "建立营地", "meaning_hi": "camp lagana", "dialect": "Border Tactical Term"},
    "点名": {"std": "点名集合", "meaning_hi": "roll call / haziri", "dialect": "Border Tactical Term"},
    "步话机": {"std": "无线电对讲机", "meaning_hi": "walkie-talkie / radio set", "dialect": "Border Tactical Term"},
    "夜视仪": {"std": "夜视设备", "meaning_hi": "night vision glasses", "dialect": "Border Tactical Term"},

    # Acoustic Homophone Corrections (Automatic fixes for phonetic dialect ASR misinterpretations)
    "稍所": {"std": "哨所", "meaning_hi": "chowki / border post", "dialect": "Border Tactical Term (ASR homophone)"},
    "受着": {"std": "守着", "meaning_hi": "guard karna / chaukanna rehna", "dialect": "Border Tactical Term (ASR homophone)"},
    "前腿": {"std": "向前推进", "meaning_hi": "aage badhao / advance", "dialect": "Border Tactical Term (ASR homophone)"},
    "时控线": {"std": "实际控制线", "meaning_hi": "LAC (Line of Actual Control)", "dialect": "Border Tactical Term (ASR homophone)"},
    "世控线": {"std": "实际控制线", "meaning_hi": "LAC (Line of Actual Control)", "dialect": "Border Tactical Term (ASR homophone)"},
    "搭好": {"std": "布置好", "meaning_hi": "baandh do / theek karo", "dialect": "Border Tactical Term"}
}


_STANDALONE_ZHONG_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s，。！？、；：,.!?;:]))中(?=$|[\s，。！？、；：,.!?;:])"
)


def post_process_tactical_hindi(text: str, source_chinese: str = "") -> str:
    """
    Substitutes awkward literal NMT translations with standard military tactical Hinglish:
    - 'rel ke jaal' -> 'kantedar taar'
    - 'samay par niyantran rekha' -> 'LAC'
    - When source Chinese contains '铁丝网', upgrades generic 'taar/taaron' -> 'kantedar taar'.
    """
    if not text:
        return ""
    subs = [
        (r'\brel ke jaal\b', 'kantedar taar'),
        (r'\blohe ke jaal\b', 'kantedar taar'),
        (r'\bjaal ko theek\b', 'kantedar taar ko theek'),
        (r'\bpair hain\b', 'aage badh rahe hain'),
        (r'\bthodaa peedaa mein rahane diyaa\b', 'chowki par dhyan rakhne ko kaha'),
        (r'\bsamay par niyantran rekhaa?\b', 'LAC'),
        (r'\bsamay niyanstran rekhaa?\b', 'LAC'),
        (r'\bpin kaard\b|\bjaanch steshan\b|\bjaanch chowki\b|\bchekpost\b', 'checkpost'),
        (r'\bvochtavar\b', 'watchtower'),
    ]
    result = text
    for pattern, repl in subs:
        result = re.sub(pattern, repl, result, flags=re.IGNORECASE)

    if "铁丝网" in source_chinese and "kantedar taar" not in result.lower():
        result = re.sub(r'\btaaron\b|\btaar\b', 'kantedar taar', result, flags=re.IGNORECASE)
    if any(k in source_chinese for k in ("实控线", "实际控制线", "时控线", "世控线")) and "lac" not in result.lower():
        result = re.sub(r'\bniyantran rekhaa?\b|\bseema\b', 'LAC', result, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", result).strip()


class DialectNormalizer:
    def __init__(self):
        # Single-pass regex prevents cascading double-replacements across dialect rules
        self.sorted_terms = sorted(DIALECT_DICTIONARY.keys(), key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(t) for t in self.sorted_terms))

    def analyze_and_normalize(self, text: str) -> Tuple[str, List[Dict]]:
        """
        Analyzes Chinese text for dialect markers and returns:
        1. Normalized Standard Chinese (for standard MT models)
        2. Detected dialect metadata list
        """
        if not text:
            return "", []

        detected: List[Dict] = []

        def _replace(match: re.Match) -> str:
            term = match.group(0)
            info = DIALECT_DICTIONARY[term]
            detected.append({
                "term": term,
                "standard": info["std"],
                "meaning_hi": info["meaning_hi"],
                "dialect": info["dialect"],
            })
            return info["std"]

        normalized = self._pattern.sub(_replace, text)
        if _STANDALONE_ZHONG_RE.search(normalized):
            normalized = _STANDALONE_ZHONG_RE.sub("好的", normalized)
            detected.append({
                "term": "中",
                "standard": "好的",
                "meaning_hi": "theek hai",
                "dialect": "Central Plains Mandarin",
            })

        return normalized, detected

    def get_dialect_summary(self, detected_list: List[Dict]) -> str:
        """
        Returns a concise label of dialects detected in the phrase.
        """
        if not detected_list:
            return "Standard Mandarin (Putonghua)"
        
        dialects = set(d["dialect"] for d in detected_list)
        return " / ".join(dialects)


if __name__ == "__main__":
    normalizer = DialectNormalizer()
    test_phrases = [
        "你干啥子？快点顶上去，把铁丝网扎好！",
        "中不中？队长让俺俩在哨所守着，看对面印度兵有没有前推。",
        "咋个办？对面无人机飞过实控线了，赶紧报告！",
        "要得，老子马上去三号哨所集合。"
    ]

    for p in test_phrases:
        norm, det = normalizer.analyze_and_normalize(p)
        dialect_tag = normalizer.get_dialect_summary(det)
        print(f"\nOriginal ({dialect_tag}): {p}")
        print(f"Normalized: {norm}")
        print(f"Detected dialect elements: {[d['term'] + '->' + d['standard'] + ' (' + d['meaning_hi'] + ')' for d in det]}")
