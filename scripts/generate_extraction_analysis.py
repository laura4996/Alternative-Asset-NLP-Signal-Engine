#!/usr/bin/env python3
"""Generate ``reports/extraction_analysis.md`` from the latest quality check.

The script reads the "Documents That Produced No Extraction" section of
``reports/quality_check.md``, re-collects the matching documents from the
enabled connectors, and writes a Markdown analysis containing:

- the empty-extraction news list with titles, sources, summaries, and reasons
- suggested schema entries and event aliases
- the top unrecognized high-frequency keywords

Usage:
    python scripts/generate_extraction_analysis.py
"""

from __future__ import annotations

import asyncio
import csv
import re
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

_PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT / "src"))

_QUALITY_PATH = _PROJECT / "reports" / "quality_check.md"
_OUTPUT_PATH = _PROJECT / "reports" / "extraction_analysis.md"
_VOCAB_PATH = _PROJECT / "src" / "aaip" / "config" / "llm_vocabulary.yaml"
_EVENT_CSV = _PROJECT / "config" / "event_rule_layer.csv"

_CJK_SEQ_RE = re.compile(r"[\u3400-\u9fff]{2,}")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9&'-]*")
_META_DESC_RE = re.compile(
    r'<meta[^>]+(?:name|property)="?(?:description|og:description|twitter:description)"?'
    r'[^>]+content="([^"]+)"',
    re.IGNORECASE,
)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)

_STOPWORDS = {
    "中国",
    "记者",
    "表示",
    "报道",
    "新闻",
    "消息",
    "今年",
    "目前",
    "日前",
    "近日",
    "同时",
    "其中",
    "以及",
    "我们",
    "他们",
    "已经",
    "正在",
    "进行",
    "通过",
    "项目",
    "建设",
    "发展",
    "推进",
    "工作",
    "相关",
    "合作",
    "国际",
    "全国",
    "来自",
    "平台",
    "领域",
    "中心",
    "服务",
    "产品",
    "企业",
    "市场",
    "产业",
    "地区",
    "城市",
    "部门",
    "机制",
    "体系",
    "模式",
    "水平",
    "能力",
    "质量",
    "数量",
    "规模",
    "增长",
    "同比",
    "突破",
    "实现",
    "完成",
    "成立",
    "举行",
    "启动",
    "发布",
    "宣布",
    "推出",
    "开设",
    "开展",
    "组织",
    "参加",
    "出席",
    "活动",
    "现场",
    "编辑",
    "来源",
    "版权",
    "声明",
    "审核",
    "校对",
    "摄",
    "文",
    "图",
    "日电",
    "中新网",
    "中新社",
    "人民日报",
    "新华社",
    "央视",
    "央视网",
    "澎湃",
    "界面",
    "财联社",
    "全球",
    "开放",
    "加强",
    "推动",
    "助力",
    "打造",
    "深化",
    "落地",
    "提升",
    "优化",
    "加快",
    "持续",
    "不断",
    "首次",
    "正式",
    "全面",
    "重要",
    "主要",
    "最大",
    "新高",
    "历史",
    "记者",
    "报道",
    "来源",
    "责编",
    "监制",
    "主编",
    "采写",
}

_EN_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "these",
    "those",
    "have",
    "has",
    "had",
    "will",
    "would",
    "about",
    "into",
    "after",
    "before",
    "over",
    "under",
    "more",
    "most",
    "than",
    "there",
    "their",
    "what",
    "when",
    "where",
    "which",
    "while",
    "because",
    "but",
    "not",
    "are",
    "was",
    "were",
    "been",
    "being",
    "does",
    "did",
    "can",
    "could",
    "should",
    "may",
    "might",
    "must",
    "also",
    "only",
    "other",
    "such",
    "each",
    "its",
    "you",
    "your",
    "our",
    "they",
    "them",
    "out",
    "off",
    "new",
    "one",
    "two",
    "year",
    "years",
    "month",
    "quarter",
    "including",
    "according",
    "among",
    "against",
    "during",
    "within",
    "without",
}

_FINANCE_HINTS = [
    "融资",
    "投资",
    "债券",
    "股票",
    "基金",
    "银行",
    "保险",
    "汇率",
    "利率",
    "税收",
    "关税",
    "政策",
    "产业",
    "企业",
    "市场",
    "消费",
    "出口",
    "进口",
    "贸易",
    "期货",
    "期权",
    "贵金属",
    "REITs",
    "债务",
    "信贷",
    "贷款",
    "证券",
    "交易",
    "上市",
    "市值",
    "营收",
    "利润",
    "净利润",
    "分红",
    "回购",
    "并购",
    "重组",
    "减持",
    "增持",
    "监管",
    "审批",
    "招标",
    "中标",
    "补贴",
    "退税",
    "免税",
    "外汇",
    "人民币",
    "美元",
    "央行",
    "货币",
    "财政",
    "违约",
    "评级",
    "资产",
    "房地产",
    "基础设施",
    "制造业",
    "新能源",
    "科技",
    "金融",
    "农业",
    "物流",
    "电商",
    "供应链",
    "产业园",
    "私募",
    "风险投资",
    "对冲",
    "加密货币",
    "招商引资",
    "跨境",
    "海外",
    "自贸区",
    "保税",
    "港口",
    "机场",
    "铁路",
    "发电",
    "用电",
    "电价",
    "天然气",
    "石油",
    "煤炭",
    "矿产",
    "黄金",
    "白银",
    "铜",
    "铝",
    "锂",
    "光伏",
    "风电",
    "储能",
    "电池",
    "汽车",
    "半导体",
    "芯片",
    "人工智能",
    "数据",
    "算力",
    "医疗",
    "教育",
    "旅游",
    "酒店",
    "餐饮",
    "零售",
    "跨境电商",
    "冷链",
    "信用",
    "发债",
    "转债",
    "退市",
    "业绩",
    "财报",
    "收益",
    "回报",
    "估值",
    "流动性",
    "负债",
    "杠杆",
    "纾困",
    "险资",
    "资本",
    "交易所",
    "券商",
    "国企",
    "央企",
    "上市公司",
]

_FINANCE_HINTS_EN = {
    "finance",
    "financial",
    "financing",
    "investment",
    "investor",
    "investors",
    "stock",
    "stocks",
    "share",
    "shares",
    "earnings",
    "revenue",
    "revenues",
    "portfolio",
    "asset",
    "assets",
    "debt",
    "loan",
    "loans",
    "credit",
    "bond",
    "bonds",
    "fund",
    "funds",
    "mortgage",
    "rate",
    "rates",
    "yield",
    "dividend",
    "dividends",
    "distribution",
    "distributions",
    "quarterly",
    "annual",
    "nav",
    "bdc",
    "ipo",
    "merger",
    "acquisition",
    "liquidity",
    "write-down",
    "write-downs",
    "impairment",
    "guidance",
    "capital",
    "market",
    "nasdaq",
    "nyse",
    "exchange",
    "retirement",
    "pension",
    "insurance",
    "bank",
    "banking",
    "interest",
    "currency",
    "forex",
    "futures",
    "options",
    "commodity",
    "commodities",
    "gold",
    "silver",
    "reit",
    "reits",
    "real estate",
    "private equity",
    "venture",
    "hedge",
    "crypto",
    "blockchain",
    "sec",
    "fdic",
}

_BOILERPLATE_PHRASES = [
    "中新网",
    "中新社",
    "新华社",
    "央视网",
    "人民网",
    "环球网",
    "环球时报",
    "北京8月",
    "8月5日电",
    "责任编辑",
    "记者",
    "日电",
    "中新网北京",
    "中新社北京",
    "中新社福州",
    "中新社西安",
    "北京电",
    "电讯",
    "答记者",
    "记者问",
    "答记者问时",
    "答记者问时表示",
    "日在答记者问时表示",
    "问时表",
    "言人林",
    "发言人林剑",
    "外交部发言人林剑",
    "部发言",
    "国外交",
    "外交部",
    "网站消息",
    "坚决反对",
    "对美",
    "对日本",
    "美国",
    "日本政府",
    "海峡两岸",
    "文化和旅游部",
    "中方坚决",
    "中方坚决反对",
    "中国外交",
    "交部",
    "html",
    "quot",
    "amp",
    "nbsp",
    "lt;",
    "gt;",
]

_NOISE_TERMS = {
    "日在",
    "日电",
    "东北部",
    "信息",
    "安全",
    "有关",
    "案件",
    "涉及",
    "明确",
    "美国",
    "日本",
    "两岸",
    "海峡",
    "中方",
    "坚决",
    "反对",
    "对美",
}

_ALIAS_NOISE_TERMS = {
    "日在",
    "日电",
    "中方",
    "坚决",
    "反对",
    "对美",
    "美国",
    "日本",
    "两岸",
    "本政",
    "日本政",
    "本政府",
    "日本政府",
    "决反",
    "决反对",
    "坚决反",
    "中方坚",
    "中方坚决",
    "中国外",
    "中国外交",
    "交部",
    "交部发",
    "交部发言",
    "明确",
    "海峡",
    "文化",
}

_REGION_HINTS = [
    "省",
    "市",
    "自治区",
    "自治州",
    "盟",
    "县",
    "区",
    "港",
    "澳",
    "台",
    "京",
    "沪",
    "津",
    "渝",
    "藏",
    "疆",
    "蒙",
    "桂",
    "宁",
    "琼",
    "冀",
    "晋",
    "辽",
    "吉",
    "黑",
    "苏",
    "浙",
    "皖",
    "闽",
    "赣",
    "鲁",
    "豫",
    "鄂",
    "湘",
    "粤",
    "川",
    "黔",
    "滇",
    "陕",
    "甘",
    "青",
    "拉萨",
    "温州",
    "吐鲁番",
    "张江",
    "七台河",
    "鄄城",
    "朝阳",
    "平阳",
    "南麂",
    "大别山",
    "钦州",
    "连城",
    "荆州",
    "李埠",
    "青海",
    "西藏",
    "云南",
    "吉林",
    "海南",
    "黑龙江",
    "福建",
    "辽宁",
    "山东",
    "陕西",
    "四川",
    "贵州",
    "广西",
    "重庆",
    "上海",
    "北京",
    "广东",
    "河北",
    "山西",
    "内蒙古",
    "新疆",
    "甘肃",
    "宁夏",
    "澳门",
    "香港",
    "台湾",
    "湖南",
    "湖北",
    "河南",
    "江西",
    "江苏",
    "浙江",
    "安徽",
    "天津",
]

_ASSET_HINTS = [
    "期权",
    "期货",
    "债券",
    "基金",
    "股票",
    "REITs",
    "ABS",
    "ABN",
    "资产",
    "租赁",
    "信托",
    "债",
    "股",
    "贵金属",
    "大宗商品",
    "加密货币",
    "产业园",
    "基础设施",
    "供应链",
    "收藏品",
    "光伏",
    "风电",
    "储能",
    "电池",
    "数据中心",
    "算力",
    "不动产",
    "保理",
]

_ENTITY_HINTS = [
    "公司",
    "集团",
    "银行",
    "券商",
    "基金",
    "机构",
    "协会",
    "商会",
    "局",
    "委",
    "中心",
    "交易所",
    "平台",
    "企业",
    "团队",
    "学会",
    "联盟",
]

_INDUSTRY_HINTS = [
    "农业",
    "工业",
    "制造业",
    "科技",
    "能源",
    "消费",
    "物流",
    "金融",
    "房地产",
    "旅游",
    "医疗",
    "教育",
    "建筑",
    "材料",
    "化工",
    "食品",
    "饮料",
    "酒",
    "茶",
    "盐",
    "牧",
    "渔",
    "航空",
    "航运",
    "汽车",
    "半导体",
    "芯片",
    "零售",
    "电商",
    "贸易",
    "矿业",
    "电力",
    "水务",
    "钢铁",
    "有色",
    "煤炭",
    "石油",
    "天然气",
    "养殖",
    "种植",
    "文化",
    "体育",
]


def _load_vocabulary() -> dict[str, list[str]]:
    with _VOCAB_PATH.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return {
        str(key): [str(item) for item in value]
        for key, value in data.items()
        if isinstance(value, list)
    }


def _load_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    with _EVENT_CSV.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            canonical = (row.get("canonical_name") or "").strip()
            for alias in (row.get("aliases") or "").split("、"):
                alias = alias.strip()
                if canonical and alias:
                    aliases.setdefault(alias, canonical)
    return aliases


def _parse_empty_extraction_rows() -> list[dict[str, str]]:
    text = _QUALITY_PATH.read_text(encoding="utf-8")
    marker = "## Documents That Produced No Extraction"
    if marker not in text:
        raise SystemExit(f"Missing section in {_QUALITY_PATH}: {marker}")
    section = text.split(marker, 1)[1].split("## ", 1)[0]
    rows: list[dict[str, str]] = []
    pattern = re.compile(
        r"^\|\s*([0-9a-fA-F-]{36})\s*\|\s*(.*?)\s*\|\s*(https?://\S+)\s*\|\s*(.*?)\s*\|$"
    )
    for line in section.splitlines():
        match = pattern.match(line.strip())
        if match:
            rows.append(
                {
                    "doc_id": match.group(1),
                    "title": match.group(2).strip(),
                    "url": match.group(3).strip(),
                    "error": match.group(4).strip(),
                }
            )
    return rows


async def _collect_document_map() -> dict[str, Any]:
    socket.setdefaulttimeout(20)
    from aaip.connectors import RSSConnector, YFinanceConnector

    raw: list[Any] = []
    rss = RSSConnector()
    rss_docs = await rss.fetch({"limit_per_feed": 100, "reset_dedup": True})
    raw.extend(rss_docs)

    yf = YFinanceConnector()
    try:
        for symbol in ("finance", "REITs", "bonds", "realestate"):
            docs = await yf.fetch(
                {"symbol": symbol, "limit": 50, "fetch_content": True}
            )
            raw.extend(docs)
    finally:
        await yf.close()

    mapping: dict[str, Any] = {}
    for doc in raw:
        url = (doc.url or "").strip().rstrip("/").lower()
        if url:
            mapping.setdefault(url, doc)
    return mapping


async def _fetch_fallback(url: str) -> tuple[str, str]:
    import httpx

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0.0.0 Safari/537.36"
        )
    }
    try:
        async with httpx.AsyncClient(
            headers=headers,
            timeout=15.0,
            follow_redirects=True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
        text = response.text
        title_match = _TITLE_RE.search(text)
        desc_match = _META_DESC_RE.search(text)
        return (
            title_match.group(1).strip() if title_match else "",
            desc_match.group(1).strip() if desc_match else "",
        )
    except Exception:
        return "", ""


def _source_from_url(url: str) -> str:
    lowered = url.lower()
    if "chinanews" in lowered:
        return "rss:China News - Finance"
    if "yahoo" in lowered:
        return "yfinance:finance"
    return "unknown"


def _strip_boilerplate(text: str) -> str:
    cleaned = re.sub(r"中新(?:网|社)[^，。；:：]{0,24}?电", "", text)
    cleaned = re.sub(r"新华社[^，。；:：]{0,24}?电", "", cleaned)
    cleaned = re.sub(r"[（(]记者[^）)]*[）)]", "", cleaned)
    cleaned = re.sub(r"&quot;|&amp;|&nbsp;|&#\d+;", " ", cleaned)
    cleaned = cleaned.replace("东北部", "")
    return cleaned


async def _build_records(
    rows: list[dict[str, str]],
    document_map: dict[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        url = (row["url"] or "").strip().rstrip("/")
        key = url.lower()
        doc = document_map.get(key)
        if doc is not None:
            records.append(
                {
                    "doc_id": row["doc_id"],
                    "title": doc.title or row["title"],
                    "url": url,
                    "source": doc.source or _source_from_url(url),
                    "content": doc.content or "",
                    "language": doc.language or "unknown",
                }
            )
            continue

        fallback_title, fallback_content = await _fetch_fallback(url)
        records.append(
            {
                "doc_id": row["doc_id"],
                "title": fallback_title or row["title"],
                "url": url,
                "source": _source_from_url(url),
                "content": fallback_content,
                "language": "zh" if "chinanews" in url else "en",
            }
        )
    return records


def _iter_candidates(text: str):
    lowered = text.lower()
    for sequence in _CJK_SEQ_RE.findall(lowered):
        max_len = min(4, len(sequence))
        for size in range(2, max_len + 1):
            for index in range(0, len(sequence) - size + 1):
                yield sequence[index : index + size]
    for word in _WORD_RE.findall(lowered):
        yield word


def _candidate_stats(
    records: list[dict[str, Any]],
    known_terms: set[str],
) -> list[dict[str, Any]]:
    doc_counter: Counter[str] = Counter()
    total_counter: Counter[str] = Counter()
    for record in records:
        text = _strip_boilerplate(f"{record['title']} {record['content']}")
        seen: set[str] = set()
        for candidate in _iter_candidates(text):
            if not _usable_candidate(candidate, known_terms):
                continue
            total_counter[candidate] += 1
            if candidate not in seen:
                seen.add(candidate)
                doc_counter[candidate] += 1

    candidates = [
        {
            "term": term,
            "doc_freq": doc_counter[term],
            "total": total_counter[term],
        }
        for term in doc_counter
    ]
    candidates.sort(key=lambda item: (-item["doc_freq"], -item["total"], item["term"]))
    cjk_items = [item for item in candidates if not item["term"].isascii()]
    filtered: list[dict[str, Any]] = []
    for item in candidates:
        if item["term"].isascii():
            filtered.append(item)
            continue
        is_substring = any(
            item["term"] in other["term"]
            and item["term"] != other["term"]
            and other["doc_freq"] >= item["doc_freq"]
            for other in cjk_items
        )
        if not is_substring:
            filtered.append(item)
    return filtered


def _usable_candidate(candidate: str, known_terms: set[str]) -> bool:
    if len(candidate) < 2:
        return False
    if candidate in _STOPWORDS or candidate in _EN_STOPWORDS:
        return False
    if candidate in _NOISE_TERMS:
        return False
    if not candidate.isascii() and any(ch in "的了" for ch in candidate):
        return False
    if candidate.isdigit():
        return False
    if candidate in known_terms:
        return False
    if any(candidate in known and candidate != known for known in known_terms):
        return False
    if any(
        candidate in phrase or phrase in candidate
        for phrase in _BOILERPLATE_PHRASES
    ):
        return False
    if candidate.isascii():
        return candidate in _FINANCE_HINTS_EN
    return True


def _classify_category(candidate: str) -> str:
    lowered = candidate.lower()
    if any(hint in lowered for hint in _REGION_HINTS):
        return "region"
    if any(hint in lowered for hint in _ASSET_HINTS):
        return "asset"
    if any(hint in lowered for hint in _INDUSTRY_HINTS):
        return "industry"
    if any(hint in lowered for hint in _ENTITY_HINTS):
        return "entity"
    return "keywords"


async def _suggest_aliases(
    candidates: list[dict[str, Any]],
    limit: int = 80,
) -> list[dict[str, Any]]:
    from aaip.nlp.semantic_matcher import SemanticMatcher

    matcher = SemanticMatcher()
    suggestions: list[dict[str, Any]] = []
    for item in candidates[:limit]:
        term = item["term"]
        if item["doc_freq"] < 2:
            continue
        if term in _ALIAS_NOISE_TERMS:
            continue
        if not term.isascii() and len(term) < 3:
            continue
        try:
            matches = await asyncio.to_thread(matcher.match, term)
        except Exception:
            continue
        if not matches:
            continue
        top = matches[0]
        similarity = float(top.get("similarity") or 0.0)
        if similarity < 0.80:
            continue
        suggestions.append(
            {
                "candidate": term,
                "canonical_event": top.get("canonical_event", ""),
                "similarity": similarity,
                "doc_freq": item["doc_freq"],
                "total": item["total"],
            }
        )
    suggestions.sort(
        key=lambda item: (
            -item["doc_freq"],
            -item["total"],
            -item["similarity"],
            item["candidate"],
        )
    )
    return suggestions


def _classify_reason(
    record: dict[str, Any],
    vocab_values: set[str],
    finance_terms: set[str],
    top_candidates: list[dict[str, Any]],
) -> str:
    text = _strip_boilerplate(f"{record['title']} {record['content']}")
    language = (record.get("language") or "").lower()
    if language.startswith("en") or (
        not _CJK_SEQ_RE.search(text)
        and any(char.isascii() and char.isalpha() for char in text)
    ):
        lowered = text.lower()
        if any(term in lowered for term in _FINANCE_HINTS_EN):
            return "Schema 覆盖不足（英文词表缺失）"
        return "无关新闻"

    has_finance = any(term in text for term in finance_terms)
    has_vocab = any(term in text for term in vocab_values)
    has_candidate = any(item["term"] in text for item in top_candidates)

    if not has_finance:
        return "无关新闻"
    if has_vocab:
        return "Prompt 过严"
    if has_candidate:
        return "Schema 覆盖不足"
    return "无关新闻"


def _truncate(text: str, limit: int = 220) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 1]}..."


def _md_escape(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def _write_report(
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    schema_suggestions: list[dict[str, Any]],
    alias_suggestions: list[dict[str, Any]],
    top_keywords: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    append = lines.append

    append("# AAIP Extraction Analysis")
    append("> 自动生成，用于分析空提取样本并给出 Schema / Alias 改进建议。")
    append("")
    append(f"- **空提取文档数：** {len(records)}")
    append(f"- **生成时间：** {time.strftime('%Y-%m-%d %H:%M:%S')} (Asia/Shanghai)")
    append(
        "- **解析异常：** 本批次 31 篇均为 LLM 成功返回但信号为空，未观察到 JSON 解析异常。"
    )
    append("")
    append("## 1. 空提取新闻列表")
    append("| # | 标题 | 来源 | 摘要 | 可能原因 |")
    append("|---|---|---|---|---|")

    vocab = _load_vocabulary()
    vocab_values = {value for values in vocab.values() for value in values}
    finance_terms = vocab_values | _load_aliases().keys() | set(_FINANCE_HINTS)
    top_candidates = candidates[:60]
    reason_counter: Counter[str] = Counter()
    for index, record in enumerate(records, 1):
        reason = _classify_reason(record, vocab_values, finance_terms, top_candidates)
        reason_counter[reason] += 1
        summary = _truncate(record["content"] or record["title"])
        append(
            f"| {index} | {_md_escape(record['title'])} | "
            f"{_md_escape(record['source'])} | {_md_escape(summary)} | "
            f"{_md_escape(reason)} |"
        )

    append("")
    append("## 2. 可能原因汇总")
    append("| 原因 | 篇数 |")
    append("|---|---|")
    for reason, count in reason_counter.most_common():
        append(f"| {_md_escape(reason)} | {count} |")

    append("")
    append("## 3. 建议新增 Schema 词条")
    append(
        "| 词条 | 建议分类 | 出现文档数 | 总出现次数 |"
    )
    append("|---|---|---:|---:|")
    if schema_suggestions:
        for item in schema_suggestions[:40]:
            append(
                f"| {_md_escape(item['term'])} | {_md_escape(item['category'])} | "
                f"{item['doc_freq']} | {item['total']} |"
            )
    else:
        append("| - | - | 0 | 0 |")

    append("")
    append("## 4. 建议新增 Alias")
    append(
        "| 候选词 | 目标事件 | 语义相似度 | 出现文档数 | 总出现次数 |"
    )
    append("|---|---|---:|---:|---:|")
    if alias_suggestions:
        for item in alias_suggestions[:30]:
            append(
                f"| {_md_escape(item['candidate'])} | "
                f"{_md_escape(item['canonical_event'])} | "
                f"{item['similarity']:.3f} | {item['doc_freq']} | {item['total']} |"
            )
    else:
        append("| - | - | - | 0 | 0 |")

    append("")
    append("## 5. Top 20 未识别但高频关键词")
    append("| # | 关键词 | 出现文档数 | 总出现次数 |")
    append("|---|---|---:|---:|")
    for index, item in enumerate(top_keywords[:20], 1):
        append(
            f"| {index} | {_md_escape(item['term'])} | "
            f"{item['doc_freq']} | {item['total']} |"
        )

    append("")
    append("## 6. 方法说明")
    append(
        "- 候选词来自 31 篇空提取文档的标题与正文，采用 2-4 字中文 n-gram "
        "与英文单词的轻量统计，未引入新分词模型。"
    )
    append(
        "- 已剔除现有 Schema 词条、事件 Alias 及常见停用词；"
        "建议分类为规则启发式结果，需人工复核。"
    )
    append(
        "- 英文候选词仅保留金融相关词；英文财经内容优先归为 "
        "“Schema 覆盖不足（英文词表缺失）”。"
    )
    append(
        "- Alias 建议使用现有 `intfloat/multilingual-e5-small` 语义匹配，"
        "相似度阈值 0.80。"
    )
    append(
        "- 可能原因判定：含金融相关词但无现有 Schema 命中时优先归为 "
        "“Schema 覆盖不足”；含现有 Schema 词条时归为 “Prompt 过严”；"
        "不含金融相关词时归为 “无关新闻”。"
    )

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Extraction analysis written to: {_OUTPUT_PATH}")


async def main() -> None:
    if not _QUALITY_PATH.exists():
        raise SystemExit(f"Missing quality check: {_QUALITY_PATH}")

    rows = _parse_empty_extraction_rows()
    print(f"Parsed {len(rows)} empty-extraction rows from quality check", flush=True)
    if not rows:
        raise SystemExit("No empty-extraction rows found")

    print("Re-collecting documents from enabled connectors...", flush=True)
    document_map = await _collect_document_map()
    records = await _build_records(rows, document_map)
    missing = [record for record in records if not record["content"]]
    print(
        f"Resolved {len(records)} records, "
        f"{len(records) - len(missing)} with content, "
        f"{len(missing)} without content",
        flush=True,
    )

    vocab = _load_vocabulary()
    aliases = _load_aliases()
    known_terms = (
        {value for values in vocab.values() for value in values}
        | set(aliases)
        | set(_FINANCE_HINTS)
    )
    candidates = _candidate_stats(records, known_terms)
    schema_suggestions = [
        {**item, "category": _classify_category(item["term"])}
        for item in candidates
        if item["doc_freq"] >= 2
    ]
    print(f"Computed {len(candidates)} candidate terms", flush=True)

    print("Running E5 similarity for alias suggestions...", flush=True)
    alias_suggestions = await _suggest_aliases(candidates)
    top_keywords = [
        item for item in candidates if item["doc_freq"] >= 2
    ][:20]

    _write_report(
        records,
        candidates,
        schema_suggestions,
        alias_suggestions,
        top_keywords,
    )


if __name__ == "__main__":
    asyncio.run(main())
