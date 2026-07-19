"""
╔══════════════════════════════════════════════════════════════╗
║          梦华录 · 开封数字遗产文旅平台                      ║
║          MengHuaLu · Kaifeng Digital Heritage Tourism       ║
║                                                              ║
║  基于 RAG 技术的开封非遗个性化游览线路推荐系统               ║
║  技术栈: LangChain + ChromaDB + DeepSeek LLM + Gradio       ║
╚══════════════════════════════════════════════════════════════╝
"""

import json
import os
from pathlib import Path
from typing import List, Dict

# LangChain 核心
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# DeepSeek LLM（OpenAI 兼容接口）
from langchain_openai import ChatOpenAI

# Gradio
import gradio as gr

# ============================================================
#  全局配置
# ============================================================
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "heritage-items.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"  # 中文嵌入模型，轻量高效

# 开封非遗分类及对应颜色
CATEGORY_COLORS = {
    "传统音乐": "#E74C3C",
    "传统美术": "#E67E22",
    "传统技艺": "#2ECC71",
    "传统戏剧": "#3498DB",
    "曲艺": "#9B59B6",
    "传统体育、游艺与竞技": "#1ABC9C",
    "传统体育、游艺与杂技": "#1ABC9C",
    "民间文学": "#F39C12",
}

# 游览主题模板
TOUR_THEMES = {
    "宋韵雅乐之旅": {
        "categories": ["传统音乐", "曲艺"],
        "duration": "半天",
        "desc": "聆听千年宋韵，感受大相国寺梵乐与开封盘鼓的震撼",
        "icon": "🎵",
    },
    "匠心手作之旅": {
        "categories": ["传统美术", "传统技艺"],
        "duration": "一天",
        "desc": "探访朱仙镇年画、汴绣、官瓷，亲手触摸宋代匠心",
        "icon": "🎨",
    },
    "市井百戏之旅": {
        "categories": ["传统体育、游艺与竞技", "传统体育、游艺与杂技", "传统戏剧"],
        "duration": "半天",
        "desc": "看斗鸡、赏蹴鞠、观罗卷戏，穿越回北宋街头",
        "icon": "🎭",
    },
    "舌尖上的汴京": {
        "categories": ["传统技艺"],
        "keywords": ["食", "包", "鸡", "酒", "糖", "面"],
        "duration": "一天",
        "desc": "灌汤包、桶子鸡、祥符酿酒……品味千年汴梁味道",
        "icon": "🍜",
    },
    "梦华录全景游": {
        "categories": [],  # 全品类
        "duration": "两天",
        "desc": "跟随《东京梦华录》的文字，全景式体验开封非遗精华",
        "icon": "🏯",
    },
}

# 游客偏好选项
PREFERENCE_OPTIONS = [
    "🎵 传统音乐", "🎨 传统美术", "🔧 传统技艺",
    "🎭 传统戏剧/曲艺", "🤸 传统体育/游艺", "📖 民间文学",
    "🍜 美食类非遗", "🏯 梦华录中提及的非遗",
]


# ============================================================
#  第一步：加载 & 解析遗址数据集
# ============================================================
def load_heritage_data(filepath: Path) -> List[Dict]:
    """
    从 JSONL 文件加载开封非遗数据。
    每行是一个完整的 JSON 对象。
    """
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                items.append(item)
            except json.JSONDecodeError:
                continue
    print(f"✅ 成功加载 {len(items)} 条非遗数据")
    return items


def build_rich_document(item: Dict) -> Document:
    """
    将单条非遗数据构造成 LangChain Document，
    富含语义信息，便于向量检索。
    """
    # 构造丰富文本：名称 + 分类 + 朝代 + 简介 + 保护现状 + 演变
    parts = [
        f"【名称】{item.get('name', '未知')}",
        f"【非遗级别】{item.get('heritageLevel', '未知')}",
        f"【地区】{item.get('representativeRegion', '开封')}",
        f"【类别】{item.get('category', '未知')}",
        f"【起源时期】{item.get('originPeriod', '未知')}",
        f"【简介】{item.get('intro', '')}",
        f"【保护现状】{item.get('protectionStatus', '')}",
        f"【历史演变】{item.get('evolution', '')}",
    ]

    # 如果有梦华录记载，附加原文
    dreams = item.get("dreamRecords", [])
    if dreams:
        dreams_text = "；".join(dreams)
        parts.append(f"【《东京梦华录》记载】{dreams_text}")

    page_content = "\n".join(parts)

    # 元数据用于过滤和展示
    metadata = {
        "name": item.get("name", "未知"),
        "heritageLevel": item.get("heritageLevel", ""),
        "category": item.get("category", ""),
        "originPeriod": item.get("originPeriod", ""),
        "region": item.get("representativeRegion", ""),
        "layer": item.get("layer", 0),
        "sourceLayer": item.get("sourceLayer", ""),
        "hasDreamRecord": item.get("hasDreamRecord", False),
        "dreamRecords": json.dumps(dreams, ensure_ascii=False),
        "intro": item.get("intro", ""),
        "protectionStatus": item.get("protectionStatus", ""),
        "evolution": item.get("evolution", ""),
        "imageNotes": json.dumps(item.get("imageNotes", []), ensure_ascii=False),
    }

    return Document(page_content=page_content, metadata=metadata)


# ============================================================
#  第二步：构建/加载向量数据库 (ChromaDB)
# ============================================================
def get_embedding_model():
    """获取中文嵌入模型（使用 BGE，用国内镜像加速下载）"""
    # 使用 HF 国内镜像，避免被墙
    mirror_url = "https://hf-mirror.com"
    os.environ.setdefault("HF_ENDPOINT", mirror_url)
    print(f"🤖 加载嵌入模型: {EMBEDDING_MODEL}")
    print(f"   📡 使用镜像: {mirror_url}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    items: List[Dict],
    embeddings: HuggingFaceEmbeddings,
    persist_dir: str,
    force_rebuild: bool = False,
) -> Chroma:
    """
    构建或加载 ChromaDB 向量数据库。
    如果 force_rebuild=True 或数据库为空，则重新构建。
    """
    if force_rebuild or not Path(persist_dir).exists() or not any(Path(persist_dir).iterdir()):
        print("🔨 正在构建向量数据库...")

        documents = [build_rich_document(item) for item in items]

        # 清除旧数据
        import shutil
        if Path(persist_dir).exists():
            shutil.rmtree(persist_dir)
            print("   🗑️  已清除旧数据库")

        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name="kaifeng_heritage",
        )
        print(f"✅ 向量数据库构建完成，共 {len(documents)} 条记录")

    else:
        print("📂 加载已有向量数据库...")
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="kaifeng_heritage",
        )
        try:
            count = vector_store._collection.count()
        except Exception:
            count = len(vector_store.get()["ids"]) if vector_store.get() else 0
        print(f"✅ 向量数据库加载完成，共 {count} 条记录")

    return vector_store


# ============================================================
#  第三步：构建 RAG 链 (LangChain + DeepSeek LLM)
# ============================================================
def build_rag_chain(vector_store: Chroma):
    """
    构建完整的 RAG 链：
    检索（ChromaDB） → 上下文注入 → DeepSeek LLM 生成回答
    """

    # DeepSeek LLM（OpenAI 兼容接口）
    deepseek_api_key = "sk-72e86c7880424d8d858d6fe1f3324c4e"

    if not deepseek_api_key:
        print("⚠️  未找到 API Key，将使用纯检索模式（无 AI 生成）")
        llm = None
    else:
        print(f"🔑 检测到 DeepSeek API Key，启用 AI 智能生成模式")
        llm = ChatOpenAI(
            model="deepseek-chat",
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com",
            temperature=0.7,
            max_tokens=2048,
        )

    # 检索器：MMR 保证结果多样性
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 15},
    )

    def format_docs(docs: List[Document]) -> str:
        """将检索到的文档格式化为 LLM 上下文字符串"""
        formatted = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            header = (
                f"--- 非遗 #{i}: {meta.get('name', '未知')} "
                f"| {meta.get('category', '')} | {meta.get('heritageLevel', '')} ---"
            )
            formatted.append(header)
            formatted.append(doc.page_content)
            formatted.append("")
        return "\n".join(formatted)

    # ══════════════════════════════════════════════════
    #  游览线路规划 Prompt
    # ══════════════════════════════════════════════════
    ROUTE_SYSTEM_PROMPT = """你是一位资深的开封文化旅游规划专家，名叫"梦华君"。
你精通《东京梦华录》和开封所有非物质文化遗产，专门为游客定制个性化游览线路。

【核心原则】
1. 结合《东京梦华录》原文中的历史场景，让游客感受到"穿越回北宋汴京"
2. 推荐 3-5 个非遗体验点，按合理的游览顺序排列
3. 每个点位说明：非遗名称 + 推荐理由 + 建议停留时间
4. 提供完整的游览动线（从哪里开始，到哪里结束）
5. 推荐与线路匹配的特色美食
6. 附上《东京梦华录》中的相关原文作为点缀
7. 给出行程贴士（交通、时间安排、注意事项）

【输出格式】用 Markdown，语言优美、热情、有文化底蕴。像一位热情的当地文化导游在说话。"""

    route_prompt = ChatPromptTemplate.from_messages([
        ("system", ROUTE_SYSTEM_PROMPT),
        ("user", "【游客需求】\n{question}\n\n【相关非遗资料】\n{context}"),
    ])

    # ══════════════════════════════════════════════════
    #  知识问答 Prompt
    # ══════════════════════════════════════════════════
    QA_SYSTEM_PROMPT = """你是一位精通开封历史文化的导游"梦华君"，熟悉《东京梦华录》和开封所有非遗。

请根据参考资料回答游客的问题。要求：
1. 回答要准确、有深度，引用《东京梦华录》原文
2. 如果资料不足以回答，诚实说明并推荐相关内容
3. 语言亲切专业，展现宋代汴京的文化魅力
4. 用 Markdown 格式输出，层次分明"""

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", QA_SYSTEM_PROMPT),
        ("user", "【游客问题】\n{question}\n\n【参考资料】\n{context}"),
    ])

    # ══════════════════════════════════════════════════
    #  构建链
    # ══════════════════════════════════════════════════
    if llm:
        # === 有 LLM：完整 RAG 链（检索 + DeepSeek 生成）===
        def llm_route_handler(inputs: Dict) -> str:
            question = inputs["question"]
            docs = retriever.invoke(question)
            context = format_docs(docs)
            messages = route_prompt.format_messages(question=question, context=context)
            return llm.invoke(messages).content

        def llm_qa_handler(inputs: Dict) -> str:
            question = inputs["question"]
            docs = retriever.invoke(question)
            context = format_docs(docs)
            messages = qa_prompt.format_messages(question=question, context=context)
            return llm.invoke(messages).content

        route_chain = RunnableLambda(llm_route_handler)
        qa_chain = RunnableLambda(llm_qa_handler)
    else:
        # === 无 LLM：纯检索 + 模板格式化（离线降级模式）===
        print("📋 运行在纯检索模式（模板组装，不依赖 AI）")

        def retrieve_and_plan_route(inputs: Dict) -> str:
            question = inputs["question"]
            docs = retriever.invoke(question)
            items_info = []
            for doc in docs:
                meta = doc.metadata
                dreams_raw = meta.get("dreamRecords", "[]")
                try:
                    dreams = json.loads(dreams_raw)
                    dream_quote = dreams[0][:120] + "……" if dreams else ""
                except (json.JSONDecodeError, IndexError):
                    dream_quote = ""
                items_info.append({
                    "name": meta.get("name", ""),
                    "category": meta.get("category", ""),
                    "level": meta.get("heritageLevel", ""),
                    "intro_short": meta.get("intro", "")[:250],
                    "period": meta.get("originPeriod", ""),
                    "dream": dream_quote,
                })
            return format_tour_route(items_info, question)

        def retrieve_and_answer(inputs: Dict) -> str:
            question = inputs["question"]
            docs = retriever.invoke(question)
            context = format_docs(docs)
            return format_qa_answer(context, question, docs)

        route_chain = RunnableLambda(retrieve_and_plan_route)
        qa_chain = RunnableLambda(retrieve_and_answer)

    return route_chain, qa_chain, retriever


# ============================================================
#  第四步：回复格式化（优美的输出）
# ============================================================
def format_tour_route(items_info: List[Dict], user_query: str) -> str:
    """将检索到的非遗信息格式化为优美的游览线路"""

    if not items_info:
        return "😔 抱歉，没有找到与您需求匹配的非遗项目。请尝试其他关键词。"

    # 分析用户意图
    query_lower = user_query.lower()
    if any(w in query_lower for w in ["吃", "食", "美食", "味", "酒", "鸡", "包"]):
        theme = "舌尖上的汴京"
        theme_icon = "🍜"
    elif any(w in query_lower for w in ["音乐", "乐", "鼓", "梵", "歌", "曲", "坠子"]):
        theme = "宋韵雅乐之旅"
        theme_icon = "🎵"
    elif any(w in query_lower for w in ["手", "艺", "做", "制", "绣", "瓷", "画", "年画"]):
        theme = "匠心手作之旅"
        theme_icon = "🎨"
    elif any(w in query_lower for w in ["戏", "剧", "表演", "斗鸡", "蹴鞠", "石锁"]):
        theme = "市井百戏之旅"
        theme_icon = "🎭"
    else:
        theme = "梦华录全景游"
        theme_icon = "🏯"

    # 选最多5个
    selected = items_info[:5]

    lines = [
        f"# {theme_icon} {theme} —— 您的专属开封非遗之旅",
        "",
        f"*「东京梦华，汴水秋声。千年遗韵，尽在此行。」*",
        "",
        "---",
        "",
        "## 🗺️ 游览动线",
        "",
    ]

    time_options = ["09:00", "10:00", "11:00", "14:00", "15:00", "16:00"]
    for i, item in enumerate(selected):
        icon = CATEGORY_COLORS.get(item["category"], "📍")[:1]  # emoji fallback
        category_emoji = {
            "传统音乐": "🎵", "传统美术": "🎨", "传统技艺": "🔧",
            "传统戏剧": "🎭", "曲艺": "🎤", "传统体育、游艺与竞技": "🤸",
            "传统体育、游艺与杂技": "🤸", "民间文学": "📖",
        }.get(item["category"], "📍")

        time = time_options[i] if i < len(time_options) else "自由安排"
        stay = "60 分钟" if i < 3 else "45 分钟"

        lines.append(f"### 第 {i+1} 站 | {time} | 停留约 {stay}")
        lines.append(f"**{category_emoji} {item['name']}**  ({item['level']})")
        lines.append(f"> 类别：{item['category']} | 起源：{item['period']}")
        lines.append(f"> {item['intro_short']}")

        if item["dream"]:
            lines.append(f"> 📜 *《东京梦华录》：{item['dream']}*")

        lines.append("")
        if i < len(selected) - 1:
            lines.append("⬇️ 步行/乘车前往下一站")
            lines.append("")

    # 美食推荐
    food_items = [it for it in items_info if it["category"] == "传统技艺" and
                  any(kw in it["name"] + it.get("intro_short", "") for kw in ["包", "鸡", "酒", "糖", "食"])]
    if food_items:
        lines.append("---")
        lines.append("## 🍜 沿途美食推荐")
        for food in food_items[:2]:
            lines.append(f"- **{food['name']}**：{food['intro_short'][:100]}……")

    lines.extend([
        "",
        "---",
        "",
        "## 💡 实用贴士",
        "- 🕐 建议出发前查阅各非遗场馆的开放时间",
        "- 📱 可关注「开封市非物质文化遗产保护中心」公众号获取最新展演信息",
        "- 🚌 开封老城区景点密集，建议骑行或步行游览",
        "- 📖 推荐携带《东京梦华录》选读，边游边品",
        "",
        "> *「太平日久，人物繁阜，垂髫之童，但习鼓舞；班白之老，不识干戈。」*",
        "> —— 《东京梦华录·序》",
    ])

    return "\n".join(lines)


def format_qa_answer(context: str, question: str, docs: List[Document]) -> str:
    """格式化为知识问答回复"""
    if not docs:
        return (
            "😔 抱歉，我没有找到与您问题直接相关的开封非遗资料。\n\n"
            "建议您尝试：\n"
            "- 询问具体的非遗项目名称（如「朱仙镇木版年画」）\n"
            "- 询问非遗类别（如「开封有哪些传统音乐」）\n"
            "- 询问梦华录中的记载（如「梦华录中提到了哪些美食」）\n"
        )

    lines = [
        "# 📚 开封非遗知识问答",
        "",
        f"**您的问题**：{question}",
        "",
        "---",
        "",
    ]

    for i, doc in enumerate(docs[:4], 1):
        meta = doc.metadata

        category_emoji = {
            "传统音乐": "🎵", "传统美术": "🎨", "传统技艺": "🔧",
            "传统戏剧": "🎭", "曲艺": "🎤", "传统体育、游艺与竞技": "🤸",
            "传统体育、游艺与杂技": "🤸", "民间文学": "📖",
        }.get(meta.get("category", ""), "📍")

        lines.append(f"### {category_emoji} {meta.get('name', '未知')}")
        lines.append(f"- **非遗级别**：{meta.get('heritageLevel', '未知')}")
        lines.append(f"- **类别**：{meta.get('category', '未知')}")
        lines.append(f"- **起源**：{meta.get('originPeriod', '未知')}")
        lines.append(f"- **简介**：{meta.get('intro', '暂无')[:300]}")
        lines.append(f"- **保护现状**：{meta.get('protectionStatus', '暂无')[:200]}")

        # 梦华录记载
        try:
            dreams = json.loads(meta.get("dreamRecords", "[]"))
            if dreams:
                lines.append(f"- **《东京梦华录》记载**：")
                for dream in dreams[:2]:
                    lines.append(f"  > {dream[:150]}")
        except json.JSONDecodeError:
            pass

        lines.append("")

    lines.extend([
        "---",
        "> 💡 提示：您可以继续追问具体细节，或输入「帮我规划一条美食之旅」来获取游览线路。",
    ])

    return "\n".join(lines)


# ============================================================
#  第五步：游览线路模板（预设主题）
# ============================================================
def get_preset_tour(themes_data: List[Dict]) -> Dict[str, str]:
    """构建预设主题线路"""
    tours = {}
    for theme_name, config in TOUR_THEMES.items():
        categories = config["categories"]
        keywords = config.get("keywords", [])

        matched = []
        for item in themes_data:
            cat = item.get("category", "")
            name = item.get("name", "")
            if categories and cat not in categories:
                # 关键词额外匹配
                if keywords:
                    if not any(kw in name for kw in keywords):
                        continue
                else:
                    continue
            matched.append(item)

        # 去重并限制
        seen = set()
        unique = []
        for m in matched:
            if m["name"] not in seen:
                seen.add(m["name"])
                unique.append(m)
        matched = unique[:5]

        # 格式化
        lines = [
            f"# {config['icon']} {theme_name}",
            f"*{config['desc']}*",
            f"⏱ 建议时长：{config['duration']}",
            "",
            "---",
            "",
        ]
        for i, item in enumerate(matched, 1):
            cat_emoji = {
                "传统音乐": "🎵", "传统美术": "🎨", "传统技艺": "🔧",
                "传统戏剧": "🎭", "曲艺": "🎤", "传统体育、游艺与竞技": "🤸",
                "传统体育、游艺与杂技": "🤸", "民间文学": "📖",
            }.get(item.get("category", ""), "📍")

            level_star = {"国家级": "⭐⭐⭐", "省级": "⭐⭐", "市级": "⭐"}.get(
                item.get("heritageLevel", ""), "⭐"
            )

            lines.append(f"### {i}. {cat_emoji} {item['name']} {level_star}")
            lines.append(f"> {item.get('intro', '')[:200]}……")

            dreams = item.get("dreamRecords", [])
            if dreams:
                lines.append(f"> 📜 *{dreams[0][:120]}……*")
            lines.append("")

        lines.extend([
            "---",
            "> 在下方对话框输入「帮我细化这条线路」获取更详细的行程安排~",
        ])
        tours[theme_name] = "\n".join(lines)

    return tours


# ============================================================
#  第六步：Gradio Web 界面
# ============================================================
def create_ui(
    route_chain,
    qa_chain,
    retriever,
    all_items: List[Dict],
    preset_tours: Dict[str, str],
):
    """构建 Gradio 界面"""

    # ===== 主题色调：开封/宋代风韵 =====
    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="stone",
        neutral_hue="slate",
    ).set(
        body_background_fill="#fdf6ec",
        block_background_fill="#fffef9",
        block_border_width="1px",
        block_border_color="#d4b896",
        block_title_text_color="#8b4513",
        button_primary_background_fill="#c1793d",
        button_primary_text_color="#ffffff",
    )

    custom_css = """
    .heritage-title {
        font-family: 'STKaiti', 'KaiTi', serif;
        color: #5c2d0a;
        text-align: center;
    }
    .ancient-border {
        border: 2px solid #c9a87c;
        border-radius: 8px;
        padding: 12px;
        background: linear-gradient(135deg, #fef9f0 0%, #fdf3e4 100%);
    }
    footer { visibility: hidden; }
    """

    with gr.Blocks(
        title="梦华录 · 开封数字遗产文旅平台",
        theme=theme,
        css=custom_css,
        head="""
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        """,
    ) as app:

        # ===== 页眉 =====
        gr.HTML("""
        <div style="text-align:center; padding: 30px 0 10px 0;">
            <h1 style="font-family: 'STKaiti', 'KaiTi', 'SimSun', serif;
                       font-size: 3em; color: #5c2d0a; margin: 0;
                       text-shadow: 2px 2px 4px rgba(0,0,0,0.1);">
                🏯 梦华录 · 开封数字遗产文旅平台
            </h1>
            <p style="font-family: 'STKaiti', 'KaiTi', serif;
                      font-size: 1.2em; color: #8b7355; margin-top: 8px;">
                《东京梦华录》× 非遗传承 × AI智能导览
            </p>
            <p style="color: #b0a090; font-size: 0.9em;">
                Powered by RAG · LangChain · ChromaDB
            </p>
        </div>
        """)

        # ===== 统计信息栏 =====
        stats = {
            "国家级": sum(1 for it in all_items if it.get("heritageLevel") == "国家级"),
            "省级": sum(1 for it in all_items if it.get("heritageLevel") == "省级"),
            "市级": sum(1 for it in all_items if it.get("heritageLevel") == "市级"),
            "有梦华录记载": sum(1 for it in all_items if it.get("hasDreamRecord")),
            "总非遗项目": len(all_items),
        }

        stats_html = f"""
        <div style="display:flex; justify-content:center; gap:24px; flex-wrap:wrap;
                    padding:16px; background:linear-gradient(135deg, #fdf6ec 0%, #fef9f0 100%);
                    border:1px solid #d4b896; border-radius:12px; margin:12px 0;">
            <div style="text-align:center; min-width:80px;">
                <div style="font-size:2em;">🏅</div>
                <div style="font-size:1.6em; font-weight:bold; color:#c0392b;">{stats['国家级']}</div>
                <div style="color:#8b7355;">国家级非遗</div>
            </div>
            <div style="text-align:center; min-width:80px;">
                <div style="font-size:2em;">🥈</div>
                <div style="font-size:1.6em; font-weight:bold; color:#e67e22;">{stats['省级']}</div>
                <div style="color:#8b7355;">省级非遗</div>
            </div>
            <div style="text-align:center; min-width:80px;">
                <div style="font-size:2em;">🥉</div>
                <div style="font-size:1.6em; font-weight:bold; color:#2980b9;">{stats['市级']}</div>
                <div style="color:#8b7355;">市级非遗</div>
            </div>
            <div style="text-align:center; min-width:80px;">
                <div style="font-size:2em;">📜</div>
                <div style="font-size:1.6em; font-weight:bold; color:#8e44ad;">{stats['有梦华录记载']}</div>
                <div style="color:#8b7355;">梦华录记载</div>
            </div>
            <div style="text-align:center; min-width:80px;">
                <div style="font-size:2em;">📊</div>
                <div style="font-size:1.6em; font-weight:bold; color:#2c3e50;">{stats['总非遗项目']}</div>
                <div style="color:#8b7355;">总计</div>
            </div>
        </div>
        """
        gr.HTML(stats_html)

        gr.Markdown("---")

        # ===== 选项卡 =====
        with gr.Tabs():

            # ========== Tab 1: 个性化游览线路推荐 ==========
            with gr.TabItem("🗺️ 个性化游览线路", id="route"):
                gr.Markdown("""
                ### ✨ 告诉我您的兴趣，AI 为您定制专属开封非遗之旅

                您可以描述：想去多久、对什么感兴趣、几个人、带不带孩子……
                例如：*"我想带孩子玩一天，喜欢手工和美食"*
                """)

                with gr.Row():
                    with gr.Column(scale=2):
                        route_input = gr.Textbox(
                            label="🎯 描述您的游览偏好",
                            placeholder="例：我和朋友对宋代音乐和美食感兴趣，想安排半天的行程，最好能体验传统手工艺……",
                            lines=4,
                            elem_classes="ancient-border",
                        )
                        with gr.Row():
                            route_btn = gr.Button(
                                "🔍 生成我的专属线路",
                                variant="primary",
                                size="lg",
                            )
                            route_clear = gr.Button("🔄 清空", size="lg")

                    with gr.Column(scale=1):
                        gr.Markdown("""
                        ### 💡 快速提问模板
                        点击复制到输入框：

                        - "帮我规划一条美食之旅"
                        - "我想看开封的传统音乐表演"
                        - "带孩子去哪体验手工制作"
                        - "一天看遍梦华录里的非遗"
                        - "推荐适合拍照打卡的景点"
                        """)

                route_output = gr.Markdown(
                    value="> 👆 请在上方输入您的偏好，AI 将为您生成专属游览线路……",
                    elem_classes="ancient-border",
                    latex_delimiters=[
                        {"left": "$$", "right": "$$", "display": True},
                    ],
                )

            # ========== Tab 2: 非遗知识问答 ==========
            with gr.TabItem("💬 非遗知识问答", id="qa"):
                gr.Markdown("### 📖 关于开封非物质文化遗产，随便问！")

                with gr.Row():
                    with gr.Column(scale=3):
                        qa_input = gr.Textbox(
                            label="🤔 您的问题",
                            placeholder="例：朱仙镇木版年画有什么特别之处？梦华录中提到了哪些美食？开封盘鼓的历史是多久？",
                            lines=3,
                        )
                        with gr.Row():
                            qa_btn = gr.Button("🎤 提问", variant="primary", size="lg")
                            qa_clear = gr.Button("🔄 清空", size="lg")

                qa_output = gr.Markdown(
                    value="> 👆 请输入您想了解的开封非遗相关问题……",
                    elem_classes="ancient-border",
                )

                # 快捷问题
                gr.Markdown("### 💡 热门问题（点击发送）")
                quick_questions = [
                    "梦华录中提到了哪些非遗？",
                    "开封有哪些国家级非遗？",
                    "推荐几个适合带家人体验的非遗",
                    "朱仙镇木版年画的历史渊源",
                ]
                quick_btns = []
                with gr.Row():
                    for q in quick_questions:
                        quick_btns.append(gr.Button(q, size="sm"))

            # ========== Tab 3: 预设主题线路 ==========
            with gr.TabItem("🎯 主题线路推荐", id="preset"):
                gr.Markdown("### 🏷️ 五条精选主题线路，一键查看")

                theme_dropdown = gr.Dropdown(
                    label="选择主题线路",
                    choices=list(TOUR_THEMES.keys()),
                    value="宋韵雅乐之旅",
                    interactive=True,
                )
                theme_output = gr.Markdown(
                    value=preset_tours.get("宋韵雅乐之旅", ""),
                    elem_classes="ancient-border",
                )

            # ========== Tab 4: 非遗名录浏览 ==========
            with gr.TabItem("📚 非遗名录", id="catalog"):
                gr.Markdown("### 📋 开封非物质文化遗产全览")

                with gr.Row():
                    level_filter = gr.Dropdown(
                        label="非遗级别筛选",
                        choices=["全部", "国家级", "省级", "市级"],
                        value="全部",
                    )
                    cat_filter = gr.Dropdown(
                        label="类别筛选",
                        choices=["全部"] + sorted(set(
                            it.get("category", "") for it in all_items
                        )),
                        value="全部",
                    )
                    dream_filter = gr.Dropdown(
                        label="梦华录记载",
                        choices=["全部", "有记载", "无记载"],
                        value="全部",
                    )

                catalog_output = gr.Markdown(
                    value="> 请选择筛选条件查看……",
                    elem_classes="ancient-border",
                )

            # ========== Tab 5: 关于 ==========
            with gr.TabItem("ℹ️ 关于项目", id="about"):
                gr.Markdown("""
                # 🏯 关于「梦华录 · 开封数字遗产文旅平台」

                ---

                ## 项目背景

                本平台以 **《东京梦华录》** 为文化脉络，以 **开封市非物质文化遗产** 为内容基石，
                融合 **RAG（检索增强生成）** 人工智能技术，为前往开封的游客提供智能化、个性化的非遗游览线路推荐。

                ## 数据来源

                数据库收录了 **29 项** 开封非物质文化遗产，涵盖三个层级：

                | 层级 | 说明 | 数量 |
                |------|------|------|
                | 第一层级 | 《东京梦华录》中提及的非遗 | 15 项 |
                | 第二层级 | 宋及之前出现但梦华录未提及的非遗 | 12 项 |
                | 第三层级 | 代表性非遗（宋以后） | 2 项 |

                ## 技术架构

                ```
                用户提问 → Gradio 前端 → LangChain RAG 链
                                          ↓
                               ChromaDB 向量检索
                                          ↓
                               BGE 中文嵌入模型
                                          ↓
                               检索结果 → 格式化回复 → 展示
                ```

                - **向量数据库**：ChromaDB（本地存储，无需联网）
                - **嵌入模型**：BAAI/bge-small-zh-v1.5（中文优化）
                - **框架**：LangChain
                - **前端**：Gradio

                ## 使用说明

                1. 在「个性化游览线路」输入您的偏好，AI 自动推荐路线
                2. 在「非遗知识问答」中自由提问
                3. 浏览「主题线路」获取预设推荐
                4. 在「非遗名录」中按条件筛选查看

                ---

                > *「渐次长立，正当辇毂之下。太平日久，人物繁阜。」*
                > —— 《东京梦华录·序》

                *Made with ❤️ for Kaifeng · 2026*
                """)

        # ===== 页脚 =====
        gr.HTML("""
        <div style="text-align:center; padding: 20px; color: #b0a090; font-size: 0.85em;
                    border-top: 1px solid #e0d5c7; margin-top: 20px;">
            <p>梦华录 · 开封数字遗产文旅平台 | RAG × LangChain × ChromaDB × Gradio</p>
            <p>数据来源：开封非物质文化遗产保护中心 | 《东京梦华录》（宋·孟元老）</p>
        </div>
        """)

        # ===== 事件绑定 =====

        # 个性化线路
        route_btn.click(
            fn=lambda q: route_chain.invoke({"question": q}),
            inputs=route_input,
            outputs=route_output,
        )
        route_input.submit(
            fn=lambda q: route_chain.invoke({"question": q}),
            inputs=route_input,
            outputs=route_output,
        )
        route_clear.click(
            fn=lambda: ("", "> 👆 请在上方输入您的偏好，AI 将为您生成专属游览线路……"),
            inputs=[],
            outputs=[route_input, route_output],
        )

        # 知识问答
        qa_btn.click(
            fn=lambda q: qa_chain.invoke({"question": q}),
            inputs=qa_input,
            outputs=qa_output,
        )
        qa_input.submit(
            fn=lambda q: qa_chain.invoke({"question": q}),
            inputs=qa_input,
            outputs=qa_output,
        )
        qa_clear.click(
            fn=lambda: ("", "> 👆 请输入您想了解的开封非遗相关问题……"),
            inputs=[],
            outputs=[qa_input, qa_output],
        )

        # 快捷问题按钮 —— 每个按钮绑定独立 handler
        def make_quick_handler(q_text):
            def handler():
                return q_text, qa_chain.invoke({"question": q_text})
            return handler

        for i, btn in enumerate(quick_btns):
            btn.click(
                fn=make_quick_handler(quick_questions[i]),
                inputs=[],
                outputs=[qa_input, qa_output],
            )

        # 主题线路切换
        theme_dropdown.change(
            fn=lambda theme: preset_tours.get(theme, ""),
            inputs=theme_dropdown,
            outputs=theme_output,
        )

        # 名录筛选
        def filter_catalog(level, category, has_dream):
            """按条件筛选非遗名录"""
            filtered = all_items
            if level != "全部":
                filtered = [it for it in filtered if it.get("heritageLevel") == level]
            if category != "全部":
                filtered = [it for it in filtered if it.get("category") == category]
            if has_dream == "有记载":
                filtered = [it for it in filtered if it.get("hasDreamRecord")]
            elif has_dream == "无记载":
                filtered = [it for it in filtered if not it.get("hasDreamRecord")]

            if not filtered:
                return "😔 没有符合条件的非遗项目。"

            lines = [f"## 📋 筛选结果（共 {len(filtered)} 项）", ""]
            for item in filtered:
                level_star = {"国家级": "⭐⭐⭐", "省级": "⭐⭐", "市级": "⭐"}.get(
                    item.get("heritageLevel", ""), ""
                )
                cat_emoji = {
                    "传统音乐": "🎵", "传统美术": "🎨", "传统技艺": "🔧",
                    "传统戏剧": "🎭", "曲艺": "🎤", "传统体育、游艺与竞技": "🤸",
                    "传统体育、游艺与杂技": "🤸", "民间文学": "📖",
                }.get(item.get("category", ""), "📍")

                dream_mark = " 📜梦华录" if item.get("hasDreamRecord") else ""
                lines.append(f"- {cat_emoji} **{item['name']}** {level_star}{dream_mark}")
                lines.append(f"  > {item.get('category', '')} · {item.get('originPeriod', '')} · {item.get('representativeRegion', '')}")
                lines.append("")

            return "\n".join(lines)

        for f in [level_filter, cat_filter, dream_filter]:
            f.change(
                fn=filter_catalog,
                inputs=[level_filter, cat_filter, dream_filter],
                outputs=catalog_output,
            )

    return app


# ============================================================
#  第七步：主程序入口
# ============================================================
def main():
    print("=" * 60)
    print("  🏯 梦华录 · 开封数字遗产文旅平台 启动中...")
    print("=" * 60)

    # 1. 加载数据
    print("\n📖 [1/5] 加载非遗数据集...")
    items = load_heritage_data(DATA_PATH)

    # 2. 加载嵌入模型
    print("\n🤖 [2/5] 加载中文嵌入模型...")
    embeddings = get_embedding_model()

    # 3. 构建/加载向量数据库
    print(f"\n🗄️  [3/5] 向量数据库 ({CHROMA_PATH})...")
    vector_store = build_vector_store(
        items, embeddings, str(CHROMA_PATH), force_rebuild=False
    )

    # 4. 构建 RAG 链
    print("\n🔗 [4/5] 构建 LangChain RAG 链...")
    route_chain, qa_chain, retriever = build_rag_chain(vector_store)

    # 5. 构建预设线路
    print("\n🎯 [5/5] 生成预设主题线路...")
    preset_tours = get_preset_tour(items)

    # 6. 启动 Gradio
    print("\n" + "=" * 60)
    print("  🌐 启动 Web 界面...")
    print("  📌 本地地址：http://127.0.0.1:7860")
    print("  📌 若 share=True 成功，将显示 gradio.live 公共链接")
    print("=" * 60)

    app = create_ui(route_chain, qa_chain, retriever, items, preset_tours)

    # 绕过 VPN 代理访问本地地址
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    os.environ.setdefault("no_proxy", "localhost,127.0.0.1,::1")

    app.queue(default_concurrency_limit=10).launch(
        server_name="127.0.0.1",   # 用 IP 不用 localhost
        server_port=7860,
        share=True,          # ← 生成公共网址
        show_error=True,
        inbrowser=True,      # 自动打开浏览器
    )


if __name__ == "__main__":
    main()
