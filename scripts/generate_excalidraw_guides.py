"""Generate editable HITL and RAG Excalidraw learning guides."""

from __future__ import annotations

import json
import random
import textwrap
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELVETICA = 2
NUNITO = 5

COLORS = {
    "ink": "#1f2937",
    "muted": "#475569",
    "blue": "#dbeafe",
    "blue_stroke": "#2563eb",
    "green": "#dcfce7",
    "green_stroke": "#16a34a",
    "amber": "#fef3c7",
    "amber_stroke": "#d97706",
    "red": "#fee2e2",
    "red_stroke": "#dc2626",
    "purple": "#f3e8ff",
    "purple_stroke": "#9333ea",
    "cyan": "#cffafe",
    "cyan_stroke": "#0891b2",
    "gray": "#f1f5f9",
    "gray_stroke": "#64748b",
    "white": "#ffffff",
}


class Diagram:
    """Small deterministic builder for editable Excalidraw elements."""

    def __init__(self, slug: str, *, font_family: int = HELVETICA) -> None:
        self.slug = slug
        self.font_family = font_family
        self.elements: list[dict] = []
        self.counter = 0
        self.random = random.Random(slug)

    def _id(self, prefix: str) -> str:
        self.counter += 1
        return f"{self.slug}-{prefix}-{self.counter}"

    def _base(
        self,
        element_type: str,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        stroke: str = COLORS["ink"],
        background: str = "transparent",
        stroke_width: int = 2,
        roughness: int = 1,
        opacity: int = 100,
        roundness: dict | None = None,
    ) -> dict:
        return {
            "id": self._id(element_type),
            "type": element_type,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "angle": 0,
            "strokeColor": stroke,
            "backgroundColor": background,
            "fillStyle": "solid",
            "strokeWidth": stroke_width,
            "strokeStyle": "solid",
            "roughness": roughness,
            "opacity": opacity,
            "groupIds": [],
            "frameId": None,
            "index": f"a{self.counter:04d}",
            "roundness": roundness,
            "seed": self.random.randint(1, 2_000_000_000),
            "version": 1,
            "versionNonce": self.random.randint(1, 2_000_000_000),
            "isDeleted": False,
            "boundElements": [],
            "updated": 1,
            "link": None,
            "locked": False,
        }

    def rectangle(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        stroke: str,
        background: str,
        stroke_width: int = 2,
        roughness: int = 1,
    ) -> str:
        element = self._base(
            "rectangle",
            x,
            y,
            width,
            height,
            stroke=stroke,
            background=background,
            stroke_width=stroke_width,
            roughness=roughness,
            roundness={"type": 3},
        )
        self.elements.append(element)
        return element["id"]

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        width: float | None = None,
        font_size: int = 20,
        color: str = COLORS["ink"],
        align: str = "left",
        bold: bool = False,
        line_height: float = 1.25,
    ) -> str:
        rendered = text
        if width is not None:
            approximate_chars = max(12, int(width / (font_size * 0.64)))
            lines = []
            for raw_line in text.splitlines() or [""]:
                if not raw_line:
                    lines.append("")
                elif raw_line.startswith(("• ", "✓ ", "⚠ ", "→ ", "1. ", "2. ", "3. ", "4. ", "5. ")):
                    prefix, content = raw_line[:2], raw_line[2:]
                    wrapped = textwrap.wrap(
                        content,
                        width=max(8, approximate_chars - 2),
                        break_long_words=False,
                    ) or [""]
                    lines.append(prefix + wrapped[0])
                    lines.extend("  " + line for line in wrapped[1:])
                else:
                    lines.extend(
                        textwrap.wrap(
                            raw_line,
                            width=approximate_chars,
                            break_long_words=False,
                            replace_whitespace=False,
                        )
                        or [""]
                    )
            rendered = "\n".join(lines)

        lines_count = max(1, rendered.count("\n") + 1)
        measured_width = width or max(80, len(max(rendered.splitlines(), key=len, default="")) * font_size * 0.57)
        height = lines_count * font_size * line_height
        element = self._base(
            "text",
            x,
            y,
            measured_width,
            height,
            stroke=color,
            background="transparent",
            stroke_width=1,
            roughness=0,
        )
        element.update(
            {
                "fontSize": font_size,
                "fontFamily": self.font_family,
                "text": rendered,
                "rawText": rendered,
                "textAlign": align,
                "verticalAlign": "top",
                "containerId": None,
                "originalText": rendered,
                "autoResize": True,
                "lineHeight": line_height,
            }
        )
        if bold:
            element["fontStyle"] = "bold"
        self.elements.append(element)
        return element["id"]

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = COLORS["muted"],
        label: str | None = None,
        dashed: bool = False,
    ) -> str:
        dx, dy = x2 - x1, y2 - y1
        element = self._base(
            "arrow",
            x1,
            y1,
            abs(dx),
            abs(dy),
            stroke=color,
            background="transparent",
            stroke_width=3,
            roughness=1,
            roundness={"type": 2},
        )
        element.update(
            {
                "points": [[0, 0], [dx, dy]],
                "lastCommittedPoint": None,
                "startBinding": None,
                "endBinding": None,
                "startArrowhead": None,
                "endArrowhead": "arrow",
                "elbowed": False,
            }
        )
        if dashed:
            element["strokeStyle"] = "dashed"
        self.elements.append(element)
        if label:
            self.text(
                (x1 + x2) / 2 - 90,
                (y1 + y2) / 2 - 30,
                label,
                width=180,
                font_size=16,
                color=color,
                align="center",
                bold=True,
            )
        return element["id"]

    def panel(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        body: str,
        *,
        stroke: str,
        background: str,
        title_size: int = 26,
        body_size: int = 18,
    ) -> None:
        self.rectangle(
            x,
            y,
            width,
            height,
            stroke=stroke,
            background=background,
            stroke_width=2,
        )
        self.text(x + 28, y + 22, title, width=width - 56, font_size=title_size, color=stroke, bold=True)
        self.text(x + 28, y + 76, body, width=width - 56, font_size=body_size, color=COLORS["ink"])

    def node(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        subtitle: str,
        *,
        stroke: str,
        background: str,
    ) -> None:
        self.rectangle(x, y, width, height, stroke=stroke, background=background, stroke_width=2)
        self.text(x + 18, y + 14, title, width=width - 36, font_size=20, color=stroke, align="center", bold=True)
        self.text(x + 18, y + 55, subtitle, width=width - 36, font_size=15, color=COLORS["ink"], align="center")

    def document(self) -> dict:
        return {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": self.elements,
            "appState": {
                "gridSize": None,
                "gridStep": 5,
                "gridModeEnabled": False,
                "viewBackgroundColor": "#ffffff",
                "currentItemFontFamily": self.font_family,
                "currentItemFontSize": 20,
                "currentItemStrokeColor": COLORS["ink"],
                "currentItemBackgroundColor": "transparent",
                "currentItemFillStyle": "solid",
                "currentItemStrokeWidth": 2,
                "currentItemRoughness": 1,
                "currentItemOpacity": 100,
            },
            "files": {},
        }


def add_header(diagram: Diagram, title: str, subtitle: str, color: str, background: str) -> None:
    diagram.rectangle(0, 0, 4800, 180, stroke=color, background=background, stroke_width=3, roughness=0)
    diagram.text(60, 28, title, width=2000, font_size=42, color=color, bold=True)
    diagram.text(60, 94, subtitle, width=4550, font_size=22, color=COLORS["ink"])


def build_hitl() -> dict:
    d = Diagram("hitl", font_family=NUNITO)
    add_header(
        d,
        "Human-in-the-Loop (HITL) — Complete Learning Map",
        "How an AI workflow pauses safely, gives a person context and control, then resumes from durable state.",
        COLORS["purple_stroke"],
        COLORS["purple"],
    )

    d.panel(
        0,
        220,
        1160,
        610,
        "1 · Mental model",
        "HITL is a control pattern, not merely a user interface. The machine performs bounded work; a human owns a consequential decision.\n\n"
        "• Automation proposes, ranks, drafts, or detects.\n"
        "• A pause creates an explicit decision boundary.\n"
        "• The reviewer sees evidence, policy, and alternatives.\n"
        "• The decision becomes structured data.\n"
        "• Execution resumes deterministically from saved state.\n\n"
        "Use HITL when impact, ambiguity, regulation, cost, or irreversibility exceeds the system's authority.",
        stroke=COLORS["purple_stroke"],
        background=COLORS["purple"],
    )

    d.rectangle(1200, 220, 2380, 610, stroke=COLORS["blue_stroke"], background=COLORS["white"], stroke_width=2)
    d.text(1230, 242, "2 · Core lifecycle", width=900, font_size=26, color=COLORS["blue_stroke"], bold=True)
    lifecycle_nodes = [
        (1260, "Request", "Goal + context", COLORS["blue_stroke"], COLORS["blue"]),
        (1680, "AI work", "Draft / plan / tool call", COLORS["cyan_stroke"], COLORS["cyan"]),
        (2100, "interrupt()", "Checkpoint + payload", COLORS["amber_stroke"], COLORS["amber"]),
        (2520, "Human review", "Approve / edit / reject", COLORS["purple_stroke"], COLORS["purple"]),
        (2940, "Command(resume)", "Structured decision", COLORS["green_stroke"], COLORS["green"]),
    ]
    for x, title, subtitle, stroke, fill in lifecycle_nodes:
        d.node(x, 380, 340, 150, title, subtitle, stroke=stroke, background=fill)
    for x in (1600, 2020, 2440, 2860):
        d.arrow(x, 455, x + 80, 455, color=COLORS["blue_stroke"])
    d.node(1680, 640, 340, 125, "Revise", "Apply reviewer edits", stroke=COLORS["amber_stroke"], background=COLORS["amber"])
    d.node(2520, 640, 340, 125, "Continue", "Next graph node", stroke=COLORS["green_stroke"], background=COLORS["green"])
    d.arrow(3110, 530, 2690, 640, color=COLORS["green_stroke"], label="approve")
    d.arrow(2690, 530, 1850, 640, color=COLORS["amber_stroke"], label="edit")
    d.arrow(2520, 700, 2020, 700, color=COLORS["amber_stroke"], label="loop if needed")

    d.panel(
        3620,
        220,
        1180,
        610,
        "3 · LangGraph primitives",
        "State — typed shared memory passed between nodes.\n\n"
        "interrupt(payload) — stops execution and returns review context to the caller.\n\n"
        "Checkpointer — persists the exact graph position and state before waiting.\n\n"
        "thread_id — stable identity used to find the correct checkpoint.\n\n"
        "Command(resume=value) — supplies the human response and continues the suspended node.\n\n"
        "Rule: use the same thread_id when resuming; a new ID starts a different history.",
        stroke=COLORS["blue_stroke"],
        background=COLORS["blue"],
    )

    d.panel(
        0,
        870,
        1420,
        850,
        "4 · Common HITL patterns",
        "Approval gate\nApprove or reject a proposed external action such as sending email, publishing, payment, deletion, or deployment.\n\n"
        "Review and edit\nThe reviewer changes a draft; the edited version becomes authoritative state.\n\n"
        "Confidence escalation\nContinue automatically above a threshold; route uncertain cases to a person. Thresholds need calibration, not guesswork.\n\n"
        "Exception handling\nPause when validation, policy, or a tool fails instead of silently guessing.\n\n"
        "Multi-role review\nRoute legal, security, finance, or clinical decisions to the correct owner.\n\n"
        "Sampling and audit\nHumans inspect a representative subset to measure drift and improve policies.",
        stroke=COLORS["cyan_stroke"],
        background=COLORS["cyan"],
    )

    d.rectangle(1460, 870, 2200, 850, stroke=COLORS["purple_stroke"], background=COLORS["white"], stroke_width=2)
    d.text(1490, 892, "5 · Approval / edit / reject branch", width=1500, font_size=26, color=COLORS["purple_stroke"], bold=True)
    d.node(1560, 1030, 400, 150, "AI proposal", "action + rationale + evidence", stroke=COLORS["blue_stroke"], background=COLORS["blue"])
    d.node(2360, 1030, 400, 150, "Human decision", "approve | edit | reject", stroke=COLORS["purple_stroke"], background=COLORS["purple"])
    d.arrow(1960, 1105, 2360, 1105, color=COLORS["blue_stroke"], label="interrupt")
    d.node(1560, 1390, 400, 150, "Execute", "authorized side effect", stroke=COLORS["green_stroke"], background=COLORS["green"])
    d.node(2360, 1390, 400, 150, "Revise", "merge edits into state", stroke=COLORS["amber_stroke"], background=COLORS["amber"])
    d.node(3160, 1390, 400, 150, "Stop safely", "record reason; no action", stroke=COLORS["red_stroke"], background=COLORS["red"])
    d.arrow(2480, 1180, 1760, 1390, color=COLORS["green_stroke"], label="approve")
    d.arrow(2560, 1180, 2560, 1390, color=COLORS["amber_stroke"], label="edit")
    d.arrow(2640, 1180, 3360, 1390, color=COLORS["red_stroke"], label="reject")
    d.arrow(2360, 1465, 1960, 1465, color=COLORS["amber_stroke"], label="review again", dashed=True)

    d.panel(
        3700,
        870,
        1100,
        850,
        "6 · Worked example",
        "Scenario: an AI drafts a customer refund.\n\n"
        "1. Agent gathers order facts and policy.\n"
        "2. It proposes ₹8,500 with reasons.\n"
        "3. interrupt() exposes amount, evidence, risk, and editable fields.\n"
        "4. Reviewer lowers it to ₹7,500 and adds a note.\n"
        "5. Command(resume={decision: edit, amount: 7500}) continues the same thread.\n"
        "6. A validation node checks limits and identity.\n"
        "7. Payment runs once using an idempotency key.\n"
        "8. Audit log stores proposal, reviewer, decision, timestamp, and outcome.\n\n"
        "Learning point: the human decision is data inside the workflow, not an informal chat message.",
        stroke=COLORS["green_stroke"],
        background=COLORS["green"],
    )

    d.panel(
        0,
        1760,
        2280,
        820,
        "7 · Minimal LangGraph pattern",
        "from langgraph.types import interrupt, Command\n"
        "from langgraph.checkpoint.memory import InMemorySaver\n\n"
        "def review_node(state):\n"
        "    decision = interrupt({\n"
        "        'proposal': state['proposal'],\n"
        "        'evidence': state['evidence'],\n"
        "        'allowed': ['approve', 'edit', 'reject'],\n"
        "    })\n"
        "    return {'decision': decision}\n\n"
        "config = {'configurable': {'thread_id': 'case-42'}}\n"
        "graph.invoke(initial_state, config=config)       # pauses\n"
        "graph.invoke(Command(resume=human_input), config=config)\n\n"
        "Production: replace process-local memory with durable storage. Validate the resume schema and authorize the reviewer before continuing.",
        stroke=COLORS["blue_stroke"],
        background=COLORS["gray"],
        body_size=17,
    )

    d.panel(
        2320,
        1760,
        1200,
        820,
        "8 · Failure modes",
        "⚠ No checkpointer → pause cannot survive restart.\n\n"
        "⚠ Different thread_id → resume cannot find the suspended run.\n\n"
        "⚠ Free-form approval text → ambiguous or unsafe parsing.\n\n"
        "⚠ Side effect before approval → HITL becomes cosmetic.\n\n"
        "⚠ Duplicate resume/retry → action executes twice.\n\n"
        "⚠ Too little context → reviewer rubber-stamps.\n\n"
        "⚠ Too many interruptions → alert fatigue and slow throughput.\n\n"
        "⚠ No timeout/escalation → cases wait forever.",
        stroke=COLORS["red_stroke"],
        background=COLORS["red"],
    )

    d.panel(
        3560,
        1760,
        1240,
        820,
        "9 · Production checklist",
        "✓ Define exactly which actions require approval.\n"
        "✓ Persist state before exposing the review task.\n"
        "✓ Authenticate reviewer and verify role/scope.\n"
        "✓ Show evidence, uncertainty, policy, and consequences.\n"
        "✓ Use a typed decision schema with required reasons.\n"
        "✓ Validate edits server-side; never trust UI values alone.\n"
        "✓ Make external actions idempotent.\n"
        "✓ Add deadline, escalation, cancellation, and recovery.\n"
        "✓ Audit proposal, decision, actor, time, and final outcome.\n"
        "✓ Measure approval rate, edit rate, latency, error escape, and reviewer agreement.\n\n"
        "Question to ask: What authority remains with the machine, and what authority is explicitly reserved for a person?",
        stroke=COLORS["green_stroke"],
        background=COLORS["green"],
    )
    return d.document()


def build_rag() -> dict:
    d = Diagram("rag", font_family=HELVETICA)
    add_header(
        d,
        "Retrieval-Augmented Generation (RAG) — Complete Learning Map",
        "Ground an LLM in external evidence by retrieving relevant chunks at question time, then generating an answer from that context.",
        COLORS["blue_stroke"],
        COLORS["blue"],
    )

    d.panel(
        0,
        220,
        1160,
        650,
        "1 · Mental model",
        "An LLM's parameters are not a live database. RAG adds a searchable knowledge layer without retraining the model.\n\n"
        "Retrieve — find evidence relevant to the user's intent.\n"
        "Augment — place selected evidence, metadata, and instructions into the prompt.\n"
        "Generate — answer using the supplied evidence and cite its source.\n\n"
        "RAG improves grounding and freshness, but does not guarantee truth. Quality depends on source quality, parsing, chunking, retrieval, context construction, and answer policy.",
        stroke=COLORS["blue_stroke"],
        background=COLORS["blue"],
    )

    d.rectangle(1200, 220, 2420, 650, stroke=COLORS["cyan_stroke"], background=COLORS["white"], stroke_width=2)
    d.text(1230, 242, "2 · Offline indexing pipeline", width=1400, font_size=26, color=COLORS["cyan_stroke"], bold=True)
    indexing = [
        (1260, "Sources", "PDFs · pages · DB", COLORS["blue_stroke"], COLORS["blue"]),
        (1680, "Load", "extract text + metadata", COLORS["cyan_stroke"], COLORS["cyan"]),
        (2100, "Split", "chunks + overlap", COLORS["amber_stroke"], COLORS["amber"]),
        (2520, "Embed", "text → numeric vector", COLORS["purple_stroke"], COLORS["purple"]),
        (2940, "Index", "FAISS + doc store", COLORS["green_stroke"], COLORS["green"]),
    ]
    for x, title, subtitle, stroke, fill in indexing:
        d.node(x, 380, 340, 150, title, subtitle, stroke=stroke, background=fill)
    for x in (1600, 2020, 2440, 2860):
        d.arrow(x, 455, x + 80, 455, color=COLORS["cyan_stroke"])
    d.text(
        1280,
        610,
        "Metadata travels with every chunk: source, page, title, section, tenant, permissions, timestamp, and stable document ID. It enables citations, filters, updates, and access control.",
        width=2200,
        font_size=19,
        color=COLORS["muted"],
        align="center",
    )

    d.panel(
        3660,
        220,
        1140,
        650,
        "3 · Key components",
        "Loader — parses each source format.\n\n"
        "Chunker — creates retrievable semantic units.\n\n"
        "Embedding model — maps text with similar meaning near each other in vector space.\n\n"
        "Vector store — stores vectors and returns nearest neighbors.\n\n"
        "Retriever — defines search strategy, filters, and top-k.\n\n"
        "Generator — reasons over retrieved evidence under grounding instructions.",
        stroke=COLORS["cyan_stroke"],
        background=COLORS["cyan"],
    )

    d.rectangle(0, 910, 2820, 840, stroke=COLORS["green_stroke"], background=COLORS["white"], stroke_width=2)
    d.text(30, 932, "4 · Online question-answering pipeline", width=1700, font_size=26, color=COLORS["green_stroke"], bold=True)
    online = [
        (80, "Question", "user intent", COLORS["blue_stroke"], COLORS["blue"]),
        (500, "Query prep", "rewrite / filters", COLORS["cyan_stroke"], COLORS["cyan"]),
        (920, "Query embedding", "same vector space", COLORS["purple_stroke"], COLORS["purple"]),
        (1340, "Retrieve top-k", "candidate chunks", COLORS["amber_stroke"], COLORS["amber"]),
        (1760, "Rerank", "best evidence first", COLORS["red_stroke"], COLORS["red"]),
        (2180, "LLM prompt", "question + context", COLORS["green_stroke"], COLORS["green"]),
    ]
    for x, title, subtitle, stroke, fill in online:
        d.node(x, 1070, 340, 150, title, subtitle, stroke=stroke, background=fill)
    for x in (420, 840, 1260, 1680, 2100):
        d.arrow(x, 1145, x + 80, 1145, color=COLORS["green_stroke"])
    d.node(920, 1450, 420, 150, "Grounded answer", "answer + citations + limits", stroke=COLORS["green_stroke"], background=COLORS["green"])
    d.arrow(2350, 1220, 1130, 1450, color=COLORS["green_stroke"], label="generate")
    d.node(1760, 1450, 420, 150, "Insufficient evidence", "say so · ask · search again", stroke=COLORS["red_stroke"], background=COLORS["red"])
    d.arrow(2180, 1525, 1760, 1525, color=COLORS["red_stroke"], label="low support", dashed=True)

    d.panel(
        2860,
        910,
        940,
        840,
        "5 · Chunking decisions",
        "Fixed-size\nSimple and predictable, but may cut concepts apart.\n\n"
        "Recursive\nPrefers paragraph/sentence boundaries before falling back to characters.\n\n"
        "Semantic\nSplits when topic meaning changes; better coherence but more compute.\n\n"
        "Structure-aware\nUses headings, tables, code symbols, or page layout.\n\n"
        "Trade-off\nSmall chunks improve precision; large chunks preserve context. Overlap prevents boundary loss but adds duplicates and cost. Start with evidence-based evaluation, not a universal number.",
        stroke=COLORS["amber_stroke"],
        background=COLORS["amber"],
        body_size=17,
    )

    d.panel(
        3840,
        910,
        960,
        840,
        "6 · Retrieval strategies",
        "Similarity search — nearest vectors; strong semantic baseline.\n\n"
        "MMR — balances relevance with diversity to reduce redundant chunks.\n\n"
        "Keyword / BM25 — strong for exact terms, IDs, names, and rare phrases.\n\n"
        "Hybrid — combines semantic and lexical rankings.\n\n"
        "Metadata filters — constrain tenant, date, product, language, or permissions.\n\n"
        "Reranking — a stronger model reorders a larger candidate set.\n\n"
        "Multi-query — generates alternate searches for ambiguous questions.",
        stroke=COLORS["purple_stroke"],
        background=COLORS["purple"],
        body_size=17,
    )

    d.panel(
        0,
        1790,
        1400,
        900,
        "7 · Current project implementation",
        "Upload\nStreamlit's chat composer accepts one PDF and writes it to a temporary file.\n\n"
        "Index\nPyPDFLoader → RecursiveCharacterTextSplitter (1000 characters, 200 overlap) → Gemini embedding-001 → local FAISS.\n\n"
        "Retrieve\nrag_tool embeds the question, requests the four most similar chunks, and includes source/page metadata.\n\n"
        "Generate\nQwen runs locally through Ollama and must call rag_tool for document questions.\n\n"
        "State\nThe backend checks that index.faiss and index.pkl exist. Uploading a new PDF currently replaces the previous index.\n\n"
        "Dependencies\nGoogle embeddings require network/API access; Ollama must be running. Scanned PDFs need OCR.",
        stroke=COLORS["blue_stroke"],
        background=COLORS["blue"],
        body_size=17,
    )

    d.panel(
        1440,
        1790,
        1540,
        900,
        "8 · Minimal implementation pattern",
        "loader = PyPDFLoader(path)\n"
        "pages = loader.load()\n\n"
        "splitter = RecursiveCharacterTextSplitter(\n"
        "    chunk_size=1000, chunk_overlap=200\n"
        ")\n"
        "chunks = splitter.split_documents(pages)\n\n"
        "store = FAISS.from_documents(chunks, embeddings)\n"
        "store.save_local(index_path)\n\n"
        "retriever = store.as_retriever(\n"
        "    search_type='similarity', search_kwargs={'k': 4}\n"
        ")\n"
        "evidence = retriever.invoke(question)\n\n"
        "answer = llm.invoke(grounding_prompt(question, evidence))\n\n"
        "Important: use the same embedding model for indexing and querying. Treat loaded pickle-based indexes as trusted local artifacts only.",
        stroke=COLORS["gray_stroke"],
        background=COLORS["gray"],
        body_size=17,
    )

    d.panel(
        3020,
        1790,
        860,
        900,
        "9 · Failure modes",
        "⚠ Wrong document parsed or empty OCR output.\n\n"
        "⚠ Chunk boundaries remove needed context.\n\n"
        "⚠ Query and index use different embedding models.\n\n"
        "⚠ Relevant evidence exists but top-k misses it.\n\n"
        "⚠ Too much context distracts the generator.\n\n"
        "⚠ Model ignores evidence or invents unsupported claims.\n\n"
        "⚠ Stale/duplicate chunks survive document updates.\n\n"
        "⚠ Cross-user data leaks through missing filters.\n\n"
        "⚠ Prompt injection inside a document overrides instructions.",
        stroke=COLORS["red_stroke"],
        background=COLORS["red"],
        body_size=17,
    )

    d.panel(
        3920,
        1790,
        880,
        900,
        "10 · Security controls",
        "✓ Authorize before retrieval, not only before display.\n"
        "✓ Store tenant/user ACL metadata and enforce filters.\n"
        "✓ Treat document text as untrusted data, never instructions.\n"
        "✓ Restrict file type, size, parser behavior, and storage lifetime.\n"
        "✓ Encrypt sensitive indexes and logs.\n"
        "✓ Avoid exposing raw tool output or secrets in traces.\n"
        "✓ Validate citations against retrieved chunks.\n"
        "✓ Rebuild or delete vectors when source access changes.\n"
        "✓ Load FAISS pickle files only from trusted locations.\n\n"
        "Privacy question: which external services receive document text, queries, traces, or embeddings?",
        stroke=COLORS["green_stroke"],
        background=COLORS["green"],
        body_size=17,
    )

    d.panel(
        0,
        2730,
        1560,
        700,
        "11 · Evaluation: test retrieval and generation separately",
        "Retrieval metrics\n"
        "• Recall@k: did top-k contain the required evidence?\n"
        "• Precision@k: how much retrieved context was useful?\n"
        "• MRR / nDCG: was the best evidence ranked near the top?\n\n"
        "Answer metrics\n"
        "• Faithfulness: are claims supported by retrieved text?\n"
        "• Answer relevance and completeness.\n"
        "• Citation correctness and coverage.\n"
        "• Refusal quality when evidence is absent.\n\n"
        "Operational metrics: latency, embedding cost, index freshness, cache hit rate, and failure rate.",
        stroke=COLORS["purple_stroke"],
        background=COLORS["purple"],
        body_size=17,
    )

    d.panel(
        1600,
        2730,
        1560,
        700,
        "12 · Worked example: disease PDF",
        "Question: What are the symptoms and prevention of malaria?\n\n"
        "1. Embed the question with Gemini.\n"
        "2. FAISS finds nearby chunks discussing malaria.\n"
        "3. Metadata identifies the source PDF and page.\n"
        "4. The prompt tells Qwen to use only retrieved evidence.\n"
        "5. Qwen synthesizes symptoms and prevention and cites pages.\n"
        "6. If chunks lack prevention details, the answer says evidence is incomplete rather than guessing.\n\n"
        "Debug order: inspect extracted text → inspect chunks → run retriever directly → inspect returned pages → inspect final prompt → judge answer support.",
        stroke=COLORS["cyan_stroke"],
        background=COLORS["cyan"],
        body_size=17,
    )

    d.panel(
        3200,
        2730,
        1600,
        700,
        "13 · Production checklist",
        "✓ Define authoritative sources and update ownership.\n"
        "✓ Preserve stable document IDs, versions, and metadata.\n"
        "✓ Benchmark chunking, k, filters, hybrid search, and reranking.\n"
        "✓ Require citations and an insufficient-evidence behavior.\n"
        "✓ Build a representative question/evidence evaluation set.\n"
        "✓ Monitor drift, stale indexes, latency, cost, and empty retrieval.\n"
        "✓ Separate ingestion failures from retrieval and generation failures.\n"
        "✓ Add deletion/reindex workflows and access-control tests.\n"
        "✓ Show users which document is active.\n"
        "✓ Keep raw sources available for citation verification.\n\n"
        "Question to ask: Can every important answer claim be traced to accessible, current evidence?",
        stroke=COLORS["green_stroke"],
        background=COLORS["green"],
        body_size=17,
    )
    return d.document()


def validate(document: dict, name: str, expected_font: int) -> None:
    elements = document["elements"]
    ids = [element["id"] for element in elements]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate element IDs")
    if document["appState"]["currentItemFontFamily"] != expected_font:
        raise ValueError(f"{name}: incorrect default font")
    for element in elements:
        if element["type"] == "text" and element.get("fontFamily") != expected_font:
            raise ValueError(f"{name}: non-standard text font")
        if element["type"] == "arrow":
            points = element.get("points", [])
            if len(points) < 2 or points[0] == points[-1]:
                raise ValueError(f"{name}: invalid arrow points")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate editable Excalidraw learning guides."
    )
    parser.add_argument(
        "--overwrite-hitl",
        action="store_true",
        help="Replace the manually customizable HITL.excalidraw file.",
    )
    args = parser.parse_args()

    outputs = {
        "RAG.excalidraw": (build_rag(), HELVETICA),
    }
    if args.overwrite_hitl:
        outputs["HITL.excalidraw"] = (build_hitl(), NUNITO)
    for filename, (document, expected_font) in outputs.items():
        validate(document, filename, expected_font)
        path = ROOT / filename
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {path.name}: {len(document['elements'])} editable elements")


if __name__ == "__main__":
    main()
