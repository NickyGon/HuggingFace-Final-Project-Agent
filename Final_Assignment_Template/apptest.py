import os
import gradio as gr
import inspect
import pandas as pd
import argparse
import helium
import io
import runpy
import contextlib
import torch
import requests, re, html, json,subprocess, glob
import chess
import markdownify
from bs4 import BeautifulSoup
from transformers import pipeline
from pydantic import BaseModel
from typing import List, Optional
from io import BytesIO
from time import sleep
from PIL import Image
from smolagents import CodeAgent, GoogleSearchTool, InferenceClientModel, VisitWebpageTool,WikipediaSearchTool,SpeechToTextTool,PythonInterpreterTool
from dotenv import load_dotenv
from urllib.parse import quote_plus,urlparse, parse_qs
from PIL import Image
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi as YT


from smolagents import CodeAgent, WebSearchTool, tool
from smolagents.agents import ActionStep
from smolagents.cli import load_model


# (Keep Constants as is)
# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

os.environ["SERPAPI_API_KEY"] = "594bbeed9f21bdb227290a73c7d536aa8255cd42fce6af1acfa18f5dc60149c0"
# --- Basic Agent Definition ---
# ----- THIS IS WERE YOU CAN BUILD WHAT YOU WANT ------
_DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

class Question(BaseModel):
    task_id: str
    question: str
    Level: str
    file_name: str

def _load_sheet(file_path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if sheet is None:
        # Default to the first sheet
        xls = pd.ExcelFile(file_path)
        sheet = xls.sheet_names[0]
    return pd.read_excel(file_path, sheet_name=sheet)

@tool
def describe_image_qwen(file_path: str) -> str:
    """
    Generic image captioning/description using Qwen2-VL.
    Returns a plain English description of the visual content.

    Args:
        file_path (str): The path of the image we need to describe.
    
    Returns:
        A description of the image given, so the agent can process it.
    """
    if not os.path.exists(file_path):
        return f"ERROR: File not found: {file_path}"

    img = Image.open(file_path).convert("RGB")

    vis = pipeline(
        "image-to-text",
        model="Qwen/Qwen2.5-VL-32B-Instruct",
        device="cpu",
        trust_remote_code=True
    )

    result = vis(img, prompt="Describe this image clearly and concisely.", max_new_tokens=128)
    return result[0]["generated_text"].strip()

# @tool
# def web_search(query: str, num_results: int = 5) -> str:
#     """
#     Lightweight web search via DuckDuckGo's HTML endpoint (no-JS).
    
#     Args:
#         query (str): The query for the agent to use
#         num_results (int): Optional - The limit of results to find. It's the first 5 per default.
    
#     Returns:
#         A JSON object with the query, and a collection of results with the structure {title, url, snippet}.
#     """
#     if num_results <= 0:
#         num_results = 5

#     url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
#     r = requests.get(url, headers=_DEFAULT_HEADERS, timeout=20)
#     r.raise_for_status()

#     soup = BeautifulSoup(r.text, "lxml")
#     results = []
#     for res in soup.select(".result"):
#         a = res.select_one(".result__a")
#         snippet_el = res.select_one(".result__snippet")
#         if not a:
#             continue
#         title = a.get_text(" ", strip=True)
#         href = a.get("href", "")
#         snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
#         # Clean DDG redirect links if present
#         # (Sometimes links are direct; sometimes they go through "duckduckgo.com/l/...")
#         if href.startswith("/l/?kh=") or href.startswith("/l/?uddg="):
#             # try to pick final url from uddg=
#             m = re.search(r"uddg=([^&]+)", href)
#             if m:
#                 from urllib.parse import unquote
#                 href = unquote(m.group(1))
#             else:
#                 href = "https://duckduckgo.com" + href
#         results.append({"title": title, "url": href, "snippet": snippet})
#         if len(results) >= num_results:
#             break

#     return json.dumps({"query": query, "results": results})

@tool
def fetch_url_text(url: str) -> str:
    """
    Fetches a webpage and returns lightly cleaned visible text (no scripts/styles).
    Useful for reading articles, docs, blog posts, etc.

    Args:
        url (str): The url of the webpage to use

    
    Returns:
        A text object with the extracted page's text
    """
    r = requests.get(url, headers=_DEFAULT_HEADERS, timeout=25)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")

    # Remove non-content
    for tag in soup(["script", "style", "noscript", "header", "footer", "svg"]):
        tag.decompose()

    # Try to prefer main/article if present
    main = soup.select_one("main") or soup.select_one("article")
    text = (main.get_text(" ", strip=True) if main else soup.get_text(" ", strip=True))
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return text

@tool
def wikipedia_search(query: str, language: str = "en", top_k: int = 5) -> str:
    """
    Searches Wikipedia with the official API and returns JSON list of search hits.

    Args:
        query (str): The query for the agent to use
        language (str): Optional - The language of the Wikipedia domain URL to search from. It's on "en" per default.
        top_k (int): Optional - The limit of results to find. It's the first 5 per default.
    
    Returns:
        A JSON object with the query, the language used, and each result or hit: {pageid, title, snippet_html, url}

    """
    api = f"https://{language}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1,
        "srlimit": top_k
    }
    r = requests.get(api, params=params, headers=_DEFAULT_HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()
    hits = []
    for s in data.get("query", {}).get("search", []):
        title = s.get("title", "")
        pageid = s.get("pageid")
        snippet_html = s.get("snippet", "")
        url = f"https://{language}.wikipedia.org/wiki/{title.replace(' ', '_')}"
        hits.append({
            "pageid": pageid,
            "title": title,
            "snippet_html": snippet_html,
            "url": url
        })
    return json.dumps({"query": query, "language": language, "results": hits})

@tool
def wikipedia_page_extract(title: str, language: str = "en", keyword: str = "") -> str:
    """
    Gets plain-text extract of a Wikipedia page via REST API.

    1) Try REST plain-text of a Wikipedia page
    2) If REST fails, fetch HTML page and extract visible text
    3) Return from FIRST OCCURRENCE of `keyword` (case-insensitive) to end
    4) If no keyword match, return ""
    Args:
        title (str): The title of the Wikipedia page to use
        language (str): Optional - The language of the Wikipedia domain URL to search from. It's on "en" per default.
        keyword (str): Optional - The keyword to serach in the page
    
    Returns:
        A JSON object with the title, the url and the main extract {title, url, extract}.


    """

    rest_url = f"https://{language}.wikipedia.org/api/rest_v1/page/plain/{title.replace(' ', '_')}"
    try:
        r = requests.get(rest_url, headers=_DEFAULT_HEADERS, timeout=20)
        if r.status_code == 200:
            full_text = r.text.strip()
        else:
            raise Exception("REST not available")  # fallback trigger
    except:
        # ---------- 2) HTML Fallback ----------
        html_url = f"https://{language}.wikipedia.org/wiki/{title.replace(' ', '_')}"
        try:
            r = requests.get(html_url, headers=_DEFAULT_HEADERS, timeout=20)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "lxml")
            # Remove noise
            for t in soup(["script","style","noscript","header","footer","svg"]):
                t.decompose()
            main = soup.select_one("main") or soup.select_one("article")
            full_text = (main.get_text(" ", strip=True) if main else soup.get_text(" ", strip=True))
            full_text = re.sub(r"\s+", " ", full_text).strip()
        except:
            return ""  # nothing works

    # ---------- keyword search ----------
    low_text = full_text.lower()
    low_kw = keyword.lower()
    idx = low_text.find(low_kw)
    if idx == -1:
        return ""

    return full_text[idx:]


@tool
def extract_tables_from_text(text: str, min_cols: int = 2, max_header_scan: int = 3) -> str:
    """
    Convert table-like blocks from plain text into structured JSON.

    What it does
    ------------
    - Finds consecutive 'table-like' lines (rows) in plain text.
    - Supports common Wikipedia flattening patterns:
        1) Pipe-delimited:   "Year | Category | Recipient | Nationality"
        2) Tab-delimited:    "Year\tCategory\tRecipient\tNationality"
        3) Multi-space cols: "Year   Category   Recipient   Nationality"  (>=2 spaces)
    - Detects a header row when possible; otherwise infers column names
      (e.g., labels a dominant 4-digit column as "Year", others as "colN").
    - Returns *all* detected tables with headers + rows as JSON.

    Args:
        text (str): The raw text (e.g., from wikipedia_page_extract) containing tables.
        min_cols (int): Minimum number of columns to consider a row "table-like".
        max_header_scan (int): How many top rows in a block to inspect when looking for a header.

    Returns
    -------
    str (JSON)
        {
          "tables": [
            {
              "headers": ["Year", "Category", "Recipient", "Nationality"],
              "rows": [
                {"Year": "2015", "Category": "Lifetime", "Recipient": "Jane Doe", "Nationality": "USA"},
                ...
              ],
              "meta": {"delimiter": "|", "start_line": 123, "num_rows": 12}
            },
            ...
          ]
        }
    """
    import re, json
    from statistics import mode, StatisticsError

    # ---------- helpers ----------
    def clean_cell(s: str) -> str:
        # trim + collapse whitespace + strip common edge punctuation
        s = s.strip()
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"^[\-\–\—\:\|\.\,]+", "", s).strip()
        s = re.sub(r"[\-\–\—\:\|\.\,]+$", "", s).strip()
        return s

    def try_split(line: str):
        """
        Try multiple delimiters and return (best_delim_key, cells) or (None, [line]).
        Preference order: pipe |, tab \t, multi-space (>=2).
        """
        line_stripped = line.strip()
        if not line_stripped:
            return None, [line]

        # 1) Pipe-delimited
        if "|" in line_stripped:
            cells = [clean_cell(c) for c in line_stripped.split("|")]
            if sum(1 for c in cells if c) >= min_cols:
                return "pipe", cells

        # 2) Tab-delimited
        if "\t" in line_stripped:
            cells = [clean_cell(c) for c in line_stripped.split("\t")]
            if sum(1 for c in cells if c) >= min_cols:
                return "tab", cells

        # 3) Multi-space-delimited (>=2 spaces)
        if re.search(r"\s{2,}", line_stripped):
            cells = [clean_cell(c) for c in re.split(r"\s{2,}", line_stripped)]
            if sum(1 for c in cells if c) >= min_cols:
                return "multispace", cells

        return None, [line_stripped]

    def is_data_row(cells):
        """Heuristic: consider a row 'data-like' if it has >= min_cols and at least one alnum cell."""
        if len([c for c in cells if c]) < min_cols:
            return False
        return any(re.search(r"[A-Za-z0-9]", c or "") for c in cells)

    def looks_like_year(s: str) -> bool:
        return bool(re.fullmatch(r"(18|19|20|21)\d{2}", s.strip()))

    def detect_header(candidates):
        """
        Decide header row from the first max_header_scan rows:
        - Prefer a row where *most* cells are non-numeric / not pure years.
        - If ambiguous, use the first row.
        Returns (header_cells, data_rows_start_index).
        """
        scan = candidates[:max_header_scan]
        best_idx = 0
        best_score = -1
        for i, row in enumerate(scan):
            non_numeric = sum(1 for c in row if not looks_like_year(c) and not c.isdigit())
            score = non_numeric  # rough heuristic: more non-numeric cells → more header-ish
            if score > best_score:
                best_score, best_idx = score, i
        header = [c if c else "" for c in scan[best_idx]]
        return header, best_idx + 1

    def infer_headers_from_data(rows):
        """
        No explicit header: infer some names by column patterns.
        - If a column is dominated by 4-digit tokens → 'Year'
        - Else generic: col1, col2, ...
        """
        if not rows:
            return [], []

        num_cols = max(len(r) for r in rows)
        cols = list(range(num_cols))

        # analyze first few rows
        sample = rows[: min(6, len(rows))]
        col_is_year = []
        for j in cols:
            vals = [r[j].strip() if j < len(r) else "" for r in sample]
            year_hits = sum(1 for v in vals if looks_like_year(v))
            col_is_year.append(year_hits >= max(2, len(sample)//2))  # majority year-ish

        headers = []
        used_year = 0
        for j, is_year in enumerate(col_is_year):
            if is_year:
                used_year += 1
                headers.append("Year" if used_year == 1 else f"Year{used_year}")
            else:
                headers.append(f"col{j+1}")

        return headers, rows

    # ---------- detect table-like blocks ----------
    lines = text.splitlines()
    n = len(lines)

    blocks = []  # list of dict: {delim_key, rows: [cells], start_line}
    i = 0
    while i < n:
        delim, cells = try_split(lines[i])
        if delim and is_data_row(cells):
            # start a block
            block_rows = [cells]
            block_delims = [delim]
            start = i
            i += 1
            while i < n:
                d2, cells2 = try_split(lines[i])
                # continue block if same delimiter and column count roughly consistent
                if d2 == delim and is_data_row(cells2) and len(cells2) >= min_cols:
                    # Keep only if column count is close to the block's mode
                    block_rows.append(cells2)
                    block_delims.append(d2)
                    i += 1
                else:
                    break
            if len(block_rows) >= 2:  # need at least 2 lines to consider a table
                # normalize column count by padding shorter rows
                max_cols = max(len(r) for r in block_rows)
                norm_rows = [r + [""] * (max_cols - len(r)) for r in block_rows]
                blocks.append({"delim_key": delim, "rows": norm_rows, "start_line": start})
        else:
            i += 1

    # ---------- turn blocks into tables with headers ----------
    tables = []
    for b in blocks:
        rows = b["rows"]

        # Try to detect a header row
        header, data_start = detect_header(rows)
        data_rows = rows[data_start:]

        # If the chosen header looks too 'datay' (e.g., years in many cells), try to infer
        # Otherwise, clean header cells and keep
        header_clean = [clean_cell(h) for h in header]
        if all(looks_like_year(h) or h.isdigit() or h == "" for h in header_clean):
            # header is not helpful; infer
            header_clean, data_rows = infer_headers_from_data(rows)
        else:
            # If header has duplicates or empties, repair with generic suffixes
            seen = {}
            for idx, h in enumerate(header_clean):
                if not h:
                    h = f"col{idx+1}"
                if h in seen:
                    seen[h] += 1
                    h = f"{h}_{seen[h]}"
                else:
                    seen[h] = 1
                header_clean[idx] = h

        # Build row dicts
        row_objs = []
        for r in data_rows:
            obj = {}
            for j, h in enumerate(header_clean):
                val = r[j].strip() if j < len(r) else ""
                obj[h] = val
            # filter out rows that are entirely empty
            if any(v for v in obj.values()):
                row_objs.append(obj)

        # Keep only meaningful tables
        if header_clean and row_objs:
            try:
                dominant_delim = mode([b["delim_key"]])
            except StatisticsError:
                dominant_delim = b["delim_key"]
            tables.append({
                "headers": header_clean,
                "rows": row_objs,
                "meta": {
                    "delimiter": dominant_delim,
                    "start_line": b["start_line"],
                    "num_rows": len(row_objs)
                }
            })

    return json.dumps({"tables": tables}, ensure_ascii=False, indent=2)

@tool
def image_to_fen(file_path: str, side_to_move: str = "auto") -> str:
    """
    Extract a chess position from a board image and return a legal FEN string.

    Args:
        file_path (str):
            Local path to an image file (.png or .jpg) containing a chessboard position.
        side_to_move (str, optional):
            One of:
              - "auto" → infer side to move if possible, otherwise default to white
              - "w"    → force white to move
              - "b"    → force black to move
            Defaults to "auto".

    Returns:
        str:
            A JSON string. On success:
              {"fen": "<FEN string>"}
            On failure or if the board cannot be parsed:
              {"error": "<error description>"}

            Returned FEN will be validated and normalized when possible using python-chess.
            When only rank placement is extracted, missing fields are filled with defaults.
    """

    # --- small helper: validate FEN with python-chess if available ---
    def validate_and_normalize_fen(fen_text: str, fallback_side: str = "w") -> str:
        """
        Accepts:
          - full FEN (6 fields)
          - piece-only rows (8 ranks separated by '/')
        Normalizes to a legal full FEN if possible.
        """
        fen_text = fen_text.strip()

        def is_piece_placement_only(s: str) -> bool:
            # quick check for 8 ranks separated by '/', with only piece digits and '/'
            return bool(re.fullmatch(r'(?:[rnbqkpRNBQKP1-8]{1,8}/){7}[rnbqkpRNBQKP1-8]{1,8}', s))

        # If it's just placement, expand to full FEN with defaults
        if is_piece_placement_only(fen_text):
            stm = fallback_side if fallback_side in ("w", "b") else "w"
            fen_text = f"{fen_text} {stm} KQkq - 0 1"

        # Try python-chess to validate (optional; okay if not installed)
        try:
            board = chess.Board(fen_text)
            # normalize FEN from board (ensures legal structure)
            return board.fen()
        except Exception:
            return ""

    # --- load image ---
    if not os.path.exists(file_path):
        return json.dumps({"error": f"file not found: {file_path}"})
    try:
        img = Image.open(file_path).convert("RGB")
    except Exception as e:
        return json.dumps({"error": f"cannot open image: {e}"})

    # --- build the vision pipeline (reuse your style) ---
    try:
        vis = pipeline(
            "image-to-text",
            model="Qwen/Qwen2.5-VL-32B-Instruct",
            device="cpu",
            trust_remote_code=True,
        )
    except Exception as e:
        return json.dumps({"error": f"vision pipeline not available: {e}"})

    # --- Pass 1: ask for FULL FEN directly ---
    side_hint = "" if side_to_move == "auto" else f" Side to move is '{side_to_move}'."
    prompt_fen = (
        "You are a chess FEN extractor. Look at the board and output a SINGLE LINE FEN.\n"
        "Rules:\n"
        "- Output ONLY the FEN, nothing else.\n"
        "- Include all 6 fields: placement, side-to-move (w/b), castling, en-passant, halfmove, fullmove.\n"
        "- If the diagram does not say who moves, infer if possible; otherwise choose 'w'.\n"
        f"{side_hint}\n"
        "Example format:\n"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    )
    try:
        gen = vis(img, prompt=prompt_fen, max_new_tokens=96)
        raw = (gen[0]["generated_text"] if gen and isinstance(gen, list) else "").strip()
    except Exception as e:
        raw = ""

    # try to extract a plausible FEN-like substring
    fen_candidate = ""
    if raw:
        # crude pattern to catch 6-field FENs
        m = re.search(
            r'([rnbqkpRNBQKP1-8]+(?:/[rnbqkpRNBQKP1-8]+){7})\s+([wb])\s+([KQkq\-]+)\s+(?:([a-h][36]|-))\s+(\d+)\s+(\d+)',
            raw
        )
        if m:
            fen_candidate = m.group(0).strip()
        else:
            # maybe it returned only piece placement
            m2 = re.search(r'([rnbqkpRNBQKP1-8]+(?:/[rnbqkpRNBQKP1-8]+){7})', raw)
            if m2:
                fallback_stm = side_to_move if side_to_move in ("w", "b") else "w"
                fen_candidate = f"{m2.group(1)} {fallback_stm} KQkq - 0 1"

    # validate candidate
    if fen_candidate:
        normalized = validate_and_normalize_fen(
            fen_candidate,
            fallback_side=("w" if side_to_move == "auto" else side_to_move)
        )
        if normalized:
            return json.dumps({"fen": normalized})

    # --- Pass 2: ask for piece list JSON and build FEN ourselves ---
    prompt_json = (
        "Extract the exact board as JSON. Output ONLY valid JSON with schema:\n"
        '{"pieces":[{"square":"e4","piece":"wk"}, {"square":"a7","piece":"bp"}, ...], "side_to_move":"w"}\n'
        "Where piece codes are:\n"
        "wk=white king, wq=white queen, wr=white rook, wb=white bishop, wn=white knight, wp=white pawn,\n"
        "bk=black king, bq=black queen, br=black rook, bb=black bishop, bn=black knight, bp=black pawn.\n"
        "Squares are in algebraic notation 'a1'..'h8'.\n"
        "If side-to-move is not visible, set it to 'w'.\n"
        "Do NOT include comments or extra text; return JSON only."
    )
    try:
        gen2 = vis(img, prompt=prompt_json, max_new_tokens=512)
        raw2 = (gen2[0]["generated_text"] if gen2 and isinstance(gen2, list) else "").strip()
    except Exception as e:
        raw2 = ""

    # try to parse JSON
    pieces_data = None
    if raw2:
        # strip any leading/trailing code fences or junk
        raw2_clean = raw2.strip("` \n")
        try:
            data = json.loads(raw2_clean)
            if isinstance(data, dict) and "pieces" in data and isinstance(data["pieces"], list):
                pieces_data = data
        except Exception:
            # try to salvage JSON inside text
            json_match = re.search(r'\{.*\}', raw2, flags=re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                    if isinstance(data, dict) and "pieces" in data:
                        pieces_data = data
                except Exception:
                    pass

    if pieces_data:
        # build FEN using python-chess
        try:
            board = chess.Board(None)  # empty board
            code_map = {
                "wk": chess.KING, "wq": chess.QUEEN, "wr": chess.ROOK,
                "wb": chess.BISHOP, "wn": chess.KNIGHT, "wp": chess.PAWN,
                "bk": chess.KING, "bq": chess.QUEEN, "br": chess.ROOK,
                "bb": chess.BISHOP, "bn": chess.KNIGHT, "bp": chess.PAWN,
            }
            for item in pieces_data.get("pieces", []):
                sq = item.get("square", "").lower().strip()
                pc = item.get("piece", "").lower().strip()
                if sq and pc in code_map:
                    try:
                        square_idx = chess.SQUARE_NAMES.index(sq)
                        color = chess.WHITE if pc.startswith("w") else chess.BLACK
                        piece_type = code_map[pc]
                        board.set_piece_at(square_idx, chess.Piece(piece_type, color))
                    except Exception:
                        continue

            stm = pieces_data.get("side_to_move", "").lower()
            if stm not in ("w", "b"):
                stm = "w" if side_to_move == "auto" else side_to_move
            board.turn = (stm == "w")

            # leave castling/ep unknown; python-chess will default to no castling rights unless we set them
            fen_out = board.fen()
            return json.dumps({"fen": fen_out})
        except Exception as e:
            return json.dumps({"error": f"failed to build FEN from JSON: {e}"})

    return json.dumps({"error": "unable to extract FEN from image"})

@tool
def lichess_bestmove(fen: str, depth: int = 18, multi_pv: int = 1, timeout: int = 12) -> str:
    """
    Query the Lichess Cloud Evaluation API to obtain the best move for a given FEN.

    Args:
        fen (str):
            A full FEN string describing a legal chess position.
        depth (int, optional):
            Search depth to request from the engine. Higher = stronger but slower.
            Defaults to 18.
        multi_pv (int, optional):
            Number of principal variations to request.
            Only the first (best) move will be returned.
            Defaults to 1.
        timeout (int, optional):
            Network timeout in seconds for the HTTP request.
            Defaults to 12.

    Returns:
        str:
            A JSON string with the following shape on success:
            {
              "fen": "<input fen>",
              "bestmove_uci": "<uci move>",
              "bestmove_san": "<san move or '' if unavailable>",
              "score": "cp <centipawns>" or "mate <moves_to_mate>",
              "depth": <actual depth>,
              "source": "lichess cloud eval"
            }

            If request or parsing fails, returns instead:
            {
              "fen": "<input fen>",
              "error": "...",
              "bestmove_uci": "",
              "bestmove_san": "",
              "score": "",
              "depth": <depth>,
              "source": "lichess cloud eval"
            }
    """
    params = {
        "fen": fen,
        "multiPv": multi_pv,
        "depth": depth,
        "variant": "standard",
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; HF-Agent/1.0)",
        "Accept": "application/json",
    }

    url = "https://lichess.org/api/cloud-eval"
    try:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return json.dumps({
            "fen": fen,
            "error": f"cloud-eval request failed: {e}",
            "bestmove_uci": "",
            "bestmove_san": "",
            "score": "",
            "depth": depth,
            "source": "lichess cloud eval"
        })

    # Extract best move and score
    best_uci = ""
    score_txt = ""
    try:
        pvs = data.get("pvs", [])
        if pvs and "moves" in pvs[0]:
            best_uci = (pvs[0]["moves"].split()[0]).strip()
        # score object may be {"cp": 36} or {"mate": 3}
        s = pvs[0].get("cp")
        if s is not None:
            score_txt = f"cp {s}"
        else:
            m = pvs[0].get("mate")
            if m is not None:
                score_txt = f"mate {m}"
    except Exception:
        pass

    best_san = ""
    # Optional SAN conversion using python-chess if available
    if best_uci:
        try:
            board = chess.Board(fen)
            move = chess.Move.from_uci(best_uci)
            if move in board.legal_moves:
                best_san = board.san(move)
            else:
                # Sometimes cloud eval suggests a legal move for the position
                # but Board legality check fails due to castling ep nuances; try anyway.
                best_san = board.san(move)  # may still raise; handled by except
        except Exception:
            best_san = ""

    return json.dumps({
        "fen": fen,
        "bestmove_uci": best_uci,
        "bestmove_san": best_san,
        "score": score_txt,
        "depth": depth,
        "source": "lichess cloud eval"
    })

@tool
def spreadsheet_summarize(file_path: str, sheet: str = None, preview_rows: int = 5) -> str:
    """
    Returns a JSON string summarizing the sheet: sheet name used, column names, and a small preview.
    Useful for the agent to 'look around' and plan the next step.

    Args:
        file_path (str): The path of the spreadsheet file we need to use.
        sheet (str): Optional - The name of the spreadsheet's sheet to process the information from.
        preview_rows (int): Optional - The number of rows for the dataset's preview. Starts by default at 5 rows.
    
    Returns:
        A summary JSON file of the extracted information: columns, number of rows and columns, and a preview
    """
    df = _load_sheet(file_path, sheet)
    summary = {
        "sheet_used": sheet or pd.ExcelFile(file_path).sheet_names[0],
        "columns": list(df.columns),
        "preview": df.head(preview_rows).to_dict(orient="records"),
        "row_count": int(df.shape[0]),
        "col_count": int(df.shape[1]),
    }
    return json.dumps(summary)

@tool
def spreadsheet_sum(
    file_path: str,
    sheet: str = None,
    include_columns: Optional[List[str]] = None,
    exclude_columns: Optional[List[str]] = None,
    row_query: str = None,
    currency: str = "USD",
    decimals: int = 2
) -> str:
    """
    Computes a sum over selected numeric columns with optional row filtering.
    - include_columns: sum only these columns (if provided)
    - exclude_columns: exclude these columns from the sum
    - row_query: optional pandas query string to filter rows (e.g., "Location == 'Pinebrook'")
    Returns a formatted string like "USD 1234.56".

    Args:
        file_path (str): The path of the spreadsheet file we need to use.
        sheet (str): Optional - The name of the spreadsheet's sheet to process the information from.
        include_columns (List[str]): Optional - A list with the names of the columns to use in the sum.
        exclude_columns (List[str]): Optional - A list with the names of the columns to avoid considering in the sum.
        row_query (str): Optional - The Pandas query to use for filtering rows.
        currency (str): Optional - The currency to use in the formatted answer.
        decimals (int): Optional - The number of decimals to use for the final summatory. Uses 2 by default.

    
    Returns:
        A formatted string with the currency to use and the value of the total sum.
    """
    df = _load_sheet(file_path, sheet)
    
    # Optional row filter
    if row_query:
        try:
            df = df.query(row_query)
        except Exception as e:
            return f"Row filter error: {e}"

    # Determine candidate numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # Apply include/exclude logic
    cols = numeric_cols
    if include_columns:
        cols = [c for c in cols if c in include_columns]
    if exclude_columns:
        cols = [c for c in cols if c not in exclude_columns]

    if not cols:
        return "No numeric columns selected for summation."

    total = df[cols].sum(numeric_only=True).sum()
    return f"{currency} {total:.{decimals}f}"

@tool
def download_task_file(file_id: str,file_name: str) -> str:
    """
    Downloads a file from the Hugging Face Unit4 scoring server using the file id
    and saves it locally using the provided file_name.
    Returns the full local file path.

    Args:
        file_id (str): The task_id from the question JSON (used to build the file URL).
        file_name (str): The filename from the question JSON (used to save the file locally).
    
    Returns:
        file_path (str): The full local file path

    Example:
        >>> path = download_task_file("99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3", "99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3.mp3")
        >>> print(path)
        downloaded_files/99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3.mp3
    """
    base_url = "https://agents-course-unit4-scoring.hf.space/files/"
    file_url = f"{base_url}{file_id}"
    response = requests.get(file_url, timeout=60)
    response.raise_for_status()

    # Ensure local directory exists
    os.makedirs("downloaded_files", exist_ok=True)
    file_path = os.path.join("downloaded_files", file_name)

    with open(file_path, "wb") as f:
        f.write(response.content)

    print(f"📁 File downloaded: {file_path}")
    return file_path

@tool
def execute_python_file(file_path: str) -> str:
    """
    Executes a Python script in isolation and returns its printed output.
    Useful for questions that include a .py file and ask for its result.

    Args:
        file_path (str): The Python file path it should load the file from

    Returns:
        output (str): The complete final result of the Python file execution as a string
    """
    import os

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Capture all printed output (stdout)
    output_buffer = io.StringIO()

    print(f"⚙️ Executing Python script: {file_path}")

    try:
        with contextlib.redirect_stdout(output_buffer):
            # Run the file as a standalone script (like `python script.py`)
            runpy.run_path(file_path, run_name="__main__")

        # Get whatever was printed
        output = output_buffer.getvalue().strip()

        # Return only the final printed value if multiple lines exist
        if "\n" in output:
            output = output.split("\n")[-1].strip()

        print(f"✅ Execution complete. Final output: {output}")
        return output or "No output produced by script."

    except Exception as e:
        return f"❌ Error executing {file_path}: {e}"

    finally:
        output_buffer.close()

@tool
def transcribe_audio(file_path: str) -> str:
    """
    Transcribes an audio file using a Whisper model.
    Returns plain text transcription.

    Args:
        file_path (str): The Python file path it should load the file from

    Returns:
        transcription (str): The resulting transcription text extracted from the audio
    """
    print(f"🎧 Transcribing {file_path}...")
    try:
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device="cpu")
        result = asr(file_path)
        transcription = result["text"].strip()
        print("✅ Transcription complete.")
        return transcription
    except Exception as e:
        print(f"❌ Error during transcription: {e}")
        return f"Transcription failed: {e}"

@tool
def youtube_download(url: str, kind: str = "audio") -> str:
    """
    Download a YouTube video or audio locally.

    Args:
        url (str):
            Full YouTube video URL.
        kind (str, optional):
            Either "audio" (mp3 extraction) or "video" (mp4 download).
            Defaults to "audio".

    Returns:
        str:
            JSON string with fields:
            {
              "url": "<input url>",
              "kind": "audio" | "video",
              "path": "<local_file_path>"
            }
            If download fails:
            {"url":..., "kind":..., "error": "..."}
    """

    os.makedirs("downloads", exist_ok=True)

    if kind not in ("audio", "video"):
        kind = "audio"

    if kind == "audio":
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": "downloads/%(id)s.%(ext)s",
            "postprocessors": [
                {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
            ],
            "quiet": True,
        }
    else:
        ydl_opts = {
            "format": "mp4/best",
            "outtmpl": "downloads/%(id)s.%(ext)s",
            "quiet": True,
        }

    info = {}
    path = ""
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if kind == "audio":
                vid_id = info.get("id")
                candidate = os.path.join("downloads", f"{vid_id}.mp3")
                path = candidate if os.path.exists(candidate) else ""
            else:
                # Prefer mp4 file
                path = ydl.prepare_filename(info)
                if not path.endswith(".mp4"):
                    base, _ = os.path.splitext(path)
                    alt = base + ".mp4"
                    if os.path.exists(alt):
                        path = alt
        if not path or not os.path.exists(path):
            return json.dumps({"url": url, "kind": kind, "error": "downloaded file not found"})
        return json.dumps({"url": url, "kind": kind, "path": path})
    except Exception as e:
        return json.dumps({"url": url, "kind": kind, "error": str(e)})

@tool
def youtube_get_captions(url: str, lang_pref: str = "en") -> str:
    """
    Fetch official YouTube captions (if available).

    Args:
        url (str):
            Full YouTube URL.
        lang_pref (str, optional):
            Preferred caption language code, e.g. "en".
            Defaults to "en".

    Returns:
        str:
            JSON string with fields:
            {
              "url": "...",
              "language": "...",
              "items": [
                 {"start": float, "dur": float, "text": "..."}, ...
              ]
            }
            If captions unavailable or error:
            {"url": "...", "error": "..."}
    """

    def get_video_id(u: str) -> str:
        q = urlparse(u)
        if q.netloc in ("youtu.be",):
            return q.path.strip("/")
        params = parse_qs(q.query or "")
        if "v" in params:
            return params["v"][0]
        # last resort: strip path
        return q.path.strip("/").split("/")[-1]

    vid = get_video_id(url)
    try:
        tracks = YT.list_transcripts(vid)
        # Try exact lang, then English variants, then first available
        try_order = [lang_pref, "en", "en-US", "en-GB"]
        transcript = None
        for lang in try_order:
            if not lang:
                continue
            if tracks.find_transcript([lang]):
                transcript = tracks.find_transcript([lang])
                break
        if transcript is None:
            # fall back to first translatable to English
            for t in tracks:
                if t.is_translatable:
                    transcript = t.translate("en")
                    break
        if transcript is None:
            # maybe there's a single available track
            transcript = next(iter(tracks), None)
        if transcript is None:
            return json.dumps({"url": url, "error": "no transcript available"})

        items = transcript.fetch()
        return json.dumps({"url": url, "language": transcript.language, "items": items})
    except Exception as e:
        return json.dumps({"url": url, "error": str(e)})


@tool
def transcript_answer_after_phrase(transcript_json: str, phrase: str, window: int = 1) -> str:
    """
    From a transcript JSON, extract the text that follows a given phrase.

    Args:
        transcript_json (str):
            JSON string as returned by youtube_get_captions or a compatible schema.
        phrase (str):
            Case-insensitive phrase to search for in transcript text lines.
        window (int, optional):
            Number of transcript items to concatenate after the matched line.
            Defaults to 1.

    Returns:
        str:
            JSON string:
            {
              "match_index": <int>,
              "answer": "<text after phrase>"
            }
            Or on failure:
            {"error": "..."}
    """
    try:
        data = json.loads(transcript_json)
        items = data.get("items", [])
        if not items:
            return json.dumps({"error": "empty transcript"})
        # find the first line containing phrase (case-insensitive, punctuation-agnostic)
        p = re.compile(re.escape(phrase), flags=re.IGNORECASE)
        idx = -1
        for i, it in enumerate(items):
            if p.search(it.get("text", "")):
                idx = i
                break
        if idx == -1:
            return json.dumps({"error": "phrase not found"})

        # Concatenate the next 'window' items as the "answer"
        segs = []
        for j in range(idx+1, min(idx+1+window, len(items))):
            segs.append(items[j].get("text", "").strip())
        return json.dumps({"match_index": idx, "answer": " ".join(segs).strip()})
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def sample_video_frames(video_path: str, fps: float = 0.5, out_dir: str = "frames") -> str:
    """
    Extract evenly spaced frames from a local video file using ffmpeg.

    Args:
        video_path (str):
            Path to a downloaded .mp4 video file.
        fps (float, optional):
            Frames-per-second rate for sampling (e.g. 0.5 = one frame every 2 seconds).
            Defaults to 0.5.
        out_dir (str, optional):
            Directory to store extracted frame images. Defaults to "frames".

    Returns:
        str:
            JSON string:
            {
              "video_path": "<input path>",
              "fps": <float>,
              "out_dir": "<directory path>",
              "frames": ["path1.jpg","path2.jpg",...]
            }
            If extraction fails:
            {"error": "..."}
    """

    if not os.path.exists(video_path):
        return json.dumps({"error": f"video not found: {video_path}"})
    base = os.path.splitext(os.path.basename(video_path))[0]
    target_dir = os.path.join(out_dir, base)
    os.makedirs(target_dir, exist_ok=True)

    # Build ffmpeg command: -vf fps=FPS
    out_pattern = os.path.join(target_dir, "frame_%06d.jpg")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps}",
        "-qscale:v", "2",
        out_pattern
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"ffmpeg failed: {e.stderr.decode('utf-8', errors='ignore')[:300]}"})

    frames = sorted(glob.glob(os.path.join(target_dir, "frame_*.jpg")))
    return json.dumps({"video_path": video_path, "fps": fps, "out_dir": target_dir, "frames": frames})


@tool
def birds_in_frame(file_path: str) -> str:
    """
    Identify bird species visible in a single video frame.

    Args:
        file_path (str):
            Path to a .jpg frame extracted from the video.

    Returns:
        str:
            A JSON string of the form:
            {"species": ["duck","sparrow",...]}
            If none detected or error: {"species": []}
    """

    if not os.path.exists(file_path):
        return json.dumps({"species": []})

    img = Image.open(file_path).convert("RGB")
    prompt = (
        "Identify only BIRD SPECIES visible simultaneously in THIS frame.\n"
        "Return JSON ONLY in this exact schema:\n"
        '{"species": ["species1","species2"]}\n'
        "Rules:\n"
        "- List unique species names (no duplicates).\n"
        "- If you cannot identify exact species, use generic distinct types "
        'like "duck","goose","sparrow".\n'
        "- No prose, no extra keys, JSON only."
    )

    vis = pipeline("image-to-text", model="Qwen/Qwen2.5-Coder-32B-Instruct",
                   device="cpu", trust_remote_code=True)
    out = vis(img, prompt=prompt, max_new_tokens=128)
    txt = (out[0]["generated_text"] if out and isinstance(out, list) else "").strip()

    # Best-effort JSON parse
    try:
        txt_clean = txt.strip("` \n")
        try:
            data = json.loads(txt_clean)
        except Exception:
            m = re.search(r'\{.*\}', txt_clean, flags=re.DOTALL)
            data = json.loads(m.group(0)) if m else {"species": []}
        species = data.get("species", [])
        # normalize + uniquify
        species_norm = []
        seen = set()
        for s in species:
            if not isinstance(s, str): continue
            name = " ".join(s.lower().split())
            if name and name not in seen:
                seen.add(name); species_norm.append(name)
        return json.dumps({"species": species_norm}, ensure_ascii=False)
    except Exception:
        return json.dumps({"species": []})


@tool
def youtube_dialog_answer_tool(url: str,
                               question_phrase: str,
                               lookahead_items: int = 2,
                               lang_pref: str = "en") -> str:
    """
    Extract the spoken answer to a question from a YouTube video
    using captions first, and ASR fallback if needed.

    Args:
        url (str):
            Full YouTube watch URL.
        question_phrase (str):
            Exact phrase to locate in transcript (case-insensitive).
        lookahead_items (int):
            How many transcript entries AFTER the matched question to join
            into the returned answer.
        lang_pref (str):
            Preferred caption language code (e.g. "en").

    Returns:
        str:
            A PLAIN string with the answer text only.
            Returns "ERROR: ..." if caption/ASR fails or if phrase not found.
    """

    # 1) Try official captions
    caps = youtube_get_captions(url=url, lang_pref=lang_pref)
    try:
        data = json.loads(caps)
    except Exception:
        data = {"error": "bad captions json"}
    if "items" in data and data["items"]:
        ans_json = transcript_answer_after_phrase(
            transcript_json=caps,
            phrase=question_phrase,
            window=lookahead_items
        )
        try:
            ans = json.loads(ans_json).get("answer", "").strip()
            if ans:
                return ans
        except Exception:
            pass

    # 2) Fallback to ASR
    dl = youtube_download(url=url, kind="audio")
    try:
        dlp = json.loads(dl).get("path", "")
    except Exception:
        dlp = ""

    if not dlp:
        return "ERROR: audio unavailable"

    asr_text = transcribe_audio(file_path=dlp)
    if not asr_text or asr_text.lower().startswith("transcription failed"):
        return "ERROR: transcription failed"

    # Wrap the ASR into the same transcript schema (crude line split)
    items = [{"start": i, "dur": 0, "text": t} for i, t in enumerate(asr_text.splitlines()) if t.strip()]
    fake_caps = json.dumps({"items": items})
    ans_json = transcript_answer_after_phrase(transcript_json=fake_caps,
                                              phrase=question_phrase,
                                              window=lookahead_items)
    try:
        ans = json.loads(ans_json).get("answer", "").strip()
        return ans if ans else "ERROR: answer not found"
    except Exception:
        return "ERROR: answer not found"


@tool
def youtube_visual_count_tool(url: str,
                              fps: float = 0.5,
                              frame_limit: int = 200) -> str:
    """
    Compute the maximum number of distinct bird species visible
    simultaneously in any sampled frame of a YouTube video.

    Args:
        url (str):
            Full YouTube watch URL.
        fps (float):
            Frame sampling rate (frames per second), e.g. 0.5 → 1 frame / 2 seconds.
        frame_limit (int):
            Maximum number of sampled frames to process (for cost control).

    Returns:
        str:
            A PLAIN string with an integer, e.g. "3".
            Represents the maximum simultaneous species count across frames.
            Returns "0" if nothing could be determined.
    """

    dl = youtube_download(url=url, kind="video")
    try:
        vpath = json.loads(dl).get("path", "")
    except Exception:
        vpath = ""
    if not vpath or not os.path.exists(vpath):
        return "0"

    frames_json = sample_video_frames(video_path=vpath, fps=fps)
    try:
        fd = json.loads(frames_json)
        frames = fd.get("frames", [])
    except Exception:
        frames = []

    if not frames:
        return "0"

    # Limit work
    if frame_limit and len(frames) > frame_limit:
        frames = frames[:frame_limit]

    max_count = 0
    for fp in frames:
        r = birds_in_frame(file_path=fp)
        try:
            species = json.loads(r).get("species", [])
        except Exception:
            species = []
        if not isinstance(species, list):
            species = []
        # unique count per frame
        count = len(set(s for s in species if isinstance(s, str) and s.strip()))
        if count > max_count:
            max_count = count

    return str(max_count)

@tool
def download_youtube_audio(url: str) -> str:
    """
    Downloads audio from a YouTube video using yt-dlp and returns local path.
    Args:
        url (str): YouTube URL.
    Returns:
        str: Path to the downloaded audio file.
    """

    # ensure output directory
    out_dir = os.path.join(os.getcwd(), "downloaded_files")
    os.makedirs(out_dir, exist_ok=True)


    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
        ],
        "quiet": True,
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info.get("id")
            # After conversion yt-dlp renames to .mp3
            mp3_path = os.path.join(out_dir, f"{video_id}.mp3")
            if not os.path.exists(mp3_path):
                # fallback if file extension differs
                base = os.path.join(out_dir, video_id)
                for ext in (".webm", ".m4a"):
                    if os.path.exists(base + ext):
                        mp3_path = base + ext
                        break
            return os.path.abspath(mp3_path)
    except Exception as e:
        raise RuntimeError(f"yt-dlp failed: {e}")

def initialize_smart_agent():
    """
    Creates a CodeAgent that can reason and use tools dynamically.
    """
    model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", provider="together")

    agent = CodeAgent(
        model=model,
        tools=[GoogleSearchTool(),WikipediaSearchTool(extract_format="HTML"),VisitWebpageTool(),transcribe_audio,download_task_file, spreadsheet_sum, spreadsheet_summarize,describe_image_qwen,extract_tables_from_text,lichess_bestmove,image_to_fen,birds_in_frame,youtube_dialog_answer_tool,youtube_visual_count_tool,sample_video_frames,transcript_answer_after_phrase,youtube_get_captions,youtube_download,download_youtube_audio,execute_python_file],
        verbosity_level=2,
        max_steps=15
    )

    return agent

class BasicAgent:
    def __init__(self):
        print("🧠 Smart Multi-Tool Agent initialized.")
        self.agent = initialize_smart_agent()

    def __call__(self, question: Question) -> str:
        """
        Passes the question to the CodeAgent for reasoning.
        The agent decides if it needs to download, transcribe, or extract data.
        """
        # Build context for the model
        context = f"""
        You are an intelligent agent that receives structured questions and your job is to deliver answers that comply to them.
        Here is the input object:

        Task ID: {question.task_id}
        Question: {question.question}
        Level: {question.Level}
        File Name: {question.file_name}

        To solve the questions, you have to understand the topic by parts so you can deliver an accurate answer.

        Try solving the questions by yourself as a first step, but if you need researching to understand a concept you don't know, you have these options:
        - Use 'GoogleSearchTool' as default for these two scenarios:
            1. You need help understanding some concepts related to the question (ex. if you have a list of products from another agent, make a question for each one about if it's a botanical fruit or a vegetable)
            2. You need researching facts for statistical, celebrity or history questions (like sport history)
        - If you can't solve it at first and you require using Wikipedia, use WikipediaSearchTool() to get the closest results for the question's query.
        It is preferrable if you use these hints:
            1. For artist-related questions, use the artist name as the query, not other terms.
            2. For location-related questions, try using the location name as the query.
            3. For event-related questions (sport events, music events), try using the event name as the query.
        - If you think the related results belong to a table, try using the info from what you got first to deduce. If you can't infer the solution directly from it, use 'extract_tables_from_text'. Whenever you fetch a Wikipedia URL that contains important tables, first rewrite it to: https://textise.net/showtext.aspx?strURL=<original-wikipedia-url> so that tables are delivered as readable plain text.
        Don't make your own facts.

        For statistical, celebrity or history questions (like sport history), do not answer from memory. You must use web lookup or fetching tools to get authoritative data
        before producing an answer. In these cases, prioritize Google and Wikipedia tools over all others.

        If you need entering a website from 'GoogleSearchTool' to get more info, use 'VisitWebpageTool' with the URL of the more reliable source of the search results,

        Each question may include an attached file (mp3, csv, py, etc.), meaning the file name isn't an empty string
        If that's the case, get the file using the file name like this downloaded_files/<file_name> to extract it, and then act accordingly to the type:
        - If it's an image (png, jpeg, jpg, etc), use 'describe_image_qwen' to get the description from the image so the agent can process the info. If it asks for a chess move, use 'image_to_fen' first to get the chess positions and then 'lichess_bestmove' to get the algebraic notation.
        - If it's an audio file (mp3, wav), use 'transcribe_audio' to get the text from it. Don't use wikipedia or web search tools to get the text from it, only if you need help with the question's context. Make sure to 
        - If it's a Python file (py), use 'execute_python_file' to get the result from it.
        - If it's a spreadsheet file (.xlsx), use both the question query requirements and 'spreadsheet_summarize' to determine which columns/rows to use, and then 'spreadsheet_sum' to process the result. 
        Use 'GoogleSearchTool' to double check when identifying the filters of the row/column selection based on the question for trick filters (e.g. "is ice cream a food or a drink?", since you could consider ice cream as a drink, which is incorrect), but then no other tools.
        - If it's another kind of file, reason about what to do first and then process accordingly.

        When solving chess-move questions:
        - First obtain the FEN from the image with 'image_to_fen'
        - Call 'lichess_bestmove' with the obtained FEN and a depth of 18
        - If bestmove_san is non-empty, output SAN. Otherwise output UCI.
        - If the tool returns an error, state that engine evaluation was unavailable rather than guessing.

        For YouTube dialog questions (what was said?): use 'download_youtube_audio' tool to get the audio from the video, then only use 'SpeechToTextTool' with the retrieved audio to get the text needed, and then please find the next word or phrase that follows the query (ex. find what follows after "Isn't that hot?").
        For YouTube visual presence/quantity questions (how many species on screen?): use 'youtube_visual_count_tool(url, 0.5, 200)'.
        Return the PLAIN tool output as the final answer with no extra text.

        NOTE: Do not apply audio transcription tools to non-audio files.

        Please check the answer complies with the requirements of the question. Don't add adjectives or words more than needed.

        Then produce the final answer as required by the question.

        """

        print(f"💬 Received question: {question.question[:100]}...")
        result = self.agent.run(context)
        print(f"✅ Final answer: {result}")
        return result

agent = BasicAgent()
test_question = Question(
    task_id="c7e35d9a-29b8-4d2e-a3c7-97c4cf19c82f",
    question="How many studio albums were published by Mercedes Sosa between 2000 and 2009 included? Provide only the number.",
    Level="1",
    file_name="")
submitted_answer = agent(test_question)