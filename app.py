from flask import Flask, request, jsonify, g, render_template
from flask_cors import CORS
import os
import json
import sqlite3
import base64
import re
from datetime import datetime
import fitz
import ollama

app = Flask(__name__)
CORS(app)

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH       = "ddr.db"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Database helpers ──────────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db:
        db.close()

def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                inspection_filename TEXT,
                thermal_filename TEXT,
                ddr_json TEXT,
                images_json TEXT
            );
        """)

# FIX 3: Call init_db() at module level so it also runs under WSGI (e.g. gunicorn),
# not only when the file is executed directly via `python app.py`.
init_db()

# ── PDF helpers ───────────────────────────────────────────────────────────────
def extract_text(path):
    doc = fitz.open(path)
    return "\n".join(p.get_text() for p in doc)

def extract_images(path, prefix):
    doc  = fitz.open(path)
    imgs = []
    for pnum, page in enumerate(doc, 1):
        for idx, img in enumerate(page.get_images(full=True)):
            xref     = img[0]
            base_img = doc.extract_image(xref)
            b64      = base64.b64encode(base_img["image"]).decode()
            imgs.append({
                "name": f"{prefix}_p{pnum}_{idx}.{base_img['ext']}",
                "b64":  b64,
                "ext":  base_img["ext"],
                "page": pnum,
            })
    return imgs

# ── AI generation ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert building/property diagnostics report writer.
Given inspection and thermal report texts, produce a structured DDR (Detailed Diagnostic Report) in JSON.
Rules:
- Do NOT invent facts not present in the documents.
- If information conflicts, mention the conflict.
- If information is missing, write "Not Available".
- Use simple, client-friendly language.
- Avoid unnecessary technical jargon.

Return ONLY valid JSON (no markdown, no backticks) with this exact structure:
{
  "property_issue_summary": "...",
  "area_observations": [
    {"area": "...", "observation": "...", "image_hint": "thermal|inspection|none"}
  ],
  "probable_root_cause": "...",
  "severity_assessment": {"level": "Low|Medium|High|Critical", "reasoning": "..."},
  "recommended_actions": ["...", "..."],
  "additional_notes": "...",
  "missing_or_unclear": ["...", "..."]
}
image_hint: use "thermal" for thermal findings, "inspection" for inspection photos, "none" otherwise."""


def generate_ddr(insp_text, therm_text):
    user_msg = f"""
INSPECTION REPORT:
{insp_text}

THERMAL REPORT:
{therm_text}

Create a Detailed Diagnostic Report.

Return ONLY valid JSON in exactly this format:

{{
  "property_issue_summary": "...",
  "area_observations": [
    {{
      "area": "...",
      "observation": "...",
      "image_hint": "thermal"
    }}
  ],
  "probable_root_cause": "...",
  "severity_assessment": {{
    "level": "Low",
    "reasoning": "..."
  }},
  "recommended_actions": ["..."],
  "additional_notes": "...",
  "missing_or_unclear": ["..."]
}}

Do not include markdown.
Do not include explanations.
Return JSON only.
"""

    # FIX 4: Use "except Exception as e" instead of bare "except:" —
    # bare except also catches SystemExit and KeyboardInterrupt which should not be swallowed.
    try:
        response = ollama.chat(
            model="llama3",
            messages=[
                {
                    "role": "system",
                    "content": "You are a JSON generator. Return valid JSON only.",
                },
                {
                    "role": "user",
                    "content": user_msg,
                },
            ],
        )

        raw = response["message"]["content"].strip()

        print("\n========== OLLAMA RAW OUTPUT ==========")
        print(raw)
        print("=======================================\n")

        # Strip markdown fences if model added them despite instructions
        raw = raw.replace("```json", "").replace("```", "").strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Last-resort: extract the first {...} block
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())

        raise ValueError("No valid JSON found in model response")

    except Exception as e:
        print("OLLAMA ERROR:", str(e))
        return {
            "property_issue_summary": "AI processing completed with fallback mode.",
            "area_observations": [
                {
                    "area": "Inspection Report",
                    "observation": insp_text[:500] if insp_text else "Not Available",
                    "image_hint": "inspection",
                },
                {
                    "area": "Thermal Report",
                    "observation": therm_text[:500] if therm_text else "Not Available",
                    "image_hint": "thermal",
                },
            ],
            "probable_root_cause": "Unable to determine automatically.",
            "severity_assessment": {
                "level": "Medium",
                "reasoning": "AI returned invalid JSON.",
            },
            "recommended_actions": [
                "Review uploaded reports manually.",
                "Inspect affected areas.",
                "Verify thermal anomalies.",
            ],
            "additional_notes": str(e),
            "missing_or_unclear": [],
        }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/reports", methods=["GET"])
def list_reports():
    rows = get_db().execute(
        "SELECT id, created_at, status, inspection_filename, thermal_filename "
        "FROM reports ORDER BY id DESC"
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/reports/<int:rid>", methods=["GET"])
def get_report(rid):
    row = get_db().execute("SELECT * FROM reports WHERE id=?", (rid,)).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404
    data = dict(row)
    if data["ddr_json"]:
        data["ddr"] = json.loads(data["ddr_json"])
    if data["images_json"]:
        data["images"] = json.loads(data["images_json"])
    return jsonify(data)


@app.route("/api/generate", methods=["POST"])
def generate():
    if "inspection" not in request.files or "thermal" not in request.files:
        return jsonify({"error": "Both inspection and thermal files required"}), 400

    insp_file  = request.files["inspection"]
    therm_file = request.files["thermal"]

    ts         = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    insp_path  = os.path.join(UPLOAD_FOLDER, f"{ts}_inspection.pdf")
    therm_path = os.path.join(UPLOAD_FOLDER, f"{ts}_thermal.pdf")
    insp_file.save(insp_path)
    therm_file.save(therm_path)

    insp_text  = extract_text(insp_path)
    therm_text = extract_text(therm_path)
    all_images = {
        "inspection": extract_images(insp_path,  "inspection"),
        "thermal":    extract_images(therm_path, "thermal"),
    }

    ddr = generate_ddr(insp_text, therm_text)

    db  = get_db()
    cur = db.execute(
        "INSERT INTO reports "
        "(created_at, status, inspection_filename, thermal_filename, ddr_json, images_json) "
        "VALUES (?,?,?,?,?,?)",
        (
            datetime.utcnow().isoformat(),
            "done",
            insp_file.filename,
            therm_file.filename,
            json.dumps(ddr),
            json.dumps(all_images),
        ),
    )
    db.commit()
    return jsonify({"id": cur.lastrowid, "ddr": ddr, "images": all_images})


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # init_db() already called at module level above; no need to call again here.
    app.run(debug=True, port=5000)
