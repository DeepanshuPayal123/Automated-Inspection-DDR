"""
DDR (Detailed Diagnostic Report) Generator
============================================
Reads an Inspection Report PDF and a Thermal Report PDF, extracts text + images,
then sends everything to the Gemini multimodal model to produce a structured,
client-friendly DDR in Markdown format.

Usage:
    python main.py
"""

import fitz  # PyMuPDF
import os
import io
import time
import hashlib
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv


load_dotenv()
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Models to try in order (fallback chain for quota limits)
MODEL_CHAIN = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]


MIN_DIMENSION = 200 

# Maximum images to send to the API (to stay within token limits)
MAX_IMAGES = 30



def extract_pdf_data(pdf_path: str, output_image_dir: str, prefix: str):
    """
    Extracts text and *unique* images from a PDF.

    Key improvements over the original version:
    - Deduplicates images by xref (same embedded object reused across pages)
    - Uses a relaxed size filter so real inspection photos aren't dropped
    - Hashes pixel data as a second dedup pass for truly identical images
    """
    doc = fitz.open(pdf_path)
    text_content = ""
    extracted_images = []
    seen_xrefs = set()       # track xref IDs to avoid duplicates
    seen_hashes = set()       # hash-based dedup for different xrefs with same pixels

    os.makedirs(output_image_dir, exist_ok=True)

    for page_num in range(len(doc)):
        page = doc[page_num]
        text_content += page.get_text() + "\n"

        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            width = img[2]
            height = img[3]

            # Skip tiny images (icons, bullets, decorations)
            if width < MIN_DIMENSION and height < MIN_DIMENSION:
                continue

            # Skip already-seen xrefs (same object embedded on multiple pages)
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            # Extract the image bytes
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            # Hash-based dedup: different xrefs can still be identical images
            img_hash = hashlib.md5(image_bytes).hexdigest()
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)

            # Save to disk
            image_filename = f"{prefix}_page{page_num+1}_img{img_index+1}.{image_ext}"
            image_filepath = os.path.join(output_image_dir, image_filename)
            with open(image_filepath, "wb") as f:
                f.write(image_bytes)

            # Keep PIL image for sending to Gemini
            pil_img = Image.open(io.BytesIO(image_bytes))
            extracted_images.append({
                "filename": image_filename,
                "filepath": image_filepath,
                "pil_image": pil_img,
                "source": prefix,
                "page": page_num + 1,
            })

    return text_content, extracted_images



SYSTEM_PROMPT = """\
You are a senior property inspection analyst. Your job is to merge data from
an **Inspection Report** and a **Thermal Report** into one unified **Detailed
Diagnostic Report (DDR)** that a non-technical property owner can understand.

### OUTPUT STRUCTURE (follow exactly)

# Detailed Diagnostic Report (DDR)

## 1. Property Issue Summary
A concise executive summary of all issues found across both reports.

## 2. Area-wise Observations
For EACH area or room mentioned in either report:
- Describe the visual inspection findings
- Describe the thermal findings (temperature readings, anomalies)
- **Embed relevant images** using Markdown: `![description](filename)`
  Place each image directly under the observation it supports.

## 3. Probable Root Cause
For each major issue, explain the likely root cause based on evidence from
both reports.

## 4. Severity Assessment
Rate each issue (Critical / High / Medium / Low) and explain your reasoning.

## 5. Recommended Actions
Actionable next steps for the property owner, prioritised by severity.

## 6. Additional Notes
Any other relevant information, caveats, or context.

## 7. Missing or Unclear Information
Explicitly list anything that was expected but missing from the source
documents, or any conflicting information between the two reports.

### STRICT RULES
1. Do **NOT** invent facts not present in the source documents.
2. If information is missing → write "Not Available".
3. If information **conflicts** between the two reports → mention the conflict explicitly.
4. Use simple, client-friendly language. Avoid unnecessary technical jargon.
5. Only embed images that are **relevant** to the observation. Do not include
   unrelated images. If an expected image is missing, write "Image Not Available."
6. Use the exact filenames provided for image references.
"""


def generate_ddr_report(inspection_text, thermal_text, all_images):
    """Sends all extracted data to Gemini and returns the structured DDR.
    
    Tries multiple models in sequence to handle quota exhaustion gracefully.
    """

    # Build multimodal prompt (shared across model attempts)
    prompt_parts = []
    prompt_parts.append(
        "Below are the two source documents and extracted images. "
        "Please generate the DDR following the structure in your instructions.\n"
    )
    prompt_parts.append(f"\n--- INSPECTION REPORT TEXT ---\n{inspection_text}\n")
    prompt_parts.append(f"\n--- THERMAL REPORT TEXT ---\n{thermal_text}\n")

    prompt_parts.append("\n--- EXTRACTED IMAGES ---\n")
    prompt_parts.append(
        "Here are the images extracted from the two source reports. "
        "Reference them by their filename in your Markdown output.\n"
    )

    for img_data in all_images:
        prompt_parts.append(
            f"\nFilename: {img_data['filename']}  "
            f"(Source: {img_data['source']}, Page {img_data['page']})"
        )
        prompt_parts.append(img_data["pil_image"])

    prompt_parts.append(
        "\n\nNow generate the complete DDR report in Markdown. "
        "Make sure every section is filled."
    )

    # Try each model in the chain with retries
    for model_name in MODEL_CHAIN:
        print(f"\n🤖 Trying model: {model_name}")
        model = genai.GenerativeModel(
            model_name,
            system_instruction=SYSTEM_PROMPT,
        )

        max_retries = 2
        for attempt in range(max_retries):
            try:
                response = model.generate_content(prompt_parts)
                print(f"✅ Success with {model_name}!")
                return response.text
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    if attempt < max_retries - 1:
                        wait = 60 * (attempt + 1)
                        print(f"⏳ Rate limited on {model_name}. Waiting {wait}s…")
                        time.sleep(wait)
                    else:
                        print(f"❌ {model_name} quota exhausted. Trying next model…")
                elif "404" in err_str or "not found" in err_str.lower():
                    print(f"❌ {model_name} not available. Trying next model…")
                    break  # skip retries, go to next model
                else:
                    raise

    raise RuntimeError(
        "All models in the fallback chain are exhausted or unavailable.\n"
        "Please wait a few minutes and try again, or use a different API key."
    )



def main():
    inspection_pdf = "Input/Inspection_Report.pdf"
    thermal_pdf = "Input/Thermal_Report.pdf"
    output_dir = "Output"

    # Ensure output folder exists and is clean
    os.makedirs(output_dir, exist_ok=True)

    # ---- Extract ----
    print("📄 Extracting Inspection Report…")
    ins_text, ins_images = extract_pdf_data(inspection_pdf, output_dir, "inspection")
    print(f"   → {len(ins_images)} unique images extracted")

    print("🌡️  Extracting Thermal Report…")
    therm_text, therm_images = extract_pdf_data(thermal_pdf, output_dir, "thermal")
    print(f"   → {len(therm_images)} unique images extracted")

    all_images = ins_images + therm_images

    # Safety cap
    if len(all_images) > MAX_IMAGES:
        # Keep a balanced mix: half from each source if possible
        half = MAX_IMAGES // 2
        keep_ins = ins_images[:half]
        keep_therm = therm_images[:MAX_IMAGES - len(keep_ins)]
        all_images = keep_ins + keep_therm
        print(f"⚠️  Capped to {len(all_images)} images ({len(keep_ins)} inspection + {len(keep_therm)} thermal)")

    print(f"\n✅ Total images to send: {len(all_images)}")

    # ---- Generate ----
    final_report = generate_ddr_report(ins_text, therm_text, all_images)

    # ---- Save ----
    report_path = os.path.join(output_dir, "Main_DDR_Report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_report)

    print(f"\n🎉 Report saved to {report_path}")


if __name__ == "__main__":
    main()