from google import genai
client = genai.Client()
for m in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-flash-lite"]:
    try:
        r = client.models.generate_content(model=m, contents='Reply with only this JSON: {"ok": 1}')
        print("WORKS:", m, "->", r.text.strip()[:40])
    except Exception as e:
        print("FAILED:", m, "->", str(e)[:100])