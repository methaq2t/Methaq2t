"""يبني صفحة المحاكاة block_sim.html: يضمّن صورة العيّنة والكود الكامل داخل القالب"""
import base64
import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

with open(os.path.join(HERE, "block_sim_template.html"), encoding="utf-8") as f:
    page = f.read()
with open(os.path.join(ROOT, "samples", "chelsea.png"), "rb") as f:
    img = "data:image/png;base64," + base64.b64encode(f.read()).decode()
with open(os.path.join(ROOT, "block_stego.py"), encoding="utf-8") as f:
    code = f.read()

page = (page.replace("{{IMG}}", img)
            .replace("{{CODE_LINES}}", str(code.count("\n")))
            .replace("{{CODE}}", html.escape(code)))
out = os.path.join(ROOT, "block_sim.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(page)
print(out, f"{len(page.encode()) / 1024:.0f} KB")
