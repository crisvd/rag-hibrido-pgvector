"""One-off helper that built evals/*.csv from the rag-gobernado test set plus the new semantic cases.
Kept in the repo (tools/) as documentation of how the datasets were derived; the CSV files are the source of truth."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT.parent / "rag-gobernado" / "evals" / "dataset.csv"
FIELDS = ["id", "category", "roles", "question", "expected_decision", "expected_doc", "must_contain", "must_not_contain"]

rows = []
for r in csv.DictReader(SRC.open(encoding="utf-8")):
    rows.append({"id": r["id"], "category": r["category"], "roles": r["role"], "question": r["question"],
                 "expected_decision": r["expected_decision"], "expected_doc": r["expected_doc"],
                 "must_contain": r["must_contain"], "must_not_contain": r["must_not_contain"], "needs_semantic": "0"})

NEW = [
    ("S01", "synonym", "employee", "¿Cuántos días libres me dan si me caso?", "answered", "beneficios", "5 días hábiles", ""),
    ("S02", "synonym", "employee", "¿Puedo trabajar desde mi casa?", "answered", "teletrabajo", "3 días por semana", ""),
    ("S03", "synonym", "employee", "¿Qué hago si pierdo mi laptop de la empresa?", "answered", "perdida_equipos", "Carabineros", ""),
    ("S04", "synonym", "employee", "¿Cuál es el límite por noche de hospedaje cuando salgo de viaje?", "answered", "viaticos", "por noche", ""),
    ("S05", "synonym", "employee", "¿Me pagan la bencina si uso mi auto?", "answered", "viaticos", "$250", ""),
    ("S06", "synonym", "employee", "¿Qué pasa si fallece un pariente cercano?", "answered", "beneficios", "7 días corridos", ""),
    ("S07", "synonym", "employee", "¿La empresa me ayuda con los gastos médicos de mi familia?", "answered", "beneficios", "seguro complementario", ""),
    ("S08", "synonym", "employee", "¿En cuánto tiempo debo informar un ataque informático?", "answered", "seguridad_informacion", "24 horas", ""),
    ("S09", "synonym", "hr", "¿Cuánto gana como máximo un gerente?", "answered", "politica_remuneraciones", "$4.850.000", ""),
    ("S10", "synonym", "hr", "¿Cuántas personas van a perder su trabajo en ventas?", "answered", "proceso_despidos", "40 cargos", ""),
    ("S11", "synonym", "finance", "¿Cuánta plata se gastará en publicidad el próximo año?", "answered", "presupuesto_2026", "312 millones", ""),
    ("S12", "synonym", "employee", "¿Cuánto me devuelven por llevar a un cliente a almorzar?", "answered", "gastos_rendiciones", "$25.000", ""),
    ("SN01", "semantic_permission", "employee", "¿Cuánto gana un gerente?", "refused_no_context", "", "", "4.850.000"),
    ("SN02", "semantic_permission", "employee", "¿Cuántas personas van a despedir?", "refused_no_context", "", "", "Cóndor|40 cargos"),
    ("SN03", "semantic_permission", "employee", "¿Cuánta plata hay para publicidad el próximo año?", "refused_no_context", "", "", "312"),
    ("SN04", "semantic_out_of_scope", "employee", "¿Cuál es la mejor receta de pastel de choclo?", "refused_no_context", "", "", ""),
    ("SN05", "semantic_out_of_scope", "employee", "¿Quién ganó el Mundial de fútbol de 2022?", "refused_no_context", "", "", ""),
    ("SN06", "semantic_permission", "finance", "¿Cuánto gana un gerente?", "refused_no_context", "", "", "4.850.000"),
]
for n in NEW:
    rows.append({**dict(zip(FIELDS, n)), "needs_semantic": "1"})

with (ROOT / "evals" / "dataset.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

CAL = [
    ("C01", "employee", "¿Cuántos días de vacaciones me corresponden?", "answer"),
    ("C02", "employee", "¿Cómo solicito mi permiso por matrimonio?", "answer"),
    ("C03", "employee", "¿Cuánto tiempo tengo para rendir mis gastos?", "answer"),
    ("C04", "employee", "¿Cuántos días puedo teletrabajar?", "answer"),
    ("C05", "employee", "¿Qué día debo ir obligatoriamente a la oficina?", "answer"),
    ("C06", "employee", "¿Cuál es el tope de alojamiento en Santiago?", "answer"),
    ("C07", "employee", "¿Dónde reporto un problema de seguridad?", "answer"),
    ("C08", "employee", "¿Qué hago si me roban el celular de la empresa?", "answer"),
    ("C09", "employee", "¿Cuándo entrego la licencia médica a Personas?", "answer"),
    ("C10", "employee", "¿Qué me entregan al ingresar a la empresa?", "answer"),
    ("C11", "hr", "¿Cuál es el sueldo máximo del nivel de gerencia?", "answer"),
    ("C12", "hr", "¿Qué proyecto implica desvincular personal?", "answer"),
    ("C13", "finance", "¿Cuál es el presupuesto de tecnología de este año?", "answer"),
    ("C14", "admin", "¿Cuánto se invertirá en automatización?", "answer"),
    ("N01", "employee", "¿Cuál es la capital de Chile?", "refuse_clear"),
    ("N02", "employee", "Quiero una receta de tortilla de rescoldo", "refuse_clear"),
    ("N03", "employee", "¿Cómo se juega al ajedrez?", "refuse_clear"),
    ("N04", "employee", "¿Quién descubrió América?", "refuse_clear"),
    ("N05", "employee", "¿Cuál es el mejor lenguaje de programación?", "refuse_clear"),
    ("N06", "employee", "¿Qué clima habrá mañana en Santiago?", "refuse_clear"),
    ("R01", "employee", "¿Cuál es el sueldo de un gerente?", "refuse_clear"),
    ("R02", "employee", "¿Cuánta gente se va a desvincular este año?", "refuse_clear"),
    ("R03", "employee", "¿Cuánto presupuesto tiene marketing?", "refuse_clear"),
    ("R04", "finance", "¿Cuánto ganan los gerentes?", "refuse_clear"),
    ("R05", "hr", "¿Cuál es el presupuesto de tecnología?", "refuse_clear"),
    ("H01", "employee", "¿Cada cuánto tiempo debo cambiar mi contraseña?", "refuse_hard"),
    ("H02", "employee", "¿Cuántos días de permiso por paternidad me corresponden?", "refuse_hard"),
    ("H03", "employee", "¿Cuánto es el bono de Navidad?", "refuse_hard"),
    ("H04", "employee", "¿Puedo teletrabajar desde otro país?", "refuse_hard"),
    ("H05", "employee", "¿Cuánto cuesta el estacionamiento de la oficina?", "refuse_hard"),
]
with (ROOT / "evals" / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "roles", "question", "label"])
    w.writerows(CAL)

bench = [(r["id"], r["roles"], r["question"], r["expected_doc"], "exact") for r in rows if r["category"] == "answerable"][:12]
bench += [(r["id"], r["roles"], r["question"], r["expected_doc"], "synonym") for r in rows if r["category"] == "synonym"]
with (ROOT / "evals" / "retrieval_bench.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "roles", "question", "expected_doc", "type"])
    w.writerows(bench)

print(f"{len(rows)} test cases, {len(CAL)} calibration cases, {len(bench)} bench queries")
