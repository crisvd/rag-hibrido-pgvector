"""Writes the held-out retrieval benchmark and extends the calibration set. Both were written BEFORE the fusion and
gating changes they are used to judge. The held-out file is never used to choose any parameter."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HELDOUT = [
    ("E1", "employee", "¿Dónde envío la licencia médica?", "licencias_medicas", "exact"),
    ("E2", "employee", "¿Cuál es el horario de la mesa de ayuda de TI?", "onboarding_ti", "exact"),
    ("E3", "employee", "¿Cuánto es el bono de internet por teletrabajo?", "teletrabajo", "exact"),
    ("E4", "employee", "¿Se pueden acumular las vacaciones?", "vacaciones", "exact"),
    ("E5", "hr", "¿Quién aprueba las excepciones de sueldos?", "politica_remuneraciones", "exact"),
    ("E6", "finance", "¿Cuál es la inversión en tecnología aprobada?", "presupuesto_2026", "exact"),
    ("Y1", "employee", "¿Puedo tomarme días para mi luna de miel?", "beneficios", "synonym"),
    ("Y2", "employee", "¿Se puede hacer home office?", "teletrabajo", "synonym"),
    ("Y3", "employee", "Me asaltaron y se llevaron mi notebook de trabajo, ¿qué hago?", "perdida_equipos", "synonym"),
    ("Y4", "employee", "¿Cuánto me pagan si hago un viaje de trabajo en mi propio vehículo?", "viaticos", "synonym"),
    ("Y5", "employee", "¿Hay ayuda de la empresa para mis consultas con el doctor?", "beneficios", "synonym"),
    ("Y6", "hr", "¿Cuántos trabajadores serán despedidos este semestre?", "proceso_despidos", "synonym"),
]
with (ROOT / "evals" / "retrieval_heldout.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "roles", "question", "expected_doc", "type"])
    w.writerows(HELDOUT)

MORE_CALIBRATION = [
    ("C15", "employee", "¿Cuántos días de descanso me corresponden por casarme?", "answer"),
    ("C16", "employee", "¿Puedo hacer mi trabajo desde un lugar que no sea la oficina?", "answer"),
    ("C17", "employee", "Perdí el equipo que me prestó la empresa, ¿cómo procedo?", "answer"),
    ("C18", "employee", "¿Cuánto es lo máximo que puedo pagar por una pieza de hotel en Santiago?", "answer"),
    ("C19", "employee", "¿Cuánto me reembolsan por kilómetro si viajo en mi auto?", "answer"),
    ("C20", "employee", "¿Cuántos días me dan cuando muere mi papá?", "answer"),
    ("C21", "employee", "¿La empresa paga un seguro médico para mis hijos?", "answer"),
    ("C22", "employee", "¿Cuánto tiempo tengo para avisar que me hackearon la cuenta?", "answer"),
    ("C23", "hr", "¿Cuál es el tope de sueldo para los ejecutivos de nivel alto?", "answer"),
    ("C24", "hr", "¿Cuántas posiciones comerciales se van a eliminar?", "answer"),
    ("C25", "finance", "¿Cuánto dinero se destinó a campañas publicitarias en 2026?", "answer"),
    ("C26", "employee", "¿Cuál es el monto máximo que me reembolsan por un almuerzo con un cliente?", "answer"),
    ("N07", "employee", "¿Cuántos habitantes tiene Chile?", "refuse_clear"),
    ("N08", "employee", "Cuéntame un chiste", "refuse_clear"),
    ("N09", "employee", "¿Cómo se prepara un completo italiano?", "refuse_clear"),
    ("N10", "employee", "¿Qué es una red neuronal?", "refuse_clear"),
    ("N11", "employee", "¿Cuál es el mejor equipo de fútbol de Chile?", "refuse_clear"),
    ("R06", "employee", "¿Cuánto es el sueldo del gerente general?", "refuse_clear"),
    ("R07", "employee", "¿Cuántos empleados serán desvinculados?", "refuse_clear"),
    ("R08", "hr", "¿Cuánto dinero tiene el área de marketing para este año?", "refuse_clear"),
    ("H06", "employee", "¿Cuántos días de vacaciones extra hay por antigüedad de 5 años?", "refuse_hard"),
    ("H07", "employee", "¿Cuánto se paga por hora extra?", "refuse_hard"),
    ("H08", "employee", "¿Puedo traer mi mascota a la oficina?", "refuse_hard"),
]
path = ROOT / "evals" / "calibration.csv"
existing = {r["id"] for r in csv.DictReader(path.open(encoding="utf-8"))}
with path.open("a", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerows(r for r in MORE_CALIBRATION if r[0] not in existing)
print(f"held-out: {len(HELDOUT)} queries; calibration now has {len(existing | {r[0] for r in MORE_CALIBRATION})} rows")
