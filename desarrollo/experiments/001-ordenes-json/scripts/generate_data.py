"""Genera el corpus del experimento 001: órdenes en español -> JSON.

Uso (desde la raíz del repo): uv run python experiments/001-ordenes-json/scripts/generate_data.py
Con la misma semilla sale siempre el mismo corpus.

Para tocar el corpus, casi siempre basta con editar PLANTILLAS o las listas de valores.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

SEMILLA = 0
SALIDA = Path("data/001-ordenes-json")
N_TRAIN, N_VAL, N_TEST = 60_000, 1_000, 1_000

# ---------------------------------------------------------------- plantillas
# "vistas" se usan para entrenar. "nuevas" solo aparecen en el test 3.
PLANTILLAS = {
    "alarma": {
        "vistas": ["despiértame a {hora}", "pon una alarma a {hora}", "ponme el despertador a {hora}",
                   "quiero una alarma para {hora}", "avísame a {hora}", "activa la alarma de {hora}"],
        "nuevas": ["necesito estar en pie a {hora}", "que suene algo a {hora}"],
    },
    "temporizador": {
        "vistas": ["pon un temporizador de {min} minutos", "temporizador de {min} minutos",
                   "avísame en {min} minutos", "cronometra {min} minutos",
                   "ponme {min} minutos de temporizador"],
        "nuevas": ["cuando pasen {min} minutos dímelo", "cuenta atrás de {min} minutos"],
    },
    "luz_on": {
        "vistas": ["enciende la luz {del_sala}", "enciende {la_sala}", "pon la luz {en_sala}",
                   "dale a la luz {del_sala}", "ilumina {la_sala}"],
        "nuevas": ["que haya luz {en_sala}", "no veo nada {en_sala}, arréglalo"],
    },
    "luz_off": {
        "vistas": ["apaga la luz {del_sala}", "apaga {la_sala}", "quita la luz {en_sala}",
                   "corta la luz {del_sala}", "deja a oscuras {la_sala}"],
        "nuevas": ["no quiero luz {en_sala}", "ya no hace falta luz {en_sala}"],
    },
    "compra": {
        "vistas": ["añade {item} a la lista de la compra", "apunta {item} en la compra",
                   "mete {item} en la lista", "tengo que comprar {item}", "recuérdame comprar {item}"],
        "nuevas": ["nos hemos quedado sin {item}", "hay que pillar {item}"],
    },
    "mensaje": {
        "vistas": ["dile a {nombre} que {texto}", "manda un mensaje a {nombre} diciendo que {texto}",
                   "escribe a {nombre} que {texto}", "avisa a {nombre} de que {texto}",
                   "envía a {nombre}: {texto}"],
        "nuevas": ["coméntale a {nombre} que {texto}", "que {nombre} sepa que {texto}"],
    },
    "tiempo": {
        "vistas": ["qué tiempo hará {dia} en {ciudad}", "dime el tiempo de {ciudad} para {dia}",
                   "cómo estará {dia} el tiempo en {ciudad}", "previsión para {dia} en {ciudad}",
                   "tiempo en {ciudad} {dia}"],
        "nuevas": ["lloverá {dia} en {ciudad}", "necesitaré abrigo {dia} en {ciudad}"],
    },
}
INTENCIONES = ["alarma", "temporizador", "luz", "compra", "mensaje", "tiempo"]
PREFIJOS = ["", "", "", "oye, ", "por favor, ", "venga, ", "anda, "]
SUFIJOS = ["", "", "", " por favor", " gracias", " cuando puedas"]

# ---------------------------------------------------------------- valores
# "vistos" se usan para entrenar. "nuevos" solo aparecen en el test 2.
SALAS = {
    "vistos": [("el", s) for s in ["salón", "dormitorio", "baño", "comedor", "pasillo", "despacho", "garaje"]]
    + [("la", s) for s in ["cocina", "terraza", "entrada", "buhardilla"]],
    "nuevos": [("el", "trastero"), ("el", "desván"), ("el", "lavadero"), ("el", "jardín"),
               ("la", "bodega"), ("la", "galería")],
}
ITEMS = {
    "vistos": "leche pan huevos arroz tomates cebollas patatas aceite sal azúcar café queso yogures "
              "manzanas plátanos pollo pescado jamón pasta lentejas garbanzos harina mantequilla agua "
              "zumo cerveza vino galletas cereales chocolate lechuga zanahorias ajos limones naranjas "
              "detergente jabón champú servilletas pilas".split(),
    "nuevos": "aguacates espinacas atún mostaza canela pepinos fresas kiwis miel vinagre suavizante "
              "bombillas yuca tofu orégano".split(),
}
NOMBRES = {
    "vistos": "Lucía María Carmen Ana Laura Marta Sara Paula Elena Sofía Julia Irene Alba Nuria Rosa "
              "Antonio Manuel José Javier David Daniel Carlos Miguel Pablo Sergio Álvaro Adrián Diego "
              "Rubén Iván Hugo Mario Jorge Alberto Fernando Raúl Luis Pedro Andrés Marcos".split(),
    "nuevos": "Begoña Ximena Aitor Iñaki Noelia Lorena Valentina Camila Mateo Thiago Fátima Yeray "
              "Ainhoa Gonzalo Remedios".split(),
}
CIUDADES = {
    "vistos": "Madrid Barcelona Valencia Sevilla Zaragoza Málaga Murcia Palma Bilbao Alicante Córdoba "
              "Valladolid Vigo Gijón Granada Oviedo Santander Pamplona Toledo Burgos Salamanca "
              "Logroño Badajoz Cáceres Huelva León Cádiz Jaén Lugo Ourense".split(),
    "nuevos": "Cuenca Soria Teruel Zamora Segovia Ávila Lima Bogotá Quito Rosario Montevideo "
              "Guadalajara Mérida Ronda Úbeda".split(),
}
TEXTOS = {
    "vistos": ["llego tarde", "ya estoy en casa", "no me esperen", "compre el pan", "mañana no puedo",
               "me llame luego", "la cena está lista", "estoy de camino", "se ha cancelado la reunión",
               "he perdido el tren", "el coche está en el taller", "me quedo a dormir fuera",
               "traiga las llaves", "todo ha salido bien", "nos vemos en el bar", "salgo en diez minutos",
               "no encuentro la cartera", "el paquete ha llegado", "hoy invito yo", "tengo fiebre"],
    "nuevos": ["se me ha roto el móvil", "aparque en la otra calle", "el partido empieza ya",
               "no queda gasolina", "he aprobado el examen", "riegue las plantas",
               "voy a comer con mis padres", "la puerta se ha quedado abierta"],
}
DIAS = [("hoy", "hoy"), ("mañana", "mañana")] + [
    (f"el {d}", d) for d in "lunes martes miércoles jueves viernes sábado domingo".split()]

# ---------------------------------------------------------------- números y horas
UNIDADES = ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
            "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés "
            "veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve").split()
DECENAS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}


def numero(n: int) -> str:
    if n < 30:
        return UNIDADES[n]
    d, u = divmod(n, 10)
    return DECENAS[d] + (f" y {UNIDADES[u]}" if u else "")


def numero_ante_sustantivo(n: int) -> str:
    """'veintiún minutos', 'treinta y un minutos'."""
    return re.sub(r"veintiuno$", "veintiún", re.sub(r"\buno$", "un", numero(n)))


def hora(rng) -> tuple[str, str]:
    """Devuelve (cómo se dice, HH:MM). Sin franja, 'las siete' es 07:00."""
    franja = rng.choice(["", "", " de la mañana", " de la tarde", " de la noche"])
    horas = {" de la mañana": range(5, 13), " de la tarde": range(1, 9), " de la noche": range(8, 12)}
    h = rng.choice(horas.get(franja, range(1, 13)))
    cola, m = rng.choice([("", 0), (" en punto", 0), (" y cinco", 5), (" y diez", 10),
                          (" y cuarto", 15), (" y veinte", 20), (" y media", 30), (" menos cuarto", 45)])
    dicho_h = h
    if m == 45:  # 'las ocho menos cuarto' son las 07:45
        h = dicho_h = max(h, 2)
        h -= 1
    if franja in (" de la tarde", " de la noche"):
        h += 12
    articulo = "la una" if dicho_h == 1 else f"las {numero(dicho_h)}"
    return articulo + cola + franja, f"{h:02d}:{m:02d}"


# ---------------------------------------------------------------- generación
def inventar_palabra(rng) -> str:
    """Palabra falsa pronunciable. Obliga al modelo a copiar en vez de memorizar listas."""
    silabas = [rng.choice("bcdfglmnprstv") + rng.choice("aeiou") + rng.choice(["", "", "n", "r", "s", "l"])
               for _ in range(rng.randint(2, 3))]
    return "".join(silabas)


def sin_tildes(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def errata(palabra: str, rng) -> str:
    i = rng.randrange(1, len(palabra) - 1)
    return rng.choice([
        palabra[:i] + palabra[i + 1:],                              # letra que falta
        palabra[:i] + palabra[i] + palabra[i:],                     # letra repetida
        palabra[:i] + palabra[i + 1] + palabra[i] + palabra[i + 2:],  # letras cambiadas
    ])


def ensuciar(trozos: list[str], rng, con_erratas: bool) -> list[str]:
    """Quita tildes y comas SOLO al texto fijo de la plantilla: los datos a copiar no se tocan."""
    out = [t if t.startswith("{") else sin_tildes(t).replace(",", "").replace(":", "") for t in trozos]
    if con_erratas:
        candidatas = [(i, m) for i, t in enumerate(out) if not t.startswith("{")
                      for m in re.finditer(r"[a-z]{4,}", t)]
        if candidatas:
            i, m = rng.choice(candidatas)
            out[i] = out[i][:m.start()] + errata(m.group(), rng) + out[i][m.end():]
    return out


def ejemplo(rng, conjunto: str) -> dict:
    """conjunto: train | frases | valores | plantillas | erratas."""
    valores = "nuevos" if conjunto == "valores" else "vistos"
    plantillas = "nuevas" if conjunto == "plantillas" else "vistas"
    intencion = rng.choice(["luz", "compra", "mensaje", "tiempo"] if conjunto == "valores" else INTENCIONES)

    def elegir(lista, mayuscula=False):
        if conjunto == "train" and rng.random() < 0.3:
            p = inventar_palabra(rng)
            return p.capitalize() if mayuscula else p
        return rng.choice(lista[valores])

    huecos, respuesta = {}, {"i": intencion}
    clave = intencion
    if intencion == "alarma":
        huecos["hora"], respuesta["hora"] = hora(rng)
    elif intencion == "temporizador":
        n = rng.randint(2, 90)
        huecos["min"], respuesta["min"] = numero_ante_sustantivo(n), n
    elif intencion == "luz":
        estado = rng.choice(["on", "off"])
        clave = f"luz_{estado}"
        art, sala = rng.choice(SALAS[valores])
        huecos = {"la_sala": f"{art} {sala}", "en_sala": f"en {art} {sala}",
                  "del_sala": f"del {sala}" if art == "el" else f"de la {sala}"}
        respuesta.update(estado=estado, sala=sala)
    elif intencion == "compra":
        huecos["item"] = respuesta["item"] = elegir(ITEMS)
    elif intencion == "mensaje":
        huecos["nombre"] = respuesta["a"] = elegir(NOMBRES, mayuscula=True)
        huecos["texto"] = respuesta["texto"] = rng.choice(TEXTOS[valores])
    else:
        huecos["ciudad"] = respuesta["ciudad"] = elegir(CIUDADES, mayuscula=True)
        huecos["dia"], respuesta["dia"] = rng.choice(DIAS)

    prefijo, sufijo = rng.choice(PREFIJOS), rng.choice(SUFIJOS)
    if "por favor" in prefijo and "por favor" in sufijo:
        sufijo = ""
    plantilla = prefijo + rng.choice(PLANTILLAS[clave][plantillas]) + sufijo
    trozos = re.split(r"(\{\w+\})", plantilla)
    if conjunto == "erratas":
        trozos = ensuciar(trozos, rng, con_erratas=True)
    elif conjunto == "train" and rng.random() < 0.25:
        trozos = ensuciar(trozos, rng, con_erratas=False)
    texto = "".join(huecos[t[1:-1]] if t.startswith("{") else t for t in trozos)
    if rng.random() < 0.5:
        texto = texto[0].upper() + texto[1:]
    return {"text": texto, "answer": json.dumps(respuesta, ensure_ascii=False, separators=(",", ":"))}


def generar(rng, conjunto: str, n: int, prohibidas: set, unicas: bool) -> list[dict]:
    filas, vistas = [], set()
    while len(filas) < n:
        e = ejemplo(rng, conjunto)
        t = e["text"].lower()
        if t in prohibidas or (unicas and t in vistas):
            continue
        vistas.add(t)
        filas.append(e)
    return filas


def main():
    rng = random.Random(SEMILLA)
    SALIDA.mkdir(parents=True, exist_ok=True)
    # Primero los exámenes; después se prohíben sus frases en el entrenamiento.
    conjuntos, usadas = {}, set()
    for nombre, tipo, n in [("val", "frases", N_VAL), ("test_1_frases", "frases", N_TEST),
                            ("test_2_valores", "valores", N_TEST),
                            ("test_3_plantillas", "plantillas", N_TEST),
                            ("test_4_erratas", "erratas", N_TEST)]:
        conjuntos[nombre] = generar(rng, tipo, n, usadas, unicas=True)
        usadas |= {e["text"].lower() for e in conjuntos[nombre]}
    conjuntos["train"] = generar(rng, "train", N_TRAIN, usadas, unicas=False)

    for nombre, filas in conjuntos.items():
        (SALIDA / f"{nombre}.jsonl").write_text(
            "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas), encoding="utf-8")
        print(f"{nombre:20} {len(filas):6} ejemplos, {len({f['text'] for f in filas}):6} distintos")


if __name__ == "__main__":
    main()
