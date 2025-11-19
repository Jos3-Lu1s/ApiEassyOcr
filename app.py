#### fastapi dev app.py --port 8080
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import easyocr
import re
from datetime import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

reader = easyocr.Reader(['es', 'en'], gpu=False)


def run_ocr_on_image_bytes(contents: bytes):
    """
    Recibe los bytes de la imagen, aplica OCR y devuelve
    la lista de objetos { "texto": str, "confianza": float }.
    """
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    results = reader.readtext(thresh)

    texto_detectado = [
        {"texto": text, "confianza": float(conf)}
        for (_, text, conf) in results
        if conf > 0.5
    ]

    return texto_detectado


def parse_ine(ocr_resultado):
    """
    Recibe la lista de dicts: [{ "texto": "...", "confianza": 0.9 }, ...]
    y devuelve un dict con la estructura 'anverso' ya normalizada.
    """
    tokens = [item["texto"] for item in ocr_resultado]

    def find_index_exact(label: str):
        for i, t in enumerate(tokens):
            if t == label:
                return i
        return None

    def first_like(needle: str):
        for t in tokens:
            if needle.lower() in t.lower():
                return t
        return None

    # Datos básicos
    pais = first_like("MÉXICO")
    autoridad = first_like("INSTITUTO NACIONAL ELECTORAL")
    tipo_documento = first_like("CREDENCIAL PARA VOTAR")

    # Sexo (ej. "SEXO M")
    sexo = None
    for t in tokens:
        if t.upper().startswith("SEXO"):
            parts = t.split()
            if len(parts) >= 2:
                sexo = parts[-1]
                break

    # Nombre entre "NOMBRE" y "DOMICILIO"
    idx_nombre = find_index_exact("NOMBRE")
    idx_domicilio = find_index_exact("DOMICILIO")

    primer_apellido = None
    segundo_apellido = None
    nombres = None

    if idx_nombre is not None and idx_domicilio is not None and idx_domicilio > idx_nombre:
        nombre_tokens = tokens[idx_nombre + 1:idx_domicilio]
        # quitar cosas como "SEXO M"
        nombre_tokens = [t for t in nombre_tokens if not t.upper().startswith("SEXO")]

        if len(nombre_tokens) >= 1:
            primer_apellido = nombre_tokens[0]
        if len(nombre_tokens) >= 2:
            # GONZA:EZ -> GONZALEZ (corrección básica de OCR)
            segundo_apellido = nombre_tokens[1].replace(":", "L")
        if len(nombre_tokens) >= 3:
            nombres = " ".join(nombre_tokens[2:])

    nombre_completo = " ".join(x for x in [nombres, primer_apellido, segundo_apellido] if x)

    # Domicilio entre "DOMICILIO" y "CURP"/"AÑODE REGISTRO"
    idx_curp_label = find_index_exact("CURP")
    idx_anio_reg = find_index_exact("AÑO DE REGISTRO")
    fin_domicilio = idx_curp_label if idx_curp_label is not None else idx_anio_reg

    calle_numero = None
    colonia_localidad = None
    cp = None
    linea_tal_cual = None
    clave_elector = None

    if idx_domicilio is not None and fin_domicilio is not None and fin_domicilio > idx_domicilio:
        dom_tokens = tokens[idx_domicilio + 1:fin_domicilio]

        clean_dom_tokens = []
        for t in dom_tokens:
            # Si parece clave de elector (18 chars alfanum)
            if re.fullmatch(r"[A-Z0-9]{18}", t):
                clave_elector = t
            else:
                clean_dom_tokens.append(t)
        dom_tokens = clean_dom_tokens

        if dom_tokens:
            calle_numero = dom_tokens[0]

        if len(dom_tokens) > 1:
            line2 = dom_tokens[1]
            m = re.search(r"(.*?)(\d{5})$", line2)
            if m:
                colonia_localidad = m.group(1).replace("COL", "").strip()
                cp = m.group(2)
            else:
                colonia_localidad = line2

        linea_tal_cual = ", ".join(dom_tokens)

    # Si no se encontró clave de elector en domicilio, buscar en todo
    if clave_elector is None:
        for t in tokens:
            if re.fullmatch(r"[A-Z0-9]{18}", t):
                clave_elector = t
                break

    # Año de registro
    anio_registro = None
    if idx_anio_reg is not None and idx_anio_reg + 1 < len(tokens):
        m = re.search(r"(\d{4})", tokens[idx_anio_reg + 1])
        if m:
            anio_registro = int(m.group(1))

    # Fecha de nacimiento: primer dd/mm/yyyy que aparezca
    fecha_nacimiento = None
    idx_fecha_token = None
    for i, t in enumerate(tokens):
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", t):
            try:
                fecha_nacimiento = datetime.strptime(t, "%d/%m/%Y").date().isoformat()
                idx_fecha_token = i
                break
            except ValueError:
                pass

    # Vigencia: últimos 4 dígitos después de "VIGENCIA"
    vigencia = None
    idx_vigencia = find_index_exact("VIGENCIA")
    if idx_vigencia is not None:
        years = []
        for t in tokens[idx_vigencia + 1:]:
            if re.fullmatch(r"\d{4}", t):
                years.append(int(t))
        if years:
            vigencia = years[-1]  # normalmente la última (ej. 2031)

    # Sección: primer número de 3-4 dígitos después de la fecha
    seccion = None
    if idx_fecha_token is not None:
        for t in tokens[idx_fecha_token + 1:]:
            if re.fullmatch(r"\d{3,4}", t):
                seccion = t
                break

    return {
        "anverso": {
            "pais": pais,
            "autoridad": autoridad,
            "tipo_documento": tipo_documento,
            "nombre": {
                "primer_apellido": primer_apellido,
                "segundo_apellido": segundo_apellido,
                "nombres": nombres,
                "completo": nombre_completo or None,
            },
            "sexo": sexo,
            "domicilio": {
                "linea_tal_cual": linea_tal_cual,
                "calle_numero": calle_numero,
                "colonia_localidad": colonia_localidad,
                "municipio": None,
                "estado": None,
                "cp": cp,
            },
            "clave_elector": clave_elector,
            "curp": None,  # más adelante puedes detectar la CURP por regex
            "fecha_nacimiento": fecha_nacimiento,
            "seccion": seccion,
            "anio_registro": anio_registro,
            "vigencia": vigencia,
        }
    }


@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...)):
    """
    Endpoint original: devuelve solo el resultado del OCR plano.
    """
    contents = await file.read()
    texto_detectado = run_ocr_on_image_bytes(contents)
    return {"resultado": texto_detectado}


@app.post("/ocr/ine")
async def ocr_ine_image(file: UploadFile = File(...)):
    """
    Endpoint para Laravel:
    - Hace OCR.
    - Normaliza el resultado para una credencial INE.
    - Devuelve un JSON listo para guardar.
    """
    contents = await file.read()
    texto_detectado = run_ocr_on_image_bytes(contents)
    parsed = parse_ine(ocr_resultado=texto_detectado)

    return {
        "ok": True,
        "anverso": parsed["anverso"],
        "ocr_raw": texto_detectado,
    }
