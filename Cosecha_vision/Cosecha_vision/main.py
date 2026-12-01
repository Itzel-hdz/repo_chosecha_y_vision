""" Programa principal de la estacion de cosecha de fresas.

Integra el robot UR3e, la camara RealSense, el modelo YOLO, el gripper
controlado por ESP32/MQTT, la comunicacion con el MiR y la administracion 
de espacios disponibles en las charolas mediante el modulo charola.py.

Flujo general:
Esperar orden MQTT -> Enviar mision al MiR -> Confirmar su llegada por Modbus
-> capturar imagenes -> detectar fresas y huecos libres -> cosechar y colocar
-> reportar la matriz de la charola.

"""

import time
import cv2
import numpy as np
import rtde_control
import rtde_receive
import pyrealsense2 as rs
import paho.mqtt.client as mqtt
import struct
import sys
import base64
import hashlib
import requests
import threading
import os

from ultralytics import YOLO
from scipy.spatial.transform import Rotation

import charola

import json

from pymodbus.client import ModbusTcpClient


# --------------------------- COMUNICACION CON EL MiR ------------------------
# Direccion IP y puerto Modbus del robot movil
MIR_IP = "192.168.0.20"
MIR_PORT = 502
REG_MIR_LLEGADA = 1002      # direccion del registro que cambia 1002 = Reg 2
VALOR_LLEGADA = 3           # valor que indica "el MiR llego"
REG_MIR_RESPUESTA = 1000    # registro para avisarle al MiR que ya terminaste
VALOR_TERMINADO = 1         # valor que le mandas al terminar
INTERVALO_MIR = 1.0         # segundos entre lecturas

# True = muestra ventanas y pide "SI" antes de cosechar (para pruebas)
# False = automatico (uso normal con el MiR)
CONFIRMAR_MANUAL = False



# ============================================================
# 0. Misión
# ============================================================

# True  = al iniciar, el programa encola la mision en el MiR por API REST
# False = no se encola nada (el MiR se manda manualmente o por otro medio);
#         el programa solo espera la llegada por Modbus
ENCOLAR_MISION = True

# Datos para encolar la mision del MiR mediante su API REST
MIR_BASE_URL = f"http://{MIR_IP}/api/v2.0.0"
MIR_USUARIO = "distributor"
MIR_PASSWORD = "distributor"
MIR_MISSION_GUID = "a870671d-e82d-11f1-aacb-000e8eb5ae71"
MIR_MENSAJE_MISION = "Trigger Team 4 Queretaro"


# ============================================================
# 1. CONFIGURACION GENERAL
# ============================================================

# ------------------- CONFIGURACION DEL SISTEMA -------------------
# Direccion IP del controlador del robot UR3e
ROBOT_IP = "192.168.0.10"
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "runs", "detect", "fresas_3clases", "weights", "best.pt"
)

# Cargar el model entrenado una sola vez al iniciar el programa
MODELO = YOLO(MODEL_PATH)
CONFIDENCE = 0.5
RECOGER = {"grande_roja", "chica_roja"}

# Separacion vertical en pixeles para considerar detecciones de una
# misma fila.
TOLERANCIA_Y_FILAS = 60

# Tiempo de espera despues de posicionar el robot para que la imagen
# y la profundidad se estabilicen.
TIEMPO_ESTABILIZACION_CAMARA = 0.5


# ============================================================
# CONTROL DE ELECTROVALVULA MEDIANTE ESP32 Y MQTT
# ============================================================


# -------------------- MQTT: GRIPPER Y ORDEN DEL MiR --------------------
# Broker y topics usados para enviar comandos al gripper, recibir su estado
# y escuchar la orden que solicita trasladar el MiR a la estacion.
MQTT_BROKER = "10.25.98.243"
MQTT_PORT = 1883
MQTT_TOPIC_COMANDO = "robot/gripper/comando"

# MQTT: RECEPCION DE ORDEN PARA ENVIAR MIR A COSECHA
MQTT_TOPIC_MIR = "Traslado_MIR_Cosecha"
MQTT_EVENTO_MIR = "ENVIAR_MIR_COSECHA"

MQTT_TOPIC_ESTADO = "robot/gripper/estado"

TIMEOUT_GRIPPER = 40  # Tiempo máximo para recibir confirmación

def controlar_electrovalvula(comando):
    """Envía OPEN/CLOSE al ESP32 por MQTT y espera el estado de confirmación."""

    if comando not in ["OPEN", "CLOSE"]:
        raise ValueError("Comando no valido. Usa OPEN o CLOSE.")

    # Estado que esperamos recibir
    estado_esperado = "OPEN" if comando == "OPEN" else "CLOSED"

    # Evento para detectar la confirmacion
    confirmacion = threading.Event()

    estado_recibido = {"valor": None}

    cliente = mqtt.Client(client_id="UR3_Control")

    def al_recibir_mensaje(cliente, userdata, mensaje):

        estado = mensaje.payload.decode("utf-8").strip()

        print(f"Estado recibido de ESP32: {estado}")

        # Ignorar mensajes retained antiguos
        if mensaje.retain:
            return

        if estado == estado_esperado:
            estado_recibido["valor"] = estado
            confirmacion.set()

    cliente.on_message = al_recibir_mensaje

    try:

        print(f"\nEnviando comando a ESP32: {comando}")

        cliente.connect(MQTT_BROKER, MQTT_PORT, 10)

        # Iniciar comunicacion MQTT
        cliente.loop_start()

        # Suscribirse ANTES de enviar el comando
        cliente.subscribe(MQTT_TOPIC_ESTADO, qos=1)

        time.sleep(0.2)

        # Enviar comando
        resultado = cliente.publish(
            MQTT_TOPIC_COMANDO,
            comando,
            qos=1
        )

        resultado.wait_for_publish(timeout=10)

        if not resultado.is_published():
            raise RuntimeError("No se pudo confirmar el envio MQTT.")

        print(f"Comando {comando} enviado.")
        print(f"Esperando confirmacion: {estado_esperado}...")

        # Esperar hasta recibir la confirmacion
        if not confirmacion.wait(timeout=TIMEOUT_GRIPPER):
            resultado.wait_for_publish(timeout=10)
            raise TimeoutError(
                f"No se recibio confirmacion de {estado_esperado} "
                f"en {TIMEOUT_GRIPPER} segundos."
            )

        print(f"CONFIRMACION RECIBIDA: {estado_recibido['valor']}")

        return True

    except Exception as e:

        print(f"ERROR de comunicacion con el gripper: {e}")
        raise

    finally:

        cliente.loop_stop()
        cliente.disconnect()

# ============================================================
# MQTT: ENVIO DE MATRIZ FINAL DE CHAROLA
# ============================================================


# -------------------- MQTT: REPORTE DE LA CHAROLA --------------------
# Broker y topic al que se publica la matriz con los espacios ocupados.
MQTT_BROKER_CHAROLA = "10.25.88.194"
MQTT_PORT_CHAROLA = 1883
MQTT_TOPIC_CHAROLA = "cosecha"


def enviar_matriz_charola(estado_charola):
    """Publica por MQTT una matriz 4x6 con el tamaño de las fresas colocadas."""


    # Crear matriz vacia de 4 filas x 6 columnas
    matriz = [
        [None for _ in range(6)]
        for _ in range(4)
    ]

    # Colocar el tamaño de cada fresa en su posicion
    for hueco, tamano in estado_charola.matriz_fresas.items():

        fila = (hueco - 1) // 6
        columna = (hueco - 1) % 6

        matriz[fila][columna] = tamano

    # Crear mensaje JSON
    mensaje = {
        "estado": "Llenando",
        "matriz": matriz
    }

    mensaje_json = json.dumps(mensaje, ensure_ascii=False)

    print("\nMATRIZ FINAL DE CHAROLA:")
    print(mensaje_json)

    cliente = mqtt.Client(client_id="UR3_Charola")

    try:

        print("\nEnviando matriz por MQTT...")

        cliente.connect(
            MQTT_BROKER_CHAROLA,
            MQTT_PORT_CHAROLA,
            10
        )

        cliente.loop_start()

        resultado = cliente.publish(
            MQTT_TOPIC_CHAROLA,
            mensaje_json,
            qos=1,
            retain=True
        )

        resultado.wait_for_publish(timeout=10)

        if not resultado.is_published():
            raise RuntimeError("No se pudo confirmar el envio de la matriz.")

        print("Matriz enviada correctamente.")
        print("Topic:", MQTT_TOPIC_CHAROLA)

    except Exception as e:

        print("ERROR enviando matriz MQTT:", e)
        raise

    finally:

        cliente.loop_stop()
        cliente.disconnect()

# -------------------- FUNCIONES DE COMUNICACION CON EL MiR --------------------
def _auth_header_sha256(user, password):
    """Construye el encabezado de autenticación usado por la API REST del MiR."""
    pwd_hash = hashlib.sha256(password.encode("utf-8")).hexdigest().lower()
    raw = f"{user}:{pwd_hash}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def enviar_mision_mir(mission_guid=MIR_MISSION_GUID, mensaje=MIR_MENSAJE_MISION):
    """Encola la mision en el MiR por API REST. Devuelve True si se encolo."""
    url = f"{MIR_BASE_URL}/mission_queue"
    payload = {"mission_id": mission_guid, "message": mensaje}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": _auth_header_sha256(MIR_USUARIO, MIR_PASSWORD),
    }

    try:
        print(f"\nEnviando mision al MiR ({mission_guid})...")
        r = requests.post(url, headers=headers, json=payload, timeout=5)

        # Respaldo: algunos firmwares aceptan Basic con password en claro
        if r.status_code == 401:
            r = requests.post(
                url,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                auth=(MIR_USUARIO, MIR_PASSWORD),
                json=payload,
                timeout=5,
            )

        r.raise_for_status()
        print("Mision encolada correctamente:", r.json())
        return True

    except Exception as e:
        # No se mueve el UR3e sin la llegada del MiR, asi que es seguro continuar.
        print(f"AVISO: no se pudo encolar la mision del MiR: {e}")
        return False

def esperar_orden_mqtt_mir():

    evento_recibido = threading.Event()

    def al_recibir_mensaje(cliente, userdata, mensaje):

        try:
            contenido = json.loads(mensaje.payload.decode("utf-8"))

            print("\nMensaje MQTT recibido:")
            print(contenido)

            if contenido.get("evento") == MQTT_EVENTO_MIR:

                print("\nORDEN RECIBIDA: ENVIAR MIR A COSECHA")

                evento_recibido.set()

            else:
                print("Mensaje recibido, pero no corresponde a la orden de cosecha.")

        except Exception as e:
            print("Error procesando mensaje MQTT:", e)

    cliente = mqtt.Client(client_id="UR3_Espera_MIR")

    cliente.on_message = al_recibir_mensaje

    try:

        print("\nConectando al broker MQTT...")

        cliente.connect(MQTT_BROKER, MQTT_PORT, 10)

        cliente.subscribe(MQTT_TOPIC_MIR, qos=1)

        cliente.loop_start()

        print("\n========================================")
        print("ESPERANDO ORDEN MQTT PARA ENVIAR EL MIR")
        print("Topic:", MQTT_TOPIC_MIR)
        print("Evento esperado:", MQTT_EVENTO_MIR)
        print("========================================")

        while not evento_recibido.is_set():
            time.sleep(0.1)

        print("\nOrden MQTT confirmada.")

    finally:

        cliente.loop_stop()
        cliente.disconnect()

def conectar_mir():
    client = ModbusTcpClient(MIR_IP, port=MIR_PORT)
    if not client.connect():
        raise RuntimeError("No se pudo conectar al servidor Modbus del MiR.")
    print(f"Conectado al MiR en {MIR_IP}")
    return client


def leer_registro_mir(client, direccion):
    r = client.read_holding_registers(address=direccion, count=2)
    if r.isError():
        raise RuntimeError(f"Error leyendo registro {direccion}: {r}")
    return struct.unpack(">I", struct.pack(">HH", r.registers[0], r.registers[1]))[0]


def escribir_registro_mir(client, direccion, valor):
    w, x = struct.unpack(">HH", struct.pack(">I", valor))
    r = client.write_registers(address=direccion, values=[w, x])
    if r.isError():
        raise RuntimeError(f"Error escribiendo registro {direccion}: {r}")


def esperar_llegada_mir(client):
    # Limpia cualquier 4 que haya quedado de la llegada anterior
    escribir_registro_mir(client, REG_MIR_LLEGADA, 0)
    time.sleep(INTERVALO_MIR)

    # Si el MiR lo sigue escribiendo en 4, no arranca hasta que baje
    while leer_registro_mir(client, REG_MIR_LLEGADA) == VALOR_LLEGADA:
        print("AVISO: 1004 sigue en 4, esperando que baje...")
        escribir_registro_mir(client, REG_MIR_LLEGADA, 0)
        time.sleep(INTERVALO_MIR)

    print(f"\nEsperando al MiR (registro {REG_MIR_LLEGADA} = {VALOR_LLEGADA})...")
    while True:
        try:
            valor = leer_registro_mir(client, REG_MIR_LLEGADA)
            if valor == VALOR_LLEGADA:
                escribir_registro_mir(client, REG_MIR_LLEGADA, 0)
                print("MiR llego. Iniciando rutina.")
                return
        except Exception as e:
            print("Aviso MiR:", e)
            client.close()
            time.sleep(2)
            client.connect()
        time.sleep(INTERVALO_MIR)


# ============================================================
# 2. VELOCIDADES Y ESPERA DE MOVIMIENTO
# ============================================================
# Las velocidades y aceleraciones se expresan en las unidades que utiliza RTDE
# Las tolerancias indican que tan cerca debe estar el TCP del objetivo y que
# rapidez maxima se considera como robot detenido
# ============================================================

VELOCIDAD_J = 0.70
ACELERACION_J = 0.80
VELOCIDAD_L = 0.15
ACELERACION_L = 0.7

TIMEOUT_MOVIMIENTO = 90.0
VELOCIDAD_PARADO = 0.005
TIEMPO_ESTABLE = 0.5
TOLERANCIA_POSICION = 0.003
TOLERANCIA_ORIENTACION = 0.05


# ============================================================
# 3. POSICIONES GENERALES
# ============================================================
# Todas las poses cartesianas tienen el formato [X, Y, Z, Rx, Ry, Rz].
# X, Y y Z se expresan en metros; Rx, Ry y Rz en radianes.
# ============================================================


# HOME general. Se conserva el valor que ya tenias.
HOME = [
    0.1056, -0.0349, 0.4967,
    1.46, -0.730, -0.723
]

POS_FOTO_SECCION_1 = [0.26936, -0.08686, 0.38903, 1.588, -0.647, -0.594]
POS_FOTO_SECCION_2 = [-0.00179, 0.26149, 0.40374, 1.537, -0.861, -0.856]

# Trayecto a la foto de charola 1, en 3 pasos suaves
APROX_CHAROLA_1 = [
    [0.60703, 0.15518, 0.43543, 0.858, 1.444, 1.570],
    [0.52299, 0.12144, 0.42893, 1.074, 2.191, 0.966],
]
POS_APROX_CH1 = [0.49191,0.10582,0.24243,1.336,2.698,0.289]
POS_FOTO_CHAROLA_1 = [0.30615, 0.03715, 0.38487, 1.107, 2.715, 0.189]
POS_APROX_CH2 = [0.30511,0.27126,0.28573,0.476,2.987,0.142]
POS_FOTO_CHAROLA_2 = [0.16614, 0.24366, 0.36983, 1.302, 3.078, 0.253]

# Secuencia de regreso que se ejecuta al final solamente si se cosecho
# al menos una fresa. Incluye regreso a HOME y a la foto de la seccion 1

RUTINA_FINAL = [
    [-0.02896,-0.30142,0.35735,0.032,-0.003,5.366],
    [-0.05696,-0.22181,0.61777,0.018,-0.005,5.427],
    [-0.05696,-0.22182,0.61777,0.001,0.003,2.199],
    [-0.05696,-0.22159,0.19395,2.912,-1.179,-0.000],
    HOME,
    POS_FOTO_SECCION_1,
]

# ============================================================
# 4. MATRIZ DE TRANSFORMACION CAMARA -> TCP
# ============================================================
# Matriz homogénea que transforma coordenadas de la cámara RealSense
# al sistema de coordenadas del TCP. Sus valores corresponden al montaje
# físico de la cámara y no deben cambiarse sin recalibrar.

T_TCP_CAM = np.array([
    [-0.999500,  0.028256,  0.014210,  0.020598],
    [-0.029022, -0.997956, -0.056933,  0.080521],
    [ 0.012572, -0.057317,  0.998277, -0.113376],
    [ 0.000000,  0.000000,  0.000000,  1.000000]
], dtype=float)


# ============================================================
# 5. REFERENCIAS Y RUTINAS DE AGARRE
# ============================================================

# --------------------- RUTINAS DE COSECHA POR SECCION Y TAMAÑO ------------
# Cada rutina contiene seis poses. La primera se conserva como referencia
# de orientacion y no se ejecuta en el ciclo de agarre actual
# Las referencias permiten desplazar los puntos de agarre hacia cada fresa
# Referencia de la rutina que ya probamos para la seccion 1
FRESA_REFERENCIA_SECCION_1 = np.array([
    -0.22696,
    -0.26570,
     0.522
], dtype=float)

# Puntos originales de la rutina actual de la seccion 1.
# Cada punto: [X, Y, Z, Rx, Ry, Rz]
RUTINA_SECCION_1_GRANDE = [
    # PUNTO 1: rotacion de camara (se conserva como referencia; no se ejecuta abajo)
    [-0.23699, -0.27200, 0.53000, 1.278, 2.529, -2.498],

    # PUNTO 2: Pre-pick
    [-0.2266, -0.28706, 0.46345, 0.130, -0.001, -1.128],

    # PUNTO 3: Pick
    [-0.2325, -0.30223, 0.5195, 0.034, -0.019, -1.127],

    # PUNTO 4: regreso a pre-pick
    [-0.2266, -0.28706, 0.46345, 0.130, -0.001, -1.128],

    # PUNTO 5: retirada
    [-0.17696, -0.23913, 0.48500, 0.130, -0.001, -1.128],

    # PUNTO 6: orientacion de regreso
    [0.29488, -0.08080, 0.48713, 0.067, 0.108, 0.924],
]

RUTINA_SECCION_1_CHICA = [
    # PUNTO 1: rotacion de camara
    [-0.23699, -0.27200, 0.5300, 1.278, 2.529, -2.498],

    # PUNTO 2: Pre-pick
    [-0.2354581, -0.22887, 0.4950, 0.035, 0.062, -1.125],  # CAMBIAR Z

    # PUNTO 3: Pick
    [-0.2404581, -0.29887, 0.51500, 0.035, 0.062, -1.125],

    # PUNTO 4: regreso a pre-pick
    [-0.2354581, -0.22887, 0.4950, 0.035, 0.062, -1.125],  # CAMBIAR Z

    # PUNTO 5: retirada
    [-0.17696, -0.23913, 0.4650, 0.130, -0.001, -1.128],

    # PUNTO 6: orientacion de regreso
    [0.29488, -0.08080, 0.48713, 0.067, 0.108, 0.924],
]

# Aproximaciones que ya teniamos para la primera fresa de la seccion 1.
APROXIMACIONES_SECCION_1 = [
    [-0.05696, -0.22259, 0.19395, 2.912, -1.179, 0.000],
    [-0.05696, -0.22182, 0.61777, 0.001, 0.003, 2.199],
    [-0.05696, -0.22182, 0.61777, 0.018, -0.005, 5.427],
    [-0.02896, -0.301416, 0.35735, 0.032, -0.003, 5.766],
]

# Configuracion equivalente para la segunda seccion del rack
FRESA_REFERENCIA_SECCION_2 = np.array([
    -0.22696,
    -0.26570,
     0.522
], dtype=float)


RUTINA_SECCION_2_GRANDE = [
    # PUNTO 1: rotacion de camara (se conserva como referencia; no se ejecuta abajo)
    [-0.23699, -0.27200, 0.53000, 1.278, 2.529, -2.498],

    # PUNTO 2: Pre-pick
    [-0.25508, -0.27568, 0.47000, 0.130, -0.001, -1.128],

    # PUNTO 3: Pick
    [-0.2437, -0.3053, 0.52000, 0.130, -0.001, -1.128],

    # PUNTO 4: regreso a pre-pick
    [-0.25508, -0.27568, 0.47000, 0.130, -0.001, -1.128],

    # PUNTO 5: retirada
    [-0.17696, -0.23913, 0.47000, 0.130, -0.001, -1.128],

    # PUNTO 6: orientacion de regreso
    [-0.27905, 0.12496, 0.48713, 0.127, -0.093, -2.366],
]

RUTINA_SECCION_2_CHICA = [
    # PUNTO 1: rotacion de camara
    [-0.23699, -0.27200, 0.53000, 1.278, 2.529, -2.498],

    # PUNTO 2: Pre-pick
    [-0.25508, -0.27568, 0.46000, 0.059, -0.029, -1.131],  # CAMBIAR Z

    # PUNTO 3: Pick
    [-0.2424, -0.28941, 0.50934, 0.059, -0.029, -1.131],

    # PUNTO 4: regreso a pre-pick
    [-0.25508, -0.27568, 0.46000, 0.059, -0.029, -1.131],  # CAMBIAR Z

    # PUNTO 5: retirada
    [-0.17696, -0.23913, 0.46000, 0.130, -0.001, -1.128],

    # PUNTO 6: orientacion de regreso
    [-0.27905, 0.12496, 0.48713, 0.127, -0.093, -2.366],
]


APROXIMACIONES_SECCION_2 = [
    [0.22560, -0.20637, 0.48713, 0.088, 0.087, 0.451],
    [-0.06070, -0.29967, 0.48713, 0.120, 0.032, -0.577],
    [-0.27357, -0.11967, 0.34914, 0.118, 0.041, -0.713],
]

# Movimientos de traslado desde el punto 6 de agarre hasta la charola 1
# Despues de colocar la fresa, el robot recorre estos puntos en reversa
MOVIMIENTOS_FIJOS_SECCION_1 = [
    [0.29940, 0.18974, 0.52150, 0.239, -0.067, -4.449],
    [0.29940, 0.18974, 0.52150, 0.044, 0.291, 4.705],
    [0.34549, -0.03408, 0.32356, 1.057, 1.348, -1.181],
    [0.32505, 0.17330, 0.16470, 1.887, 2.482, -0.004],
]

#Trayectoria fija equivalente para depositar en la charola 2
MOVIMIENTOS_FIJOS_SECCION_2 = [
    [0.07662, 0.42718, 0.55293, 0.162, 0.038, -3.543],
    [0.08594, 0.42181, 0.55348, 0.042, -0.037, -0.656],
    [0.27940, 0.32180, 0.33905, 0.347, 1.565, -0.476],
    [0.21846, 0.36210, 0.14370, 1.154, 2.965, -0.001],
]


# ============================================================
# 6. TRANSFORMACIONES ENTRE CAMARA, TCP Y BASE DEL ROBOT
# ============================================================
# Estas funciones convierten las mediciones de profundidad de la cámara
# en coordenadas cartesianas que el UR3e puede utilizar.
# ============================================================
def crear_conversores_charola(captura, intr, scale):
    """Devuelve (z_en, a_base) para convertir pixeles de la foto de charola a
    coordenadas de la base, usando la pose TCP registrada en ESA foto."""
    depth = captura["depth"]
    pose = captura["pose_tcp"]

    def z_en(u, v):
        alto, ancho = depth.shape[:2]
        u, v = int(round(u)), int(round(v))
        if not (0 <= u < ancho and 0 <= v < alto):
            return None
        reg = depth[max(0, v - 4):min(alto, v + 5), max(0, u - 4):min(ancho, u + 5)]
        reg = reg[reg > 0]
        return float(np.median(reg)) * scale if reg.size else None

    def a_base(u, v, z):
        p_cam = rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], z)
        return transformar_a_base(p_cam, pose)

    def a_pixel(x, y, z):
        """Proyecta un punto de la BASE a pixel de esta foto (inversa de a_base)."""
        p_tcp = np.linalg.inv(pose_a_matriz(pose)) @ np.array([x, y, z, 1.0])
        p_cam = np.linalg.inv(T_TCP_CAM) @ p_tcp
        u, v = rs.rs2_project_point_to_pixel(intr, [float(p_cam[0]), float(p_cam[1]), float(p_cam[2])])
        return u, v

    return z_en, a_base, a_pixel


def pose_a_matriz(pose):
    """Convierte una pose TCP [XYZ, rotvec] en una matriz homogénea 4x4."""
    T = np.eye(4)
    T[:3, 3] = pose[:3]
    T[:3, :3] = Rotation.from_rotvec(pose[3:6]).as_matrix()
    return T


def transformar_a_base(p_cam, pose_tcp):
    """Transforma un punto 3D de la cámara al sistema base del UR3e."""
    P_CAM = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=float)
    P_TCP = T_TCP_CAM @ P_CAM
    T_BASE_TCP = pose_a_matriz(pose_tcp)
    P_BASE = T_BASE_TCP @ P_TCP
    return P_BASE[:3]


def generar_rutina_agarre(xyz_fresa, rutina_base, fresa_referencia):
    """Desplaza XYZ de los puntos 1 a 5 respecto a la fresa de referencia.
    El punto 6 conserva su pose fija.
    """
    xyz_fresa = np.asarray(xyz_fresa, dtype=float)
    fresa_referencia = np.asarray(fresa_referencia, dtype=float)
    desplazamiento = xyz_fresa - fresa_referencia

    rutina_nueva = []
    for i, punto in enumerate(rutina_base):
        nuevo_punto = np.asarray(punto, dtype=float).copy()
        if i < 5:
            nuevo_punto[:3] += desplazamiento
        rutina_nueva.append(nuevo_punto.tolist())
    return rutina_nueva


# ============================================================
# 7. ESPERA Y FUNCIONES DE MOVIMIENTO
# ============================================================
# Los movimientos no se consideran terminados solo porque RTDE los inició:
# también se verifica que el TCP llegue al objetivo y permanezca estable.
# ============================================================


def error_orientacion(actual, objetivo):
    """Calcula la diferencia angular entre la orientación actual y la objetivo."""
    R_actual = Rotation.from_rotvec(actual[3:6])
    R_objetivo = Rotation.from_rotvec(objetivo[3:6])
    return (R_objetivo * R_actual.inv()).magnitude()


def esperar_movimiento(receptor, objetivo, timeout=TIMEOUT_MOVIMIENTO):
    """Espera a que el TCP llegue a la pose y permanezca estable."""
    inicio = time.time()
    inicio_estable = None
    error_pos = float("inf")
    error_rot = float("inf")
    rapidez = float("inf")

    while time.time() - inicio < timeout:
        pose_actual = receptor.getActualTCPPose()
        velocidad_tcp = receptor.getActualTCPSpeed()

        error_pos = np.linalg.norm(
            np.asarray(pose_actual[:3]) - np.asarray(objetivo[:3])
        )
        error_rot = error_orientacion(pose_actual, objetivo)
        rapidez = np.linalg.norm(np.asarray(velocidad_tcp))

        llego = (
            error_pos <= TOLERANCIA_POSICION
            and error_rot <= TOLERANCIA_ORIENTACION
        )
        esta_parado = rapidez <= VELOCIDAD_PARADO

        if llego and esta_parado:
            if inicio_estable is None:
                inicio_estable = time.time()
            elif time.time() - inicio_estable >= TIEMPO_ESTABLE:
                return True
        else:
            inicio_estable = None

        time.sleep(0.05)
        cv2.waitKey(1)

    print("ERROR: timeout esperando movimiento.")
    print("Error posicion:", error_pos, "m")
    print("Error orientacion:", error_rot, "rad")
    print("Rapidez TCP:", rapidez)
    return False


def validar_pose(pose, nombre="pose"):
    """Verifica que una pose tenga seis valores numéricos válidos."""
    if pose is None or len(pose) != 6:
        raise ValueError(f"Falta configurar {nombre} con 6 valores [x,y,z,rx,ry,rz].")
    if not np.all(np.isfinite(np.asarray(pose, dtype=float))):
        raise ValueError(f"{nombre} contiene valores no validos.")


def mover_j(robot, receptor, posicion):
    """Ejecuta un movimiento cartesiano tipo MoveJ y verifica su finalización."""
    validar_pose(posicion, "objetivo MoveJ")
    print("\nMoveJ cartesiano:", posicion)
    resultado = robot.moveJ_IK(posicion, VELOCIDAD_J, ACELERACION_J)
    if not resultado:
        raise RuntimeError("RTDE no pudo iniciar MoveJ_IK.")
    if not esperar_movimiento(receptor, posicion):
        raise RuntimeError("El robot no llego al objetivo MoveJ_IK.")


def mover_l(robot, receptor, posicion):
    """Ejecuta un movimiento lineal MoveL y verifica su finalización."""
    validar_pose(posicion, "objetivo MoveL")
    print("\nMoveL cartesiano:", posicion)
    resultado = robot.moveL(posicion, VELOCIDAD_L, ACELERACION_L)
    if not resultado:
        raise RuntimeError("RTDE no pudo iniciar MoveL.")
    if not esperar_movimiento(receptor, posicion):
        raise RuntimeError("El robot no llego al objetivo MoveL.")


def validar_rutina(rutina, nombre):
    """Comprueba que una rutina contenga seis poses cartesianas válidas."""
    if rutina is None or len(rutina) != 6:
        raise ValueError(f"{nombre} debe contener exactamente 6 puntos.")
    for i, punto in enumerate(rutina):
        validar_pose(punto, f"{nombre}, punto {i + 1}")


# ============================================================
# 8. ORDENAR FRESAS: ABAJO->ARRIBA, IZQUIERDA->DERECHA
# ============================================================

def ordenar_por_prioridad(fresas, tolerancia_y=TOLERANCIA_Y_FILAS):
    """Agrupa por filas usando pixel v. La fila inferior va primero;
    dentro de cada fila, las fresas van de izquierda a derecha.
    """
    if not fresas:
        return []

    # Procesar detecciones desde la parte inferior de la imagen.
    detecciones = sorted(
        fresas,
        key=lambda f: f["pixel"][1],
        reverse=True
    )

    filas = []
    for fresa in detecciones:
        y = fresa["pixel"][1]
        mejor_fila = None
        menor_diferencia = None

        # Buscar la fila cuyo centro vertical este mas cerca.
        for fila in filas:
            centro_y = float(np.mean([item["pixel"][1] for item in fila]))
            diferencia = abs(y - centro_y)
            if diferencia <= tolerancia_y and (
                menor_diferencia is None or diferencia < menor_diferencia
            ):
                mejor_fila = fila
                menor_diferencia = diferencia

        if mejor_fila is None:
            filas.append([fresa])
        else:
            mejor_fila.append(fresa)

    # Ordenar filas de abajo hacia arriba.
    filas.sort(
        key=lambda fila: float(np.mean([f["pixel"][1] for f in fila])),
        reverse=True
    )

    ordenadas = []
    for fila in filas:
        fila.sort(key=lambda f: f["pixel"][0])
        ordenadas.extend(fila)

    return ordenadas


# ============================================================
# 9. INICIALIZACION DE REALSENSE Y CAPTURA DE IMAGENES
# ============================================================
# Se capturan imagen RGB y profundidad alineada. También se guarda la pose
# del TCP en el instante de la fotografía para calcular coordenadas correctas.
# ============================================================

def iniciar_camara():
    """Inicia los streams RGB/profundidad y obtiene intrínsecos y escala de profundidad."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    print("Iniciando streams de RealSense...")
    profile = pipeline.start(config)
    device = profile.get_device()
    print("Camara conectada:", device.get_info(rs.camera_info.name))
    print("Numero de serie:", device.get_info(rs.camera_info.serial_number))

    align = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    scale = device.first_depth_sensor().get_depth_scale()
    print("RealSense inicializada correctamente.")
    return pipeline, align, intr, scale


def capturar_foto_seccion(pipeline, align, receptor, nombre_seccion):
    """Captura un par RGB/profundidad y registra la pose TCP de ESA foto."""
    print(f"\nPreparando fotografia de {nombre_seccion}...")
    time.sleep(TIEMPO_ESTABILIZACION_CAMARA)

    # Descartar algunos frames iniciales para evitar capturar una imagen vieja.
    for _ in range(5):
        pipeline.wait_for_frames(10000)

    frames = pipeline.wait_for_frames(10000)
    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()

    if not color_frame or not depth_frame:
        raise RuntimeError(f"No se obtuvo RGB y profundidad para {nombre_seccion}.")

    frame = np.asanyarray(color_frame.get_data()).copy()
    depth = np.asanyarray(depth_frame.get_data()).copy()

    # La pose se registra en el instante de la captura, no se comparte
    # entre secciones.
    pose_tcp_foto = receptor.getActualTCPPose()

    print(f"Foto de {nombre_seccion} capturada.")
    print("Pose TCP de la foto:", pose_tcp_foto)

    return {
        "frame": frame,
        "depth": depth,
        "pose_tcp": np.asarray(pose_tcp_foto, dtype=float).copy()
    }


# ============================================================
# 10. DETECTAR FRESAS DE UNA FOTOGRAFIA
# ============================================================
# YOLO identifica la clase y el cuadro de cada fresa. La profundidad del
# centro del cuadro permite transformar su posición al sistema base del robot.
# ============================================================

def detectar_fresas(model, frame, depth, intr, scale, pose_tcp_foto, nombre_seccion):
    resultado = model(
        frame,
        conf=CONFIDENCE,
        imgsz=640,
        verbose=False
    )[0]

    fresas_detectadas = []
    alto, ancho = depth.shape[:2]

    for b in resultado.boxes:
        nombre = resultado.names[int(b.cls[0])]
        confianza = float(b.conf[0])
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())

        if nombre not in RECOGER:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            continue

        u = int((x1 + x2) / 2)
        v = int((y1 + y2) / 2)

        if not (0 <= u < ancho and 0 <= v < alto):
            continue

        region = depth[
            max(0, v - 4):min(alto, v + 5),
            max(0, u - 4):min(ancho, u + 5)
        ]
        region = region[region > 0]

        if region.size == 0:
            print(f"Fresa {nombre} descartada: profundidad invalida.")
            continue

        z = float(np.median(region)) * scale
        p_cam = rs.rs2_deproject_pixel_to_point(intr, [u, v], z)
        xyz_base = transformar_a_base(p_cam, pose_tcp_foto)

        fresa = {
            "nombre": nombre,
            "xyz": xyz_base.copy(),
            "confianza": confianza,
            "pixel": (u, v),
            "seccion": nombre_seccion
        }
        fresas_detectadas.append(fresa)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        texto = (
            f"{nombre} {confianza:.2f} "
            f"X:{xyz_base[0] * 1000:.0f} "
            f"Y:{xyz_base[1] * 1000:.0f} "
            f"Z:{xyz_base[2] * 1000:.0f} mm"
        )
        cv2.putText(
            frame,
            texto,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            2
        )

    fresas_detectadas = ordenar_por_prioridad(fresas_detectadas)
    return fresas_detectadas, frame


# ============================================================
# 11. EJECUTAR RUTINA DE AGARRE Y TRASLADO
# ============================================================
# Se ajusta la rutina a la posición detectada, se cierra el gripper en PICK,
# se ejecutan los movimientos fijos y se llama a la colocación en la charola.
# ============================================================

def ejecutar_rutina_agarre(
    robot,
    receptor,
    xyz_fresa,
    rutina_base,
    fresa_referencia,
    aproximaciones,
    es_primera_de_seccion,
    movimientos_fijos,
    al_llegar=None
):
    print("\n================================")
    print("INICIANDO RUTINA DE AGARRE")
    print("================================")

    rutina_actual = generar_rutina_agarre(
        xyz_fresa,
        rutina_base,
        fresa_referencia
    )
    validar_rutina(rutina_actual, "rutina generada")

    print("Puntos calculados:")
    for i, punto in enumerate(rutina_actual):
        print(f"Punto {i + 1}: {punto}")

    # La aproximacion se repite en la primera fresa de CADA seccion.
    if es_primera_de_seccion:
        print("Ejecutando aproximaciones de entrada de la seccion...")
        for i, pose in enumerate(aproximaciones):
            if i == 2:
                mover_l(robot, receptor, pose)
            else:
                mover_j(robot, receptor, pose)
    else:
        print("Se omiten aproximaciones iniciales: no es la primera fresa de la seccion.")

    # Se conserva el comportamiento del codigo original:
    # punto 1 no se ejecuta; punto 2 MoveJ; puntos 3, 4 y 5 MoveL;
    # punto 6 MoveJ.
    for i, punto in enumerate(rutina_actual):
        if i == 0:
            continue

        print(f"\nEjecutando PUNTO {i + 1}/{len(rutina_actual)}")

        if i == 2:

            mover_l(robot, receptor, punto)

            print("\nRobot en PICK. Cerrando gripper...")

            controlar_electrovalvula("CLOSE")

            print("Gripper cerrado. Continuando movimiento.")

        elif i in (3, 4):
            mover_l(robot, receptor, punto)
        else:
            mover_j(robot, receptor, punto)

    # =====================================================
    # MOVIMIENTOS FIJOS DE LA SECCION ACTUAL (despues del punto 6)
    # =====================================================

    if movimientos_fijos:

        print("\nEjecutando movimientos fijos de la seccion...")

        for i, punto in enumerate(movimientos_fijos):
            print(f"\nEjecutando MOVIMIENTO FIJO {i + 1}/{len(movimientos_fijos)}")
            mover_j(robot, receptor, punto)

        # Al llegar al ultimo movimiento fijo: colocar la fresa en la charola
        if al_llegar is not None:
            al_llegar()

        # Regreso en reversa
        print("\nRegresando en reversa...")

        for i, punto in enumerate(reversed(movimientos_fijos)):
            print(f"\nRegresando por MOVIMIENTO FIJO {len(movimientos_fijos) - i}/{len(movimientos_fijos)}")
            mover_j(robot, receptor, punto)

        # Regresar al Punto 6
        print("\nRegresando al PUNTO 6...")
        mover_j(robot, receptor, rutina_actual[5])

    else:
        if al_llegar is not None:
            raise RuntimeError(
                "Esta seccion no tiene movimientos fijos; no se puede colocar la fresa."
            )
        print("\nEsta seccion no tiene movimientos fijos.")

    print("Rutina de agarre terminada.")
    return True


# ============================================================
# 12. COSECHA INDIVIDUAL Y COSECHA POR SECCION
# ============================================================

# Selecciona la rutina grande/pequeña y coordina agarre más depósito en un hueco.
def cosechar_fresa(
    robot,
    receptor,
    fresa,
    config_seccion,
    es_primera_de_seccion,
    estado_charola,
    nombre_seccion
):
    movimientos_fijos = config_seccion["movimientos_fijos"]

    # Seleccionar la rutina dependiendo del tamaño de la fresa
    if fresa["nombre"] == "grande_roja":
        rutina = config_seccion["rutina_grande"]

    elif fresa["nombre"] == "chica_roja":
        rutina = config_seccion["rutina_chica"]

    else:
        raise ValueError(f"Tipo de fresa no reconocido: {fresa['nombre']}")

    def colocar():

        # El robot ya esta en el ultimo movimiento fijo de la seccion.
        hueco = charola.colocar_en_hueco(
            robot,
            receptor,
            estado_charola,
            mover_l,
            seccion=nombre_seccion,
            punto_origen=movimientos_fijos[-1]
        )

        # Registrar tamaño de la fresa en el hueco que SI se uso
        if fresa["nombre"] == "grande_roja":
            estado_charola.matriz_fresas[hueco] = "Grande"
        elif fresa["nombre"] == "chica_roja":
            estado_charola.matriz_fresas[hueco] = "Chica"
        
    # Recoger -> movimientos fijos -> colocar -> reversa -> punto 6
    ejecutar_rutina_agarre(
        robot=robot,
        receptor=receptor,
        xyz_fresa=fresa["xyz"],
        rutina_base=rutina,
        fresa_referencia=config_seccion["referencia"],
        aproximaciones=config_seccion["aproximaciones"],
        es_primera_de_seccion=es_primera_de_seccion,
        movimientos_fijos=movimientos_fijos,
        al_llegar=colocar
    )
    return True

# Recorre las fresas de una sección y contabiliza resultados; detiene ante errores.
def cosechar_seccion(
    robot,
    receptor,
    nombre_seccion,
    fresas,
    config_seccion,
    estado_charola,
    usar_aproximaciones=True
):
    print("\n============================================")
    print(f"INICIANDO COSECHA DE {nombre_seccion.upper()}")
    print("============================================")

    cosechadas = 0
    fallidas = 0

    for i, fresa in enumerate(fresas):
        print("\n--------------------------------------------")
        print(f"{nombre_seccion}: FRESA {i + 1}/{len(fresas)}")
        print("Clase:", fresa["nombre"])
        print("Pixel:", fresa["pixel"])
        print("XYZ base:", fresa["xyz"])

        try:
            exito = cosechar_fresa(
                robot,
                receptor,
                fresa,
                config_seccion,
                es_primera_de_seccion=(i == 0 and usar_aproximaciones),
                estado_charola=estado_charola,
                nombre_seccion=nombre_seccion
            )
            if exito:
                cosechadas += 1
                print("Fresa cosechada y colocada.")
            else:
                fallidas += 1
                print("Fresa no cosechada.")

        except Exception as e:
            fallidas += 1
            print(f"Error durante la cosecha: {e}")
            # Por seguridad no continuar con mas movimientos tras un error.
            raise

    print(f"Seccion terminada: {nombre_seccion}")
    print("Cosechadas:", cosechadas)
    print("Fallidas:", fallidas)
    return cosechadas, fallidas


# ============================================================
# 13. VALIDAR CONFIGURACION ANTES DE CONECTAR/MOVER EL ROBOT
# ============================================================
# Comprueba que las poses, rutinas, aproximaciones y configuración de charolas
# estén completas antes de iniciar movimientos.
# ============================================================

def validar_configuracion():
    """Valida poses, rutinas y configuración de las charolas antes de operar."""
    validar_pose(HOME, "HOME")
    validar_pose(POS_FOTO_SECCION_1, "POS_FOTO_SECCION_1")
    validar_pose(POS_FOTO_SECCION_2, "POS_FOTO_SECCION_2")

    validar_rutina(RUTINA_SECCION_1_GRANDE, "RUTINA_SECCION_1_GRANDE")
    validar_rutina(RUTINA_SECCION_1_CHICA, "RUTINA_SECCION_1_CHICA")

    validar_rutina(RUTINA_SECCION_2_GRANDE, "RUTINA_SECCION_2_GRANDE")
    validar_rutina(RUTINA_SECCION_2_CHICA, "RUTINA_SECCION_2_CHICA")
    for i, pose in enumerate(APROX_CHAROLA_1):
        validar_pose(pose, f"APROX_CHAROLA_1[{i}]")
    validar_pose(POS_FOTO_CHAROLA_1, "POS_FOTO_CHAROLA_1")
    validar_pose(POS_FOTO_CHAROLA_2, "POS_FOTO_CHAROLA_2")

    for i, pose in enumerate(RUTINA_FINAL):
        validar_pose(pose, f"RUTINA_FINAL[{i}]")

    if FRESA_REFERENCIA_SECCION_1 is None or len(FRESA_REFERENCIA_SECCION_1) != 3:
        raise ValueError("Configura FRESA_REFERENCIA_SECCION_1 con [x,y,z].")
    if FRESA_REFERENCIA_SECCION_2 is None or len(FRESA_REFERENCIA_SECCION_2) != 3:
        raise ValueError("Configura FRESA_REFERENCIA_SECCION_2 con [x,y,z].")

    if APROXIMACIONES_SECCION_1 is None or len(APROXIMACIONES_SECCION_1) != 4:
        raise ValueError("APROXIMACIONES_SECCION_1 debe tener 4 poses.")
    if APROXIMACIONES_SECCION_2 is None or len(APROXIMACIONES_SECCION_2) != 3:
        raise ValueError("APROXIMACIONES_SECCION_2 debe tener 3 poses.")

    for i, pose in enumerate(APROXIMACIONES_SECCION_1):
        validar_pose(pose, f"APROXIMACIONES_SECCION_1[{i}]")
    for i, pose in enumerate(APROXIMACIONES_SECCION_2):
        validar_pose(pose, f"APROXIMACIONES_SECCION_2[{i}]")

    # Configuracion de la charola (poses aproximadas y calibracion_charola.json)
    charola.validar_configuracion()


def ejecutar_ciclo(robot,receptor,pipeline, align, intr, scale, model):
    # -------------------- ETAPA 1: FOTOS ---------------
    capturas = {}

    print("\nETAPA 1: CAPTURA DE CHAROLAS Y SECCIONES")

    print("\nMoviendo a la posicion de fotografia de seccion 1...")
    mover_j(robot, receptor, POS_FOTO_SECCION_1)

    print("\nIda a charola 1...")
    mover_j(robot, receptor, APROX_CHAROLA_1[0])
    mover_j(robot, receptor, APROX_CHAROLA_1[1])
    mover_j(robot, receptor, POS_APROX_CH1)
    mover_j(robot, receptor, POS_FOTO_CHAROLA_1)

    capturas["charola_1"] = capturar_foto_seccion(
        pipeline, align, receptor, "charola_1"
    )

    mover_j(robot, receptor, POS_APROX_CH2)

    print("\nMoviendo a la foto de charola 2...")
    mover_j(robot, receptor, POS_FOTO_CHAROLA_2)
    capturas["charola_2"] = capturar_foto_seccion(
        pipeline, align, receptor, "charola_2"
    )

    print("\nRegreso en reversa...")
    mover_l(robot, receptor, POS_FOTO_CHAROLA_1)
    mover_j(robot, receptor, APROX_CHAROLA_1[1])
    mover_j(robot, receptor, APROX_CHAROLA_1[0])

    print("\nRegresando a la posicion de fotografia de seccion 1...")
    mover_j(robot, receptor, POS_FOTO_SECCION_1)
    capturas["seccion_1"] = capturar_foto_seccion(
        pipeline, align, receptor, "seccion_1"
    )

    print("\nMoviendo a la posicion de fotografia de seccion 2...")
    mover_j(robot, receptor, POS_FOTO_SECCION_2)
    capturas["seccion_2"] = capturar_foto_seccion(
        pipeline, align, receptor, "seccion_2"
    )

    # ---------------- ETAPA 2: HOME ----------------
    print("\nETAPA 2: REGRESO A HOME")
    mover_j(robot, receptor, HOME)

    # ---------------- ETAPA 3: DETECCION ----------------
    print("\nETAPA 3: DETECCION Y ORDENAMIENTO")

    fresas_seccion_1, anotada_1 = detectar_fresas(
        model,
        capturas["seccion_1"]["frame"].copy(),
        capturas["seccion_1"]["depth"],
        intr,
        scale,
        capturas["seccion_1"]["pose_tcp"],
        "seccion_1"
    )

    fresas_seccion_2, anotada_2 = detectar_fresas(
        model,
        capturas["seccion_2"]["frame"].copy(),
        capturas["seccion_2"]["depth"],
        intr,
        scale,
        capturas["seccion_2"]["pose_tcp"],
        "seccion_2"
    )

    # Estado de la charola (nuevo en cada ciclo)
    huecos = charola.cargar_huecos()
    estado_charola = charola.EstadoCharola(huecos)
    estado_charola.matriz_fresas = {}
    z1, base1, pix1 = crear_conversores_charola(capturas["charola_1"], intr, scale)
    z2, base2, pix2 = crear_conversores_charola(capturas["charola_2"], intr, scale)
    anotada_ch1 = estado_charola.actualizar(
        capturas["charola_1"]["frame"], 1, z_en=z1, a_base=base1, a_pixel=pix1)
    anotada_ch2 = estado_charola.actualizar(
        capturas["charola_2"]["frame"], 2, z_en=z2, a_base=base2, a_pixel=pix2)

    print("\nHUECOS DE LA CHAROLA")
    for nombre, lista in (
        ("seccion_1", fresas_seccion_1),
        ("seccion_2", fresas_seccion_2)
    ):
        libres = estado_charola.libres(nombre)
        ocupados = estado_charola.ocupados(nombre)
        print(f"{nombre}: libres (en orden) = {libres}")
        print(f"{nombre}: ocupados = {ocupados}")
        sin_pose = estado_charola.sin_pose(nombre)
        if sin_pose:
            print(f"{nombre}: SIN POSE definida (se omiten) = {sin_pose}")

        # Si hay mas fresas que huecos libres, solo se recogen las que
        # tienen hueco.
        if len(lista) > len(libres):
            print(
                f"ADVERTENCIA: {nombre} tiene {len(lista)} fresas y solo "
                f"{len(libres)} huecos libres. Se recogeran {len(libres)}."
            )
            del lista[len(libres):]

    print("Fresas a cosechar en seccion 1:", len(fresas_seccion_1))
    print("Fresas a cosechar en seccion 2:", len(fresas_seccion_2))

    for nombre, lista in (
        ("SECCION 1", fresas_seccion_1),
        ("SECCION 2", fresas_seccion_2)
    ):
        print(f"\nOrden de cosecha: {nombre}")
        for i, fresa in enumerate(lista):
            print(
                f"{i + 1}. pixel={fresa['pixel']} "
                f"xyz={np.round(fresa['xyz'], 4)} "
                f"clase={fresa['nombre']}"
            )

    # Mostrar las imagenes en ambos modos de operacion
    cv2.imshow("Detecciones - Seccion 1", anotada_1)
    cv2.imshow("Detecciones - Seccion 2", anotada_2)
    cv2.imshow("Charola 1 (verde=libre, rojo=ocupado)", anotada_ch1)
    cv2.imshow("Charola 2 (verde=libre, rojo=ocupado)", anotada_ch2)
    if CONFIRMAR_MANUAL:
        print("\nRevisa las imagenes. Presiona una tecla para continuar o Q para cancelar.")
        tecla = cv2.waitKey(0) & 0xFF

        if tecla in (ord("q"), ord("Q"), 27):
            print("Cosecha cancelada por el usuario.")
            cv2.destroyAllWindows()
            return False

        confirmar = input("\nEscribe SI para iniciar la cosecha: ")
        if confirmar.strip().upper() != "SI":
            print("Cosecha cancelada por el usuario.")
            cv2.destroyAllWindows()
            return False
    else:
        cv2.waitKey(1)
        print("\nModo automatico: las imagenes permaneceran visibles durante la cosecha.")

    # Si no hay fresas, este ciclo termina (return sale de ejecutar_ciclo,
    # no del programa): main sigue con la rutina final y avisa al MiR.
    if len(fresas_seccion_1) == 0 and len(fresas_seccion_2) == 0:
        print("\nNO SE REALIZARA LA COSECHA.")
        print("No hay fresas recogibles con hueco libre en ninguna seccion.")
        return False

    # ---------------- ETAPA 4: COSECHA ----------------
    configuraciones = {
        "seccion_1": {
            "rutina_grande": RUTINA_SECCION_1_GRANDE,
            "rutina_chica": RUTINA_SECCION_1_CHICA,
            "referencia": FRESA_REFERENCIA_SECCION_1,
            "aproximaciones": APROXIMACIONES_SECCION_1,
            "movimientos_fijos": MOVIMIENTOS_FIJOS_SECCION_1,
        },
        "seccion_2": {
            "rutina_grande": RUTINA_SECCION_2_GRANDE,
            "rutina_chica": RUTINA_SECCION_2_CHICA,
            "referencia": FRESA_REFERENCIA_SECCION_2,
            "aproximaciones": APROXIMACIONES_SECCION_2,
            "movimientos_fijos": MOVIMIENTOS_FIJOS_SECCION_2,
        },
    }

    resultados = {}
    for nombre_seccion, fresas in (
        ("seccion_1", fresas_seccion_1),
        ("seccion_2", fresas_seccion_2),
    ):
        if len(fresas) == 0:
            print(f"\n{nombre_seccion}: no hay fresas para cosechar. Se omite.")
            continue

        resultados[nombre_seccion] = cosechar_seccion(
            robot,
            receptor,
            nombre_seccion,
            fresas,
            configuraciones[nombre_seccion],
            estado_charola
        )

    # ---------------- ETAPA 5: RESUMEN ----------------
    print("\n============================================")
    print("CICLO DE COSECHA TERMINADO")
    print("============================================")

    total_cosechadas = 0
    total_fallidas = 0
    for nombre, (cosechadas, fallidas) in resultados.items():
        print(f"{nombre}: cosechadas={cosechadas}, fallidas={fallidas}")
        total_cosechadas += cosechadas
        total_fallidas += fallidas

    print("TOTAL cosechadas:", total_cosechadas)
    print("TOTAL fallidas:", total_fallidas)

    # Envio MQTT de la matriz final de charola
    enviar_matriz_charola(estado_charola)

    return total_cosechadas > 0


def calibrar_charola(robot, receptor, pipeline, align, intr, scale):
    """Calcula la constante XY (camara -> TCP) de cada charola y la guarda.
    Hacerlo con la charola VACIA y quieta."""
    print("\nCALIBRACION DE CHAROLAS")
    mover_j(robot, receptor, POS_FOTO_SECCION_1)
    mover_j(robot, receptor, APROX_CHAROLA_1[0])
    mover_j(robot, receptor, APROX_CHAROLA_1[1])
    mover_j(robot, receptor, POS_APROX_CH1)
    mover_j(robot, receptor, POS_FOTO_CHAROLA_1)
    cap1 = capturar_foto_seccion(pipeline, align, receptor, "charola_1")
    mover_j(robot, receptor, POS_APROX_CH2)
    mover_j(robot, receptor, POS_FOTO_CHAROLA_2)
    cap2 = capturar_foto_seccion(pipeline, align, receptor, "charola_2")
    mover_l(robot, receptor, POS_FOTO_CHAROLA_1)
    mover_j(robot, receptor, APROX_CHAROLA_1[1])
    mover_j(robot, receptor, APROX_CHAROLA_1[0])
    mover_j(robot, receptor, HOME)

    estado = charola.EstadoCharola(charola.cargar_huecos())
    z1, b1, p1 = crear_conversores_charola(cap1, intr, scale)
    z2, b2, p2 = crear_conversores_charola(cap2, intr, scale)
    a1 = estado.actualizar(cap1["frame"], 1, z_en=z1, a_base=b1, a_pixel=p1)
    a2 = estado.actualizar(cap2["frame"], 2, z_en=z2, a_base=b2, a_pixel=p2)
    cv2.imshow("Charola 1", a1)
    cv2.imshow("Charola 2", a2)
    print("Los circulos verdes deben caer sobre los puntos blancos. Tecla para seguir, Q para cancelar.")
    tecla = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()
    if tecla in (ord("q"), ord("Q"), 27):
        print("Calibracion cancelada.")
        return

    print("\nComo calibrar:")
    print("  [1] Un hueco, llevando el TCP A MANO (Move tool en Polyscope) a donde debe")
    print("      quedar la fresa en ese hueco. Mejor opcion si no confias en las poses viejas.")
    print("  [2] Promedio contra las poses de la malla (POSES_HUECOS). Solo si la charola")
    print("      esta en el mismo lugar donde enseñaste esas poses.")
    modo = input("Elige 1 o 2: ").strip()

    calib = {}
    for obs, sugerido in ((1, 24), (2, 19)):
        medidos = {n: v for n, v in estado.medidos.items()
                   if estado.huecos[n]["posicion_observacion"] == obs}
        if not medidos:
            print(f"Charola {obs}: no se midio ningun hueco, se omite.")
            continue

        if modo == "2":
            difs = np.array([np.asarray(charola.POSES_HUECOS[n]["abajo"][:2]) - v
                             for n, v in medidos.items()])
            c = difs.mean(axis=0)
            print(f"Charola {obs}: promedio de {len(difs)} huecos -> ({c[0]*1000:+.1f}, {c[1]*1000:+.1f}) mm, "
                  f"dispersion {difs.std(axis=0)[0]*1000:.1f}/{difs.std(axis=0)[1]*1000:.1f} mm")
        else:
            txt = input(f"Charola {obs}: hueco para calibrar {sorted(medidos)} [{sugerido}]: ").strip()
            n = int(txt) if txt else sugerido
            if n not in medidos:
                print(f"El hueco {n} no se midio; se omite la charola {obs}.")
                continue
            print(f"Lleva el TCP a donde debe quedar la fresa en el hueco {n} "
                  f"(con la orientacion que usa la colocacion).")
            txt = input("ENTER para leer la pose del robot, o escribe 'x y' en metros: ").strip()
            if txt:
                x, y = map(float, txt.replace(",", " ").split()[:2])
            else:
                pose = receptor.getActualTCPPose()
                x, y = pose[0], pose[1]
            c = np.array([x, y]) - medidos[n]
            print(f"Charola {obs}: constante = ({c[0]*1000:+.1f}, {c[1]*1000:+.1f}) mm")
        calib[obs] = c

    if calib:
        charola.guardar_calibracion(calib)
    else:
        print("No se guardo nada.")


def rutina_final(robot, receptor):
    print("\nRUTINA FINAL: regresando a pose 1...")
    for i, punto in enumerate(RUTINA_FINAL):
        if i == 2:   # [-0.05696, -0.22182, 0.61777, 0.001, 0.003, 2.199]
            mover_l(robot, receptor, punto)
        else:
            mover_j(robot, receptor, punto)

# ============================================================
# 15. PROGRAMA PRINCIPAL
# ============================================================



def main():
    robot = None
    receptor = None
    pipeline = None
    mir =None

    try:
        # No se conecta ni mueve el robot si falta configuracion.
        validar_configuracion()

        print("Cargando modelo YOLO...")
        model = MODELO

        print("Conectando al UR3e...")
        robot = rtde_control.RTDEControlInterface(ROBOT_IP)
        receptor = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        print("Robot conectado.")

        print("Inicializando RealSense...")
        pipeline, align, intr, scale = iniciar_camara()

        # python main.py --calibrar -> calibra la constante de cada charola y sale (sin MiR)
        if "--calibrar" in sys.argv:
            calibrar_charola(robot, receptor, pipeline, align, intr, scale)
            return

        mir = conectar_mir()

        escribir_registro_mir(mir, REG_MIR_LLEGADA, 0)
        escribir_registro_mir(mir, REG_MIR_RESPUESTA, 0)


        while True:

            # 1. Esperar orden MQTT para enviar el MiR

            esperar_orden_mqtt_mir()


            # 2. Enviar mision al MiR mediante API REST

            print("\nEnviando MiR a la estacion de cosecha...")

            if not enviar_mision_mir():

                raise RuntimeError("No se pudo enviar la mision al MiR.")


            # 3. Esperar confirmacion de llegada mediante Modbus

            esperar_llegada_mir(mir)

            escribir_registro_mir(mir, REG_MIR_RESPUESTA, 0)


            # 4. Ejecutar ciclo de cosecha

            hubo_cosecha = ejecutar_ciclo(
                robot, receptor, pipeline, align, intr, scale, model
            )

            # Cerrar las ventanas al terminar el ciclo de cosecha
            cv2.destroyAllWindows()


            # 5. Avisar al MiR que puede retirarse

            print("\nCiclo de cosecha terminado. Enviando señal al MiR...")

            escribir_registro_mir(mir, REG_MIR_RESPUESTA, VALOR_TERMINADO)


            # 6. Ejecutar rutina final SOLAMENTE si hubo cosecha

            if hubo_cosecha:

                print("\nSe cosecharon fresas correctamente.")
                print("Ejecutando rutina final del UR3e...")

                rutina_final(robot, receptor)

            else:

                print("\nNo se cosecharon fresas.")
                print("Se omite la rutina final del UR3e.")
                print("El robot permanece en su posicion actual.")


            print("\nCiclo terminado. Esperando nueva orden MQTT...")

    except KeyboardInterrupt:
        print("\nPrograma interrumpido por el usuario.")

    except Exception as e:
        print("\nERROR:", e)
        print("Por seguridad, el programa no continuara con mas movimientos.")

    finally:
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

        cv2.destroyAllWindows()

        if receptor is not None:
            try:
                receptor.disconnect()
            except Exception:
                pass

        if robot is not None:
            try:
                robot.stopScript()
            except Exception:
                pass

        print("Sistema detenido.")


if __name__ == "__main__":
    main()