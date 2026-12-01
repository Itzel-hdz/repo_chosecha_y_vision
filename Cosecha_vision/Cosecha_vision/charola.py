
import json
import os
import sys
import time
import threading

import cv2
import numpy as np
import paho.mqtt.client as mqtt


# ============================================================
# 1. CONFIGURACION
# ============================================================

# Orden en que se llenan los huecos de cada charola.
# Si un hueco esta ocupado o no tiene pose, se pasa al siguiente.
ORDEN_POR_SECCION = {
    "seccion_1": [24, 23, 22, 18, 17, 16, 12, 11, 10],
    "seccion_2": [19, 20, 21, 13, 14, 15, 7, 8, 9],
}


# Poses de cada hueco.
# Cada hueco tiene dos posiciones:
# "arriba": aproximacion al hueco.
# "abajo": posicion donde se deposita la fresa.
#
# Las coordenadas estan en el sistema base del robot.
# La calibracion de camara solo modifica X y Y.
# Z y orientacion se mantienen como estan definidas aqui.

POSES_HUECOS = {

    # Charola 1
    24: {"arriba": [0.32632, 0.04281, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.32632, 0.04281, 0.1092, 0.932, 2.977, -0.017]},
    23: {"arriba": [0.27195, 0.09447, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.27195, 0.09447, 0.1092, 0.932, 2.977, -0.017]},
    22: {"arriba": [0.21758, 0.14613, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.21758, 0.14613, 0.1092, 0.932, 2.977, -0.017]},
    18: {"arriba": [0.37798, 0.09719, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.37798, 0.09719, 0.1092, 0.932, 2.977, -0.017]},
    17: {"arriba": [0.32361, 0.14885, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.32361, 0.14885, 0.1092, 0.932, 2.977, -0.017]},
    16: {"arriba": [0.26923, 0.2005, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.26923, 0.2005, 0.1092, 0.932, 2.977, -0.017]},
    12: {"arriba": [0.42964, 0.15156, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.42964, 0.15156, 0.1092, 0.932, 2.977, -0.017]},
    11: {"arriba": [0.37527, 0.20322, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.37527, 0.20322, 0.1092, 0.932, 2.977, -0.017]},
    10: {"arriba": [0.32089, 0.25488, 0.16471, 0.932, 2.977, -0.017], "abajo": [0.32089, 0.25488, 0.1092, 0.932, 2.977, -0.017]},

    # Charola 2
    19: {"arriba": [0.05582, 0.30238, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.05582, 0.30238, 0.1092, 0.933, 3.042, 0.004]},
    20: {"arriba": [0.11016, 0.25069, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.11016, 0.25069, 0.1092, 0.933, 3.042, 0.004]},
    21: {"arriba": [0.1645, 0.19899, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.1645, 0.19899, 0.1092, 0.933, 3.042, 0.004]},
    13: {"arriba": [0.10751, 0.35672, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.10751, 0.35672, 0.1092, 0.933, 3.042, 0.004]},
    14: {"arriba": [0.16185, 0.30503, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.16185, 0.30503, 0.1092, 0.933, 3.042, 0.004]},
    15: {"arriba": [0.2162, 0.25333, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.2162, 0.25333, 0.1092, 0.933, 3.042, 0.004]},
    7: {"arriba": [0.15921, 0.41106, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.15921, 0.41106, 0.1092, 0.933, 3.042, 0.004]},
    8: {"arriba": [0.21355, 0.35937, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.21355, 0.35937, 0.1092, 0.933, 3.042, 0.004]},
    9: {"arriba": [0.26789, 0.30768, 0.16471, 0.933, 3.042, 0.004], "abajo": [0.26789, 0.30768, 0.1092, 0.933, 3.042, 0.004]},
}


# Distancia maxima para relacionar un punto blanco con un hueco.
RADIO_MATCH_PX = 30

# Parametros para detectar los puntos blancos de la charola.
HSV_INF = np.array([0, 0, 170])
HSV_SUP = np.array([180, 105, 255])

AREA_MIN = 8
AREA_MAX = 1200
CIRCULARIDAD_MIN = 0.40

# Se utiliza para estimar si toda la charola se desplazo en la imagen.
RADIO_BUSQUEDA_GLOBAL_PX = 60
MIN_BLOBS_GLOBAL = 3

# Modo de coordenadas absolutas con camara.
# El destino XY se obtiene de la medicion de la camara mas la calibracion.
USAR_CAMARA_ABSOLUTA = True

ARCHIVO_CALIBRACION = "calibracion_charola.json"

# Diferencia maxima permitida respecto a la pose nominal.
MAX_DIF_NOMINAL_M = 0.06

# Ajuste fino manual en los ejes X y Y del robot.
OFFSET_FINO_X = 0.0
OFFSET_FINO_Y = 0.0


# ============================================================
# 2. CALIBRACION
# ============================================================

def cargar_calibracion(ruta=ARCHIVO_CALIBRACION):
    """Carga las correcciones XY de cada charola."""

    if not os.path.exists(ruta):
        return {}

    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    return {
        int(k): np.asarray(v, dtype=float)
        for k, v in datos.items()
    }


def guardar_calibracion(calib, ruta=ARCHIVO_CALIBRACION):
    """Guarda las correcciones XY en el archivo JSON."""

    datos = {
        str(k): [float(v[0]), float(v[1])]
        for k, v in sorted(calib.items())
    }

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2)

    print(f"Calibracion guardada en {ruta}:")

    for k, v in sorted(calib.items()):
        print(
            f"Charola {k}: "
            f"X={v[0] * 1000:+.1f} mm, "
            f"Y={v[1] * 1000:+.1f} mm"
        )


# ============================================================
# 3. COMUNICACION MQTT CON EL GRIPPER
# ============================================================

MQTT_BROKER = "10.25.98.243"
MQTT_PORT = 1883

MQTT_TOPIC_COMANDO = "robot/gripper/comando"
MQTT_TOPIC_ESTADO = "robot/gripper/estado"

TIMEOUT_GRIPPER = 40


def controlar_electrovalvula(comando):
    """Envia OPEN o CLOSE y espera la confirmacion del ESP32."""

    if comando not in ["OPEN", "CLOSE"]:
        raise ValueError("Comando no valido. Usa OPEN o CLOSE.")

    estado_esperado = "OPEN" if comando == "OPEN" else "CLOSED"

    confirmacion = threading.Event()
    estado_recibido = {"valor": None}

    cliente = mqtt.Client(client_id="UR3_Control")

    def al_recibir_mensaje(cliente, userdata, mensaje):

        estado = mensaje.payload.decode("utf-8").strip()

        print(f"Estado recibido de ESP32: {estado}")

        # Se ignoran mensajes antiguos guardados en MQTT.
        if mensaje.retain:
            return

        if estado == estado_esperado:
            estado_recibido["valor"] = estado
            confirmacion.set()

    cliente.on_message = al_recibir_mensaje

    try:
        print(f"\nEnviando comando a ESP32: {comando}")

        cliente.connect(MQTT_BROKER, MQTT_PORT, 10)
        cliente.loop_start()

        # Primero se suscribe para no perder la confirmacion.
        cliente.subscribe(MQTT_TOPIC_ESTADO, qos=1)

        time.sleep(0.2)

        # Enviar comando al ESP32.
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

        if not confirmacion.wait(timeout=TIMEOUT_GRIPPER):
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
# 4. VALIDACION DE CONFIGURACION
# ============================================================

def validar_pose6(pose, nombre):
    """Comprueba que una pose tenga seis valores validos."""

    if pose is None or len(pose) != 6:
        raise ValueError(
            f"{nombre} debe tener 6 valores [x,y,z,rx,ry,rz]."
        )

    if not np.all(np.isfinite(np.asarray(pose, dtype=float))):
        raise ValueError(f"{nombre} contiene valores no validos.")


def pose_definida(n):
    """Comprueba si el hueco tiene sus dos poses definidas."""

    p = POSES_HUECOS.get(n)

    return (
        p is not None
        and p.get("arriba") is not None
        and p.get("abajo") is not None
    )


def cargar_huecos():
    """Relaciona cada hueco con la charola que le corresponde."""

    huecos = {}

    for seccion, observacion in (
        ("seccion_1", 1),
        ("seccion_2", 2)
    ):
        for n in ORDEN_POR_SECCION[seccion]:
            huecos[n] = {
                "posicion_observacion": observacion
            }

    return huecos


def validar_configuracion():
    """Verifica las poses y la calibracion antes de mover el robot."""

    huecos = cargar_huecos()

    # En modo normal se necesitan las dos calibraciones.
    # Durante --calibrar se permite que el archivo aun no exista.
    if USAR_CAMARA_ABSOLUTA and "--calibrar" not in sys.argv:

        calib = cargar_calibracion()

        if 1 not in calib or 2 not in calib:
            raise RuntimeError(
                f"Falta {ARCHIVO_CALIBRACION} para las dos charolas. "
                "Ejecuta: python main.py --calibrar"
            )

    # Verificar que todos los huecos del orden existan.
    for seccion, orden in ORDEN_POR_SECCION.items():

        for n in orden:

            if n not in huecos:
                raise ValueError(
                    f"{seccion}: el hueco {n} no esta definido."
                )

    definidos = 0

    # Revisar todas las poses.
    for n, p in POSES_HUECOS.items():

        if p is None:
            continue

        if p.get("arriba") is None and p.get("abajo") is None:
            continue

        if p.get("arriba") is None or p.get("abajo") is None:
            raise ValueError(
                f"POSES_HUECOS[{n}]: define las poses arriba y abajo."
            )

        validar_pose6(
            p["arriba"],
            f"POSES_HUECOS[{n}]['arriba']"
        )

        validar_pose6(
            p["abajo"],
            f"POSES_HUECOS[{n}]['abajo']"
        )

        if n not in huecos:
            raise ValueError(
                f"POSES_HUECOS[{n}]: el hueco no esta definido."
            )

        arriba = np.asarray(p["arriba"], dtype=float)
        abajo = np.asarray(p["abajo"], dtype=float)

        # Arriba y abajo deben tener practicamente las mismas coordenadas XY.
        diferencia_xy = np.linalg.norm(arriba[:2] - abajo[:2])

        if diferencia_xy > 0.005:
            print(
                f"AVISO hueco {n}: arriba y abajo difieren "
                f"{diferencia_xy * 1000:.1f} mm en XY."
            )

        # La orientacion debe ser practicamente la misma.
        if np.max(np.abs(arriba[3:] - abajo[3:])) > 0.02:
            print(
                f"AVISO hueco {n}: arriba y abajo tienen "
                "orientaciones distintas."
            )

        # La pose de abajo debe tener menor Z.
        if abajo[2] >= arriba[2]:
            print(
                f"AVISO hueco {n}: abajo no esta mas abajo que arriba."
            )

        definidos += 1

    if definidos == 0:
        raise ValueError(
            "No hay poses definidas en POSES_HUECOS."
        )


# ============================================================
# 5. DETECCION DE PUNTOS BLANCOS
# ============================================================

def detectar_blobs(imagen):
    """Detecta los centros de los puntos blancos circulares."""

    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)

    mascara = cv2.inRange(
        hsv,
        HSV_INF,
        HSV_SUP
    )

    # Eliminar ruido y cerrar pequenos espacios.
    kernel = np.ones((3, 3), np.uint8)

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        kernel
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_CLOSE,
        kernel
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    blobs = []

    for c in contornos:

        area = cv2.contourArea(c)

        if area < AREA_MIN or area > AREA_MAX:
            continue

        perimetro = cv2.arcLength(c, True)

        if perimetro == 0:
            continue

        circularidad = 4 * np.pi * area / (perimetro ** 2)

        if circularidad < CIRCULARIDAD_MIN:
            continue

        M = cv2.moments(c)

        if M["m00"] == 0:
            continue

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        blobs.append((cx, cy))

    return blobs


# ============================================================
# 6. ESTADO DE LA CHAROLA
# ============================================================

class EstadoCharola:
    """Detecta huecos libres y obtiene sus coordenadas de colocacion."""

    def __init__(self, huecos):

        self.huecos = huecos

        # True = libre, False = ocupado.
        self._libre = {}

        # Corrimiento general detectado en la imagen.
        self.desplazamiento_px = {}

        # Coordenadas XY medidas con la camara.
        self.medidos = {}

        # Diferencia entre el destino calculado y la pose nominal.
        self._dif_nominal = {}

        # Correcciones XY guardadas para cada charola.
        self.calibracion = cargar_calibracion()

    @staticmethod
    def _estimar_desplazamiento_global(blobs, esperados):
        """Estima cuanto se desplazo la charola en la imagen."""

        if not blobs:
            return 0.0, 0.0

        vectores = []

        for u, v in esperados.values():

            d, dx, dy = min(
                (
                    np.hypot(bx - u, by - v),
                    bx - u,
                    by - v
                )
                for bx, by in blobs
            )

            if d <= RADIO_BUSQUEDA_GLOBAL_PX:
                vectores.append((dx, dy))

        if len(vectores) < MIN_BLOBS_GLOBAL:
            return 0.0, 0.0

        med = np.median(
            np.asarray(vectores, dtype=float),
            axis=0
        )

        return float(med[0]), float(med[1])

    @staticmethod
    def _pixel_esperado(n, h, a_pixel):
        """Calcula donde deberia aparecer el hueco en la imagen."""

        if "pixel" in h:
            return tuple(h["pixel"])

        if a_pixel is None:
            raise RuntimeError(
                "Se necesita a_pixel para proyectar la pose a la imagen."
            )

        x, y, z = POSES_HUECOS[n]["abajo"][:3]

        u, v = a_pixel(x, y, z)

        return float(u), float(v)

    def actualizar(
        self,
        imagen,
        posicion_observacion,
        z_en=None,
        a_base=None,
        a_pixel=None
    ):
        """Detecta huecos libres y mide sus coordenadas XY."""

        blobs = detectar_blobs(imagen)

        anotada = imagen.copy()

        # Seleccionar los huecos que pertenecen a esta charola.
        huecos_obs = [
            (n, h)
            for n, h in sorted(self.huecos.items())
            if h["posicion_observacion"] == posicion_observacion
        ]

        # Obtener los pixeles esperados de cada hueco.
        esperados = {
            n: self._pixel_esperado(n, h, a_pixel)
            for n, h in huecos_obs
        }

        # Compensar un posible desplazamiento general de la charola.
        du, dv = self._estimar_desplazamiento_global(
            blobs,
            esperados
        )

        self.desplazamiento_px[posicion_observacion] = (du, dv)

        print(
            f"Charola {posicion_observacion}: "
            f"corrimiento ({du:+.1f}, {dv:+.1f}) px, "
            f"{len(blobs)} puntos blancos"
        )

        # Para obtener XY se necesita profundidad y conversion a base.
        medir = (
            USAR_CAMARA_ABSOLUTA
            and z_en is not None
            and a_base is not None
        )

        z_ref = None

        if medir:

            zs = [
                z_en(bx, by)
                for bx, by in blobs
            ]

            zs = [z for z in zs if z is not None]

            if zs:
                z_ref = float(np.median(zs))

        # Correccion correspondiente a esta charola.
        c = self.calibracion.get(posicion_observacion)

        for n, h in huecos_obs:

            u, v = esperados[n]

            # Pixel esperado despues de compensar el desplazamiento.
            ue = u + du
            ve = v + dv

            mejor = None
            dmin = None

            # Buscar el punto blanco mas cercano.
            for bx, by in blobs:

                d = np.hypot(
                    bx - ue,
                    by - ve
                )

                if d <= RADIO_MATCH_PX:

                    if dmin is None or d < dmin:
                        mejor = (bx, by)
                        dmin = d

            # Si se encontro un punto blanco, se considera libre.
            libre = mejor is not None
            etiqueta = None

            if libre and medir:

                bx, by = mejor

                z = z_ref if z_ref is not None else z_en(bx, by)

                if z is None:

                    print(
                        f"AVISO hueco {n}: "
                        "sin profundidad valida, se descarta."
                    )

                    libre = False

                else:

                    # Convertir el punto de la camara a coordenadas base.
                    xy_med = np.asarray(
                        a_base(bx, by, z),
                        dtype=float
                    )[:2]

                    self.medidos[n] = xy_med

                    if USAR_CAMARA_ABSOLUTA and c is not None:

                        # Aplicar la correccion de calibracion.
                        nom = np.asarray(
                            POSES_HUECOS[n]["abajo"][:2],
                            dtype=float
                        )

                        dif = (xy_med + c) - nom

                        self._dif_nominal[n] = dif

                        etiqueta = (
                            f"{dif[0] * 1000:+.0f},"
                            f"{dif[1] * 1000:+.0f}mm"
                        )

                        # Descartar mediciones demasiado alejadas
                        # de la posicion nominal.
                        if np.linalg.norm(dif) > MAX_DIF_NOMINAL_M:

                            print(
                                f"AVISO hueco {n}: la camara difiere "
                                f"{np.linalg.norm(dif) * 1000:.0f} mm "
                                "de la pose aproximada. Se descarta."
                            )

                            libre = False

            self._libre[n] = libre

            # Verde = libre. Rojo = ocupado o no detectado.
            color = (0, 255, 0) if libre else (0, 0, 255)

            if libre and mejor is not None:
                cx, cy = mejor
            else:
                cx, cy = ue, ve

            cv2.circle(
                anotada,
                (int(cx), int(cy)),
                12,
                color,
                2
            )

            cv2.putText(
                anotada,
                str(n),
                (int(cx) + 10, int(cy) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            if libre and etiqueta:

                cv2.putText(
                    anotada,
                    etiqueta,
                    (int(cx) - 20, int(cy) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 0),
                    1
                )

        return anotada

    def poses_hueco(self, n):
        """Obtiene las poses arriba y abajo usando la medicion de la camara."""

        arriba = np.asarray(
            POSES_HUECOS[n]["arriba"],
            dtype=float
        ).copy()

        abajo = np.asarray(
            POSES_HUECOS[n]["abajo"],
            dtype=float
        ).copy()

        if USAR_CAMARA_ABSOLUTA:

            obs = self.huecos[n]["posicion_observacion"]

            c = self.calibracion.get(obs)

            if c is None:
                raise RuntimeError(
                    f"Falta calibracion de la charola {obs}. "
                    "Ejecuta --calibrar."
                )

            xy_med = self.medidos.get(n)

            if xy_med is None:
                raise RuntimeError(
                    f"El hueco {n} no tiene medicion de la camara."
                )

            # XY final = medicion de camara + correccion de calibracion.
            xy = xy_med + c

            d = self._dif_nominal.get(n, np.zeros(2))

            print(
                f"Hueco {n}: destino XY=({xy[0]:.4f}, {xy[1]:.4f}) m "
                f"(diferencia nominal: "
                f"{d[0] * 1000:+.1f}, {d[1] * 1000:+.1f} mm)"
            )

            arriba[:2] = xy
            abajo[:2] = xy

        # Aplicar el ajuste fino manual.
        arriba[0] += OFFSET_FINO_X
        abajo[0] += OFFSET_FINO_X

        arriba[1] += OFFSET_FINO_Y
        abajo[1] += OFFSET_FINO_Y

        return arriba.tolist(), abajo.tolist()

    def libres(self, seccion):
        """Regresa los huecos libres en el orden de llenado."""

        return [
            n
            for n in ORDEN_POR_SECCION[seccion]
            if self._libre.get(n) and pose_definida(n)
        ]

    def ocupados(self, seccion):
        """Regresa los huecos que se detectaron como ocupados."""

        return [
            n
            for n in ORDEN_POR_SECCION[seccion]
            if self._libre.get(n) is False
        ]

    def sin_pose(self, seccion):
        """Regresa los huecos que no tienen una pose definida."""

        return [
            n
            for n in ORDEN_POR_SECCION[seccion]
            if not pose_definida(n)
        ]

    def siguiente_libre(self, seccion):
        """Obtiene el primer hueco libre disponible."""

        libres = self.libres(seccion)

        return libres[0] if libres else None

    def marcar_ocupado(self, n):
        """Actualiza el estado del hueco despues de colocar una fresa."""

        self._libre[n] = False


# ============================================================
# 7. COLOCAR LA FRESA EN LA CHAROLA
# ============================================================

def soltar_fresa():
    """Abre el gripper y espera la confirmacion del ESP32."""

    print("\nAbriendo gripper...")

    controlar_electrovalvula("OPEN")

    print("Gripper abierto. Continuando movimiento.")


def colocar_en_hueco(
    robot,
    receptor,
    estado,
    mover_l,
    seccion,
    punto_origen
):
    """Realiza el movimiento para depositar una fresa en la charola."""

    hueco = estado.siguiente_libre(seccion)

    if hueco is None:
        raise RuntimeError(
            f"No quedan huecos libres para {seccion}."
        )

    # Obtener las poses calculadas para el hueco.
    arriba, abajo = estado.poses_hueco(hueco)

    validar_pose6(
        arriba,
        f"POSES_HUECOS[{hueco}]['arriba']"
    )

    validar_pose6(
        abajo,
        f"POSES_HUECOS[{hueco}]['abajo']"
    )

    validar_pose6(
        punto_origen,
        "punto de origen"
    )

    print(
        f"\n=== COLOCANDO FRESA DE {seccion} "
        f"EN HUECO {hueco} ==="
    )

    print("Arriba:", np.round(arriba, 4))
    print("Abajo: ", np.round(abajo, 4))

    # 1. Moverse arriba del hueco.
    mover_l(
        robot,
        receptor,
        arriba
    )

    # 2. Bajar hasta la posicion de deposito.
    mover_l(
        robot,
        receptor,
        abajo
    )

    # 3. Abrir el gripper para soltar la fresa.
    soltar_fresa()

    # 4. Subir nuevamente.
    mover_l(
        robot,
        receptor,
        arriba
    )

    # 5. Regresar al punto de origen definido en el main.
    mover_l(
        robot,
        receptor,
        punto_origen
    )

    # 6. Actualizar el estado del hueco.
    estado.marcar_ocupado(hueco)

    print(f"Hueco {hueco} marcado como ocupado.")

    return hueco
