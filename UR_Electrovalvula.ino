
#include <WiFi.h>
#include <PubSubClient.h>

// ---------------- WIFI ----------------

const char* ssid = "Tec-IoT";
const char* password = "spotless.magnetic.bridge";

// ---------------- MQTT ----------------

const char* mqtt_server = "10.25.98.243";
const int mqtt_port = 1883;

const char* topic_comando = "robot/gripper/comando";
const char* topic_estado = "robot/gripper/estado";

WiFiClient espClient;
PubSubClient client(espClient);

// ---------------- PWM ----------------

const int pwmPin = 18;
const int frecuencia = 1000;
const int resolucion = 8;

const int PWM_ABIERTO = 0;
const int PWM_CERRADO = 18;

// ---------------- TIEMPOS ----------------

const unsigned long TIEMPO_RAMPA = 3000;

const unsigned long INTERVALO_WIFI = 5000;
const unsigned long INTERVALO_MQTT = 3000;
const unsigned long INTERVALO_PWM = 20;

// ---------------- CONTROL ----------------

bool movimientoActivo = false;

unsigned long tiempoInicio = 0;
unsigned long tiempoUltimoPWM = 0;

unsigned long ultimoIntentoWiFi = 0;
unsigned long ultimoIntentoMQTT = 0;

int pwmActual = 0;
int pwmObjetivo = 0;

String estadoObjetivo = "";
String estadoPendiente = "";

// ---------------- PWM ----------------

void actualizarPWM(int porcentaje) {

  int duty = round(porcentaje * 255.0 / 100.0);

  ledcWrite(pwmPin, duty);
}

// ---------------- INICIAR RAMPA ----------------

void iniciarRampa(int objetivo, String estado) {

  pwmActual = PWM_ABIERTO;
  pwmObjetivo = objetivo;

  tiempoInicio = millis();
  tiempoUltimoPWM = 0;

  estadoObjetivo = estado;

  movimientoActivo = true;

  estadoPendiente = "";

  actualizarPWM(pwmActual);

  Serial.println("Iniciando rampa PWM...");
}

// ---------------- ACTUALIZAR RAMPA ----------------

void actualizarRampa() {

  if (!movimientoActivo) return;

  unsigned long ahora = millis();

  unsigned long transcurrido = ahora - tiempoInicio;

  if (transcurrido >= TIEMPO_RAMPA) {

    pwmActual = pwmObjetivo;

    actualizarPWM(pwmActual);

    movimientoActivo = false;

    delay(1000);

    estadoPendiente = estadoObjetivo;
    estadoObjetivo = "";

    Serial.println("Rampa completada");

    return;
  }

  if (ahora - tiempoUltimoPWM >= INTERVALO_PWM) {

    tiempoUltimoPWM = ahora;

    float progreso =
      (float)transcurrido / TIEMPO_RAMPA;

    pwmActual = round(pwmObjetivo * progreso);

    actualizarPWM(pwmActual);
  }
}

// ---------------- MQTT CALLBACK ----------------

void callback(char* topic, byte* payload, unsigned int length) {

  if (String(topic) != topic_comando) return;

  String comando = "";

  for (unsigned int i = 0; i < length; i++) {
    comando += (char)payload[i];
  }

  comando.trim();

  Serial.print("Comando recibido: ");
  Serial.println(comando);

  if (comando == "OPEN") {

    movimientoActivo = false;

    estadoObjetivo = "";

    actualizarPWM(PWM_ABIERTO);

    delay(2000);

    estadoPendiente = "OPEN";

    Serial.println("GRIPPER ABIERTO");
  }

  else if (comando == "CLOSE") {

    iniciarRampa(PWM_CERRADO, "CLOSED");
  }

  else {

    Serial.println("Comando no reconocido");
  }
}

// ---------------- CONECTAR WIFI ----------------

void gestionarWiFi() {

  if (WiFi.status() == WL_CONNECTED) return;

  unsigned long ahora = millis();

  if (ahora - ultimoIntentoWiFi >= INTERVALO_WIFI) {

    ultimoIntentoWiFi = ahora;

    Serial.println("Intentando recuperar WiFi...");

    WiFi.reconnect();
  }
}

// ---------------- CONECTAR MQTT ----------------

void gestionarMQTT() {

  if (WiFi.status() != WL_CONNECTED) return;

  if (client.connected()) return;

  unsigned long ahora = millis();

  if (ahora - ultimoIntentoMQTT < INTERVALO_MQTT) return;

  ultimoIntentoMQTT = ahora;

  Serial.println("Intentando conectar MQTT...");

  if (client.connect("ESP32_Gripper")) {

    Serial.println("MQTT conectado");

    client.subscribe(topic_comando);

    Serial.println("Suscrito al topic de comandos");

  } else {

    Serial.print("Error MQTT: ");
    Serial.println(client.state());
  }
}

// ---------------- PUBLICAR ESTADO ----------------

void publicarEstado() {

  if (!client.connected()) return;

  if (estadoPendiente == "") return;

  if (client.publish(
        topic_estado,
        estadoPendiente.c_str(),
        false)) {

    Serial.print("Estado publicado: ");
    Serial.println(estadoPendiente);

    estadoPendiente = "";
  }
}

// ---------------- SETUP ----------------

void setup() {

  Serial.begin(115200);

  // PWM
  ledcAttach(pwmPin, frecuencia, resolucion);

  actualizarPWM(PWM_ABIERTO);

  // WiFi
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);

  WiFi.begin(ssid, password);

  ultimoIntentoWiFi = millis();

  // MQTT
  client.setServer(mqtt_server, mqtt_port);
  client.setCallback(callback);

  client.setKeepAlive(30);
  client.setSocketTimeout(2);

  Serial.println("Sistema iniciado");
}

// ---------------- LOOP ----------------

void loop() {

  // 1. Actualizar PWM siempre
  actualizarRampa();

  // 2. Gestionar WiFi
  gestionarWiFi();

  // 3. Gestionar MQTT
  gestionarMQTT();

  // 4. Mantener comunicación MQTT
  if (WiFi.status() == WL_CONNECTED && client.connected()) {

    client.loop();

    // 5. Publicar estados pendientes
    publicarEstado();
  }
}
