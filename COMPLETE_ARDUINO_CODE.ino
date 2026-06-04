/* =====================================================================
   TEG SYSTEM - COMPLETE ARDUINO CODE
   Thermoelectric Generator with IoT Monitoring
   Language: Arduino (C/C++)
   ===================================================================== */

/* =====================================================================
   SKETCH 1: ARDUINO UNO - BASIC SENSOR MONITORING
   ===================================================================== */

#include <OneWire.h>
#include <DallasTemperature.h>

// ================= TEMPERATURE =================
#define ONE_WIRE_BUS 2
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

// ================= VOLTAGE SENSOR =================
#define VOLTAGE_PIN A0
float R1 = 30000.0;
float R2 = 7500.0;

// ================= CURRENT SENSOR =================
#define CURRENT_PIN A1
float sensitivity = 0.185; // ACS712 5A version
float offsetVoltage = 2.5;

// ==================================================

void setup() {
  Serial.begin(9600);
  sensors.begin();
}

void loop() {
  // -------- TEMPERATURE --------
  sensors.requestTemperatures();
  float temperature = sensors.getTempCByIndex(0);

  // -------- VOLTAGE --------
  int voltageADC = analogRead(VOLTAGE_PIN);
  float voltage = (voltageADC * 5.0) / 1023.0;
  float inputVoltage = voltage / (R2 / (R1 + R2));

  // -------- CURRENT --------
  int currentADC = analogRead(CURRENT_PIN);
  float currentVoltage = (currentADC * 5.0) / 1023.0;
  float current = abs((currentVoltage - offsetVoltage) / sensitivity);

  // Remove noise
  if (current < 0.1 && current > -0.1) {
    current = 0;
  }

  // -------- POWER --------
  float power = inputVoltage * current;

  // -------- SERIAL MONITOR --------
  Serial.println("----------------------");
  Serial.print("Voltage: ");
  Serial.print(inputVoltage);
  Serial.println(" V");
  Serial.print("Current: ");
  Serial.print(current);
  Serial.println(" A");
  Serial.print("Temperature: ");
  Serial.print(temperature);
  Serial.println(" C");
  Serial.print("Power: ");
  Serial.print(power);
  Serial.println(" W");

  delay(2000);
}

/* =====================================================================
   SKETCH 2: ESP8266 - THINGSPEAK IOT MONITORING
   ===================================================================== */

#include <OneWire.h>
#include <DallasTemperature.h>

// ---------------- TEMPERATURE SENSOR ----------------
#define ONE_WIRE_BUS D4
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

// ---------------- VOLTAGE SENSOR ----------------
#define VOLTAGE_PIN A0
// Voltage divider calibration
float R1 = 30000.0;
float R2 = 7500.0;

// ---------------- CURRENT SENSOR ----------------
#define CURRENT_PIN A0
float sensitivity = 0.185; // ACS712-5A
float offsetVoltage = 2.5;

// ------------------------------------------------

void setup() {
  Serial.begin(115200);
  sensors.begin();
}

void loop() {
  // -------- TEMPERATURE --------
  sensors.requestTemperatures();
  float temperature = sensors.getTempCByIndex(0);

  // -------- VOLTAGE --------
  int adcValue = analogRead(VOLTAGE_PIN);
  float adcVoltage = (adcValue * 3.3) / 1023.0;
  float inputVoltage = adcVoltage / (R2 / (R1 + R2));

  // -------- CURRENT --------
  int currentRaw = analogRead(CURRENT_PIN);
  float currentVoltage = (currentRaw * 3.3) / 1023.0;
  float current = (currentVoltage - offsetVoltage) / sensitivity;

  if (current < 0.05 && current > -0.05) {
    current = 0;
  }

  // -------- POWER --------
  float power = inputVoltage * current;

  // -------- SERIAL OUTPUT --------
  Serial.println("------------");
  Serial.print("Voltage: ");
  Serial.print(inputVoltage);
  Serial.println(" V");
  Serial.print("Current: ");
  Serial.print(current);
  Serial.println(" A");
  Serial.print("Temperature: ");
  Serial.print(temperature);
  Serial.println(" C");
  Serial.print("Power: ");
  Serial.print(power);
  Serial.println(" W");

  delay(2000);
}

/* =====================================================================
   SKETCH 3: SMART ENERGY MANAGEMENT SYSTEM
   Relay Control + Overload Protection
   ===================================================================== */

#include <Wire.h>
#include <Adafruit_INA219.h>

Adafruit_INA219 ina219;

// Relay Pins
#define RELAY1 2
#define RELAY2 3
#define RELAY3 4
#define RELAY4 5

// Sensor & Buzzer Pins
#define VOLTAGE_PIN A0
#define BUZZER 8

// Variables
float busVoltage = 0;
float current_mA = 0;
float power_mW = 0;
float loadVoltage = 0;
float voltageRatio = 5.0;
float maxCurrent = 1000.0; // Overload Limit

// --------------------------------------------------

void setup() {
  Serial.begin(9600);

  // Relay Output Pins
  pinMode(RELAY1, OUTPUT);
  pinMode(RELAY2, OUTPUT);
  pinMode(RELAY3, OUTPUT);
  pinMode(RELAY4, OUTPUT);
  pinMode(BUZZER, OUTPUT);

  // Relays OFF Initially
  digitalWrite(RELAY1, HIGH);
  digitalWrite(RELAY2, HIGH);
  digitalWrite(RELAY3, HIGH);
  digitalWrite(RELAY4, HIGH);

  // INA219 Initialization
  ina219.begin();
  Serial.println("SMART ENERGY MANAGEMENT SYSTEM");
}

// --------------------------------------------------

void loop() {
  // Read Current Sensor
  busVoltage = ina219.getBusVoltage_V();
  current_mA = ina219.getCurrent_mA();
  power_mW = ina219.getPower_mW();

  // Read Voltage Sensor
  int sensorValue = analogRead(VOLTAGE_PIN);
  float voltage = (sensorValue * 5.0) / 1023.0;
  loadVoltage = voltage * voltageRatio;

  // Display Data
  Serial.print("Voltage: ");
  Serial.print(loadVoltage);
  Serial.println(" V");
  Serial.print("Current: ");
  Serial.print(current_mA);
  Serial.println(" mA");
  Serial.print("Power: ");
  Serial.print(power_mW / 1000.0);
  Serial.println(" W");
  Serial.println("----------------------");

  // ------------------------------------------------
  // Overload Protection
  // ------------------------------------------------
  if (current_mA > maxCurrent) {
    Serial.println("OVERLOAD DETECTED!");
    digitalWrite(RELAY1, HIGH);
    digitalWrite(RELAY2, HIGH);
    digitalWrite(RELAY3, HIGH);
    digitalWrite(RELAY4, HIGH);
    digitalWrite(BUZZER, HIGH);
    delay(2000);
    digitalWrite(BUZZER, LOW);
  }

  delay(2000);
}

/* =====================================================================
   END OF CODE
   ===================================================================== */
