#include <Wire.h>

constexpr int sdaPin = 1;
constexpr int sclPin = 2;
constexpr uint32_t i2cClockHz = 100000;
constexpr uint32_t serialBaud = 115200;
constexpr uint8_t sensorAddress = 0x57;
constexpr uint8_t partIdRegister = 0xFF;
constexpr uint8_t expectedPartId = 0x15;

bool i2cReady;

void printLine(const char* message) {
  Serial.println(message);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial0.println(message);
#endif
}

void checkSensor() {
  if (!i2cReady) {
    printLine("I2C initialization failed (SDA=GPIO1, SCL=GPIO2)");
    return;
  }

  Wire.beginTransmission(sensorAddress);
  Wire.write(partIdRegister);
  const uint8_t status = Wire.endTransmission(false);
  char message[80];

  if (status != 0) {
    snprintf(message, sizeof(message), "0x57 I2C transaction failed (error %u)",
             static_cast<unsigned>(status));
    printLine(message);
    return;
  }

  if (Wire.requestFrom(sensorAddress, size_t{1}) != 1) {
    printLine("0x57 PART_ID read failed");
    return;
  }

  const int partId = Wire.read();
  snprintf(message, sizeof(message), "0x57 ACK | PART_ID=0x%02X | %s",
           static_cast<unsigned>(partId),
           partId == expectedPartId ? "OK" : "EXPECTED 0x15");
  printLine(message);
}

void setup() {
  Serial.begin(serialBaud);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial0.begin(serialBaud);
#endif
  i2cReady = Wire.begin(sdaPin, sclPin, i2cClockHz);
}

void loop() {
  checkSensor();
  delay(1000);
}
