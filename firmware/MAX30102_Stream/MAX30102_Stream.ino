#include <Wire.h>

constexpr int sdaPin = 1;
constexpr int sclPin = 2;
constexpr uint8_t sensorAddress = 0x57;
constexpr uint8_t partIdRegister = 0xFF;
constexpr uint8_t fifoWritePointer = 0x04;
constexpr uint8_t fifoDataRegister = 0x07;
constexpr uint8_t fifoConfigRegister = 0x08;
constexpr uint8_t modeRegister = 0x09;
constexpr uint8_t adcConfigRegister = 0x0A;
constexpr uint8_t redLedRegister = 0x0C;
constexpr uint8_t irLedRegister = 0x0D;
constexpr size_t bytesPerSample = 6;
constexpr size_t maxSamplesPerRead = 5;

uint32_t sequence = 0;

bool writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(sensorAddress);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readRegisters(uint8_t reg, uint8_t* data, size_t length) {
  Wire.beginTransmission(sensorAddress);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(sensorAddress, length) != length) {
    while (Wire.available()) Wire.read();
    return false;
  }
  for (size_t i = 0; i < length; ++i) data[i] = Wire.read();
  return true;
}

bool startSensor() {
  uint8_t value = 0;
  if (!readRegisters(partIdRegister, &value, 1) || value != 0x15) return false;
  if (!writeRegister(modeRegister, 0x40)) return false;
  const uint32_t start = millis();
  do {
    delay(2);
    if (!readRegisters(modeRegister, &value, 1)) return false;
  } while ((value & 0x40) && millis() - start < 100);
  if (value & 0x40) return false;

  // Keep the project sensor's LED and ADC settings. Averaging 4 at 100 SPS yields 25 pairs/s.
  return writeRegister(fifoConfigRegister, 0x50) &&
         writeRegister(adcConfigRegister, 0x27) &&
         writeRegister(redLedRegister, 0x24) &&
         writeRegister(irLedRegister, 0x24) &&
         writeRegister(fifoWritePointer, 0) &&
         writeRegister(fifoWritePointer + 1, 0) &&
         writeRegister(fifoWritePointer + 2, 0) &&
         writeRegister(modeRegister, 0x03);  // Two-channel acquisition, red then IR.
}

void printLine(const char* line) {
  Serial.println(line);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial0.println(line);
#endif
}

uint32_t decodeChannel(const uint8_t* bytes) {
  return ((uint32_t(bytes[0]) << 16) | (uint32_t(bytes[1]) << 8) | bytes[2]) & 0x3FFFF;
}

void setup() {
  Serial.begin(115200);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial0.begin(115200);
#endif
  if (!Wire.begin(sdaPin, sclPin, 100000)) {
    while (true) {
      printLine("ERR,I2C_INIT");
      delay(1000);
    }
  }
  Wire.setTimeOut(50);
  while (!startSensor()) {
    printLine("ERR,MAX30102_INIT");
    delay(1000);
  }
}

void loop() {
  uint8_t fifo[3];
  if (!readRegisters(fifoWritePointer, fifo, sizeof(fifo))) {
    ++sequence;
    delay(20);
    return;
  }
  const uint8_t lost = fifo[1] & 31;
  size_t waiting = (fifo[0] - fifo[2]) & 31;
  if (lost && !waiting) waiting = 32;
  if (waiting) {
    const size_t count = min(waiting, maxSamplesPerRead);
    uint8_t samples[maxSamplesPerRead * bytesPerSample];
    if (readRegisters(fifoDataRegister, samples, count * bytesPerSample)) {
      sequence += lost;
      for (size_t i = 0; i < count; ++i) {
        const uint8_t* sample = samples + i * bytesPerSample;
        char line[48];
        snprintf(line, sizeof(line), "PPG,%lu,%lu,%lu", (unsigned long)sequence++,
                 (unsigned long)decodeChannel(sample), (unsigned long)decodeChannel(sample + 3));
        printLine(line);
      }
    } else {
      ++sequence;
    }
  }
  delay(5);
}
